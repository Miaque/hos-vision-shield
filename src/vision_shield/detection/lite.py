"""Lightest CUDA backend: YOLOv8n face + HyperLPR plates on ONNX Runtime CUDA; no EgoBlur, no YuNet.

Trades recall for speed and memory on purpose (explicit experiment, see the study notes 12.26):
- no EgoBlur Faster R-CNN (the largest per-frame cost and most of a worker's GPU memory);
- no YuNet and no zoomed cross-model confirmation: a single score threshold per class;
- no per-frame probes or face-only detections between detection frames (`plate_proposals`/`detect_faces`
  are None), so flow frames only run CPU tracking unless a track fails;
- every plate view of a frame goes through HyperLPR in one batch;
- FP16 weights with FP32 inputs/outputs (falls back to FP32 if conversion fails), TF32 allowed,
  ORT arenas grow only by what is requested.
Measure recall against the every-frame reference before using it for anything but experiments.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from vision_shield.detection import Detection
from vision_shield.detection.cpu import Detector as _Views, decode_plates
from vision_shield.detection.cuda_detail import _batch_plate_model
from vision_shield.detection.cuda_pixels import blob, pad, run, upload
from vision_shield.detection.timing import StageTimes, measure
from vision_shield.detection.yolo import MODEL_PATH

FACE_PROPOSE = 0.25   # YOLO rows below this never reach NMS
FACE_ACCEPT = 0.3     # no confirmation model: one threshold decides
PLATE_ACCEPT = 0.3    # HyperLPR decode keeps > 0.25; default acceptance (LITE_PLATE_ACCEPT overrides)
GEN1_ACCEPT = 0.3     # optional EgoBlur plates on large frames, accepted without confirmation
LOCAL_FACE_SIDE = 160  # same local recheck size as the yolo backend (larger views missed side profiles)


def _shrink(pixels, width, height):
    """CUDA HxWx3 uint8 -> (height, width): area averaging when shrinking, bilinear otherwise."""
    if pixels.shape[:2] == (height, width):
        return pixels
    source = pixels.permute(2, 0, 1).unsqueeze(0).float()
    shrinking = height <= pixels.shape[0] and width <= pixels.shape[1]
    result = (F.interpolate(source, (height, width), mode="area") if shrinking
              else F.interpolate(source, (height, width), mode="bilinear", align_corners=False))
    return result[0].permute(1, 2, 0).round().clamp(0, 255).byte()


def _fp16(model):
    from onnxruntime.transformers.float16 import convert_float_to_float16

    return convert_float_to_float16(model, keep_io_types=True, disable_shape_infer=True)


class Detector:
    plate_proposals = None
    detect_faces = None
    # GPU inference only waits on the CPU; extra torch/OpenCV workers just spin (Gen1 on: 2.6 -> 1.0 cores, same speed).
    cpu_threads = 1

    def __init__(self, config: dict):
        import onnx
        import onnxruntime as ort

        if config.get("inference_device") != "cuda":
            raise ValueError("lite 后端需要 CUDA")
        if not torch.cuda.is_available() or "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("lite 后端需要 ONNX Runtime CUDA")
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.stream = torch.cuda.Stream(device=self.device)
        self.box_padding = config["detection_box_padding"]
        self.face_side = int(config.get("lite_face_side") or 640)
        # 0: HyperLPR sees the whole frame only; otherwise the shared global view + overlapping tiles of this side.
        self.plate_tile = int(config.get("lite_plate_tile") or 0)
        self.plate_accept = float(config.get("lite_plate_accept") or PLATE_ACCEPT)
        self.face_accept = float(config.get("lite_face_accept") or FACE_ACCEPT)
        self.face_propose = min(FACE_PROPOSE, self.face_accept)
        # Distant 4K plates (~30x18 px) vanish in HyperLPR's 320 input; optionally run EgoBlur on large frames only.
        self.gen1_min_side, self.gen1 = int(config.get("lite_gen1_min_side") or 0), None
        if self.gen1_min_side:
            from vision_shield.detection.egoblur import Detector as EgoBlurDetector, _HalfPlate

            # 1920 input keeps distant 4K plates visible (4K recall 68% at 1280 -> 86% at 1920, offline).
            self.gen1 = EgoBlurDetector(None, config["egoblur_plate_model_path"], int(config.get("lite_gen1_side") or 1920),
                                        0.0, device="cuda")
            if torch.cuda.get_device_capability(self.device)[0] >= 8:
                # Full frames only: no local-shape graphs; return the FP32 weight blocks left behind by .half().
                self.gen1.models[1] = _HalfPlate(self.gen1.models[1], precapture_local=False)
                torch.cuda.empty_cache()
        def models():
            return onnx.load(str(MODEL_PATH)), onnx.load_from_string(_batch_plate_model(onnx.load(str(config["plate_model_path"]))))

        attempts = ["fp16", "fp32"] if config.get("lite_fp16", True) else ["fp32"]
        for precision in attempts:
            face, plate = models()
            try:
                if precision == "fp16":
                    face, plate = _fp16(face), _fp16(plate)
                self.face_model, self.plate_model = face.SerializeToString(), plate.SerializeToString()
                self.face_sessions, self.plate_sessions = {}, {}
                self.providers = [self._face_session(LOCAL_FACE_SIDE, LOCAL_FACE_SIDE).get_providers()[0],
                                  self._plate_session(1).get_providers()[0]]
                self.precision = precision
                break
            except Exception:  # keep the experiment running on FP32 if this export cannot be converted or loaded
                if precision == attempts[-1]:
                    raise
        self.unconfirmed_plate_boxes, self.has_unconfirmed_plates = (), False
        if config.get("debug", False):
            self.stage_times = StageTimes()

    def _session(self, model, dims):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        for name, value in dims:
            options.add_free_dimension_override_by_name(name, value)
        session = ort.InferenceSession(model, sess_options=options, providers=[("CUDAExecutionProvider", {
            "device_id": self.device.index, "use_tf32": 1, "cudnn_conv_algo_search": "HEURISTIC",
            "arena_extend_strategy": "kSameAsRequested", "cudnn_conv_use_max_workspace": 0})])
        session.disable_fallback()
        if session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("lite CUDA provider was not activated")
        return session

    def _face_session(self, height, width):
        key = (height, width)
        if key not in self.face_sessions:
            # One full-frame shape plus the local recheck shape; source size changes replace the oldest.
            if len(self.face_sessions) == 2:
                self.face_sessions.pop(next(iter(self.face_sessions)))
            self.face_sessions[key] = self._session(self.face_model, (("batch", 1), ("height", height), ("width", width)))
        self.face_sessions[key] = self.face_sessions.pop(key)
        return self.face_sessions[key]

    def _plate_session(self, batch):
        if batch not in self.plate_sessions:
            self.plate_sessions[batch] = self._session(self.plate_model, (("batch", batch),))
        return self.plate_sessions[batch]

    def detect(self, rgb):
        return [detection.box for detection in self.detect_regions(rgb)]

    def detect_regions(self, rgb, *, kind=None, full_frame=False):
        local = not isinstance(rgb, torch.Tensor)
        pixels = upload(rgb, self.device, timing=self)
        height, width = pixels.shape[:2]
        found = []
        if kind != "plate":
            found += [d for d in self._faces(pixels, small=local and not full_frame) if d.score >= self.face_accept]
        if kind != "face":
            found += [d for d in self._plates(pixels) if d.score >= self.plate_accept]
            if self.gen1 is not None and not local and max(height, width) >= self.gen1_min_side:
                with measure(self, "forward-primary-plate"):
                    found += [d for d in self.gen1.candidates(pixels, kind="plate") if d.score >= GEN1_ACCEPT]
        boxes = []
        for detection in found:
            x1, y1, x2, y2 = detection.box
            pad_x = (x2 - x1) * self.box_padding * (2 if detection.kind == "plate" else 1)
            pad_y = (y2 - y1) * self.box_padding
            boxes.append(Detection(detection.kind, (max(0.0, x1 - pad_x), max(0.0, y1 - pad_y),
                                                    min(float(width), x2 + pad_x), min(float(height), y2 + pad_y)),
                                   min(1.0, detection.score)))
        return boxes

    def _faces(self, pixels, *, small):
        height, width = pixels.shape[:2]
        side = LOCAL_FACE_SIDE if small else max(32, ((min(self.face_side, max(height, width)) + 31) // 32) * 32)
        scale = side / max(height, width)
        rw, rh = max(1, round(width * scale)), max(1, round(height * scale))
        dx, dy = (side - rw) % 32, (side - rh) % 32
        left, top = round(dx / 2 - 0.1), round(dy / 2 - 0.1)
        with torch.cuda.stream(self.stream):
            pixels.record_stream(self.stream)
            with measure(self, "prepare-primary"):
                view = pad(_shrink(pixels, rw, rh), left, round(dx / 2 + 0.1), top, round(dy / 2 + 0.1), 114)
                session = self._face_session(*view.shape[:2])
                tensor = blob(view, 1 / 255)
            output = run(session, tensor, self.stream, timing=self)[0]
        with measure(self, "post-primary"):
            if output.ndim != 3 or output.shape[:2] != (1, 20) or not np.isfinite(output).all():
                raise ValueError("Invalid face detector output")
            rows = output[0, :5].T
            rows = rows[rows[:, 4] > self.face_propose]
            if not len(rows):
                return []
            boxes = rows[:, :4].copy()
            boxes[:, :2] -= boxes[:, 2:] / 2
            detections = []
            for index in np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(), rows[:, 4].tolist(), self.face_propose, 0.3),
                                    dtype=int).reshape(-1)[:1000]:
                x, y, w, h = boxes[index]
                box = (max(0.0, (float(x) - left) / scale), max(0.0, (float(y) - top) / scale),
                       min(float(width), (float(x + w) - left) / scale), min(float(height), (float(y + h) - top) / scale))
                if box[2] > box[0] and box[3] > box[1]:
                    detections.append(Detection("face", box, float(rows[index, 4])))
            return detections

    def _plates(self, pixels):
        height, width = pixels.shape[:2]
        views = list(_Views._views(width, height, self.plate_tile)) if self.plate_tile else [(0, 0, width, height)]
        layouts, tensors = [], []
        with torch.cuda.stream(self.stream):
            pixels.record_stream(self.stream)
            with measure(self, "prepare-detail"):
                for left, top, right, bottom in views:
                    w, h = right - left, bottom - top
                    scale = min(320 / w, 320 / h)
                    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
                    pl, pt = (320 - rw) // 2, (320 - rh) // 2
                    canvas = pad(_shrink(pixels[top:bottom, left:right], rw, rh), pl, 320 - rw - pl, pt, 320 - rh - pt)
                    tensors.append(blob(canvas, 1 / 255))
                    layouts.append((left, top, w, h, rw, rh, pl, pt))
                batch = torch.cat(tensors) if len(tensors) > 1 else tensors[0]
            predictions = run(self._plate_session(len(views)), batch, self.stream, timing=self,
                              stage="forward-detail-plate")[0]
        with measure(self, "post-detail"):
            if predictions.shape != (len(views), 6300, 15):
                raise ValueError("Invalid plate detector output")
            plates = []
            for index, (left, top, w, h, rw, rh, pl, pt) in enumerate(layouts):
                for plate in decode_plates(predictions[index:index + 1], w, h, rw, rh, pl, pt):
                    x1, y1, x2, y2 = plate.box
                    box = (max(0.0, x1 + left), max(0.0, y1 + top), min(float(width), x2 + left), min(float(height), y2 + top))
                    if box[2] > box[0] and box[3] > box[1]:
                        plates.append(Detection("plate", box, plate.score))
            return plates
