"""CPU-only fast backend: YOLOv8n face + HyperLPR plates, YuNet/HyperLPR zoomed rechecks; no EgoBlur R-CNNs.

EgoBlur dominates CPU time (seconds per frame). This backend keeps the quality backend's idea of
cross-model confirmation but uses only small single-stage networks, so a frame costs tens of
milliseconds. It trades some recall for speed: measure coverage against `quality` before adopting it.
"""

import cv2
import numpy as np

from vision_shield.detection import Detection
from vision_shield.detection.cpu import Detector as DetailDetector
from vision_shield.detection.quality import Detector as QualityDetector
from vision_shield.detection.timing import StageTimes, measure
from vision_shield.detection.yolo import MODEL_PATH

FACE_ACCEPT = 0.5      # YOLO face kept without corroboration
FACE_PROPOSE = 0.25    # weaker YOLO faces need a zoomed YuNet recheck
YUNET_CONFIRM = 0.6    # YuNet score on the zoomed crop that confirms a weak YOLO face
PLATE_ACCEPT = 0.5     # HyperLPR plate kept without a zoomed recheck
MIN_FACE_SIDE = 20     # same small-target policy as the quality backend


def _cpu_options(ort, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    # Idle ORT workers otherwise spin-wait and steal cores from decode/encode threads in the same process
    # (offline ~9% faster here, more under live load); results are unchanged.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return options


class YOLOFace:
    """YOLOv8n-face ONNX on the ONNX Runtime CPU provider; output [1, 20, anchors], landmarks ignored.

    OpenCV DNN cannot import this dynamic export (mixed-type Mul in the head), so ONNX Runtime is required:
    install it with `uv sync --extra fast`.
    """

    def __init__(self, path, max_side, threshold=FACE_PROPOSE, threads=4):
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            raise RuntimeError("fast 后端需要 ONNX Runtime：执行 uv sync --extra fast") from None
        self.path, self.threads, self.sessions = str(path), threads, {}
        self.max_side, self.threshold = max_side, threshold
        self.providers = [self._session(160, 160).get_providers()[0]]

    def _session(self, height, width):
        import onnxruntime as ort

        key = (height, width)
        if key not in self.sessions:
            options = _cpu_options(ort, self.threads)
            # Fixed dimensions let ORT fold shape ops; keep a few hot shapes (full frame + local crops).
            for name, value in (("batch", 1), ("height", height), ("width", width)):
                options.add_free_dimension_override_by_name(name, value)
            if len(self.sessions) == 4:
                self.sessions.pop(next(iter(self.sessions)))
            self.sessions[key] = ort.InferenceSession(self.path, sess_options=options,
                                                      providers=["CPUExecutionProvider"])
        self.sessions[key] = self.sessions.pop(key)
        return self.sessions[key]

    def candidates(self, rgb, *, kind=None, full_frame=True):
        if kind == "plate":
            return []
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
            raise ValueError("Expected nonempty RGB uint8 pixels")
        height, width = rgb.shape[:2]
        # Local confirmation crops stay small (the yolo backend found larger views miss side profiles).
        side = max(32, ((min(self.max_side if full_frame else 160, max(height, width)) + 31) // 32) * 32)
        scale = side / max(height, width)
        rw, rh = max(1, round(width * scale)), max(1, round(height * scale))
        dx, dy = (side - rw) % 32, (side - rh) % 32
        left, top = round(dx / 2 - 0.1), round(dy / 2 - 0.1)
        with measure(self, "prepare-primary"):
            view = cv2.copyMakeBorder(cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR),
                                      top, round(dy / 2 + 0.1), left, round(dx / 2 + 0.1),
                                      cv2.BORDER_CONSTANT, value=(114, 114, 114))
            # Model expects RGB / 255; pixels are already RGB.
            blob = cv2.dnn.blobFromImage(view, 1 / 255)
        with measure(self, "forward-primary-face"):
            session = self._session(*view.shape[:2])
            output = session.run(None, {session.get_inputs()[0].name: blob})[0]
        with measure(self, "post-primary"):
            if output.ndim != 3 or output.shape[:2] != (1, 20) or not np.isfinite(output).all():
                raise ValueError("Invalid face detector output")
            rows = output[0, :5].T
            rows = rows[rows[:, 4] > self.threshold]
            boxes = rows[:, :4].copy()
            boxes[:, :2] -= boxes[:, 2:] / 2
            detections = []
            kept = cv2.dnn.NMSBoxes(boxes.tolist(), rows[:, 4].tolist(), self.threshold, 0.3) if len(rows) else []
            for index in np.asarray(kept, dtype=int).reshape(-1)[:1000]:
                x, y, w, h = boxes[index]
                box = (max(0.0, (float(x) - left) / scale), max(0.0, (float(y) - top) / scale),
                       min(float(width), (float(x + w) - left) / scale), min(float(height), (float(y + h) - top) / scale))
                if box[2] > box[0] and box[3] > box[1]:
                    detections.append(Detection("face", box, min(1.0, float(rows[index, 4]))))
        return detections


class _OrtPlates(DetailDetector):
    """Same HyperLPR weights and pre/post-processing; ONNX Runtime CPU runs this net ~8x faster than OpenCV DNN."""

    def __init__(self, *args, threads=4, **kwargs):
        super().__init__(*args, **kwargs)
        import onnxruntime as ort

        options = _cpu_options(ort, threads)
        self.plate_session = ort.InferenceSession(str(args[1]), sess_options=options,
                                                  providers=["CPUExecutionProvider"])
        self.plate_input = self.plate_session.get_inputs()[0].name

    def _view_detections(self, rgb, *, kind=None):
        if kind != "plate":
            yield from super()._view_detections(rgb, kind=kind)
            return
        # Plate-only full frames: letterbox each RGB view straight to 320 with area averaging, instead of
        # RGB->BGR, resize to 1280, resize to 320 and swap back (~50 ms of copies on a 3840x1080 frame).
        from vision_shield.detection.cpu import decode_plates

        height, width = rgb.shape[:2]
        # One integer-factor area shrink of the whole frame (OpenCV's fast path), shared by all overlapping views.
        k = max(1, max(width, height) // 1280)
        with measure(self, "prepare-detail"):
            small = cv2.resize(rgb, (width // k, height // k), interpolation=cv2.INTER_AREA) if k > 1 else rgb
        for left, top, right, bottom in self._views(width, height, self.tile_side):
            h, w = bottom - top, right - left
            scale = min(320 / w, 320 / h)
            rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
            pad_left, pad_top = (320 - rw) // 2, (320 - rh) // 2
            with measure(self, "prepare-detail"):
                source = small[top // k:max(top // k + 1, bottom // k), left // k:max(left // k + 1, right // k)]
                canvas = np.zeros((320, 320, 3), dtype=np.uint8)
                canvas[pad_top:pad_top + rh, pad_left:pad_left + rw] = cv2.resize(source, (rw, rh), interpolation=cv2.INTER_AREA)
                blob = cv2.dnn.blobFromImage(canvas, 1 / 255)
            predictions = self._plate_forward(blob)
            with measure(self, "post-detail"):
                plates = decode_plates(predictions, w, h, rw, rh, pad_left, pad_top)
            yield left, top, (h, w), (h, w), plates

    def _plate_forward(self, blob):
        with measure(self, "forward-detail-plate"):
            return self.plate_session.run(None, {self.plate_input: blob})[0]

    def _faces(self, pixels):
        with measure(self, "forward-detail-face"):
            return super()._faces(pixels)


class Detector(QualityDetector):
    """Reuses the quality backend's local confirmation helpers with lightweight models only."""

    # Flow mode would call this on every skipped frame; here it costs as much as full plate detection, which made
    # interval 3 slower than interval 1. Without it new plates may wait up to two frames for the next detection.
    plate_proposals = None

    def __init__(self, config: dict):
        if config.get("inference_device", "cpu") != "cpu":
            raise ValueError("fast 后端只支持 CPU")
        self.max_side, self.box_padding = config["detection_max_side"], config["detection_box_padding"]
        self.inference_device = "cpu"
        self.primary = YOLOFace(MODEL_PATH, config.get("fast_face_side") or self.max_side,
                                threads=int(config.get("inference_threads") or 4))
        # 1280px plate tiles: on 3840x1080 the 1920 tiles shrink 6x into HyperLPR's 320 input and lost medium plates
        # (recall 12/50 -> 30/50 at equal cost); 960/640 tiles cut plates at borders and cost more.
        # Full frames run HyperLPR only; YuNet confirms weak faces on small local crops.
        self.detail = _OrtPlates(config["face_model_path"], config["plate_model_path"], self.max_side,
                                 self.box_padding, face_threshold=0.3, tile_side=1280,
                                 threads=int(config.get("inference_threads") or 4))
        self.unconfirmed_plate_boxes, self.has_unconfirmed_plates = (), False
        if config.get("debug", False):
            self.stage_times = self.primary.stage_times = self.detail.stage_times = StageTimes()

    def detect_regions(self, rgb, *, kind=None, full_frame=False):
        faces = self.primary.candidates(rgb, kind=kind) if kind != "plate" else []
        # Full-frame YuNet over 1920 tiles costs ~0.5 s on 3840x1080, so YuNet only confirms weak faces locally.
        plates = self.detail.candidates(rgb, kind="plate") if kind != "face" else []
        height, width = rgb.shape[:2]
        accepted = []
        for face in faces:
            x1, y1, x2, y2 = face.box
            if face.score >= FACE_ACCEPT:
                accepted.append(face)
            elif min(x2 - x1, y2 - y1) >= MIN_FACE_SIDE and self._confirmed(rgb, face, self.detail, YUNET_CONFIRM):
                accepted.append(face)
        unconfirmed = []
        for plate in plates:
            if plate.score >= PLATE_ACCEPT:
                accepted.append(plate)
            elif self.plate_needs_work(rgb, plate.box) and self._confirmed(rgb, plate, self.detail, PLATE_ACCEPT):
                accepted.append(plate)
            else:
                unconfirmed.append(plate.box)
        if kind is None:
            self.unconfirmed_plate_boxes, self.has_unconfirmed_plates = tuple(unconfirmed), bool(unconfirmed)

        boxes = []
        for detection in accepted:
            x1, y1, x2, y2 = detection.box
            pad_x = (x2 - x1) * self.box_padding * (2 if detection.kind == "plate" else 1)
            pad_y = (y2 - y1) * self.box_padding
            boxes.append(Detection(detection.kind, (max(0, x1 - pad_x), max(0, y1 - pad_y),
                                                    min(width, x2 + pad_x), min(height, y2 + pad_y)), detection.score))
        return boxes
