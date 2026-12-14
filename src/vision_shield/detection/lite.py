"""Light CUDA backend: YOLOv8n face + HyperLPR plates on ONNX Runtime CUDA, optional EgoBlur Gen1 plates; no YuNet.

Trades some recall for speed and memory on purpose (see the study notes 12.26-12.33):
- no EgoBlur face model and no YuNet; EgoBlur Gen1 plates (optional, `lite_gen1_min_side`) run on full frames only;
- no per-frame probes or face-only detections between detection frames (`plate_proposals`/`detect_faces`
  are None), so flow frames only run CPU tracking unless a track fails;
- HyperLPR sees small frames (long side <= `lite_plate_native_side`) as 320 tiles at native resolution; large
  frames as `lite_plate_tile` tiles, or only whole when EgoBlur covers them; every view of a frame in one batch;
- cheap confirmation instead of a second detector: HyperLPR boxes must be plate-shaped, and on full frames each one
  needs a second opinion (an EgoBlur candidate on the same box, the same plate in one of the last full-frame calls,
  or a zoomed HyperLPR check of the crop); weak EgoBlur plates count when they are small in EgoBlur's input and
  HyperLPR agrees (same box or zoomed check); weak faces must be small, and on frames the face model sees shrunk,
  faces below 0.5 must be found again at native size;
- face tracks: a recheck that finds nothing at the tracked face at 160 retries at 320, and FrameRedactor holds an
  unconfirmed face 0.5 s (plates 0.2 s);
- FP16 weights with FP32 inputs/outputs (falls back to FP32 if conversion fails), TF32 allowed,
  ORT arenas grow only by what is requested.
Measure recall against the every-frame reference before using it for anything but experiments.
"""

import math
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from vision_shield.detection import Detection
from vision_shield.detection.cpu import Detector as _Views, decode_plates
from vision_shield.detection.cuda_detail import _batch_plate_model
from vision_shield.detection.cuda_pixels import blob, pad, run, upload
from vision_shield.detection.plate_readability import _SOURCE
from vision_shield.detection.timing import StageTimes, measure
from vision_shield.detection.yolo import MODEL_PATH

FACE_PROPOSE = 0.25   # YOLO rows below this never reach NMS
FACE_ACCEPT = 0.3     # no confirmation model: one threshold decides
PLATE_ACCEPT = 0.3    # HyperLPR decode keeps > 0.25; default acceptance (LITE_PLATE_ACCEPT overrides)
GEN1_ACCEPT = 0.3     # EgoBlur plates accepted on their own; weaker ones need HyperLPR (lite_gen1_confirm)
LOCAL_FACE_SIDE = 160  # same local recheck size as the yolo backend (larger views missed side profiles)
# A face recheck whose 160 view finds nothing at the tracked face (the view centre) retries the 320 recheck view at
# native size: half-occluded faces next to the face in front score 0.0-0.12 at 160 but 0.25-0.51 at 320 (rfm-03).
LOCAL_FACE_RETRY_SIDE = 320
# FrameRedactor holds an unconfirmed face track this long (plates keep 0.2 s): a face hidden behind another
# person for a few frames scores 0.00 at every scale (rfm-03 f397-401) and would otherwise be dropped after 0.2 s.
FACE_HOLD_SECONDS = 0.5
# HyperLPR also fires on chevron bollards, dock bumpers, facades and hedges at 0.25-0.5 (offline: ~90% of lite's extra
# mask area, then held ~5x longer by tracking and lookahead). A plate is wide: width >= 1.5 x height unless cut by the
# left/right frame side, and at most 6% of the frame height. Boxes scoring >= STRONG_PLATE get 1.2 and 10% (two-row
# plates, close-up gate-camera plates such as 66x33 on 640x480 = 6.9%). True plates in the test videos have aspect
# 10th percentile 2.3 and height 90th percentile 2%; the strong false boxes seen offline (squares cut by the frame
# side, a wide box sweeping across rfm-01) were 10.6-16% tall.
# All shape rules are evaluated in source-frame pixels, also for rechecks of a resized crop.
PLATE_MIN_ASPECT = 1.5
PLATE_MAX_HEIGHT = 0.06
STRONG_PLATE, STRONG_PLATE_MAX_HEIGHT, STRONG_PLATE_MIN_ASPECT = 0.5, 0.10, 1.2
# A face below WEAK_FACE must be at most this tall at a 640 long side (weak big candidates were texture;
# true weak faces in the test videos are 7-18 px there).
WEAK_FACE, WEAK_FACE_MAX_PX = 0.3, 24
ZOOM_LIMIT = 6        # weak EgoBlur plates per frame checked by a zoomed HyperLPR pass (average 0.3-1.3 per frame)
# HyperLPR also scores ribbed wall panels, ceiling vents, round signs and car lights up to ~0.7 on single views (offline
# 640x480: 63-85% of the remaining false mask area, each hit held ~25 frames by tracking and lookahead). Real plates
# almost always have an EgoBlur candidate (>= 0.1) on the same box or were accepted in one of the last MEMORY_CALLS
# full-frame calls; the rest get a zoomed look (~3x crop at 320), which finds nothing on 90% of those false boxes.
# The memory spans ~0.5 s (the life of a track) because the zoomed crop cannot confirm the few glyphs of a plate
# leaving the frame: with only the previous call remembered, one missed detection broke the chain and an edge-cut
# green plate went unmasked for 5 frames offline.
ZOOM_CAP = 16         # crops per frame in the zoomed check; HyperLPR boxes over the cap are kept unchecked
MEMORY_CALLS = 4      # full-frame calls whose accepted plates count as a second opinion (detection every 3rd frame)
# A weak EgoBlur plate must also be small in EgoBlur's own input (source px x min(1, gen1 side / long side)): every
# real plate taller than 16 px there scored >= 0.3 (rfm-02: 72 of 72 boxes of 20-30 px, e.g. a 24-px green NEV plate at
# 0.84-0.94; weak real plates were <= 13.6 px), while the weak boxes HyperLPR's zoom then confirmed on 4K shop signs
# were 18-22 px (BOSCH, 26% of 4K false area).
GEN1_WEAK_MAX_PX = 16
# Frames the face model sees shrunk (long side > lite_face_side, e.g. 4K at 960): a face below FACE_RECHECK must be found
# again on a native-resolution crop (LOCAL_FACE_SIDE, like the tracker's rechecks). 4K: a bus wheel at 0.20-0.22 and a
# brick pillar at 0.33 (16% of 4K false area) gave no face at all there; real faces were confirmed 453 of 454 times
# (rfm-03 shrunk to 480; the miss was a half-hidden face). At most FACE_RECHECK_LIMIT per frame (~2-3 ms each), lowest
# score first; faces over the limit are kept.
FACE_RECHECK, FACE_RECHECK_LIMIT = 0.5, 2
PLATE_BATCH = 8      # HyperLPR views run in chunks of this size, so only batch 1 and 8 sessions ever exist


def _shrink(pixels, width, height):
    """CUDA HxWx3 uint8 -> (height, width): area averaging when shrinking, bilinear otherwise."""
    if pixels.shape[:2] == (height, width):
        return pixels
    source = pixels.permute(2, 0, 1).unsqueeze(0).float()
    shrinking = height <= pixels.shape[0] and width <= pixels.shape[1]
    result = (F.interpolate(source, (height, width), mode="area") if shrinking
              else F.interpolate(source, (height, width), mode="bilinear", align_corners=False))
    return result[0].permute(1, 2, 0).round().clamp(0, 255).byte()


def _iou(a, b):
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _placement(width, height):
    """Where the image being detected sits in the source frame: (left, top, x_scale, y_scale, frame_w, frame_h).

    Rechecks pass a crop resized to 320 and announce it through plate_readability.source_view; full frames are 1:1."""
    source = _SOURCE.get()
    if source is None:
        return 0, 0, 1.0, 1.0, width, height
    frame, left, top, xs, ys = source
    return left, top, float(xs), float(ys), frame.shape[1], frame.shape[0]


def _fp16(model):
    from onnxruntime.transformers.float16 import convert_float_to_float16

    return convert_float_to_float16(model, keep_io_types=True, disable_shape_infer=True)


class Detector:
    plate_proposals = None
    detect_faces = None
    local_kwarg = True  # FrameRedactor passes detect_regions(local=True) with every recheck crop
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
        # Fallbacks below equal the Settings defaults, so a bare config dict measures the deployed detector.
        self.face_side = int(config.get("lite_face_side") or 960)
        # 0: HyperLPR sees the whole frame only; otherwise the shared global view + overlapping tiles of this side.
        self.plate_tile = int(config.get("lite_plate_tile") or 0)
        # Full frames up to this long side: 320 tiles, i.e. native resolution (the whole-frame 320 view halves
        # 640x480 plates to ~10x5 px; green NEV plates are also weak in EgoBlur). 0 = off.
        self.plate_native_side = int(config.get("lite_plate_native_side", 1280) or 0)
        self.plate_accept = float(config.get("lite_plate_accept") or PLATE_ACCEPT)
        self.face_accept = float(config.get("lite_face_accept") or FACE_ACCEPT)
        self.face_propose = min(FACE_PROPOSE, self.face_accept)
        # Mask margins per side: plates max(height x pad_y, pad_min_px source pixels), faces width/height x face_pad.
        # Plates are ~10 px tall, so 1-2 px of tracking lag showed the edge with a purely proportional margin.
        self.plate_pad_y = float(config.get("lite_plate_pad_y", 0.15))
        self.plate_pad_min_px = float(config.get("lite_plate_pad_min_px", 3))
        self.face_pad = float(config.get("lite_face_pad", 0.25))
        # Weak EgoBlur plates (this score up to GEN1_ACCEPT) count when HyperLPR agrees; optionally zoomed. 0 = off.
        self.gen1_confirm = float(config.get("lite_gen1_confirm", 0.1) or 0)
        self.gen1_zoom = bool(config.get("lite_gen1_zoom", True))
        # Full-frame HyperLPR boxes need a second opinion (see ZOOM_CAP); plates accepted by the last MEMORY_CALLS
        # full-frame calls count as one, so a plate is zoom-checked when it appears, not on every detection frame.
        self.plate_confirm = config.get("lite_plate_confirm") is not False  # missing or None (not forwarded) = on
        self._recent_plates = deque(maxlen=MEMORY_CALLS)
        # Experiment overrides of the shape rules above.
        self.plate_min_aspect = float(config.get("lite_plate_min_aspect", PLATE_MIN_ASPECT))
        self.plate_max_height = float(config.get("lite_plate_max_height", PLATE_MAX_HEIGHT))
        self.plate_edge_exempt = bool(config.get("lite_plate_edge_exempt", True))
        self.weak_face_max_px = float(config.get("lite_weak_face_max_px", WEAK_FACE_MAX_PX))
        self.gen1_weak_max_px = float(config.get("lite_gen1_weak_max_px", GEN1_WEAK_MAX_PX))  # 0 = off
        self.face_recheck = float(config.get("lite_face_recheck", FACE_RECHECK))  # 0 = off
        self.face_retry_side = int(config.get("lite_face_recheck_side", LOCAL_FACE_RETRY_SIDE) or 0)  # 0 = off
        self.face_hold_seconds = float(config.get("lite_face_hold", FACE_HOLD_SECONDS))  # read by FrameRedactor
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
                if self.plate_native_side or self.plate_tile:
                    self._plate_session(PLATE_BATCH)  # built now, not on a live stream's first detection frame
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
            # One full-frame shape plus the local recheck shape(s); source size changes replace the oldest.
            if len(self.face_sessions) == (3 if self.face_retry_side else 2):
                self.face_sessions.pop(next(iter(self.face_sessions)))
            self.face_sessions[key] = self._session(self.face_model, (("batch", 1), ("height", height), ("width", width)))
        self.face_sessions[key] = self.face_sessions.pop(key)
        return self.face_sessions[key]

    def _plate_session(self, batch):
        if batch not in self.plate_sessions:
            self.plate_sessions[batch] = self._session(self.plate_model, (("batch", batch),))
        return self.plate_sessions[batch]

    def forget_scene(self):
        """FrameRedactor calls this on a scene reset (new job, cut, gap, size change): old plates vouch for nothing."""
        self._recent_plates.clear()

    def detect(self, rgb):
        self.forget_scene()  # a lone picture (image jobs, preflight): plates of other pictures vouch for nothing
        return [detection.box for detection in self.detect_regions(rgb)]

    def detect_regions(self, rgb, *, kind=None, full_frame=False, local=False):
        """`local=True`: `rgb` is a crop around a track (FrameRedactor's rechecks pass it). Anything else is a full
        frame, as a CUDA tensor or as NumPy (software decode, detect()): the array type decides nothing."""
        local = local and not full_frame
        pixels = upload(rgb, self.device, timing=self)
        height, width = pixels.shape[:2]
        place = _placement(width, height)
        found = []
        if kind != "plate":
            faces = [d for d in self._faces(pixels, small=local)
                     if d.score >= self.face_accept and self._face_plausible(d.box, d.score, place)]
            if self.face_recheck and not local and max(height, width) > self.face_side:
                faces = self._faces_rechecked(pixels, faces)
            if (local and kind == "face" and self.face_retry_side
                    and not any(d.box[0] <= width / 2 <= d.box[2] and d.box[1] <= height / 2 <= d.box[3] for d in faces)):
                faces += [d for d in self._faces(pixels, small=True, side=self.face_retry_side)
                          if d.score >= self.face_accept and self._face_plausible(d.box, d.score, place)
                          and not any(_iou(d.box, f.box) >= .3 for f in faces)]
            found += faces
        if kind != "face":
            gen1 = self.gen1 is not None and not local and max(height, width) >= self.gen1_min_side
            plates = [d for d in self._plates(pixels, local=local, gen1=gen1)
                      if d.score >= self.plate_accept and self._plate_shaped(d.box, d.score, place)]
            candidates = []
            if gen1:
                with measure(self, "forward-primary-plate"):
                    candidates = self.gen1.candidates(pixels, kind="plate")
            # Rechecks (local crops) only extend existing tracks and are already zoomed views: no second opinion there.
            unconfirmed = []
            if self.plate_confirm and not local:
                seen = [g.box for g in candidates if g.score >= max(self.gen1_confirm, 0.1)]
                seen += [box for call in self._recent_plates for box in call]
                unconfirmed = [p for p in plates if not any(_iou(p.box, box) >= .2 for box in seen)]
            found += [p for p in plates if not any(p is u for u in unconfirmed)]
            zoom = []
            if gen1:
                found += [d for d in candidates if d.score >= GEN1_ACCEPT]
                if self.gen1_confirm:
                    gen1_scale = min(1.0, self.gen1.max_side / max(height, width))
                    weak = [d for d in candidates if self.gen1_confirm <= d.score < GEN1_ACCEPT
                            and (not self.gen1_weak_max_px or (d.box[3] - d.box[1]) * gen1_scale <= self.gen1_weak_max_px)]
                    agreed = [d for d in weak if any(_iou(d.box, p.box) >= .2 for p in plates)]
                    found += agreed
                    if self.gen1_zoom:
                        zoom = sorted((d for d in weak if not any(d is a for a in agreed)), key=lambda d: -d.score)[:ZOOM_LIMIT]
            over = []
            if zoom or unconfirmed:
                # One batched zoomed HyperLPR call for both kinds of doubtful box.
                asked = zoom + unconfirmed[:max(0, ZOOM_CAP - len(zoom))]
                found += [d for d, ok in zip(asked, self._zoom_confirmed(pixels, [d.box for d in asked], place),
                                             strict=True) if ok]
                over = unconfirmed[len(asked) - len(zoom):]
                found += over  # over the cap: kept unchecked, and not remembered, so a later call checks them
            if kind is None and not local:
                # Only the joint detections, in frame order: lookahead discovery (kind="plate") runs on older frames.
                self._recent_plates.append([d.box for d in found if d.kind == "plate" and not any(d is o for o in over)])
        ys = place[3]
        boxes = []
        for detection in found:
            x1, y1, x2, y2 = detection.box
            if detection.kind == "plate":
                pad_x = (x2 - x1) * self.box_padding * 2
                pad_y = max((y2 - y1) * self.plate_pad_y, self.plate_pad_min_px / ys)  # floor in source pixels
            else:
                pad_x, pad_y = (x2 - x1) * self.face_pad, (y2 - y1) * self.face_pad
            boxes.append(Detection(detection.kind, (max(0.0, x1 - pad_x), max(0.0, y1 - pad_y),
                                                    min(float(width), x2 + pad_x), min(float(height), y2 + pad_y)),
                                   min(1.0, detection.score)))
        return boxes

    def _plate_shaped(self, box, score, place):
        """Wide like a plate (unless cut by the frame side) and, for weak boxes, not taller than a plate can be."""
        left, top, xs, ys, frame_w, frame_h = place
        x1, y1, x2, y2 = left + box[0] * xs, top + box[1] * ys, left + box[2] * xs, top + box[3] * ys
        cut = self.plate_edge_exempt and (x1 <= 1 or x2 >= frame_w - 1)  # a plate leaving the frame loses width
        strong = score >= STRONG_PLATE
        # Strong boxes: aspect 1.2 still keeps two-row plates (motorcycle 220x140 mm = 1.57) turned a little.
        aspect = min(self.plate_min_aspect, STRONG_PLATE_MIN_ASPECT) if strong else self.plate_min_aspect
        return ((x2 - x1 >= aspect * (y2 - y1) or cut)
                and y2 - y1 <= (STRONG_PLATE_MAX_HEIGHT if strong else self.plate_max_height) * frame_h)

    def _face_plausible(self, box, score, place):
        """A weak face must be small (big weak candidates were walls, signs and car parts)."""
        if score >= WEAK_FACE:
            return True
        _, _, _, ys, frame_w, frame_h = place
        at_640 = min(640, max(frame_w, frame_h)) / max(frame_w, frame_h)
        return (box[3] - box[1]) * ys * at_640 <= self.weak_face_max_px

    def _faces_rechecked(self, pixels, faces):
        """Keep a face below `face_recheck` only if YOLO finds it again (IoU >= 0.2) on a square ~3x crop at 160."""
        height, width = pixels.shape[:2]
        doubtful = sorted((d for d in faces if d.score < self.face_recheck), key=lambda d: d.score)[:FACE_RECHECK_LIMIT]
        dropped = []
        for detection in doubtful:
            x1, y1, x2, y2 = detection.box
            # Square and shifted inside the frame, so the local face session keeps its single 160x160 shape.
            size = int(min(max(96.0, 3 * max(x2 - x1, y2 - y1)), width, height))
            left = min(max(0, int((x1 + x2 - size) // 2)), width - size)
            top = min(max(0, int((y1 + y2 - size) // 2)), height - size)
            if not any(d.score >= self.face_accept and _iou(detection.box, (d.box[0] + left, d.box[1] + top,
                                                                          d.box[2] + left, d.box[3] + top)) >= .2
                       for d in self._faces(pixels[top:top + size, left:left + size], small=True)):
                dropped.append(detection)
        return [d for d in faces if not any(d is x for x in dropped)]

    def _zoom_confirmed(self, pixels, boxes, place):
        """HyperLPR on a ~3x crop around each box, scaled to 320, all crops in the fixed batch sizes (1 or PLATE_BATCH):
        per box, whether a plate-shaped box with IoU >= 0.2 comes back.

        Full frames only (`place` describes the frame); counted under the forward-detail-plate stage."""
        height, width = pixels.shape[:2]
        tensors, layouts = [], []
        with torch.cuda.stream(self.stream):
            pixels.record_stream(self.stream)
            with measure(self, "prepare-detail"):
                for index, (x1, y1, x2, y2) in enumerate(boxes):
                    size = max(96.0, 3 * max(x2 - x1, y2 - y1))
                    left, top = max(0, int((x1 + x2 - size) // 2)), max(0, int((y1 + y2 - size) // 2))
                    right = min(width, math.ceil((x1 + x2 + size) / 2))
                    bottom = min(height, math.ceil((y1 + y2 + size) / 2))
                    w, h = right - left, bottom - top
                    if w < 4 or h < 4:
                        continue
                    scale = min(320 / w, 320 / h)
                    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
                    pl, pt = (320 - rw) // 2, (320 - rh) // 2
                    canvas = pad(_shrink(pixels[top:bottom, left:right], rw, rh), pl, 320 - rw - pl, pt, 320 - rh - pt)
                    tensors.append(blob(canvas, 1 / 255))
                    layouts.append((index, left, top, w, h, rw, rh, pl, pt))
            outputs = []
            for start in range(0, len(tensors), PLATE_BATCH):
                chunk = tensors[start:start + PLATE_BATCH]
                size = 1 if len(tensors) == 1 else PLATE_BATCH
                with measure(self, "prepare-detail"):
                    batch = torch.cat(chunk + chunk[:1] * (size - len(chunk))) if size > 1 else chunk[0]
                outputs.append(run(self._plate_session(size), batch, self.stream, timing=self,
                                   stage="forward-detail-plate")[0][:len(chunk)])
        confirmed = [False] * len(boxes)
        if not outputs:
            return confirmed
        predictions = np.concatenate(outputs) if len(outputs) > 1 else outputs[0]
        for row, (index, left, top, w, h, rw, rh, pl, pt) in enumerate(layouts):
            for plate in decode_plates(predictions[row:row + 1], w, h, rw, rh, pl, pt):
                a, b, c, e = plate.box
                found = (a + left, b + top, c + left, e + top)
                if (plate.score >= self.plate_accept and self._plate_shaped(found, plate.score, place)
                        and _iou(boxes[index], found) >= .2):
                    confirmed[index] = True
                    break
        return confirmed

    def _faces(self, pixels, *, small, side=None):
        height, width = pixels.shape[:2]
        square = side is not None  # the retry pads to one square shape, so it adds a single session
        side = side or (LOCAL_FACE_SIDE if small else max(32, ((min(self.face_side, max(height, width)) + 31) // 32) * 32))
        scale = side / max(height, width)
        rw, rh = max(1, round(width * scale)), max(1, round(height * scale))
        dx, dy = (side - rw, side - rh) if square else ((side - rw) % 32, (side - rh) % 32)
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

    def _plates(self, pixels, *, local=False, gen1=False):
        height, width = pixels.shape[:2]
        native = not local and bool(self.plate_native_side) and max(width, height) <= self.plate_native_side
        # Larger frames that EgoBlur sees at up to 1920: whole view only (on 4K the tiles found no extra reference
        # plates, only facades and hedges, and cost ~18 ms per frame). 640x480 -> 7 views, 1280x720 -> 16 views.
        tile = 320 if native else (0 if gen1 else self.plate_tile)
        views = list(_Views._views(width, height, tile)) if tile else [(0, 0, width, height)]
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
            # Fixed batch sizes (1 or PLATE_BATCH, the last chunk padded): every frame size reuses the same two sessions.
            outputs = []
            for start in range(0, len(tensors), PLATE_BATCH):
                chunk = tensors[start:start + PLATE_BATCH]
                size = 1 if len(tensors) == 1 else PLATE_BATCH
                with measure(self, "prepare-detail"):
                    batch = torch.cat(chunk + chunk[:1] * (size - len(chunk))) if size > 1 else chunk[0]
                outputs.append(run(self._plate_session(size), batch, self.stream, timing=self,
                                   stage="forward-detail-plate")[0][:len(chunk)])
            predictions = np.concatenate(outputs) if len(outputs) > 1 else outputs[0]
        with measure(self, "post-detail"):
            if predictions.shape != (len(views), 6300, 15):
                raise ValueError("Invalid plate detector output")
            plates = []
            for index, (left, top, w, h, rw, rh, pl, pt) in enumerate(layouts):
                for plate in decode_plates(predictions[index:index + 1], w, h, rw, rh, pl, pt):
                    x1, y1, x2, y2 = plate.box
                    box = (max(0.0, x1 + left), max(0.0, y1 + top), min(float(width), x2 + left), min(float(height), y2 + top))
                    # A tile border inside the frame cuts plates (and makes edge artefacts). Drop the cut box when another
                    # tile holds its whole extent, i.e. sees the plate past this border; keep it when none does (plates
                    # wider than the tile overlap), the tracker merges the pieces.
                    cut = native and index and (x1 <= 1 and left > 0 or x2 >= w - 1 and left + w < width
                                                or y1 <= 1 and top > 0 or y2 >= h - 1 and top + h < height)
                    if cut and any(other != index and v[0] <= box[0] - 2 and v[1] <= box[1] - 2
                                   and v[2] >= box[2] + 2 and v[3] >= box[3] + 2
                                   for other, v in enumerate(views) if other):
                        continue
                    if box[2] > box[0] and box[3] > box[1]:
                        plates.append(Detection("plate", box, plate.score))
            return plates
