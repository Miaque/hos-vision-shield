"""lite backend: the cheap shape / confirmation rules that replaced a second detector (no GPU needed)."""

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("cv2")

from vision_shield.detection import lite  # noqa: E402
from vision_shield.detection.plate_readability import source_view  # noqa: E402

FRAME = (0, 0, 1.0, 1.0, 640, 480)  # a 640x480 full frame, as _placement reports it


def detector(**overrides):
    # The rules only read these attributes; building a real Detector needs CUDA and the models.
    d = object.__new__(lite.Detector)
    d.plate_min_aspect, d.plate_max_height, d.plate_edge_exempt = lite.PLATE_MIN_ASPECT, lite.PLATE_MAX_HEIGHT, True
    d.weak_face_max_px = lite.WEAK_FACE_MAX_PX
    vars(d).update(overrides)
    return d


def test_plate_shape_keeps_plates_and_drops_bollard_shaped_boxes():
    d = detector()
    assert d._plate_shaped((100, 200, 140, 211), 0.3, FRAME)       # 40x11 plate
    assert not d._plate_shaped((100, 200, 125, 230), 0.9, FRAME)   # 25x30 chevron bollard, even when strong
    # A two-row (motorcycle) plate turned a little: 29x20 = 1.45 passes only when HyperLPR is confident.
    assert d._plate_shaped((100, 200, 129, 220), 0.9, FRAME)
    assert not d._plate_shaped((100, 200, 129, 220), 0.3, FRAME)


def test_height_cap_only_drops_weak_boxes():
    d = detector()
    assert not d._plate_shaped((100, 100, 300, 140), 0.3, FRAME)   # weak and 40 px tall: 8% of the frame
    # A close-up plate near a gate camera is tall too, but HyperLPR scores it high (review: 66x33 at 0.80).
    assert d._plate_shaped((214, 262, 280, 295), 0.8, FRAME)
    # Strong boxes still have a looser cap: 100x51 (10.6%) and an edge-cut 62x78 square were false offline.
    assert not d._plate_shaped((184, 171, 284, 222), 0.8, FRAME)
    assert not d._plate_shaped((578, 190, 640, 268), 0.8, FRAME)


def test_plate_cut_by_the_frame_side_is_exempt_from_the_aspect_rule_only():
    d = detector()
    assert d._plate_shaped((628, 200, 640, 212), 0.3, FRAME)      # 12x12: plate leaving the right side
    assert d._plate_shaped((0, 200, 12, 212), 0.3, FRAME)
    assert not d._plate_shaped((300, 200, 312, 212), 0.3, FRAME)  # same box inside the frame
    assert not d._plate_shaped((610, 100, 640, 140), 0.3, FRAME)  # weak and too tall
    assert not detector(plate_edge_exempt=False)._plate_shaped((628, 200, 640, 212), 0.3, FRAME)


def test_rules_use_source_pixels_for_a_resized_recheck_crop():
    # A recheck crop: 96x96 source pixels at (200, 150) resized to 320, announced by source_view as
    # 0.3 source pixels per view pixel.
    frame = np.zeros((480, 640), np.uint8)
    d = detector()
    with source_view(frame, left=200, top=150, x_scale=0.3, y_scale=0.3):
        place = lite._placement(320, 320)
        assert place == (200, 150, 0.3, 0.3, 640, 480)
        # 40x40 view px = 12x12 source px, touching the crop side (x=0) but not the frame side: not exempt.
        assert not d._plate_shaped((0, 100, 40, 140), 0.3, place)
        # 133x37 view px = 40x11 source px: a plate.
        assert d._plate_shaped((50, 100, 183, 137), 0.3, place)
    assert lite._placement(640, 480) == FRAME


def test_weak_faces_must_be_small_at_a_640_long_side():
    d = detector()
    assert d._face_plausible((0, 0, 20, 20), 0.25, FRAME)
    assert not d._face_plausible((0, 0, 40, 40), 0.25, FRAME)     # weak and big: texture
    assert d._face_plausible((0, 0, 40, 40), 0.35, FRAME)
    four_k = (0, 0, 1.0, 1.0, 3840, 1080)                          # 120 px at 3840 = 20 px at 640
    assert d._face_plausible((0, 0, 120, 120), 0.25, four_k)


@pytest.fixture
def fake_hyperlpr(monkeypatch):
    """CPU stand-in for the HyperLPR session: every white blob in a 320 view is a plate scoring 0.9."""
    import contextlib

    import cv2
    import torch

    calls, min_width = [], [0]  # blobs narrower than min_width view pixels are missed, like tiny plates

    def run(session, tensor, stream, *, timing=None, stage=""):
        calls.append((session, tensor.shape[0]))
        out = np.zeros((tensor.shape[0], 6300, 15), np.float32)
        views = tensor.cpu().numpy()
        for b in range(tensor.shape[0]):
            white = (views[b].min(axis=0) > 0.99).astype(np.uint8)
            count, _, stats, _ = cv2.connectedComponentsWithStats(white)
            for row, (x, y, w, h, _) in enumerate(s for s in stats[1:count] if s[2] >= min_width[0]):
                out[b, row, :5] = (x + w / 2, y + h / 2, w, h, 0.9)
                out[b, row, 13] = 0.9
        return [out]

    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, s: None, raising=False)
    monkeypatch.setattr(lite, "run", run)
    d = detector(plate_tile=960, plate_native_side=1280, stream=None)
    d._plate_session = lambda batch: f"batch{batch}"
    return d, calls, min_width


def frame(width, height, plates):
    import torch

    pixels = np.full((height, width, 3), 40, np.uint8)
    for x1, y1, x2, y2 in plates:
        pixels[y1:y2, x1:x2] = 255
    return torch.from_numpy(pixels)


def test_native_tiles_keep_one_whole_box_for_a_plate_across_a_tile_border(fake_hyperlpr):
    d, calls, min_width = fake_hyperlpr
    boxes = [p.box for p in d._plates(frame(640, 480, [(300, 300, 340, 312)]))]
    # 640x480 = whole view + 6 tiles, run as one padded batch of 8; the tile [160, 480] sees the plate whole.
    assert calls == [("batch8", 8)]
    assert all(b[0] <= 301 and b[2] >= 339 for b in boxes), boxes


def test_plate_wider_than_the_tile_overlap_is_kept_in_pieces(fake_hyperlpr):
    d, calls, min_width = fake_hyperlpr
    # 1280x720: tiles every 240 px, overlap 80 px; a 100 px plate across x=320 is cut in both tiles (review 2),
    # and the whole view shows it only 25 px wide, which this fake (like HyperLPR) misses.
    min_width[0] = 30
    boxes = [p.box for p in d._plates(frame(1280, 720, [(230, 300, 330, 330)]))]
    assert calls == [("batch8", 8), ("batch8", 8)]  # 16 views in two fixed batches
    covered = min(b[0] for b in boxes), max(b[2] for b in boxes)
    assert covered[0] <= 231 and covered[1] >= 329, boxes


def test_large_frames_with_egoblur_use_the_whole_view_only(fake_hyperlpr):
    d, calls, min_width = fake_hyperlpr
    d._plates(frame(3840, 1080, [(1000, 500, 1100, 530)]), gen1=True)
    assert calls == [("batch1", 1)]


def test_iou():
    assert lite._iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert lite._iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    assert lite._iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_zoomed_check_runs_every_crop_in_one_fixed_batch(fake_hyperlpr):
    d, calls, min_width = fake_hyperlpr
    d.plate_accept = lite.PLATE_ACCEPT
    pixels = frame(640, 480, [(300, 300, 340, 312)])
    # A plate is found again in its ~3x crop; the box on plain wall finds nothing there.
    assert d._zoom_confirmed(pixels, [(300, 300, 340, 312), (100, 100, 140, 112)], FRAME) == [True, False]
    assert calls == [("batch8", 8)]
    assert d._zoom_confirmed(pixels, [(300, 300, 340, 312)], FRAME) == [True]
    assert calls[-1] == ("batch1", 1)


def _joint_detector(d, monkeypatch, memory=()):
    """fake_hyperlpr detector made ready for joint detections (kind=None): no faces, no EgoBlur."""
    from collections import deque

    import torch

    monkeypatch.setattr(lite, "upload", lambda rgb, device, timing=None: torch.as_tensor(rgb))
    vars(d).update(gen1=None, device=None, plate_accept=lite.PLATE_ACCEPT, plate_confirm=True, gen1_confirm=0.1,
                   gen1_zoom=True, box_padding=0.15, plate_pad_y=0.15, plate_pad_min_px=3, face_accept=0.3,
                   face_side=960, face_pad=0.25, face_recheck=0, face_retry_side=0,
                   _recent_plates=deque(memory, maxlen=lite.MEMORY_CALLS))
    d._faces = lambda pixels, *, small, side=None: []
    return d


def _centres(found):
    return sorted(round((f.box[0] + f.box[2]) / 2) for f in found)


def test_full_frame_hyperlpr_boxes_need_a_second_opinion(fake_hyperlpr, monkeypatch):
    from vision_shield.detection import Detection

    d, calls, min_width = fake_hyperlpr
    wall = Detection("plate", (100, 100, 140, 112), 0.7)   # e.g. a ribbed wall panel: nothing there when zoomed
    plate = Detection("plate", (300, 300, 340, 312), 0.4)  # a real plate (white blob) without an EgoBlur candidate
    known = Detection("plate", (500, 300, 540, 312), 0.4)  # nothing visible (a plate leaving the frame, say), but
    # accepted two full-frame calls ago
    _joint_detector(d, monkeypatch, memory=[[(502, 301, 541, 312)], []])
    d._plates = lambda pixels, local=False, gen1=False: [wall, plate, known]
    pixels = frame(640, 480, [(300, 300, 340, 312)])
    assert _centres(d.detect_regions(pixels)) == [320, 520]
    assert calls == [("batch8", 8)]  # the wall and the new plate, zoomed together
    assert sorted(d._recent_plates[-1]) == sorted([plate.box, known.box])  # what the next calls will remember
    remembered = [list(call) for call in d._recent_plates]
    # Local rechecks only extend existing tracks (and are zoomed views already): no second opinion, no memory update.
    assert _centres(d.detect_regions(pixels.numpy(), kind="plate", local=True)) == [120, 320, 520]
    assert len(calls) == 1
    # Lookahead discovery on an older full frame (kind="plate"): the rule applies, the memory is read but not written.
    assert _centres(d.detect_regions(pixels, kind="plate")) == [320, 520]
    # A NumPy full frame (software decode) is a full frame too: the wall is dropped, whatever the array type.
    assert _centres(d.detect_regions(pixels.numpy(), kind="plate")) == [320, 520]
    assert [list(call) for call in d._recent_plates] == remembered
    # Off switch: every plate-shaped box is kept as before.
    d.plate_confirm = False
    assert _centres(d.detect_regions(pixels)) == [120, 320, 520]


def test_an_egoblur_candidate_on_the_same_box_is_a_second_opinion(fake_hyperlpr, monkeypatch):
    from vision_shield.detection import Detection

    d, calls, min_width = fake_hyperlpr
    _joint_detector(d, monkeypatch)
    green = Detection("plate", (100, 100, 140, 112), 0.4)  # nothing white there: the zoom alone would drop it

    class Gen1:
        max_side = 1920

        def candidates(self, pixels, kind=None):
            return [Detection("plate", (101, 101, 141, 112), 0.12)]  # weak, but on the same box

    vars(d).update(gen1=Gen1(), gen1_min_side=1, gen1_weak_max_px=lite.GEN1_WEAK_MAX_PX)
    d._plates = lambda pixels, local=False, gen1=False: [green]
    found = d.detect_regions(frame(640, 480, []))
    assert _centres(found) == [120, 121]  # the HyperLPR box, and the weak EgoBlur box HyperLPR agrees with
    assert calls == []  # no zoom needed


def test_plates_over_the_zoom_cap_are_kept_but_not_remembered(fake_hyperlpr, monkeypatch):
    from vision_shield.detection import Detection

    d, calls, min_width = fake_hyperlpr
    _joint_detector(d, monkeypatch)
    vents = [Detection("plate", (10 + 30 * i, 100, 35 + 30 * i, 110), 0.5) for i in range(lite.ZOOM_CAP + 2)]
    d._plates = lambda pixels, local=False, gen1=False: vents
    found = d.detect_regions(frame(640, 480, []))  # the zoom finds nothing on any of them
    assert len(found) == 2 and [f.box[0] for f in found] == [pytest.approx(v.box[0] - 25 * 0.3) for v in vents[-2:]]
    assert d._recent_plates[-1] == []  # so the next call zooms them instead of trusting them
    d._plates = lambda pixels, local=False, gen1=False: vents[-2:]
    assert d.detect_regions(frame(640, 480, [])) == []


def test_plate_memory_forgets_after_a_few_calls_and_on_a_scene_reset(fake_hyperlpr, monkeypatch):
    from vision_shield.detection import Detection

    d, calls, min_width = fake_hyperlpr
    known = Detection("plate", (500, 300, 540, 312), 0.4)
    _joint_detector(d, monkeypatch, memory=[[(502, 301, 541, 312)]])
    pixels = frame(640, 480, [])
    d._plates = lambda pixels, local=False, gen1=False: []
    for _ in range(lite.MEMORY_CALLS):  # calls that see nothing push the old plate out
        d.detect_regions(pixels)
    d._plates = lambda pixels, local=False, gen1=False: [known]
    assert len(d.detect_regions(pixels)) == 0  # remembered no longer: zoomed, nothing there
    assert calls == [("batch1", 1)]
    d._recent_plates.append([known.box])
    d.forget_scene()  # FrameRedactor: cut, gap, size change or a new job
    assert len(d.detect_regions(pixels)) == 0


def test_frame_redactor_tells_the_detector_about_scene_resets():
    from vision_shield.redaction import FrameRedactor

    class Remembering:
        resets = 0

        def detect_regions(self, pixels, kind=None):
            return []

        def forget_scene(self):
            self.resets += 1

    detector = Remembering()
    redactor = FrameRedactor(detector, detection_interval=3, tracking="flow")
    still = np.zeros((120, 160, 3), np.uint8)
    for i in range(3):
        redactor.regions(still, i * 0.04)
    assert detector.resets == 1  # the first frame of a job
    redactor.regions(still, 1.0)  # a gap
    assert detector.resets == 2


def _regions_detector(monkeypatch, faces=(), gen1=(), face_side=960):
    """detect_regions with stand-ins for upload, YOLO, HyperLPR and EgoBlur (CPU tensors, no models)."""
    from collections import deque

    import torch

    from vision_shield.detection import Detection

    monkeypatch.setattr(lite, "upload", lambda rgb, device, timing=None: rgb)
    d = detector(device=None, face_side=face_side, face_accept=0.2, plate_accept=0.25, box_padding=0.15,
                 plate_pad_y=0.15, plate_pad_min_px=3, face_pad=0.25, gen1_min_side=1, gen1_confirm=0.1,
                 gen1_zoom=True, gen1_weak_max_px=lite.GEN1_WEAK_MAX_PX, face_recheck=lite.FACE_RECHECK,
                 face_retry_side=lite.LOCAL_FACE_RETRY_SIDE, plate_confirm=True,
                 _recent_plates=deque(maxlen=lite.MEMORY_CALLS))
    full_faces, d.face_calls = list(faces), []

    def fake_faces(pixels, *, small, side=None):
        d.face_calls.append(side or (lite.LOCAL_FACE_SIDE if small else face_side))
        if not small:
            return full_faces
        # Local crops: every white blob is a face scoring 0.9 (crop coordinates).
        import cv2

        white = (np.asarray(pixels).min(axis=2) > 250).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(white)
        return [Detection("face", (float(x), float(y), float(x + w), float(y + h)), 0.9)
                for x, y, w, h, _ in stats[1:count]]

    class Gen1:
        max_side = 1920

        def candidates(self, pixels, kind=None):
            return list(gen1)

    d._faces = fake_faces
    d._plates = lambda pixels, local=False, gen1=False: []
    d._zoom_confirmed = lambda pixels, boxes, place: [True] * len(boxes)  # zoom agrees with everything
    d.gen1 = Gen1()
    return d, torch


def test_weak_egoblur_plates_must_be_small_in_egoblur_input(monkeypatch):
    from vision_shield.detection import Detection

    sign = Detection("plate", (1464, 409, 1555, 448), 0.15)    # 4K shop sign: 39 px = 19.5 px in the 1920 input
    plate = Detection("plate", (922, 578, 936, 587), 0.15)     # distant 4K plate: 9 px = 4.5 px
    near = Detection("plate", (2000, 700, 2050, 724), 0.16)    # 24 source px = 12 px in the 1920 input: kept
    strong = Detection("plate", (1464, 409, 1555, 448), 0.6)   # the cap is for weak boxes only
    d, torch = _regions_detector(monkeypatch, gen1=[sign, plate, near, strong])
    boxes = d.detect_regions(torch.zeros((1080, 3840, 3), dtype=torch.uint8))
    assert sorted(b.score for b in boxes) == [0.15, 0.16, 0.6]
    assert all(b.box[1] > 500 for b in boxes if b.score < 0.3)
    # 640x480: EgoBlur sees the frame 1:1, so the same cap is 16 source px (weak real plates there were <= 13.6 px).
    tall, small = Detection("plate", (100, 100, 140, 120), 0.2), Detection("plate", (300, 300, 340, 313), 0.2)
    d, torch = _regions_detector(monkeypatch, gen1=[tall, small])
    assert [b.score for b in d.detect_regions(torch.zeros((480, 640, 3), dtype=torch.uint8))] == [0.2]
    d.gen1_weak_max_px = 0
    assert len(d.detect_regions(torch.zeros((480, 640, 3), dtype=torch.uint8))) == 2


def test_doubtful_faces_on_shrunk_frames_need_a_native_recheck(monkeypatch):
    from vision_shield.detection import Detection

    wheel = Detection("face", (1844, 566, 1882, 612), 0.21)    # 4K bus wheel: nothing face-like at native size
    person = Detection("face", (500, 500, 540, 545), 0.25)     # weak but real: white blob = the crop finds a face
    sure = Detection("face", (2000, 500, 2040, 545), 0.8)      # strong faces are not rechecked
    d, torch = _regions_detector(monkeypatch, faces=[wheel, person, sure])
    pixels = torch.zeros((1080, 3840, 3), dtype=torch.uint8)
    pixels[505:540, 505:535] = 255
    kept = sorted(b.score for b in d.detect_regions(pixels, kind="face"))
    assert kept == [0.25, 0.8]
    # Frames the face model sees at full size (long side <= lite_face_side) keep the old behaviour.
    d, torch = _regions_detector(monkeypatch, faces=[Detection("face", (100, 100, 120, 124), 0.21)])
    assert len(d.detect_regions(torch.zeros((268, 960, 3), dtype=torch.uint8), kind="face")) == 1


def test_face_recheck_retries_at_320_when_160_misses_the_tracked_face(monkeypatch):
    from vision_shield.detection import Detection

    d, torch = _regions_detector(monkeypatch)
    front = Detection("face", (10, 10, 40, 40), 0.9)           # the face in front, off the crop centre
    hidden = Detection("face", (45, 40, 75, 75), 0.3)          # the tracked, half-hidden face at the centre (60, 60)

    def faces(pixels, *, small, side=None):
        d.face_calls.append(side)
        return [front] if side is None else [front, hidden]   # only the 320 view sees the hidden face

    d._faces = faces
    crop = np.zeros((120, 120, 3), np.uint8)                   # rechecks pass CPU crops and say local=True
    found = d.detect_regions(crop, kind="face", local=True)
    assert d.face_calls == [None, lite.LOCAL_FACE_RETRY_SIDE]
    assert len(found) == 2                                     # the front face is not added twice
    # A 160 view that already covers the centre needs no retry; neither do full frames or the off switch.
    d.face_calls.clear()
    d._faces = lambda pixels, *, small, side=None: d.face_calls.append(side) or [hidden]
    d.detect_regions(crop, kind="face", local=True)
    assert d.face_calls == [None]
    d._faces = faces
    for full_frame in (torch.zeros((120, 120, 3), dtype=torch.uint8), crop):  # CUDA tensor or NumPy alike
        d.face_calls.clear()
        d.detect_regions(full_frame, kind="face")
        assert d.face_calls == [None]
    d.face_calls.clear()
    d.face_retry_side = 0
    assert len(d.detect_regions(crop, kind="face", local=True)) == 1
    assert d.face_calls == [None]


@pytest.fixture
def strategy(fake_hyperlpr, monkeypatch):
    """The real detect_regions with CPU stand-ins for the sessions and EgoBlur; `calls` lists every model view in order:
    ("face", height, width), ("batchN", N) for HyperLPR, ("gen1", frame shape) and ("zoom", boxes) before its batch."""
    from collections import deque
    from types import SimpleNamespace

    import torch

    d, calls, _ = fake_hyperlpr
    hyperlpr, upload, zoom = lite.run, lite.upload, d._zoom_confirmed

    def run(session, tensor, stream, *, timing=None, stage=""):
        if session[0] != "face":
            return hyperlpr(session, tensor, stream, timing=timing, stage=stage)
        calls.append(session)
        return [np.zeros((1, 20, 4), np.float32)]  # no faces

    class Gen1:
        max_side = 1920

        def candidates(self, pixels, kind=None):
            calls.append(("gen1", tuple(pixels.shape)))
            return []

    monkeypatch.setattr(lite, "run", run)
    # NumPy takes the real upload (onto the CPU here); a CPU tensor stands for a decoded CUDA frame.
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(lite, "upload", lambda rgb, device, timing=None: rgb if isinstance(rgb, torch.Tensor)
                        else upload(rgb, torch.device("cpu"), timing=timing))
    vars(d).update(device=None, gen1=Gen1(), gen1_min_side=1, gen1_confirm=0.1, gen1_zoom=True,
                   gen1_weak_max_px=lite.GEN1_WEAK_MAX_PX, plate_accept=lite.PLATE_ACCEPT, plate_confirm=True,
                   box_padding=0.15, plate_pad_y=0.15, plate_pad_min_px=3, face_accept=0.3, face_propose=0.25,
                   face_side=960, face_pad=0.25, face_recheck=lite.FACE_RECHECK,
                   face_retry_side=lite.LOCAL_FACE_RETRY_SIDE, _recent_plates=deque(maxlen=lite.MEMORY_CALLS))
    d._face_session = lambda height, width: ("face", height, width)
    d._zoom_confirmed = lambda pixels, boxes, place: calls.append(("zoom", len(boxes))) or zoom(pixels, boxes, place)
    return d, calls


PLATE = (300, 300, 340, 312)
# 640x480 as a full frame: faces at the native 640 side, HyperLPR on the whole view + 6 native tiles, EgoBlur, and a
# zoomed second opinion for the three views' boxes of the one plate (nothing else vouches for it).
FULL_FRAME = [("face", 480, 640), ("batch8", 8), ("gen1", (480, 640, 3)), ("zoom", 3), ("batch8", 8)]


def test_numpy_and_tensor_full_frames_take_the_same_full_frame_strategy(strategy):
    d, calls = strategy
    pixels = frame(640, 480, [PLATE])
    results = []
    for full_frame in (pixels, pixels.numpy()):  # hardware decode hands over CUDA tensors, software decode NumPy
        calls.clear()
        d.forget_scene()
        found = d.detect_regions(full_frame)
        assert calls == FULL_FRAME
        assert len(d._recent_plates) == 1 and len(d._recent_plates[0]) == 3  # confirmed and remembered
        results.append(found)
    assert results[0] == results[1] and {r.kind for r in results[0]} == {"plate"}
    # Plain detect() (image jobs): a full frame as well, and a lone picture, so it starts without plate memory.
    calls.clear()
    assert d.detect(pixels.numpy()) == [r.box for r in results[0]]
    assert calls == FULL_FRAME and len(d._recent_plates) == 1


def test_only_frame_redactor_rechecks_take_the_local_strategy(strategy):
    from vision_shield.redaction import FrameRedactor

    d, calls = strategy
    pixels = frame(640, 480, [PLATE]).numpy()  # software decode: FrameRedactor only ever sees NumPy
    redactor = FrameRedactor(d)
    boxes = redactor.regions(pixels, 0.0)
    assert calls == FULL_FRAME
    assert len(boxes) == 1 and boxes[0][0] < PLATE[0] and boxes[0][2] > PLATE[2]
    remembered = [list(call) for call in d._recent_plates]
    # The recheck crop (120x120 around the track, resized to 320): one HyperLPR view, no EgoBlur, no second opinion.
    calls.clear()
    confirmed = redactor._recheck(pixels, boxes[0], "plate")
    assert calls == [("batch1", 1)]
    assert confirmed is not None and confirmed[0] < PLATE[0] and confirmed[2] > PLATE[2]
    # A face recheck: the 160 local side, then the 320 retry because nothing was found at the crop centre.
    calls.clear()
    assert redactor._recheck(pixels, (300.0, 290.0, 340.0, 330.0), "face") is None
    assert calls == [("face", 160, 160), ("face", 320, 320)]
    assert [list(call) for call in d._recent_plates] == remembered  # rechecks never write the plate memory


def test_face_hold_keeps_an_unconfirmed_face_longer_and_plates_unchanged(monkeypatch):
    from vision_shield.detection import Detection
    from vision_shield.redaction import FrameRedactor

    class Scripted:
        def __init__(self, script, **attrs):
            self.script = list(script)
            vars(self).update(attrs)

        def detect_regions(self, pixels, kind=None):
            return (self.script.pop(0) if self.script else []) if kind is None else []

    frames = [np.random.default_rng(0).integers(0, 255, (120, 160, 3), np.uint8)] * 6
    # Tracking and rechecks fail, so only the hold keeps a track alive.
    monkeypatch.setattr(FrameRedactor, "_flow", lambda self, gray, box, reference=None: None)
    monkeypatch.setattr(FrameRedactor, "_follow", lambda self, gray, box, reference=None: None)
    monkeypatch.setattr(FrameRedactor, "_recheck", lambda self, pixels, box, kind="", gray=None: None)
    for kind, hold, expect in (("face", 0.2, False), ("face", 0.5, True), ("plate", 0.5, False)):
        scripted = Scripted([[Detection(kind, (60, 30, 80, 55), 0.5)]], face_hold_seconds=hold)
        redactor = FrameRedactor(scripted, detection_interval=3, tracking="flow")
        out = [redactor.regions(p, i * 0.067) for i, p in enumerate(frames)]
        assert bool(out[4]) is expect, (kind, hold)
