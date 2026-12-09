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
