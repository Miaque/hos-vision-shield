"""fast CPU backend selection, thread settings and confirmation rules (no real weights needed)."""

import pytest
from pydantic import ValidationError

from vision_shield.config import Settings
from vision_shield.detection import Detection


def test_fast_backend_is_cpu_only_and_thread_settings_are_bounded():
    assert Settings(_env_file=None, detection_backend="fast").detection_backend == "fast"
    with pytest.raises(ValidationError):
        Settings(_env_file=None, detection_backend="fast", inference_device="cuda")
    defaults = Settings(_env_file=None)
    assert (defaults.inference_threads, defaults.opencv_threads) == (4, 2)
    for values in ({"inference_threads": 0}, {"opencv_threads": 0}, {"inference_threads": 65}):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **values)


def test_load_detector_applies_thread_settings_after_construction(monkeypatch):
    import cv2
    import torch

    from vision_shield.detection import cpu, load_detector

    monkeypatch.setattr(cpu, "Detector", lambda *args: object())
    calls = []
    monkeypatch.setattr(cv2, "setNumThreads", lambda n: calls.append(("cv2", n)))
    monkeypatch.setattr(torch, "set_num_threads", lambda n: calls.append(("torch", n)))
    config = Settings(_env_file=None, detection_backend="cpu", inference_threads=3, opencv_threads=1)
    load_detector(config.model_dump())
    assert ("cv2", 1) in calls and ("torch", 3) in calls


class _Faces:
    def __init__(self, detections):
        self.detections = detections

    def candidates(self, rgb, *, kind=None, full_frame=True):
        return [d for d in self.detections if kind in (None, d.kind)]


def _detector(primary, detail, confirm=False):
    import numpy as np

    from vision_shield.detection.fast import Detector

    detector = Detector.__new__(Detector)
    detector.max_side, detector.box_padding, detector.inference_device = 1280, 0.0, "cpu"
    detector.primary, detector.detail = _Faces(primary), _Faces(detail)
    detector.unconfirmed_plate_boxes, detector.has_unconfirmed_plates = (), False
    detector._confirmed = lambda *args, **kwargs: confirm
    detector.plate_needs_work = lambda *args: True
    return detector, np.zeros((400, 400, 3), dtype=np.uint8)


def test_strong_candidates_are_kept_and_weak_ones_need_a_local_recheck():
    strong_face = Detection("face", (10, 10, 60, 60), 0.8)
    weak_face = Detection("face", (100, 100, 150, 150), 0.3)
    strong_plate = Detection("plate", (10, 300, 90, 330), 0.6)
    weak_plate = Detection("plate", (200, 300, 280, 330), 0.3)
    detector, rgb = _detector([strong_face, weak_face], [strong_plate, weak_plate], confirm=False)
    kept = {(d.kind, d.box) for d in detector.detect_regions(rgb)}
    assert kept == {("face", strong_face.box), ("plate", strong_plate.box)}
    assert detector.unconfirmed_plate_boxes == (weak_plate.box,)

    detector, rgb = _detector([strong_face, weak_face], [strong_plate, weak_plate], confirm=True)
    assert {d.box for d in detector.detect_regions(rgb)} == {strong_face.box, weak_face.box,
                                                             strong_plate.box, weak_plate.box}
    assert detector.unconfirmed_plate_boxes == ()


def test_tiny_weak_faces_are_not_rechecked_and_masks_are_padded_inside_the_frame():
    tiny = Detection("face", (10, 10, 25, 25), 0.3)
    edge = Detection("face", (0, 0, 40, 40), 0.9)
    detector, rgb = _detector([tiny, edge], [], confirm=True)
    detector.box_padding = 0.15
    boxes = detector.detect_regions(rgb)
    assert [d.score for d in boxes] == [0.9]
    assert boxes[0].box == (0, 0, 46.0, 46.0)


def test_face_only_and_plate_only_requests_skip_the_other_model():
    face = Detection("face", (10, 10, 60, 60), 0.8)
    plate = Detection("plate", (10, 300, 90, 330), 0.6)
    detector, rgb = _detector([face], [plate])
    assert [d.kind for d in detector.detect_regions(rgb, kind="face")] == ["face"]
    assert [d.kind for d in detector.detect_regions(rgb, kind="plate")] == ["plate"]
