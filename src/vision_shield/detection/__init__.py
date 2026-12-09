"""Shared frame contract and explicit quality/lightweight/legacy model selection."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Detection:
    kind: str
    box: tuple[float, float, float, float]
    score: float


class Detector(Protocol):
    def detect(self, rgb: np.ndarray) -> list[tuple[float, float, float, float]]: ...


def load_detector(config: dict) -> Detector:
    detector = _load_detector(config)
    _apply_threads(config, getattr(detector, "cpu_threads", None))
    return detector


def _apply_threads(config: dict, fixed: int | None = None) -> None:
    """Constructors keep their calibrated defaults; explicit settings win afterwards for this process.

    A backend may pin its own count (lite: GPU-only inference, one thread each)."""
    import sys

    import cv2

    cv2.setNumThreads(fixed or int(config.get("opencv_threads") or 2))
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(fixed or int(config.get("inference_threads") or 4))


def _load_detector(config: dict) -> Detector:
    if config["detection_backend"] in {"quality", "quality_yolo"}:
        from vision_shield.detection.quality import Detector as QualityDetector
        return QualityDetector(config)
    if config["detection_backend"] == "lite":
        from vision_shield.detection.lite import Detector as LiteDetector
        return LiteDetector(config)
    if config["detection_backend"] == "fast":
        from vision_shield.detection.fast import Detector as FastDetector
        return FastDetector(config)
    if config["detection_backend"] == "cpu":
        from vision_shield.detection.cpu import Detector as Implementation
    elif config["detection_backend"] == "egoblur":
        from vision_shield.detection.egoblur import Detector as Implementation
        return Implementation(config["face_model_path"], config["plate_model_path"],
                              config["detection_max_side"], config["detection_box_padding"],
                              device=config.get("inference_device", "cpu"))
    else:
        raise ValueError("Unsupported detection backend")
    return Implementation(config["face_model_path"], config["plate_model_path"],
                          config["detection_max_side"], config["detection_box_padding"])
