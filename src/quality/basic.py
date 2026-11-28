"""Input quality scoring: sharpness, exposure and face size -> one score in [0, 1].

A low score means the visual/physiological evidence is unreliable, which the decision rule
turns into UNCERTAIN.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class QualityScore:
    """Overall quality and its components (all in [0, 1]) plus the raw measurements."""

    score: float
    blur: float
    brightness: float
    face_size: float
    laplacian_var: float
    mean_brightness: float
    face_px: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def laplacian_variance(image: np.ndarray) -> float:
    """Sharpness: variance of the Laplacian (low = blurry)."""
    return float(cv2.Laplacian(_to_gray(image), cv2.CV_64F).var())


def brightness_score(mean_gray: float, good_range: tuple[float, float]) -> float:
    """1.0 inside ``good_range``; falls linearly to 0 at pure black (0) or pure white (255)."""
    lo, hi = good_range
    if mean_gray < lo:
        return float(max(0.0, mean_gray / lo))
    if mean_gray > hi:
        return float(max(0.0, (255.0 - mean_gray) / (255.0 - hi)))
    return 1.0


def score_quality(image: np.ndarray, quality_cfg, face_px: float | None = None) -> QualityScore:
    """Score an RGB uint8 image (ideally the face crop).

    Args:
        image: RGB (or gray) uint8 array.
        quality_cfg: The ``quality`` config section.
        face_px: Side length of the detected face box in the *original* frame; ``None`` if
            unknown (the face-size component is then treated as fine).
    """
    lap = laplacian_variance(image)
    mean_gray = float(_to_gray(image).mean())
    blur = float(min(1.0, lap / quality_cfg["blur_var_good"]))
    bright = brightness_score(mean_gray, tuple(quality_cfg["brightness_range"]))
    size = 1.0 if face_px is None else float(min(1.0, face_px / quality_cfg["min_face_px"]))
    w = quality_cfg["weights"]
    total = (w["blur"] * blur + w["brightness"] * bright + w["face_size"] * size) / (
        w["blur"] + w["brightness"] + w["face_size"]
    )
    return QualityScore(round(total, 4), blur, bright, size, lap, mean_gray, face_px)
