"""Blink detection with the Eye Aspect Ratio (Soukupova & Cech, 2016)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

# MediaPipe Face Mesh indices, ordered p1..p6 as in the EAR paper:
# p1/p4 = eye corners, (p2, p6) and (p3, p5) = upper/lower lid pairs.
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)


@dataclass
class BlinkResult:
    ear: list[float] = field(default_factory=list)  # NaN where no face
    blink_frames: list[tuple[int, int]] = field(default_factory=list)  # (start, end) inclusive
    blink_count: int = 0
    blinks_per_min: float = float("nan")
    mean_blink_ms: float = float("nan")
    duration_sec: float = 0.0

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("ear")
        return d


def eye_aspect_ratio(eye: np.ndarray) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|) for a (6, 2) array of eye points."""
    p1, p2, p3, p4, p5, p6 = eye
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal < 1e-6:
        return float("nan")
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * horizontal))


def ear_from_landmarks(points: np.ndarray) -> float:
    """Mean EAR of both eyes from (478, 2) Face Mesh landmarks."""
    left = eye_aspect_ratio(points[list(LEFT_EYE)])
    right = eye_aspect_ratio(points[list(RIGHT_EYE)])
    return float(np.nanmean([left, right]))


def detect_blinks(ear: np.ndarray, threshold: float, min_consec: int) -> list[tuple[int, int]]:
    """Runs of at least ``min_consec`` frames with EAR below ``threshold``. NaN breaks a run."""
    blinks, start = [], None
    for i, value in enumerate(ear):
        closed = not np.isnan(value) and value < threshold
        if closed and start is None:
            start = i
        elif not closed and start is not None:
            if i - start >= min_consec:
                blinks.append((start, i - 1))
            start = None
    if start is not None and len(ear) - start >= min_consec:
        blinks.append((start, len(ear) - 1))
    return blinks


def analyze_blinks(
    landmarks: list[np.ndarray | None], fps: float, threshold: float = 0.21, min_consec: int = 2
) -> BlinkResult:
    """EAR series, blink events, blinks/min and mean blink duration for a landmark track."""
    ear = np.array([np.nan if p is None else ear_from_landmarks(p) for p in landmarks])
    blinks = detect_blinks(ear, threshold, min_consec)
    face_sec = float(np.sum(~np.isnan(ear))) / fps if fps > 0 else 0.0
    rate = len(blinks) / (face_sec / 60.0) if face_sec > 0 else float("nan")
    durations = [(e - s + 1) / fps * 1000.0 for s, e in blinks] if fps > 0 else []
    return BlinkResult(
        ear=ear.tolist(),
        blink_frames=blinks,
        blink_count=len(blinks),
        blinks_per_min=float(rate),
        mean_blink_ms=float(np.mean(durations)) if durations else float("nan"),
        duration_sec=face_sec,
    )
