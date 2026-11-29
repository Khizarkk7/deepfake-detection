"""MediaPipe Face Mesh landmarks over full-frame-rate video."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class LandmarkTrack:
    """Per-frame landmarks (pixel coords) for a video; ``None`` where no face was found."""

    points: list[np.ndarray | None] = field(default_factory=list)  # each (478, 2) float32
    rgb_trace: list[np.ndarray | None] = field(default_factory=list)  # mean skin RGB per frame
    frames: list[np.ndarray] = field(default_factory=list)  # only filled if keep_frames=True
    fps: float = 0.0

    @property
    def n_frames(self) -> int:
        return len(self.points)

    @property
    def face_ratio(self) -> float:
        return sum(p is not None for p in self.points) / max(1, self.n_frames)

    @property
    def duration_sec(self) -> float:
        return self.n_frames / self.fps if self.fps > 0 else 0.0


def iter_video_frames(
    video_path: str | Path, resize_width: int | None = None, max_seconds: float | None = None
) -> Iterator[tuple[np.ndarray, float]]:
    """Yield ``(rgb_frame, fps)`` for every frame, optionally downscaled and time-limited."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    limit = int(max_seconds * fps) if max_seconds else None
    i = 0
    try:
        while limit is None or i < limit:
            ok, frame = cap.read()
            if not ok:
                break
            if resize_width and frame.shape[1] > resize_width:
                h = int(round(frame.shape[0] * resize_width / frame.shape[1]))
                frame = cv2.resize(frame, (resize_width, h), interpolation=cv2.INTER_AREA)
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), fps
            i += 1
    finally:
        cap.release()


class FaceMeshTracker:
    """Wraps ``mediapipe.solutions.face_mesh`` in video (tracking) mode."""

    def __init__(self, min_detection_confidence: float = 0.5) -> None:
        import mediapipe as mp  # heavy import, keep lazy

        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )

    def landmarks(self, rgb: np.ndarray) -> np.ndarray | None:
        """(478, 2) pixel coordinates for the first face, or ``None``."""
        result = self._mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None
        h, w = rgb.shape[:2]
        lm = result.multi_face_landmarks[0].landmark
        return np.array([(p.x * w, p.y * h) for p in lm], dtype=np.float32)

    def close(self) -> None:
        self._mesh.close()

    def __enter__(self) -> "FaceMeshTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def track_video(
    video_path: str | Path,
    resize_width: int = 640,
    max_seconds: float | None = 60,
    keep_frames: bool = False,
) -> LandmarkTrack:
    """Run Face Mesh on every frame; the skin RGB for rPPG is taken on the fly, so frames are
    not kept in memory unless ``keep_frames`` (a 60 s clip would otherwise need ~1 GB)."""
    from src.physio.rppg import roi_mean_rgb

    track = LandmarkTrack()
    with FaceMeshTracker() as tracker:
        for rgb, fps in iter_video_frames(video_path, resize_width, max_seconds):
            track.fps = fps
            pts = tracker.landmarks(rgb)
            track.points.append(pts)
            track.rgb_trace.append(None if pts is None else roi_mean_rgb(rgb, pts))
            if keep_frames:
                track.frames.append(rgb)
    return track
