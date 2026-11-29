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
    """Face Mesh on a crop around the face, so small/distant faces still get landmarks.

    Face Mesh's own detector only finds close-up faces (DFDC faces are ~6% of frame width).
    So: locate the face with MediaPipe's full-range detector (or reuse the previous frame's
    landmarks), crop it with ``margin``, run Face Mesh on the crop, map points back.
    """

    def __init__(self, min_detection_confidence: float = 0.5, margin: float = 0.6) -> None:
        import mediapipe as mp  # heavy import, keep lazy

        self.margin = margin
        self._detector = mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=min_detection_confidence
        )
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )
        self._prev: np.ndarray | None = None

    def _face_box(self, rgb: np.ndarray) -> tuple[float, float, float, float] | None:
        """(x0, y0, x1, y1) in pixels: previous landmarks' extent, else a fresh detection."""
        h, w = rgb.shape[:2]
        if self._prev is not None:
            x0, y0 = self._prev.min(0)
            x1, y1 = self._prev.max(0)
            return float(x0), float(y0), float(x1), float(y1)
        res = self._detector.process(rgb)
        if not res.detections:
            return None
        best = max(res.detections, key=lambda d: d.score[0])
        b = best.location_data.relative_bounding_box
        return b.xmin * w, b.ymin * h, (b.xmin + b.width) * w, (b.ymin + b.height) * h

    def landmarks(self, rgb: np.ndarray) -> np.ndarray | None:
        """(478, 2) pixel coordinates (full frame) for the main face, or ``None``."""
        box = self._face_box(rgb)
        if box is None:
            return None
        h, w = rgb.shape[:2]
        x0, y0, x1, y1 = box
        side = max(x1 - x0, y1 - y0) * (1.0 + 2.0 * self.margin)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        ax, ay = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        bx, by = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
        if bx - ax < 16 or by - ay < 16:
            self._prev = None
            return None
        crop = np.ascontiguousarray(rgb[ay:by, ax:bx])
        result = self._mesh.process(crop)
        if not result.multi_face_landmarks:
            self._prev = None  # lost the face: re-detect on the next frame
            return None
        ch, cw = crop.shape[:2]
        lm = result.multi_face_landmarks[0].landmark
        pts = np.array([(ax + p.x * cw, ay + p.y * ch) for p in lm], dtype=np.float32)
        self._prev = pts
        return pts

    def close(self) -> None:
        self._mesh.close()
        self._detector.close()

    def __enter__(self) -> "FaceMeshTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def track_video(
    video_path: str | Path,
    resize_width: int = 640,
    max_seconds: float | None = 60,
    keep_frames: bool = False,
    margin: float = 0.6,
) -> LandmarkTrack:
    """Run Face Mesh on every frame; the skin RGB for rPPG is taken on the fly, so frames are
    not kept in memory unless ``keep_frames`` (a 60 s clip would otherwise need ~1 GB)."""
    from src.physio.rppg import roi_mean_rgb

    track = LandmarkTrack()
    with FaceMeshTracker(margin=margin) as tracker:
        for rgb, fps in iter_video_frames(video_path, resize_width, max_seconds):
            track.fps = fps
            pts = tracker.landmarks(rgb)
            track.points.append(pts)
            track.rgb_trace.append(None if pts is None else roi_mean_rgb(rgb, pts))
            if keep_frames:
                track.frames.append(rgb)
    return track
