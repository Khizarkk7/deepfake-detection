"""Frame sampling from video files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

try:  # decord is faster but only available on Linux (Kaggle)
    import decord  # type: ignore

    _HAS_DECORD = True
except ImportError:  # pragma: no cover - depends on platform
    _HAS_DECORD = False


@dataclass
class SampledFrames:
    """Frames sampled from a video, in RGB uint8 (H, W, 3)."""

    frames: list[np.ndarray] = field(default_factory=list)
    indices: list[int] = field(default_factory=list)
    fps: float = 0.0
    total_frames: int = 0

    @property
    def timestamps(self) -> list[float]:
        """Time in seconds of each sampled frame."""
        return [i / self.fps if self.fps > 0 else 0.0 for i in self.indices]


def _target_indices(total: int, step: int, max_frames: int | None) -> list[int]:
    idx = list(range(0, total, max(1, step)))
    return idx[:max_frames] if max_frames else idx


def sample_frames(
    video_path: str | Path,
    step: int = 10,
    max_frames: int | None = 32,
    backend: str = "auto",
) -> SampledFrames:
    """Read every ``step``-th frame of a video.

    Args:
        video_path: Path to an MP4/AVI file.
        step: Keep one frame out of every ``step``.
        max_frames: Upper limit on returned frames (``None`` = no limit).
        backend: ``"auto"`` (decord if installed, else OpenCV), ``"decord"`` or ``"opencv"``.

    Returns:
        :class:`SampledFrames` with RGB frames and their original indices.

    Raises:
        FileNotFoundError: If the file does not exist.
        IOError: If the video cannot be opened.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    use_decord = backend == "decord" or (backend == "auto" and _HAS_DECORD)
    if use_decord:
        vr = decord.VideoReader(str(video_path))
        total = len(vr)
        idx = _target_indices(total, step, max_frames)
        frames = list(vr.get_batch(idx).asnumpy()) if idx else []
        return SampledFrames(frames, idx, float(vr.get_avg_fps()), total)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    reported_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    result = SampledFrames(fps=fps)
    i = 0
    try:
        while True:
            ok = cap.grab()  # grab() skips decoding frames we don't keep
            if not ok:
                break
            if i % max(1, step) == 0:
                ok, frame = cap.retrieve()
                if ok:
                    result.frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    result.indices.append(i)
                    if max_frames and len(result.frames) >= max_frames:
                        i += 1
                        break
            i += 1
    finally:
        cap.release()
    result.total_frames = reported_total or i
    return result
