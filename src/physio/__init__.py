"""Physiological branch: Face Mesh landmarks, blink (EAR) and rPPG pulse."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.physio.blink import BlinkResult, analyze_blinks
from src.physio.landmarks import LandmarkTrack, track_video
from src.physio.rppg import PulseResult, analyze_pulse, fill_gaps, pulse_from_trace


@dataclass
class PhysioResult:
    blink: BlinkResult
    pulse: PulseResult
    face_ratio: float
    fps: float
    n_frames: int

    def summary(self) -> dict:
        return {
            "face_ratio": round(self.face_ratio, 3),
            "fps": self.fps,
            "n_frames": self.n_frames,
            "blink": self.blink.summary(),
            "pulse": self.pulse.summary(),
        }


def analyze_physio(video_path: str | Path, physio_cfg) -> PhysioResult:
    """Track landmarks on every frame, then compute blink and pulse features."""
    track: LandmarkTrack = track_video(
        video_path,
        physio_cfg["resize_width"],
        physio_cfg["max_seconds"],
        margin=physio_cfg.get("detector_margin", 0.6),
    )
    b = physio_cfg["blink"]
    blink = analyze_blinks(track.points, track.fps, b["ear_threshold"], b["min_consec_frames"])
    if track.face_ratio < physio_cfg["min_face_frames_ratio"]:
        pulse = PulseResult(
            fps=track.fps, reason=f"face found in only {track.face_ratio:.0%} of frames"
        )
    else:
        pulse = pulse_from_trace(fill_gaps(track.rgb_trace), track.fps, physio_cfg["rppg"])
    return PhysioResult(blink, pulse, track.face_ratio, track.fps, track.n_frames)


__all__ = ["PhysioResult", "analyze_physio", "analyze_blinks", "analyze_pulse", "track_video"]
