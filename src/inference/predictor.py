"""End-to-end inference: image / video -> decision + evidence (heatmaps, timeline, physio)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from src.data.augment import build_eval_transform
from src.data.frames import sample_frames
from src.inference.decision import UNCERTAIN, Decision, decide
from src.quality import score_quality
from src.utils import get_device, load_config, resolve_path


@dataclass
class ImageResult:
    decision: Decision
    p_fake: float
    quality: dict | None
    face_found: bool
    face_box: tuple[int, int, int, int] | None = None
    face_crop: np.ndarray | None = None  # RGB uint8
    heatmap_overlay: np.ndarray | None = None  # RGB uint8

    def to_dict(self) -> dict:
        return {
            "decision": self.decision.to_dict(),
            "p_fake": self.p_fake,
            "quality": self.quality,
            "face_found": self.face_found,
            "face_box": self.face_box,
        }


@dataclass
class VideoResult:
    decision: Decision
    p_fake: float
    quality: float | None
    face_ratio: float
    fps: float
    duration_sec: float
    times: list[float] = field(default_factory=list)  # seconds, frames with a face
    frame_scores: list[float] = field(default_factory=list)  # P(fake) per sampled frame
    top_frames: list[dict] = field(default_factory=list)  # {"time", "p_fake", "overlay"}
    physio: object | None = None  # src.physio.PhysioResult

    def to_dict(self) -> dict:
        return {
            "decision": self.decision.to_dict(),
            "p_fake": self.p_fake,
            "quality": self.quality,
            "face_ratio": self.face_ratio,
            "fps": self.fps,
            "duration_sec": self.duration_sec,
            "n_scored_frames": len(self.frame_scores),
            "timeline": [
                {"t": round(t, 3), "p_fake": round(p, 4)}
                for t, p in zip(self.times, self.frame_scores)
            ],
            "top_frames": [{"time": f["time"], "p_fake": f["p_fake"]} for f in self.top_frames],
            "physio": self.physio.summary() if self.physio is not None else None,
        }


def _uncertain(reason: str, p_fake: float = float("nan"), quality: float | None = None) -> Decision:
    return Decision(UNCERTAIN, 0.0, p_fake, quality, reason)


class Predictor:
    """Loads the model, face detector and Grad-CAM once; reuse for many predictions.

    ``model``/``detector`` can be injected (tests, or sharing between Streamlit sessions).
    """

    def __init__(
        self,
        cfg=None,
        weights: str | Path | None = None,
        device: str | torch.device | None = None,
        model=None,
        detector=None,
        enable_gradcam: bool = True,
    ) -> None:
        self.cfg = cfg or load_config()
        self.device = torch.device(device) if device else get_device(self.cfg.inference.device)
        if model is None:
            from src.visual.model import load_model

            weights = (
                weights or resolve_path(self.cfg.paths.models_dir) / self.cfg.model.weights_file
            )
            if not Path(weights).exists():
                raise FileNotFoundError(
                    f"Model weights not found at {weights}. Train on Kaggle and copy "
                    f"image_model.pt into models/."
                )
            model, _ = load_model(weights, self.device)
        self.model = model.to(self.device).eval()
        if detector is None:
            from src.data.faces import FaceDetector

            d = self.cfg.data
            detector = FaceDetector(
                d.image_size, d.face_margin, d.min_face_size, device=self.device
            )
        self.detector = detector
        self.transform = build_eval_transform(self.cfg.data.image_size)
        self._cam = None
        if enable_gradcam:
            from src.visual.gradcam import FakeGradCAM

            self._cam = FakeGradCAM(self.model)

    # ------------------------------------------------------------------ helpers
    def _to_tensor(self, crops: list[np.ndarray]) -> torch.Tensor:
        return torch.stack([self.transform(Image.fromarray(c)) for c in crops]).to(self.device)

    @torch.no_grad()
    def score_crops(self, crops: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        """P(fake) for a list of RGB face crops."""
        out = []
        for i in range(0, len(crops), batch_size):
            logits = self.model(self._to_tensor(crops[i : i + batch_size])).squeeze(1)
            out.append(torch.sigmoid(logits.float()).cpu().numpy())
        return np.concatenate(out) if out else np.array([])

    def _overlay(self, crop: np.ndarray) -> np.ndarray | None:
        if self._cam is None:
            return None
        _, overlay = self._cam.overlay(self._to_tensor([crop]))
        return overlay

    def _face_px(self, box: tuple[int, int, int, int]) -> float:
        return (box[2] - box[0]) / (1.0 + 2.0 * self.cfg.data.face_margin)

    # ------------------------------------------------------------------ image
    def predict_image(self, image: str | Path | np.ndarray) -> ImageResult:
        """Classify one image (path or RGB uint8 array)."""
        if isinstance(image, (str, Path)):
            with Image.open(image) as img:
                rgb = np.asarray(img.convert("RGB"))
        else:
            rgb = np.ascontiguousarray(image[..., :3]).astype(np.uint8)

        face = self.detector.detect(rgb)
        if face is None:
            # Still report the model score on the whole image, but do not decide on it.
            whole = cv2.resize(rgb, (self.cfg.data.image_size,) * 2)
            p = float(self.score_crops([whole])[0])
            return ImageResult(_uncertain("no face detected", p), p, None, False)

        p = float(self.score_crops([face.image])[0])
        q = score_quality(face.image, self.cfg.quality, self._face_px(face.box))
        decision = decide(p, self.cfg.decision, q.score)
        return ImageResult(
            decision, p, q.to_dict(), True, face.box, face.image, self._overlay(face.image)
        )

    # ------------------------------------------------------------------ video
    def predict_video(self, video_path: str | Path, physio: bool = True) -> VideoResult:
        """Score sampled frames, aggregate to a video decision, optionally add blink + rPPG."""
        inf = self.cfg.inference
        cap = cv2.VideoCapture(str(video_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        max_frames = (
            math.ceil(inf.max_video_seconds * fps / inf.video_frame_step) if fps > 0 else None
        )
        sampled = sample_frames(video_path, inf.video_frame_step, max_frames)
        fps = sampled.fps or fps
        duration = min(total / fps if fps > 0 else 0.0, float(inf.max_video_seconds))

        crops, times, qualities = [], [], []
        for frame, t in zip(sampled.frames, sampled.timestamps):
            face = self.detector.detect(frame)
            if face is None:
                continue
            crops.append(face.image)
            times.append(t)
            qualities.append(
                score_quality(face.image, self.cfg.quality, self._face_px(face.box)).score
            )
        n_sampled = max(1, len(sampled.frames))
        face_ratio = len(crops) / n_sampled

        physio_result = None
        if physio:
            from src.physio import analyze_physio

            physio_result = analyze_physio(video_path, self.cfg.physio)

        if not crops:
            return VideoResult(
                _uncertain("no face detected in any sampled frame"),
                float("nan"),
                None,
                0.0,
                fps,
                duration,
                physio=physio_result,
            )

        scores = self.score_crops(crops)
        p_video = float(np.mean(scores))
        quality = float(np.mean(qualities))
        if face_ratio < inf.min_face_ratio:
            decision = _uncertain(
                f"face found in only {face_ratio:.0%} of sampled frames", p_video, quality
            )
        else:
            decision = decide(p_video, self.cfg.decision, quality)

        top = []
        for i in np.argsort(scores)[::-1][: inf.top_k_heatmaps]:
            top.append(
                {
                    "time": round(times[i], 2),
                    "p_fake": float(scores[i]),
                    "overlay": self._overlay(crops[i]),
                    "crop": crops[i],
                }
            )
        return VideoResult(
            decision,
            p_video,
            quality,
            face_ratio,
            fps,
            duration,
            times,
            scores.tolist(),
            top,
            physio_result,
        )
