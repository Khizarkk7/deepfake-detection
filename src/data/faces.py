"""Face detection (MTCNN) and square face cropping."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch


@dataclass
class FaceCrop:
    """A resized face crop plus where it came from in the source image."""

    image: np.ndarray  # RGB uint8 (size, size, 3)
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 of the padded square in the source
    score: float  # detector confidence


def square_box(
    box: tuple[float, float, float, float], margin: float, width: int, height: int
) -> tuple[int, int, int, int]:
    """Expand a face box by ``margin`` (fraction of its size), make it square, clamp to the image.

    Args:
        box: (x1, y1, x2, y2) detector box.
        margin: Padding added on each side, as a fraction of the larger box side.
        width: Image width in pixels.
        height: Image height in pixels.

    Returns:
        Integer (x1, y1, x2, y2) inside the image bounds.
    """
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * margin)
    side = min(side, width, height)
    half = side / 2.0
    nx1 = int(round(min(max(cx - half, 0), width - side)))
    ny1 = int(round(min(max(cy - half, 0), height - side)))
    s = int(round(side))
    return nx1, ny1, nx1 + s, ny1 + s


def crop_face(
    image: np.ndarray, box: tuple[float, float, float, float], margin: float, size: int
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Cut a padded square face region out of an RGB image and resize it to ``size``."""
    h, w = image.shape[:2]
    sq = square_box(box, margin, w, h)
    x1, y1, x2, y2 = sq
    region = image[y1:y2, x1:x2]
    return cv2.resize(region, (size, size), interpolation=cv2.INTER_AREA), sq


class FaceDetector:
    """Wraps facenet-pytorch MTCNN and returns the largest face per image."""

    def __init__(
        self,
        image_size: int = 224,
        margin: float = 0.2,
        min_face_size: int = 40,
        min_score: float = 0.90,
        device: str | torch.device = "cpu",
    ) -> None:
        from facenet_pytorch import MTCNN  # imported lazily: heavy import

        # MTCNN uses ops that are unreliable on Apple MPS; keep it on CPU there.
        dev = torch.device(device)
        if dev.type == "mps":
            dev = torch.device("cpu")
        self._mtcnn = MTCNN(keep_all=True, min_face_size=min_face_size, device=dev)
        self.image_size = image_size
        self.margin = margin
        self.min_score = min_score

    def detect(self, image: np.ndarray) -> FaceCrop | None:
        """Return the largest confident face in an RGB uint8 image, or ``None`` if none found."""
        boxes, probs = self._mtcnn.detect(image)
        if boxes is None:
            return None
        best = None
        best_area = -1.0
        for b, p in zip(boxes, probs):
            if p is None or p < self.min_score:
                continue
            area = (b[2] - b[0]) * (b[3] - b[1])
            if area > best_area:
                best, best_area = (b, float(p)), area
        if best is None:
            return None
        crop, sq = crop_face(image, tuple(best[0]), self.margin, self.image_size)
        return FaceCrop(crop, sq, best[1])
