"""Image transforms, including degradations that mimic real-world low-quality inputs."""

from __future__ import annotations

import io
import random
from typing import Sequence

from PIL import Image, ImageEnhance, ImageFilter
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RandomGaussianBlur:
    """Blur with an odd kernel size picked from ``kernel_range``, with probability ``p``."""

    def __init__(self, p: float, kernel_range: Sequence[int]) -> None:
        self.p, self.lo, self.hi = p, int(kernel_range[0]), int(kernel_range[1])

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        k = random.choice([k for k in range(self.lo, self.hi + 1) if k % 2 == 1] or [self.lo])
        return img.filter(ImageFilter.GaussianBlur(radius=k / 2.0))


class RandomLowBrightness:
    """Darken the image by a factor in ``factor_range``, with probability ``p``."""

    def __init__(self, p: float, factor_range: Sequence[float]) -> None:
        self.p, self.range = p, (float(factor_range[0]), float(factor_range[1]))

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        return ImageEnhance.Brightness(img).enhance(random.uniform(*self.range))


class RandomJPEG:
    """Re-encode as JPEG at a quality in ``quality_range``, with probability ``p``."""

    def __init__(self, p: float, quality_range: Sequence[int]) -> None:
        self.p, self.range = p, (int(quality_range[0]), int(quality_range[1]))

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=random.randint(*self.range))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def build_train_transform(image_size: int, aug_cfg) -> T.Compose:
    """Training transform: resize, flip, blur / low-light / JPEG degradations, normalize."""
    return T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.RandomHorizontalFlip(aug_cfg["hflip_p"]),
            RandomGaussianBlur(aug_cfg["blur_p"], aug_cfg["blur_kernel"]),
            RandomLowBrightness(aug_cfg["low_brightness_p"], aug_cfg["brightness_factor"]),
            RandomJPEG(aug_cfg["jpeg_p"], aug_cfg["jpeg_quality"]),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_eval_transform(image_size: int) -> T.Compose:
    """Validation / test / inference transform: resize and normalize only."""
    return T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
