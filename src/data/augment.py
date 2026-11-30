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


class RandomDownscale:
    """Shrink to a random fraction of the size and scale back up (screenshots, re-uploads).

    The interpolation is random too, because browsers, phones and apps all resample differently.
    """

    METHODS = (Image.NEAREST, Image.BILINEAR, Image.BICUBIC, Image.LANCZOS)

    def __init__(self, p: float, scale_range: Sequence[float]) -> None:
        self.p, self.range = p, (float(scale_range[0]), float(scale_range[1]))

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        w, h = img.size
        s = random.uniform(*self.range)
        small = img.resize((max(8, int(w * s)), max(8, int(h * s))), random.choice(self.METHODS))
        return small.resize((w, h), random.choice(self.METHODS))


class RandomCompression:
    """Re-encode as JPEG or WebP at a random quality, with probability ``p``."""

    def __init__(self, p: float, quality_range: Sequence[int], webp_share: float = 0.5) -> None:
        self.p, self.range, self.webp_share = (
            p,
            (int(quality_range[0]), int(quality_range[1])),
            webp_share,
        )

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        fmt = "WEBP" if random.random() < self.webp_share else "JPEG"
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format=fmt, quality=random.randint(*self.range))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def build_train_transform(image_size: int, aug_cfg) -> T.Compose:
    """Training transform: framing jitter, flip, colour, downscale, blur, low light, compression.

    Keys missing from ``aug_cfg`` fall back to "off", so older configs keep working.
    """
    get = aug_cfg.get
    steps = [
        (
            T.RandomResizedCrop(
                image_size, scale=tuple(get("crop_scale", [1.0, 1.0])), ratio=(0.9, 1.1)
            )
            if get("crop_p", 0.0) > 0
            else T.Resize((image_size, image_size))
        ),
        T.RandomHorizontalFlip(aug_cfg["hflip_p"]),
    ]
    if get("color_jitter_p", 0.0) > 0:
        steps.append(T.RandomApply([T.ColorJitter(0.2, 0.2, 0.15, 0.03)], get("color_jitter_p")))
    steps += [
        RandomDownscale(get("downscale_p", 0.0), get("downscale_range", [0.3, 0.9])),
        RandomGaussianBlur(aug_cfg["blur_p"], aug_cfg["blur_kernel"]),
        RandomLowBrightness(aug_cfg["low_brightness_p"], aug_cfg["brightness_factor"]),
        RandomCompression(aug_cfg["jpeg_p"], aug_cfg["jpeg_quality"], get("webp_share", 0.0)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    if get("crop_p", 0.0) > 0 and get("crop_p") < 1:
        # RandomResizedCrop always crops; mix with a plain resize to honour crop_p
        crop, resize = steps[0], T.Resize((image_size, image_size))
        steps[0] = T.RandomChoice([crop, resize], p=[get("crop_p"), 1 - get("crop_p")])
    return T.Compose(steps)


def build_eval_transform(image_size: int) -> T.Compose:
    """Validation / test / inference transform: resize and normalize only."""
    return T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
