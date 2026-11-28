"""Grad-CAM heatmaps showing which face regions push the model towards FAKE."""

from __future__ import annotations

import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch import nn

from src.data.augment import IMAGENET_MEAN, IMAGENET_STD


def find_target_layer(model: nn.Module) -> nn.Module:
    """Pick the last convolutional feature layer (timm ``conv_head`` if present)."""
    core = model.module if isinstance(model, nn.DataParallel) else model
    if hasattr(core, "conv_head"):
        return core.conv_head
    convs = [m for m in core.modules() if isinstance(m, nn.Conv2d)]
    if not convs:
        raise ValueError("Model has no Conv2d layer for Grad-CAM")
    return convs[-1]


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """(3, H, W) ImageNet-normalized tensor -> (H, W, 3) float image in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (tensor.detach().cpu() * std + mean).clamp(0, 1)
    return img.permute(1, 2, 0).numpy()


class FakeGradCAM:
    """Grad-CAM for the single FAKE logit. Reuse one instance across many images."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model.eval()
        self.cam = GradCAM(
            model=self.model, target_layers=[target_layer or find_target_layer(model)]
        )

    def heatmap(self, x: torch.Tensor) -> np.ndarray:
        """Return (B, H, W) heatmaps in [0, 1] for a normalized batch ``x`` of shape (B, 3, H, W)."""
        targets = [ClassifierOutputTarget(0)] * x.shape[0]
        return self.cam(input_tensor=x, targets=targets)

    def overlay(self, x: torch.Tensor, alpha: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
        """Heatmap + RGB uint8 overlay for one normalized image (3, H, W) or (1, 3, H, W)."""
        if x.dim() == 3:
            x = x.unsqueeze(0)
        cam = self.heatmap(x)[0]
        rgb = denormalize(x[0])
        over = show_cam_on_image(rgb.astype(np.float32), cam, use_rgb=True, image_weight=1 - alpha)
        return cam, over

    def close(self) -> None:
        """Remove the forward/backward hooks."""
        self.cam.activations_and_grads.release()
