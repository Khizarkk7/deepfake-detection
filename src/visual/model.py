"""CNN backbone for frame/image-level deepfake classification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import timm
import torch
from torch import nn


def build_model(model_cfg: dict, pretrained: bool | None = None) -> nn.Module:
    """Create a timm backbone with a single-logit head (logit > 0 means FAKE).

    Args:
        model_cfg: The ``model`` section of the config (backbone, pretrained, dropout, ...).
        pretrained: Override ``model_cfg["pretrained"]`` (e.g. False when loading a checkpoint).
    """
    use_pretrained = model_cfg["pretrained"] if pretrained is None else pretrained
    return timm.create_model(
        model_cfg["backbone"],
        pretrained=use_pretrained,
        num_classes=model_cfg["num_outputs"],
        drop_rate=model_cfg["dropout"],
    )


def save_checkpoint(
    path: str | Path, model: nn.Module, model_cfg: dict, epoch: int, metrics: dict[str, Any]
) -> Path:
    """Save weights plus everything needed to rebuild the model (plain types only)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    core = model.module if isinstance(model, nn.DataParallel) else model
    torch.save(
        {
            "state_dict": core.state_dict(),
            "model_cfg": dict(model_cfg),
            "epoch": int(epoch),
            "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float, list))},
        },
        path,
    )
    return path


def load_model(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild a model from :func:`save_checkpoint` output and put it in eval mode.

    Returns:
        ``(model, checkpoint_info)`` where info holds ``model_cfg``, ``epoch`` and ``metrics``.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["model_cfg"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    info = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model, info
