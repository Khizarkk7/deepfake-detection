"""Grad-CAM figure for N test samples (half REAL, half FAKE) for reports and slides.

Writes reports/figures/gradcam_<data>.png (grid: face | overlay, with label and decision)
and one overlay PNG per sample in reports/figures/gradcam/.

Example:
    python scripts/make_heatmaps.py --config-override configs/kaggle.yaml --data image -n 10
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from src.data.augment import build_eval_transform  # noqa: E402
from src.inference.decision import decide  # noqa: E402
from src.quality import score_quality  # noqa: E402
from src.utils import get_device, get_logger, load_config, resolve_path  # noqa: E402
from src.visual.gradcam import FakeGradCAM, denormalize  # noqa: E402
from src.visual.model import load_model  # noqa: E402
from src.visual.train import load_split_table  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config-override", default=None)
    parser.add_argument("--data", choices=["image", "video", "both"], default="image")
    parser.add_argument("-n", type=int, default=10, help="Number of samples (half per class)")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config(override_path=args.config_override, overrides=args.overrides)
    log = get_logger("make_heatmaps", cfg.logging.level)
    device = get_device(cfg.inference.device)
    model, _ = load_model(resolve_path(cfg.paths.models_dir) / cfg.model.weights_file, device)
    cam = FakeGradCAM(model)
    tf = build_eval_transform(cfg.data.image_size)

    table = load_split_table(resolve_path(cfg.paths.splits_dir), args.data, "test")
    per_class = max(1, args.n // 2)
    picks = pd.concat(
        [
            table[table.label == lbl].sample(per_class, random_state=cfg.project.seed)
            for lbl in (0, 1)
        ]
    )

    fig_dir = resolve_path(cfg.paths.figures_dir)
    (fig_dir / "gradcam").mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, len(picks), figsize=(2.4 * len(picks), 5.2), squeeze=False)
    for col, row in enumerate(picks.itertuples()):
        with Image.open(row.path) as img:
            rgb = np.asarray(img.convert("RGB"))
        x = tf(Image.fromarray(rgb)).unsqueeze(0).to(device)
        with torch.no_grad():
            p_fake = torch.sigmoid(model(x)).item()
        _, overlay = cam.overlay(x)
        q = score_quality(rgb, cfg.quality)
        d = decide(p_fake, cfg.decision, q.score)
        truth = "FAKE" if row.label == 1 else "REAL"
        Image.fromarray(overlay).save(fig_dir / "gradcam" / f"{col:02d}_{truth}_{d.label}.png")

        axes[0, col].imshow(denormalize(x[0]))
        axes[0, col].set_title(f"true: {truth}", fontsize=9)
        axes[1, col].imshow(overlay)
        axes[1, col].set_title(f"{d.label} p={p_fake:.2f}\nquality={q.score:.2f}", fontsize=9)
        for a in axes[:, col]:
            a.axis("off")
        log.info("%-4s -> %-9s p_fake=%.3f quality=%.2f", truth, d.label, p_fake, q.score)
    cam.close()

    fig.tight_layout()
    out = fig_dir / f"gradcam_{args.data}.png"
    fig.savefig(out, dpi=150)
    log.info("saved %s", out)


if __name__ == "__main__":
    main()
