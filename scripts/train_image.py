"""Train the image model (EfficientNet-B0 by default).

Examples:
    python scripts/train_image.py --config-override configs/kaggle.yaml --data image
    python scripts/train_image.py --config-override configs/kaggle.yaml --data both train.epochs=3
"""

from __future__ import annotations

import argparse

from src.utils import get_device, get_logger, load_config, set_seed
from src.visual.train import train


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config-override", default=None)
    parser.add_argument(
        "--data", choices=["image", "video", "both", "extra", "all"], default="image"
    )
    parser.add_argument("--run-name", default=None, help="TensorBoard run folder name")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config(override_path=args.config_override, overrides=args.overrides)
    set_seed(cfg.project.seed)
    result = train(cfg, args.data, get_device(cfg.inference.device), args.run_name)
    get_logger("train_image").info(
        "best epoch %d | val auc=%.4f | saved %s",
        result.best_epoch,
        result.best_metrics.get("auc", float("nan")),
        result.best_path,
    )


if __name__ == "__main__":
    main()
