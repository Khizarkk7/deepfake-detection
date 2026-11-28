"""Evaluate a trained image model on a test split; writes metrics JSON + ROC + confusion matrix.

For --data video, frame scores are also averaged per video to give a video-level result.

Examples:
    python scripts/evaluate_image.py --config-override configs/kaggle.yaml --data image
    python scripts/evaluate_image.py --config-override configs/kaggle.yaml --data video
"""

from __future__ import annotations

import argparse

import pandas as pd
from torch.utils.data import DataLoader

from src.data.augment import build_eval_transform
from src.data.datasets import FaceImageDataset
from src.utils import get_device, get_logger, load_config, resolve_path
from src.visual.evaluate import write_report
from src.visual.model import load_model
from src.visual.train import load_split_table, predict_probs


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config-override", default=None)
    parser.add_argument("--data", choices=["image", "video", "both"], default="image")
    parser.add_argument("--split", default="test")
    parser.add_argument("--weights", default=None, help="Defaults to models_dir/weights_file")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config(override_path=args.config_override, overrides=args.overrides)
    log = get_logger("evaluate_image", cfg.logging.level)
    device = get_device(cfg.inference.device)
    weights = args.weights or resolve_path(cfg.paths.models_dir) / cfg.model.weights_file
    model, info = load_model(weights, device)
    log.info("loaded %s (epoch %s)", weights, info.get("epoch"))

    splits_dir = resolve_path(cfg.paths.splits_dir)
    table = load_split_table(splits_dir, args.data, args.split)
    loader = DataLoader(
        FaceImageDataset(table, build_eval_transform(cfg.data.image_size)),
        batch_size=cfg.train.batch_size,
        num_workers=cfg.train.num_workers,
    )
    y_true, y_prob = predict_probs(model, loader, device)
    out_dir = resolve_path(cfg.paths.reports_dir)
    name = f"{args.data}_{args.split}"
    m = write_report(y_true, y_prob, out_dir, name, {"weights": str(weights)})
    log.info(
        "%s frame-level: acc=%.4f auc=%.4f f1=%.4f eer=%.4f",
        name,
        m["accuracy"],
        m["auc"],
        m["f1"],
        m["eer"],
    )

    if args.data == "video":
        crops = pd.read_csv(splits_dir / f"videocrops_{args.split}.csv")
        crops["p_fake"] = y_prob
        per_video = crops.groupby("video").agg(label=("label", "first"), p_fake=("p_fake", "mean"))
        mv = write_report(
            per_video.label.values, per_video.p_fake.values, out_dir, f"{name}_videolevel"
        )
        log.info(
            "%s video-level (%d videos): acc=%.4f auc=%.4f f1=%.4f",
            name,
            len(per_video),
            mv["accuracy"],
            mv["auc"],
            mv["f1"],
        )
    log.info("reports written to %s", out_dir)


if __name__ == "__main__":
    main()
