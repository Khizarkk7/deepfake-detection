"""Suggest REAL/FAKE thresholds from validation predictions. Does NOT edit the config.

fake_threshold = the P(fake) that only `--max-false-alarm` of REAL samples exceed
real_threshold = the P(fake) that only `--max-miss` of FAKE samples fall below
Samples between the two become UNCERTAIN; the script reports how many.

Example:
    python scripts/tune_thresholds.py --config-override configs/kaggle.yaml --data both
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from torch.utils.data import DataLoader

from src.data.augment import build_eval_transform
from src.data.datasets import FaceImageDataset
from src.inference.decision import FAKE, REAL, UNCERTAIN, decide
from src.utils import get_device, get_logger, load_config, resolve_path
from src.visual.model import load_model
from src.visual.train import load_split_table, predict_probs


def suggest_thresholds(
    y_true: np.ndarray, y_prob: np.ndarray, max_false_alarm: float, max_miss: float
) -> tuple[float, float]:
    """Return ``(real_threshold, fake_threshold)`` from per-class score quantiles."""
    real_scores = y_prob[y_true == 0]
    fake_scores = y_prob[y_true == 1]
    fake_t = float(np.clip(np.quantile(real_scores, 1 - max_false_alarm), 0.5, 0.99))
    real_t = float(np.clip(np.quantile(fake_scores, max_miss), 0.01, 0.5))
    if real_t >= fake_t:  # classes overlap heavily; fall back to a narrow band around 0.5
        real_t, fake_t = 0.45, 0.55
    return round(real_t, 3), round(fake_t, 3)


def summarize(y_true: np.ndarray, y_prob: np.ndarray, decision_cfg) -> dict:
    """Coverage (share not UNCERTAIN) and accuracy among decided samples."""
    labels = np.array([decide(float(p), decision_cfg).label for p in y_prob])
    decided = labels != UNCERTAIN
    pred = np.where(labels == FAKE, 1, np.where(labels == REAL, 0, -1))
    acc = float((pred[decided] == y_true[decided]).mean()) if decided.any() else float("nan")
    return {"coverage": float(decided.mean()), "accuracy_when_decided": acc}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config-override", default=None)
    parser.add_argument(
        "--data", choices=["image", "video", "both", "extra", "all"], default="image"
    )
    parser.add_argument("--max-false-alarm", type=float, default=0.05)
    parser.add_argument("--max-miss", type=float, default=0.05)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config(override_path=args.config_override, overrides=args.overrides)
    log = get_logger("tune_thresholds", cfg.logging.level)
    device = get_device(cfg.inference.device)
    model, _ = load_model(resolve_path(cfg.paths.models_dir) / cfg.model.weights_file, device)
    table = load_split_table(resolve_path(cfg.paths.splits_dir), args.data, "val")
    loader = DataLoader(
        FaceImageDataset(table, build_eval_transform(cfg.data.image_size)),
        batch_size=cfg.train.batch_size,
        num_workers=cfg.train.num_workers,
    )
    y_true, y_prob = predict_probs(model, loader, device)

    current = summarize(y_true, y_prob, cfg.decision)
    real_t, fake_t = suggest_thresholds(y_true, y_prob, args.max_false_alarm, args.max_miss)
    proposed_cfg = {**cfg.decision, "real_threshold": real_t, "fake_threshold": fake_t}
    proposed = summarize(y_true, y_prob, proposed_cfg)
    result = {
        "data": args.data,
        "current": {
            "real_threshold": cfg.decision.real_threshold,
            "fake_threshold": cfg.decision.fake_threshold,
            **current,
        },
        "suggested": {"real_threshold": real_t, "fake_threshold": fake_t, **proposed},
    }
    out = resolve_path(cfg.paths.reports_dir) / f"thresholds_{args.data}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    log.info("current   %s", result["current"])
    log.info("suggested %s", result["suggested"])
    log.info("written to %s - copy the values into configs/default.yaml if you agree", out)


if __name__ == "__main__":
    main()
