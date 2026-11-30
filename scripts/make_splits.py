"""Create train/val/test split CSVs for the image and video datasets.

Examples:
    python scripts/make_splits.py                                   # local paths
    python scripts/make_splits.py --config-override configs/kaggle.yaml
    python scripts/make_splits.py --only image data.image_dataset.samples_per_split.train=2000
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.splits import (
    folder_sources_split,
    group_split,
    image_split_from_csv,
    load_dfdc_metadata,
    save_splits,
)
from src.utils import get_logger, load_config, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config-override", default=None, help="Extra YAML merged over default")
    parser.add_argument("--only", choices=["image", "video", "extra"], default=None)
    parser.add_argument("overrides", nargs="*", help="Dotted overrides, e.g. train.epochs=3")
    return parser.parse_args()


def make_image_splits(cfg, log) -> None:
    ds = cfg.data.image_dataset
    root = resolve_path(ds.dir)
    images_root = root / ds.images_subdir
    splits = {}
    for split, csv_name in ds.csv_files.items():
        df = image_split_from_csv(
            root / csv_name, images_root, ds.samples_per_split[split], cfg.project.seed
        )
        splits[split] = df
        log.info(
            "image %-5s %6d rows | fake=%d real=%d",
            split,
            len(df),
            df.label.sum(),
            (df.label == 0).sum(),
        )
    for p in save_splits(splits, resolve_path(cfg.paths.splits_dir), "image"):
        log.info("wrote %s", p)


def make_video_splits(cfg, log) -> None:
    ds = cfg.data.video_dataset
    df = load_dfdc_metadata(resolve_path(ds.dir), ds.metadata_file)
    fractions = {k: float(v) for k, v in cfg.data.split.items() if k in ("train", "val", "test")}
    splits = group_split(df, fractions, cfg.project.seed)
    for name, part in splits.items():
        log.info(
            "video %-5s %4d videos | %3d groups | fake=%d real=%d",
            name,
            len(part),
            part.group.nunique(),
            part.label.sum(),
            (part.label == 0).sum(),
        )
    for p in save_splits(splits, resolve_path(cfg.paths.splits_dir), "video"):
        log.info("wrote %s", p)


def make_extra_splits(cfg, log) -> None:
    """Folder datasets from ``data.extra_sources`` (modern generators + extra real faces)."""
    sources = cfg.data.get("extra_sources") or []
    if not sources:
        log.info("no data.extra_sources configured - skipping extra splits")
        return
    sources = [{**s, "dir": str(resolve_path(s["dir"]))} for s in sources]
    fractions = {k: float(v) for k, v in cfg.data.split.items() if k in ("train", "val", "test")}
    splits = folder_sources_split(sources, fractions, cfg.project.seed)
    for name, part in splits.items():
        by_src = part.groupby("source").size().to_dict() if len(part) else {}
        log.info(
            "extra %-6s %6d rows | fake=%d real=%d | %s",
            name,
            len(part),
            int(part.label.sum()) if len(part) else 0,
            int((part.label == 0).sum()) if len(part) else 0,
            by_src,
        )
    for p in save_splits(splits, resolve_path(cfg.paths.splits_dir), "extra"):
        log.info("wrote %s", p)


def main() -> None:
    args = parse_args()
    cfg = load_config(override_path=args.config_override, overrides=args.overrides)
    log = get_logger("make_splits", cfg.logging.level)
    if args.only in (None, "image"):
        make_image_splits(cfg, log)
    if args.only in (None, "video"):
        make_video_splits(cfg, log)
    if args.only in (None, "extra"):
        make_extra_splits(cfg, log)


if __name__ == "__main__":
    main()
