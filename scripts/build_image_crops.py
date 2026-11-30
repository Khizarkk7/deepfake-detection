"""Crop faces from the folder-dataset images (extra_*.csv) exactly like the app does at inference.

Reads   <splits_dir>/extra_{train,val,test,unseen}.csv   (from make_splits.py --only extra)
Writes  <crops_dir>/extra/<source>/<split>/<stem>.jpg
        <splits_dir>/extracrops_{train,val,test,unseen}.csv  (path, label, group, source, family)

With several GPUs the rows are sharded and one worker process runs per GPU.

Example:
    python scripts/build_image_crops.py --config-override configs/kaggle.yaml
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from src.data.faces import FaceDetector
from src.utils import get_device, get_logger, load_config, resolve_path

SPLITS = ("train", "val", "test", "unseen")
COLUMNS = ["path", "label", "group", "source", "family", "detected"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config-override", default=None)
    parser.add_argument(
        "--limit", type=int, default=None, help="Only N rows per split (smoke test)"
    )
    parser.add_argument("--shard", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--num-shards", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args()


def load_rgb(path: str, max_side: int = 1024) -> np.ndarray | None:
    """Read an image as RGB; very large images are downscaled first (MTCNN speed)."""
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            if max(im.size) > max_side:
                im.thumbnail((max_side, max_side), Image.BILINEAR)
            return np.asarray(im)
    except Exception:  # noqa: BLE001 - corrupt/unsupported files are skipped
        return None


def center_square(rgb: np.ndarray, size: int) -> np.ndarray:
    """Largest centred square of the image, resized to ``size``."""
    h, w = rgb.shape[:2]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return cv2.resize(rgb[y : y + s, x : x + s], (size, size), interpolation=cv2.INTER_AREA)


def run_shard(cfg, args, shard: int, num_shards: int, device) -> None:
    d = cfg.data
    detector = FaceDetector(d.image_size, d.face_margin, d.min_face_size, device=device)
    fallback = bool(cfg.data.get("crop_fallback_center", True))
    splits_dir = resolve_path(cfg.paths.splits_dir)
    crops_root = resolve_path(cfg.paths.crops_dir) / "extra"
    for split in SPLITS:
        src_csv = splits_dir / f"extra_{split}.csv"
        if not src_csv.exists():
            continue
        table = pd.read_csv(src_csv)
        if args.limit:
            table = table.head(args.limit)
        table = table.iloc[shard::num_shards]
        rows, no_face, unreadable = [], 0, 0
        for r in tqdm(
            table.itertuples(),
            total=len(table),
            desc=f"{split}[{shard}]",
            position=shard,
            mininterval=30,
        ):
            rgb = load_rgb(r.path)
            if rgb is None:
                unreadable += 1
                continue
            face = detector.detect(rgb)
            if face is not None:
                crop, detected = face.image, True
            elif fallback:
                # Face datasets are often already tightly cropped; MTCNN can miss a face that
                # fills the frame. Use the centred square instead and record it.
                crop, detected = center_square(rgb, d.image_size), False
                no_face += 1
            else:
                no_face += 1
                continue
            out_dir = crops_root / r.source / split
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / f"{r.Index:06d}_{Path(r.path).stem}.jpg"  # index: unique per split
            cv2.imwrite(
                str(out), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95]
            )
            rows.append(
                {
                    "path": str(out),
                    "label": r.label,
                    "group": r.group,
                    "source": r.source,
                    "family": r.family,
                    "detected": detected,
                }
            )
        part = splits_dir / f"extracrops_{split}.part{shard}.csv"
        pd.DataFrame(rows, columns=COLUMNS).to_csv(part, index=False)
        print(
            f"{split}[{shard}]: {len(rows)} crops | {no_face} no face detected"
            f"{' (centre-crop fallback)' if fallback else ' (dropped)'} | {unreadable} unreadable",
            flush=True,
        )


def merge(cfg, num_shards: int, log) -> None:
    splits_dir = resolve_path(cfg.paths.splits_dir)
    for split in SPLITS:
        parts = [splits_dir / f"extracrops_{split}.part{i}.csv" for i in range(num_shards)]
        parts = [p for p in parts if p.exists()]
        if not parts:
            continue
        table = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        out = splits_dir / f"extracrops_{split}.csv"
        table.to_csv(out, index=False)
        for p in parts:
            p.unlink()
        if len(table):
            stats = table.groupby("source").agg(n=("path", "size"), detected=("detected", "mean"))
            log.info("%s: %d crops -> %s\n%s", split, len(table), out, stats.round(3).to_string())


def main() -> None:
    args = parse_args()
    cfg = load_config(override_path=args.config_override, overrides=args.overrides)
    log = get_logger("build_image_crops", cfg.logging.level)

    if args.shard is not None:  # worker process
        dev = torch.device(f"cuda:{args.shard}") if torch.cuda.is_available() else "cpu"
        run_shard(cfg, args, args.shard, args.num_shards, dev)
        return

    n_gpu = torch.cuda.device_count()
    if n_gpu <= 1:
        run_shard(cfg, args, 0, 1, get_device(cfg.inference.device))
        merge(cfg, 1, log)
        return

    log.info("cropping with %d GPU workers", n_gpu)
    base = [sys.executable, __file__]
    if args.config_override:
        base += ["--config-override", args.config_override]
    if args.limit:
        base += ["--limit", str(args.limit)]
    procs = [
        subprocess.Popen(base + ["--shard", str(i), "--num-shards", str(n_gpu)] + args.overrides)
        for i in range(n_gpu)
    ]
    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f"crop workers failed: exit codes {codes}")
    merge(cfg, n_gpu, log)


if __name__ == "__main__":
    main()
