"""Extract face crops from every video in the video split CSVs (run once, ideally on Kaggle GPU).

Reads   <splits_dir>/video_{train,val,test}.csv   (from make_splits.py)
Writes  <crops_dir>/<video_stem>/<frame_idx>.jpg
        <splits_dir>/videocrops_{train,val,test}.csv   (path, label, group, video, frame_idx)

Example:
    python scripts/build_video_crops.py --config-override configs/kaggle.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

from src.data.faces import FaceDetector
from src.data.frames import sample_frames
from src.utils import get_device, get_logger, load_config, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config-override", default=None)
    parser.add_argument("--limit", type=int, default=None, help="Only process N videos per split")
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(override_path=args.config_override, overrides=args.overrides)
    log = get_logger("build_video_crops", cfg.logging.level)
    d = cfg.data
    detector = FaceDetector(
        image_size=d.image_size,
        margin=d.face_margin,
        min_face_size=d.min_face_size,
        device=get_device(cfg.inference.device),
    )
    splits_dir = resolve_path(cfg.paths.splits_dir)
    crops_dir = resolve_path(cfg.paths.crops_dir)

    for split in ("train", "val", "test"):
        videos = pd.read_csv(splits_dir / f"video_{split}.csv")
        if args.limit:
            videos = videos.head(args.limit)
        rows, no_face = [], 0
        for v in tqdm(videos.itertuples(), total=len(videos), desc=split):
            stem = Path(v.path).stem
            out_dir = crops_dir / stem
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                sampled = sample_frames(v.path, d.frame_step, d.max_frames_per_video)
            except (IOError, FileNotFoundError) as exc:
                log.warning("skip %s: %s", v.path, exc)
                continue
            for frame, idx in zip(sampled.frames, sampled.indices):
                face = detector.detect(frame)
                if face is None:
                    no_face += 1
                    continue
                out = out_dir / f"{idx:05d}.jpg"
                cv2.imwrite(str(out), cv2.cvtColor(face.image, cv2.COLOR_RGB2BGR))
                rows.append(
                    {
                        "path": str(out),
                        "label": v.label,
                        "group": v.group,
                        "video": stem,
                        "frame_idx": idx,
                    }
                )
        table = pd.DataFrame(rows, columns=["path", "label", "group", "video", "frame_idx"])
        out_csv = splits_dir / f"videocrops_{split}.csv"
        table.to_csv(out_csv, index=False)
        log.info(
            "%s: %d crops from %d videos (%d frames without a face) -> %s",
            split,
            len(table),
            len(videos),
            no_face,
            out_csv,
        )


if __name__ == "__main__":
    main()
