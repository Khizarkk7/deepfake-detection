"""Train/val/test split construction. Labels: 1 = FAKE, 0 = REAL.

Every split table has the columns ``path`` (absolute file path), ``label`` and ``group``.
``group`` is the identity unit that must never be shared between splits.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

LABEL_FROM_STR = {"fake": 1, "real": 0}


def image_split_from_csv(
    csv_path: str | Path, images_root: str | Path, n_samples: int | None, seed: int
) -> pd.DataFrame:
    """Build a balanced split from a 140k-faces CSV.

    The source CSV encodes ``label`` as 1 = real, so the label is taken from ``label_str``
    instead to avoid silently flipping classes.

    Args:
        csv_path: One of train.csv / valid.csv / test.csv.
        images_root: Folder the CSV's ``path`` column is relative to.
        n_samples: Total rows to keep (half real, half fake); ``None`` keeps everything.
        seed: Random seed for the subsample.
    """
    df = pd.read_csv(csv_path)
    if "label_str" not in df.columns or "path" not in df.columns:
        raise ValueError(f"{csv_path} must have 'path' and 'label_str' columns")
    out = pd.DataFrame(
        {
            "path": [str(Path(images_root) / p) for p in df["path"]],
            "label": df["label_str"].str.lower().map(LABEL_FROM_STR),
            # Each 140k image is a distinct identity (FFHQ photo or StyleGAN sample).
            "group": df["path"].map(lambda p: Path(p).stem),
        }
    )
    if out["label"].isna().any():
        raise ValueError(f"Unknown label_str values in {csv_path}")
    out["label"] = out["label"].astype(int)
    if n_samples is not None:
        per_class = n_samples // 2
        parts = []
        for label in (0, 1):
            cls = out[out["label"] == label]
            if len(cls) < per_class:
                raise ValueError(f"Only {len(cls)} rows of label {label}, need {per_class}")
            parts.append(cls.sample(n=per_class, random_state=seed))
        out = pd.concat(parts)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def load_dfdc_metadata(video_dir: str | Path, metadata_file: str = "metadata.json") -> pd.DataFrame:
    """Read DFDC ``metadata.json`` into a table with path, label and group.

    A fake's group is the name of the real video it was made from, so a source video and all of
    its fakes always land in the same split.
    """
    video_dir = Path(video_dir)
    with open(video_dir / metadata_file, "r", encoding="utf-8") as f:
        meta = json.load(f)
    rows = []
    for name, info in meta.items():
        label = LABEL_FROM_STR[info["label"].lower()]
        group = info.get("original") or name
        rows.append({"path": str(video_dir / name), "label": label, "group": Path(group).stem})
    return pd.DataFrame(rows).sort_values("path").reset_index(drop=True)


def group_split(
    df: pd.DataFrame, fractions: dict[str, float], seed: int
) -> dict[str, pd.DataFrame]:
    """Split rows so that each ``group`` appears in exactly one split.

    Groups are shuffled and assigned greedily until each split reaches its target share of rows.

    Args:
        df: Table with a ``group`` column.
        fractions: e.g. ``{"train": 0.7, "val": 0.15, "test": 0.15}`` (must sum to 1).
        seed: Random seed for shuffling groups.
    """
    if not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError(f"Split fractions must sum to 1, got {fractions}")
    sizes = df.groupby("group").size()
    rng = np.random.default_rng(seed)
    groups = list(sizes.index)
    rng.shuffle(groups)

    targets = {k: v * len(df) for k, v in fractions.items()}
    filled = {k: 0 for k in fractions}
    assignment: dict[str, str] = {}
    for g in groups:
        # Put the group into the split that is furthest below its target.
        name = max(fractions, key=lambda k: (targets[k] - filled[k]) / max(targets[k], 1e-9))
        assignment[g] = name
        filled[name] += int(sizes[g])

    split_col = df["group"].map(assignment)
    return {k: df[split_col == k].reset_index(drop=True) for k in fractions}


def save_splits(splits: dict[str, pd.DataFrame], out_dir: str | Path, prefix: str) -> list[Path]:
    """Write each split to ``<out_dir>/<prefix>_<split>.csv`` and return the paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, frame in splits.items():
        p = out_dir / f"{prefix}_{name}.csv"
        frame.to_csv(p, index=False)
        paths.append(p)
    return paths


# ---------------------------------------------------------------- folder datasets
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def list_images(folder: str | Path) -> list[str]:
    """All image files under ``folder`` (recursive), sorted for reproducibility."""
    out = []
    for dirpath, _, files in os.walk(folder):
        out.extend(os.path.join(dirpath, f) for f in files if f.lower().endswith(IMAGE_EXT))
    return sorted(out)


def folder_source_table(source, seed: int) -> pd.DataFrame:
    """Rows (path, label, group, source, family) for one configured folder source.

    ``source`` keys: name, dir, label (0 real / 1 fake), family, role ("train" or "unseen"),
    optional max (random subsample size), optional exclude (list of path substrings to skip).
    """
    paths = list_images(source["dir"])
    for pattern in source.get("exclude") or []:
        paths = [p for p in paths if pattern not in p]
    if not paths:
        raise FileNotFoundError(f"No images for source '{source['name']}' under {source['dir']}")
    df = pd.DataFrame({"path": paths})
    n_max = source.get("max")
    if n_max and len(df) > int(n_max):
        df = df.sample(n=int(n_max), random_state=seed)
    df["label"] = int(source["label"])
    # No identity metadata: every image is its own group, prefixed by source to stay unique.
    df["group"] = source["name"] + "/" + df["path"].map(lambda p: Path(p).stem)
    df["source"] = source["name"]
    df["family"] = source.get("family", "unknown")
    return df.reset_index(drop=True)


def folder_sources_split(
    sources, fractions: dict[str, float], seed: int
) -> dict[str, pd.DataFrame]:
    """Split every ``role: train`` source 70/15/15 (by ``fractions``) and collect every
    ``role: unseen`` source into a separate ``unseen`` table that is never trained on.

    Splitting per source keeps each generator's share equal in train, val and test.
    """
    parts: dict[str, list[pd.DataFrame]] = {"train": [], "val": [], "test": [], "unseen": []}
    for src in sources:
        table = folder_source_table(src, seed)
        role = src.get("role", "train")
        if role == "unseen":
            parts["unseen"].append(table)
        elif role == "train":
            for name, part in group_split(table, fractions, seed).items():
                parts[name].append(part)
        else:
            raise ValueError(f"source '{src['name']}': role must be 'train' or 'unseen'")
    return {
        k: (
            pd.concat(v, ignore_index=True)
            .sample(frac=1.0, random_state=seed)
            .reset_index(drop=True)
            if v
            else pd.DataFrame(columns=["path", "label", "group", "source", "family"])
        )
        for k, v in parts.items()
    }
