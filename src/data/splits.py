"""Train/val/test split construction. Labels: 1 = FAKE, 0 = REAL.

Every split table has the columns ``path`` (absolute file path), ``label`` and ``group``.
``group`` is the identity unit that must never be shared between splits.
"""

from __future__ import annotations

import json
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
