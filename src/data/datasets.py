"""PyTorch datasets over split CSVs (columns: path, label, group)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler


class FaceImageDataset(Dataset):
    """Face images listed in a split table. Works for 140k images and for video face crops.

    Returns ``(image_tensor, label_float)``; the label is 1.0 for FAKE, 0.0 for REAL.
    """

    def __init__(self, table: pd.DataFrame | str | Path, transform: Callable) -> None:
        self.table = pd.read_csv(table) if isinstance(table, (str, Path)) else table
        missing = {"path", "label"} - set(self.table.columns)
        if missing:
            raise ValueError(f"Split table missing columns: {missing}")
        self.table = self.table.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.table.iloc[idx]
        with Image.open(row["path"]) as img:
            image = self.transform(img.convert("RGB"))
        return image, torch.tensor(float(row["label"]))

    @property
    def labels(self) -> list[int]:
        return self.table["label"].astype(int).tolist()


def make_balanced_sampler(labels: list[int], seed: int = 42) -> WeightedRandomSampler:
    """Sampler that draws REAL and FAKE equally often (for imbalanced sets like DFDC)."""
    counts = pd.Series(labels).value_counts()
    weights = [1.0 / counts[label] for label in labels]
    gen = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights, num_samples=len(labels), replacement=True, generator=gen)
