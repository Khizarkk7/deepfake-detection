"""Unit tests for src.visual on tiny synthetic data (CPU, no pretrained download)."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.utils import load_config
from src.visual.evaluate import write_report
from src.visual.model import build_model, load_model, save_checkpoint
from src.visual.train import load_split_table, train


@pytest.fixture
def tiny_cfg(tmp_path):
    """Config pointing at a tiny synthetic image split (bright = FAKE, dark = REAL)."""
    splits = tmp_path / "splits"
    splits.mkdir()
    rng = np.random.default_rng(0)
    for split, n in (("train", 16), ("val", 8)):
        rows = []
        for i in range(n):
            label = i % 2
            base = 200 if label else 40
            arr = np.clip(rng.normal(base, 10, (32, 32, 3)), 0, 255).astype(np.uint8)
            p = tmp_path / f"{split}_{i}.png"
            Image.fromarray(arr).save(p)
            rows.append({"path": str(p), "label": label, "group": f"{split}{i}"})
        pd.DataFrame(rows).to_csv(splits / f"image_{split}.csv", index=False)
    return load_config(
        overrides=[
            f"paths.splits_dir={splits}",
            f"paths.models_dir={tmp_path / 'models'}",
            f"paths.runs_dir={tmp_path / 'runs'}",
            "data.image_size=32",
            "model.pretrained=false",
            "train.epochs=2",
            "train.batch_size=4",
            "train.num_workers=0",
            "train.amp=false",
        ]
    )


def test_model_outputs_one_logit():
    cfg = load_config(overrides=["model.pretrained=false"])
    model = build_model(cfg.model).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 1)


def test_checkpoint_roundtrip(tmp_path):
    cfg = load_config(overrides=["model.pretrained=false"])
    model = build_model(cfg.model).eval()
    path = save_checkpoint(tmp_path / "m.pt", model, cfg.model, epoch=3, metrics={"auc": 0.9})
    loaded, info = load_model(path)
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x), atol=1e-6)
    assert info["epoch"] == 3 and info["metrics"]["auc"] == 0.9


def test_train_runs_and_saves_best(tiny_cfg):
    result = train(tiny_cfg, "image", torch.device("cpu"), run_name="test")
    assert result.best_path.exists()
    assert 1 <= result.best_epoch <= 2
    assert 0.0 <= result.best_metrics["auc"] <= 1.0
    assert any((result.best_path.parents[1] / "runs" / "test").iterdir())  # TensorBoard log


def test_load_split_table_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_split_table(tmp_path, "image", "train")


def test_write_report_files(tmp_path):
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.7, 0.9])
    m = write_report(y, p, tmp_path, "unit")
    assert m["n_samples"] == 4 and m["n_fake"] == 2
    for suffix in ("metrics.json", "roc.png", "cm.png"):
        assert (tmp_path / f"unit_{suffix}").exists()
    assert json.loads((tmp_path / "unit_metrics.json").read_text())["auc"] == 1.0
