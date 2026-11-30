"""Unit tests for src.data using small synthetic files (no real datasets needed)."""

import json

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.data.augment import build_eval_transform, build_train_transform
from src.data.datasets import FaceImageDataset, make_balanced_sampler
from src.data.faces import crop_face, square_box
from src.data.frames import sample_frames
from src.data.splits import group_split, image_split_from_csv, load_dfdc_metadata
from src.utils import load_config


# ---------- fixtures ----------
@pytest.fixture
def tiny_video(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    for i in range(50):
        frame = np.full((48, 64, 3), i * 5, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def faces_csv(tmp_path):
    """Mimic the 140k CSV: label 1 = REAL there, label_str is the truth."""
    rows = []
    for i in range(10):
        rows.append({"id": i, "label": 1, "label_str": "real", "path": f"train/real/{i:05d}.jpg"})
        rows.append({"id": i, "label": 0, "label_str": "fake", "path": f"train/fake/F{i:04d}.jpg"})
    p = tmp_path / "train.csv"
    pd.DataFrame(rows).to_csv(p)
    return p


# ---------- frames ----------
def test_sample_frames_step_and_limit(tiny_video):
    s = sample_frames(tiny_video, step=10, max_frames=None, backend="opencv")
    assert s.indices == [0, 10, 20, 30, 40]
    assert s.frames[0].shape == (48, 64, 3)
    assert s.fps == pytest.approx(25, abs=1)
    assert s.total_frames == 50
    assert s.timestamps[1] == pytest.approx(0.4, abs=0.02)

    limited = sample_frames(tiny_video, step=10, max_frames=2, backend="opencv")
    assert limited.indices == [0, 10]


def test_sample_frames_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        sample_frames(tmp_path / "nope.mp4")


# ---------- faces ----------
def test_square_box_is_square_and_inside_image():
    x1, y1, x2, y2 = square_box((10, 10, 50, 80), margin=0.2, width=100, height=100)
    assert x2 - x1 == y2 - y1
    assert 0 <= x1 and 0 <= y1 and x2 <= 100 and y2 <= 100


def test_square_box_clamps_at_edge():
    x1, y1, x2, y2 = square_box((0, 0, 30, 30), margin=0.5, width=200, height=100)
    assert (x1, y1) == (0, 0)
    assert x2 - x1 == y2 - y1 == 60


def test_crop_face_size():
    img = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)
    crop, _ = crop_face(img, (40, 30, 90, 100), margin=0.2, size=224)
    assert crop.shape == (224, 224, 3)


# ---------- splits ----------
def test_image_split_uses_label_str_and_balances(faces_csv, tmp_path):
    df = image_split_from_csv(faces_csv, tmp_path / "imgs", n_samples=8, seed=0)
    assert len(df) == 8
    assert df.label.sum() == 4  # balanced
    fake_paths = df[df.label == 1].path
    assert all("/fake/" in p for p in fake_paths)  # 1 = FAKE in our convention


def test_image_split_is_reproducible(faces_csv, tmp_path):
    a = image_split_from_csv(faces_csv, tmp_path, 8, seed=1)
    b = image_split_from_csv(faces_csv, tmp_path, 8, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_dfdc_fake_shares_group_with_original(tmp_path):
    meta = {
        "a.mp4": {"label": "REAL", "original": None},
        "b.mp4": {"label": "FAKE", "original": "a.mp4"},
        "c.mp4": {"label": "FAKE", "original": "a.mp4"},
    }
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    df = load_dfdc_metadata(tmp_path)
    assert df.group.nunique() == 1
    assert df.label.tolist() == [0, 1, 1]


def test_group_split_no_leakage_and_covers_all():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"group": [f"g{rng.integers(0, 40)}" for _ in range(400)]})
    splits = group_split(df, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=0)
    groups = [set(s.group) for s in splits.values()]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert sum(len(s) for s in splits.values()) == 400
    assert 0.55 < len(splits["train"]) / 400 < 0.85


def test_group_split_bad_fractions():
    with pytest.raises(ValueError):
        group_split(pd.DataFrame({"group": ["a"]}), {"train": 0.5, "test": 0.4}, seed=0)


# ---------- transforms + dataset ----------
def test_transforms_output_shape():
    cfg = load_config()
    img = Image.fromarray(np.random.randint(0, 255, (300, 260, 3), dtype=np.uint8))
    for tf in (build_train_transform(224, cfg.augment), build_eval_transform(224)):
        out = tf(img)
        assert out.shape == (3, 224, 224) and out.dtype == torch.float32


def test_dataset_and_balanced_sampler(tmp_path):
    rows = []
    for i, label in enumerate([0, 1, 1, 1]):
        p = tmp_path / f"{i}.jpg"
        Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(p)
        rows.append({"path": str(p), "label": label, "group": str(i)})
    ds = FaceImageDataset(pd.DataFrame(rows), build_eval_transform(64))
    x, y = ds[1]
    assert x.shape == (3, 64, 64) and y.item() == 1.0

    sampler = make_balanced_sampler(ds.labels, seed=0)
    drawn = list(sampler)
    assert len(drawn) == 4 and all(0 <= i < 4 for i in drawn)
    w = torch.as_tensor(sampler.weights)
    assert w[0] == pytest.approx(3 * w[1])  # the lone REAL is weighted 3x


def test_robust_augmentations_keep_shape_and_change_pixels():
    from PIL import Image

    from src.data.augment import RandomCompression, RandomDownscale

    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (128, 128, 3), dtype=np.uint8))
    for aug in (RandomDownscale(1.0, [0.3, 0.5]), RandomCompression(1.0, [30, 40], webp_share=1.0)):
        out = aug(img)
        assert out.size == img.size and out.mode == "RGB"
        assert not np.array_equal(np.asarray(out), np.asarray(img))
    assert RandomDownscale(0.0, [0.3, 0.5])(img) is img  # p=0 -> untouched


def test_train_transform_with_all_augmentations_on():
    cfg = load_config(
        overrides=[
            "augment.downscale_p=1.0",
            "augment.webp_share=0.5",
            "augment.crop_p=0.5",
            "augment.color_jitter_p=0.5",
        ]
    )
    from PIL import Image

    tf = build_train_transform(224, cfg.augment)
    x = tf(Image.fromarray(np.zeros((300, 260, 3), np.uint8)))
    assert tuple(x.shape) == (3, 224, 224)


def test_folder_sources_split(tmp_path):
    from src.data.splits import folder_sources_split

    def make(folder, n):
        (tmp_path / folder).mkdir(parents=True)
        for i in range(n):
            Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(
                tmp_path / folder / f"{folder.replace('/', '_')}{i}.png"
            )

    make("mj", 40)
    make("real", 60)
    make("real/Invalids", 5)
    make("sdxl", 10)
    sources = [
        {"name": "mj", "dir": str(tmp_path / "mj"), "label": 1, "family": "diffusion"},
        {
            "name": "real",
            "dir": str(tmp_path / "real"),
            "label": 0,
            "max": 40,
            "exclude": ["/Invalids/"],
        },
        {"name": "sdxl", "dir": str(tmp_path / "sdxl"), "label": 1, "role": "unseen"},
    ]
    s = folder_sources_split(sources, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=0)
    assert len(s["unseen"]) == 10 and set(s["unseen"].source) == {"sdxl"}
    trainable = pd.concat([s["train"], s["val"], s["test"]])
    assert len(trainable) == 80  # 40 mj + 40 of 60 real; Invalids excluded
    assert not trainable.path.str.contains("Invalids").any()
    assert len(s["train"]) == 56 and set(s["train"].source) == {"mj", "real"}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not set(s[a].group) & set(s[b].group)  # no leakage between splits
    with pytest.raises(ValueError):
        folder_sources_split([{**sources[0], "role": "bogus"}], {"train": 1.0}, 0)
