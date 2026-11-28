"""Tests for Grad-CAM, quality scoring, the decision rule and threshold tuning."""

import cv2
import numpy as np
import pytest
import torch

from scripts.tune_thresholds import suggest_thresholds, summarize
from src.inference.decision import FAKE, REAL, UNCERTAIN, decide
from src.quality import score_quality
from src.quality.basic import brightness_score
from src.utils import load_config
from src.visual.gradcam import FakeGradCAM, find_target_layer
from src.visual.model import build_model

CFG = load_config()
DEC = {"fake_threshold": 0.70, "real_threshold": 0.30, "min_quality": 0.40}


# ---------- decision rule ----------
@pytest.mark.parametrize(
    "p, label",
    [
        (0.0, REAL),
        (0.30, REAL),
        (0.31, UNCERTAIN),
        (0.5, UNCERTAIN),
        (0.69, UNCERTAIN),
        (0.70, FAKE),
        (1.0, FAKE),
    ],
)
def test_decision_thresholds(p, label):
    assert decide(p, DEC).label == label


def test_decision_confidence_matches_label():
    assert decide(0.9, DEC).confidence == pytest.approx(0.9)
    assert decide(0.1, DEC).confidence == pytest.approx(0.9)


def test_low_quality_forces_uncertain():
    d = decide(0.99, DEC, quality=0.2)
    assert d.label == UNCERTAIN and "quality" in d.reason
    assert decide(0.99, DEC, quality=0.4).label == FAKE  # boundary is inclusive


def test_decision_rejects_bad_inputs():
    with pytest.raises(ValueError):
        decide(1.5, DEC)
    with pytest.raises(ValueError):
        decide(0.5, {**DEC, "real_threshold": 0.8})


def test_default_config_thresholds_match_doc():
    assert decide(0.70, CFG.decision).label == FAKE
    assert decide(0.30, CFG.decision).label == REAL


# ---------- quality ----------
def _texture(seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(60, 200, (224, 224, 3), dtype=np.uint8)


def test_blur_lowers_quality():
    sharp = _texture()
    blurred = cv2.GaussianBlur(sharp, (21, 21), 8)
    qs, qb = score_quality(sharp, CFG.quality), score_quality(blurred, CFG.quality)
    assert qs.blur == 1.0 and qb.blur < 0.5
    assert qb.score < qs.score


def test_dark_image_scores_low_brightness():
    dark = (_texture() * 0.1).astype(np.uint8)
    q = score_quality(dark, CFG.quality)
    assert q.brightness < 0.5 and q.mean_brightness < 30


def test_small_face_lowers_quality():
    img = _texture()
    assert score_quality(img, CFG.quality, face_px=20).face_size == pytest.approx(0.25)
    assert score_quality(img, CFG.quality, face_px=500).face_size == 1.0


def test_brightness_score_edges():
    assert brightness_score(0, (50, 210)) == 0.0
    assert brightness_score(255, (50, 210)) == 0.0
    assert brightness_score(128, (50, 210)) == 1.0


def test_quality_score_range():
    q = score_quality(np.zeros((64, 64, 3), np.uint8), CFG.quality)
    assert 0.0 <= q.score <= 1.0


# ---------- Grad-CAM ----------
def test_gradcam_heatmap_shape_and_range():
    model = build_model({**CFG.model, "pretrained": False}).eval()
    assert find_target_layer(model) is model.conv_head
    cam = FakeGradCAM(model)
    x = torch.randn(2, 3, 96, 96)
    heat = cam.heatmap(x)
    assert heat.shape == (2, 96, 96)
    assert heat.min() >= 0.0 and heat.max() <= 1.0 + 1e-6
    _, overlay = cam.overlay(x[0])
    assert overlay.shape == (96, 96, 3) and overlay.dtype == np.uint8
    cam.close()


# ---------- threshold tuning ----------
def test_suggest_thresholds_separable():
    y = np.array([0] * 100 + [1] * 100)
    p = np.concatenate([np.linspace(0.0, 0.2, 100), np.linspace(0.8, 1.0, 100)])
    real_t, fake_t = suggest_thresholds(y, p, 0.05, 0.05)
    assert real_t < fake_t
    s = summarize(y, p, {**DEC, "real_threshold": real_t, "fake_threshold": fake_t})
    assert s["accuracy_when_decided"] == 1.0 and s["coverage"] > 0.9
