"""Unit tests for src.utils."""

import random

import numpy as np
import pytest
import torch

from src.utils import compute_metrics, equal_error_rate, load_config, resolve_path, set_seed
from src.utils.config import PROJECT_ROOT, deep_merge


def test_default_config_loads_with_attribute_access():
    cfg = load_config()
    assert cfg.project.seed == 42
    assert cfg.decision.fake_threshold == 0.70
    assert cfg.decision.real_threshold < cfg.decision.fake_threshold
    split = cfg.data.split
    assert split.train + split.val + split.test == pytest.approx(1.0)


def test_dotted_overrides_are_typed():
    cfg = load_config(overrides=["train.epochs=3", "model.pretrained=false"])
    assert cfg.train.epochs == 3
    assert cfg.model.pretrained is False


def test_unknown_override_key_raises():
    with pytest.raises(KeyError):
        load_config(overrides=["train.not_a_key=1"])


def test_override_file(tmp_path):
    override = tmp_path / "exp.yaml"
    override.write_text("train:\n  lr: 0.001\n")
    cfg = load_config(override_path=override)
    assert cfg.train.lr == 0.001
    assert cfg.train.epochs == 5  # untouched keys survive the merge


def test_deep_merge_does_not_mutate_base():
    base = {"a": {"b": 1, "c": 2}}
    merged = deep_merge(base, {"a": {"b": 9}})
    assert merged == {"a": {"b": 9, "c": 2}}
    assert base == {"a": {"b": 1, "c": 2}}


def test_resolve_path_is_project_relative():
    assert resolve_path("models") == PROJECT_ROOT / "models"


def test_set_seed_is_reproducible():
    set_seed(123)
    a = (random.random(), np.random.rand(), torch.rand(1).item())
    set_seed(123)
    b = (random.random(), np.random.rand(), torch.rand(1).item())
    assert a == b


def test_metrics_perfect_classifier():
    y_true = [0, 0, 1, 1]
    y_prob = [0.1, 0.2, 0.8, 0.9]
    m = compute_metrics(y_true, y_prob)
    assert m["accuracy"] == 1.0
    assert m["auc"] == 1.0
    assert m["f1"] == 1.0
    assert m["eer"] == pytest.approx(0.0)
    assert m["confusion_matrix"] == [[2, 0], [0, 2]]


def test_eer_random_scores_near_half():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 5000)
    y_prob = rng.random(5000)
    assert equal_error_rate(y_true, y_prob) == pytest.approx(0.5, abs=0.05)


def test_metrics_single_class_gives_nan_auc():
    m = compute_metrics([1, 1, 1], [0.9, 0.8, 0.7])
    assert np.isnan(m["auc"])
