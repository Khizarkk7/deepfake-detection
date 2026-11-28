"""Test-set evaluation: metrics JSON, ROC curve and confusion matrix figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless (Kaggle / CI)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from src.utils import compute_metrics  # noqa: E402


def plot_roc(y_true: np.ndarray, y_prob: np.ndarray, auc: float, out_path: Path) -> Path:
    """Save a ROC curve figure."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], ls="--", c="gray", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_confusion(cm: list[list[int]], out_path: Path) -> Path:
    """Save a confusion matrix figure (rows = true, cols = predicted; 0 = REAL, 1 = FAKE)."""
    cm_arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm_arr, cmap="Blues")
    labels = ["REAL", "FAKE"]
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=labels, yticklabels=labels)
    ax.set(xlabel="Predicted", ylabel="True", title="Confusion matrix")
    thresh = cm_arr.max() / 2 if cm_arr.size else 0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                int(cm_arr[i, j]),
                ha="center",
                va="center",
                color="white" if cm_arr[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def write_report(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    out_dir: str | Path,
    name: str,
    extra: dict | None = None,
) -> dict:
    """Compute metrics and write ``<name>_metrics.json``, ``<name>_roc.png``, ``<name>_cm.png``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = compute_metrics(y_true, y_prob)
    metrics["n_samples"] = int(len(y_true))
    metrics["n_fake"] = int(np.sum(y_true))
    if extra:
        metrics.update(extra)
    with open(out_dir / f"{name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    if not np.isnan(metrics["auc"]):
        plot_roc(y_true, y_prob, metrics["auc"], out_dir / f"{name}_roc.png")
    plot_confusion(metrics["confusion_matrix"], out_dir / f"{name}_cm.png")
    return metrics
