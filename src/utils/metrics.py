"""Binary classification metrics (label 1 = FAKE, 0 = REAL)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def equal_error_rate(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Equal Error Rate: the point where false-positive rate equals false-negative rate."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict[str, float | list]:
    """Compute accuracy, precision, recall, F1, AUC, EER and the confusion matrix.

    Args:
        y_true: Ground-truth labels (0 = real, 1 = fake).
        y_prob: Predicted P(fake) in [0, 1].
        threshold: Probability cut-off used for the hard-label metrics.

    Returns:
        Dict of metric name -> value. AUC/EER are NaN if only one class is present.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_true.shape != y_prob.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_prob {y_prob.shape}")
    y_pred = (y_prob >= threshold).astype(int)

    both_classes = len(np.unique(y_true)) == 2
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_prob)) if both_classes else float("nan"),
        "eer": equal_error_rate(y_true, y_prob) if both_classes else float("nan"),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
