"""Fold metrics. Both classes are always scored (labels=[0, 1]), so a fold where the model
predicts only one class still averages over two classes; undefined precision counts as 0."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

LABELS = [0, 1]


def fold_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: tuple[str, str]) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0.0
    )
    return {
        "macro_f1": float(np.mean(f1)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": {class_names[i]: float(precision[i]) for i in LABELS},
        "recall": {class_names[i]: float(recall[i]) for i in LABELS},
    }


def summarize(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (ddof=1); std is 0.0 for a single value."""
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
