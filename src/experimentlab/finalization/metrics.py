"""Binary classification metrics for the one-time holdout evaluation.

Encoding: y = 1 is the task's positive label, y = 0 the other class (data/splits.py).
Both classes are always scored (labels=[0, 1]); undefined precision counts as 0 and is
reported as such. ROC-AUC and average precision need a score for the positive class and
both classes present in the holdout; otherwise they are ``None`` with a reason.

The default decision rule of each estimator is used (``predict``); no threshold is tuned,
least of all on holdout predictions.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

LABELS = [0, 1]
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 20261218


def _bootstrap_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Descriptive percentile interval for holdout macro F1 (resampling holdout rows with a
    fixed seed). It describes sampling noise of this one holdout; it is not a test."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(y_true)
    stats = np.empty(BOOTSTRAP_RESAMPLES)
    for i in range(BOOTSTRAP_RESAMPLES):
        idx = rng.integers(0, n, n)
        stats[i] = f1_score(
            y_true[idx], y_pred[idx], labels=LABELS, average="macro", zero_division=0.0
        )
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def classification_metrics(y_true, y_pred, proba_pos, class_names: tuple[str, str]) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    neg, pos = class_names
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0.0
    )
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    both = len(set(y_true.tolist())) == 2
    undefined: dict[str, str] = {}
    roc = ap = None
    if proba_pos is None:
        undefined["roc_auc"] = undefined["average_precision"] = "model gives no probabilities"
    elif not both:
        undefined["roc_auc"] = undefined["average_precision"] = "holdout has one class only"
    else:
        scores = np.asarray(proba_pos, dtype=float)
        roc = float(roc_auc_score(y_true, scores))
        ap = float(average_precision_score(y_true, scores))
        if np.unique(scores).size == 1:
            undefined["note"] = (
                "the model gives every row the same score, so ROC-AUC is 0.5 and average "
                "precision equals the positive rate by construction"
            )
    zero_div = [f"precision of {name}" for name, i in ((neg, 0), (pos, 1)) if cm[:, i].sum() == 0]
    if zero_div:
        undefined["zero_division"] = (
            f"{', '.join(zero_div)} undefined (class never predicted); reported as 0"
        )
    lo, hi = _bootstrap_macro_f1(y_true, y_pred)
    per_class = {
        name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for name, i in ((neg, 0), (pos, 1))
    }
    return {
        "n_rows": len(y_true),
        "positive_label": pos,
        "negative_label": neg,
        "macro_f1": float(np.mean(f1)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc": roc,
        "average_precision": ap,
        "positive_rate": float(np.mean(y_true == 1)),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": [neg, pos],
            "rows": "true class",
            "columns": "predicted class",
            "matrix": cm.astype(int).tolist(),
        },
        "macro_f1_bootstrap_95": [lo, hi],
        "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED},
        "undefined": undefined,
        "decision_rule": "estimator default (predict); no threshold tuning",
    }
