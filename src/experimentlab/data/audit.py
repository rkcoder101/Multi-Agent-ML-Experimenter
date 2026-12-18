"""Leakage signals for the data auditor, computed on development rows within CV folds.

For each planned feature, a one-split decision tree (a "stump") is trained on that single
column in each training fold and scored (macro F1) on the fold's validation rows. A column
whose stump alone scores near-perfectly is a typical post-outcome field (e.g. a
cancellation timestamp for a churn label). The signal only triggers a *question to the
human*; nothing is dropped automatically, and the holdout is never touched.
"""

from __future__ import annotations

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from experimentlab.contracts import FeaturePlan
from experimentlab.data.splits import DevelopmentSet
from experimentlab.data.validation import name_tokens
from experimentlab.training.metrics import fold_metrics

POST_OUTCOME_TOKENS = {
    "outcome",
    "result",
    "cancel",
    "cancelled",
    "canceled",
    "cancellation",
    "refund",
    "closed",
    "resolution",
    "final",
    "after",
    "post",
    "label",
    "target",
}
STUMP_LEAKAGE_F1 = 0.95


def _stump(categorical: bool) -> Pipeline:
    if categorical:
        prep = Pipeline(
            [
                ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=20)),
            ]
        )
    else:
        prep = SimpleImputer(strategy="median", add_indicator=True)
    return Pipeline([("prep", prep), ("tree", DecisionTreeClassifier(max_depth=1, random_state=0))])


def stump_scores(dev: DevelopmentSet, plan: FeaturePlan) -> dict[str, float]:
    """Mean validation macro F1 of a single-column stump, per planned feature."""
    out: dict[str, float] = {}
    for col in (*plan.numeric, *plan.categorical):
        X = dev.X[[col]]
        if X[col].nunique(dropna=False) <= 1:
            continue
        scores = []
        for tr, va in dev.folds:
            model = _stump(col in plan.categorical).fit(X.iloc[tr], dev.y[tr])
            scores.append(
                fold_metrics(dev.y[va], model.predict(X.iloc[va]), ("0", "1"))["macro_f1"]
            )
        out[col] = round(float(np.mean(scores)), 4)
    return out


def leakage_signals(dev: DevelopmentSet, plan: FeaturePlan, confirmed: set[str]) -> list[dict]:
    """Columns that look like post-outcome fields. Confirmed features are not re-flagged."""
    signals = []
    for col, f1 in stump_scores(dev, plan).items():
        if col in confirmed:
            continue
        named = bool(name_tokens(col) & POST_OUTCOME_TOKENS)
        if f1 >= STUMP_LEAKAGE_F1:
            signals.append(
                {
                    "column": col,
                    "severity": "clarify",
                    "stump_macro_f1": f1,
                    "post_outcome_name": named,
                }
            )
        elif named:
            signals.append(
                {
                    "column": col,
                    "severity": "warning",
                    "stump_macro_f1": f1,
                    "post_outcome_name": True,
                }
            )
    return signals
