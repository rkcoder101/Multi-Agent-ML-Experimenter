"""Frozen, seeded splits: a stratified sealed holdout, then stratified development folds.

The split happens right after eligibility checks and row-level resolutions, before any
profiling, feature typing statistics or model fitting. Every model is evaluated on the same
``SplitPlan.folds``, so comparisons between candidates are paired.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from experimentlab.contracts import FoldIndices, SplitPlan, TaskSpec
from experimentlab.data.labels import label_str
from experimentlab.finalize import FinalizationService


def encode_target(frame: pd.DataFrame, spec: TaskSpec) -> tuple[np.ndarray, tuple[str, str]]:
    """Return y as 0/1 (1 = positive_label) and (negative_name, positive_name)."""
    labels = frame[spec.target_column].map(label_str)
    pos = label_str(spec.positive_label)
    others = sorted(set(labels) - {pos})
    if len(others) != 1:
        raise ValueError("encode_target expects exactly two classes")
    return (labels == pos).to_numpy(dtype=np.int64), (others[0], pos)


def make_split_plan(
    frame: pd.DataFrame,
    spec: TaskSpec,
    dataset_fingerprint: str,
    seed: int,
    holdout_fraction: float,
    n_folds: int,
) -> SplitPlan:
    y, _ = encode_target(frame, spec)
    rows = frame.index.to_numpy()
    dev_rows, holdout_rows, y_dev, _ = train_test_split(
        rows, y, test_size=holdout_fraction, stratify=y, random_state=seed
    )
    order = np.argsort(dev_rows)
    dev_rows, y_dev = dev_rows[order], y_dev[order]
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = tuple(
        FoldIndices(
            train_rows=tuple(int(r) for r in dev_rows[tr]),
            val_rows=tuple(int(r) for r in dev_rows[va]),
        )
        for tr, va in skf.split(np.zeros(len(dev_rows)), y_dev)
    )
    return SplitPlan(
        dataset_fingerprint=dataset_fingerprint,
        seed=seed,
        holdout_fraction=holdout_fraction,
        n_folds=n_folds,
        dev_rows=tuple(int(r) for r in dev_rows),
        holdout_rows=tuple(sorted(int(r) for r in holdout_rows)),
        folds=folds,
    )


@dataclass(frozen=True)
class DevelopmentSet:
    """Development rows only. ``folds`` hold positions into ``X``/``y``."""

    X: pd.DataFrame  # index = original row numbers; target column removed
    y: np.ndarray
    class_names: tuple[str, str]
    folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    split_id: str


def seal(
    frame: pd.DataFrame, spec: TaskSpec, plan: SplitPlan
) -> tuple[DevelopmentSet, FinalizationService]:
    """Partition rows. Holdout rows go only to the FinalizationService."""
    y_all, class_names = encode_target(frame, spec)
    y_series = pd.Series(y_all, index=frame.index)
    features = frame.drop(columns=[spec.target_column])

    dev_index = pd.Index(plan.dev_rows)
    X_dev = features.loc[dev_index]
    y_dev = y_series.loc[dev_index].to_numpy()
    pos_of = pd.Series(np.arange(len(dev_index)), index=dev_index)
    folds = tuple(
        (
            pos_of.loc[list(f.train_rows)].to_numpy(),
            pos_of.loc[list(f.val_rows)].to_numpy(),
        )
        for f in plan.folds
    )
    hold_index = pd.Index(plan.holdout_rows)
    vault = FinalizationService(
        X_holdout=features.loc[hold_index],
        y_holdout=y_series.loc[hold_index].to_numpy(),
        split_id=plan.split_id,
    )
    return DevelopmentSet(X_dev, y_dev, class_names, folds, plan.split_id), vault
