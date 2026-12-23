"""The sealed holdout vault: the only holder of holdout rows.

Development code gets a ``DevelopmentSet`` without holdout rows. Agents, tools, views and
reports never receive this object (``orchestration/context.py`` drops it at once).

Phase 5 adds exactly one way to use the holdout: ``evaluate_locked``. It needs a
``SelectionLock`` whose hash matches the selection record that the finalization service
persisted *before* calling it, so the model was fixed by development CV alone. Each vault
instance evaluates at most once; ``score()`` (the generic Phase 2 entry point) still
refuses everything. The vault returns metrics plus the model's own per-row predictions
(predicted labels and positive-class scores, in holdout row order); holdout rows and labels
never leave it.

Phase 6 adds ``paired_difference``: given the stored holdout predictions of two finalized
models on this same split, it returns aggregate statistics of their macro-F1 difference
(paired bootstrap over holdout rows). Labels are used inside the vault only. It is called
only after both selections were locked and scored, so it cannot influence any choice.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class HoldoutSealedError(PermissionError):
    """Raised on any holdout use other than one locked finalization evaluation."""


@dataclass(frozen=True)
class SelectionLock:
    """Proof that a selection was persisted (immutable) before the holdout is touched."""

    trial_id: str
    selection_sha256: str
    persisted_sha256: str  # read back from the run database after the commit

    @property
    def valid(self) -> bool:
        return bool(self.selection_sha256) and self.selection_sha256 == self.persisted_sha256


class FinalizationService:
    def __init__(self, X_holdout: pd.DataFrame, y_holdout: np.ndarray, split_id: str):
        self.__X = X_holdout  # name-mangled: not part of the public surface
        self.__y = y_holdout
        self.split_id = split_id
        self.denied_requests = 0
        self.scores_computed = 0

    @property
    def holdout_size(self) -> int:
        return len(self.__y)

    @property
    def holdout_row_numbers(self) -> tuple[int, ...]:
        """Row numbers only (for disjointness checks); never features or labels."""
        return tuple(int(i) for i in self.__X.index)

    def score(self, *_args, **_kwargs):
        self.denied_requests += 1
        raise HoldoutSealedError(
            "holdout scoring is only available through finalization (evaluate_locked with a "
            "persisted selection lock)"
        )

    def evaluate_locked(self, model, lock: SelectionLock, class_names: tuple[str, str]) -> dict:
        """Score a fitted pipeline once on the holdout; returns metrics only."""
        from experimentlab.finalization.metrics import classification_metrics

        if not isinstance(lock, SelectionLock) or not lock.valid:
            self.denied_requests += 1
            raise HoldoutSealedError("holdout evaluation needs a persisted selection lock")
        if self.scores_computed:
            self.denied_requests += 1
            raise HoldoutSealedError("this vault has already evaluated the holdout once")
        self.scores_computed += 1
        y_pred = np.asarray(model.predict(self.__X))
        proba = None
        if hasattr(model, "predict_proba"):
            p = np.asarray(model.predict_proba(self.__X))
            classes = list(getattr(model, "classes_", [0, 1]))
            proba = p[:, classes.index(1)] if 1 in classes else np.zeros(len(self.__y))
        metrics = classification_metrics(self.__y, y_pred, proba, class_names)
        metrics["_row_predictions"] = {
            "rows": [int(i) for i in self.__X.index],
            "predicted": [int(v) for v in y_pred],
            "score": None if proba is None else [round(float(v), 6) for v in proba],
        }
        return metrics

    def paired_difference(
        self,
        rows: list[int],
        pred_a: list[int],
        pred_b: list[int],
        *,
        resamples: int = 2000,
        seed: int = 20261219,
    ) -> dict:
        """Macro-F1 difference (a minus b) of two finalized models on this holdout, with a
        paired percentile bootstrap over holdout rows. Aggregates only.

        The interval describes holdout-sampling uncertainty of the difference between these
        two fixed fitted models on this split. It does not cover variation across seeds,
        datasets or training randomness, and it is not a significance test."""
        if list(rows) != [int(i) for i in self.__X.index]:
            raise HoldoutSealedError("predictions do not belong to this holdout (row order)")
        a, b = np.asarray(pred_a, dtype=int), np.asarray(pred_b, dtype=int)
        y = np.asarray(self.__y, dtype=int)
        if not (len(a) == len(b) == len(y)):
            raise HoldoutSealedError("prediction lengths differ from the holdout")

        point = float(_macro_f1(y[None, :], a[None, :])[0] - _macro_f1(y[None, :], b[None, :])[0])
        rng = np.random.default_rng(seed)
        n = len(y)
        idx = rng.integers(0, n, (resamples, n))
        stats = _macro_f1(y[idx], a[idx]) - _macro_f1(y[idx], b[idx])
        lo, hi = np.percentile(stats, [2.5, 97.5])
        return {
            "n_rows": int(n),
            "delta_macro_f1": float(point),
            "bootstrap_95": [float(lo), float(hi)],
            "share_resamples_a_better": float(np.mean(stats > 0)),
            "disagreeing_rows": int(np.sum(a != b)),
            "resamples": resamples,
            "seed": seed,
        }


def _macro_f1(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Binary macro F1 per row of 2-D arrays (labels 0/1; undefined F1 counts as 0, the
    same convention as sklearn's ``zero_division=0``)."""
    out = np.zeros(y.shape[0])
    for cls in (0, 1):
        tp = np.sum((p == cls) & (y == cls), axis=1)
        fp = np.sum((p == cls) & (y != cls), axis=1)
        fn = np.sum((p != cls) & (y == cls), axis=1)
        denom = 2 * tp + fp + fn
        out += np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return out / 2
