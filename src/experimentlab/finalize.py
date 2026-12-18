"""Finalization service: the only holder of holdout rows.

Phase 2 state: sealed. Every scoring request is refused and counted. Phase 5 will add a
one-time, persisted holdout score for a locked configuration. Nothing else in the codebase
receives holdout rows: development code gets a ``DevelopmentSet`` without them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class HoldoutSealedError(PermissionError):
    """Raised on any attempt to use the holdout before finalization exists (Phase 5)."""


class FinalizationService:
    def __init__(self, X_holdout: pd.DataFrame, y_holdout: np.ndarray, split_id: str):
        self.__X = X_holdout  # name-mangled: not part of the public surface
        self.__y = y_holdout
        self.split_id = split_id
        self.denied_requests = 0
        self.scores_computed = 0  # stays 0 in Phase 2; asserted by tests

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
            "holdout scoring is disabled in Phase 2; it becomes a one-time finalization "
            "step in Phase 5"
        )
