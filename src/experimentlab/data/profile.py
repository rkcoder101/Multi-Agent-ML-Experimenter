"""Descriptive profile of development rows only (the holdout is never profiled).

Used for reports now and, from Phase 3, as the agents' view of the data via opaque
column ids. It is not used to fit any preprocessing.
"""

from __future__ import annotations

import numpy as np

from experimentlab.contracts import ColumnProfile, DatasetProfile, FeaturePlan
from experimentlab.data.splits import DevelopmentSet


def profile_development(dev: DevelopmentSet, plan: FeaturePlan) -> DatasetProfile:
    X = dev.X
    columns = []
    for i, col in enumerate(X.columns, start=1):
        s = X[col]
        non_null = s.dropna()
        role = (
            "numeric"
            if col in plan.numeric
            else "categorical"
            if col in plan.categorical
            else "excluded"
        )
        numeric_summary = top = None
        if role == "numeric" and len(non_null):
            q = np.quantile(non_null.astype(float), [0.0, 0.25, 0.5, 0.75, 1.0])
            numeric_summary = {
                "min": float(q[0]),
                "p25": float(q[1]),
                "median": float(q[2]),
                "p75": float(q[3]),
                "max": float(q[4]),
                "mean": float(non_null.mean()),
                "std": float(non_null.std(ddof=1)) if len(non_null) > 1 else 0.0,
            }
        elif role == "categorical":
            top = {str(k): int(v) for k, v in non_null.value_counts().head(10).items()}
        columns.append(
            ColumnProfile(
                column_id=f"c{i:03d}",
                name=col,
                role=role,
                missing_fraction=round(float(s.isna().mean()), 6),
                n_unique=int(non_null.nunique()),
                numeric_summary=numeric_summary,
                top_categories=top,
                exclusion_reason=plan.excluded.get(col),
            )
        )
    neg, pos = dev.class_names
    counts = {neg: int((dev.y == 0).sum()), pos: int((dev.y == 1).sum())}
    return DatasetProfile(n_rows=len(X), class_counts=counts, columns=tuple(columns))
