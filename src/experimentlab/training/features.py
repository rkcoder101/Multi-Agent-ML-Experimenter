"""Feature typing plus a resource estimate made *before* any transformation is fitted.

Estimates use development rows only, and they are upper bounds: every training fold is a
subset of the development rows, so a fold cannot have more categories or missing columns.

``excluded`` holds only the user's declared exclusions. Uninformative (constant or empty)
columns are decided per training fold inside the Pipeline (DropUninformativeColumns).
One shortcut is still sound here: a column that is uninformative on all development rows
is uninformative in every training fold, so if *every* column is, the plan fails early.
"""

from __future__ import annotations

import pandas as pd

from experimentlab.config import DataLimits
from experimentlab.contracts import FeaturePlan, TaskSpec, ValidationIssue
from experimentlab.data.loader import DataValidationError
from experimentlab.data.splits import DevelopmentSet

SPARSE_THRESHOLD = 0.3  # ColumnTransformer emits sparse output below this density
BYTES_PER_VALUE = 8  # float64
BYTES_PER_INDEX = 4  # int32 CSR column index


def estimate_width(X: pd.DataFrame, numeric, categorical, max_categories: int):
    """Return (width, nonzeros_per_row_upper_bound)."""
    width = nnz = 0
    for col in numeric:
        has_missing = bool(X[col].isna().any())
        width += 1 + has_missing  # value + missing indicator
        nnz += 1 + has_missing
    for col in categorical:
        levels = int(X[col].nunique(dropna=True)) + bool(X[col].isna().any())
        width += min(levels, max_categories)
        nnz += 1  # exactly one active column per row (zero if unseen and no infrequent bin)
    return width, nnz


def _uninformative(s: pd.Series) -> bool:
    return bool(s.isna().all()) or s.nunique(dropna=False) <= 1


def build_feature_plan(dev: DevelopmentSet, spec: TaskSpec, limits: DataLimits) -> FeaturePlan:
    excluded = dict(spec.declared_exclusions)
    if spec.target_column in dev.X.columns:  # never silently treat the target as a feature
        raise ValueError("target column present in development features")
    usable = [c for c in dev.X.columns if c not in excluded]
    numeric = tuple(c for c in usable if pd.api.types.is_numeric_dtype(dev.X[c]))
    categorical = tuple(c for c in usable if c not in numeric)
    if not usable or all(_uninformative(dev.X[c]) for c in usable):
        raise DataValidationError(
            ValidationIssue(
                code="no_features",
                severity="error",
                message="no usable features: every remaining column is excluded, constant or "
                "empty in the development rows",
                guidance="Review excluded_columns / identifier_columns in the task spec.",
            )
        )

    rows = len(dev.X)
    width, nnz = estimate_width(dev.X, numeric, categorical, limits.max_categories)
    dense_mb = rows * width * BYTES_PER_VALUE / 1024**2
    sparse_mb = rows * nnz * (BYTES_PER_VALUE + BYTES_PER_INDEX) / 1024**2 + rows * 8 / 1024**2

    if width > limits.max_encoded_width:
        raise DataValidationError(
            ValidationIssue(
                code="limit_encoded_width",
                severity="error",
                message=f"estimated encoded width {width} exceeds {limits.max_encoded_width}",
                guidance="Exclude wide categorical columns, lower data.max_categories, or "
                "raise data.max_encoded_width (hard ceiling 20000).",
                details={"observed": width, "limit": limits.max_encoded_width},
            )
        )
    chosen_mb = sparse_mb if (nnz / max(width, 1)) < SPARSE_THRESHOLD else dense_mb
    if chosen_mb > limits.max_matrix_mb:
        raise DataValidationError(
            ValidationIssue(
                code="limit_memory",
                severity="error",
                message=f"estimated training matrix {chosen_mb:.1f} MB exceeds "
                f"{limits.max_matrix_mb} MB",
                guidance="Use fewer rows or columns, or raise data.max_matrix_mb if RAM allows.",
                details={"observed_mb": round(chosen_mb, 2), "limit_mb": limits.max_matrix_mb},
            )
        )
    return FeaturePlan(
        numeric=numeric,
        categorical=categorical,
        excluded=dict(sorted(excluded.items())),
        estimated_width=width,
        estimated_dense_mb=round(dense_mb, 3),
        estimated_sparse_mb=round(sparse_mb, 3),
    )
