"""Task validation in two stages.

1. ``check_eligibility`` (all rows, before the split): only what splitting needs. That means
   spec scope, target type and class counts, declared-identifier repeats, unknown columns
   and duplicate rows. Holdout rows are necessarily included here, because a split cannot
   be planned without knowing whether one is possible. The results are counts and codes for
   the human; agents see only codes (see orchestration/views.py).
2. ``audit_columns`` (development rows only, after the split): column-level findings, i.e.
   identifier-like, temporal, high cardinality, missingness and uninformative columns.

No feature-target statistic (correlation, per-class means, ...) is computed here.

Severity contract:
  error    the task cannot run (unsupported, invalid, or over a resource limit)
  clarify  a human must answer through an explicit TaskSpec field before running
  warning  run proceeds; the decision is recorded (e.g. constant column excluded)
Suspicious columns (identifiers, high cardinality, dates) are never dropped automatically:
they raise ``clarify`` and stay until the user excludes or confirms them.
"""

from __future__ import annotations

import difflib
import re
import warnings

import numpy as np
import pandas as pd

from experimentlab.config import DataLimits
from experimentlab.contracts import TaskSpec, ValidationIssue, ValidationReport
from experimentlab.data.labels import label_str
from experimentlab.data.loader import LoadedDataset
from experimentlab.data.splits import make_split_plan

ID_TOKENS = {"id", "ids", "uuid", "guid", "key", "pk"}
TIME_TOKENS = {"date", "time", "timestamp", "datetime", "ts", "year", "month", "day", "week"}
IMBALANCE_WARN_SHARE = 0.05
HIGH_MISSING_SHARE = 0.5
ID_UNIQUE_RATIO = 0.95
DATE_PARSE_SHARE = 0.9


def name_tokens(name: str) -> set[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)  # customerId -> customer Id
    return {t for t in re.split(r"[^a-z0-9]+", spaced.lower()) if t}


def _issue(code, severity, message, column=None, guidance="", **details) -> ValidationIssue:
    return ValidationIssue(
        code=code,
        severity=severity,
        message=message,
        column=column,
        guidance=guidance,
        details=details,
    )


def _looks_like_dates(s: pd.Series) -> bool:
    sample = s.dropna().astype(str).head(200)
    if len(sample) < 5 or not sample.str.contains(r"\d", regex=True).all():
        return False
    if not sample.str.contains(r"[-/:]", regex=True).mean() >= DATE_PARSE_SHARE:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return parsed.notna().mean() >= DATE_PARSE_SHARE


def _looks_like_row_index(s: pd.Series) -> bool:
    """Unique integers densely covering a range (a row number or sequential id).

    The span test allows a 2x gap so it still fires on the development subset (~80%).
    """
    if not pd.api.types.is_integer_dtype(s) or s.isna().any() or len(s) < 20:
        return False
    return s.is_unique and int(s.max()) - int(s.min()) + 1 <= 2 * len(s)


def _target_issues(frame, spec, limits) -> tuple[list[ValidationIssue], dict[str, int]]:
    issues: list[ValidationIssue] = []
    target = spec.target_column
    y = frame[target]
    n_missing = int(y.isna().sum())
    if n_missing:
        if spec.missing_target_policy == "drop_rows":
            issues.append(
                _issue(
                    "missing_target_dropped",
                    "warning",
                    f"{n_missing} rows with a missing target will be dropped before splitting",
                    target,
                    n_rows=n_missing,
                )
            )
        else:
            issues.append(
                _issue(
                    "missing_target_values",
                    "clarify",
                    f"{n_missing} rows have no target value",
                    target,
                    "Rows without a label cannot be used for training or evaluation. Set "
                    'missing_target_policy = "drop_rows" to drop them, or fix the source data.',
                    n_rows=n_missing,
                )
            )
    y = y.dropna()
    labels = y.map(label_str)
    counts = labels.value_counts().sort_index()
    class_counts = {str(k): int(v) for k, v in counts.items()}
    n_classes = len(counts)

    if n_classes < 2:
        issues.append(
            _issue(
                "unsupported_single_class",
                "error",
                f"target has {n_classes} distinct value(s); binary classification needs 2",
                target,
                "Check the target column and file; a model cannot be trained on one class.",
            )
        )
        return issues, class_counts
    if n_classes > 2:
        numeric = pd.api.types.is_numeric_dtype(frame[target])
        non_integer = numeric and not np.all(np.mod(y.astype(float), 1) == 0)
        multilabel = (not numeric) and labels.str.contains(r"[,;|]", regex=True).any()
        if non_integer or (numeric and n_classes > 10):
            code, what = "unsupported_regression", "a continuous (regression) target"
        elif multilabel:
            code, what = "unsupported_multilabel", "possibly multilabel values"
        else:
            code, what = "unsupported_multiclass", f"{n_classes} classes"
        issues.append(
            _issue(
                code,
                "error",
                f"target has {what}; only binary classification is supported",
                target,
                "Recode the target to exactly two classes (e.g. 'positive class vs rest') "
                "outside the app, record that decision, and confirm the new task spec.",
                n_classes=n_classes,
            )
        )
        return issues, class_counts

    pos = label_str(spec.positive_label)
    if pos not in class_counts:
        issues.append(
            _issue(
                "positive_label_not_found",
                "error",
                f"positive_label {pos!r} not among target values {sorted(class_counts)}",
                target,
                "Set positive_label to one of the observed values.",
            )
        )
    minority = min(class_counts.values())
    share = minority / sum(class_counts.values())
    if minority < limits.min_minority_count:
        issues.append(
            _issue(
                "insufficient_minority",
                "error",
                f"minority class has {minority} rows; at least {limits.min_minority_count} "
                "are needed for a stratified holdout plus CV folds",
                target,
                "Collect more minority examples. Lowering data.min_minority_count makes "
                "fold scores very noisy.",
                observed=minority,
                limit=limits.min_minority_count,
            )
        )
    elif share < IMBALANCE_WARN_SHARE:
        issues.append(
            _issue(
                "imbalanced_target",
                "warning",
                f"minority class is {share:.1%} of rows; macro F1 will be noisy",
                target,
                share=round(share, 4),
            )
        )
    usable = len(y)
    if usable < limits.min_rows:
        issues.append(
            _issue(
                "too_few_rows",
                "error",
                f"{usable} labelled rows; at least {limits.min_rows} are required",
                target,
                observed=usable,
                limit=limits.min_rows,
            )
        )
    return issues, class_counts


def _duplicate_issues(frame, spec, feature_cols) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if not feature_cols:
        return issues
    target = spec.target_column
    labelled = frame[frame[target].notna()]
    exact = int(labelled.duplicated(subset=[*feature_cols, target], keep="first").sum())
    feat_groups = labelled.groupby(feature_cols, dropna=False, sort=False)[target].nunique()
    conflicting = int((feat_groups > 1).sum())
    if exact:
        if spec.duplicate_policy == "unresolved":
            issues.append(
                _issue(
                    "duplicate_rows",
                    "clarify",
                    f"{exact} rows duplicate an earlier row (features and target)",
                    None,
                    "Duplicates can land on both sides of a split and inflate scores. Set "
                    'duplicate_policy = "drop_exact" (keep first occurrence) if they are '
                    'copies, or "keep" if they are genuinely distinct events.',
                    n_rows=exact,
                )
            )
        else:
            verb = "will be dropped" if spec.duplicate_policy == "drop_exact" else "kept by user"
            issues.append(
                _issue(
                    f"duplicates_{spec.duplicate_policy}",
                    "warning",
                    f"{exact} duplicate rows {verb}",
                    n_rows=exact,
                )
            )
    if conflicting:
        issues.append(
            _issue(
                "conflicting_duplicates",
                "warning",
                f"{conflicting} groups of identical features carry different targets",
                None,
                "This is label noise and caps achievable accuracy; it is not auto-resolved.",
                n_groups=conflicting,
            )
        )
    return issues


def audit_columns(X: pd.DataFrame, spec: TaskSpec, limits: DataLimits) -> list[ValidationIssue]:
    """Column findings on development rows only (``X`` must not contain holdout rows)."""
    issues: list[ValidationIssue] = []
    n = len(X)
    confirmed = set(spec.confirmed_features)
    excluded = set(spec.declared_exclusions)
    for col in X.columns:
        if col == spec.target_column or col in excluded:
            continue
        s = X[col]
        non_null = s.dropna()
        n_unique = int(non_null.nunique())
        if non_null.empty or s.nunique(dropna=False) <= 1:
            code = "all_missing_feature" if non_null.empty else "constant_feature"
            what = "entirely missing" if non_null.empty else "constant"
            issues.append(
                _issue(
                    code,
                    "warning",
                    f"{what} in development rows; excluded inside each training fold where it "
                    "is constant or empty (recorded per fold)",
                    col,
                )
            )
            continue
        miss = 1 - len(non_null) / n
        if miss > HIGH_MISSING_SHARE:
            issues.append(
                _issue(
                    "high_missingness",
                    "warning",
                    f"{miss:.0%} missing; kept, imputed with a missing indicator",
                    col,
                )
            )
        if col in confirmed:
            continue

        tokens = name_tokens(col)
        is_text = s.dtype == object
        unique_ratio = n_unique / len(non_null)
        id_by_name = bool(tokens & ID_TOKENS)
        id_by_value = (is_text and unique_ratio >= ID_UNIQUE_RATIO and n >= 20) or (
            _looks_like_row_index(s)
        )
        resolve = (
            f"Add {col!r} to identifier_columns or excluded_columns, or to "
            "confirmed_features if it is a genuine predictor."
        )
        if id_by_name and n_unique < len(non_null):
            issues.append(
                _issue(
                    "possible_entity_grouping",
                    "clarify",
                    f"identifier-like column repeats ({n_unique} values over {len(non_null)} "
                    "rows); rows may share entities",
                    col,
                    "If rows share an entity (same customer/patient), the task is grouped and "
                    "unsupported: random splits would leak. Otherwise " + resolve,
                    n_unique=n_unique,
                )
            )
            continue
        # Temporal before value-based identifier: unique date strings look like ids too.
        if not id_by_name and (tokens & TIME_TOKENS or (is_text and _looks_like_dates(s))):
            issues.append(
                _issue(
                    "temporal_column",
                    "clarify",
                    "column looks temporal; time-ordered tasks are unsupported",
                    col,
                    "Confirm rows are not time-ordered (time_ordered = false). Then add the "
                    "column to excluded_columns, or to confirmed_features to treat it as an "
                    "ordinary feature.",
                )
            )
            continue
        if id_by_name or id_by_value:
            issues.append(
                _issue(
                    "possible_identifier",
                    "clarify",
                    f"column looks like an identifier ({n_unique} unique of {len(non_null)})",
                    col,
                    "Identifiers memorise rows and do not generalise. " + resolve,
                    unique_ratio=round(unique_ratio, 4),
                )
            )
            continue
        if is_text and n_unique > limits.max_categories:
            issues.append(
                _issue(
                    "high_cardinality",
                    "clarify",
                    f"{n_unique} categories; one-hot encoding keeps the {limits.max_categories - 1}"
                    " most frequent per training fold and maps the rest to 'infrequent'",
                    col,
                    "Exclude it (excluded_columns) or accept the capped encoding "
                    "(confirmed_features). It may be free text or an identifier.",
                    n_unique=n_unique,
                    limit=limits.max_categories,
                )
            )
    return issues


def check_eligibility(ds: LoadedDataset, spec: TaskSpec, limits: DataLimits) -> ValidationReport:
    """Pre-split checks on all rows: can this task be split and trained at all?"""
    frame = ds.frame
    issues: list[ValidationIssue] = []

    if not spec.rows_independent:
        issues.append(
            _issue(
                "unsupported_grouped",
                "error",
                "task spec says rows share entities (rows_independent = false)",
                guidance="Grouped data needs group-aware splits, which are out of scope. "
                "Aggregate to one row per entity, or wait for a later extension.",
            )
        )
    if spec.time_ordered:
        issues.append(
            _issue(
                "unsupported_time_series",
                "error",
                "task spec says rows are time-ordered (time_ordered = true)",
                guidance="Time-series need forward-chaining splits, which are out of scope.",
            )
        )

    columns = list(frame.columns)
    if spec.target_column not in columns:
        close = difflib.get_close_matches(spec.target_column, columns, n=3)
        issues.append(
            _issue(
                "missing_target_column",
                "error",
                f"target column {spec.target_column!r} not found",
                guidance=f"Did you mean one of {close}?" if close else "Check target_column.",
            )
        )
        return _report(ds, issues, {})

    referenced = {
        *spec.identifier_columns,
        *spec.unavailable_at_prediction,
        *spec.excluded_columns,
        *spec.confirmed_features,
    }
    for col in sorted(referenced - set(columns)):
        issues.append(
            _issue("unknown_column", "error", "task spec names a column not in the CSV", col)
        )

    for col in spec.identifier_columns:
        if col in frame and frame[col].dropna().duplicated().any():
            n_rep = int(frame[col].dropna().duplicated(keep=False).sum())
            issues.append(
                _issue(
                    "grouped_rows_detected",
                    "error",
                    f"declared identifier repeats: {n_rep} rows share an ID with another row",
                    col,
                    "Rows share entities, so random splits would leak across folds. Grouped "
                    "tasks are unsupported; aggregate to one row per entity.",
                    n_rows=n_rep,
                )
            )

    target_issues, class_counts = _target_issues(frame, spec, limits)
    issues.extend(target_issues)

    excluded = set(spec.declared_exclusions)
    feature_cols = [c for c in columns if c != spec.target_column and c not in excluded]
    if not feature_cols:
        issues.append(_issue("no_features", "error", "no feature columns remain"))
    issues.extend(_duplicate_issues(frame, spec, feature_cols))
    return _report(ds, issues, class_counts)


def validate_dataset(
    ds: LoadedDataset,
    spec: TaskSpec,
    limits: DataLimits,
    *,
    seed: int = 42,
    holdout_fraction: float = 0.2,
    n_folds: int = 3,
) -> ValidationReport:
    """Human-facing report: eligibility, then (if splittable) a column audit of dev rows.

    The split parameters must match the run's, so the audited rows equal the run's
    development rows. If eligibility has errors or open row-level questions, the column
    audit waits until they are resolved.
    """
    report = check_eligibility(ds, spec, limits)
    if report.status != "ok":
        return report
    frame = apply_resolutions(ds.frame, spec)
    plan = make_split_plan(frame, spec, ds.fingerprint, seed, holdout_fraction, n_folds)
    X_dev = frame.loc[list(plan.dev_rows)].drop(columns=[spec.target_column])
    issues = [*report.issues, *audit_columns(X_dev, spec, limits)]
    return _report(ds, issues, report.class_counts)


def _report(ds, issues, class_counts) -> ValidationReport:
    if any(i.severity == "error" for i in issues):
        status = "invalid"
    elif any(i.severity == "clarify" for i in issues):
        status = "needs_clarification"
    else:
        status = "ok"
    return ValidationReport(
        status=status,
        dataset_fingerprint=ds.fingerprint,
        n_rows=len(ds.frame),
        n_columns=ds.frame.shape[1],
        class_counts=class_counts,
        issues=tuple(issues),
    )


def apply_resolutions(frame: pd.DataFrame, spec: TaskSpec) -> pd.DataFrame:
    """Apply the user's recorded row-level decisions. Keeps original row numbers as index."""
    out = frame
    if spec.missing_target_policy == "drop_rows":
        out = out[out[spec.target_column].notna()]
    if spec.duplicate_policy == "drop_exact":
        excluded = set(spec.declared_exclusions)
        cols = [c for c in out.columns if c not in excluded]
        out = out[~out.duplicated(subset=cols, keep="first")]
    return out
