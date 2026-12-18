"""Task eligibility checks: hard errors vs clarifications vs warnings."""

import numpy as np
import pandas as pd
import pytest

from conftest import simple_frame, spec_for, write_csv
from experimentlab.config import DataLimits
from experimentlab.data.loader import DataValidationError, load_csv
from experimentlab.data.splits import make_split_plan, seal
from experimentlab.data.validation import apply_resolutions, validate_dataset
from experimentlab.training.features import build_feature_plan

LIMITS = DataLimits()


def run(tmp_path, frame, spec, limits=LIMITS):
    ds = load_csv(write_csv(tmp_path, frame), limits)
    return ds, validate_dataset(ds, spec, limits)


def codes(report, severity=None):
    return {i.code for i in report.issues if severity is None or i.severity == severity}


def test_clean_frame_is_ok(tmp_path):
    _, report = run(tmp_path, simple_frame(), spec_for())
    assert report.status == "ok", report.issues


def test_fixture_task_is_ok(fixture_csv):
    path, spec = fixture_csv
    ds = load_csv(path, LIMITS)
    assert validate_dataset(ds, spec, LIMITS).status == "ok"


def test_missing_target_column_suggests_close_match(tmp_path):
    _, report = run(tmp_path, simple_frame(), spec_for(target="Y_label"))
    assert report.status == "invalid" and "missing_target_column" in codes(report)
    _, report = run(tmp_path, simple_frame(), spec_for(target="yy"))
    assert "'y'" in report.errors[0].guidance


def test_missing_target_values_need_clarification_then_resolve(tmp_path):
    frame = simple_frame()
    frame["y"] = frame["y"].astype(float)
    frame.loc[[3, 7], "y"] = np.nan
    _, report = run(tmp_path, frame, spec_for())
    assert report.status == "needs_clarification"
    assert "missing_target_values" in codes(report, "clarify")

    spec = spec_for(missing_target_policy="drop_rows")
    ds, report = run(tmp_path, frame, spec)
    assert report.status == "ok" and "missing_target_dropped" in codes(report, "warning")
    cleaned = apply_resolutions(ds.frame, spec)
    assert len(cleaned) == len(frame) - 2 and {3, 7}.isdisjoint(cleaned.index)


@pytest.mark.parametrize(
    ("target_values", "code"),
    [
        (lambda n, r: r.choice(["a", "b", "c"], n), "unsupported_multiclass"),
        (lambda n, r: r.normal(size=n).round(3), "unsupported_regression"),
        (lambda n, r: r.choice(["a,b", "b", "a", "c,a"], n), "unsupported_multilabel"),
        (lambda n, r: np.ones(n, dtype=int), "unsupported_single_class"),
    ],
)
def test_unsupported_targets(tmp_path, target_values, code):
    frame = simple_frame()
    frame["y"] = target_values(len(frame), np.random.default_rng(0))
    _, report = run(tmp_path, frame, spec_for())
    assert report.status == "invalid" and code in codes(report, "error")


def test_positive_label_must_exist(tmp_path):
    _, report = run(tmp_path, simple_frame(), spec_for(positive="yes"))
    assert "positive_label_not_found" in codes(report, "error")


def test_string_and_int_labels_compare_equal(tmp_path):
    _, report = run(tmp_path, simple_frame(), spec_for(positive="1"))
    assert report.status == "ok"


def test_insufficient_minority(tmp_path):
    frame = simple_frame(200)
    frame["y"] = 0
    frame.loc[:9, "y"] = 1  # 10 positives < 20
    _, report = run(tmp_path, frame, spec_for())
    assert "insufficient_minority" in codes(report, "error")


def test_too_few_rows(tmp_path):
    frame = simple_frame(60)
    _, report = run(tmp_path, frame, spec_for(), DataLimits(min_rows=100, min_minority_count=10))
    assert "too_few_rows" in codes(report, "error")


def test_grouped_and_time_series_specs_refused(tmp_path):
    _, report = run(tmp_path, simple_frame(), spec_for(rows_independent=False, time_ordered=True))
    assert {"unsupported_grouped", "unsupported_time_series"} <= codes(report, "error")


def test_declared_identifier_that_repeats_is_group_leakage(tmp_path):
    frame = simple_frame()
    frame.insert(0, "patient_id", [f"P{i // 2}" for i in range(len(frame))])  # 2 rows each
    _, report = run(tmp_path, frame, spec_for(identifier_columns=("patient_id",)))
    assert "grouped_rows_detected" in codes(report, "error")


def test_undeclared_repeating_id_asks_about_entity_grouping(tmp_path):
    frame = simple_frame()
    frame.insert(0, "customerId", [f"C{i // 3}" for i in range(len(frame))])
    _, report = run(tmp_path, frame, spec_for())
    assert "possible_entity_grouping" in codes(report, "clarify")


def test_identifier_like_columns_are_flagged_not_dropped(tmp_path):
    frame = simple_frame()
    frame.insert(0, "ref", [f"R{i:05d}" for i in range(len(frame))])  # unique strings
    frame.insert(1, "row_number", range(len(frame)))  # consecutive ints
    ds, report = run(tmp_path, frame, spec_for())
    flagged = {i.column for i in report.issues if i.code == "possible_identifier"}
    assert flagged == {"ref", "row_number"}
    assert report.status == "needs_clarification"
    # Confirming them keeps them as features: never silently removed.
    spec = spec_for(confirmed_features=("ref", "row_number"))
    ds, report = run(tmp_path, frame, spec)
    assert report.status == "ok"
    plan_split = make_split_plan(ds.frame, spec, ds.fingerprint, 0, 0.2, 3)
    dev, _ = seal(ds.frame, spec, plan_split)
    plan = build_feature_plan(dev, spec, LIMITS)
    assert "row_number" in plan.numeric and "ref" in plan.categorical


def test_temporal_columns_by_name_and_by_value(tmp_path):
    frame = simple_frame()
    days = pd.date_range("2024-01-01", periods=len(frame), freq="D").strftime("%Y-%m-%d")
    frame["signup_date"] = days
    frame["when"] = days
    _, report = run(tmp_path, frame, spec_for())
    temporal = {i.column for i in report.issues if i.code == "temporal_column"}
    assert temporal == {"signup_date", "when"}


def test_constant_and_all_missing_are_warned_not_planned_out(tmp_path):
    """Dev-row audit reports them; the exclusion itself happens per training fold."""
    frame = simple_frame()
    frame["const"] = 7
    frame["empty"] = np.nan
    spec = spec_for()
    ds, report = run(tmp_path, frame, spec)
    assert report.status == "ok"
    assert {"constant_feature", "all_missing_feature"} <= codes(report, "warning")
    split = make_split_plan(ds.frame, spec, ds.fingerprint, 0, 0.2, 3)
    dev, _ = seal(ds.frame, spec, split)
    plan = build_feature_plan(dev, spec, LIMITS)
    assert plan.excluded == {}  # only user-declared exclusions live in the plan
    assert "const" in plan.numeric


def test_no_usable_features_fails_gracefully(tmp_path):
    frame = simple_frame()
    frame["x1"], frame["x2"], frame["color"] = 1.0, 3, "red"
    spec = spec_for()
    ds, _ = run(tmp_path, frame, spec)
    split = make_split_plan(ds.frame, spec, ds.fingerprint, 0, 0.2, 3)
    dev, _ = seal(ds.frame, spec, split)
    with pytest.raises(DataValidationError) as info:
        build_feature_plan(dev, spec, LIMITS)
    assert info.value.issue.code == "no_features"


def test_high_cardinality_categorical_needs_clarification(tmp_path):
    frame = simple_frame(300)
    frame["city"] = [f"city_{i % 80}" for i in range(len(frame))]
    _, report = run(tmp_path, frame, spec_for())
    assert "high_cardinality" in codes(report, "clarify")


def test_duplicate_rows_policies(tmp_path):
    frame = pd.concat([simple_frame(), simple_frame().head(5)], ignore_index=True)
    _, report = run(tmp_path, frame, spec_for())
    dup = [i for i in report.issues if i.code == "duplicate_rows"]
    assert dup and dup[0].severity == "clarify" and dup[0].details["n_rows"] == 5

    spec = spec_for(duplicate_policy="drop_exact")
    ds, report = run(tmp_path, frame, spec)
    assert report.status == "ok"
    assert len(apply_resolutions(ds.frame, spec)) == len(frame) - 5

    _, report = run(tmp_path, frame, spec_for(duplicate_policy="keep"))
    assert report.status == "ok" and "duplicates_keep" in codes(report, "warning")


def test_conflicting_duplicates_warned(tmp_path):
    frame = simple_frame()
    clash = frame.head(1).copy()
    clash["y"] = 1 - clash["y"]
    _, report = run(tmp_path, pd.concat([frame, clash], ignore_index=True), spec_for())
    assert "conflicting_duplicates" in codes(report, "warning")


def test_unknown_column_in_spec(tmp_path):
    _, report = run(tmp_path, simple_frame(), spec_for(excluded_columns=("nope",)))
    assert "unknown_column" in codes(report, "error")


def test_target_copy_is_not_removed_by_validation(tmp_path):
    """Leakage judgement is for the auditor + human (Phase 3), never automatic removal."""
    frame = simple_frame()
    frame["outcome_copy"] = frame["y"].map({0: "no", 1: "yes"})
    _, report = run(tmp_path, frame, spec_for())
    assert report.status == "ok"
    assert not any(i.column == "outcome_copy" for i in report.issues)
