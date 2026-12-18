import hashlib
import json

import pytest
from pydantic import ValidationError

from experimentlab.contracts import TaskSpec
from experimentlab.fixtures import (
    FIXTURE_TASK_SPEC,
    TARGET,
    fixture_csv_bytes,
    make_fixture,
    write_fixture,
)

# Golden hash for seed=42, n_rows=600 under the versions locked in uv.lock.
# If a deliberate generator change or dependency upgrade alters it, update it and say so
# in the phase report: silent drift here would invalidate earlier recorded results.
GOLDEN_SHA256_SEED42 = "2ef0c05d81da41a80e51a40789d48bf51678e51f743877e2a04860e3f980ccee"


def _sha(seed: int, n_rows: int = 600) -> str:
    return hashlib.sha256(fixture_csv_bytes(make_fixture(seed, n_rows))).hexdigest()


def test_same_seed_is_byte_identical():
    assert _sha(42) == _sha(42)


def test_different_seed_differs():
    assert _sha(42) != _sha(43)


def test_golden_hash_seed42():
    assert _sha(42) == GOLDEN_SHA256_SEED42


def test_fixture_shape_types_and_missingness():
    df = make_fixture(42, 600)
    assert df.shape == (600, 9)
    assert df[TARGET].notna().all(), "target must never be missing"
    assert set(df[TARGET].unique()) == {0, 1}
    minority_share = df[TARGET].value_counts(normalize=True).min()
    assert minority_share > 0.15, "fixture should not be degenerate"
    assert df["monthly_spend"].isna().any()
    assert df["region"].isna().any()
    numeric = df.select_dtypes("number").columns
    assert {"age", "tenure_months", "support_calls", "monthly_spend"} <= set(numeric)
    assert {"plan", "region", "payment_method"} <= set(df.select_dtypes(exclude="number"))
    assert df["customer_id"].is_unique


def test_write_fixture_files(tmp_path):
    files = write_fixture(tmp_path, seed=7, n_rows=100)
    assert files.csv_path.read_bytes() == fixture_csv_bytes(make_fixture(7, 100))
    spec = TaskSpec.model_validate(json.loads(files.spec_path.read_text()))
    assert spec == FIXTURE_TASK_SPEC
    assert spec.target_column in files.csv_path.read_text().splitlines()[0].split(",")


def test_too_small_fixture_rejected():
    with pytest.raises(ValueError, match="at least 50"):
        make_fixture(1, 10)


def test_taskspec_rejects_target_listed_as_excluded():
    with pytest.raises(ValidationError, match="target_column"):
        TaskSpec(
            dataset_name="x",
            target_column="y",
            positive_label=1,
            prediction_time="now",
            identifier_columns=("y",),
            rows_independent=True,
            time_ordered=False,
        )


def test_taskspec_rejects_unsupported_task_type_and_unknown_keys():
    base = dict(
        dataset_name="x",
        target_column="y",
        positive_label=1,
        prediction_time="now",
        rows_independent=True,
        time_ordered=False,
    )
    with pytest.raises(ValidationError):
        TaskSpec(**base, task_type="regression")
    with pytest.raises(ValidationError):
        TaskSpec(**base, extra_field=1)


def test_leaky_variant_is_reproducible_labelled_and_separate(tmp_path):
    from experimentlab.fixtures import LEAKY_COLUMN

    a = write_fixture(tmp_path / "a", variant="leaky")
    b = write_fixture(tmp_path / "b", variant="leaky")
    assert a.sha256 == b.sha256 and a.csv_path.name == "synthetic_churn_leaky_seed42.csv"
    assert LEAKY_COLUMN in a.csv_path.read_text().splitlines()[0]
    assert "CONTROLLED FIXTURE" in a.spec_path.read_text()
    base = write_fixture(tmp_path / "c")
    assert LEAKY_COLUMN not in base.csv_path.read_text().splitlines()[0]
