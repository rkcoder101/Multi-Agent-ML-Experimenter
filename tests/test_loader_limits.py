"""Invalid CSV input and resource-limit enforcement at load time."""

import numpy as np
import pandas as pd
import pytest

from conftest import simple_frame, spec_for, write_csv
from experimentlab.config import DataLimits
from experimentlab.contracts import LogisticSpec
from experimentlab.data.loader import DataValidationError, load_csv
from experimentlab.data.splits import make_split_plan, seal
from experimentlab.data.validation import validate_dataset
from experimentlab.training.features import build_feature_plan
from experimentlab.training.pipeline import build_pipeline

LIMITS = DataLimits()


def _code(path, limits=LIMITS) -> str:
    with pytest.raises(DataValidationError) as info:
        load_csv(path, limits)
    return info.value.issue.code


@pytest.mark.parametrize(
    ("name", "content", "code"),
    [
        ("empty.csv", b"", "invalid_csv"),
        ("header_only.csv", b"a,b,y\n", "invalid_csv"),
        ("latin1.csv", "a,y\ncaf\xe9,1\n".encode("latin-1"), "invalid_csv"),
        ("ragged.csv", b"a,b,y\n1,2,0\n1,2,3,4,5\n", "invalid_csv"),
        # pandas silently turns a uniform extra field into an index: must be rejected
        ("extra_field.csv", b"a,b,y\n1,2,0,9\n3,4,1,9\n", "invalid_csv"),
        # pandas silently fills a short row with NaN: must be rejected
        ("short_row.csv", b"a,b,y\n1,2,0\n3,4\n", "invalid_csv"),
        ("dupe_cols.csv", b"a,a,y\n1,2,0\n", "invalid_csv"),
        ("blank_name.csv", b"a,,y\n1,2,0\n", "invalid_csv"),
        ("data.txt", b"a,y\n1,0\n", "invalid_csv"),
    ],
)
def test_invalid_csv_rejected(tmp_path, name, content, code):
    path = tmp_path / name
    path.write_bytes(content)
    assert _code(path) == code


def test_missing_file(tmp_path):
    assert _code(tmp_path / "nope.csv") == "invalid_csv"


def test_file_size_limit_checked_before_parsing(tmp_path):
    path = write_csv(tmp_path, simple_frame(200))
    tiny = DataLimits(max_file_mb=0.001)  # ~1 KB
    assert _code(path, tiny) == "limit_file_size"


def test_row_limit_never_truncates(tmp_path):
    path = write_csv(tmp_path, simple_frame(51))
    with pytest.raises(DataValidationError) as info:
        load_csv(path, DataLimits(max_rows=50))
    assert info.value.issue.code == "limit_rows"
    assert load_csv(path, DataLimits(max_rows=51)).frame.shape[0] == 51


def test_column_limit(tmp_path):
    path = write_csv(tmp_path, simple_frame(60))  # 4 columns
    assert _code(path, DataLimits(max_columns=3)) == "limit_columns"


def test_limits_have_hard_ceilings():
    with pytest.raises(ValueError):
        DataLimits(max_rows=5_000_000)
    with pytest.raises(ValueError):
        DataLimits(max_file_mb=10_000)


def test_mixed_type_column_is_normalised_to_strings(tmp_path):
    path = tmp_path / "mixed.csv"
    path.write_text("code,flag,y\n1,True,0\nA7,False,1\n,True,0\n")
    frame = load_csv(path, LIMITS).frame
    assert frame["code"].tolist()[:2] == ["1", "A7"] and pd.isna(frame["code"][2])
    assert frame["flag"].tolist() == ["True", "False", "True"]
    assert list(frame.index) == [0, 1, 2]


def _prepared(tmp_path, frame, spec, limits):
    ds = load_csv(write_csv(tmp_path, frame), limits)
    report = validate_dataset(ds, spec, limits)
    plan = make_split_plan(ds.frame, spec, ds.fingerprint, 0, 0.2, 3)
    dev, _ = seal(ds.frame, spec, plan)
    return dev, report


def _high_card_frame(n=400, levels=120, seed=1):
    rng = np.random.default_rng(seed)
    city = np.array([f"city_{i:03d}" for i in rng.integers(0, levels, n)])
    x1 = rng.normal(size=n).round(6)
    return pd.DataFrame({"x1": x1, "city": city, "y": rng.integers(0, 2, n)})


def test_high_cardinality_is_capped_and_sparse(tmp_path):
    limits = DataLimits()
    spec = spec_for(confirmed_features=("city",))
    dev, report = _prepared(tmp_path, _high_card_frame(), spec, limits)
    assert report.status == "ok"
    plan = build_feature_plan(dev, spec, limits)
    assert plan.estimated_width == 1 + limits.max_categories  # x1 + capped city
    tr, _ = dev.folds[0]
    pipe = build_pipeline(LogisticSpec(), plan, 0, 1, limits.max_categories)
    Xt = pipe.named_steps["prep"].fit_transform(dev.X.iloc[tr])
    assert Xt.shape[1] <= limits.max_categories + 1
    assert hasattr(Xt, "tocsr"), "wide one-hot output must stay sparse (no dense conversion)"


def test_encoded_width_limit(tmp_path):
    limits = DataLimits(max_encoded_width=20)
    spec = spec_for(confirmed_features=("city",))
    dev, _report = _prepared(tmp_path, _high_card_frame(), spec, limits)
    with pytest.raises(DataValidationError) as info:
        build_feature_plan(dev, spec, limits)
    assert info.value.issue.code == "limit_encoded_width"


def test_memory_estimate_limit(tmp_path):
    limits = DataLimits(max_matrix_mb=0.001)
    spec = spec_for()
    dev, _report = _prepared(tmp_path, simple_frame(200), spec, limits)
    with pytest.raises(DataValidationError) as info:
        build_feature_plan(dev, spec, limits)
    assert info.value.issue.code == "limit_memory"
