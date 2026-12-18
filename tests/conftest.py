from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experimentlab.config import AppConfig, validate_config
from experimentlab.contracts import LogisticSpec, MajoritySpec, RandomForestSpec, TaskSpec
from experimentlab.fixtures import (
    FIXTURE_TASK_SPEC,
    fixture_csv_bytes,
    make_fixture,
    make_leaky_fixture,
)

# Small, fast specs for tests (production candidates live in training/candidates.py).
FAST_SPECS = (
    MajoritySpec(name="majority"),
    LogisticSpec(name="logistic"),
    RandomForestSpec(name="rf small", n_estimators=20, max_depth=4),
)


def write_csv(tmp_path: Path, frame: pd.DataFrame, name: str = "data.csv") -> Path:
    path = tmp_path / name
    frame.to_csv(path, index=False, lineterminator="\n")
    return path


def spec_for(target: str = "y", positive=1, **overrides) -> TaskSpec:
    base = dict(
        dataset_name="test",
        target_column=target,
        positive_label=positive,
        prediction_time="now",
        rows_independent=True,
        time_ordered=False,
    )
    base.update(overrides)
    return TaskSpec(**base)


def simple_frame(n: int = 120, seed: int = 0) -> pd.DataFrame:
    """Numeric + categorical features, balanced-ish binary target, no issues."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    color = rng.choice(["red", "green", "blue"], size=n)
    y = ((x1 + (color == "red") + rng.normal(scale=0.5, size=n)) > 0.3).astype(int)
    return pd.DataFrame({"x1": x1.round(4), "x2": rng.integers(0, 50, n), "color": color, "y": y})


@pytest.fixture
def config(tmp_path) -> AppConfig:
    return validate_config({"runs_dir": str(tmp_path / "runs")})


@pytest.fixture
def fixture_csv(tmp_path) -> tuple[Path, TaskSpec]:
    path = tmp_path / "churn.csv"
    path.write_bytes(fixture_csv_bytes(make_fixture(42, 300)))
    return path, FIXTURE_TASK_SPEC


@pytest.fixture
def leaky_csv(tmp_path) -> tuple[Path, TaskSpec]:
    """CONTROLLED fixture: churn plus an undeclared post-outcome column."""
    path = tmp_path / "leaky.csv"
    # 600 rows: the injected column's stump F1 is 0.959 (>= 0.95 clarify threshold)
    path.write_bytes(fixture_csv_bytes(make_leaky_fixture(42, 600)))
    return path, FIXTURE_TASK_SPEC.model_copy(update={"dataset_name": "leaky"})
