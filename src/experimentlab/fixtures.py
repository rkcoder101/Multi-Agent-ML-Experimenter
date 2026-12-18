"""Seeded synthetic binary-classification fixture with mixed types and missing values.

The data is fully synthetic (no real people). Reproducibility contract: the same seed,
row count and locked NumPy/pandas versions produce byte-identical CSV output. NumPy's
``Generator`` distributions are not promised to be stable across NumPy releases (NEP 19),
which is one reason dependencies are locked in uv.lock.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from experimentlab.contracts import TaskSpec

FIXTURE_NAME = "synthetic_churn"
TARGET = "churned"

FIXTURE_TASK_SPEC = TaskSpec(
    dataset_name=FIXTURE_NAME,
    target_column=TARGET,
    positive_label=1,
    prediction_time="At the start of a billing month, before the customer decides to leave.",
    unavailable_at_prediction=(),
    identifier_columns=("customer_id",),
    rows_independent=True,
    time_ordered=False,
    synthetic=True,
    notes=(
        "Seeded synthetic churn-style data. One row per simulated customer. "
        "monthly_spend (~8%) and region (~5%) have values missing completely at random. "
        "payment_method contains a rare level ('voucher', ~3%)."
    ),
)


@dataclass(frozen=True)
class FixtureFiles:
    csv_path: Path
    spec_path: Path
    sha256: str
    n_rows: int
    positive_rate: float


def make_fixture(seed: int = 42, n_rows: int = 600) -> pd.DataFrame:
    """Generate the synthetic fixture as a DataFrame. Pure function of (seed, n_rows)."""
    if n_rows < 50:
        raise ValueError("n_rows must be at least 50")
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 81, size=n_rows)
    tenure = rng.integers(0, 73, size=n_rows)
    support_calls = rng.poisson(1.5, size=n_rows)
    spend = np.round(rng.lognormal(mean=4.0, sigma=0.45, size=n_rows), 2)
    plan = rng.choice(["basic", "standard", "premium"], size=n_rows, p=[0.45, 0.35, 0.20])
    region = rng.choice(["north", "south", "east", "west"], size=n_rows)
    payment = rng.choice(["card", "bank", "voucher"], size=n_rows, p=[0.62, 0.35, 0.03])

    logit = (
        -0.8
        + 0.6 * (support_calls - 1.5)
        - 0.03 * (tenure - 24)
        + 0.8 * (plan == "basic")
        - 0.5 * (plan == "premium")
        + 0.3 * (region == "south")
        + 0.004 * (spend - 60)
        + rng.normal(0.0, 0.5, size=n_rows)
    )
    churned = (rng.random(n_rows) < 1.0 / (1.0 + np.exp(-logit))).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:05d}" for i in range(1, n_rows + 1)],
            "age": age,
            "tenure_months": tenure,
            "support_calls": support_calls,
            "monthly_spend": spend,
            "plan": plan,
            "region": region,
            "payment_method": payment,
            TARGET: churned,
        }
    )
    # Missing completely at random in features only; the target is never missing.
    df["monthly_spend"] = df["monthly_spend"].mask(rng.random(n_rows) < 0.08)
    df["region"] = df["region"].mask(rng.random(n_rows) < 0.05)
    return df


LEAKY_COLUMN = "account_closed_flag"


def make_leaky_fixture(seed: int = 42, n_rows: int = 600) -> pd.DataFrame:
    """CONTROLLED FIXTURE for the human-in-the-loop scenario: the base fixture plus one
    injected post-outcome field. ``account_closed_flag`` copies the label with ~3% of rows
    flipped, so it is unavailable at prediction time and near-perfectly predictive. It
    exists only to show the auditor pausing for a human decision."""
    df = make_fixture(seed=seed, n_rows=n_rows)
    rng = np.random.default_rng(seed + 1000)
    flip = rng.random(len(df)) < 0.03
    df.insert(len(df.columns) - 1, LEAKY_COLUMN, np.where(flip, 1 - df[TARGET], df[TARGET]))
    return df


def fixture_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize deterministically: fixed column order, '\\n' line endings, 2-dp floats."""
    return df.to_csv(index=False, lineterminator="\n", float_format="%.2f").encode("utf-8")


def write_fixture(
    out_dir: Path | str, seed: int = 42, n_rows: int = 600, variant: str = "base"
) -> FixtureFiles:
    """Write ``<name>_seed<seed>.csv`` and its task spec JSON into ``out_dir``.

    ``variant="leaky"`` writes the clearly labelled controlled fixture with an injected
    post-outcome column (see ``make_leaky_fixture``); its task spec does not declare it.
    """
    if variant not in ("base", "leaky"):
        raise ValueError("variant must be 'base' or 'leaky'")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    leaky = variant == "leaky"
    df = (make_leaky_fixture if leaky else make_fixture)(seed=seed, n_rows=n_rows)
    data = fixture_csv_bytes(df)
    name = f"{FIXTURE_NAME}_leaky" if leaky else FIXTURE_NAME
    spec = FIXTURE_TASK_SPEC
    if leaky:
        spec = spec.model_copy(
            update={
                "dataset_name": name,
                "notes": "CONTROLLED FIXTURE: base synthetic churn plus an injected "
                f"post-outcome column '{LEAKY_COLUMN}' (label with ~3% flips), deliberately "
                "NOT declared here so the auditor must ask the human.",
            }
        )
    stem = f"{name}_seed{seed}"
    csv_path = out_dir / f"{stem}.csv"
    spec_path = out_dir / f"{stem}.task.json"
    csv_path.write_bytes(data)
    spec_path.write_text(
        json.dumps(spec.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
    )
    return FixtureFiles(
        csv_path=csv_path,
        spec_path=spec_path,
        sha256=hashlib.sha256(data).hexdigest(),
        n_rows=len(df),
        positive_rate=float(df[TARGET].mean()),
    )
