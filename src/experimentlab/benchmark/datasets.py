"""Benchmark tasks: deterministic generators (or one documented local file) plus a confirmed
task spec for each. Every task is materialised into the benchmark folder as CSV + task
spec, and its SHA-256 fingerprint is recorded in the frozen protocol.

Roles (see docs/datasets.md): ``pilot`` tasks validate the strategies and measure runtime;
``final`` tasks are reserved for the frozen benchmark and must not be used for prompt
development or debugging. No generator or seed here was used in Phases 1-5.

Column names avoid the identifier, time and post-outcome name tokens of the validator so
that no task needs a human answer; data-quality decisions a human would make (accepting a
capped high-cardinality column, dropping exact duplicates) are pre-declared in the task
spec and documented, as CLAUDE.md requires for built-in demonstrations.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from experimentlab.contracts import TaskSpec
from experimentlab.hashing import file_sha256 as sha256_file

CREDIT_G_FILE = "credit_g.csv"  # user-provided (one-time download, needs approval)


class DatasetUnavailable(RuntimeError):
    """A task needs a local file that is not present (e.g. a real dataset not downloaded)."""


@dataclass(frozen=True)
class BenchTask:
    task_id: str
    role: str  # "pilot" | "final"
    kind: str  # "synthetic" | "real"
    title: str
    purpose: str
    provenance: str
    license: str
    params: dict
    spec: dict
    limitations: tuple[str, ...]
    build: Callable[[Path], pd.DataFrame] = field(repr=False, compare=False)
    requires_file: str | None = None


def _round(df: pd.DataFrame, digits: int = 5) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].round(digits)
    return out


def _quantile_labels(x: np.ndarray, levels: list[str]) -> np.ndarray:
    edges = np.quantile(x, np.linspace(0, 1, len(levels) + 1)[1:-1])
    return np.asarray(levels, dtype=object)[np.searchsorted(edges, x)]


def _mask(rng: np.random.Generator, n: int, share: float) -> np.ndarray:
    return rng.random(n) < share


# ----------------------------------------------------------------------------- generators


def _pilot_moons(_root: Path) -> pd.DataFrame:
    """Two interleaving half-moons plus noise columns (pilot only; seed 9001)."""
    from sklearn.datasets import make_moons

    rng = np.random.default_rng(9001)
    X, y = make_moons(n_samples=900, noise=0.35, random_state=9001)
    df = pd.DataFrame({"m1": X[:, 0], "m2": X[:, 1]})
    for i in range(1, 5):
        df[f"noise_{i}"] = rng.normal(size=len(df))
    df["band"] = _quantile_labels(X[:, 0] + rng.normal(0, 0.8, len(df)), ["lo", "mid", "hi"])
    df.loc[_mask(rng, len(df), 0.05), "noise_1"] = np.nan
    df.loc[_mask(rng, len(df), 0.05), "band"] = None
    df["y"] = y
    return _round(df)


def _linear_mixed(_root: Path) -> pd.DataFrame:
    """Mostly linear signal, mild imbalance, two binned categorical features (seed 1101)."""
    from sklearn.datasets import make_classification

    rng = np.random.default_rng(1101)
    X, y = make_classification(
        n_samples=1500,
        n_features=10,
        n_informative=4,
        n_redundant=2,
        n_repeated=0,
        n_classes=2,
        n_clusters_per_class=1,
        weights=[0.6, 0.4],
        flip_y=0.03,
        class_sep=1.0,
        random_state=1101,
    )
    df = pd.DataFrame(X, columns=[f"x{i:02d}" for i in range(1, 11)])
    letters = ["a", "b", "c", "d", "e"]
    df["grade"] = _quantile_labels(df.pop("x09").to_numpy(), letters)
    df["tier"] = _quantile_labels(df.pop("x10").to_numpy(), letters[:4])
    for col in ("x02", "x05"):
        df.loc[_mask(rng, len(df), 0.04), col] = np.nan
    df["y"] = y
    return _round(df)


def _hastie_nonlinear(_root: Path) -> pd.DataFrame:
    """Hastie et al. (2009) example 10.2: y = 1 iff sum(x_j^2) > 9.34 (seed 1201)."""
    from sklearn.datasets import make_hastie_10_2

    X, y = make_hastie_10_2(n_samples=2000, random_state=1201)
    df = pd.DataFrame(X, columns=[f"h{i:02d}" for i in range(1, 11)])
    df["y"] = (y > 0).astype(int)
    return _round(df)


def _quality_imbalanced(_root: Path) -> pd.DataFrame:
    """Imbalanced mixed-type data with realistic quality problems (seed 1301)."""
    from sklearn.datasets import make_classification

    rng = np.random.default_rng(1301)
    X, y = make_classification(
        n_samples=2400,
        n_features=7,
        n_informative=4,
        n_redundant=1,
        n_classes=2,
        n_clusters_per_class=2,
        weights=[0.85, 0.15],
        flip_y=0.02,
        class_sep=0.8,
        random_state=1301,
    )
    df = pd.DataFrame(X, columns=[f"v{i}" for i in range(1, 8)])
    n = len(df)
    # categorical with weak signal and a rare level
    region = np.where(rng.random(n) < 0.6, rng.integers(0, 8, n), (y * 3 + rng.integers(0, 3, n)))
    df["region"] = [f"r{int(r)}" for r in region]
    # high cardinality (120 levels, long tail): capped by one-hot max_categories
    weights = 1 / np.arange(1, 121) ** 1.1
    df["vendor"] = [f"m{int(m):03d}" for m in rng.choice(120, size=n, p=weights / weights.sum())]
    df["channel"] = rng.choice(["web", "store", "phone"], size=n, p=[0.6, 0.3, 0.1])
    # missingness: MCAR, MAR (depends on v1), and one mostly-missing column
    df.loc[_mask(rng, n, 0.08), "v2"] = np.nan
    df.loc[(df["v1"] > 0.5) & _mask(rng, n, 0.30), "v3"] = np.nan
    df["v_sparse"] = np.where(rng.random(n) < 0.65, np.nan, df["v4"] + rng.normal(0, 1, n))
    df.loc[_mask(rng, n, 0.05), "channel"] = None
    df["constant_flag"] = 1  # uninformative: dropped per training fold
    df["y"] = y
    # 1.5% exact duplicate rows (resolved by duplicate_policy = drop_exact in the spec)
    dup = df.sample(frac=0.015, random_state=1301)
    df = pd.concat([df, dup], ignore_index=True)
    df = df.sample(frac=1.0, random_state=1302).reset_index(drop=True)
    return _round(df)


def _credit_g(root: Path) -> pd.DataFrame:
    """Statlog German Credit (OpenML 31), read from a local file the user downloaded."""
    path = root / CREDIT_G_FILE
    if not path.exists():
        raise DatasetUnavailable(
            f"{path} is missing: credit-g needs a one-time download that requires your "
            "approval (docs/benchmark-protocol.md, 'Real dataset'); or use the offline "
            "fallback task quality_imbalanced"
        )
    df = pd.read_csv(path)
    df["class"] = df["class"].astype(str)
    return df


# ----------------------------------------------------------------------------- registry


def _spec(name: str, target: str, positive, prediction_time: str, **extra) -> dict:
    return {
        "dataset_name": name,
        "target_column": target,
        "positive_label": positive,
        "prediction_time": prediction_time,
        "rows_independent": True,
        "time_ordered": False,
        "duplicate_policy": extra.pop("duplicate_policy", "keep"),
        "missing_target_policy": "unresolved",
        **extra,
    }


TASKS: dict[str, BenchTask] = {
    "pilot_moons": BenchTask(
        task_id="pilot_moons",
        role="pilot",
        kind="synthetic",
        title="Pilot: noisy half-moons with noise columns",
        purpose="validate all four strategies end to end and measure runtime",
        provenance="sklearn.datasets.make_moons(n_samples=900, noise=0.35, random_state=9001) "
        "+ 4 Gaussian noise columns + one binned noisy copy of m1; 5% MCAR missingness",
        license="synthetic (generated locally)",
        params={"generator": "make_moons", "n_samples": 900, "noise": 0.35, "seed": 9001},
        spec=_spec(
            "pilot_moons",
            "y",
            1,
            "when a new point is observed",
            synthetic=True,
            notes="Pilot task, disjoint from final benchmark tasks.",
        ),
        limitations=("two informative dimensions only; not a realistic tabular task",),
        build=_pilot_moons,
    ),
    "linear_mixed": BenchTask(
        task_id="linear_mixed",
        role="final",
        kind="synthetic",
        title="Straightforward: mostly linear signal, mixed types",
        purpose="a relatively easy task where a linear baseline is competitive",
        provenance="sklearn.datasets.make_classification(n_samples=1500, n_features=10, "
        "n_informative=4, n_redundant=2, n_clusters_per_class=1, weights=[0.6, 0.4], "
        "flip_y=0.03, class_sep=1.0, random_state=1101); x09 and x10 binned into quantile "
        "categories (grade: 5 levels, tier: 4); 4% MCAR missingness in x02 and x05",
        license="synthetic (generated locally)",
        params={"generator": "make_classification", "n_samples": 1500, "seed": 1101},
        spec=_spec("linear_mixed", "y", 1, "at the time the row is recorded", synthetic=True),
        limitations=(
            "synthetic Gaussian clusters; linear separability is a property of the generator",
            "3% label noise (flip_y) caps attainable accuracy",
        ),
        build=_linear_mixed,
    ),
    "hastie_nonlinear": BenchTask(
        task_id="hastie_nonlinear",
        role="final",
        kind="synthetic",
        title="Nonlinear: Hastie 10.2 (radial boundary, feature interactions)",
        purpose="a task where the decision boundary is a nonlinear function of all features",
        provenance="sklearn.datasets.make_hastie_10_2(n_samples=2000, random_state=1201): ten "
        "standard-normal features; y = 1 iff sum of squares > 9.34 (Hastie, Tibshirani & "
        "Friedman, The Elements of Statistical Learning, 2nd ed., eq. 10.2)",
        license="synthetic (generated locally)",
        params={"generator": "make_hastie_10_2", "n_samples": 2000, "seed": 1201},
        spec=_spec("hastie_nonlinear", "y", 1, "at the time the row is recorded", synthetic=True),
        limitations=(
            "known to be hard for linear models and for shallow trees; noise-free labels",
            "all features numeric; no data-quality problems",
        ),
        build=_hastie_nonlinear,
    ),
    "quality_imbalanced": BenchTask(
        task_id="quality_imbalanced",
        role="final",
        kind="synthetic",
        title="Imbalanced mixed-type data with quality problems (offline fallback)",
        purpose="imbalance (about 15% positives), missingness (MCAR, MAR, 65% sparse column), "
        "a 120-level long-tail category, a constant column and exact duplicates",
        provenance="sklearn.datasets.make_classification(n_samples=2400, n_features=7, "
        "n_informative=4, n_redundant=1, n_clusters_per_class=2, weights=[0.85, 0.15], "
        "flip_y=0.02, class_sep=0.8, random_state=1301) + generated categorical, missingness "
        "and duplicate rows (numpy seed 1301); see datasets.py",
        license="synthetic (generated locally)",
        params={"generator": "make_classification+quality", "n_samples": 2400, "seed": 1301},
        spec=_spec(
            "quality_imbalanced",
            "y",
            1,
            "at the time the row is recorded",
            synthetic=True,
            duplicate_policy="drop_exact",
            confirmed_features=("vendor",),
            notes="Protocol decisions: exact duplicate rows are dropped before splitting; the "
            "120-level 'vendor' column is kept with the capped one-hot encoding.",
        ),
        limitations=("synthetic; the quality problems are injected, not observed",),
        build=_quality_imbalanced,
    ),
    "credit_g": BenchTask(
        task_id="credit_g",
        role="final",
        kind="real",
        title="Real: Statlog German Credit (credit-g)",
        purpose="real mixed-type data (7 numeric, 13 categorical), 30% positives",
        provenance="UCI Statlog (German Credit Data), Hofmann (1994); OpenML data id 31 "
        "(credit-g). Downloaded once by the user to data/benchmark/credit_g.csv",
        license="CC BY 4.0 (UCI Machine Learning Repository)",
        params={"source": "openml:31", "rows": 1000, "columns": 21},
        spec=_spec(
            "credit_g",
            "class",
            "bad",
            "when the credit application is assessed",
            notes="One row per applicant (assumed independent). Positive class = bad credit.",
        ),
        limitations=(
            "1000 rows: a 200-row holdout gives a wide interval for macro F1",
            "historical data (1994) with known fairness issues (personal_status mixes sex "
            "and marital status; foreign_worker); used here only as a benchmark",
            "the cost matrix of the original task is ignored (macro F1 objective)",
        ),
        build=_credit_g,
        requires_file=CREDIT_G_FILE,
    ),
}


def get_task(task_id: str) -> BenchTask:
    if task_id not in TASKS:
        raise KeyError(f"unknown benchmark task {task_id!r}; known: {sorted(TASKS)}")
    return TASKS[task_id]


def materialize(task_id: str, out_dir: Path, source_dir: Path | None = None) -> dict:
    """Write ``<task>.csv`` and ``<task>.task.json`` (idempotent) and return their record.

    Raises DatasetUnavailable for a file-based task whose file is missing."""
    task = get_task(task_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / f"{task_id}.csv"
    spec_path = out_dir / f"{task_id}.task.json"
    frame = task.build(source_dir or Path("data/benchmark"))
    text = frame.to_csv(index=False, lineterminator="\n")
    if not csv.exists() or csv.read_text(encoding="utf-8") != text:
        csv.write_text(text, encoding="utf-8")
    spec = TaskSpec.model_validate(task.spec)  # a malformed spec fails here, not mid-run
    spec_text = json.dumps(spec.model_dump(mode="json"), indent=2) + "\n"
    if not spec_path.exists() or spec_path.read_text(encoding="utf-8") != spec_text:
        spec_path.write_text(spec_text, encoding="utf-8")
    target = frame[spec.target_column].astype(str)
    return {
        "task_id": task_id,
        "role": task.role,
        "kind": task.kind,
        "csv": str(csv),
        "task_spec": str(spec_path),
        "sha256": sha256_file(csv),
        "task_spec_sha256": sha256_file(spec_path),
        "rows": len(frame),
        "columns": frame.shape[1],
        "positive_share": round(float((target == str(spec.positive_label)).mean()), 4),
    }


def describe(task_id: str) -> dict:
    t = get_task(task_id)
    return {
        "task_id": t.task_id,
        "role": t.role,
        "kind": t.kind,
        "title": t.title,
        "purpose": t.purpose,
        "provenance": t.provenance,
        "license": t.license,
        "params": t.params,
        "task_spec": t.spec,
        "limitations": list(t.limitations),
        "requires_file": t.requires_file,
    }
