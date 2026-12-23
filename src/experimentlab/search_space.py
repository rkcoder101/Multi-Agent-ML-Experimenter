"""The candidate search space shared by every strategy (Phase 6).

One declaration, used three ways:

* the agents' action menus and the designer / single-agent prompts state these bounds
  (``llm/actions.py`` FIELDS; checked against this module by tests);
* random search (benchmark strategy A) samples from it;
* the engine validates every spec against the same Pydantic models (``contracts.py``),
  whoever proposed it.

Dimensions not listed here are fixed for every strategy: ``LogisticSpec.max_iter`` (1000),
the solver (lbfgs), and preprocessing (median imputation with missing indicators, scaling
for logistic regression only, one-hot encoding with an infrequent-category bucket), all
fitted inside each training fold. ``RandomForestSpec.max_features`` also accepts a float in
the contract, but no strategy is offered that option. The fixed baselines (majority class,
logistic regression alpha=1) run for every strategy and are not part of the candidate
budget.

Random-search sampling distributions (a documented choice; agents may pick any value in
bounds): family uniform; alpha log-uniform, rounded to three significant figures;
n_estimators and min_samples_leaf log-uniform integers; max_depth uniform integer;
categorical options uniform. Duplicates (same canonical ``spec_id``) are skipped.
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import TypeAdapter

from experimentlab.contracts import ExperimentSpec

SPACE_VERSION = "space-v1"
FAMILIES = ("logistic_regression", "random_forest")

# name -> (kind, low, high) or ("choice", options); None means "unweighted" / null
DIMENSIONS: dict[str, dict[str, tuple]] = {
    "logistic_regression": {
        "alpha": ("log_float", 1e-3, 1e3),
        "class_weight": ("choice", ("balanced", None)),
    },
    "random_forest": {
        "n_estimators": ("log_int", 10, 500),
        "max_depth": ("int", 1, 32),
        "min_samples_leaf": ("log_int", 1, 50),
        "max_features": ("choice", ("sqrt", "log2")),
        "class_weight": ("choice", ("balanced", "balanced_subsample", None)),
    },
}

_SPEC = TypeAdapter(ExperimentSpec)


def _round_sig(x: float, digits: int = 3) -> float:
    if x == 0:
        return 0.0
    return round(x, -math.floor(math.log10(abs(x))) + digits - 1)


def _draw(rng: np.random.Generator, dim: tuple):
    kind = dim[0]
    if kind == "choice":
        options = dim[1]
        return options[int(rng.integers(0, len(options)))]
    lo, hi = dim[1], dim[2]
    if kind == "int":
        return int(rng.integers(lo, hi + 1))
    u = rng.uniform(math.log(lo), math.log(hi))
    if kind == "log_float":
        return min(hi, max(lo, _round_sig(math.exp(u))))
    return int(min(hi, max(lo, round(math.exp(u)))))  # log_int


def sample_spec(rng: np.random.Generator, index: int):
    family = FAMILIES[int(rng.integers(0, len(FAMILIES)))]
    params = {name: _draw(rng, dim) for name, dim in DIMENSIONS[family].items()}
    return _SPEC.validate_python({"family": family, "name": f"random #{index}", **params})


def random_sequence(seed: int, n: int, exclude: set[str] = frozenset(), max_draws: int = 10_000):
    """``n`` distinct specs in a fixed order for ``seed`` (skipping ``exclude`` spec ids).

    The order depends only on the seed, so an interrupted run regenerates the same list."""
    rng = np.random.default_rng(seed)
    out, seen = [], set(exclude)
    for i in range(max_draws):
        spec = sample_spec(rng, i + 1)
        if spec.spec_id in seen:
            continue
        seen.add(spec.spec_id)
        out.append(spec)
        if len(out) == n:
            break
    return out


def describe() -> dict:
    """Machine-readable record of the space (for the benchmark protocol)."""
    return {
        "version": SPACE_VERSION,
        "families": list(FAMILIES),
        "dimensions": {
            fam: {
                name: {"kind": d[0], "options": list(d[1])}
                if d[0] == "choice"
                else {"kind": d[0], "low": d[1], "high": d[2]}
                for name, d in dims.items()
            }
            for fam, dims in DIMENSIONS.items()
        },
        "fixed": {
            "logistic_regression.max_iter": 1000,
            "logistic_regression.solver": "lbfgs",
            "preprocessing": "median imputation + missing indicators; scaling for logistic "
            "only; one-hot with infrequent bucket (max_categories); fitted per fold",
        },
        "baselines": ["majority", "logistic_regression(alpha=1.0)"],
    }
