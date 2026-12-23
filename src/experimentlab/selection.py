"""Deterministic model selection from development cross-validation evidence only.

Predeclared rule (``SELECTION_RULE_VERSION``), applied to the trials of one run:

1. Eligibility. A trial is eligible only if it completed, belongs to the run's current
   feature plan (not stale), has a result for every development fold, and its stored
   ``trial_key`` and result fields match the run's dataset fingerprint, split id, feature
   plan, seed and library versions. Failed, interrupted, reserved, stale and incompatible
   trials are listed with the reason they were excluded. Fixed baselines are eligible.
2. Primary criterion: highest mean development-CV macro F1 (full precision).
3. Tolerance band: every eligible trial whose mean is within ``tolerance`` of the highest
   mean is treated as tied. Inside the band the simplest model wins (``complexity_key``),
   then the lower fold standard deviation, then the lower trial id (stable, assigned in
   execution order). A more complex model is never preferred for being more complex.
4. No holdout value exists or is read here. The function's inputs are trial rows from the
   run database, which never contain holdout data.

Simplicity (``complexity_key``), lowest first:
  majority < logistic regression < random forest (by family); inside logistic regression,
  stronger regularisation (larger ``alpha``) is simpler; inside random forest, a smaller
  ``max_depth``, then a larger ``min_samples_leaf``, then fewer trees is simpler.
  ``class_weight`` and ``max_features`` do not change the complexity order.

The same module checks structured agent claims ("T05 is the best trial") against the
measured results, so agents can recommend but never decide the winner.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from experimentlab.training.cv import trial_key

SELECTION_RULE_VERSION = "selection-v1"

RULE_TEXT = (
    "Eligible = completed trials of the current feature plan whose dataset, split, feature "
    "plan, seed and library versions match the run. Rank by mean development-CV macro F1. "
    "Trials within {tol} of the highest mean are tied; among tied trials choose the simplest "
    "model (majority < logistic < random forest; stronger regularisation, shallower trees, "
    "larger leaves and fewer trees are simpler), then the lower fold standard deviation, then "
    "the lower trial id. Holdout data is not used."
)


def complexity_key(spec: dict) -> tuple[float, float, float, float]:
    """Smaller is simpler. Documented in the module docstring."""
    family = spec["family"]
    if family == "majority":
        return (0.0, 0.0, 0.0, 0.0)
    if family == "logistic_regression":
        return (1.0, -float(spec.get("alpha", 1.0)), 0.0, 0.0)
    if family == "random_forest":
        return (
            2.0,
            float(spec.get("max_depth", 8)),
            -float(spec.get("min_samples_leaf", 1)),
            float(spec.get("n_estimators", 200)),
        )
    raise ValueError(f"unknown family {family!r}")


def describe_spec(spec: dict) -> str:
    f = spec["family"]
    if f == "random_forest":
        cw = spec.get("class_weight") or "none"
        return (
            f"random forest (n_estimators={spec['n_estimators']}, max_depth={spec['max_depth']}, "
            f"min_samples_leaf={spec['min_samples_leaf']}, max_features={spec['max_features']}, "
            f"class_weight={cw})"
        )
    if f == "logistic_regression":
        cw = spec.get("class_weight") or "none"
        return f"logistic regression (alpha={spec['alpha']:g}, class_weight={cw})"
    return "majority class (constant prediction)"


@dataclass(frozen=True)
class Compatibility:
    """What every eligible trial must match. Built from the run's own records."""

    dataset_fingerprint: str
    split_id: str
    feature_plan_id: str
    seed: int
    versions: dict[str, str]
    n_folds: int
    task_spec_version: int
    task_spec_sha256: str


@dataclass(frozen=True)
class Candidate:
    trial_id: str
    is_baseline: bool
    family: str
    spec: dict
    spec_id: str
    mean: float
    std: float
    folds: tuple[float, ...]
    mean_accuracy: float | None
    fit_seconds: float
    proposal_id: str | None

    @property
    def complexity(self) -> tuple[float, float, float, float]:
        return complexity_key(self.spec)

    def as_dict(self) -> dict:
        return {
            "trial_id": self.trial_id,
            "kind": "baseline" if self.is_baseline else "candidate",
            "family": self.family,
            "spec_id": self.spec_id,
            "mean_macro_f1": self.mean,
            "std_macro_f1": self.std,
            "fold_macro_f1": list(self.folds),
            "mean_accuracy": self.mean_accuracy,
            "complexity_key": list(self.complexity),
        }


def _exclusion(t: dict, compat: Compatibility) -> str | None:
    if t["status"] == "failed":
        reason = ((t.get("result") or {}).get("failure_reason") or "").split(":", 1)[0]
        return f"failed ({reason or 'error'})"
    if t["status"] == "interrupted":
        return "interrupted (process stopped during training; no result)"
    if t["status"] != "completed":
        return f"not finished (status {t['status']})"
    if t.get("stale"):
        return "stale: trained under an older feature plan (task spec changed)"
    r = t.get("result") or {}
    if r.get("mean_macro_f1") is None or r.get("std_macro_f1") is None:
        return "no recorded CV result"
    if t["feature_plan_id"] != compat.feature_plan_id:
        return "incompatible: different feature plan"
    for field, expected in (
        ("dataset_fingerprint", compat.dataset_fingerprint),
        ("split_id", compat.split_id),
        ("feature_plan_id", compat.feature_plan_id),
        ("seed", compat.seed),
    ):
        if r.get(field) != expected:
            return f"incompatible: {field} differs from the run"
    if len(r.get("folds") or []) != compat.n_folds:
        return f"incompatible: {len(r.get('folds') or [])} folds, expected {compat.n_folds}"
    expected_key = trial_key(
        t["spec_id"],
        compat.dataset_fingerprint,
        compat.split_id,
        compat.feature_plan_id,
        compat.seed,
        compat.versions,
    )
    if t["trial_key"] != expected_key or r.get("trial_key") != expected_key:
        return "incompatible: trial key does not match this run's data, split and versions"
    return None


def partition(trials: list[dict], compat: Compatibility) -> tuple[list[Candidate], list[dict]]:
    """Split trial rows into eligible candidates and excluded rows with reasons."""
    eligible, excluded = [], []
    for t in sorted(trials, key=lambda t: t["trial_id"]):
        why = _exclusion(t, compat)
        if why is not None:
            excluded.append({"trial_id": t["trial_id"], "reason": why})
            continue
        r = t["result"]
        eligible.append(
            Candidate(
                trial_id=t["trial_id"],
                is_baseline=bool(t["is_baseline"]),
                family=t["spec"]["family"],
                spec={k: v for k, v in t["spec"].items() if k != "name"},
                spec_id=t["spec_id"],
                mean=float(r["mean_macro_f1"]),
                std=float(r["std_macro_f1"]),
                folds=tuple(float(f["macro_f1"]) for f in r["folds"]),
                mean_accuracy=r.get("mean_accuracy"),
                fit_seconds=float(r.get("total_fit_seconds") or 0.0),
                proposal_id=t.get("proposal_id"),
            )
        )
    return eligible, excluded


def rank(eligible: list[Candidate]) -> list[Candidate]:
    """By mean CV macro F1, highest first; ties by trial id (display order only)."""
    return sorted(eligible, key=lambda c: (-c.mean, c.trial_id))


class NoEligibleTrial(RuntimeError):
    """No trial can be selected: report it, never invent a model."""


def choose(eligible: list[Candidate], tolerance: float) -> tuple[Candidate, list[Candidate], str]:
    """Apply the rule. Returns (selected, tied band, rationale)."""
    if not eligible:
        raise NoEligibleTrial("no eligible trial: nothing completed on the current feature plan")
    top = max(c.mean for c in eligible)
    band = [c for c in eligible if top - c.mean <= tolerance + 1e-12]
    band_sorted = sorted(band, key=lambda c: (c.complexity, c.std, c.trial_id))
    chosen = band_sorted[0]
    leader = rank(eligible)[0]
    if len(band) == 1:
        why = (
            f"{chosen.trial_id} has the highest mean CV macro F1 ({chosen.mean:.4f}); no other "
            f"eligible trial is within the tolerance {tolerance:g}."
        )
    else:
        others = ", ".join(f"{c.trial_id} {c.mean:.4f}" for c in band if c is not chosen)
        why = (
            f"{len(band)} trials are within {tolerance:g} of the highest mean "
            f"({leader.trial_id} {top:.4f}): {chosen.trial_id} {chosen.mean:.4f}, {others}. "
            f"{chosen.trial_id} is chosen as the simplest of them"
        )
        same_complexity = [c for c in band_sorted if c.complexity == chosen.complexity]
        if len(same_complexity) > 1:
            same_std = [c for c in same_complexity if c.std == chosen.std]
            why += (
                ", then by lower fold standard deviation"
                if len(same_std) == 1
                else ", then by the lower trial id"
            )
        why += "."
    return chosen, band, why


def baseline_comparison(chosen: Candidate, eligible: list[Candidate]) -> list[dict]:
    out = []
    for c in eligible:
        if not c.is_baseline:
            continue
        diffs = [round(a - b, 6) for a, b in zip(chosen.folds, c.folds, strict=False)]
        out.append(
            {
                "baseline_trial_id": c.trial_id,
                "family": c.family,
                "baseline_mean_macro_f1": c.mean,
                "baseline_std_macro_f1": c.std,
                "selected_minus_baseline": round(chosen.mean - c.mean, 6),
                "per_fold_differences": diffs,
                "selected_higher_in_folds": sum(d > 0 for d in diffs),
                "n_folds": len(diffs),
            }
        )
    return out


def select_model(
    trials: list[dict],
    compat: Compatibility,
    *,
    tolerance: float,
    agent_recommendation: dict | None = None,
) -> dict:
    """The structured selection record (JSON-serialisable). Raises NoEligibleTrial."""
    eligible, excluded = partition(trials, compat)
    chosen, band, why = choose(eligible, tolerance)
    warnings = []
    if chosen.family == "majority":
        warnings.append(
            "The selected model is the majority-class baseline: it predicts one class for "
            "every row and has no predictive value beyond the class balance."
        )
    rec = None
    if agent_recommendation and agent_recommendation.get("trial_id"):
        rec = dict(agent_recommendation)
        rec["agrees_with_selection"] = rec["trial_id"] == chosen.trial_id
    return {
        "rule_version": SELECTION_RULE_VERSION,
        "criteria": RULE_TEXT.format(tol=tolerance),
        "tolerance": tolerance,
        "primary_metric": "mean development-CV macro F1",
        "selected_trial_id": chosen.trial_id,
        "selected": chosen.as_dict() | {"spec": chosen.spec, "proposal_id": chosen.proposal_id},
        "selected_description": describe_spec(chosen.spec),
        "eligible": [c.as_dict() for c in rank(eligible)],
        "tied_band": [c.trial_id for c in band],
        "excluded": excluded,
        "tie_breaking": why,
        "baseline_comparison": baseline_comparison(chosen, eligible),
        "warnings": warnings,
        "agent_recommendation": rec,
        "dataset_fingerprint": compat.dataset_fingerprint,
        "split_id": compat.split_id,
        "feature_plan_id": compat.feature_plan_id,
        "task_spec_version": compat.task_spec_version,
        "task_spec_sha256": compat.task_spec_sha256,
        "seed": compat.seed,
        "versions": compat.versions,
        "holdout_used": False,
        "selected_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }


# ----------------------------------------------------------------------------- claims


def claim_problem(trial_id: str, eligible: list[Candidate], tolerance: float) -> str | None:
    """Why naming ``trial_id`` as the best trial contradicts the measured results, or None.

    A claim is contradictory if the trial is not eligible; if another eligible trial has a
    higher mean and is no more complex (dominated); or if it is clearly worse than the
    leader: the gap exceeds the larger fold standard deviation of the two and the tolerance.
    Naming a simpler trial inside the noise band (for example the logistic baseline when a
    candidate's gain is within fold noise) is allowed.
    """
    by_id = {c.trial_id: c for c in eligible}
    x = by_id.get(trial_id)
    if x is None:
        return f"{trial_id} is not an eligible completed trial of the current feature plan"
    for y in eligible:
        if y.trial_id != x.trial_id and y.mean > x.mean and y.complexity <= x.complexity:
            return (
                f"{trial_id} cannot be the best trial: {y.trial_id} has a higher mean CV macro F1 "
                f"({y.mean:.4f} vs {x.mean:.4f}) and is no more complex"
            )
    leader = rank(eligible)[0]
    gap = leader.mean - x.mean
    if gap > max(x.std, leader.std, tolerance):
        return (
            f"{trial_id} cannot be the best trial: {leader.trial_id} is higher by {gap:.4f}, more "
            f"than the larger fold standard deviation ({max(x.std, leader.std):.4f})"
        )
    return None


def defensible_best(eligible: list[Candidate], tolerance: float) -> list[str]:
    """Trial ids that may be named as best without contradicting the measured results."""
    return [
        c.trial_id for c in rank(eligible) if claim_problem(c.trial_id, eligible, tolerance) is None
    ]
