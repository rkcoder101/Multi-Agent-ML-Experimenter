"""The fixed Phase 2 experiment list. Phase 3 agents will propose specs within the same
bounds (enforced by the Pydantic spec models), instead of using this list."""

from __future__ import annotations

from experimentlab.contracts import LogisticSpec, MajoritySpec, RandomForestSpec

BASELINES = (
    MajoritySpec(name="majority baseline"),
    LogisticSpec(name="logistic baseline"),  # alpha=1.0 (== C=1), unweighted
)

RF_CANDIDATES = (
    RandomForestSpec(name="rf shallow", n_estimators=200, max_depth=4, min_samples_leaf=10),
    RandomForestSpec(name="rf medium", n_estimators=200, max_depth=8, min_samples_leaf=5),
    RandomForestSpec(
        name="rf medium balanced",
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced",
    ),
)


def phase2_specs(candidate_budget: int):
    """Baselines always run; candidates are capped by ``budget.candidate_trials``."""
    return (*BASELINES, *RF_CANDIDATES[:candidate_budget])
