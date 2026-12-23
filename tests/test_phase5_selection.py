"""Phase 5A: deterministic, development-CV-only model selection (``selection.py``).

Trial records here are synthetic rows in the run store's shape, so each rule is tested in
isolation: ranking, the tolerance band and its tie-breaks, exclusions, compatibility,
baseline handling and independence from anything holdout-related.
"""

from __future__ import annotations

import inspect
import json

import pytest

from experimentlab.contracts import LogisticSpec, MajoritySpec, RandomForestSpec
from experimentlab.selection import (
    Compatibility,
    NoEligibleTrial,
    claim_problem,
    complexity_key,
    partition,
    select_model,
)
from experimentlab.training.cv import trial_key

COMPAT = Compatibility(
    dataset_fingerprint="d" * 64,
    split_id="split-1",
    feature_plan_id="plan-1",
    seed=42,
    versions={"sklearn": "1.10"},
    n_folds=3,
    task_spec_version=1,
    task_spec_sha256="s" * 64,
)
TOL = 0.005


def trial(tid, spec, folds, *, baseline=False, status="completed", stale=0, **result_over):
    sid = spec.spec_id
    key = trial_key(sid, COMPAT.dataset_fingerprint, COMPAT.split_id, "plan-1", 42, COMPAT.versions)
    mean = sum(folds) / len(folds) if folds else None
    std = (
        (sum((f - mean) ** 2 for f in folds) / (len(folds) - 1)) ** 0.5
        if folds and len(folds) > 1
        else None
    )
    result = {
        "trial_key": key,
        "dataset_fingerprint": COMPAT.dataset_fingerprint,
        "split_id": COMPAT.split_id,
        "feature_plan_id": "plan-1",
        "seed": 42,
        "mean_macro_f1": mean,
        "std_macro_f1": std,
        "folds": [{"fold": i, "macro_f1": f} for i, f in enumerate(folds)],
        "status": status,
    } | result_over
    return {
        "trial_id": tid,
        "spec_id": sid,
        "spec": spec.model_dump(mode="json"),
        "trial_key": key,
        "status": status,
        "stale": stale,
        "is_baseline": int(baseline),
        "feature_plan_id": result.get("feature_plan_id", "plan-1"),
        "proposal_id": None,
        "result": result if status in ("completed", "failed") else None,
    }


MAJ = MajoritySpec(name="majority")
LOG = LogisticSpec(name="logistic")
RF_SMALL = RandomForestSpec(name="rf small", n_estimators=100, max_depth=4)
RF_BIG = RandomForestSpec(name="rf big", n_estimators=300, max_depth=12)


def baselines(log_folds=(0.70, 0.71, 0.72)):
    return [
        trial("T01", MAJ, [0.40, 0.40, 0.40], baseline=True),
        trial("T02", LOG, list(log_folds), baseline=True),
    ]


def test_ranks_by_mean_cv_macro_f1_and_records_why():
    trials = [
        *baselines(),
        trial("T03", RF_SMALL, [0.75, 0.76, 0.77]),
        trial("T04", RF_BIG, [0.72, 0.73, 0.74]),
    ]
    sel = select_model(trials, COMPAT, tolerance=TOL)
    assert sel["selected_trial_id"] == "T03"
    assert [e["trial_id"] for e in sel["eligible"]] == ["T03", "T04", "T02", "T01"]
    assert sel["tied_band"] == ["T03"]
    assert sel["holdout_used"] is False
    vs_log = next(b for b in sel["baseline_comparison"] if b["baseline_trial_id"] == "T02")
    assert vs_log["selected_minus_baseline"] == pytest.approx(0.05)
    assert vs_log["selected_higher_in_folds"] == 3
    json.dumps(sel)  # the record is persisted as JSON


def test_within_tolerance_the_simpler_model_wins_then_lower_variance_then_id():
    # forest better by 0.003 (< 0.005): the logistic baseline is simpler and is selected
    trials = [*baselines((0.7, 0.71, 0.72)), trial("T03", RF_SMALL, [0.703, 0.713, 0.723])]
    sel = select_model(trials, COMPAT, tolerance=TOL)
    assert sel["selected_trial_id"] == "T02"
    assert set(sel["tied_band"]) == {"T02", "T03"}
    assert "simplest" in sel["tie_breaking"]
    # equal complexity inside the band: lower fold sd wins
    a = trial("T03", RF_SMALL, [0.70, 0.76, 0.82])
    b = trial("T04", RF_SMALL, [0.758, 0.760, 0.762])
    sel = select_model([a, b], COMPAT, tolerance=TOL)
    assert sel["selected_trial_id"] == "T04"
    # identical scores and complexity: stable trial id decides
    c = trial("T05", RF_SMALL, [0.75, 0.76, 0.77])
    d = trial("T06", RF_SMALL, [0.75, 0.76, 0.77])
    assert select_model([d, c], COMPAT, tolerance=TOL)["selected_trial_id"] == "T05"


def test_complexity_order_is_majority_logistic_forest_and_smaller_forests_first():
    assert complexity_key(MAJ.model_dump()) < complexity_key(LOG.model_dump())
    assert complexity_key(LOG.model_dump()) < complexity_key(RF_SMALL.model_dump())
    assert complexity_key(RF_SMALL.model_dump()) < complexity_key(RF_BIG.model_dump())
    strong = LogisticSpec(name="strong", alpha=0.1).model_dump()
    weak = LogisticSpec(name="weak", alpha=10.0).model_dump()
    assert complexity_key(weak) < complexity_key(strong)  # more regularisation = simpler


@pytest.mark.parametrize(
    "mutate, reason",
    [
        (
            lambda t: t.update(status="failed", result=t["result"] | {"failure_reason": "X: y"}),
            "failed",
        ),
        (lambda t: t.update(status="interrupted", result=None), "interrupted"),
        (lambda t: t.update(status="reserved", result=None), "not finished"),
        (lambda t: t.update(stale=1), "stale"),
        (lambda t: t["result"].update(split_id="other"), "split_id differs"),
        (lambda t: t["result"].update(seed=7), "seed differs"),
        (lambda t: t["result"].update(dataset_fingerprint="e" * 64), "dataset_fingerprint"),
        (lambda t: t.update(feature_plan_id="plan-0"), "different feature plan"),
        (lambda t: t["result"].update(folds=t["result"]["folds"][:2]), "2 folds, expected 3"),
        (lambda t: t.update(trial_key="forged"), "trial key"),
    ],
)
def test_ineligible_trials_are_excluded_with_a_reason(mutate, reason):
    best = trial("T03", RF_BIG, [0.90, 0.91, 0.92])  # would win if it were eligible
    mutate(best)
    sel = select_model([*baselines(), best], COMPAT, tolerance=TOL)
    assert sel["selected_trial_id"] == "T02"  # logistic fallback
    (exc,) = [e for e in sel["excluded"] if e["trial_id"] == "T03"]
    assert reason in exc["reason"]


def test_version_change_makes_old_trials_incompatible():
    trials = [*baselines(), trial("T03", RF_SMALL, [0.75, 0.76, 0.77])]
    newer = Compatibility(**{**COMPAT.__dict__, "versions": {"sklearn": "1.11"}})
    with pytest.raises(NoEligibleTrial):
        select_model(trials, newer, tolerance=TOL)


def test_no_eligible_trial_raises_instead_of_inventing_a_model():
    with pytest.raises(NoEligibleTrial):
        select_model([trial("T01", MAJ, [], status="failed")], COMPAT, tolerance=TOL)


def test_majority_winning_is_flagged():
    trials = [
        trial("T01", MAJ, [0.40, 0.40, 0.40], baseline=True),
        trial("T02", LOG, [0.30, 0.31, 0.32], baseline=True),
    ]
    sel = select_model(trials, COMPAT, tolerance=TOL)
    assert sel["selected_trial_id"] == "T01"
    assert any("majority-class baseline" in w for w in sel["warnings"])


def test_agent_recommendation_is_recorded_beside_not_instead_of_the_selection():
    trials = [*baselines(), trial("T03", RF_SMALL, [0.75, 0.76, 0.77])]
    rec = {"trial_id": "T02", "source_event": "E9", "by": "supervisor (stop)"}
    sel = select_model(trials, COMPAT, tolerance=TOL, agent_recommendation=rec)
    assert sel["selected_trial_id"] == "T03"
    assert sel["agent_recommendation"]["agrees_with_selection"] is False


def test_selection_has_no_holdout_input_and_is_deterministic():
    params = set(inspect.signature(select_model).parameters)
    assert params == {"trials", "compat", "tolerance", "agent_recommendation"}
    trials = [*baselines(), trial("T03", RF_SMALL, [0.75, 0.76, 0.77])]
    a = select_model(trials, COMPAT, tolerance=TOL)
    b = select_model(list(reversed(trials)), COMPAT, tolerance=TOL)
    a.pop("selected_utc"), b.pop("selected_utc")
    assert a == b


def test_claims_contradicting_the_ranking_are_detected():
    trials = [*baselines(), trial("T03", RF_SMALL, [0.75, 0.76, 0.77])]
    eligible, _ = partition(trials, COMPAT)
    assert claim_problem("T03", eligible, TOL) is None
    assert "cannot be the best" in claim_problem("T01", eligible, TOL)
    assert "not an eligible" in claim_problem("T99", eligible, TOL)
