"""Phase 4 review items, enforced by the engine for every policy (scripted mode here; the
mocked-LLM path is covered in test_llm_policy.py):

A. reviewer minimum-evidence rules (approval, results review, stop);
B. structured best-trial / budget claims that contradict the engine's records are rejected,
   and the engine's own CV selection is recorded beside the agent's claim;
C. a repeated results review on unchanged evidence is rejected with structured feedback,
   but allowed once the evidence changes, and one repeat never ends the run;
E. fault-injecting (controlled demo) policies cannot be used by an ordinary start.
"""

from __future__ import annotations

import pytest

from experimentlab.orchestration.policies import (
    ScriptedReviewer,
    ScriptedSupervisor,
)
from experimentlab.orchestration.service import RunError, start_run
from orch_support import Forced, msg, policies, rejections, run, write_task


def _proposal_msg(obs):
    return obs.inbox[-1]


# ----------------------------------------------------------------------------- A: approval


def test_unsupported_approval_is_rejected_then_a_supported_one_is_accepted(
    tmp_path, config, fixture_csv
):
    """CONTROLLED: the first approval cites nothing and says nothing about what is tested.
    The engine rejects it before training; the repair (the scripted reviewer's own approval,
    which cites the proposal and a completed trial) is accepted."""
    csv, spec = fixture_csv

    def bare_approval(obs):
        pid = _proposal_msg(obs).payload["proposal_id"]
        return msg("engine", "approval", {"proposal_id": pid, "reasons": ["looks fine"]})

    reviewer = Forced(ScriptedReviewer(), [bare_approval])
    state, store = run(tmp_path, config, csv, spec, policies=policies(reviewer=reviewer))
    rej = rejections(store)
    assert any("an approval must state what P01 tests" in r for r in rej), rej
    # nothing was trained on the unsupported approval: the first candidate's reservation
    # follows an *accepted* approval event
    approvals = [e for e in store.events(("message",)) if e["message_type"] == "approval"]
    first_reserved = next(
        e for e in store.events(("trial_reserved",)) if e["payload"].get("proposal_id")
    )
    assert approvals and approvals[0]["seq"] < first_reserved["seq"]
    assert approvals[0]["payload"]["tests"]
    assert set(approvals[0]["evidence"]) & {t["trial_id"] for t in store.trials()}
    assert state.status == "COMPLETED"


@pytest.mark.parametrize(
    "payload_extra, evidence, expected",
    [
        ({}, ("{pid}", "T02"), "must state what"),
        ({"tests": "whether a forest beats T02"}, ("T02",), "must cite the proposal"),
        ({"tests": "whether a forest beats T02"}, ("{pid}",), "at least one completed trial"),
    ],
)
def test_each_approval_requirement_is_checked(
    tmp_path, config, fixture_csv, payload_extra, evidence, expected
):
    csv, spec = fixture_csv

    def approval(obs):
        pid = _proposal_msg(obs).payload["proposal_id"]
        return msg(
            "engine",
            "approval",
            {"proposal_id": pid, "reasons": ["bounded and untried configuration"]} | payload_extra,
            evidence=tuple(e.format(pid=pid) for e in evidence),
        )

    reviewer = Forced(ScriptedReviewer(), [approval])
    _, store = run(tmp_path, config, csv, spec, policies=policies(reviewer=reviewer))
    assert any(expected in r for r in rejections(store)), rejections(store)


def test_meaningless_hypothesis_cannot_be_approved(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv

    def lazy_designer(obs):
        return msg(
            "reviewer",
            "experiment_proposal",
            {
                "spec": {"family": "random_forest", "max_depth": 3, "n_estimators": 50},
                "hypothesis": "try a forest",  # 3 words: not a testable statement
                "rationale": "forest",
                "success_criterion": "higher macro F1",
            },
        )

    from experimentlab.orchestration.policies import ScriptedDesigner

    designer = Forced(ScriptedDesigner(), [lazy_designer])

    def approve_anyway(obs):
        pid = _proposal_msg(obs).payload["proposal_id"]
        return msg(
            "engine",
            "approval",
            {
                "proposal_id": pid,
                "reasons": ["bounded and untried configuration"],
                "tests": "whether a small forest beats the baseline",
            },
            evidence=(pid, "T02"),
        )

    reviewer = Forced(ScriptedReviewer(), [approve_anyway])
    _, store = run(
        tmp_path, config, csv, spec, policies=policies(designer=designer, reviewer=reviewer)
    )
    assert any("not a meaningful testable statement" in r for r in rejections(store))


def test_reviewer_may_approve_every_supported_proposal(tmp_path, config, fixture_csv):
    """No quota: an approving reviewer whose approvals carry evidence is never rejected."""
    csv, spec = fixture_csv

    class AlwaysApprove(ScriptedReviewer):
        def _review_proposal(self, obs, m):
            pid = m.payload["proposal_id"]
            done = [t["trial_id"] for t in obs.view["trials"] if t["status"] == "completed"]
            return msg(
                "engine",
                "approval",
                {
                    "proposal_id": pid,
                    "reasons": ["bounded, untried and consistent with the measured trials"],
                    "tests": "whether this configuration beats the completed trials",
                },
                evidence=tuple(e for e in (pid, *done[:2], m.payload.get("builds_on")) if e),
            )

    from orch_support import FakeTrainer

    def flat(spec_):  # no candidate improves: the scripted route proposes several in a row
        return [0.40, 0.40, 0.40] if spec_.family == "majority" else [0.70, 0.71, 0.72]

    state, store = run(
        tmp_path,
        config,
        csv,
        spec,
        policies=policies(reviewer=AlwaysApprove()),
        trainer=FakeTrainer(flat),
    )
    approvals = [e for e in store.events(("message",)) if e["message_type"] == "approval"]
    assert len(approvals) >= 2
    assert rejections(store) == []
    assert not [e for e in store.events(("message",)) if e["message_type"] == "rejection"]
    assert state.status == "COMPLETED"


# ----------------------------------------------------------------------------- A/B: results


def test_results_review_needs_an_engine_comparison(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv

    def verdict_without_comparison(obs):
        return msg(
            "supervisor",
            "review_result",
            {
                "verdict": "recommend_stop",
                "reasons": ["the candidate looks clearly better"],
                "best_trial": "T03",
            },
            evidence=("T03",),
        )

    class Wrapped(ScriptedReviewer):
        used = False

        def _review_results(self, obs, m):
            if not Wrapped.used:
                Wrapped.used = True
                return verdict_without_comparison(obs)
            return super()._review_results(obs, m)

    _, store = run(tmp_path, config, csv, spec, policies=policies(reviewer=Wrapped()))
    assert any("engine-computed comparison" in r for r in rejections(store)), rejections(store)
    reviews = [e for e in store.events(("message",)) if e["message_type"] == "review_result"]
    assert reviews and all(r["payload"]["comparison_id"] for r in reviews)


def test_contradictory_best_trial_claims_are_rejected(tmp_path, config, fixture_csv):
    """The majority baseline (0.40) named as best while the logistic baseline scores 0.71:
    rejected at the stop; the engine's selection is recorded separately from the claim."""
    csv, spec = fixture_csv

    class WrongBest(ScriptedSupervisor):
        tried = False

        def decide(self, obs):
            d = super().decide(obs)
            if d.message_type == "completion" and not WrongBest.tried:
                WrongBest.tried = True
                return msg(
                    "engine",
                    "completion",
                    {**d.payload, "best_trial": "T01"},
                    evidence=(*d.evidence, "T01"),
                )
            return d

    state, store = run(tmp_path, config, csv, spec, policies=policies(supervisor=WrongBest()))
    assert any("cannot be the best trial" in r for r in rejections(store)), rejections(store)
    end = store.events(("run_terminated",))[-1]["payload"]
    assert end["engine_selection"]["trial_id"] is not None
    assert end["best_trial"] != "T01"  # the repaired claim
    assert state.status == "COMPLETED"


def test_false_budget_claim_is_rejected(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv
    first = {"done": False}

    class ClaimsBudgetGone(ScriptedSupervisor):
        def decide(self, obs):
            if not first["done"] and obs.view["audit_clear"]:
                first["done"] = True
                return msg(
                    "engine",
                    "completion",
                    {"reason": "decision_budget_exhausted"},
                    evidence=("T02",),
                )
            return super().decide(obs)

    _, store = run(tmp_path, config, csv, spec, policies=policies(supervisor=ClaimsBudgetGone()))
    assert any("decision_budget_exhausted is not true" in r for r in rejections(store))


# ----------------------------------------------------------------------------- C: repeats


def test_repeated_results_review_on_unchanged_evidence(tmp_path, config, fixture_csv):
    """Demo E behaviour: after a review_result, asking again with no new trial is rejected
    with structured feedback naming the earlier review; the run continues normally."""
    csv, spec = fixture_csv
    state_box = {"asked_again": 0}

    class Repeats(ScriptedSupervisor):
        def decide(self, obs):
            last = obs.inbox[-1] if obs.inbox else None
            if (
                last is not None
                and last.message_type == "review_result"
                and state_box["asked_again"] == 0
            ):
                state_box["asked_again"] += 1
                return msg(
                    "reviewer",
                    "delegate_task",
                    {"task": "review_results"},
                    evidence=(last.message_id,),
                )
            return super().decide(obs)

    state, store = run(tmp_path, config, csv, spec, policies=policies(supervisor=Repeats()))
    rej = [r for r in rejections(store) if "repeated request" in r]
    assert len(rej) == 1 and "already given at E" in rej[0] and "verdict" in rej[0]
    assert state.budget.invalid_decisions == 0  # the repair was valid: one repeat is cheap
    assert state.status == "COMPLETED"
    reqs = [
        e
        for e in store.events(("message",))
        if e["message_type"] == "delegate_task" and e["payload"].get("task") == "review_results"
    ]
    assert all(r["payload"]["evidence_state"] for r in reqs)


def test_review_may_be_requested_again_after_new_evidence(tmp_path, config, fixture_csv):
    """A high-variance verdict leads to another trial; the next review request is accepted
    because the evidence state (completed trials) changed."""
    csv, spec = fixture_csv
    from orch_support import FakeTrainer

    def noisy(spec_):
        if spec_.family == "random_forest":
            return [0.80, 0.70, 0.90]  # big gain but high fold sd
        if spec_.family == "majority":
            return [0.40, 0.40, 0.40]
        return [0.70, 0.71, 0.72]

    _state, store = run(tmp_path, config, csv, spec, trainer=FakeTrainer(noisy))
    reqs = [
        e
        for e in store.events(("message",))
        if e["message_type"] == "delegate_task" and e["payload"].get("task") == "review_results"
    ]
    states = [tuple(r["payload"]["evidence_state"]) for r in reqs]
    assert len(states) == len(set(states))  # never twice for the same evidence
    assert not [r for r in rejections(store) if "repeated request" in r]


# ----------------------------------------------------------------------------- E: demo guard


def test_fault_injecting_policies_need_an_explicit_controlled_flag(tmp_path, fixture_csv):
    from experimentlab.llm.policy import local_policies
    from llm_support import AutoModel, FakeProvider, local_config

    config = local_config(tmp_path)
    csv, spec = fixture_csv
    task = write_task(tmp_path, spec)
    pols = local_policies(config, FakeProvider(AutoModel()), corrupt_role="designer")
    with pytest.raises(RunError, match="controlled diagnostic only"):
        start_run(csv, task, config, run_id="x", policies=pols)
    assert not (config.runs_dir / "x").exists()  # refused before anything was created


# ----------------------------------------------------------------------------- LLM menus


def test_llm_menus_offer_only_defensible_claims_and_no_repeat_review(tmp_path, fixture_csv):
    """MOCKED provider: after a review the supervisor is not offered another review of the
    same evidence; best_trial choices never include a trial the measured results contradict
    (here the majority baseline); a results review requires an engine comparison id."""
    from llm_support import AutoModel, fake_policies, local_config

    config = local_config(tmp_path)
    pols, provider = fake_policies(config, AutoModel(max_candidates=1))
    csv, spec = fixture_csv
    state, _store = run(tmp_path, config, csv, spec, policies=pols)
    assert state.status == "COMPLETED"
    reviewed_at = None
    for i, call in enumerate(provider.calls):
        props = call.schema["properties"]
        if "best_trial" in props:
            assert "T01" not in (props["best_trial"].get("enum") or [])  # majority baseline
        if call.role == "reviewer" and "review_result" in props["action"]["enum"]:
            assert "comparison_id" in props
            reviewed_at = reviewed_at if reviewed_at is not None else i
    assert reviewed_at is not None
    after = [c for c in provider.calls[reviewed_at + 1 :] if c.role == "supervisor"]
    assert after and all(
        "request_results_review" not in c.schema["properties"]["action"]["enum"] for c in after
    )
    assert "RANKING (engine" in after[0].user and "LAST RESULTS REVIEW" in after[0].user
