"""Scripted multi-agent workflow (milestone 3B): routes, feedback, human input, stopping."""

from __future__ import annotations

import hashlib
import itertools

import pytest

from experimentlab.contracts import TaskSpec
from experimentlab.orchestration.policies import (
    ScriptedDesigner,
    ScriptedReviewer,
    ScriptedSupervisor,
    Thresholds,
)
from experimentlab.orchestration.service import (
    RunError,
    answer_request,
    pending_questions,
    resume_run,
)
from orch_support import FakeTrainer, Forced, msg, policies, run


def _messages(store, mtype=None, sender=None):
    return [
        e
        for e in store.events(("message",))
        if (mtype is None or e["message_type"] == mtype)
        and (sender is None or e["actor"] == sender)
    ]


def _route(store):
    return [(e["actor"], e["recipient"], e["message_type"]) for e in _messages(store)]


def unstable_forest(spec):
    """Forests are noisy and below the logistic baseline; logistic variants are flat."""
    if spec.family == "majority":
        return [0.4, 0.4, 0.4]
    if spec.family == "logistic_regression":
        return (
            [0.96, 0.97, 0.98]
            if spec.alpha == 1.0 and spec.class_weight is None
            else [
                0.95,
                0.96,
                0.97,
            ]
        )
    return [0.88, 0.93, 0.98] if spec.max_depth >= 8 else [0.90, 0.92, 0.94]


def test_full_route_audit_design_review_execute_stop(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv
    state, store = run(tmp_path, config, csv, spec)
    route = _route(store)
    assert route[:3] == [
        ("supervisor", "auditor", "delegate_task"),
        ("auditor", "supervisor", "findings"),
        ("supervisor", "designer", "delegate_task"),
    ]
    assert ("designer", "reviewer", "experiment_proposal") in route
    assert ("reviewer", "engine", "approval") in route
    assert ("engine", "supervisor", "tool_result") in route
    assert route[-2:] == [
        ("reviewer", "supervisor", "review_result"),
        ("supervisor", "engine", "completion"),
    ]
    assert state.status == "COMPLETED" and state.termination_reason == "reviewer_recommended_stop"
    assert {e["kind"] for e in store.events()} >= {"tool_call", "tool_result", "trial_reserved"}


def test_rejected_proposal_is_revised_and_then_approved(tmp_path, config, fixture_csv):
    """Reviewer feedback changes the designer's next action (the required 'reflection')."""
    csv, spec = fixture_csv
    state, store = run(tmp_path, config, csv, spec, trainer=FakeTrainer(unstable_forest))
    req = _messages(store, "revision_request")[0]
    assert req["payload"]["requested_change"] == "simpler"
    assert "fold sd" in req["payload"]["reasons"][0]
    revised = next(
        p
        for p in store.proposals()
        if p["payload"].get("revision_of") == req["payload"]["proposal_id"]
    )
    original = store.proposal(req["payload"]["proposal_id"])
    assert original["status"] == "revision_requested"
    assert revised["lineage_id"] == original["lineage_id"] and revised["revision"] == 1
    assert revised["payload"]["spec"]["max_depth"] < original["payload"]["spec"]["max_depth"]
    assert revised["status"] == "executed"
    assert state.budget.revision_requests == 1
    # the reviewer, not the designer, decided: improvement over baseline is not supported
    final = _messages(store, "review_result")[-1]
    assert final["payload"]["verdict"] == "improvement_not_supported"


def test_reviewer_escalation_redirects_designer_to_another_family(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv
    th = Thresholds(max_revisions=0)  # reviewer must escalate instead of asking for a revision
    pol = policies(reviewer=ScriptedReviewer(th), supervisor=ScriptedSupervisor(th))
    state, store = run(
        tmp_path, config, csv, spec, policies=pol, trainer=FakeTrainer(unstable_forest)
    )
    rejection = _messages(store, "rejection")[0]
    rejected = store.proposal(rejection["payload"]["proposal_id"])
    assert rejected["status"] == "rejected" and state.budget.escalations >= 1
    nxt = next(e for e in _messages(store, sender="supervisor") if e["seq"] > rejection["seq"])
    assert nxt["payload"]["requested_change"] == "different_family"
    follow = next(p for p in store.proposals() if p["proposal_id"] > rejected["proposal_id"])
    assert follow["payload"]["spec"]["family"] != rejected["payload"]["spec"]["family"]


def test_supervisor_acts_on_high_variance_review(tmp_path, config, fixture_csv):
    """A high-variance verdict overrides the supervisor's own stop signal once."""
    csv, spec = fixture_csv

    def scores(s):
        if s.family == "majority":
            return [0.4] * 3
        if s.family == "logistic_regression":
            return [0.70, 0.70, 0.70]
        return [0.74, 0.80, 0.86]  # every forest: clear gain, high fold variance

    review = msg(
        "reviewer",
        "delegate_task",
        {"task": "review_results"},
    )

    def ask_review(obs):  # after the first candidate, ask for a results review
        if obs.inbox and obs.inbox[-1].message_type == "tool_result":
            return review
        return ScriptedSupervisor().decide(obs)

    sup = Forced(ScriptedSupervisor(), [ask_review, ask_review, ask_review])
    _, store = run(
        tmp_path, config, csv, spec, policies=policies(supervisor=sup), trainer=FakeTrainer(scores)
    )
    hv = next(
        e for e in _messages(store, "review_result") if e["payload"]["verdict"] == "high_variance"
    )
    nxt = next(e for e in _messages(store, sender="supervisor") if e["seq"] > hv["seq"])
    assert nxt["message_type"] == "delegate_task"
    assert nxt["payload"]["requested_change"] == "reduce_variance"
    assert hv["event_id"] in nxt["evidence"]


def test_human_clarification_pauses_records_and_resumes(tmp_path, config, leaky_csv):
    csv, spec = leaky_csv
    task_file = tmp_path / "r1.task.json"
    state, store = run(tmp_path, config, csv, spec)
    assert state.status == "WAITING_FOR_HUMAN" and store.trials() == []
    before = hashlib.sha256(task_file.read_bytes()).hexdigest()
    qs = pending_questions(config, "r1")
    assert [(q["code"], q["column"]) for q in qs] == [("possible_leakage", "account_closed_flag")]
    assert "0.9" in qs[0]["explanation"] and "post-outcome" in qs[0]["explanation"]
    with pytest.raises(RunError, match="not a valid choice"):
        answer_request(config, "r1", qs[0]["request_id"], {qs[0]["finding_id"]: "drop_rows"})
    with pytest.raises(RunError, match="answer exactly"):
        answer_request(config, "r1", qs[0]["request_id"], {})
    with pytest.raises(RunError, match="waiting for a human"):
        resume_run(config, "r1", trainer=FakeTrainer())
    v = answer_request(
        config, "r1", qs[0]["request_id"], {qs[0]["finding_id"]: "unavailable_at_prediction"}
    )
    assert v == 2
    assert hashlib.sha256(task_file.read_bytes()).hexdigest() == before  # input untouched
    v2 = TaskSpec.model_validate_json(store.task_spec_row(2)["spec_json"])
    assert v2.unavailable_at_prediction == ("account_closed_flag",)
    assert (config.runs_dir / "r1" / "task_spec.v2.json").exists()
    state = resume_run(config, "r1", trainer=FakeTrainer())
    assert state.status == "COMPLETED" and state.task_spec_version == 2
    human = _messages(store, "human_response")[0]
    assert human["actor"] == "human" and human["recipient"] == "auditor"
    # every trial uses the v2 feature plan, which no longer contains the leaky column
    assert {t["feature_plan_id"] for t in store.trials(include_stale=True)} == {
        state.feature_plan_id
    }


def test_answer_that_makes_task_impossible_terminates_safely(tmp_path, config, fixture_csv):
    """A declared identifier that repeats means grouped rows: refused with guidance."""
    csv, spec = fixture_csv
    grouped = spec.model_copy(update={"identifier_columns": ("plan",)})
    state, store = run(tmp_path, config, csv, grouped)
    assert state.status == "FAILED" and state.termination_reason == "task_not_eligible"
    assert "grouped_rows_detected" in state.termination_detail
    assert store.trials() == [] and state.budget.decisions_used == 0


@pytest.mark.parametrize(
    ("field", "code"),
    [("time_ordered", "unsupported_time_series"), ("rows_independent", "unsupported_grouped")],
)
def test_unsupported_tasks_are_refused_before_any_agent_runs(
    tmp_path, config, fixture_csv, field, code
):
    csv, spec = fixture_csv
    bad = spec.model_copy(update={field: not getattr(spec, field)})
    state, store = run(tmp_path, config, csv, bad)
    assert (state.status, state.termination_reason) == ("FAILED", "task_not_eligible")
    assert code in state.termination_detail and store.trials() == []


def test_candidate_budget_exhaustion(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv
    cfg = config.model_copy(
        update={"budget": config.budget.model_copy(update={"candidate_trials": 2})}
    )
    state, store = run(tmp_path, cfg, csv, spec)
    assert state.termination_reason == "candidate_budget_exhausted"
    assert state.budget.candidate_trials_used == 2
    assert sum(not t["is_baseline"] for t in store.trials()) == 2


def test_failed_trials_count_against_the_budget(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv
    trainer = FakeTrainer(lambda s: None if s.family == "random_forest" else [0.7, 0.71, 0.72])
    state, store = run(tmp_path, config, csv, spec, trainer=trainer)
    failed = [t for t in store.trials() if t["status"] == "failed"]
    assert failed and state.budget.candidate_trials_used >= len(failed)
    after_fail = next(
        e
        for e in _messages(store, sender="supervisor")
        if e["seq"] > store.event(failed[0]["finished_event_id"])["seq"]
    )
    assert after_fail["payload"].get("requested_change") == "different_family"
    assert state.status == "COMPLETED"


def test_decision_budget_is_enforced_by_the_engine(tmp_path, config, fixture_csv):
    """A supervisor that never stops is stopped by the engine, not by itself."""
    csv, spec = fixture_csv

    class Endless:
        name = "endless"

        def decide(self, obs):
            return msg("auditor", "delegate_task", {"task": "audit"})

    # Since Phase 5 a repeated audit request for an already-clear spec is rejected as a
    # duplicate; a generous invalid-decision limit keeps the focus on the decision budget.
    loose = config.model_copy(
        update={"budget": config.budget.model_copy(update={"invalid_decisions": 20})}
    )
    state, store = run(tmp_path, loose, csv, spec, policies=policies(supervisor=Endless()))
    assert state.termination_reason == "decision_budget_exhausted"
    assert state.budget.decisions_used == state.budget.decisions_limit == 24
    assert any(
        "repeated request" in (e["summary"] or "") for e in store.events(("decision_rejected",))
    )


def test_no_progress_loop_is_cut(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv

    class Stuck:
        name = "stuck"

        def decide(self, obs):
            return msg("supervisor", "failure", {"reason": "cannot_proceed", "detail": "x"})

    state, _ = run(tmp_path, config, csv, spec, policies=policies(designer=Stuck()))
    assert (state.status, state.termination_reason) == ("FAILED", "no_progress")
    assert state.budget.hops_without_progress == state.budget.max_hops_without_progress


def test_wall_time_limit_with_injected_clock(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv
    ticks = itertools.count(0, 400)  # every clock read advances 400 s
    state, _ = run(tmp_path, config, csv, spec, clock=lambda: next(ticks))
    assert state.termination_reason == "timeout"
    assert state.budget.active_seconds >= config.budget.wall_time_seconds


def test_designer_exhaustion_ends_run_with_no_eligible_experiments(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv

    class Empty(ScriptedDesigner):
        def _moves(self, request, ref, v):
            return []

    state, _ = run(tmp_path, config, csv, spec, policies=policies(designer=Empty()))
    assert state.termination_reason == "no_eligible_experiments"


def test_scripted_rules_do_not_key_on_dataset_names(tmp_path, config, fixture_csv):
    """Same data and scores under another dataset name -> identical decisions."""
    csv, spec = fixture_csv
    _, a = run(tmp_path, config, csv, spec, run_id="a")
    _, b = run(tmp_path, config, csv, spec.model_copy(update={"dataset_name": "zzz"}), run_id="b")
    assert _route(a) == _route(b)
