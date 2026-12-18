"""Engine validation: every decision is checked before anything executes (milestone 3A)."""

from __future__ import annotations

import pytest

from experimentlab.contracts import LogisticSpec
from experimentlab.orchestration.policies import ScriptedAuditor, ScriptedDesigner, ScriptedReviewer
from experimentlab.orchestration.policies import ScriptedSupervisor as Sup
from experimentlab.orchestration.state import (
    InvalidTransition,
    RunStatus,
    Stage,
    check_lifecycle,
    check_stage,
)
from experimentlab.orchestration.tools import default_registry
from orch_support import Forced, msg, policies, rejections, run, tool


def test_lifecycle_and_stage_transitions():
    check_lifecycle(RunStatus.CREATED, RunStatus.VALIDATING)
    check_lifecycle(RunStatus.PAUSED, RunStatus.RUNNING)
    check_lifecycle(RunStatus.WAITING_FOR_HUMAN, RunStatus.VALIDATING)
    for bad in [
        (RunStatus.CREATED, RunStatus.COMPLETED),
        (RunStatus.COMPLETED, RunStatus.RUNNING),
        (RunStatus.WAITING_FOR_HUMAN, RunStatus.RUNNING),  # must revalidate first
        (RunStatus.CANCELLED, RunStatus.PAUSED),
    ]:
        with pytest.raises(InvalidTransition):
            check_lifecycle(*bad)
    check_stage(Stage.REVIEWING, Stage.EXECUTING)
    check_stage(Stage.AUDITING, Stage.AUDITING)  # tool call keeps the turn
    with pytest.raises(InvalidTransition):
        check_stage(Stage.PLANNING, Stage.EXECUTING)  # nothing trains without approval


def test_permission_matrix_is_least_privilege():
    m = default_registry().permission_matrix()
    assert m["scan_data_risks"] == ["auditor"]
    assert m["train_model"] == ["designer"]
    assert m["inspect_profile"] == ["auditor"] and "auditor" not in m["compare_trials"]
    assert default_registry().allowed("designer") == ["list_trials"]  # train_model is gated


@pytest.mark.parametrize(
    ("role", "bad", "expected"),
    [
        ("auditor", tool("compare_trials", {"trial_a": "T01", "trial_b": "T02"}), "not permitted"),
        ("auditor", tool("delete_everything"), "unknown tool"),
        ("auditor", tool("scan_data_risks", {"path": "/etc/passwd"}), "invalid arguments"),
        ("supervisor", msg("designer", "tool_result", {}), "agents cannot send"),
        (
            "supervisor",
            msg("auditor", "delegate_task", {"task": "audit"}, evidence=("T99",)),
            "does not exist",
        ),
        (
            "supervisor",
            msg("designer", "delegate_task", {"task": "design", "allocated_trials": 1}),
            "requires a clear audit",
        ),
        (
            "supervisor",
            msg("engine", "completion", {"reason": "timeout"}),
            "recorded by the engine",
        ),
        (
            "supervisor",
            msg("auditor", "approval", {"proposal_id": "P01", "reasons": ["x"]}),
            "may not send approval",
        ),
    ],
)
def test_invalid_decision_is_rejected_then_repaired(
    tmp_path, config, fixture_csv, role, bad, expected
):
    csv, spec = fixture_csv
    base = {"supervisor": Sup(), "auditor": ScriptedAuditor()}[role]
    state, store = run(
        tmp_path, config, csv, spec, policies=policies(**{role: Forced(base, [bad])})
    )
    rej = rejections(store)
    assert len(rej) == 1 and expected in rej[0], rej
    # one repair was allowed and used; the run then finished normally
    assert state.status == "COMPLETED" and state.budget.invalid_decisions == 0


def test_designer_cannot_call_gated_training_or_skip_review(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv
    designer = Forced(
        ScriptedDesigner(),
        [
            tool("train_model", {"proposal_id": "P01"}),
            msg("engine", "approval", {"proposal_id": "P01", "reasons": ["self-approve"]}),
        ],
    )
    state, store = run(tmp_path, config, csv, spec, policies=policies(designer=designer))
    rej = rejections(store)
    assert "gated" in rej[0] and "may not send approval" in rej[1]
    # both attempts failed -> invalid decision counted, control returned to the supervisor
    assert state.budget.invalid_decisions == 1
    notices = [
        e
        for e in store.events(("message",))
        if e["actor"] == "engine" and e["message_type"] == "failure"
    ]
    assert notices and notices[0]["recipient"] == "supervisor"
    # no candidate trained without an approval event preceding its reservation
    approvals = {
        e["payload"]["proposal_id"]
        for e in store.events(("message",))
        if e["message_type"] == "approval"
    }
    for t in store.trials():
        assert t["is_baseline"] or t["proposal_id"] in approvals


def test_duplicate_proposal_rejected(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv
    dup = msg(
        "reviewer",
        "experiment_proposal",
        {
            "spec": LogisticSpec().model_dump(mode="json"),  # same spec as the baseline
            "hypothesis": "re-run the baseline to see if it changes",
            "rationale": "repeat",
            "success_criterion": "anything",
        },
    )
    _, store = run(
        tmp_path, config, csv, spec, policies=policies(designer=Forced(ScriptedDesigner(), [dup]))
    )
    assert "duplicate experiment" in rejections(store)[0]


def test_reviewer_cannot_change_scores_or_approve_other_proposals(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv

    def inflate(obs):
        pid = obs.inbox[-1].payload["proposal_id"]
        return msg(
            "engine", "approval", {"proposal_id": pid, "reasons": ["ok"], "mean_macro_f1": 0.99}
        )

    def wrong_id(obs):
        return msg("engine", "approval", {"proposal_id": "P99", "reasons": ["ok"]})

    reviewer = Forced(ScriptedReviewer(), [inflate, wrong_id])
    _, store = run(tmp_path, config, csv, spec, policies=policies(reviewer=reviewer))
    rej = rejections(store)
    assert "Extra inputs are not permitted" in rej[0]
    assert "proposal under review" in rej[1]
    assert all(r["mean_macro_f1"] != 0.99 for t in store.trials() if (r := t["result"]))


def test_auditor_cannot_clear_blocking_findings(tmp_path, config, leaky_csv):
    csv, spec = leaky_csv

    def clear(obs):
        return msg("supervisor", "findings", {"status": "clear"})

    auditor = Forced(ScriptedAuditor(), [lambda o: ScriptedAuditor().decide(o), clear])
    state, store = run(tmp_path, config, csv, spec, policies=policies(auditor=auditor))
    assert any("cannot report clear" in r for r in rejections(store))
    assert state.status == "WAITING_FOR_HUMAN"
    assert store.trials() == []  # nothing trained on the suspected leaky column


def test_repeated_invalid_decisions_fail_the_run(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv

    class Broken:
        name = "broken"

        def decide(self, obs):
            raise RuntimeError("model produced garbage")

    state, store = run(tmp_path, config, csv, spec, policies=policies(supervisor=Broken()))
    assert state.status == "FAILED"
    assert state.termination_reason == "repeated_invalid_decisions"
    assert state.budget.invalid_decisions == state.budget.invalid_limit == 3
    assert state.budget.decisions_used == 6  # 3 rounds x (decision + one repair)
    assert all("policy error RuntimeError" in r for r in rejections(store))
    assert store.trials() == []
