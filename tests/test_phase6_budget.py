"""Phase 6 / Phase 5 review item A: stage-aware decision reserve and accurate stop reasons."""

from __future__ import annotations

import pytest

from experimentlab.config import ConfigError, migrate_stored_config, validate_config
from experimentlab.fixtures import FIXTURE_TASK_SPEC, fixture_csv_bytes, make_fixture
from experimentlab.orchestration import budget_rules as br
from orch_support import FakeTrainer, run

# ----------------------------------------------------------------------------- pure rules


def test_rule_costs_are_derived_from_the_workflow_not_a_percentage():
    ma, sa = br.MULTI_AGENT, br.SINGLE_AGENT
    # multi-agent: delegate -> propose -> approve, then delegate review -> review -> stop
    assert br.needed_for_experiment(ma, has_comparison=True) == 2 + 3
    assert br.needed_for_experiment(ma, has_comparison=False) == 2 + 4
    assert br.physical_minimum(ma) == 2
    # single agent: one decision per experiment, one to stop (+1 to compare first)
    assert br.needed_for_experiment(sa, has_comparison=True) == 0 + 1
    assert br.needed_for_experiment(sa, has_comparison=False) == 0 + 2
    assert br.close_cost(ma, has_candidate=False, has_comparison=False) == 1
    for limit in (10, 24, 100):  # independent of the total: not a share of it
        assert (
            br.budget_record(limit=limit, used=5, required_reserve=4, workflow=ma.name)[
                "required_reserve"
            ]
            == 4
        )


def test_budget_record_fields():
    rec = br.budget_record(limit=24, used=16, required_reserve=5, workflow="multi_agent")
    assert rec == {
        "total": 24,
        "consumed": 16,
        "remaining": 8,
        "required_reserve": 5,
        "workflow": "multi_agent",
        "rule": br.RULE_VERSION,
    }


@pytest.mark.parametrize(
    ("reason", "remaining", "needed", "ok"),
    [
        ("decision_budget_exhausted", 0, 5, True),
        ("decision_budget_exhausted", 3, 5, False),  # not exhausted: 3 remain
        ("insufficient_decision_budget", 3, 5, True),
        ("insufficient_decision_budget", 6, 5, False),  # another experiment fits
        ("insufficient_decision_budget", 0, 5, False),  # that is exhaustion
        ("reviewer_recommended_stop", 9, 5, True),  # not a budget claim
    ],
)
def test_budget_stop_claims_must_be_literally_true(reason, remaining, needed, ok):
    problem = br.budget_stop_problem(reason, remaining=remaining, needed_for_next=needed)
    assert (problem is None) == ok, problem


# ----------------------------------------------------------------------------- config


@pytest.mark.parametrize(
    "raw",
    [
        {"budget": {"decision_reserve": 4}},
        {"scripted_policy": {"reserve_decisions": 4}},
    ],
)
def test_removed_reserve_keys_are_rejected_with_a_named_error(raw):
    with pytest.raises(ConfigError, match="reserve"):
        validate_config(raw)


def test_legacy_stored_config_is_migrated_not_rejected():
    legacy = {
        "budget": {"decision_calls": 24, "decision_reserve": 4},
        "scripted_policy": {"reserve_decisions": 4},
    }
    migrated, dropped = migrate_stored_config(legacy)
    assert sorted(dropped) == ["budget.decision_reserve", "scripted_policy.reserve_decisions"]
    validate_config(migrated)  # loads cleanly
    assert "decision_reserve" in legacy["budget"]  # the input is not mutated


# ----------------------------------------------------------------------------- end to end


@pytest.fixture
def churn(tmp_path):
    csv = tmp_path / "churn.csv"
    csv.write_bytes(fixture_csv_bytes(make_fixture(42, 300)))
    return csv


@pytest.mark.parametrize(
    ("calls", "reason"),
    [
        (10, "decision_budget_exhausted"),
        (14, "insufficient_decision_budget"),
        (40, "reviewer_recommended_stop"),
    ],
)
def test_scripted_run_reports_the_true_budget_reason(tmp_path, churn, calls, reason):
    config = validate_config(
        {"runs_dir": str(tmp_path / "runs"), "budget": {"decision_calls": calls}}
    )
    state, store = run(tmp_path, config, churn, FIXTURE_TASK_SPEC, trainer=FakeTrainer())
    assert state.status == "COMPLETED", state
    assert state.termination_reason == reason
    end = store.events(("run_terminated",))[-1]["payload"]["decision_budget"]
    assert end["total"] == calls
    assert end["consumed"] == state.budget.decisions_used
    assert end["remaining"] == calls - state.budget.decisions_used
    assert end["rule"] == br.RULE_VERSION
    if reason == "decision_budget_exhausted":
        assert end["remaining"] == 0
    if reason == "insufficient_decision_budget":
        assert 0 < end["remaining"] < end["required_reserve"] + 2  # next cycle cannot fit


# ----------------------------------------------------------------------------- pilot v2


class _BadReviewer:
    """Reviewer that always picks a tool it is not permitted to use (invalid)."""

    name = "bad-reviewer"

    def decide(self, obs):
        from orch_support import tool

        return tool("train_model", {}, summary="not allowed")


class _ClaimNoExperiments:
    """Supervisor that, after an engine hand-back, claims no eligible experiments; records
    the engine's answer and then defers to the scripted supervisor."""

    name = "claim-no-experiments"

    def __init__(self, inner):
        self.inner = inner
        self.tried = False

    def decide(self, obs):
        from orch_support import msg

        last = obs.inbox[-1] if obs.inbox else None
        if not self.tried and last is not None and last.message_type == "failure":
            self.tried = True
            return msg(
                "engine",
                "completion",
                {"reason": "no_eligible_experiments"},
                evidence=(last.message_id,),
            )
        return self.inner.decide(obs)


def test_no_eligible_experiments_cannot_follow_another_roles_failure(tmp_path, churn):
    from experimentlab.orchestration.policies import scripted_policies
    from orch_support import policies, rejections

    config = validate_config({"runs_dir": str(tmp_path / "runs")})
    pol = policies(
        reviewer=_BadReviewer(),
        supervisor=_ClaimNoExperiments(scripted_policies()["supervisor"]),
    )
    state, store = run(tmp_path, config, churn, FIXTURE_TASK_SPEC, policies=pol, max_steps=60)
    assert any("must follow the designer's report" in r for r in rejections(store))
    assert state.termination_reason != "no_eligible_experiments"


def test_single_agent_cannot_claim_no_eligible_experiments_after_using_all_candidates():
    import types

    from experimentlab.orchestration.contracts import AgentDecision
    from experimentlab.orchestration.engine import DecisionRejected
    from experimentlab.orchestration.single_agent import SingleAgentOrchestrator

    fake = types.SimpleNamespace(
        state=types.SimpleNamespace(
            budget=types.SimpleNamespace(candidate_trials_remaining=0, decisions_remaining=10)
        ),
    )
    d = AgentDecision(
        kind="message",
        recipient="engine",
        message_type="completion",
        payload={"reason": "no_eligible_experiments"},
        summary="s",
        evidence=("T03",),
    )
    with pytest.raises(DecisionRejected, match="candidate_budget_exhausted"):
        SingleAgentOrchestrator._check_stop(fake, d, None)
