"""Phase 6 benchmark strategies: random search (A), single agent (C), production
multi-agent workflow unchanged (B/D). Mocked or scripted only: no model is called."""

from __future__ import annotations

import numpy as np
import pytest

from experimentlab import search_space
from experimentlab.config import validate_config
from experimentlab.fixtures import FIXTURE_TASK_SPEC, fixture_csv_bytes, make_fixture
from experimentlab.llm.single_agent import single_agent_policy
from experimentlab.orchestration.contracts import ROLES
from experimentlab.orchestration.service import (
    RunError,
    open_store,
    resume_run,
    start_strategy_run,
)
from llm_support import FakeProvider, allowed, blank, first_enum, local_config
from orch_support import FakeTrainer, write_task


@pytest.fixture
def churn(tmp_path):
    csv = tmp_path / "churn.csv"
    csv.write_bytes(fixture_csv_bytes(make_fixture(42, 300)))
    return csv, write_task(tmp_path, FIXTURE_TASK_SPEC)


def scripted(tmp_path, **raw):
    return validate_config({"runs_dir": str(tmp_path / "runs"), **raw})


# ----------------------------------------------------------------------------- search space


def test_random_sequence_is_deterministic_unique_and_in_bounds():
    a = search_space.random_sequence(7, 30)
    b = search_space.random_sequence(7, 30)
    assert [s.spec_id for s in a] == [s.spec_id for s in b]
    assert len({s.spec_id for s in a}) == 30
    assert [s.spec_id for s in search_space.random_sequence(8, 30)] != [s.spec_id for s in a]
    for s in a:
        if s.family == "random_forest":
            assert 10 <= s.n_estimators <= 500 and 1 <= s.max_depth <= 32
            assert 1 <= s.min_samples_leaf <= 50
        else:
            assert 1e-3 <= s.alpha <= 1e3


def test_random_sequence_skips_excluded_specs():
    first = search_space.random_sequence(7, 3)
    rest = search_space.random_sequence(7, 3, exclude={first[0].spec_id})
    assert first[0].spec_id not in {s.spec_id for s in rest}


def test_space_describes_fixed_preprocessing_and_baselines():
    d = search_space.describe()
    assert d["version"] == search_space.SPACE_VERSION
    assert set(d["families"]) == {"logistic_regression", "random_forest"}


# ----------------------------------------------------------------------------- strategy A


def test_random_search_uses_no_decisions_and_is_reproducible(tmp_path, churn):
    csv, task = churn
    config = scripted(tmp_path)
    ids = []
    for rid in ("rs1", "rs2"):
        _, state = start_strategy_run(
            "random_search", csv, task, config, run_id=rid, search_seed=7, trainer=FakeTrainer()
        )
        assert state.status == "COMPLETED"
        assert state.termination_reason == "candidate_budget_exhausted"
        assert state.budget.decisions_used == 0
        store = open_store(config, rid)
        cand = [t for t in store.trials() if not t["is_baseline"]]
        assert len(cand) == config.budget.candidate_trials
        assert len({t["spec_id"] for t in cand}) == len(cand)  # no duplicate configuration
        assert store.attempts() == []  # no decision calls of any kind
        ids.append([t["spec_id"] for t in cand])
    assert ids[0] == ids[1]


def test_random_search_requires_scripted_mode_and_no_policies(tmp_path, churn):
    csv, task = churn
    with pytest.raises(RunError):
        start_strategy_run(
            "random_search", csv, task, local_config(tmp_path), run_id="x", search_seed=1
        )


def test_random_search_resumes_without_rerunning_completed_trials(tmp_path, churn):
    csv, task = churn
    config = scripted(tmp_path)
    trainer = FakeTrainer()
    _, state = start_strategy_run(
        "random_search",
        csv,
        task,
        config,
        run_id="rs",
        search_seed=3,
        trainer=trainer,
        max_steps=4,
    )
    assert state.status != "COMPLETED"
    before = list(trainer.calls)
    trainer2 = FakeTrainer()
    state = resume_run(config, "rs", trainer=trainer2)
    assert state.status == "COMPLETED"
    assert not set(before) & set(trainer2.calls)  # nothing trained twice
    cand = [t for t in open_store(config, "rs").trials() if not t["is_baseline"]]
    assert len(cand) == config.budget.candidate_trials


# ----------------------------------------------------------------------------- strategy C


def test_scripted_single_agent_completes_with_one_role(tmp_path, churn):
    csv, task = churn
    config = scripted(tmp_path)
    _, state = start_strategy_run(
        "single_agent", csv, task, config, run_id="sa", trainer=FakeTrainer()
    )
    assert state.status == "COMPLETED", state
    store = open_store(config, "sa")
    roles = {a["role"] for a in store.attempts()}
    assert roles == {"agent"}
    assert not {e["actor"] for e in store.events()} & set(ROLES)  # no four-role actor


class SingleAgentModel:
    """Mocked model for the single agent: scan, inspect, then one invalid proposal (a copy
    of the label as hypothesis), then valid proposals, then a true stop."""

    def __init__(self):
        self.proposals = 0
        self.depth = 3

    def __call__(self, call):
        acts = allowed(call)
        if "scan_data_risks" in acts:
            return blank(call, "scan_data_risks")
        if "inspect_profile" in acts:
            return blank(call, "inspect_profile")
        if "run_experiment" in acts:
            trials = [
                t
                for t in call.schema["properties"]["evidence"]["items"]["enum"]
                if t.startswith("T")
            ]
            self.proposals += 1
            if self.proposals == 1:  # G5 must reject: hypothesis is the rationale
                return blank(
                    call,
                    "run_experiment",
                    family="random_forest",
                    n_estimators=50,
                    max_depth=4,
                    hypothesis="deeper",
                    rationale="deeper",
                    success_criterion="higher",
                    evidence=trials[:1],
                )
            self.depth += 1
            return blank(
                call,
                "run_experiment",
                family="random_forest",
                n_estimators=50,
                max_depth=self.depth,
                min_samples_leaf=2,
                hypothesis="a deeper forest captures interactions the logistic baseline misses",
                rationale=f"depth {self.depth}",
                success_criterion="mean CV macro F1 above the logistic baseline",
                builds_on=trials[-1],
                evidence=[trials[-1]],
            )
        reasons = call.schema["properties"]["stop_reason"]["enum"]
        trials = [
            t for t in call.schema["properties"]["evidence"]["items"]["enum"] if t.startswith("T")
        ]
        return blank(
            call,
            "stop",
            stop_reason=reasons[0],
            best_trial=first_enum(call, "best_trial"),
            evidence=trials[-1:],
        )


def test_mocked_single_agent_llm_gate_rejects_then_run_completes(tmp_path, churn):
    csv, task = churn
    config = local_config(tmp_path, budget={"candidate_trials": 2, "decision_calls": 12})
    provider = FakeProvider(SingleAgentModel())
    policy = single_agent_policy(config, provider)
    _, state = start_strategy_run(
        "single_agent",
        csv,
        task,
        config,
        run_id="llm1",
        policies={"agent": policy},
        trainer=FakeTrainer(),
    )
    store = open_store(config, "llm1")
    assert state.status == "COMPLETED", (state.termination_reason, state.termination_detail)
    assert {c.role for c in provider.calls} == {"agent"}
    rejected = [e["summary"] for e in store.events(("decision_rejected",))]
    assert any("hypothesis" in r for r in rejected), rejected  # gate G5 fired
    gates = store.events(("gate_passed",))
    assert len(gates) == 2  # both valid experiments passed the gate
    assert state.budget.decisions_used <= 12


# ----------------------------------------------------------------------------- strategy B/D


def test_production_multi_agent_workflow_still_needs_all_four_roles(tmp_path, churn):
    csv, task = churn
    config = scripted(tmp_path)
    _, state = start_strategy_run(
        "multi_agent", csv, task, config, run_id="ma", trainer=FakeTrainer()
    )
    assert state.status == "COMPLETED"
    store = open_store(config, "ma")
    actors = {a["role"] for a in store.attempts()}
    assert actors == set(ROLES)
    assert store.events(("run_created",))[0]["payload"]["strategy"] == "multi_agent"


def test_unknown_strategy_is_refused(tmp_path, churn):
    csv, task = churn
    with pytest.raises(RunError, match="unknown strategy"):
        start_strategy_run("ensemble", csv, task, scripted(tmp_path), run_id="z")


def test_search_rng_is_isolated_from_global_numpy_state():
    np.random.seed(0)
    a = [s.spec_id for s in search_space.random_sequence(11, 5)]
    np.random.seed(12345)
    b = [s.spec_id for s in search_space.random_sequence(11, 5)]
    assert a == b


# ----------------------------------------------------------------------------- pilot finding


class ShortHypothesisFirst:
    """AutoModel, except the designer's first proposal has a 4-word hypothesis (what the
    pilot observed). The reviewer must then not be offered approve; it asks for a revision,
    and the revised proposal (normal hypothesis) is approved and trained."""

    def __init__(self):
        from llm_support import AutoModel

        self.auto = AutoModel(max_candidates=1)
        self.short_sent = False
        self.reviewer_menus: list[list[str]] = []

    def __call__(self, call):
        acts = allowed(call)
        if call.role == "designer" and not self.short_sent and "propose" in acts:
            self.short_sent = True
            out = self.auto(call)
            out["hypothesis"] = "Reduced depth improves stability."
            return out
        if call.role == "reviewer" and "request_revision" in acts:
            self.reviewer_menus.append(acts)
            ev = call.schema["properties"]["evidence"]["items"]["enum"]
            cite = [i for i in ev if i.startswith("P")] + [i for i in ev if i.startswith("T")]
            if "approve" not in acts:
                return blank(
                    call,
                    "request_revision",
                    reasons=["the hypothesis is too short to be testable"],
                    requested_change=first_enum(call, "requested_change"),
                    evidence=cite[:8],
                )
            out = self.auto(call)
            out["evidence"] = cite[:8]
            return out
        return self.auto(call)


def test_reviewer_is_not_offered_an_impossible_approval(tmp_path, churn):
    from experimentlab.llm.policy import local_policies

    csv, task = churn
    config = local_config(tmp_path, budget={"decision_calls": 30})
    model = ShortHypothesisFirst()
    provider = FakeProvider(model)
    _, state = start_strategy_run(
        "multi_agent",
        csv,
        task,
        config,
        run_id="hyp",
        policies=local_policies(config, provider),
        trainer=FakeTrainer(),
    )
    store = open_store(config, "hyp")
    assert "approve" not in model.reviewer_menus[0]  # short hypothesis: no approve offered
    assert "approve" in model.reviewer_menus[1]  # the revised proposal can be approved
    kinds = [e["message_type"] for e in store.events() if e["actor"] == "reviewer"]
    assert "revision_request" in kinds and "approval" in kinds
    assert not [
        e for e in store.events(("decision_rejected",)) if "cannot approve" in (e["summary"] or "")
    ]
    assert state.status == "COMPLETED", (state.termination_reason, state.termination_detail)


def test_single_agent_gate_explains_the_hypothesis_rule():
    from experimentlab.orchestration.evidence import EvidenceRuleError
    from experimentlab.orchestration.single_agent import _check_evidence

    with pytest.raises(EvidenceRuleError, match="4 words, needs 6"):
        _check_evidence({"hypothesis": "Reduced depth improves stability."}, (), [])
    with pytest.raises(EvidenceRuleError, match="repeats"):
        _check_evidence({"hypothesis": "a b c d e f", "rationale": "A b c d e f"}, (), [])
