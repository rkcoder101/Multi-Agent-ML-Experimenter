"""LocalLLMPolicy through the real engine, with a fake provider (MOCKED: no model, no
network). Covers every failure path the Phase 4 plan lists, the accounting invariant and
the absence of any fallback to scripted decisions."""

from __future__ import annotations

import sqlite3

import pytest

from experimentlab.llm import actions
from experimentlab.llm.actions import Option, Situation
from experimentlab.llm.client import OllamaError
from experimentlab.llm.policy import local_policies
from experimentlab.orchestration import service as runs
from experimentlab.orchestration.contracts import AgentDecision, ToolCall
from experimentlab.orchestration.engine import SimulatedCrash
from experimentlab.orchestration.policies import scripted_policies
from experimentlab.orchestration.service import RunError
from llm_support import (
    AutoModel,
    Call,
    FakeProvider,
    blank,
    fake_policies,
    first_enum,
    local_config,
    reply,
)
from orch_support import FakeTrainer, run, write_task


def local_run(tmp_path, fixture_csv, responder, run_id="r1", **cfg):
    config = local_config(tmp_path, **cfg)
    pols, provider = fake_policies(config, responder)
    csv, spec = fixture_csv
    state, store = run(tmp_path, config, csv, spec, run_id=run_id, policies=pols)
    return state, store, provider, config


def assert_accounting(store):
    """One authoritative ledger: every policy call is one attempt row and one decision."""
    attempts = store.attempts()
    assert store.load_state().budget.decisions_used == len(attempts)
    assert all(a["status"] in ("finished", "interrupted") for a in attempts)
    assert all(a["policy"].startswith("local-") for a in attempts)  # never scripted


class Override:
    """Wrap AutoModel; the first matching call per role gets a custom reply."""

    def __init__(self, **per_role):
        self.auto = AutoModel()
        self.per_role = {k: list(v) for k, v in per_role.items()}

    def __call__(self, call: Call):
        queue = self.per_role.get(call.role)
        if queue:
            item = queue.pop(0)
            return item(call) if callable(item) else item
        return self.auto(call)


# ----------------------------------------------------------------------------- happy path


def test_mocked_local_run_uses_all_roles_and_records_inference(tmp_path, fixture_csv):
    state, store, provider, _ = local_run(tmp_path, fixture_csv, AutoModel())
    assert state.status == "COMPLETED" and state.mode == "local"
    assert state.termination_reason == "reviewer_recommended_stop"
    assert {c.role for c in provider.calls} == {"supervisor", "auditor", "designer", "reviewer"}
    assert_accounting(store)
    a = store.attempts()[0]
    inf = a["inference"]
    for key in (
        "model",
        "prompt_version",
        "prompt_hash",
        "schema_version",
        "schema_hash",
        "options",
        "context_tokens_est",
        "started_utc",
        "finished_utc",
    ):
        assert key in inf, key
    assert "response_text" not in inf and a["response_text"] is None  # not stored by default
    assert store.load_state().budget.tokens_used == sum(
        (x["prompt_tokens"] or 0) + (x["output_tokens"] or 0) for x in store.attempts()
    )
    created = store.events(("run_created",))[0]["payload"]
    assert created["mode"] == "local" and created["model"]["provider"] == "fake"
    from experimentlab.orchestration.report import build_report

    assert "MOCKED provider" in build_report(store)


def test_record_responses_opt_in_stores_raw_text(tmp_path, fixture_csv):
    _, store, _, _ = local_run(
        tmp_path, fixture_csv, AutoModel(), ollama={"record_responses": True}
    )
    assert all(a["response_text"] for a in store.attempts())


# ----------------------------------------------------------------------------- levels 1-2


@pytest.mark.parametrize(
    ("bad", "category"),
    [
        (reply("{not json"), "invalid_json"),
        (reply("   "), "empty_response"),
        (reply('{"action": "propose", "fam', done_reason="length"), "truncated_response"),
        (lambda c: blank(c, "train_model"), "schema_invalid"),  # tool not on the menu
        (lambda c: blank(c, "propose"), "schema_invalid"),  # required fields missing
        (
            lambda c: blank(
                c,
                "propose",
                family="random_forest",
                hypothesis="h" * 12,
                rationale="x",
                success_criterion="beat T02",
                evidence=["T99"],
            ),
            "schema_invalid",
        ),  # invented evidence id
        (
            lambda c: {**blank(c, "report_no_experiment", detail="x"), "mean_macro_f1": 0.99},
            "schema_invalid",
        ),  # fabricated result field
    ],
)
def test_malformed_output_is_repaired_once(tmp_path, fixture_csv, bad, category):
    state, store, provider, _ = local_run(tmp_path, fixture_csv, Override(designer=[bad]))
    designer = [a for a in store.attempts() if a["role"] == "designer"]
    assert designer[0]["outcome"] == category and designer[0]["attempt_no"] == 0
    assert designer[1]["outcome"] == "accepted" and designer[1]["attempt_no"] == 1
    repair_call = [c for c in provider.calls if c.role == "designer"][1]
    assert "REPAIR: your previous reply for this turn was rejected" in repair_call.user
    rejected = store.events(("decision_rejected",))
    assert rejected[0]["payload"]["category"] == category
    assert state.status == "COMPLETED"
    assert_accounting(store)


def test_invented_evidence_feedback_names_the_field(tmp_path, fixture_csv):
    bad = lambda c: blank(c, "report_no_experiment", detail="none", evidence=["T42"])  # noqa: E731
    _, store, _, _ = local_run(tmp_path, fixture_csv, Override(designer=[bad]))
    first = next(a for a in store.attempts() if a["role"] == "designer")
    assert "evidence" in first["feedback"] and first["failure_category"] == "schema_invalid"


# ----------------------------------------------------------------------------- levels 3-4


def _propose(**spec):
    def make(c):
        return blank(
            c,
            "propose",
            hypothesis="testing an engine check here",
            rationale="engine check",
            success_criterion="engine accepts it",
            **spec,
        )

    return make


@pytest.mark.parametrize(
    ("bad", "fragment"),
    [
        (_propose(family="random_forest", max_depth=999), "invalid experiment_proposal payload"),
        (_propose(family="logistic_regression", alpha=0.0), "invalid experiment_proposal payload"),
        (_propose(family="logistic_regression", alpha=1.0), "duplicate experiment"),
    ],
)
def test_engine_rejects_semantic_errors(tmp_path, fixture_csv, bad, fragment):
    """Bounds and duplicates are engine checks (level 3), not schema checks."""
    _, store, _, _ = local_run(tmp_path, fixture_csv, Override(designer=[bad]))
    first = next(a for a in store.attempts() if a["role"] == "designer")
    assert first["failure_category"] == "semantic_invalid" and fragment in first["feedback"]
    assert_accounting(store)


def test_engine_rejects_over_allocation(tmp_path, fixture_csv):
    auto = AutoModel()

    def greedy(c):
        if "delegate_design" in c.schema["properties"]["action"]["enum"]:
            return blank(c, "delegate_design", allocated_trials=50)
        return auto(c)

    _, store, _, _ = local_run(tmp_path, fixture_csv, Override(supervisor=[auto, greedy]))
    bad = [a for a in store.attempts() if a["failure_category"] == "semantic_invalid"]
    assert bad and "allocated_trials must be 1..6" in bad[0]["feedback"]


@pytest.mark.parametrize(
    ("decision", "fragment"),
    [
        (
            AgentDecision(
                kind="tool",
                tool_call=ToolCall(tool="train_model", arguments={"proposal_id": "P01"}),
                summary="x",
            ),
            "gated",
        ),
        (
            AgentDecision(kind="tool", tool_call=ToolCall(tool="score_holdout"), summary="x"),
            "unknown tool",
        ),
        (
            AgentDecision(
                kind="message",
                recipient="supervisor",
                message_type="tool_result",
                payload={"ok": True},
                summary="x",
            ),
            "agents cannot send",
        ),
        (
            AgentDecision(
                kind="message",
                recipient="engine",
                message_type="approval",
                payload={"proposal_id": "P01", "reasons": ["self-approve"]},
                summary="x",
            ),
            "designer may not send approval",
        ),
        (
            AgentDecision(kind="tool", tool_call=ToolCall(tool="scan_data_risks"), summary="x"),
            "not permitted",
        ),
    ],
)
def test_engine_rejects_unauthorized_even_if_the_menu_offered_it(
    tmp_path, fixture_csv, monkeypatch, decision, fragment
):
    """Defence in depth: a faulty action menu cannot grant the model new authority."""
    original = actions.SITUATIONS["designer"]
    sent = []

    def rogue_menu(obs, config):
        if sent:
            return original(obs, config)
        sent.append(1)
        return Situation("designer", [Option("rogue", "test", build=lambda o: decision)])

    monkeypatch.setitem(actions.SITUATIONS, "designer", rogue_menu)
    _, store, _, _ = local_run(
        tmp_path, fixture_csv, Override(designer=[lambda c: blank(c, "rogue")])
    )
    first = next(a for a in store.attempts() if a["role"] == "designer")
    assert first["failure_category"] == "unauthorized" and fragment in first["feedback"]
    assert not any(e["actor"] == "designer" for e in store.events(("tool_call",)))
    holdout = [e for e in store.events() if "holdout" in str(e["payload"]).lower()]
    assert not [e for e in holdout if e["kind"] in ("tool_call", "tool_result")]


def test_repeated_invalid_decisions_fail_the_run_without_fallback(tmp_path, fixture_csv):
    """Every reply is garbage: the run fails explicitly; nothing scripted fills in."""
    state, store, provider, _ = local_run(tmp_path, fixture_csv, lambda c: reply("nope"))
    assert state.status == "FAILED" and state.termination_reason == "repeated_invalid_decisions"
    b = state.budget
    assert b.invalid_decisions == b.invalid_limit == 3
    assert len(provider.calls) == len(store.attempts()) == 6  # 3 turns x (1 + 1 repair)
    assert not store.events(("message",)) or all(
        e["actor"] == "engine" for e in store.events(("message",))
    )
    assert_accounting(store)


# ----------------------------------------------------------------------------- transport


@pytest.mark.parametrize("category", ["unavailable", "timeout", "http_error", "model_unavailable"])
def test_transport_failure_pauses_without_retry_then_resumes(tmp_path, fixture_csv, category):
    auto = AutoModel()
    failures = [OllamaError(category, "simulated")]

    def flaky(call):
        if call.role == "designer" and failures:
            return failures.pop()
        return auto(call)

    state, store, provider, config = local_run(tmp_path, fixture_csv, flaky)
    assert state.status == "PAUSED" and category in state.pause_reason
    designer = [c for c in provider.calls if c.role == "designer"]
    assert len(designer) == 1  # paused after one failed call: no retry loop
    a = store.attempts()[-1]
    assert a["outcome"] == "transport_error" and a["failure_category"] == category
    assert store.events(("inference_failed",))
    assert runs.run_status(config, "r1")["pause_reason"].startswith("inference unavailable")
    assert_accounting(store)

    pols = local_policies(config, provider)  # same responder, now healthy
    resumed = runs.resume_run(config, "r1", policies=pols, trainer=FakeTrainer())
    assert resumed.status == "COMPLETED" and resumed.pause_reason == ""
    assert_accounting(runs.open_store(config, "r1"))


def test_context_overflow_fails_before_any_model_call(tmp_path, fixture_csv):
    state, store, provider, _ = local_run(
        tmp_path, fixture_csv, AutoModel(), ollama={"num_ctx": 1024, "num_predict": 1024}
    )
    assert state.status == "FAILED" and state.termination_reason == "context_overflow"
    assert provider.calls == []
    assert store.attempts()[0]["outcome"] == "context_overflow"
    assert_accounting(store)


def test_token_budget_uses_reported_counts_only(tmp_path, fixture_csv):
    auto = AutoModel()

    def heavy(call):
        return reply(auto(call), prompt_tokens=600, output_tokens=100)

    state, store, _, _ = local_run(tmp_path, fixture_csv, heavy, ollama={"max_total_tokens": 2000})
    assert state.termination_reason == "token_budget_exhausted"
    assert state.budget.tokens_used == 2100 and len(store.attempts()) == 3


def test_missing_token_counts_are_not_estimated(tmp_path, fixture_csv):
    auto = AutoModel()
    state, store, _, _ = local_run(
        tmp_path, fixture_csv, lambda c: reply(auto(c), prompt_tokens=None, output_tokens=None)
    )
    assert state.budget.tokens_used == 0
    assert all(a["prompt_tokens"] is None for a in store.attempts())


# ----------------------------------------------------------------------------- persistence


def test_no_write_lock_is_held_during_inference(tmp_path, fixture_csv):
    """While the model is 'thinking', another process can read status and even write."""
    auto = AutoModel()
    seen = []

    def probe(call):
        db = next((tmp_path / "runs").glob("*/state.sqlite"))
        other = sqlite3.connect(db, timeout=0)
        other.execute("BEGIN IMMEDIATE")  # fails at once if the engine held a write tx
        other.rollback()
        used = other.execute("SELECT state_json FROM run").fetchone()[0]
        seen.append('"decisions_used"' in used)
        other.close()
        return auto(call)

    state, _, _, _ = local_run(tmp_path, fixture_csv, probe)
    assert state.status == "COMPLETED" and seen and all(seen)


def test_crash_during_inference_leaves_counted_interrupted_attempt(tmp_path, fixture_csv):
    auto = AutoModel()
    crashed = []

    def dies(call):
        if call.role == "designer" and not crashed:
            crashed.append(1)
            raise SimulatedCrash("process killed while waiting for the model")
        return auto(call)

    config = local_config(tmp_path)
    pols, provider = fake_policies(config, dies)
    csv, spec = fixture_csv
    with pytest.raises(SimulatedCrash):
        runs.start_run(
            csv,
            write_task(tmp_path, spec),
            config,
            run_id="r1",
            policies=pols,
            trainer=FakeTrainer(),
        )
    store = runs.open_store(config, "r1")
    reserved = [a for a in store.attempts() if a["status"] == "reserved"]
    assert len(reserved) == 1 and store.load_state().budget.decisions_used == len(store.attempts())

    state = runs.resume_run(
        config, "r1", policies=local_policies(config, provider), trainer=FakeTrainer()
    )
    store = runs.open_store(config, "r1")
    assert state.status == "COMPLETED"
    assert [a["outcome"] for a in store.attempts() if a["status"] == "interrupted"] == [
        "interrupted"
    ]
    assert store.events(("decision_interrupted",))
    assert_accounting(store)


# ----------------------------------------------------------------------------- modes


def test_preflight_failure_creates_nothing(tmp_path, fixture_csv):
    config = local_config(tmp_path)
    provider = FakeProvider(AutoModel(), preflight_error=OllamaError("model_unavailable", "x"))
    csv, spec = fixture_csv
    with pytest.raises(RunError, match="local model not usable"):
        runs.start_run(
            csv,
            write_task(tmp_path, spec),
            config,
            run_id="r1",
            policies=local_policies(config, provider),
        )
    assert not (tmp_path / "runs" / "r1").exists() and provider.calls == []


def test_mode_and_policies_must_agree(tmp_path, fixture_csv, config):
    csv, spec = fixture_csv
    task = write_task(tmp_path, spec)
    with pytest.raises(RunError, match="mode is 'local'"):
        runs.start_run(csv, task, local_config(tmp_path), run_id="a", policies=scripted_policies())
    pols, _ = fake_policies(local_config(tmp_path), AutoModel())
    with pytest.raises(RunError, match="mode is 'scripted'"):
        runs.start_run(csv, task, config, run_id="b", policies=pols)


def test_scripted_mode_never_imports_the_llm_package(tmp_path):
    import subprocess
    import sys

    code = (
        "import sys; from experimentlab.config import AppConfig;"
        "from experimentlab.orchestration.service import make_policies;"
        "p = make_policies(AppConfig());"
        "assert not [m for m in sys.modules if m.startswith('experimentlab.llm')], 'imported';"
        "print(sorted({type(x).__name__ for x in p.values()}))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "Scripted" in out.stdout


def test_supervisor_judgement_stop_needs_a_review(tmp_path, fixture_csv):
    stops = []
    auto = AutoModel()

    def watch(call):
        if call.role == "supervisor" and "stop" in call.schema["properties"]["action"]["enum"]:
            stops.append(
                (
                    call.user.split("MESSAGE TO YOU: ")[1].split()[2],
                    call.schema["properties"]["stop_reason"]["enum"],
                )
            )
        return auto(call)

    local_run(tmp_path, fixture_csv, watch)
    for msg_type, reasons in stops:
        if "insufficient_improvement" in reasons:
            assert msg_type == "type=review_result"


def test_best_trial_choices_are_current_completed_trials(tmp_path, fixture_csv):
    seen = []
    auto = AutoModel()

    def watch(call):
        if call.role == "reviewer" and "best_trial" in call.schema["properties"]:
            seen.append(first_enum(call, "best_trial"))
        return auto(call)

    local_run(tmp_path, fixture_csv, watch)
    assert seen and all(s and s.startswith("T") for s in seen)


def test_identical_tool_call_in_the_same_turn_is_rejected(tmp_path, fixture_csv):
    """Live finding (run phase4-C2-churn): the model repeated one comparison six times.
    The engine now rejects an identical read-only tool call within a turn."""
    auto = AutoModel()
    compares = []

    def loops(call):
        acts = call.schema["properties"]["action"]["enum"]
        if call.role == "supervisor" and "compare_trials" in acts and len(compares) < 2:
            compares.append(1)
            return blank(call, "compare_trials", trial_a="T02", trial_b="T01")
        return auto(call)

    state, store, _, _ = local_run(tmp_path, fixture_csv, loops)
    calls = [
        e
        for e in store.events(("tool_call",))
        if e["payload"]["tool"] == "compare_trials" and e["actor"] == "supervisor"
    ]
    assert len(calls) == 1  # executed once
    rejected = [a for a in store.attempts() if a["failure_category"] == "semantic_invalid"]
    assert rejected and "repeated tool call" in rejected[0]["feedback"]
    assert state.status == "COMPLETED"
    assert_accounting(store)


def test_controlled_corruption_is_rejected_labelled_and_repaired(tmp_path, fixture_csv):
    """Demo D mechanism (CONTROLLED): the first designer reply gets max_depth 999; the
    engine rejects it (level 3) and the next model reply is a repair."""
    config = local_config(tmp_path)
    provider = FakeProvider(AutoModel())
    pols = local_policies(config, provider, corrupt_role="designer")
    csv, spec = fixture_csv
    state, store = run(tmp_path, config, csv, spec, policies=pols, controlled_demo=True)
    designer = [a for a in store.attempts() if a["role"] == "designer"]
    first, repair = designer[0], designer[1]
    assert first["inference"]["fault_injected"].startswith("max_depth")
    assert first["failure_category"] == "semantic_invalid"
    assert "max_depth" in first["feedback"]
    assert repair["outcome"] == "accepted" and "fault_injected" not in repair["inference"]
    created = store.events(("run_created",))[0]["payload"]
    assert created["model"]["fault_injection"] == "corrupt first designer reply"
    assert state.status == "COMPLETED"
    assert_accounting(store)
