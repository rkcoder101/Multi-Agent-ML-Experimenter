"""Persistence (milestone 3A): pause/resume, crash recovery, duplicates, budgets, event log."""

from __future__ import annotations

import sqlite3
from collections import Counter

import pytest

from experimentlab.contracts import LogisticSpec
from experimentlab.orchestration import service
from experimentlab.orchestration.contracts import ROLES
from experimentlab.orchestration.engine import Faults, SimulatedCrash
from experimentlab.orchestration.service import (
    RunError,
    cancel_run,
    open_store,
    pause_run,
    resume_run,
)
from orch_support import FakeTrainer, run


def replayed_budget(store) -> dict:
    """Recompute counters from the event log alone."""
    ev = store.events()
    decisions = sum(
        e["actor"] in ROLES and e["kind"] in ("tool_call", "message", "decision_rejected")
        for e in ev
    )
    candidates = sum(
        e["kind"] == "trial_reserved" and bool(e["payload"].get("proposal_id")) for e in ev
    )
    return {"decisions_used": decisions, "candidate_trials_used": candidates}


def assert_log_consistent(store) -> None:
    ev = store.events()
    ids = [e["event_id"] for e in ev]
    assert ids == [f"E{i:04d}" for i in range(1, len(ev) + 1)]
    pos = {e: i for i, e in enumerate(ids)}
    for e in ev:
        if e["parent_id"]:
            assert pos[e["parent_id"]] < pos[e["event_id"]], e
        for ref in e["evidence"]:
            assert store.evidence_exists(ref), (e["event_id"], ref)
    s = store.load_state()
    b = s.budget
    assert replayed_budget(store) == {
        "decisions_used": b.decisions_used,
        "candidate_trials_used": b.candidate_trials_used,
    }
    if s.pending_message_id:
        assert store.event(s.pending_message_id)["kind"] == "message"


def _comparable(store):
    events = [
        (e["kind"], e["actor"], e["recipient"], e["message_type"], e["payload"], e["evidence"])
        for e in store.events()
    ]
    trials = [
        (t["trial_id"], t["trial_key"], t["status"]) for t in store.trials(include_stale=True)
    ]
    return events, trials


def test_deterministic_rerun_produces_identical_event_logs(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv
    _, a = run(tmp_path, config, csv, spec, run_id="a")
    _, b = run(tmp_path, config, csv, spec, run_id="b")
    assert _comparable(a)[1] == _comparable(b)[1]
    ea, eb = _comparable(a)[0], _comparable(b)[0]
    strip = lambda evs: [x for x in evs if x[0] != "run_created"]  # noqa: E731 - run ids differ
    assert strip(ea) == strip(eb)
    assert_log_consistent(a)


def test_pause_resume_matches_uninterrupted_run(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv
    _, full = run(tmp_path, config, csv, spec, run_id="full")
    state, part = run(tmp_path, config, csv, spec, run_id="part", max_steps=7)
    assert state.status == "PAUSED"
    paused_budget = state.budget
    for _ in range(10):
        state = resume_run(config, "part", max_steps=5, trainer=FakeTrainer())
        assert state.budget.decisions_used >= paused_budget.decisions_used  # counters survive
        if state.status != "PAUSED":
            break
    assert state.status == "COMPLETED"
    assert _comparable(full)[1] == _comparable(part)[1]
    agent_msgs = lambda s: [  # noqa: E731  (event ids shift with pause events: drop them)
        (
            e["actor"],
            e["message_type"],
            {
                k: (
                    [r.get("resolved_to") or r.get("not_resolved") for r in v]
                    if k == "evidence_resolution"  # cited event ids shift too
                    else v
                )
                for k, v in e["payload"].items()
                if k != "comparison_id"
            },
        )
        for e in s.events(("message",))
    ]
    assert agent_msgs(full) == agent_msgs(part)
    assert_log_consistent(part)


def test_crash_after_reservation_recovers_without_rerunning_completed(
    tmp_path, config, fixture_csv
):
    csv, spec = fixture_csv
    trainer = FakeTrainer()
    with pytest.raises(SimulatedCrash):
        run(tmp_path, config, csv, spec, faults=Faults(crash_after_reservation=1), trainer=trainer)
    store = open_store(config, "r1")
    reserved = store.reserved_trials()
    assert len(reserved) == 1  # reservation was committed before training started
    assert store.load_state().budget.candidate_trials_used == 1
    calls_before = Counter(trainer.calls)

    trainer2 = FakeTrainer()
    state = resume_run(config, "r1", trainer=trainer2)
    assert state.status == "COMPLETED"
    t = store.trial(reserved[0]["trial_id"])
    assert t["status"] == "interrupted"
    assert [e["kind"] for e in store.events(("run_recovered",))] == ["run_recovered"]
    # completed baselines were not retrained; the interrupted spec was retried exactly once
    baseline_ids = {x["spec_id"] for x in store.trials() if x["is_baseline"]}
    assert all(calls_before[s] == 1 and trainer2.calls.count(s) == 0 for s in baseline_ids)
    assert trainer2.calls.count(reserved[0]["spec_id"]) == 1
    completed_keys = [x["trial_key"] for x in store.trials() if x["status"] == "completed"]
    assert len(completed_keys) == len(set(completed_keys))
    # the interrupted attempt still counts against the candidate budget
    attempts = [x for x in store.trials() if not x["is_baseline"]]
    assert state.budget.candidate_trials_used == len(attempts)
    assert_log_consistent(store)


def test_storage_refuses_a_second_completed_trial_for_the_same_key(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv
    _, store = run(tmp_path, config, csv, spec)
    done = store.trials()[0]
    with store.tx():
        tid = store.reserve_trial(
            done["trial_key"], LogisticSpec(), None, True, done["feature_plan_id"], "E0001"
        )
    with pytest.raises(sqlite3.IntegrityError), store.tx():
        store.finish_trial(tid, "completed", done["result_json"], "E0001")


def test_resume_refuses_changed_dataset(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv
    state, _ = run(tmp_path, config, csv, spec, max_steps=3)
    assert state.status == "PAUSED"
    csv.write_text(csv.read_text().replace("north", "NORTH"))
    with pytest.raises(RunError, match="dataset changed"):
        resume_run(config, "r1", trainer=FakeTrainer())


def test_resume_refuses_changed_library_versions(tmp_path, config, fixture_csv, monkeypatch):
    csv, spec = fixture_csv
    run(tmp_path, config, csv, spec, max_steps=3)
    real = service.library_versions
    monkeypatch.setattr(service, "library_versions", lambda: real() | {"scikit-learn": "9.9"})
    with pytest.raises(RunError, match="library versions changed"):
        resume_run(config, "r1", trainer=FakeTrainer())


def test_pause_and_cancel_without_live_process(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv
    with pytest.raises(SimulatedCrash):
        run(tmp_path, config, csv, spec, faults=Faults(crash_after_reservation=1))
    assert open_store(config, "r1").load_state().status == "RUNNING"  # crashed mid-run
    assert pause_run(config, "r1") == "paused"
    assert cancel_run(config, "r1") == "cancelled"
    s = open_store(config, "r1").load_state()
    assert (s.status, s.termination_reason) == ("CANCELLED", "user_cancelled")
    with pytest.raises(RunError, match="already ended"):
        resume_run(config, "r1")
    assert (config.runs_dir / "r1" / "report.md").exists()


def test_cancel_flag_is_honoured_between_steps(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv
    run(tmp_path, config, csv, spec, max_steps=2)
    store = open_store(config, "r1")
    store.set_flag("cancel_requested", True)  # what a live `run cancel` sets
    state = resume_run(config, "r1", trainer=FakeTrainer())
    assert state.termination_reason == "user_cancelled"


def test_run_ids_cannot_escape_the_runs_directory(config):
    for bad in ("../x", "a/b", "", ".hidden/..", "x" * 200):
        with pytest.raises(RunError):
            open_store(config, bad)


def test_report_is_rebuilt_from_the_store(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv
    run(tmp_path, config, csv, spec)
    text = (config.runs_dir / "r1" / "report.md").read_text()
    assert "Mode: **scripted**" in text and "not by a language model" in text
    assert "not scored" in text and "reviewer_recommended_stop" in text
    assert "customer_id` — identifier (user-declared)" in text
