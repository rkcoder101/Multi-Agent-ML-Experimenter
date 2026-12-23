"""Deterministic resolution of cited result events to trial ids (review decision A).

A valid engine result event that records a completed, eligible trial and was shown to the
deciding agent counts as citing that trial. Everything else stays an event citation and is
not trial evidence. Unit cases use a small in-memory store; the end-to-end cases use the
mocked local model, so no model is called."""

from __future__ import annotations

import pytest

from experimentlab.fixtures import FIXTURE_TASK_SPEC, fixture_csv_bytes, make_fixture
from experimentlab.llm.policy import local_policies
from experimentlab.llm.single_agent import single_agent_policy
from experimentlab.orchestration.evidence import resolve_result_citations
from experimentlab.orchestration.service import open_store, start_strategy_run
from llm_support import AutoModel, FakeProvider, allowed, local_config
from orch_support import FakeTrainer, write_task


class Store:
    """The two store reads resolution uses, over plain dicts."""

    def __init__(self, events, trials):
        self._events = {e["event_id"]: e for e in events}
        self._trials = trials

    def event(self, event_id):
        return self._events.get(event_id)

    def trials(self, include_stale=False):
        return [t for t in self._trials if include_stale or not t["stale"]]


def ev(eid, trial_id=None, kind="message", mtype="tool_result", actor="engine"):
    return {
        "event_id": eid,
        "actor": actor,
        "kind": kind,
        "message_type": mtype,
        "payload": {"trial_id": trial_id} if trial_id else {},
    }


def trial(tid, finished, status="completed", stale=0):
    return {"trial_id": tid, "finished_event_id": finished, "status": status, "stale": stale}


@pytest.fixture
def store():
    return Store(
        [
            ev("E0003", "T00", kind="baseline_result", mtype=None),
            ev("E0007", "T02"),
            ev("E0009", "T03"),  # T03 failed
            ev("E0011", "T04"),  # T04 stale
            ev("E0013", "T06"),  # store links T05, payload names T06 (inconsistent)
            ev("E0015", "T07"),  # two trials claim this event
            ev("E0020"),  # an ordinary engine message, not a result
            ev("E0021", "T02", actor="designer"),  # an agent message naming a trial
        ],
        [
            trial("T00", "E0003"),
            trial("T02", "E0007"),
            trial("T03", "E0009", status="failed"),
            trial("T04", "E0011", stale=1),
            trial("T05", "E0013"),
            trial("T07", "E0015"),
            trial("T08", "E0015"),
        ],
    )


ALL_VISIBLE = frozenset(f"E{i:04d}" for i in range(30))
ELIGIBLE = {"T00", "T02", "T05", "T07", "T08"}


def test_result_event_resolves_to_its_trial_and_keeps_the_original(store):
    out, audit = resolve_result_citations(store, ("P01", "E0007"), ELIGIBLE, ALL_VISIBLE)
    assert out == ("P01", "E0007", "T02")  # original kept, resolved id added
    assert audit == [{"cited": "E0007", "resolved_to": "T02"}]


def test_baseline_result_event_resolves(store):
    out, audit = resolve_result_citations(store, ("E0003",), ELIGIBLE, ALL_VISIBLE)
    assert out == ("E0003", "T00") and audit[0]["resolved_to"] == "T00"


def test_citing_both_event_and_trial_does_not_duplicate(store):
    out, _ = resolve_result_citations(store, ("T02", "E0007"), ELIGIBLE, ALL_VISIBLE)
    assert out == ("T02", "E0007")


@pytest.mark.parametrize(
    ("cited", "why"),
    [
        ("E0009", "failed, not completed"),
        ("E0011", "stale"),
        ("E0013", "the event names"),
        ("E0015", "ambiguous"),
    ],
)
def test_ineligible_or_inconsistent_result_events_are_not_resolved(store, cited, why):
    out, audit = resolve_result_citations(store, (cited,), ELIGIBLE, ALL_VISIBLE)
    assert out == (cited,)  # nothing added: still not trial evidence
    assert why in audit[0]["not_resolved"]


def test_trial_outside_the_current_plan_is_not_resolved(store):
    out, audit = resolve_result_citations(store, ("E0007",), {"T00"}, ALL_VISIBLE)
    assert out == ("E0007",) and "not an eligible trial" in audit[0]["not_resolved"]


def test_event_not_shown_to_the_agent_is_not_resolved(store):
    out, audit = resolve_result_citations(store, ("E0007",), ELIGIBLE, frozenset({"E0003"}))
    assert out == ("E0007",) and "not shown" in audit[0]["not_resolved"]


@pytest.mark.parametrize("cited", ["E0020", "E0021", "E9999", "T99", "P01"])
def test_non_result_unknown_or_agent_events_are_left_alone(store, cited):
    out, audit = resolve_result_citations(store, (cited,), ELIGIBLE, ALL_VISIBLE)
    assert out == (cited,) and audit == []


# ----------------------------------------------------------------------------- end to end


@pytest.fixture
def churn(tmp_path):
    csv = tmp_path / "churn.csv"
    csv.write_bytes(fixture_csv_bytes(make_fixture(42, 300)))
    return csv, write_task(tmp_path, FIXTURE_TASK_SPEC)


def result_events_for(store, trial_ids):
    by_trial = {t["trial_id"]: t["finished_event_id"] for t in store.trials()}
    return [by_trial[t] for t in trial_ids if by_trial.get(t)]


class ReviewerCitesEvents:
    """AutoModel, except the reviewer cites the result *event* of a trial instead of the trial
    id whenever that event is in its menu (what pilot-p6-v3 observed)."""

    def __init__(self, store_ref):
        self.auto = AutoModel(max_candidates=1)
        self.store_ref = store_ref
        self.swapped = 0

    def __call__(self, call):
        out = self.auto(call)
        if call.role == "reviewer" and out.get("action") in ("approve", "review_result"):
            enum = call.schema["properties"]["evidence"]["items"]["enum"]
            trials = [i for i in out["evidence"] if i.startswith("T")]
            events = [e for e in result_events_for(self.store_ref(), trials) if e in enum]
            if events:
                out["evidence"] = [i for i in out["evidence"] if not i.startswith("T")] + events
                self.swapped += 1
        return out


def test_multi_agent_approval_citing_a_result_event_is_accepted_and_audited(tmp_path, churn):
    csv, task = churn
    config = local_config(tmp_path, budget={"decision_calls": 30})
    model = ReviewerCitesEvents(lambda: open_store(config, "ev"))
    _, state = start_strategy_run(
        "multi_agent",
        csv,
        task,
        config,
        run_id="ev",
        policies=local_policies(config, FakeProvider(model)),
        trainer=FakeTrainer(),
    )
    store = open_store(config, "ev")
    assert model.swapped >= 1
    audited = [
        e
        for e in store.events(("message",))
        if e["actor"] == "reviewer" and e["payload"].get("evidence_resolution")
    ]
    audits = [a for e in audited for a in e["payload"]["evidence_resolution"]]
    assert audits and all("resolved_to" in a for a in audits), audits
    # the stored citation is what the reviewer wrote (the event id), not a rewritten list
    assert audits[0]["cited"] in audited[0]["evidence"]
    assert audits[0]["resolved_to"] not in audited[0]["evidence"]
    assert state.status == "COMPLETED", (state.termination_reason, state.termination_detail)
    assert not store.events(("decision_rejected",))


class SingleAgentCitesEvents:
    """Single agent: inspect, propose one experiment, then stop citing the new trial only
    by its result event (the baselines' result events are not in this agent's menu)."""

    def __init__(self, store_ref):
        self.store_ref = store_ref
        self.proposed = 0

    def __call__(self, call):
        from llm_support import blank, first_enum

        acts = allowed(call)
        if "scan_data_risks" in acts:
            return blank(call, "scan_data_risks")
        if "inspect_profile" in acts:
            return blank(call, "inspect_profile")
        enum = call.schema["properties"]["evidence"].get("items", {}).get("enum", [])
        trials = [t for t in enum if t.startswith("T")]
        events = [e for e in result_events_for(self.store_ref(), trials[-1:]) if e in enum]
        if "run_experiment" in acts and not self.proposed:
            self.proposed += 1
            return blank(
                call,
                "run_experiment",
                family="random_forest",
                n_estimators=50,
                max_depth=5,
                min_samples_leaf=2,
                hypothesis="a deeper forest captures interactions the logistic baseline misses",
                rationale="depth 5",
                success_criterion="mean CV macro F1 above the logistic baseline",
                builds_on=trials[-1],
                evidence=trials[-1:],
            )
        return blank(
            call,
            "stop",
            stop_reason=call.schema["properties"]["stop_reason"]["enum"][0],
            best_trial=first_enum(call, "best_trial"),
            evidence=events or trials[-1:],
        )


def test_single_agent_resolves_result_events_the_same_way(tmp_path, churn):
    csv, task = churn
    config = local_config(tmp_path, budget={"candidate_trials": 1, "decision_calls": 12})
    model = SingleAgentCitesEvents(lambda: open_store(config, "sa"))
    _, state = start_strategy_run(
        "single_agent",
        csv,
        task,
        config,
        run_id="sa",
        policies={"agent": single_agent_policy(config, FakeProvider(model))},
        trainer=FakeTrainer(),
    )
    store = open_store(config, "sa")
    stops = [e for e in store.events(("message",)) if e["message_type"] == "completion"]
    audits = [a for e in stops for a in e["payload"].get("evidence_resolution", [])]
    assert audits and audits[0]["resolved_to"] == "T03", audits
    assert audits[0]["cited"] in stops[0]["evidence"]
    assert len(store.events(("gate_passed",))) == 1
    assert state.status == "COMPLETED", (state.termination_reason, state.termination_detail)
