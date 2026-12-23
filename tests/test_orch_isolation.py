"""Isolation: zero holdout exposure, role-specific views, all-row redaction, no network.

The holdout sentinel test is the ONLY place holdout rows are inspected. It does so from
the test side (recomputing the split), never through production code.
"""

from __future__ import annotations

import json
import socket

import pandas as pd

from experimentlab.data.loader import load_csv
from experimentlab.data.splits import make_split_plan
from experimentlab.fixtures import FIXTURE_TASK_SPEC, fixture_csv_bytes, make_fixture
from experimentlab.orchestration.policies import scripted_policies
from experimentlab.training.cv import cross_validate_spec
from orch_support import Recording, run

SENTINEL_TEXT = "HOLDOUTSENTINELXYZ"
SENTINEL_NUM = 987654.32


def _sentinel_csv(tmp_path, config):
    """Fixture whose holdout rows (and only those) carry unmistakable values."""
    frame = make_fixture(42, 600)
    path = tmp_path / "sentinel.csv"
    path.write_bytes(fixture_csv_bytes(frame))
    ds = load_csv(path, config.data)
    split = make_split_plan(
        ds.frame,
        FIXTURE_TASK_SPEC,
        ds.fingerprint,
        config.seed,
        config.training.holdout_fraction,
        config.budget.cv_folds,
    )
    hold = list(split.holdout_rows)
    frame.loc[hold, "region"] = SENTINEL_TEXT
    frame.loc[hold, "monthly_spend"] = SENTINEL_NUM
    path.write_bytes(fixture_csv_bytes(frame))
    ds2 = load_csv(path, config.data)
    again = make_split_plan(
        ds2.frame,
        FIXTURE_TASK_SPEC,
        ds2.fingerprint,
        config.seed,
        config.training.holdout_fraction,
        config.budget.cv_folds,
    )
    assert again.holdout_rows == split.holdout_rows  # split depends on labels, not features
    assert (pd.read_csv(path).loc[hold, "region"] == SENTINEL_TEXT).all()
    return path, len(split.dev_rows)


def test_no_agent_observation_or_event_contains_holdout_values(tmp_path, config):
    csv, n_dev = _sentinel_csv(tmp_path, config)
    recorders = {r: Recording(p) for r, p in scripted_policies().items()}
    state, store = run(
        tmp_path, config, csv, FIXTURE_TASK_SPEC, policies=recorders, trainer=cross_validate_spec
    )  # the real trainer: dev folds only
    assert state.status == "COMPLETED"
    seen = [o.model_dump_json() for r in recorders.values() for o in r.seen]
    assert seen
    stored = json.dumps(store.events()) + json.dumps(store.trials()) + json.dumps(store.findings())
    for blob in [*seen, stored]:
        assert SENTINEL_TEXT not in blob and "987654" not in blob
    # every trained row count is a development count (folds of dev rows)
    for t in store.trials():
        for f in t["result"]["folds"]:
            assert f["n_train"] + f["n_val"] == n_dev


def test_views_are_role_specific(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv
    recorders = {r: Recording(p) for r, p in scripted_policies().items()}
    run(tmp_path, config, csv, spec, policies=recorders)
    keys = {r: set().union(*(o.view for o in rec.seen)) for r, rec in recorders.items()}
    common = {"objective", "task_spec_version", "data_ready"}
    facts = {
        "ranking",
        "comparisons",
        "last_review",
        "results_review_current",
    }  # engine-computed (Phase 5)
    assert keys["supervisor"] == common | {"audit_clear", "open_human_requests", "trials"} | facts
    assert keys["auditor"] == common | {
        "eligibility",
        "declared_exclusions",
        "confirmed_features",
        "findings",
        "setup_error",
        "answered_requests",
        "scan_done",
        "columns",
    }
    assert keys["designer"] == common | {
        "dev_rows",
        "minority_share",
        "n_numeric",
        "n_categorical",
        "trials",
        "proposals",
    }
    assert keys["reviewer"] == common | {"trials", "proposals"} | facts
    # only the auditor ever sees column names
    features = [c for c in make_fixture(42, 50).columns if c != spec.target_column]
    for role in ("supervisor", "designer", "reviewer"):
        blob = "".join(o.model_dump_json() for o in recorders[role].seen)
        assert not any(f'"{c}"' in blob or f"'{c}'" in blob for c in features), role
    # the supervisor sees summaries, not per-fold scores
    sup_trials = [t for o in recorders["supervisor"].seen for t in o.view["trials"]]
    assert sup_trials and all("fold_macro_f1" not in t for t in sup_trials)
    sup_comps = [c for o in recorders["supervisor"].seen for c in o.view["comparisons"]]
    assert all("fold_diffs" not in c for c in sup_comps)
    # each policy saw only its own private memory
    for role, rec in recorders.items():
        others = {"scanned_version"} if role != "auditor" else {"final_review"}
        assert all(not (set(o.memory) & others) for o in rec.seen), role


def test_all_row_counts_are_withheld_from_agents_but_shown_to_human(tmp_path, config):
    frame = make_fixture(42, 300)
    dups = frame.iloc[:5].assign(customer_id=[f"D{i}" for i in range(5)])  # new ids, same data
    frame = pd.concat([frame, dups], ignore_index=True)
    path = tmp_path / "dups.csv"
    path.write_bytes(fixture_csv_bytes(frame))
    recorders = {r: Recording(p) for r, p in scripted_policies().items()}
    state, store = run(tmp_path, config, path, FIXTURE_TASK_SPEC, policies=recorders)
    assert state.status == "WAITING_FOR_HUMAN"
    finding = next(f for f in store.findings() if f["code"] == "duplicate_rows")
    assert "5" in finding["human_message"]  # the human sees the count
    agent_view = [
        f
        for o in recorders["auditor"].seen
        for f in o.view.get("findings", [])
        if f["code"] == "duplicate_rows"
    ]
    assert agent_view and all(f["detail"] == {"scope": "all_rows"} for f in agent_view)


def test_full_run_makes_no_network_calls(tmp_path, config, fixture_csv, monkeypatch):
    def deny(*a, **k):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    csv, spec = fixture_csv
    state, _ = run(tmp_path, config, csv, spec, trainer=cross_validate_spec)
    assert state.status == "COMPLETED"
