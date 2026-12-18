"""Phase 4 compatibility: Phase 3 databases migrate in place, scripted thresholds come from
validated TOML, and engine safety limits are configurable and separate from heuristics."""

from __future__ import annotations

import json
import sqlite3

import pytest

from experimentlab.config import AppConfig, ConfigError, validate_config
from experimentlab.orchestration import service as runs
from experimentlab.orchestration.policies import Thresholds
from experimentlab.orchestration.report import build_report
from experimentlab.orchestration.store import SCHEMA_VERSION, RunStore
from orch_support import FakeTrainer, run


def unstable_forest(spec):
    """Forests are noisy (fold sd > 0.03), so the scripted reviewer asks for a revision."""
    if spec.family == "random_forest":
        return [0.65, 0.80, 0.72]
    if spec.family == "majority":
        return [0.40, 0.40, 0.40]
    return [0.70, 0.71, 0.72]


def test_phase3_database_is_migrated_and_stays_readable(tmp_path, config, fixture_csv):
    csv, spec = fixture_csv
    run(tmp_path, config, csv, spec)
    db = tmp_path / "runs" / "r1" / "state.sqlite"
    con = sqlite3.connect(db)  # turn it back into a Phase 3 database
    con.execute("DROP TABLE decision_attempts")
    con.execute("PRAGMA user_version = 0")
    row = json.loads(con.execute("SELECT state_json FROM run").fetchone()[0])
    for key in ("mode", "pause_reason"):
        row.pop(key)
    for key in ("tokens_used", "token_limit"):
        row["budget"].pop(key)
    con.execute("UPDATE run SET state_json = ?", (json.dumps(row),))
    con.commit()
    con.close()

    store = RunStore(db)  # opening migrates additively
    assert store.conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert store.attempts() == []
    state = store.load_state()
    assert state.mode == "scripted" and state.budget.tokens_used == 0
    assert "Mode: **scripted**" in build_report(store)
    assert runs.run_status(config, "r1")["status"] == "COMPLETED"


def test_scripted_thresholds_come_from_validated_toml(tmp_path, fixture_csv):
    cfg = validate_config(
        {"runs_dir": str(tmp_path / "runs"), "scripted_policy": {"patience": 1, "min_delta": 0.01}}
    )
    th = runs.make_policies(cfg)["supervisor"].th
    assert th == Thresholds(patience=1, min_delta=0.01)
    assert Thresholds.from_config(AppConfig().scripted_policy) == Thresholds()  # same defaults
    csv, spec = fixture_csv
    _, store = run(tmp_path, cfg, csv, spec)
    created = store.events(("run_created",))[0]["payload"]
    assert created["scripted_policy"]["patience"] == 1  # resolved values recorded per run


@pytest.mark.parametrize(
    "bad",
    [
        {"scripted_policy": {"var_threshold": 0}},
        {"scripted_policy": {"patience": 0}},
        {"scripted_policy": {"pateince": 2}},
        {"budget": {"invalid_decisions": 0}},
        {"budget": {"max_revisions_per_lineage": 9}},
    ],
)
def test_invalid_policy_and_safety_settings_are_rejected(bad):
    with pytest.raises(ConfigError):
        validate_config(bad)


def test_default_routes_are_unchanged_by_the_toml_move(tmp_path, config, fixture_csv):
    """Defaults resolve to the Phase 3 constants, so the scripted route is identical."""
    csv, spec = fixture_csv
    state, store = run(tmp_path, config, csv, spec, trainer=FakeTrainer(unstable_forest))
    explicit = validate_config(
        {
            "runs_dir": str(tmp_path / "runs2"),
            "scripted_policy": {"min_delta": 0.005, "var_threshold": 0.03, "patience": 2},
        }
    )
    state2, store2 = run(
        tmp_path, explicit, csv, spec, run_id="r2", trainer=FakeTrainer(unstable_forest)
    )
    route = [(e["actor"], e["message_type"]) for e in store.events(("message",))]
    route2 = [(e["actor"], e["message_type"]) for e in store2.events(("message",))]
    assert route == route2 and state.termination_reason == state2.termination_reason


def test_engine_safety_limits_are_configurable(tmp_path, fixture_csv):
    """Revision limit 0: the engine refuses any revision request, whatever the policy says."""
    cfg = validate_config(
        {
            "runs_dir": str(tmp_path / "runs"),
            "budget": {"max_revisions_per_lineage": 0, "invalid_decisions": 5},
        }
    )
    csv, spec = fixture_csv
    state, store = run(tmp_path, cfg, csv, spec, trainer=FakeTrainer(unstable_forest))
    assert state.budget.invalid_limit == 5
    rejected = [e["summary"] for e in store.events(("decision_rejected",))]
    assert any("revision limit reached" in r for r in rejected)
    assert not [e for e in store.events(("message",)) if e["message_type"] == "revision_request"]
