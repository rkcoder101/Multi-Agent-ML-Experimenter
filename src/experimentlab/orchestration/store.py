"""SQLite persistence for one run: ``runs/<run_id>/state.sqlite``.

One database per run keeps runs isolated: nothing from another run can reach this one's
observations. Every engine step writes its events *and* the resulting run state in one
transaction (``with store.tx():``), so the stored state always matches the event log.

Tables
  run          one row: lifecycle status, stage, routing, budgets, fingerprints, flags
  task_specs   versioned task specs (v1 = input file; later versions = human answers)
  events       append-only log (messages, tool calls/results, decisions, state changes)
  trials       reservations and results; at most one *completed* row per trial_key
  proposals    experiment proposals and their review status
  findings     auditor-tool findings (engine-generated evidence ids F01, F02, ...)
  human_requests  open/answered clarification requests
  memory       private working memory per role (JSON)
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experimentlab.orchestration.contracts import BudgetState, RunState
from experimentlab.procs import token_alive, token_for

SCHEMA = """
CREATE TABLE IF NOT EXISTS run (
    run_id TEXT PRIMARY KEY,
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL,
    state_json TEXT NOT NULL,
    data_path TEXT NOT NULL,
    dataset_sha256 TEXT NOT NULL,
    config_json TEXT NOT NULL,
    config_sha256 TEXT NOT NULL,
    versions_json TEXT NOT NULL,
    pause_requested INTEGER NOT NULL DEFAULT 0,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    owner_pid INTEGER
);
CREATE TABLE IF NOT EXISTS task_specs (
    version INTEGER PRIMARY KEY,
    spec_json TEXT NOT NULL,
    spec_sha256 TEXT NOT NULL,
    created_utc TEXT NOT NULL,
    reason TEXT NOT NULL,
    source_event_id TEXT
);
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    ts TEXT NOT NULL,
    kind TEXT NOT NULL,
    actor TEXT NOT NULL,
    recipient TEXT,
    message_type TEXT,
    summary TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    parent_id TEXT,
    budget_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trials (
    trial_id TEXT PRIMARY KEY,
    trial_key TEXT NOT NULL,
    spec_id TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    proposal_id TEXT,
    is_baseline INTEGER NOT NULL,
    feature_plan_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('reserved','completed','failed','interrupted')),
    stale INTEGER NOT NULL DEFAULT 0,
    result_json TEXT,
    reserved_event_id TEXT NOT NULL,
    finished_event_id TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS one_completed_trial_per_key
    ON trials(trial_key) WHERE status = 'completed';
CREATE TABLE IF NOT EXISTS proposals (
    proposal_id TEXT PRIMARY KEY,
    lineage_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    spec_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    feature_plan_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN
        ('pending','approved','revision_requested','rejected','executed','abandoned')),
    review_json TEXT,
    created_event_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS findings (
    finding_id TEXT PRIMARY KEY,
    spec_version INTEGER NOT NULL,
    code TEXT NOT NULL,
    severity TEXT NOT NULL,
    column_name TEXT,
    detail_json TEXT NOT NULL,
    human_message TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS human_requests (
    request_id TEXT PRIMARY KEY,
    created_event_id TEXT NOT NULL,
    questions_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open','answered')),
    answers_json TEXT,
    answered_utc TEXT
);
CREATE TABLE IF NOT EXISTS memory (
    role TEXT PRIMARY KEY,
    memory_json TEXT NOT NULL
);
"""

# Schema v2 (Phase 4): additive only, so Phase 3 databases open unchanged and are migrated
# in place by CREATE TABLE IF NOT EXISTS. ``PRAGMA user_version`` records the version.
SCHEMA_V2 = """
CREATE TABLE IF NOT EXISTS decision_attempts (
    attempt_id TEXT PRIMARY KEY,
    role TEXT NOT NULL,
    turn_message_id TEXT,
    attempt_no INTEGER NOT NULL,
    policy TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('reserved','finished','interrupted')),
    outcome TEXT,
    failure_category TEXT,
    feedback TEXT,
    reserved_utc TEXT NOT NULL,
    finished_utc TEXT,
    inference_json TEXT,
    prompt_tokens INTEGER,
    output_tokens INTEGER,
    latency_ms REAL,
    action TEXT,
    evidence_json TEXT,
    decision_event_id TEXT,
    response_text TEXT
);
"""
# Schema v3 (Phase 5): run ownership token (process identity) and finalization records.
# Holdout metrics live only in the finalization table, never in events, so no agent view
# (views.py reads messages and tool results) can ever include them.
SCHEMA_V3 = """
CREATE TABLE IF NOT EXISTS finalization (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    status TEXT NOT NULL CHECK (status IN
        ('in_progress','selection_locked','evaluated','finalized','failed')),
    owner_token TEXT,
    started_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL,
    finished_utc TEXT,
    selection_json TEXT,
    selection_sha256 TEXT,
    selection_locked_utc TEXT,
    metrics_json TEXT,
    dev_prediction_sha256 TEXT,
    manifest_json TEXT,
    manifest_sha256 TEXT,
    model_sha256 TEXT,
    fits INTEGER NOT NULL DEFAULT 0,
    holdout_evaluations_started INTEGER NOT NULL DEFAULT 0,
    holdout_evaluations_completed INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    failed_stage TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS finalization_log (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    step TEXT NOT NULL,
    detail_json TEXT NOT NULL
);
"""
# Schema v4 (Phase 6): holdout predictions of the finalized model (predicted labels and
# positive-class scores in holdout row order, no labels). Used only after finalization, by
# the vault's paired comparison of two finalized runs on the same split (benchmark).
SCHEMA_V4 = """
CREATE TABLE IF NOT EXISTS holdout_predictions (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    created_utc TEXT NOT NULL,
    split_id TEXT NOT NULL,
    predictions_json TEXT NOT NULL,
    sha256 TEXT NOT NULL
);
"""
SCHEMA_VERSION = 4

PREFIX_TABLE = {
    "E": ("events", "event_id"),
    "T": ("trials", "trial_id"),
    "P": ("proposals", "proposal_id"),
    "F": ("findings", "finding_id"),
    "H": ("human_requests", "request_id"),
    "A": ("decision_attempts", "attempt_id"),
}
EVIDENCE_PREFIXES = ("E", "T", "P", "F", "H")  # decision attempts are bookkeeping, not evidence


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


class RunStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.conn = sqlite3.connect(self.path, isolation_level=None, timeout=10)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        # WAL lets `run status` read while the engine writes; writes stay short.
        self.conn.execute("PRAGMA journal_mode = WAL")
        self._depth = 0
        if self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='run'"
        ).fetchone():
            self._migrate()

    def _migrate(self) -> None:
        version = self.conn.execute("PRAGMA user_version").fetchone()[0]
        if version >= SCHEMA_VERSION:
            return
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            if self.conn.execute("PRAGMA user_version").fetchone()[0] < SCHEMA_VERSION:
                for stmt in (SCHEMA_V2 + SCHEMA_V3 + SCHEMA_V4).split(";"):
                    if stmt.strip():
                        self.conn.execute(stmt)
                cols = {r[1] for r in self.conn.execute("PRAGMA table_info(run)")}
                if "owner_token" not in cols:
                    self.conn.execute("ALTER TABLE run ADD COLUMN owner_token TEXT")
                self.conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self.conn.execute("COMMIT")
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise

    @classmethod
    def create(cls, path: Path) -> RunStore:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"run database already exists: {path}")
        store = cls(path)
        store.conn.executescript(SCHEMA)
        store._migrate()
        return store

    def close(self) -> None:
        self.conn.close()

    # -------------------------------------------------------------- transactions
    @contextmanager
    def tx(self):
        """Atomic unit of work. Nested use joins the outer transaction."""
        if self._depth == 0:
            self.conn.execute("BEGIN IMMEDIATE")
        self._depth += 1
        try:
            yield self
        except BaseException:
            self._depth -= 1
            if self._depth == 0:
                self.conn.execute("ROLLBACK")
            raise
        else:
            self._depth -= 1
            if self._depth == 0:
                self.conn.execute("COMMIT")

    def _x(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        return self.conn.execute(sql, params)

    # -------------------------------------------------------------- run row
    def init_run(self, state: RunState, data_path, dataset_sha, config_json, config_sha, versions):
        now = utc_now()
        self._x(
            "INSERT INTO run (run_id, created_utc, updated_utc, state_json, data_path, "
            "dataset_sha256, config_json, config_sha256, versions_json) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                state.run_id,
                now,
                now,
                state.model_dump_json(),
                str(data_path),
                dataset_sha,
                config_json,
                config_sha,
                dumps(versions),
            ),
        )

    def run_row(self) -> sqlite3.Row:
        return self._x("SELECT * FROM run").fetchone()

    def load_state(self) -> RunState:
        return RunState.model_validate_json(self.run_row()["state_json"])

    def save_state(self, state: RunState) -> None:
        self._x(
            "UPDATE run SET state_json = ?, updated_utc = ?", (state.model_dump_json(), utc_now())
        )

    def set_flag(self, name: str, value: bool) -> None:
        if name not in ("pause_requested", "cancel_requested"):
            raise ValueError(name)
        self._x(f"UPDATE run SET {name} = ?", (int(value),))

    def flags(self) -> dict[str, bool]:
        row = self.run_row()
        return {"pause": bool(row["pause_requested"]), "cancel": bool(row["cancel_requested"])}

    def set_owner(self, pid: int | None) -> None:
        token = token_for(pid) if pid else None
        self._x("UPDATE run SET owner_pid = ?, owner_token = ?", (pid, token))

    def claim_owner(self) -> bool:
        """Atomically become the run's single executing owner. False if another live
        process (identified by pid and start time, not just pid) already owns it."""
        mine = token_for()
        with self.tx():
            row = self.run_row()
            current = row["owner_token"]
            if current and current != mine and token_alive(current):
                return False
            self._x("UPDATE run SET owner_pid = ?, owner_token = ?", (os.getpid(), mine))
        return True

    def release_owner(self) -> None:
        self._x(
            "UPDATE run SET owner_pid = NULL, owner_token = NULL WHERE owner_token = ?",
            (token_for(),),
        )

    def owner_alive(self) -> bool:
        """True if *another* live process owns the run (this process never counts)."""
        row = self.run_row()
        token = row["owner_token"]  # column guaranteed by the v3 migration
        pid = row["owner_pid"]
        if not pid or pid == os.getpid():
            return False
        if token:
            return token_alive(token)
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True

    def owner_token(self) -> str | None:
        row = self.run_row()
        return row["owner_token"]

    # -------------------------------------------------------------- ids
    def next_id(self, prefix: str) -> str:
        table, _col = PREFIX_TABLE[prefix]
        n = self._x(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        width = 4 if prefix in ("E", "A") else 2
        return f"{prefix}{n + 1:0{width}d}"

    def evidence_exists(self, evidence_id: str) -> bool:
        if evidence_id[:1] not in EVIDENCE_PREFIXES:
            return False
        spec = PREFIX_TABLE[evidence_id[:1]]
        table, col = spec
        return (
            self._x(f"SELECT 1 FROM {table} WHERE {col} = ?", (evidence_id,)).fetchone() is not None
        )

    # -------------------------------------------------------------- events
    def add_event(
        self,
        kind: str,
        actor: str,
        summary: str,
        payload: dict | None = None,
        *,
        recipient: str | None = None,
        message_type: str | None = None,
        evidence: tuple[str, ...] = (),
        parent_id: str | None = None,
        budget: BudgetState | None = None,
    ) -> str:
        event_id = self.next_id("E")
        self._x(
            "INSERT INTO events (event_id, ts, kind, actor, recipient, message_type, summary, "
            "payload_json, evidence_json, parent_id, budget_json) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                event_id,
                utc_now(),
                kind,
                actor,
                recipient,
                message_type,
                summary[:500],
                dumps(payload or {}),
                dumps(list(evidence)),
                parent_id,
                budget.model_dump_json() if budget else "{}",
            ),
        )
        return event_id

    def events(self, kinds: tuple[str, ...] | None = None) -> list[dict]:
        rows = self._x("SELECT * FROM events ORDER BY seq").fetchall()
        out = []
        for r in rows:
            if kinds and r["kind"] not in kinds:
                continue
            d = dict(r)
            d["payload"] = json.loads(d.pop("payload_json"))
            d["evidence"] = json.loads(d.pop("evidence_json"))
            d["budget"] = json.loads(d.pop("budget_json"))
            out.append(d)
        return out

    def event(self, event_id: str) -> dict | None:
        for e in self.events():
            if e["event_id"] == event_id:
                return e
        return None

    # -------------------------------------------------------------- task specs
    def add_task_spec(self, version: int, spec_json: str, sha: str, reason: str, source=None):
        self._x(
            "INSERT INTO task_specs VALUES (?,?,?,?,?,?)",
            (version, spec_json, sha, utc_now(), reason, source),
        )

    def task_spec_row(self, version: int) -> sqlite3.Row:
        return self._x("SELECT * FROM task_specs WHERE version = ?", (version,)).fetchone()

    def task_spec_versions(self) -> list[sqlite3.Row]:
        return self._x("SELECT * FROM task_specs ORDER BY version").fetchall()

    # -------------------------------------------------------------- trials
    def reserve_trial(self, trial_key, spec, proposal_id, is_baseline, plan_id, event_id) -> str:
        trial_id = self.next_id("T")
        self._x(
            "INSERT INTO trials (trial_id, trial_key, spec_id, spec_json, proposal_id, is_baseline,"
            " feature_plan_id, status, reserved_event_id) VALUES (?,?,?,?,?,?,?,'reserved',?)",
            (
                trial_id,
                trial_key,
                spec.spec_id,
                spec.model_dump_json(),
                proposal_id,
                int(is_baseline),
                plan_id,
                event_id,
            ),
        )
        return trial_id

    def finish_trial(self, trial_id: str, status: str, result_json: str, event_id: str) -> None:
        self._x(
            "UPDATE trials SET status = ?, result_json = ?, finished_event_id = ? "
            "WHERE trial_id = ? AND status = 'reserved'",
            (status, result_json, event_id, trial_id),
        )

    def trials(self, plan_id: str | None = None, include_stale: bool = False) -> list[dict]:
        rows = self._x("SELECT * FROM trials ORDER BY trial_id").fetchall()
        out = []
        for r in rows:
            if plan_id is not None and r["feature_plan_id"] != plan_id:
                continue
            if r["stale"] and not include_stale:
                continue
            d = dict(r)
            d["result"] = json.loads(d["result_json"]) if d["result_json"] else None
            d["spec"] = json.loads(d["spec_json"])
            out.append(d)
        return out

    def trial(self, trial_id: str) -> dict | None:
        return next((t for t in self.trials(include_stale=True) if t["trial_id"] == trial_id), None)

    def completed_trial_for_key(self, trial_key: str) -> dict | None:
        r = self._x(
            "SELECT trial_id FROM trials WHERE trial_key = ? AND status = 'completed'", (trial_key,)
        ).fetchone()
        return self.trial(r["trial_id"]) if r else None

    def mark_stale(self, current_plan_id: str) -> list[str]:
        ids = [
            r["trial_id"]
            for r in self._x(
                "SELECT trial_id FROM trials WHERE feature_plan_id != ? AND stale = 0",
                (current_plan_id,),
            ).fetchall()
        ]
        self._x("UPDATE trials SET stale = 1 WHERE feature_plan_id != ?", (current_plan_id,))
        return ids

    def reserved_trials(self) -> list[dict]:
        return [t for t in self.trials(include_stale=True) if t["status"] == "reserved"]

    def mark_interrupted(self, trial_id: str, event_id: str) -> None:
        self._x(
            "UPDATE trials SET status = 'interrupted', finished_event_id = ? WHERE trial_id = ?",
            (event_id, trial_id),
        )

    # -------------------------------------------------------------- proposals
    def add_proposal(
        self, payload: dict, spec_id: str, plan_id: str, event_id: str, proposal_id: str
    ) -> str:
        pid = proposal_id
        revision_of = payload.get("revision_of")
        if revision_of and (parent := self.proposal(revision_of)):
            lineage, revision = parent["lineage_id"], parent["revision"] + 1
        else:
            lineage, revision = pid, 0
        self._x(
            "INSERT INTO proposals (proposal_id, lineage_id, revision, spec_id, payload_json, "
            "feature_plan_id, status, created_event_id) VALUES (?,?,?,?,?,?,'pending',?)",
            (pid, lineage, revision, spec_id, dumps(payload), plan_id, event_id),
        )
        return pid

    def proposal(self, proposal_id: str) -> dict | None:
        r = self._x("SELECT * FROM proposals WHERE proposal_id = ?", (proposal_id,)).fetchone()
        if r is None:
            return None
        d = dict(r)
        d["payload"] = json.loads(d.pop("payload_json"))
        d["review"] = json.loads(d["review_json"]) if d["review_json"] else None
        return d

    def proposals(self, plan_id: str | None = None) -> list[dict]:
        ids = [r[0] for r in self._x("SELECT proposal_id FROM proposals ORDER BY proposal_id")]
        props = [self.proposal(i) for i in ids]
        return [p for p in props if plan_id is None or p["feature_plan_id"] == plan_id]

    def set_proposal_status(self, proposal_id: str, status: str, review: dict | None = None):
        if review is None:
            self._x("UPDATE proposals SET status = ? WHERE proposal_id = ?", (status, proposal_id))
        else:
            self._x(
                "UPDATE proposals SET status = ?, review_json = ? WHERE proposal_id = ?",
                (status, dumps(review), proposal_id),
            )

    # -------------------------------------------------------------- findings
    def add_finding(self, spec_version, code, severity, column, detail, human_message) -> str:
        fid = self.next_id("F")
        self._x(
            "INSERT INTO findings VALUES (?,?,?,?,?,?,?)",
            (fid, spec_version, code, severity, column, dumps(detail), human_message),
        )
        return fid

    def findings(self, spec_version: int | None = None) -> list[dict]:
        rows = self._x("SELECT * FROM findings ORDER BY finding_id").fetchall()
        out = []
        for r in rows:
            if spec_version is not None and r["spec_version"] != spec_version:
                continue
            d = dict(r)
            d["detail"] = json.loads(d.pop("detail_json"))
            out.append(d)
        return out

    # -------------------------------------------------------------- human requests
    def add_human_request(self, questions: list[dict], event_id: str, request_id: str) -> str:
        rid = request_id
        self._x(
            "INSERT INTO human_requests (request_id, created_event_id, questions_json, status) "
            "VALUES (?,?,?,'open')",
            (rid, event_id, dumps(questions)),
        )
        return rid

    def human_requests(self, status: str | None = None) -> list[dict]:
        rows = self._x("SELECT * FROM human_requests ORDER BY request_id").fetchall()
        out = []
        for r in rows:
            if status and r["status"] != status:
                continue
            d = dict(r)
            d["questions"] = json.loads(d.pop("questions_json"))
            d["answers"] = json.loads(d["answers_json"]) if d["answers_json"] else None
            out.append(d)
        return out

    def answer_human_request(self, request_id: str, answers: dict) -> None:
        self._x(
            "UPDATE human_requests SET status = 'answered', answers_json = ?, answered_utc = ? "
            "WHERE request_id = ? AND status = 'open'",
            (dumps(answers), utc_now(), request_id),
        )

    # -------------------------------------------------------------- memory
    def memory(self, role: str) -> dict:
        r = self._x("SELECT memory_json FROM memory WHERE role = ?", (role,)).fetchone()
        return json.loads(r[0]) if r else {}

    def save_memory(self, role: str, memory: dict) -> None:
        self._x(
            "INSERT INTO memory VALUES (?, ?) ON CONFLICT(role) DO UPDATE SET memory_json = "
            "excluded.memory_json",
            (role, dumps(memory)),
        )

    # -------------------------------------------------------------- decision attempts
    def reserve_attempt(self, role: str, turn_message_id, attempt_no: int, policy: str) -> str:
        """Persist one policy call *before* it is made. Paired with ``decisions_used + 1``
        in the same transaction: this table is the authoritative decision accounting."""
        aid = self.next_id("A")
        self._x(
            "INSERT INTO decision_attempts (attempt_id, role, turn_message_id, attempt_no, policy,"
            " status, reserved_utc) VALUES (?,?,?,?,?,'reserved',?)",
            (aid, role, turn_message_id, attempt_no, policy, utc_now()),
        )
        return aid

    def finish_attempt(
        self,
        attempt_id: str,
        outcome: str,
        *,
        category: str | None = None,
        feedback: str | None = None,
        inference: dict | None = None,
        action: str | None = None,
        evidence: tuple[str, ...] = (),
        decision_event_id: str | None = None,
        response_text: str | None = None,
    ) -> None:
        # Raw model text is stored only in the response_text column, and only when the
        # caller passes it (record_responses); it never rides along inside inference_json.
        inf = {k: v for k, v in (inference or {}).items() if k != "response_text"}
        self._x(
            "UPDATE decision_attempts SET status='finished', outcome=?, failure_category=?, "
            "feedback=?, finished_utc=?, inference_json=?, prompt_tokens=?, output_tokens=?, "
            "latency_ms=?, action=?, evidence_json=?, decision_event_id=?, response_text=? "
            "WHERE attempt_id=? AND status='reserved'",
            (
                outcome,
                category,
                (feedback or "")[:500] or None,
                utc_now(),
                dumps(inf) if inf else None,
                inf.get("prompt_tokens"),
                inf.get("output_tokens"),
                inf.get("wall_ms"),
                action,
                dumps(list(evidence)),
                decision_event_id,
                response_text,
                attempt_id,
            ),
        )

    def interrupt_reserved_attempts(self) -> list[str]:
        ids = [
            r[0]
            for r in self._x(
                "SELECT attempt_id FROM decision_attempts WHERE status='reserved'"
            ).fetchall()
        ]
        self._x(
            "UPDATE decision_attempts SET status='interrupted', outcome='interrupted', "
            "finished_utc=? WHERE status='reserved'",
            (utc_now(),),
        )
        return ids

    def attempts(self) -> list[dict]:
        rows = self._x("SELECT * FROM decision_attempts ORDER BY attempt_id").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["inference"] = json.loads(d.pop("inference_json")) if d["inference_json"] else None
            d["evidence"] = json.loads(d.pop("evidence_json")) if d["evidence_json"] else []
            out.append(d)
        return out

    # -------------------------------------------------------------- finalization
    def finalization(self) -> dict | None:
        r = self._x("SELECT * FROM finalization WHERE id = 1").fetchone()
        if r is None:
            return None
        d = dict(r)
        for k in ("selection", "metrics", "manifest"):
            raw = d.pop(f"{k}_json")
            d[k] = json.loads(raw) if raw else None
        return d

    def create_finalization(self, owner_token: str) -> None:
        now = utc_now()
        self._x(
            "INSERT INTO finalization (id, status, owner_token, started_utc, updated_utc, "
            "attempts) VALUES (1, 'in_progress', ?, ?, ?, 1)",
            (owner_token, now, now),
        )

    def update_finalization(self, **fields) -> None:
        allowed = {
            "status",
            "owner_token",
            "finished_utc",
            "selection_json",
            "selection_sha256",
            "selection_locked_utc",
            "metrics_json",
            "dev_prediction_sha256",
            "manifest_json",
            "manifest_sha256",
            "model_sha256",
            "fits",
            "holdout_evaluations_started",
            "holdout_evaluations_completed",
            "attempts",
            "failed_stage",
            "error",
        }
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"unknown finalization fields {sorted(bad)}")
        cols = ", ".join(f"{k} = ?" for k in fields)
        self._x(
            f"UPDATE finalization SET {cols}, updated_utc = ? WHERE id = 1",
            (*fields.values(), utc_now()),
        )

    def log_finalization(self, step: str, detail: dict | None = None) -> None:
        self._x(
            "INSERT INTO finalization_log (ts, step, detail_json) VALUES (?,?,?)",
            (utc_now(), step, dumps(detail or {})),
        )

    def save_holdout_predictions(self, split_id: str, predictions: dict, sha: str) -> None:
        self._x(
            "INSERT OR REPLACE INTO holdout_predictions (id, created_utc, split_id, "
            "predictions_json, sha256) VALUES (1, ?, ?, ?, ?)",
            (utc_now(), split_id, dumps(predictions), sha),
        )

    def holdout_predictions(self) -> dict | None:
        r = self._x("SELECT * FROM holdout_predictions WHERE id = 1").fetchone()
        if r is None:
            return None
        return dict(r) | {"predictions": json.loads(r["predictions_json"])}

    def finalization_log(self) -> list[dict]:
        rows = self._x("SELECT * FROM finalization_log ORDER BY seq").fetchall()
        return [dict(r) | {"detail": json.loads(r["detail_json"])} for r in rows]
