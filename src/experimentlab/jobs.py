"""Background jobs for the dashboard: a small SQLite job table and one detached worker
process per job. No Redis, Celery or message broker; nothing listens on a network port.

A job is either ``run`` (drive a run's engine until it stops, pauses or needs a human:
``resume_run``, which also starts a freshly created run) or ``finalize``
(``finalize_run`` with an explicit confirmation from the dashboard).

Duplicate work is prevented by independent layers:

1. ``request_id`` is UNIQUE. The dashboard creates one id per click and keeps it in the
   session, so a Streamlit rerun of the same click maps to the same job.
2. Active-job slot. In one ``BEGIN IMMEDIATE`` transaction a submit checks that no queued
   or running job exists for the run and that fewer than ``dashboard.max_active_jobs``
   jobs are active, then inserts its job. Two concurrent submits serialise on the write
   lock; the second sees the first and is refused.
3. Run ownership. The engine claims the run with an owner token (process id + start time)
   and refuses to run while another live process owns it; finalization has its own owner
   token. A second worker that slipped through would stop there without doing any work.
4. Trial reservations (Phase 3): a completed trial is never trained again on resume.

Stale workers: a running job whose owner token is dead (killed, crashed, machine
restarted) is marked ``abandoned``; so is a queued job whose worker never started within
``dashboard.stale_queue_seconds``. Abandoning a job changes nothing in the run; the run
is continued with a new ``run`` job (the engine resumes from its checkpoint).

Each worker appends to ``runs/<run_id>/worker.log``; the dashboard shows the job's error
and the tail of that log.
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from experimentlab.config import AppConfig
from experimentlab.procs import token_alive, token_for

JOBS_DB = ".jobs.sqlite"
KINDS = ("run", "finalize")
ACTIVE = ("queued", "running")
LOG_NAME = "worker.log"

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL UNIQUE,
    run_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    options_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL,
    pid INTEGER,
    owner_token TEXT,
    created_utc TEXT NOT NULL,
    created_ts REAL NOT NULL,
    started_utc TEXT,
    finished_utc TEXT,
    result TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs (status);
"""

_CHILDREN: list[subprocess.Popen] = []  # reaped with poll() so no zombies accumulate


class JobConflict(RuntimeError):
    """A job cannot be submitted now (one is active, or the run is owned elsewhere)."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _db_path(config: AppConfig) -> Path:
    root = Path(config.runs_dir)
    root.mkdir(parents=True, exist_ok=True)
    return root / JOBS_DB


def _connect(config: AppConfig) -> sqlite3.Connection:
    conn = sqlite3.connect(_db_path(config), timeout=10.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=10000")
    conn.executescript(SCHEMA)
    return conn


@contextmanager
def _tx(conn: sqlite3.Connection):
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def _row(r: sqlite3.Row | None) -> dict | None:
    if r is None:
        return None
    d = dict(r)
    d["options"] = json.loads(d.pop("options_json") or "{}")
    return d


def _reap_children() -> None:
    for p in list(_CHILDREN):
        if p.poll() is not None:
            _CHILDREN.remove(p)


def _reap_stale(conn: sqlite3.Connection, config: AppConfig) -> list[str]:
    """Mark dead jobs abandoned (inside the caller's transaction)."""
    out = []
    now = time.time()
    for r in conn.execute("SELECT * FROM jobs WHERE status IN ('queued', 'running')"):
        if r["status"] == "running":
            dead = not r["owner_token"] or not token_alive(r["owner_token"])
            why = "worker process ended without recording a result"
        else:
            too_old = now - r["created_ts"] > config.dashboard.stale_queue_seconds
            pid_dead = r["pid"] is None or not _pid_alive(r["pid"])
            dead = too_old and pid_dead
            why = "worker never started"
        if dead:
            conn.execute(
                "UPDATE jobs SET status='abandoned', finished_utc=?, error=? WHERE job_id=?",
                (_now(), why, r["job_id"]),
            )
            out.append(r["job_id"])
    return out


def _pid_alive(pid: int) -> bool:
    token = token_for(pid)
    return token is not None and token_alive(token)


# ----------------------------------------------------------------------------- queries


def get_job(config: AppConfig, job_id: str) -> dict | None:
    _reap_children()
    conn = _connect(config)
    try:
        with _tx(conn):
            _reap_stale(conn, config)
        return _row(conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone())
    finally:
        conn.close()


def list_jobs(config: AppConfig, run_id: str | None = None, limit: int = 50) -> list[dict]:
    _reap_children()
    conn = _connect(config)
    try:
        with _tx(conn):
            _reap_stale(conn, config)
        q = "SELECT * FROM jobs"
        args: tuple = ()
        if run_id:
            q += " WHERE run_id=?"
            args = (run_id,)
        q += " ORDER BY created_ts DESC, job_id DESC LIMIT ?"
        return [_row(r) for r in conn.execute(q, (*args, limit))]
    finally:
        conn.close()


def active_jobs(config: AppConfig) -> list[dict]:
    return [j for j in list_jobs(config, limit=200) if j["status"] in ACTIVE]


def log_tail(config: AppConfig, run_id: str, lines: int = 40) -> str:
    from experimentlab.orchestration.service import run_dir

    path = run_dir(config, run_id) / LOG_NAME
    if not path.is_file():
        return ""
    with open(path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        fh.seek(max(0, fh.tell() - 64 * 1024))
        text = fh.read().decode("utf-8", errors="replace")
    return "\n".join(text.splitlines()[-lines:])


# ----------------------------------------------------------------------------- submit


def new_request_id() -> str:
    return secrets.token_hex(8)


def submit(
    config: AppConfig,
    kind: str,
    run_id: str,
    request_id: str,
    *,
    options: dict | None = None,
    spawn: bool = True,
) -> dict:
    """Queue one job and start its worker. Returns the job (``created`` False when the
    request id was already submitted). Raises JobConflict when the slot is taken."""
    from experimentlab.orchestration.service import RunError, open_store

    if kind not in KINDS:
        raise ValueError(f"unknown job kind {kind!r}")
    if not request_id or len(request_id) > 64:
        raise ValueError("request_id must be 1-64 characters")
    store = open_store(config, run_id)  # validates the id; the run must exist
    try:
        conn = _connect(config)
        try:
            with _tx(conn):
                prior = conn.execute(
                    "SELECT * FROM jobs WHERE request_id=?", (request_id,)
                ).fetchone()
                if prior is not None:
                    return _row(prior) | {"created": False}
                _reap_stale(conn, config)
                active = conn.execute(
                    "SELECT job_id, run_id, kind, status FROM jobs "
                    "WHERE status IN ('queued', 'running') ORDER BY created_ts"
                ).fetchall()
                same = [a for a in active if a["run_id"] == run_id]
                if same:
                    a = same[0]
                    raise JobConflict(
                        f"a {a['kind']} job ({a['job_id']}) is already {a['status']} for this run"
                    )
                if len(active) >= config.dashboard.max_active_jobs:
                    a = active[0]
                    raise JobConflict(
                        f"{len(active)} job(s) already active (limit "
                        f"{config.dashboard.max_active_jobs}): {a['kind']} of run {a['run_id']}"
                    )
                if store.owner_alive():
                    raise JobConflict(
                        "the run is being executed by another process (for example the CLI)"
                    )
                job_id = f"J{int(time.time() * 1000):x}{secrets.token_hex(2)}"
                conn.execute(
                    "INSERT INTO jobs (job_id, request_id, run_id, kind, options_json, status, "
                    "created_utc, created_ts) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?)",
                    (
                        job_id,
                        request_id,
                        run_id,
                        kind,
                        json.dumps(options or {}, sort_keys=True),
                        _now(),
                        time.time(),
                    ),
                )
            if spawn:
                try:
                    pid = _spawn(config, job_id, run_id)
                except OSError as exc:
                    with _tx(conn):
                        conn.execute(
                            "UPDATE jobs SET status='failed', finished_utc=?, error=? "
                            "WHERE job_id=?",
                            (_now(), f"could not start the worker: {exc}", job_id),
                        )
                    raise RunError(f"could not start the worker: {exc}") from None
                with _tx(conn):
                    conn.execute(
                        "UPDATE jobs SET pid=? WHERE job_id=? AND pid IS NULL", (pid, job_id)
                    )
            job = conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            return _row(job) | {"created": True}
        finally:
            conn.close()
    finally:
        store.close()


def _spawn(config: AppConfig, job_id: str, run_id: str) -> int:
    from experimentlab.orchestration.service import run_dir

    _reap_children()
    log_path = run_dir(config, run_id) / LOG_NAME
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    with open(log_path, "ab") as log:
        log.write(f"\n=== {_now()} job {job_id} starting ===\n".encode())
        log.flush()
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "experimentlab",
                "worker",
                job_id,
                "--runs-dir",
                str(Path(config.runs_dir).resolve()),
            ],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # survives a dashboard restart; not killed by Ctrl+C
            close_fds=True,
            env=env,
        )
    _CHILDREN.append(proc)
    return proc.pid


def cancel_queued(config: AppConfig, job_id: str) -> bool:
    """Withdraw a job that has not started. Running jobs are stopped through the run
    (pause or cancel), never by killing the process."""
    conn = _connect(config)
    try:
        with _tx(conn):
            cur = conn.execute(
                "UPDATE jobs SET status='cancelled', finished_utc=? "
                "WHERE job_id=? AND status='queued'",
                (_now(), job_id),
            )
        return cur.rowcount == 1
    finally:
        conn.close()


# ----------------------------------------------------------------------------- worker


def run_job(config: AppConfig, job_id: str) -> int:
    """Worker entry point (``experimentlab worker JOB``). Returns a process exit code."""
    conn = _connect(config)
    try:
        with _tx(conn):
            job = _row(conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone())
            if job is None:
                print(f"worker: no job {job_id}", flush=True)
                return 2
            if job["status"] != "queued":
                print(f"worker: job {job_id} is {job['status']}; nothing to do", flush=True)
                return 0
            conn.execute(
                "UPDATE jobs SET status='running', owner_token=?, pid=?, started_utc=? "
                "WHERE job_id=?",
                (token_for(), os.getpid(), _now(), job_id),
            )
        print(f"worker {os.getpid()}: {job['kind']} {job['run_id']}", flush=True)
        try:
            result = _execute(config, job)
        except Exception as exc:  # recorded for the dashboard; the traceback goes to the log
            traceback.print_exc()
            with _tx(conn):
                conn.execute(
                    "UPDATE jobs SET status='failed', finished_utc=?, error=?, owner_token=NULL "
                    "WHERE job_id=?",
                    (_now(), (str(exc) or type(exc).__name__)[:500], job_id),
                )
            print(f"worker: job {job_id} failed: {exc}", flush=True)
            return 1
        with _tx(conn):
            conn.execute(
                "UPDATE jobs SET status='succeeded', finished_utc=?, result=?, owner_token=NULL "
                "WHERE job_id=?",
                (_now(), result[:500], job_id),
            )
        print(f"worker: job {job_id} done: {result}", flush=True)
        return 0
    finally:
        conn.close()


def _execute(config: AppConfig, job: dict) -> str:
    from experimentlab.finalization.service import finalize_run
    from experimentlab.orchestration.service import resume_run

    if job["kind"] == "run":
        state = resume_run(config, job["run_id"])
        reason = f" ({state.termination_reason})" if state.termination_reason else ""
        return f"run {state.status}{reason}"
    out = finalize_run(
        config,
        job["run_id"],
        confirm=True,  # the dashboard asked the user before submitting this job
        recover=bool(job["options"].get("recover")),
    )
    return f"finalization {out['status']}"
