"""Benchmark execution: plan, freeze, run cells, resume, lock selections, batch finalize.

Folder ``<root>/<benchmark_id>/``::

    bench.sqlite               matrix, cell status, checkpoints, log (this module)
    benchmark_protocol.json    frozen components + fingerprint (written by plan)
    benchmark_config.json      the validated benchmark config
    data/                      materialised task CSVs and task specs
    runs/<cell_id>/            one ordinary ExperimentLab run per cell (own SQLite)
    cells/<cell_id>.json       the child process's development record for the cell
    results/                   artifacts written by ``report``

Cell lifecycle::

    planned -> running -> developed      (run terminal, CV selection locked, no holdout)
                       \\-> failed        (no selection possible, needs a human, crash ...)
                       \\-> interrupted   (process ended without a record) -> running ...
    developed -> finalized | finalize_failed      (batch finalization only)

Isolation: every cell is a separate run with its own database and a separate operating
system process, so nothing (memory, caches, trial results, timings) carries from one cell
or strategy to another. Cells run sequentially. A completed cell is never rerun; an
interrupted cell resumes its own run from the engine checkpoint (its sessions are counted).
Holdout scores exist only after ``finalize``, which refuses until every cell is closed and
every selection is locked.
"""

from __future__ import annotations

import json
import os
import resource
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from experimentlab.benchmark import datasets as bds
from experimentlab.benchmark.protocol import (
    LLM_STRATEGIES,
    BenchmarkConfig,
    cell_config,
    components,
    fingerprint,
    load_benchmark_config,
)
from experimentlab.hashing import canonical_json, sha256_text

DB = "bench.sqlite"
OPEN = ("planned", "interrupted")
CLOSED = ("developed", "failed")
STRATEGY_RUN = {  # benchmark strategy -> (engine strategy, needs a search seed)
    "random_search": "random_search",
    "scripted_multi_agent": "multi_agent",
    "llm_single_agent": "single_agent",
    "llm_multi_agent": "multi_agent",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cells (
    cell_id TEXT PRIMARY KEY,
    position INTEGER NOT NULL UNIQUE,
    task_id TEXT NOT NULL,
    seed INTEGER NOT NULL,
    strategy TEXT NOT NULL,
    run_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('planned','running','developed','failed',
        'interrupted','finalized','finalize_failed')),
    sessions INTEGER NOT NULL DEFAULT 0,
    wall_seconds REAL NOT NULL DEFAULT 0,
    started_utc TEXT,
    finished_utc TEXT,
    error TEXT,
    record_json TEXT,
    holdout_json TEXT,
    UNIQUE (task_id, seed, strategy)
);
CREATE TABLE IF NOT EXISTS log (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    cell_id TEXT,
    kind TEXT NOT NULL,
    detail_json TEXT NOT NULL
);
"""


class BenchmarkError(RuntimeError):
    """A benchmark operation was refused; the message says why and what to do."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def _db(bench_dir: Path):
    con = sqlite3.connect(Path(bench_dir) / DB, isolation_level=None, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode = WAL")
    try:
        yield con
    finally:
        con.close()


def _log(con, kind: str, cell_id: str | None = None, **detail) -> None:
    con.execute(
        "INSERT INTO log (ts, cell_id, kind, detail_json) VALUES (?,?,?,?)",
        (_now(), cell_id, kind, json.dumps(detail, sort_keys=True, default=str)),
    )


def _meta(con, key: str) -> str | None:
    r = con.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return r["value"] if r else None


def bench_dir_for(cfg: BenchmarkConfig, root: Path) -> Path:
    return Path(root) / cfg.benchmark_id


def load_frozen_config(bench_dir: Path) -> BenchmarkConfig:
    return BenchmarkConfig.model_validate_json(
        (Path(bench_dir) / "benchmark_config.json").read_text(encoding="utf-8")
    )


def cell_order(cfg: BenchmarkConfig) -> list[tuple[str, int, str]]:
    """Task-major, seed-minor blocks; strategy order inside each block is a seeded
    permutation (recorded) so no strategy always runs first or right after the model warmed
    up for another."""
    rng = np.random.default_rng(cfg.order_seed)
    out = []
    for task in cfg.tasks:
        for seed in cfg.seeds:
            perm = rng.permutation(len(cfg.strategies))
            out += [(task, seed, cfg.strategies[i]) for i in perm]
    return out


def cell_id(task: str, seed: int, strategy: str) -> str:
    return f"{task}__s{seed}__{strategy}"


# ============================================================================ plan / freeze


def _materialise(cfg: BenchmarkConfig, bench_dir: Path, source_dir: Path) -> dict[str, dict]:
    return {t: bds.materialize(t, bench_dir / "data", source_dir) for t in cfg.tasks}


def plan(
    config_path: Path | str,
    root: Path | str,
    *,
    source_dir: Path | str = "data/benchmark",
    repo_root: Path | str = ".",
) -> dict:
    """Create (or re-check) the benchmark folder and freeze its protocol fingerprint."""
    cfg = load_benchmark_config(config_path)
    bench = bench_dir_for(cfg, Path(root))
    bench.mkdir(parents=True, exist_ok=True)
    data = _materialise(cfg, bench, Path(source_dir))
    comp = components(cfg, data, Path(repo_root))
    fp = fingerprint(comp)
    with _db(bench) as con:
        con.executescript(SCHEMA)
        frozen = _meta(con, "fingerprint")
        if frozen is not None and frozen != fp:
            raise BenchmarkError(
                f"benchmark {cfg.benchmark_id} was frozen with fingerprint {frozen[:12]}; the "
                f"protocol now hashes to {fp[:12]}. Something that can change results changed "
                "(see benchmark_protocol.json). Version the protocol and plan a new benchmark "
                "id instead of reusing this one."
            )
        if frozen is None:
            con.execute("BEGIN IMMEDIATE")
            con.execute("INSERT INTO meta VALUES ('fingerprint', ?)", (fp,))
            con.execute("INSERT INTO meta VALUES ('frozen_utc', ?)", (_now(),))
            con.execute("INSERT INTO meta VALUES ('kind', ?)", (cfg.kind,))
            for pos, (task, seed, strategy) in enumerate(cell_order(cfg)):
                cid = cell_id(task, seed, strategy)
                con.execute(
                    "INSERT INTO cells (cell_id, position, task_id, seed, strategy, run_id, "
                    "status) VALUES (?,?,?,?,?,?, 'planned')",
                    (cid, pos, task, seed, strategy, cid),
                )
            _log(
                con,
                "planned",
                fingerprint=fp,
                cells=len(cfg.tasks) * len(cfg.seeds) * len(cfg.strategies),
            )
            con.execute("COMMIT")
    (bench / "benchmark_config.json").write_text(
        json.dumps(cfg.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
    )
    (bench / "benchmark_protocol.json").write_text(
        json.dumps({"fingerprint": fp, "components": comp}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {"bench_dir": str(bench), "fingerprint": fp, "datasets": data, "cells": status(bench)}


def verify_frozen(
    bench_dir: Path, *, source_dir: Path | str = "data/benchmark", repo_root: Path | str = "."
) -> str:
    """Recompute the fingerprint; refuse if anything that can change a result changed."""
    bench_dir = Path(bench_dir)
    if not (bench_dir / DB).exists():
        raise BenchmarkError(f"no benchmark at {bench_dir}; run `benchmark plan` first")
    cfg = load_frozen_config(bench_dir)
    data = _materialise(cfg, bench_dir, Path(source_dir))
    fp = fingerprint(components(cfg, data, Path(repo_root)))
    with _db(bench_dir) as con:
        frozen = _meta(con, "fingerprint")
    if fp != frozen:
        raise BenchmarkError(
            f"protocol fingerprint changed since the freeze ({frozen[:12]} -> {fp[:12]}): "
            "code, prompts, rules, budgets, data or the protocol document differ. Results of "
            "this benchmark cannot be continued under a changed protocol; document the change, "
            "version the protocol and plan a new benchmark id."
        )
    return fp


def status(bench_dir: Path) -> dict:
    with _db(bench_dir) as con:
        rows = [dict(r) for r in con.execute("SELECT * FROM cells ORDER BY position")]
        fp = _meta(con, "fingerprint")
        kind = _meta(con, "kind")
        sel = _meta(con, "selections_locked_sha256")
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return {
        "fingerprint": fp,
        "kind": kind,
        "cells": len(rows),
        "counts": counts,
        "selections_manifest_sha256": sel,
        "rows": [
            {
                k: r[k]
                for k in ("position", "cell_id", "status", "sessions", "wall_seconds", "error")
            }
            for r in rows
        ],
    }


# ============================================================================ run


def run(
    bench_dir: Path | str,
    *,
    max_cells: int | None = None,
    allow_full: bool = False,
    source_dir: Path | str = "data/benchmark",
    repo_root: Path | str = ".",
    timeout_margin: float = 900.0,
    echo=print,
) -> dict:
    """Execute open cells in order, one child process each. Resumable at any point."""
    bench_dir = Path(bench_dir)
    verify_frozen(bench_dir, source_dir=source_dir, repo_root=repo_root)
    cfg = load_frozen_config(bench_dir)
    if cfg.kind != "pilot" and not allow_full:
        raise BenchmarkError(
            f"this is a {cfg.kind.upper()} benchmark on the final tasks: it runs only with "
            "explicit approval (`benchmark run --confirm-full`)"
        )
    with _db(bench_dir) as con:
        for r in con.execute("SELECT cell_id FROM cells WHERE status = 'running'").fetchall():
            con.execute(
                "UPDATE cells SET status = 'interrupted' WHERE cell_id = ?", (r["cell_id"],)
            )
            _log(
                con,
                "interrupted",
                r["cell_id"],
                reason="found running at start: the previous "
                "benchmark process ended without recording this cell",
            )
        todo = [
            dict(r)
            for r in con.execute(
                "SELECT * FROM cells WHERE status IN ('planned','interrupted') ORDER BY position"
            )
        ]
    done = 0
    for cell in todo[: max_cells if max_cells is not None else len(todo)]:
        _run_cell_process(bench_dir, cell, cfg, timeout_margin, source_dir, echo)
        done += 1
    return status(bench_dir) | {"executed_now": done}


def _run_cell_process(bench_dir, cell, cfg, timeout_margin, source_dir, echo) -> None:
    cid = cell["cell_id"]
    with _db(bench_dir) as con:
        con.execute(
            "UPDATE cells SET status='running', sessions=sessions+1, started_utc=COALESCE("
            "started_utc, ?) WHERE cell_id=?",
            (_now(), cid),
        )
        _log(con, "started", cid, session=cell["sessions"] + 1)
    echo(f"[{cell['position'] + 1}] {cid} ...")
    out = Path(bench_dir) / "cells" / f"{cid}.json"
    out.unlink(missing_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "experimentlab",
        "benchmark",
        "_cell",
        str(bench_dir),
        cid,
        "--source-dir",
        str(source_dir),
    ]
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, start_new_session=True
    )
    try:
        _, err = proc.communicate(timeout=cfg.budget.wall_time_seconds + timeout_margin)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        err = "cell process exceeded wall time + margin and was killed"
    except BaseException:  # Ctrl-C: stop the child, leave the cell resumable
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        with _db(bench_dir) as con:
            con.execute(
                "UPDATE cells SET status='interrupted', wall_seconds=wall_seconds+? "
                "WHERE cell_id=?",
                (round(time.monotonic() - t0, 3), cid),
            )
            _log(con, "interrupted", cid, reason="benchmark process interrupted")
        raise
    wall = round(time.monotonic() - t0, 3)
    record = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
    with _db(bench_dir) as con:
        if record is None:
            con.execute(
                "UPDATE cells SET status='interrupted', wall_seconds=wall_seconds+?, error=? "
                "WHERE cell_id=?",
                (wall, (err or f"exit code {proc.returncode}")[-500:], cid),
            )
            _log(con, "no_record", cid, returncode=proc.returncode, stderr=(err or "")[-2000:])
            echo(f"    no record (exit {proc.returncode}); cell left resumable")
            return
        if record.get("resumable"):
            con.execute(
                "UPDATE cells SET status='interrupted', wall_seconds=wall_seconds+?, error=? "
                "WHERE cell_id=?",
                (wall, record.get("error"), cid),
            )
            _log(con, "interrupted", cid, reason=record.get("error"))
            echo(f"    left resumable: {record.get('error')}")
            return
        new = "developed" if record["selection"].get("selection_locked") else "failed"
        con.execute(
            "UPDATE cells SET status=?, wall_seconds=wall_seconds+?, finished_utc=?, error=?, "
            "record_json=? WHERE cell_id=?",
            (new, wall, _now(), record.get("error"), json.dumps(record, sort_keys=True), cid),
        )
        _log(
            con, new, cid, wall_seconds=wall, reason=record["development"].get("termination_reason")
        )
    d = record["development"]
    echo(
        f"    {new}: {d.get('run_status')} {d.get('termination_reason')} "
        f"cv={record['selection'].get('cv_macro_f1')} wall={wall:.0f}s"
    )


# ============================================================================ one cell


def execute_cell(
    bench_dir: Path | str, cid: str, *, source_dir: Path | str = "data/benchmark", policies=None
) -> dict:
    """Develop one cell (child process): start or resume its run, then lock the CV
    selection. Writes ``cells/<cell_id>.json``. Never touches the holdout."""
    from experimentlab.benchmark.records import development_record, selection_record
    from experimentlab.finalization.service import lock_selection
    from experimentlab.orchestration.service import (
        RunError,
        open_store,
        resume_run,
        run_dir,
        start_strategy_run,
    )
    from experimentlab.orchestration.state import TERMINAL, RunStatus

    bench_dir = Path(bench_dir)
    cfg = load_frozen_config(bench_dir)
    with _db(bench_dir) as con:
        cell = dict(con.execute("SELECT * FROM cells WHERE cell_id=?", (cid,)).fetchone())
    app = cell_config(cfg, cell["strategy"], cell["seed"], bench_dir / "runs")
    data = bds.materialize(cell["task_id"], bench_dir / "data", Path(source_dir))
    t0 = time.monotonic()
    error = None
    llm = cell["strategy"] in LLM_STRATEGIES
    warmup = _warmup(app, cfg) if llm else None
    resumable = False  # True: leave the cell open (interrupted) instead of failing it
    if warmup and warmup.get("error"):
        error = f"model unavailable: {warmup['error']}"
        resumable = True
    exists = (run_dir(app, cell["run_id"]) / "state.sqlite").exists()
    if error is None:
        try:
            if not exists:
                start_strategy_run(
                    STRATEGY_RUN[cell["strategy"]],
                    data["csv"],
                    data["task_spec"],
                    app,
                    run_id=cell["run_id"],
                    policies=policies,
                    search_seed=cell["seed"] if cell["strategy"] == "random_search" else None,
                )
            else:
                state = open_store(app, cell["run_id"]).load_state()
                if RunStatus(state.status) not in TERMINAL and state.status != "WAITING_FOR_HUMAN":
                    resume_run(app, cell["run_id"], policies=policies)
        except RunError as exc:
            error = str(exc)
    store = (
        open_store(app, cell["run_id"])
        if (run_dir(app, cell["run_id"]) / "state.sqlite").exists()
        else None
    )
    selection: dict = {"selection_locked": False}
    development: dict = {}
    if store is not None:
        state = store.load_state()
        if state.status == "WAITING_FOR_HUMAN":
            error = "the run asked a human question; benchmark cells have no human channel"
        elif state.status == "PAUSED":
            error = f"run paused: {state.pause_reason}"
            resumable = True
        elif RunStatus(state.status) in TERMINAL:
            try:
                lock_selection(app, cell["run_id"])
            except RunError as exc:
                error = str(exc)
        development = development_record(store)
        development["cv_trajectory"] = cv_trajectory(store)
        selection = selection_record(store)
    if llm and cfg.model.digest and development.get("model_digest") not in (None, cfg.model.digest):
        error = (
            f"model digest {development.get('model_digest')} differs from the frozen "
            f"protocol digest {cfg.model.digest}"
        )
        selection["selection_locked"] = False
    record = {
        "cell_id": cid,
        "task_id": cell["task_id"],
        "seed": cell["seed"],
        "strategy": cell["strategy"],
        "run_id": cell["run_id"],
        "session": cell["sessions"],
        "process_seconds": round(time.monotonic() - t0, 3),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "warmup": warmup,
        "ollama_loaded": _ollama_ps(app) if llm else None,
        "development": development,
        "selection": selection,
        "error": error,
        "resumable": resumable and not selection.get("selection_locked"),
    }
    out = bench_dir / "cells" / f"{cid}.json"
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True, default=str), encoding="utf-8")
    tmp.replace(out)
    return record


def cv_trajectory(store) -> list[float | None]:
    """Best mean CV macro F1 so far after the baselines and after each candidate attempt
    (failed or interrupted attempts repeat the previous best)."""
    trials = sorted(store.trials(include_stale=True), key=lambda t: int(t["trial_id"][1:]))
    base = [t for t in trials if t["is_baseline"] and t["status"] == "completed"]
    best = max(((t["result"] or {}).get("mean_macro_f1") or 0.0 for t in base), default=None)
    out = [best]
    for t in trials:
        if t["is_baseline"] or t["status"] == "reserved":
            continue
        score = (t["result"] or {}).get("mean_macro_f1") if t["status"] == "completed" else None
        if score is not None:
            best = score if best is None else max(best, score)
        out.append(best)
    return [None if v is None else round(v, 6) for v in out]


def _warmup(app, cfg: BenchmarkConfig) -> dict:
    """One untimed-for-the-budget call so every LLM cell starts with the model loaded. Its
    duration is recorded separately and never counted as a decision or token."""
    from experimentlab.llm.client import OllamaError
    from experimentlab.llm.provider import OllamaProvider

    if not cfg.model.warmup:
        return {"skipped": True}
    t0 = time.monotonic()
    try:
        prov = OllamaProvider(app.ollama)
        info = prov.preflight()
        res = prov.chat(
            [
                {"role": "system", "content": 'Reply with the JSON object {"ok": true}.'},
                {"role": "user", "content": "ok?"},
            ],
            {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
        )
        return {
            "seconds": round(time.monotonic() - t0, 3),
            "load_ms": res.load_ms,
            "digest": info.get("digest"),
            "ollama_version": info.get("ollama_version"),
        }
    except OllamaError as exc:
        return {"seconds": round(time.monotonic() - t0, 3), "error": f"{exc.category}: {exc}"}


def _ollama_ps(app) -> list[dict] | None:
    from experimentlab.llm.client import OllamaClient, OllamaError

    try:
        ps = OllamaClient(app.ollama.base_url, connect_timeout=5, read_timeout=10).ps()
    except OllamaError:
        return None
    return [
        {"model": m.get("name"), "size_bytes": m.get("size"), "size_vram_bytes": m.get("size_vram")}
        for m in ps
    ]


# ============================================================================ finalize


def finalize(
    bench_dir: Path | str,
    *,
    source_dir: Path | str = "data/benchmark",
    repo_root: Path | str = ".",
    echo=print,
) -> dict:
    """Batch finalization. Refuses unless every cell is closed (developed or failed) and
    every developed cell has a locked selection. The selection manifest (hash of all locked
    selections) is committed first; only then is any holdout scored."""
    from experimentlab.benchmark.records import holdout_record
    from experimentlab.finalization.service import finalize_run
    from experimentlab.orchestration.service import RunError, open_store

    bench_dir = Path(bench_dir)
    verify_frozen(bench_dir, source_dir=source_dir, repo_root=repo_root)
    cfg = load_frozen_config(bench_dir)
    with _db(bench_dir) as con:
        rows = [dict(r) for r in con.execute("SELECT * FROM cells ORDER BY position")]
        open_cells = [
            r["cell_id"]
            for r in rows
            if r["status"] not in (*CLOSED, "finalized", "finalize_failed")
        ]
        if open_cells:
            raise BenchmarkError(
                f"{len(open_cells)} cell(s) are not closed ({', '.join(open_cells[:5])}...); "
                "holdout scores are revealed only after every selection is locked"
            )
        manifest = {}
        for r in rows:
            if r["status"] in ("developed", "finalized", "finalize_failed"):
                rec = json.loads(r["record_json"])
                manifest[r["cell_id"]] = rec["selection"]["selection_sha256"]
            else:
                manifest[r["cell_id"]] = None
        sha = sha256_text(canonical_json(manifest))
        prior = _meta(con, "selections_locked_sha256")
        if prior is not None and prior != sha:
            raise BenchmarkError("the selection manifest changed after it was committed")
        if prior is None:
            con.execute("INSERT INTO meta VALUES ('selections_locked_sha256', ?)", (sha,))
            con.execute("INSERT INTO meta VALUES ('selections_locked_utc', ?)", (_now(),))
            _log(
                con,
                "selections_locked",
                n=sum(v is not None for v in manifest.values()),
                sha256=sha,
            )
    (bench_dir / "selection_manifest.json").write_text(
        json.dumps({"sha256": sha, "selections": manifest}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    done = failed = 0
    for r in rows:
        if r["status"] != "developed":
            continue
        app = cell_config(cfg, r["strategy"], r["seed"], bench_dir / "runs")
        try:
            finalize_run(app, r["run_id"], confirm=True)
            hold = holdout_record(open_store(app, r["run_id"]))
            new, err = "finalized", None
            done += 1
        except RunError as exc:
            hold, new, err = {"finalized": False}, "finalize_failed", str(exc)[:500]
            failed += 1
        with _db(bench_dir) as con:
            con.execute(
                "UPDATE cells SET status=?, holdout_json=?, error=COALESCE(?, error) "
                "WHERE cell_id=?",
                (new, json.dumps(hold), err, r["cell_id"]),
            )
            _log(con, new, r["cell_id"], error=err)
    echo(f"finalized {done} cell(s), {failed} failed; holdout scores are in the report only")
    return status(bench_dir) | {"finalized_now": done, "finalize_failed_now": failed}
