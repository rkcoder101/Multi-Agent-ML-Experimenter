"""Read-only integrity checks of a benchmark folder (`experimentlab benchmark verify`).

Nothing here scores, trains or writes. Each check returns PASS, FAIL or SKIP (not yet
applicable, e.g. holdout checks before finalization) with the evidence it looked at:

* matrix: exactly tasks x seeds x strategies cells, each (task, seed, strategy) once, one run
  per cell, every run id distinct
* frozen: the recomputed fingerprint equals the frozen one
* terminal: every cell is closed (developed, failed, finalized or finalize_failed)
* paired splits: within each (task, seed) block every locked selection has the same dataset
  fingerprint, split id, seed and feature plan
* equal budgets: every run's stored budget and training settings are identical across
  strategies; LLM runs share one model configuration
* holdout sealed during development: no locked selection reports holdout use, and no run
  started a holdout evaluation before the selection manifest was committed
* manifest: the committed selection-manifest hash matches selection_manifest.json and every
  run's locked selection hash
* holdout once: each finalized run completed exactly one holdout evaluation
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path

from experimentlab.hashing import canonical_json, sha256_text

CLOSED = ("developed", "failed", "finalized", "finalize_failed")


def _ro(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def _run_info(run_db: Path) -> dict:
    con = _ro(run_db)
    try:
        run = con.execute("SELECT * FROM run").fetchone()
        fin = con.execute("SELECT * FROM finalization WHERE id = 1").fetchone()
        log = [dict(r) for r in con.execute("SELECT ts, step FROM finalization_log ORDER BY seq")]
    finally:
        con.close()
    cfg = json.loads(run["config_json"])
    sel = json.loads(fin["selection_json"]) if fin and fin["selection_json"] else None
    return {
        "run_id": run["run_id"],
        "dataset_sha256": run["dataset_sha256"],
        "config": cfg,
        "selection": sel,
        "selection_sha256": fin["selection_sha256"] if fin else None,
        "fin_status": fin["status"] if fin else None,
        "holdout_started": fin["holdout_evaluations_started"] if fin else 0,
        "holdout_completed": fin["holdout_evaluations_completed"] if fin else 0,
        "log": log,
    }


def _check(name: str, ok: bool | None, detail: str) -> dict:
    return {
        "check": name,
        "result": "SKIP" if ok is None else ("PASS" if ok else "FAIL"),
        "detail": detail,
    }


def verify(bench_dir: Path | str, *, source_dir="data/benchmark", repo_root=".") -> dict:
    from experimentlab.benchmark.runner import (
        DB,
        BenchmarkError,
        load_frozen_config,
        verify_frozen,
    )

    bench_dir = Path(bench_dir)
    cfg = load_frozen_config(bench_dir)
    con = _ro(bench_dir / DB)
    try:
        cells = [dict(r) for r in con.execute("SELECT * FROM cells ORDER BY position")]
        meta = {r["key"]: r["value"] for r in con.execute("SELECT key, value FROM meta")}
    finally:
        con.close()
    out: list[dict] = []

    # matrix
    expected = {(t, s, x) for t in cfg.tasks for s in cfg.seeds for x in cfg.strategies}
    keys = Counter((c["task_id"], c["seed"], c["strategy"]) for c in cells)
    dup = [k for k, n in keys.items() if n > 1]
    missing = expected - set(keys)
    extra = set(keys) - expected
    run_ids = Counter(c["run_id"] for c in cells if c.get("run_id"))
    out.append(
        _check(
            "matrix",
            not dup and not missing and not extra and all(n == 1 for n in run_ids.values()),
            f"{len(cells)} cells, expected {len(expected)} "
            f"({len(cfg.tasks)} tasks x {len(cfg.seeds)} seeds x {len(cfg.strategies)} "
            f"strategies); duplicates {len(dup)}, missing {len(missing)}, extra {len(extra)}, "
            f"distinct run ids {len(run_ids)}",
        )
    )

    # frozen fingerprint
    try:
        fp = verify_frozen(bench_dir, source_dir=source_dir, repo_root=repo_root)
        out.append(_check("frozen", True, f"fingerprint {fp[:16]} unchanged since the freeze"))
    except BenchmarkError as exc:
        out.append(_check("frozen", False, str(exc)[:300]))

    status = Counter(c["status"] for c in cells)
    out.append(
        _check(
            "terminal",
            all(c["status"] in CLOSED for c in cells),
            ", ".join(f"{k} {v}" for k, v in sorted(status.items())),
        )
    )

    info: dict[str, dict] = {}
    for c in cells:
        db = bench_dir / "runs" / c["cell_id"] / "state.sqlite"
        if db.exists():
            info[c["cell_id"]] = _run_info(db)

    # paired splits
    blocks: dict[tuple, set] = {}
    for c in cells:
        sel = (info.get(c["cell_id"]) or {}).get("selection")
        if sel:
            key = (
                sel["dataset_fingerprint"],
                sel["split_id"],
                sel["seed"],
                sel["feature_plan_id"],
            )
            blocks.setdefault((c["task_id"], c["seed"]), set()).add(key)
    split_bad = [f"{t}/s{s}" for (t, s), ks in blocks.items() if len(ks) != 1]
    n_sel = sum(1 for i in info.values() if i.get("selection"))
    out.append(
        _check(
            "paired_splits",
            not split_bad if n_sel else None,
            f"{len(blocks)} (task, seed) blocks with locked selections ({n_sel} selections); "
            f"blocks with differing dataset/split/seed/feature plan: {split_bad or 'none'}",
        )
    )

    # equal budgets
    def fair(cfg_json: dict) -> str:
        keep = {k: cfg_json.get(k) for k in ("budget", "training", "selection")}
        return canonical_json(keep)

    def model(cfg_json: dict) -> str:
        o = dict(cfg_json.get("ollama") or {})
        o.pop("seed", None)
        return canonical_json(o)

    budgets = {fair(i["config"]) for i in info.values()}
    llm = {model(i["config"]) for cid, i in info.items() if "llm_" in cid}
    seed_ok = all(
        i["config"].get("seed") == int(cid.split("__s")[1].split("__")[0])
        for cid, i in info.items()
    )
    out.append(
        _check(
            "equal_budgets",
            len(budgets) == 1 and len(llm) <= 1 and seed_ok,
            f"{len(budgets)} distinct budget/training/selection settings over {len(info)} runs; "
            f"{len(llm)} distinct model settings over LLM runs; run seed = cell seed: {seed_ok}",
        )
    )

    # holdout sealed during development
    used = [cid for cid, i in info.items() if (i.get("selection") or {}).get("holdout_used")]
    locked_utc = meta.get("selections_locked_utc")  # whole seconds (floored)
    locked_dt = datetime.fromisoformat(locked_utc) if locked_utc else None
    early = []
    for cid, i in info.items():
        for e in i["log"]:
            if "holdout" in e["step"] and (
                locked_dt is None
                or datetime.fromisoformat(e["ts"]).replace(microsecond=0) < locked_dt
            ):
                early.append(cid)
                break
    out.append(
        _check(
            "holdout_sealed_during_development",
            not used and not early,
            f"selections reporting holdout use: {used or 'none'}; holdout steps before the "
            f"manifest ({locked_utc or 'not committed'}): {early or 'none'}",
        )
    )

    # manifest
    sha = meta.get("selections_locked_sha256")
    mpath = bench_dir / "selection_manifest.json"
    if sha is None:
        out.append(_check("selection_manifest", None, "not committed yet (before finalize)"))
    else:
        m = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
        recomputed = sha256_text(canonical_json(m.get("selections") or {}))
        mismatch = [
            cid
            for cid, h in (m.get("selections") or {}).items()
            if h is not None and (info.get(cid) or {}).get("selection_sha256") != h
        ]
        out.append(
            _check(
                "selection_manifest",
                recomputed == sha == m.get("sha256") and not mismatch,
                f"committed {sha[:16]}, file {str(m.get('sha256'))[:16]}, recomputed "
                f"{recomputed[:16]}; runs whose locked selection differs: {mismatch or 'none'}",
            )
        )

    # holdout once
    fin = [c for c in cells if c["status"] == "finalized"]
    bad = [
        c["cell_id"]
        for c in fin
        if (info.get(c["cell_id"]) or {}).get("holdout_completed") != 1
        or (info.get(c["cell_id"]) or {}).get("holdout_started") != 1
    ]
    out.append(
        _check(
            "holdout_once",
            (not bad) if fin else None,
            f"{len(fin)} finalized runs; runs with holdout evaluations != 1: {bad or 'none'}",
        )
    )
    return {
        "benchmark_id": cfg.benchmark_id,
        "ok": all(c["result"] != "FAIL" for c in out),
        "checks": out,
    }
