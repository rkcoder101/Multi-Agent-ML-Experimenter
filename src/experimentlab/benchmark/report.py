"""Benchmark artifacts, rebuilt entirely from persisted records (bench.sqlite + run DBs).

``write_report(bench_dir)`` can be rerun at any time and produces the same files from the
same records. It never scores anything: holdout values exist only for cells that batch
finalization already scored. Before finalization the report contains development (CV) and
engineering results only, and says so.
"""

from __future__ import annotations

import csv
import json
import platform
import sys
from importlib import metadata
from pathlib import Path

from experimentlab.benchmark import analysis, charts
from experimentlab.benchmark.protocol import STRATEGY_LABELS
from experimentlab.benchmark.runner import _db, _meta, load_frozen_config

RAW_FIELDS = [
    "cell_id",
    "position",
    "task_id",
    "seed",
    "strategy",
    "status",
    "sessions",
    "wall_seconds",
    "run_status",
    "termination_reason",
    "termination_detail",
    "run_outcome",
    "failure_category",
    "stop_category",
    "completed",
    "early_stop",
    "selection_locked",
    "selected_trial_id",
    "selected_family",
    "selected_is_baseline",
    "eligible_trials",
    "agent_recommendation_agrees",
    "cv_macro_f1",
    "cv_macro_f1_sd",
    "logistic_baseline_cv_macro_f1",
    "cv_minus_logistic_baseline",
    "holdout_macro_f1",
    "holdout_accuracy",
    "holdout_balanced_accuracy",
    "holdout_roc_auc",
    "holdout_average_precision",
    "holdout_f1_negative",
    "holdout_f1_positive",
    "holdout_minus_cv_macro_f1",
    "holdout_rows",
    "engine_active_seconds",
    "training_seconds",
    "inference_seconds",
    "model_load_seconds",
    "warmup_seconds",
    "peak_rss_mb",
    "candidate_attempts",
    "candidate_limit",
    "successful_trials",
    "failed_trials",
    "interrupted_attempts",
    "baseline_trials",
    "training_runs",
    "agent_tool_calls",
    "engine_tool_calls",
    "decision_calls",
    "decision_limit",
    "decision_turns",
    "budget_remaining_at_stop",
    "budget_required_reserve_at_stop",
    "prompt_tokens",
    "output_tokens",
    "total_tokens",
    "token_reports_missing",
    "median_latency_ms",
    "first_attempt_valid_num",
    "first_attempt_valid_den",
    "first_attempt_valid_rate",
    "repair_success_num",
    "repair_success_den",
    "repair_success_rate",
    "invalid_decisions",
    "invalid_decision_rate",
    "rejected_attempts",
    "inference_calls",
    "inference_failures",
    "last_rejection_class",
    "structured_invalid_attempts",
    "evidence_invalid_attempts",
    "evidence_citations_resolved",
    "evidence_citations_not_resolved",
    "duplicate_proposals_num",
    "duplicate_proposals_den",
    "duplicate_proposal_rate",
    "evidence_backed_num",
    "evidence_backed_den",
    "evidence_backed_rate",
    "agent_handoffs",
    "reviewer_reviews",
    "reviewer_approvals",
    "reviewer_revision_requests",
    "reviewer_rejections",
    "reviewer_rejection_rate",
    "results_reviews",
    "revised_proposals",
    "successful_revisions",
    "experiment_changes_after_feedback",
    "model",
    "model_digest",
    "error",
]


def raw_rows(bench_dir: Path) -> list[dict]:
    """One flat row per cell plus nested extras (trajectory, per-role, budget, specs)."""
    with _db(bench_dir) as con:
        cells = [dict(r) for r in con.execute("SELECT * FROM cells ORDER BY position")]
    rows = []
    for c in cells:
        rec = json.loads(c["record_json"]) if c["record_json"] else {}
        dev = rec.get("development") or {}
        sel = rec.get("selection") or {}
        hold = json.loads(c["holdout_json"]) if c["holdout_json"] else {}
        budget = dev.get("decision_budget") or {}
        row = {
            # engine-level fields first; the cell identity below always wins
            **{k: v for k, v in dev.items() if k in RAW_FIELDS},
            **{k: v for k, v in sel.items() if k in RAW_FIELDS},
            **{k: v for k, v in hold.items() if k in RAW_FIELDS},
            "cell_id": c["cell_id"],
            "position": c["position"],
            "task_id": c["task_id"],
            "seed": c["seed"],
            "strategy": c["strategy"],
            "status": c["status"],
            "sessions": c["sessions"],
            "wall_seconds": c["wall_seconds"] or None,
            "error": c["error"],
            "warmup_seconds": (rec.get("warmup") or {}).get("seconds"),
            "peak_rss_mb": rec.get("peak_rss_mb"),
            "budget_remaining_at_stop": budget.get("remaining"),
            "budget_required_reserve_at_stop": budget.get("required_reserve"),
            # nested extras (JSON only)
            "cv_trajectory": dev.get("cv_trajectory"),
            "per_role": dev.get("per_role"),
            "decision_budget": budget or None,
            "selected_spec": sel.get("selected_spec"),
            "cv_fold_macro_f1": sel.get("cv_fold_macro_f1"),
            "holdout_macro_f1_bootstrap_95": hold.get("holdout_macro_f1_bootstrap_95"),
            "ollama_loaded": rec.get("ollama_loaded"),
            "rejections_by_class": dev.get("rejections_by_class"),
            "last_rejection_class": dev.get("last_rejection_class"),
        }
        row["completed"] = bool(dev.get("completed"))
        row["selection_locked"] = bool(sel.get("selection_locked"))
        row["run_outcome"] = analysis.run_outcome(row)
        row["failure_category"] = analysis.failure_category(row)
        row["stop_category"] = analysis.stop_category(row)
        rows.append(row)
    return rows


def _csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    fields = fields or (list(rows[0]) if rows else [])
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    k: ""
                    if r.get(k) is None
                    else (json.dumps(r[k]) if isinstance(r.get(k), dict | list) else r[k])
                    for k in fields
                }
            )


def _bootstrap(bench_dir: Path, rows: list[dict], cfg) -> dict:
    """Vault paired bootstrap per (task, seed, a, b); only for finalized pairs."""
    from experimentlab.benchmark.protocol import cell_config
    from experimentlab.finalization.paired import paired_holdout_comparison
    from experimentlab.orchestration.service import RunError

    by = {(r["task_id"], r["seed"], r["strategy"]): r for r in rows}
    out = {}
    for a, b in analysis.strategy_pairs({r["strategy"] for r in rows}):
        for (task, seed, s), ra in by.items():
            if s != a:
                continue
            rb = by.get((task, seed, b))
            if not rb or ra["status"] != "finalized" or rb["status"] != "finalized":
                continue
            try:
                out[(task, seed, a, b)] = paired_holdout_comparison(
                    cell_config(cfg, a, seed, bench_dir / "runs"),
                    ra["cell_id"],
                    cell_config(cfg, b, seed, bench_dir / "runs"),
                    rb["cell_id"],
                    resamples=cfg.analysis.bootstrap_resamples,
                    seed=cfg.analysis.bootstrap_seed,
                )
            except RunError as exc:
                out[(task, seed, a, b)] = {"error": str(exc)}
    return out


def environment() -> dict:
    pkgs = {}
    for name in ("scikit-learn", "pandas", "numpy", "pydantic", "streamlit", "experimentlab"):
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pkgs[name] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor_count": __import__("os").cpu_count(),
        "packages": pkgs,
    }


def write_report(bench_dir: Path | str) -> dict:
    bench_dir = Path(bench_dir)
    cfg = load_frozen_config(bench_dir)
    out = bench_dir / "results"
    (out / "charts").mkdir(parents=True, exist_ok=True)
    rows = raw_rows(bench_dir)
    finalized = any(r["status"] == "finalized" for r in rows)
    with _db(bench_dir) as con:
        meta = {
            k: _meta(con, k)
            for k in (
                "fingerprint",
                "frozen_utc",
                "kind",
                "selections_locked_sha256",
                "selections_locked_utc",
            )
        }
    boot = _bootstrap(bench_dir, rows, cfg) if finalized else {}
    tie = cfg.analysis.practical_tie
    agg = analysis.aggregate(rows)
    pred = analysis.predictive_rows(rows)
    primary = "holdout_macro_f1" if finalized else "cv_macro_f1"
    # predictive view (primary): completed runs only; fallback-inclusive view: every run
    # with a locked selection, failed runs' fallbacks included (protocol section 9)
    pd_main, ps_main = analysis.paired(pred, tie, primary, boot)
    pd_fb, ps_fb = analysis.paired(rows, tie, primary, boot)
    pd_cv, ps_cv = analysis.paired(pred, tie, "cv_macro_f1")
    for p in pd_main + ps_main:
        p["view"] = "predictive_completed_runs"
    for p in pd_fb + ps_fb:
        p["view"] = "fallback_inclusive"
    for p in pd_cv + ps_cv:
        p["view"] = "development_cv_completed_runs"
    if not finalized:  # the CV comparison is already the primary one
        pd_cv, ps_cv = [], []
    fails = analysis.failures(rows)
    coord = analysis.coordination(rows)
    ftab = analysis.failure_table(rows)

    (out / "raw_results.json").write_text(
        json.dumps(rows, indent=2, default=str) + "\n", encoding="utf-8"
    )
    _csv(out / "raw_results.csv", rows, RAW_FIELDS)
    _csv(out / "aggregate_results.csv", agg)
    _csv(out / "paired_comparisons.csv", pd_main + pd_fb + pd_cv)
    _csv(out / "paired_summary.csv", ps_main + ps_fb + ps_cv)
    _csv(out / "coordination.csv", coord)
    _csv(out / "failure_categories.csv", ftab)
    (out / "failures.json").write_text(json.dumps(fails, indent=2) + "\n", encoding="utf-8")
    (out / "environment.json").write_text(
        json.dumps(environment(), indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "benchmark_id": cfg.benchmark_id,
        "kind": cfg.kind,
        **meta,
        "cells": len(rows),
        "holdout_revealed": finalized,
    }
    (out / "benchmark_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    mlabel = (
        "Holdout macro F1 (completed runs)"
        if finalized
        else "Development CV macro F1 (completed runs)"
    )
    svgs = {
        "holdout_by_task.svg": charts.metric_by_task(pred, primary, mlabel),
        "quality_vs_time.svg": charts.quality_vs_time(pred, primary, mlabel),
        "tokens_by_architecture.svg": charts.tokens_by_architecture(rows),
        "time_breakdown.svg": charts.time_breakdown(rows),
        "best_so_far_cv.svg": charts.best_so_far(rows),
        "completion.svg": charts.completion(rows),
    }
    for name, svg in svgs.items():
        (out / "charts" / name).write_text(svg, encoding="utf-8")
    md = markdown(
        cfg,
        meta,
        rows,
        agg,
        finalized,
        paired_main=ps_main,
        paired_fallback=ps_fb,
        paired_cv=ps_cv,
        fails=fails,
        coord=coord,
        ftab=ftab,
    )
    (out / "benchmark_report.md").write_text(md, encoding="utf-8")
    return {
        "results_dir": str(out),
        "cells": len(rows),
        "holdout_revealed": finalized,
        "failures": len(fails),
    }


def _f(v, nd=3):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _paired_table(L: list[str], ps: list[dict]) -> None:
    L += [
        "| a | b | pairs (excluded) | mean Δ | median Δ | min..max | win/tie/loss for a |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in ps:
        L.append(
            f"| {STRATEGY_LABELS[p['strategy_a']]} | {STRATEGY_LABELS[p['strategy_b']]} | "
            f"{p['pairs']} ({p['excluded_pairs']}) | {_f(p['mean_difference'])} | "
            f"{_f(p['median_difference'])} | {_f(p['min_difference'])}..{_f(p['max_difference'])}"
            f" | {p['wins_a']}/{p['ties']}/{p['losses_a']} |"
        )


def markdown(
    cfg,
    meta,
    rows,
    agg,
    finalized,
    *,
    paired_main=(),
    paired_fallback=(),
    paired_cv=(),
    fails=(),
    coord=(),
    ftab=(),
) -> str:
    label = (
        "PILOT RESULTS"
        if cfg.kind == "pilot"
        else ("EXPLORATORY RESULTS" if cfg.kind == "exploratory" else "BENCHMARK RESULTS")
    )
    metric = "holdout macro F1" if finalized else "development CV macro F1"
    L = [f"# {label}: {cfg.benchmark_id}", ""]
    if cfg.kind == "pilot":
        L += [
            "> **PILOT RESULTS.** A pilot on a development-only task, used to measure "
            "runtime and check the machinery. It is not evidence for or against any "
            "strategy.",
            "",
        ]
    L += [
        f"- Protocol: `{cfg.protocol_version}` · fingerprint `{(meta['fingerprint'] or '')[:16]}`"
        f" · frozen {meta['frozen_utc']}",
        f"- Tasks: {', '.join(cfg.tasks)} · seeds: {', '.join(map(str, cfg.seeds))} · "
        f"strategies: {len(cfg.strategies)} · cells: {len(rows)}",
        f"- Budget per run: {cfg.budget.candidate_trials} candidates, {cfg.budget.cv_folds} "
        f"folds, {cfg.budget.decision_calls} decision calls, {cfg.budget.wall_time_seconds} s",
        f"- Model (LLM strategies): {cfg.model.model} digest "
        f"`{(cfg.model.digest or 'not pinned')[:12]}`",
        f"- Holdout revealed: **{'yes' if finalized else 'no'}**"
        + (
            f" (selection manifest `{(meta['selections_locked_sha256'] or '')[:16]}`, "
            f"{meta['selections_locked_utc']})"
            if finalized
            else " — every number below is development CV or engineering data"
        ),
        "",
        "## Main table (all tasks)",
        "",
        f"Operational columns count every planned run. The {metric} columns use COMPLETED "
        "runs only (n shown); failed runs' fallback selections are in a separate table below.",
        "",
        f"| Strategy | planned | completed | failed | completion | {metric} mean | median "
        "| n | runtime s mean | median | candidate attempts | inference calls | tokens |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    hkey = "holdout_macro_f1" if finalized else "cv_macro_f1"
    for a in [x for x in agg if x["scope"] == "all"]:
        mean = a[f"{hkey}_mean"] if finalized else a["cv_macro_f1_mean"]
        med = a["holdout_macro_f1_median"] if finalized else None
        n = a["with_holdout"] if finalized else a["completed_runs"]
        L.append(
            f"| {STRATEGY_LABELS[a['strategy']]} | {a['planned_runs']} | {a['completed_runs']} "
            f"| {a['failed_runs']} | {_f(a['completion_rate'], 2)} | {_f(mean)} | {_f(med)} "
            f"| {n} | {_f(a['wall_seconds_mean'], 0)} | {_f(a['wall_seconds_median'], 0)} "
            f"| {_f(a['candidate_attempts_mean'], 1)} | {_f(a['inference_calls_mean'], 1)} "
            f"| {_f(a['total_tokens_mean'], 0)} |"
        )
    L += ["", "## Operational view: outcomes and failure categories", ""]
    L += [
        "| Strategy | completed: candidate selected | completed: baseline selected | "
        "failed: fallback baseline | failed: fallback candidate | failed: no selection | "
        "not terminal |",
        "|---|---|---|---|---|---|---|",
    ]
    for f in ftab:
        L.append(
            f"| {STRATEGY_LABELS[f['strategy']]} | {f['outcome_completed_candidate_selected']} "
            f"| {f['outcome_completed_baseline_selected']} "
            f"| {f['outcome_failed_fallback_baseline']} "
            f"| {f['outcome_failed_fallback_candidate']} | {f['outcome_failed_no_selection']} "
            f"| {f['outcome_not_terminal']} |"
        )
    cats = analysis.FAILURE_CATEGORIES
    L += [
        "",
        "Primary failure category of each run that did not complete (one per run):",
        "",
        "| Strategy | " + " | ".join(c.replace("_", " ") for c in cats) + " |",
        "|---|" + "---|" * len(cats),
    ]
    for f in ftab:
        L.append(
            f"| {STRATEGY_LABELS[f['strategy']]} | "
            + " | ".join(str(f[f"failure_{c}"]) for c in cats)
            + " |"
        )
    L += [
        "",
        "Why completed runs stopped, and non-fatal events:",
        "",
        "| Strategy | candidate budget used | agent early stop | budget exhaustion | timeout "
        "| failed trials | structured-invalid attempts | evidence-invalid attempts "
        "| inference failures | resumed runs |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for f in ftab:
        L.append(
            f"| {STRATEGY_LABELS[f['strategy']]} | {f['stop_candidate_budget_used']} "
            f"| {f['stop_agent_early_stop']} | {f['stop_budget_exhaustion']} | {f['stop_timeout']} "
            f"| {f['failed_trials_total']} | {_f(f['structured_invalid_attempts'])} "
            f"| {_f(f['evidence_invalid_attempts'])} | {_f(f['inference_failures'])} "
            f"| {f['resumed_runs']} |"
        )
    L += [
        "",
        f"## Predictive view: {metric} by dataset and by seed (completed runs only)",
        "",
        "| Scope | Strategy | n / planned | mean | median | sd | min..max |",
        "|---|---|---|---|---|---|---|",
    ]
    for a in [x for x in agg if x["scope"] != "all"]:
        if finalized:
            vals = [a[f"holdout_macro_f1_{k}"] for k in ("mean", "median", "sd", "min", "max")]
            n = a["with_holdout"]
        else:
            vals = [a["cv_macro_f1_mean"], None, None, None, None]
            n = a["completed_runs"]
        L.append(
            f"| {a['scope']} | {STRATEGY_LABELS[a['strategy']]} | {n} / {a['planned_runs']} | "
            f"{_f(vals[0])} | {_f(vals[1])} | {_f(vals[2])} | {_f(vals[3])}..{_f(vals[4])} |"
        )
    L += [
        "",
        f"## Paired differences ({metric}, a - b, absolute units; completed runs only)",
        "",
        f"Practical tie threshold |Δ| < {cfg.analysis.practical_tie}. Pairs are (task, seed) "
        "blocks where both runs completed; excluded pairs are counted. Win/tie/loss is "
        "descriptive; no significance test is applied (see protocol).",
        "",
    ]
    _paired_table(L, paired_main)
    if paired_cv:
        L += ["", "Development CV macro F1, same pairs rule:", ""]
        _paired_table(L, paired_cv)
    L += [
        "",
        "## Fallback-inclusive view (NOT autonomous experimentation)",
        "",
        "Adds runs that FAILED but still had a locked selection (whatever trial the selection "
        "rule found when the run stopped; usually a fixed baseline). These numbers measure "
        "what the system would deliver with its fallback, not what the strategy achieved.",
        "",
        f"| Strategy | runs with a {metric} | mean | median | of which failed-run fallbacks |",
        "|---|---|---|---|---|",
    ]
    for a in [x for x in agg if x["scope"] == "all"]:
        L.append(
            f"| {STRATEGY_LABELS[a['strategy']]} | {a['fallback_inclusive_n']} | "
            f"{_f(a['fallback_inclusive_holdout_macro_f1_mean'])} | "
            f"{_f(a['fallback_inclusive_holdout_macro_f1_median'])} | "
            f"{a['failed_with_fallback_selection']} |"
            if finalized
            else f"| {STRATEGY_LABELS[a['strategy']]} | n/a (holdout not revealed) | n/a | n/a "
            f"| {a['failed_with_fallback_selection']} |"
        )
    if finalized:
        L += ["", "Paired, fallback-inclusive:", ""]
        _paired_table(L, paired_fallback)
    L += [
        "",
        "## Decision reliability and coordination (pooled over runs)",
        "",
        "| Strategy | decisions | first-attempt valid | repairs succeeded | invalid decisions "
        "| evidence resolved / refused | handoffs | reviews (approve / revise / reject) "
        "| results reviews | changes after feedback |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in coord:
        rev = (
            f"{c['reviewer_reviews_total']} ({c['reviewer_approvals_total']} / "
            f"{c['reviewer_revision_requests_total']} / {c['reviewer_rejections_total']})"
            if c["reviewer_reviews_total"] is not None
            else "n/a"
        )
        L.append(
            f"| {STRATEGY_LABELS[c['strategy']]} | {_f(c['decision_calls_total'])} "
            f"| {c['first_attempt_valid'] or 'n/a'} | {c['repairs_succeeded'] or 'n/a'} "
            f"| {_f(c['invalid_decisions_total'])} | "
            + (
                f"{c['evidence_citations_resolved']} / {c['evidence_citations_not_resolved']}"
                if c["evidence_citations_resolved"] is not None
                else "n/a"
            )
            + f" | {_f(c['agent_handoffs_total'])} | {rev} | {_f(c['results_reviews_total'])} "
            f"| {_f(c['experiment_changes_after_feedback_total'])} |"
        )
    L += [
        "",
        "## Per run",
        "",
        "| cell | status | outcome | stop reason | CV F1 | "
        + ("holdout F1 | " if finalized else "")
        + "wall s | decisions | tokens | selected |",
        "|---|---|---|---|---|" + ("---|" if finalized else "") + "---|---|---|---|",
    ]
    for r in rows:
        L.append(
            f"| {r['cell_id']} | {r['status']} | {r['run_outcome']} "
            f"| {r.get('termination_reason') or 'n/a'} | {_f(r.get('cv_macro_f1'))} | "
            + (f"{_f(r.get('holdout_macro_f1'))} | " if finalized else "")
            + f"{_f(r.get('wall_seconds'), 0)} | {_f(r.get('decision_calls'))} | "
            f"{_f(r.get('total_tokens'))} | {r.get('selected_trial_id') or 'none'} "
            f"({r.get('selected_family') or 'n/a'}) |"
        )
    L += ["", "## Failures and anomalies", ""]
    L += [
        f"- `{f['cell_id']}` [{f['failure_category'] or f['stop_category'] or 'note'}]: "
        + "; ".join(f["problems"])
        for f in fails
    ] or ["- none"]
    L += ["", "## Charts", ""] + [f"![{n}](charts/{n})" for n in charts.CHARTS]
    L += [
        "",
        "n/a = not applicable or not measured (never zero). Rates carry their "
        "numerators and denominators in raw_results.csv.",
        "",
    ]
    return "\n".join(L)
