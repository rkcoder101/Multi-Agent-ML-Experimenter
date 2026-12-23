"""Benchmark analysis: pure functions over raw per-cell rows (predeclared in
docs/benchmark-protocol.md, "Statistical analysis").

* Unit of pairing: one (task, seed) block. All strategies of a block share the dataset,
  the split, the CV folds and the holdout rows.
* Primary metric: holdout macro F1 of the locked selection. Differences are reported in
  absolute macro-F1 units (and "percentage points" = 100 x that difference), never as
  relative percentages.
* Two views (review of the interim report). *Operational*: every planned run, its outcome,
  failure category, resources and fallback behaviour. *Predictive*: holdout metrics of
  eligible COMPLETED runs only, with explicit denominators. A FAILED run whose locked
  selection is a fallback (usually a baseline) appears only in a separately labelled
  fallback-inclusive view, never as autonomous experimentation.
* Complete-case pairing: a pair contributes only if both cells have the metric; excluded
  pairs are counted and listed, never silently dropped. Completion is reported separately.
* Win / tie / loss uses the predeclared practical tie threshold on |difference|. A tie means
  "smaller than what the protocol treats as practically relevant", not "equivalent".
* No significance test is applied: with 4 tasks the seeds within a task are not independent
  replicates, so descriptive paired summaries are reported instead. The per-block paired
  bootstrap (computed inside the vault, finalization/paired.py) describes only holdout-row
  sampling uncertainty of one difference.
"""

from __future__ import annotations

import statistics
from collections import Counter
from itertools import combinations

from experimentlab.benchmark.protocol import STRATEGIES
from experimentlab.benchmark.records import EVIDENCE_CLASSES, STRUCTURED_CLASSES

PRIMARY = "holdout_macro_f1"


def _stats(values: list[float]) -> dict:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0, "mean": None, "median": None, "sd": None, "min": None, "max": None}
    return {
        "n": len(vals),
        "mean": round(statistics.fmean(vals), 6),
        "median": round(statistics.median(vals), 6),
        "sd": round(statistics.stdev(vals), 6) if len(vals) > 1 else None,
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
    }


def _mean(rows: list[dict], key: str) -> float | None:
    vals = [r.get(key) for r in rows if r.get(key) is not None]
    return round(statistics.fmean(vals), 4) if vals else None


BUDGET_STOPS = {
    "decision_budget_exhausted",
    "insufficient_decision_budget",
    "token_budget_exhausted",
}
FAILURE_CATEGORIES = (
    "infrastructure",
    "model_inference",
    "invalid_structured_decision",
    "evidence_validation",
    "repeated_invalid_decisions",
    "budget_exhaustion",
    "timeout",
    "training_failure",
    "orchestration_failure",
)


def terminal(r: dict) -> bool:
    return r.get("status") in ("developed", "finalized", "failed", "finalize_failed")


def run_outcome(r: dict) -> str:
    """completed_candidate_selected / completed_baseline_selected (the run ended normally and
    the predeclared rule picked that trial) / failed_fallback_baseline /
    failed_fallback_candidate (the run FAILED; its locked selection is whatever had been
    completed by then) / failed_no_selection / not_terminal."""
    if not terminal(r):
        return "not_terminal"
    if r.get("completed") and r.get("selection_locked"):
        return (
            "completed_baseline_selected"
            if r.get("selected_is_baseline")
            else ("completed_candidate_selected")
        )
    if r.get("selection_locked"):
        return (
            "failed_fallback_baseline"
            if r.get("selected_is_baseline")
            else ("failed_fallback_candidate")
        )
    return "failed_no_selection"


def stop_category(r: dict) -> str | None:
    """Why a COMPLETED run stopped: candidate_budget_used / agent_early_stop /
    budget_exhaustion / timeout. None for runs that did not complete."""
    if not r.get("completed"):
        return None
    reason = r.get("termination_reason")
    if reason == "candidate_budget_exhausted":
        return "candidate_budget_used"
    if reason in BUDGET_STOPS:
        return "budget_exhaustion"
    if reason == "timeout":
        return "timeout"
    return "agent_early_stop"


def failure_category(r: dict) -> str | None:
    """The single primary category (FAILURE_CATEGORIES) of a run that did not complete, or
    None for a completed run. Rules are applied in this order; see protocol section 9."""
    if r.get("completed") and terminal(r):
        return None if r.get("selection_locked") else "orchestration_failure"
    if not terminal(r):
        return "infrastructure" if r.get("status") == "interrupted" else None
    reason = r.get("termination_reason")
    error = (r.get("error") or "").lower()
    if not r.get("run_status"):  # the cell process ended without a run record
        return "timeout" if "timed out" in error or "timeout" in error else "infrastructure"
    if reason == "repeated_invalid_decisions":
        return "repeated_invalid_decisions"
    if reason == "context_overflow" or (r.get("inference_failures") or 0) > 0:
        return "model_inference"
    if reason in BUDGET_STOPS:
        return "budget_exhaustion"
    if reason == "timeout":
        return "timeout"
    if reason == "unrecoverable_failure":  # an agent gave up: what made it give up?
        last = r.get("last_rejection_class")
        if last in EVIDENCE_CLASSES:
            return "evidence_validation"
        if last in STRUCTURED_CLASSES:
            return "invalid_structured_decision"
        if last == "model_inference":
            return "model_inference"
        if r.get("failed_trials") and not r.get("successful_trials"):
            return "training_failure"
    return "orchestration_failure"


def strategy_pairs(strategies) -> list[tuple[str, str]]:
    """(a, b) with a later in the fixed order: differences are "a minus b"."""
    order = [s for s in STRATEGIES if s in strategies]
    return [(a, b) for b, a in combinations(order, 2)]


def predictive(r: dict, metric: str = PRIMARY):
    """The metric in the primary predictive view: completed runs only."""
    return r.get(metric) if r.get("completed") else None


def predictive_rows(rows: list[dict]) -> list[dict]:
    """Rows with holdout and CV metrics blanked for runs that did not complete."""
    return [
        r
        if r.get("completed")
        else {**r, PRIMARY: None, "cv_macro_f1": None, "holdout_balanced_accuracy": None}
        for r in rows
    ]


def aggregate(rows: list[dict]) -> list[dict]:
    """Per strategy: overall, per task and per seed. Holdout fields with no prefix are the
    predictive view (completed runs); ``fallback_inclusive_*`` adds failed runs' locked
    fallback selections and is labelled as such wherever it is shown."""
    out = []
    scopes = (
        [("all", rows)]
        + [(t, [r for r in rows if r["task_id"] == t]) for t in _ordered_tasks(rows)]
        + [
            (f"seed {s}", [r for r in rows if r["seed"] == s])
            for s in sorted({r["seed"] for r in rows})
        ]
    )
    for scope, subset in scopes:
        for s in [x for x in STRATEGIES if any(r["strategy"] == x for r in subset)]:
            rs = [r for r in subset if r["strategy"] == s]
            hold = _stats([predictive(r) for r in rs])
            hold_fb = _stats([r.get(PRIMARY) for r in rs])
            reasons = Counter(r.get("termination_reason") or r.get("status") for r in rs)
            outcomes = Counter(run_outcome(r) for r in rs)
            done = sum(bool(r.get("completed")) for r in rs)
            out.append(
                {
                    "scope": scope,
                    "strategy": s,
                    "planned_runs": len(rs),
                    "completed_runs": done,
                    "failed_runs": sum(terminal(r) and not r.get("completed") for r in rs),
                    "not_terminal_runs": sum(not terminal(r) for r in rs),
                    "completion_rate": round(done / len(rs), 4),
                    "selections_locked": sum(bool(r.get("selection_locked")) for r in rs),
                    "completed_with_baseline_selected": outcomes["completed_baseline_selected"],
                    "failed_with_fallback_selection": outcomes["failed_fallback_baseline"]
                    + outcomes["failed_fallback_candidate"],
                    "with_holdout": hold["n"],
                    "holdout_macro_f1_mean": hold["mean"],
                    "holdout_macro_f1_median": hold["median"],
                    "holdout_macro_f1_sd": hold["sd"],
                    "holdout_macro_f1_min": hold["min"],
                    "holdout_macro_f1_max": hold["max"],
                    "fallback_inclusive_n": hold_fb["n"],
                    "fallback_inclusive_holdout_macro_f1_mean": hold_fb["mean"],
                    "fallback_inclusive_holdout_macro_f1_median": hold_fb["median"],
                    "cv_macro_f1_mean": _mean([r for r in rs if r.get("completed")], "cv_macro_f1"),
                    "holdout_minus_cv_mean": _mean(rs, "holdout_minus_cv_macro_f1"),
                    "cv_gain_over_logistic_mean": _mean(rs, "cv_minus_logistic_baseline"),
                    "balanced_accuracy_mean": _mean(rs, "holdout_balanced_accuracy"),
                    "wall_seconds_mean": _mean(rs, "wall_seconds"),
                    "wall_seconds_median": round(
                        statistics.median(
                            [r["wall_seconds"] for r in rs if r.get("wall_seconds") is not None]
                        ),
                        3,
                    )
                    if any(r.get("wall_seconds") is not None for r in rs)
                    else None,
                    "training_seconds_mean": _mean(rs, "training_seconds"),
                    "inference_seconds_mean": _mean(rs, "inference_seconds"),
                    "candidate_attempts_mean": _mean(rs, "candidate_attempts"),
                    "failed_trials_total": sum(r.get("failed_trials") or 0 for r in rs),
                    "decision_calls_mean": _mean(rs, "decision_calls"),
                    "inference_calls_mean": _mean(rs, "inference_calls"),
                    "total_tokens_mean": _mean(rs, "total_tokens"),
                    "invalid_decisions_total": sum(r.get("invalid_decisions") or 0 for r in rs)
                    if any(r.get("invalid_decisions") is not None for r in rs)
                    else None,
                    "early_stops": sum(bool(r.get("early_stop")) for r in rs),
                    "termination_reasons": dict(sorted(reasons.items())),
                }
            )
    return out


def _ordered_tasks(rows: list[dict]) -> list[str]:
    seen: list[str] = []
    for r in sorted(rows, key=lambda r: r.get("position") or 0):
        if r["task_id"] not in seen:
            seen.append(r["task_id"])
    return sorted(seen)


def _pooled(rs: list[dict], key: str) -> dict:
    num = sum(r.get(f"{key}_num") or 0 for r in rs if r.get(f"{key}_den"))
    den = sum(r.get(f"{key}_den") or 0 for r in rs)
    return {"num": num, "den": den, "rate": round(num / den, 4) if den else None}


def _total(rs: list[dict], key: str) -> int | None:
    vals = [r.get(key) for r in rs if r.get(key) is not None]
    return sum(vals) if vals else None


def coordination(rows: list[dict]) -> list[dict]:
    """Decision reliability and coordination per strategy (pooled over runs; rates carry
    numerators and denominators). None = the architecture has no such step."""
    out = []
    for s in [x for x in STRATEGIES if any(r["strategy"] == x for r in rows)]:
        rs = [r for r in rows if r["strategy"] == s]
        first = _pooled(rs, "first_attempt_valid")
        rep = _pooled(rs, "repair_success")
        out.append(
            {
                "strategy": s,
                "runs": len(rs),
                "decision_calls_total": _total(rs, "decision_calls"),
                "inference_calls_total": _total(rs, "inference_calls"),
                "first_attempt_valid": f"{first['num']}/{first['den']}" if first["den"] else None,
                "first_attempt_valid_rate": first["rate"],
                "repairs_succeeded": f"{rep['num']}/{rep['den']}" if rep["den"] else None,
                "repair_success_rate": rep["rate"],
                "invalid_decisions_total": _total(rs, "invalid_decisions"),
                "structured_invalid_attempts": _total(rs, "structured_invalid_attempts"),
                "evidence_invalid_attempts": _total(rs, "evidence_invalid_attempts"),
                "evidence_citations_resolved": _total(rs, "evidence_citations_resolved"),
                "evidence_citations_not_resolved": _total(rs, "evidence_citations_not_resolved"),
                "inference_failures": _total(rs, "inference_failures"),
                "agent_handoffs_total": _total(rs, "agent_handoffs"),
                "reviewer_reviews_total": _total(rs, "reviewer_reviews"),
                "reviewer_approvals_total": _total(rs, "reviewer_approvals"),
                "reviewer_revision_requests_total": _total(rs, "reviewer_revision_requests"),
                "reviewer_rejections_total": _total(rs, "reviewer_rejections"),
                "results_reviews_total": _total(rs, "results_reviews"),
                "revised_proposals_total": _total(rs, "revised_proposals"),
                "successful_revisions_total": _total(rs, "successful_revisions"),
                "experiment_changes_after_feedback_total": _total(
                    rs, "experiment_changes_after_feedback"
                ),
            }
        )
    return out


def failure_table(rows: list[dict]) -> list[dict]:
    """Operational view per strategy: run outcomes, the primary failure category of each run
    that did not complete, why completed runs stopped, and non-fatal events."""
    out = []
    for s in [x for x in STRATEGIES if any(r["strategy"] == x for r in rows)]:
        rs = [r for r in rows if r["strategy"] == s]
        fc = Counter(failure_category(r) for r in rs)
        sc = Counter(stop_category(r) for r in rs)
        oc = Counter(run_outcome(r) for r in rs)
        out.append(
            {
                "strategy": s,
                "planned_runs": len(rs),
                **{
                    f"outcome_{k}": oc[k]
                    for k in (
                        "completed_candidate_selected",
                        "completed_baseline_selected",
                        "failed_fallback_baseline",
                        "failed_fallback_candidate",
                        "failed_no_selection",
                        "not_terminal",
                    )
                },
                **{f"failure_{k}": fc[k] for k in FAILURE_CATEGORIES},
                **{
                    f"stop_{k}": sc[k]
                    for k in (
                        "candidate_budget_used",
                        "agent_early_stop",
                        "budget_exhaustion",
                        "timeout",
                    )
                },
                "failed_trials_total": sum(r.get("failed_trials") or 0 for r in rs),
                "structured_invalid_attempts": _total(rs, "structured_invalid_attempts"),
                "evidence_invalid_attempts": _total(rs, "evidence_invalid_attempts"),
                "inference_failures": _total(rs, "inference_failures"),
                "resumed_runs": sum((r.get("sessions") or 1) > 1 for r in rs),
            }
        )
    return out


def outcome(delta: float | None, tie: float) -> str | None:
    if delta is None:
        return None
    if abs(delta) < tie:
        return "tie"
    return "win" if delta > 0 else "loss"


def paired(
    rows: list[dict], tie: float, metric: str = PRIMARY, bootstrap: dict | None = None
) -> tuple[list[dict], list[dict]]:
    """Per-block differences and per-pair summaries for ``metric`` (a minus b).

    ``bootstrap`` maps (task, seed, a, b) to the vault's paired holdout bootstrap."""
    by = {(r["task_id"], r["seed"], r["strategy"]): r for r in rows}
    blocks = sorted({(r["task_id"], r["seed"]) for r in rows})
    strategies = {r["strategy"] for r in rows}
    detail, summary = [], []
    for a, b in strategy_pairs(strategies):
        deltas, excluded = [], []
        for task, seed in blocks:
            ra, rb = by.get((task, seed, a)), by.get((task, seed, b))
            if ra is None or rb is None:
                continue
            va, vb = ra.get(metric), rb.get(metric)
            d = None if va is None or vb is None else round(va - vb, 6)
            bs = (bootstrap or {}).get((task, seed, a, b)) or {}
            row = {
                "task_id": task,
                "seed": seed,
                "strategy_a": a,
                "strategy_b": b,
                "metric": metric,
                "a": va,
                "b": vb,
                "difference": d,
                "difference_pp": None if d is None else round(100 * d, 3),
                "outcome_for_a": outcome(d, tie),
                "holdout_bootstrap_95_low": (bs.get("bootstrap_95") or [None, None])[0],
                "holdout_bootstrap_95_high": (bs.get("bootstrap_95") or [None, None])[1],
                "disagreeing_holdout_rows": bs.get("disagreeing_rows"),
                "wall_seconds_difference": _diff(ra, rb, "wall_seconds"),
                "total_tokens_difference": _diff(ra, rb, "total_tokens"),
                "decision_calls_difference": _diff(ra, rb, "decision_calls"),
            }
            detail.append(row)
            if d is None:
                excluded.append(f"{task}/s{seed}")
            else:
                deltas.append(d)
        st = _stats(deltas)
        counts = Counter(outcome(d, tie) for d in deltas)
        summary.append(
            {
                "metric": metric,
                "strategy_a": a,
                "strategy_b": b,
                "pairs": st["n"],
                "excluded_pairs": len(excluded),
                "excluded": ";".join(excluded),
                "mean_difference": st["mean"],
                "median_difference": st["median"],
                "sd_difference": st["sd"],
                "min_difference": st["min"],
                "max_difference": st["max"],
                "wins_a": counts["win"],
                "ties": counts["tie"],
                "losses_a": counts["loss"],
                "practical_tie": tie,
            }
        )
    return detail, summary


def _diff(ra: dict, rb: dict, key: str) -> float | None:
    va, vb = ra.get(key), rb.get(key)
    return None if va is None or vb is None else round(va - vb, 4)


def failures(rows: list[dict]) -> list[dict]:
    """Every cell that did not end as a completed run with a holdout score, with reasons."""
    out = []
    for r in rows:
        problems = []
        if r.get("status") not in ("finalized", "developed"):
            problems.append(f"cell status {r.get('status')}")
        if not r.get("completed"):
            problems.append(f"run {r.get('run_status')} ({r.get('termination_reason')})")
        if not r.get("selection_locked"):
            problems.append("no locked selection")
        if r.get("error"):
            problems.append(str(r["error"])[:300])
        if r.get("failed_trials"):
            problems.append(f"{r['failed_trials']} failed trial(s)")
        if r.get("invalid_decisions"):
            problems.append(f"{r['invalid_decisions']} invalid decision(s)")
        if r.get("interrupted_attempts") or (r.get("sessions") or 1) > 1:
            problems.append(
                f"interrupted attempts {r.get('interrupted_attempts')}, "
                f"sessions {r.get('sessions')}"
            )
        if problems:
            out.append(
                {
                    "cell_id": r["cell_id"],
                    "strategy": r["strategy"],
                    "task_id": r["task_id"],
                    "seed": r["seed"],
                    "run_outcome": run_outcome(r),
                    "failure_category": failure_category(r),
                    "stop_category": stop_category(r),
                    "termination_detail": (r.get("termination_detail") or "")[:300] or None,
                    "problems": problems,
                }
            )
    return out
