"""One raw benchmark record per cell, extracted from the cell's run database.

Conventions (predeclared in docs/benchmark-protocol.md):

* ``None`` means *not applicable or not measured*; it is never written as 0. Example: token
  counts of a strategy that makes no model calls are ``None``; a rate whose denominator is
  zero is ``None``.
* Every rate is stored with its numerator and denominator (``*_num``/``*_den``).
* Holdout metrics are added only by batch finalization; development records never contain
  them.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter

from experimentlab.orchestration.contracts import ROLES
from experimentlab.orchestration.store import RunStore

AGENT_ACTORS = (*ROLES, "agent")

# Reporting classes of a non-accepted decision attempt (protocol section 9). The engine's own
# categories stay unchanged; this only groups them for the failure tables.
STRUCTURED = {"schema_invalid", "invalid_json", "empty_response", "truncated_response"}
INFERENCE = {"transport_error", "context_overflow"}
_PAYLOAD_TEXT = re.compile(
    r"invalid \S+ payload|invalid arguments|validation error|unknown tool|not permitted",
    re.IGNORECASE,
)
_DUPLICATE_TEXT = re.compile(r"\bduplicate\b|\brepeated tool call\b", re.IGNORECASE)
_HYPOTHESIS_TEXT = re.compile(r"\bhypothesis\b", re.IGNORECASE)
_EVIDENCE_TEXT = re.compile(r"\bevidence\b|\bcit(e|es|ed|ing)\b", re.IGNORECASE)

# The fine reporting classes, grouped into the two failure categories of protocol section 9.
STRUCTURED_CLASSES = {
    "invalid_structured_decision",  # malformed output: schema, JSON, empty, truncated
    "invalid_arguments",  # well-formed, but an argument is out of bounds or of a wrong type
    "duplicate_proposal",  # an experiment or tool call already made
    "unauthorized_action",  # a tool, role or routing the engine does not allow
    "invalid_semantic_decision",  # any other state rule
}
EVIDENCE_CLASSES = {"evidence_validation", "hypothesis_rule"}


def rejection_class(outcome: str, feedback: str | None) -> str:
    """The reporting class of one rejected decision attempt: invalid_structured_decision /
    invalid_arguments / duplicate_proposal / hypothesis_rule / evidence_validation /
    invalid_semantic_decision / unauthorized_action / model_inference / policy_error /
    interrupted. Engine rejections (``semantic_invalid``) are grouped by their message, in
    this order: argument validation, duplicates, the hypothesis rule, evidence/citations."""
    text = feedback or ""
    if outcome in STRUCTURED:
        return "invalid_structured_decision"
    if outcome in INFERENCE:
        return "model_inference"
    if outcome == "semantic_invalid":
        if _PAYLOAD_TEXT.search(text):
            return "invalid_arguments"
        if _DUPLICATE_TEXT.search(text):
            return "duplicate_proposal"
        if _HYPOTHESIS_TEXT.search(text):
            return "hypothesis_rule"
        if _EVIDENCE_TEXT.search(text):
            return "evidence_validation"
        return "invalid_semantic_decision"
    if outcome == "unauthorized":
        return "unauthorized_action"
    if outcome == "interrupted":
        return "interrupted"
    return "policy_error"


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _sum_or_none(values: list) -> float | None:
    vals = [v for v in values if v is not None]
    return round(sum(vals), 4) if vals else None


def development_record(store: RunStore) -> dict:
    """Engineering, decision and multi-agent metrics of a run (no holdout data)."""
    state = store.load_state()
    b = state.budget
    created = store.events(("run_created",))
    cpay = created[0]["payload"] if created else {}
    end = store.events(("run_terminated",))
    epay = end[-1]["payload"] if end else {}
    trials = store.trials(include_stale=True)
    cand = [t for t in trials if not t["is_baseline"]]
    status = Counter(t["status"] for t in cand)
    fit = [
        (t["result"] or {}).get("total_fit_seconds", 0.0)
        + (t["result"] or {}).get("total_predict_seconds", 0.0)
        for t in trials
        if t["result"]
    ]
    events = store.events()
    tool_calls = [e for e in events if e["kind"] == "tool_call"]
    agent_tool_calls = [e for e in tool_calls if e["actor"] in AGENT_ACTORS]
    attempts = store.attempts()
    llm = cpay.get("mode") == "local"
    inf = [a for a in attempts if a["inference"]]
    latencies = [a["latency_ms"] for a in attempts if a["latency_ms"] is not None]
    prompt_tok = [a["prompt_tokens"] for a in attempts]
    output_tok = [a["output_tokens"] for a in attempts]
    turns = Counter((a["role"], a["turn_message_id"], a["decision_event_id"]) for a in attempts)
    first = [a for a in attempts if a["attempt_no"] == 0]
    repairs = [a for a in attempts if a["attempt_no"] > 0]
    first_ok = sum(a["outcome"] == "accepted" for a in first)
    repair_ok = sum(a["outcome"] == "accepted" for a in repairs)
    rejected = store.events(("decision_rejected",))
    dup = sum("duplicate experiment" in (e["summary"] or "") for e in rejected)
    proposals = store.proposals()
    proposal_attempts = len(proposals) + dup
    messages = [e for e in events if e["kind"] == "message"]
    reviewer = Counter(e["message_type"] for e in messages if e["actor"] == "reviewer")
    reviews = reviewer["approval"] + reviewer["revision_request"] + reviewer["rejection"]
    handoffs = [
        e
        for e in messages
        if e["actor"] in ROLES and e["recipient"] in ROLES and e["actor"] != e["recipient"]
    ]
    revisions = [p for p in proposals if p["payload"].get("revision_of")]
    accepted = [a for a in attempts if a["outcome"] == "accepted"]
    per_role: dict[str, dict] = {}
    for role in sorted({a["role"] for a in attempts}):
        mine = [a for a in attempts if a["role"] == role]
        lat = [a["latency_ms"] for a in mine if a["latency_ms"] is not None]
        per_role[role] = {
            "decisions": len(mine),
            "prompt_tokens": _sum_or_none([a["prompt_tokens"] for a in mine]),
            "output_tokens": _sum_or_none([a["output_tokens"] for a in mine]),
            "median_latency_ms": round(statistics.median(lat), 1) if lat else None,
            "total_latency_s": round(sum(lat) / 1000, 3) if lat else None,
        }
    load_ms = [(a["inference"] or {}).get("load_ms") for a in inf]
    rejected_classes = [
        rejection_class(a["outcome"], a["feedback"])
        for a in attempts
        if a["outcome"] not in (None, "accepted", "interrupted")
    ]
    rejections = Counter(rejected_classes)
    resolutions = [
        r
        for e in events
        if e["kind"] in ("message", "tool_call")
        for r in (e["payload"].get("evidence_resolution") or [])
    ]
    feedback_changes = _changes_after_feedback(store, messages, proposals)
    budget_rec = epay.get("decision_budget") or {}
    return {
        "run_status": state.status,
        "termination_reason": state.termination_reason,
        "termination_detail": state.termination_detail,
        "completed": state.status == "COMPLETED",
        "early_stop": state.status == "COMPLETED"
        and state.termination_reason != "candidate_budget_exhausted",
        "mode": cpay.get("mode"),
        "strategy": cpay.get("strategy") or "multi_agent",
        "model": (cpay.get("model") or {}).get("model") if llm else None,
        "model_digest": (cpay.get("model") or {}).get("digest") if llm else None,
        "policies": cpay.get("policies"),
        "engine_active_seconds": round(b.active_seconds, 3),
        "training_seconds": round(sum(fit), 3),
        "inference_seconds": _sum_or_none([x / 1000 for x in latencies]) if llm else None,
        "model_load_seconds": _sum_or_none([x / 1000 for x in load_ms if x]) if llm else None,
        "candidate_attempts": b.candidate_trials_used,
        "candidate_limit": b.candidate_trials_limit,
        "successful_trials": status["completed"],
        "failed_trials": status["failed"],
        "interrupted_attempts": status["interrupted"],
        "baseline_trials": sum(t["is_baseline"] and t["status"] == "completed" for t in trials),
        "agent_tool_calls": len(agent_tool_calls),
        "engine_tool_calls": len(tool_calls) - len(agent_tool_calls),
        "training_runs": sum(t["status"] != "reserved" for t in trials),
        "decision_calls": b.decisions_used if attempts or llm else None,
        "decision_limit": b.decisions_limit,
        "decision_budget": budget_rec or None,
        "decision_turns": len(turns) if attempts else None,
        "prompt_tokens": _sum_or_none(prompt_tok) if llm else None,
        "output_tokens": _sum_or_none(output_tok) if llm else None,
        "total_tokens": (_sum_or_none(prompt_tok) or 0) + (_sum_or_none(output_tok) or 0)
        if llm and any(v is not None for v in prompt_tok + output_tok)
        else None,
        "token_reports_missing": sum(a["prompt_tokens"] is None for a in inf) if llm else None,
        "median_latency_ms": round(statistics.median(latencies), 1) if latencies else None,
        "first_attempt_valid_num": first_ok,
        "first_attempt_valid_den": len(first),
        "first_attempt_valid_rate": _rate(first_ok, len(first)),
        "repair_success_num": repair_ok,
        "repair_success_den": len(repairs),
        "repair_success_rate": _rate(repair_ok, len(repairs)),
        "invalid_decisions": b.invalid_decisions if attempts else None,
        "invalid_decision_rate": _rate(b.invalid_decisions, len(first)) if attempts else None,
        "rejected_attempts": len(rejected),
        "inference_calls": len(inf) if llm else None,
        "inference_failures": len(store.events(("inference_failed",))) if llm else None,
        "rejections_by_class": dict(sorted(rejections.items())) if attempts else None,
        "last_rejection_class": rejected_classes[-1] if rejected_classes else None,
        "structured_invalid_attempts": sum(rejections[c] for c in STRUCTURED_CLASSES)
        if attempts
        else None,
        "evidence_invalid_attempts": sum(rejections[c] for c in EVIDENCE_CLASSES)
        if attempts
        else None,
        "evidence_citations_resolved": sum("resolved_to" in r for r in resolutions)
        if attempts
        else None,
        "evidence_citations_not_resolved": sum("not_resolved" in r for r in resolutions)
        if attempts
        else None,
        "duplicate_proposals_num": dup,
        "duplicate_proposals_den": proposal_attempts,
        "duplicate_proposal_rate": _rate(dup, proposal_attempts) if attempts else None,
        "evidence_backed_num": sum(bool(a["evidence"]) for a in accepted),
        "evidence_backed_den": len(accepted),
        "evidence_backed_rate": _rate(sum(bool(a["evidence"]) for a in accepted), len(accepted)),
        # multi-agent coordination (None where the architecture has no such step)
        "agent_handoffs": len(handoffs)
        if cpay.get("strategy", "multi_agent") == "multi_agent"
        else None,
        "reviewer_approvals": reviewer["approval"] if reviews or _is_multi(cpay) else None,
        "reviewer_revision_requests": reviewer["revision_request"] if _is_multi(cpay) else None,
        "reviewer_rejections": reviewer["rejection"] if _is_multi(cpay) else None,
        "reviewer_reviews": reviews if _is_multi(cpay) else None,
        "reviewer_rejection_rate": _rate(
            reviewer["revision_request"] + reviewer["rejection"], reviews
        )
        if _is_multi(cpay)
        else None,
        "results_reviews": reviewer["review_result"] if _is_multi(cpay) else None,
        "revised_proposals": len(revisions) if _is_multi(cpay) else None,
        "successful_revisions": sum(p["status"] == "executed" for p in revisions)
        if _is_multi(cpay)
        else None,
        "experiment_changes_after_feedback": feedback_changes if _is_multi(cpay) else None,
        "per_role": per_role or None,
    }


def _is_multi(cpay: dict) -> bool:
    return (cpay.get("strategy") or "multi_agent") == "multi_agent"


def _changes_after_feedback(store: RunStore, messages: list[dict], proposals: list[dict]) -> int:
    """Executed proposals that answer reviewer feedback: a revision of a reviewed proposal, or
    the first proposal after a review_result / rejection that requested a change."""
    n = sum(1 for p in proposals if p["payload"].get("revision_of") and p["status"] == "executed")
    asks = [
        e["seq"]
        for e in messages
        if e["actor"] == "reviewer"
        and e["message_type"] in ("review_result", "rejection")
        and e["payload"].get("requested_change")
    ]
    if not asks:
        return n
    created = {
        e["event_id"]: e["seq"] for e in messages if e["message_type"] == "experiment_proposal"
    }
    for seq in asks:
        later = sorted(
            (created.get(p["created_event_id"], 0), p)
            for p in proposals
            if created.get(p["created_event_id"], 0) > seq and not p["payload"].get("revision_of")
        )
        if later and later[0][1]["status"] == "executed":
            n += 1
    return n


def selection_record(store: RunStore) -> dict:
    """The locked CV selection (no holdout)."""
    fin = store.finalization()
    if fin is None or fin["selection"] is None:
        return {"selection_locked": False, "selection_error": (fin or {}).get("error")}
    sel = fin["selection"]
    logistic = next(
        (
            c
            for c in sel.get("baseline_comparison") or []
            if c.get("family") == "logistic_regression"
        ),
        None,
    )
    return {
        "selection_locked": True,
        "selection_sha256": fin["selection_sha256"],
        "selected_trial_id": sel["selected_trial_id"],
        "selected_family": sel["selected"]["family"],
        "selected_is_baseline": sel["selected"].get("kind") == "baseline",
        "selected_spec": sel["selected"]["spec"],
        "cv_macro_f1": sel["selected"]["mean_macro_f1"],
        "cv_macro_f1_sd": sel["selected"]["std_macro_f1"],
        "cv_fold_macro_f1": sel["selected"]["fold_macro_f1"],
        "cv_minus_logistic_baseline": logistic["selected_minus_baseline"] if logistic else None,
        "logistic_baseline_cv_macro_f1": logistic["baseline_mean_macro_f1"] if logistic else None,
        "eligible_trials": len(sel["eligible"]),
        "agent_recommendation_agrees": (sel.get("agent_recommendation") or {}).get(
            "agrees_with_selection"
        ),
    }


def holdout_record(store: RunStore) -> dict:
    fin = store.finalization()
    if fin is None or fin["status"] != "finalized" or not fin["metrics"]:
        return {"finalized": False}
    m = fin["metrics"]
    h = m["holdout"]
    pc = h["per_class"]
    neg, pos = h["negative_label"], h["positive_label"]
    return {
        "finalized": True,
        "holdout_rows": h["n_rows"],
        "holdout_macro_f1": h["macro_f1"],
        "holdout_macro_f1_bootstrap_95": h["macro_f1_bootstrap_95"],
        "holdout_accuracy": h["accuracy"],
        "holdout_balanced_accuracy": h["balanced_accuracy"],
        "holdout_roc_auc": h["roc_auc"],
        "holdout_average_precision": h["average_precision"],
        "holdout_f1_negative": pc[neg]["f1"],
        "holdout_f1_positive": pc[pos]["f1"],
        "holdout_minus_cv_macro_f1": m["holdout_minus_cv_macro_f1"],
        "holdout_evaluations": fin["holdout_evaluations_completed"],
        "undefined_metrics": h.get("undefined") or None,
    }
