"""Role-specific observations: each agent sees only what its job needs.

- supervisor: objective, budgets, audit status, trial summaries (no folds), latest
  message. Never column details.
- auditor: dev-row profile via tools, finding codes, task-spec column roles, human
  answers. Never trials or scores.
- designer: data shape (dev rows), trials with fold scores, its proposals and feedback.
  Never column-level data.
- reviewer: the proposal under review, trials with fold scores, all proposals. Never
  column-level data.

No view includes holdout rows or holdout-derived numbers. Pre-split eligibility counts
(computed on all rows) are withheld; agents see only their codes.
"""

from __future__ import annotations

import json

from experimentlab.orchestration.context import RunContext
from experimentlab.orchestration.contracts import AgentMessage, AgentObservation, RunState
from experimentlab.orchestration.store import RunStore
from experimentlab.orchestration.tools import _agent_finding, trial_summaries


def _budget_view(state: RunState, needs: dict | None = None) -> dict:
    b = state.budget
    return {
        "decisions_remaining": b.decisions_remaining,
        "candidate_trials_remaining": b.candidate_trials_remaining,
        "allocation_remaining": b.allocation_remaining,
        "revision_requests": b.revision_requests,
        "escalations": b.escalations,
    } | (needs or {})


def reserve_inputs(ctx: RunContext, store: RunStore) -> tuple[bool, bool]:
    """(a completed eligible candidate exists, an engine comparison involving a candidate
    exists): the two facts the stage-aware reserve depends on (budget_rules.py)."""
    from experimentlab.orchestration.evidence import comparisons, compatibility, eligible_trials

    if not ctx.ready:
        return False, False
    versions = json.loads(store.run_row()["versions_json"])
    eligible = eligible_trials(store, compatibility(ctx, ctx.config, versions))
    kinds = {c.trial_id: c.is_baseline for c in eligible}
    has_candidate = any(not c.is_baseline for c in eligible)
    has_comparison = any(
        not (kinds.get(c["trial_a"]) and kinds.get(c["trial_b"]))
        for c in comparisons(store, eligible)
    )
    return has_candidate, has_comparison


def decision_needs(ctx: RunContext, store: RunStore, state: RunState, workflow=None) -> dict:
    from experimentlab.orchestration import budget_rules as br

    has_candidate, has_comparison = reserve_inputs(ctx, store)
    return br.budget_view(
        workflow or br.MULTI_AGENT,
        remaining=state.budget.decisions_remaining,
        has_candidate=has_candidate,
        has_comparison=has_comparison,
    )


def _audit_clear(store: RunStore, spec_version: int) -> bool:
    for e in reversed(store.events(("message",))):
        if e["message_type"] == "findings":
            return (
                e["payload"].get("status") == "clear"
                and e["payload"].get("spec_version") == spec_version
            )
    return False


def scan_done(store: RunStore, spec_version: int) -> bool:
    """True once scan_data_risks succeeded for this task-spec version."""
    return any(
        e["payload"].get("tool") == "scan_data_risks"
        and e["payload"].get("ok")
        and e["payload"].get("spec_version") == spec_version
        for e in store.events(("tool_result",))
    )


def _engine_facts(ctx: RunContext, store: RunStore, plan_id: str | None, with_folds: bool) -> dict:
    """Deterministic facts shared with the supervisor and reviewer (development CV only):
    the eligible-trial ranking, engine-computed comparisons and the latest results review.
    Agents cite these ids instead of restating numbers."""
    from experimentlab.orchestration.evidence import (
        comparisons,
        compatibility,
        eligible_trials,
        evidence_state,
        latest_review,
        ranking_view,
        review_is_current,
    )

    versions = json.loads(store.run_row()["versions_json"])
    eligible = eligible_trials(store, compatibility(ctx, ctx.config, versions))
    state = evidence_state(eligible, plan_id)
    last = latest_review(store)
    return {
        "ranking": ranking_view(eligible, ctx.config.selection.tolerance),
        "comparisons": [
            {
                k: c[k]
                for k in (
                    "comparison_id",
                    "trial_a",
                    "trial_b",
                    "mean_diff",
                    "wins_a",
                    "n_folds",
                    "std_a",
                    "std_b",
                    "fold_diffs",
                )
                if with_folds or k != "fold_diffs"
            }
            for c in comparisons(store, eligible)
        ],
        "last_review": None
        if last is None
        else {
            "event_id": last["event_id"],
            "verdict": last["payload"].get("verdict"),
            "best_trial": last["payload"].get("best_trial"),
        },
        "results_review_current": review_is_current(store, state) is not None,
    }


def build_observation(
    role: str,
    ctx: RunContext,
    store: RunStore,
    state: RunState,
    inbox: tuple[AgentMessage, ...],
    last_error: str | None = None,
) -> AgentObservation:
    plan_id = ctx.plan.plan_id if ctx.plan else None
    view: dict = {
        "objective": f"maximise development-CV macro F1 for binary target "
        f"'{ctx.spec.target_column}' (positive = {ctx.spec.positive_label!r})",
        "task_spec_version": ctx.spec_version,
        "data_ready": ctx.ready,
    }
    if role == "supervisor":
        trials = trial_summaries(store, plan_id, with_folds=False)
        view |= {
            "audit_clear": _audit_clear(store, ctx.spec_version),
            "open_human_requests": len(store.human_requests("open")),
            "trials": trials,
        } | _engine_facts(ctx, store, plan_id, with_folds=False)
    elif role == "auditor":
        view |= {
            "eligibility": [
                {"code": i.code, "severity": i.severity, "column": i.column}
                for i in ctx.eligibility.issues
            ],
            "declared_exclusions": ctx.spec.declared_exclusions,
            "confirmed_features": list(ctx.spec.confirmed_features),
            "findings": [_agent_finding(f) for f in store.findings(ctx.spec_version)],
            "setup_error": ctx.setup_error.code if ctx.setup_error else None,
            "scan_done": scan_done(store, ctx.spec_version),
            "columns": [dict(c) for c in ctx.columns],
            "answered_requests": [
                {"request_id": r["request_id"], "answers": r["answers"]}
                for r in store.human_requests("answered")
            ],
        }
    elif role == "designer":
        dev = ctx.dev
        view |= {
            "dev_rows": len(dev.y) if dev is not None else 0,
            "minority_share": round(float(min(dev.y.mean(), 1 - dev.y.mean())), 4)
            if dev is not None
            else None,
            "n_numeric": len(ctx.plan.numeric) if ctx.plan else 0,
            "n_categorical": len(ctx.plan.categorical) if ctx.plan else 0,
            "trials": trial_summaries(store, plan_id, with_folds=True),
            "proposals": [
                {
                    "proposal_id": p["proposal_id"],
                    "spec_id": p["spec_id"],
                    "status": p["status"],
                    "rationale": p["payload"]["rationale"],
                    "spec": p["payload"]["spec"],
                }
                for p in store.proposals(plan_id)
            ],
        }
    elif role == "reviewer":
        view |= {
            "trials": trial_summaries(store, plan_id, with_folds=True),
            "proposals": [
                {
                    "proposal_id": p["proposal_id"],
                    "lineage_id": p["lineage_id"],
                    "revision": p["revision"],
                    "status": p["status"],
                    "payload": p["payload"],
                }
                for p in store.proposals(plan_id)
            ],
        } | _engine_facts(ctx, store, plan_id, with_folds=True)
    else:  # pragma: no cover - roles are a closed set
        raise ValueError(role)
    return AgentObservation(
        run_id=state.run_id,
        role=role,
        stage=state.stage,
        inbox=inbox,
        view=view,
        memory=store.memory(role),
        budget=_budget_view(state, decision_needs(ctx, store, state)),
        last_error=last_error,
    )
