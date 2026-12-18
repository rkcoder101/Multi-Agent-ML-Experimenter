"""Central tool registry. Each tool declares its name, description, input and output
schemas, authorised roles, resource notes and handler.

Tools only read run state or call Phase 2 code. No tool accepts a file path, code, SQL or
a shell string, and none can reach the holdout. ``train_model`` is *gated*: policies cannot
call it directly. The engine runs it for the designer only after a reviewer approval.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from experimentlab.data.audit import leakage_signals
from experimentlab.orchestration.context import RunContext
from experimentlab.orchestration.contracts import CHOICES_BY_CODE
from experimentlab.orchestration.store import RunStore


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class NoArgs(_Args):
    pass


class CompareArgs(_Args):
    trial_a: str = Field(pattern=r"^T\d{2,}$")
    trial_b: str = Field(pattern=r"^T\d{2,}$")


class TrainArgs(_Args):
    proposal_id: str = Field(pattern=r"^P\d{2,}$")


class ProfileOut(_Args):
    available: bool
    n_rows: int = 0
    class_counts: dict[str, int] = Field(default_factory=dict)
    columns: list[dict[str, Any]] = Field(default_factory=list)


class FindingsOut(_Args):
    findings: list[dict[str, Any]]


class TrialsOut(_Args):
    trials: list[dict[str, Any]]


class CompareOut(_Args):
    trial_a: str
    trial_b: str
    mean_diff: float
    fold_diffs: list[float]
    wins_a: int
    n_folds: int
    std_a: float
    std_b: float


@dataclass
class ToolEnv:
    ctx: RunContext
    store: RunStore


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    roles: frozenset[str]
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    handler: Callable[[ToolEnv, Any], dict]
    gated: bool = False
    resources: str = "cheap, read-only"


class ToolError(ValueError):
    pass


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def allowed(self, role: str) -> list[str]:
        return sorted(n for n, t in self._tools.items() if role in t.roles and not t.gated)

    def permission_matrix(self) -> dict[str, list[str]]:
        return {n: sorted(t.roles) for n, t in sorted(self._tools.items())}

    def run(self, name: str, env: ToolEnv, raw_args: dict) -> dict:
        tool = self._tools[name]
        args = tool.input_model.model_validate(raw_args)
        return tool.output_model.model_validate(tool.handler(env, args)).model_dump(mode="json")


# ----------------------------------------------------------------------------- helpers


def trial_summaries(store: RunStore, plan_id: str | None, with_folds: bool) -> list[dict]:
    out = []
    for t in store.trials(plan_id=plan_id):
        r = t["result"] or {}
        item = {
            "trial_id": t["trial_id"],
            "family": t["spec"]["family"],
            "name": t["spec"].get("name", ""),
            "spec_id": t["spec_id"],
            "status": t["status"],
            "is_baseline": bool(t["is_baseline"]),
            "proposal_id": t["proposal_id"],
            "mean_macro_f1": r.get("mean_macro_f1"),
            "std_macro_f1": r.get("std_macro_f1"),
            "failure_reason": r.get("failure_reason"),
        }
        if with_folds:
            item["spec"] = {k: v for k, v in t["spec"].items() if k != "name"}
            item["fold_macro_f1"] = [round(f["macro_f1"], 4) for f in r.get("folds", [])]
            # a count only: column names are not part of the designer/reviewer views
            item["n_excluded_features"] = len(
                {c for f in r.get("folds", []) for c in f.get("excluded_features", {})}
            )
        out.append(item)
    return out


# ----------------------------------------------------------------------------- handlers


def _inspect_profile(env: ToolEnv, _args) -> dict:
    p = env.ctx.profile
    if p is None:
        return {"available": False}
    cols = [
        {
            "column_id": c.column_id,
            "name": c.name,
            "role": c.role,
            "missing_fraction": c.missing_fraction,
            "n_unique": c.n_unique,
        }
        for c in p.columns
    ]
    return {"available": True, "n_rows": p.n_rows, "class_counts": p.class_counts, "columns": cols}


def _scan_data_risks(env: ToolEnv, _args) -> dict:
    """Persist findings for the current spec version (idempotent) and return them."""
    ctx, store = env.ctx, env.store
    existing = store.findings(ctx.spec_version)
    if existing:
        return {"findings": [_agent_finding(f) for f in existing]}

    raw: list[tuple[str, str, str | None, dict, str]] = []
    for issue in ctx.eligibility.issues:  # all-rows, pre-split: agents get code/column only
        if issue.severity in ("clarify", "warning"):
            raw.append(
                (issue.code, issue.severity, issue.column, {"scope": "all_rows"}, issue.message)
            )
    for issue in ctx.dev_issues:  # development rows only
        detail = {"scope": "development_rows", **issue.details, "message": issue.message}
        raw.append((issue.code, issue.severity, issue.column, detail, issue.message))
    if ctx.ready:
        confirmed = set(ctx.spec.confirmed_features)
        for s in leakage_signals(ctx.dev, ctx.plan, confirmed):
            msg = (
                f"a one-split model on this column alone reaches CV macro F1 "
                f"{s['stump_macro_f1']:.3f} on development folds"
                + ("; its name suggests a post-outcome field" if s["post_outcome_name"] else "")
            )
            detail = {"scope": "development_folds", **s, "message": msg}
            raw.append(("possible_leakage", s["severity"], s["column"], detail, msg))
    found = [
        store.add_finding(ctx.spec_version, code, sev, col, detail, human)
        for code, sev, col, detail, human in raw
    ]
    return {
        "findings": [
            _agent_finding(f) for f in store.findings(ctx.spec_version) if f["finding_id"] in found
        ]
    }


def _agent_finding(f: dict) -> dict:
    detail = f["detail"]
    if detail.get("scope") == "all_rows":
        detail = {"scope": "all_rows"}  # counts include holdout rows: withheld from agents
    return {
        "finding_id": f["finding_id"],
        "code": f["code"],
        "severity": f["severity"],
        "column": f["column_name"],
        "detail": detail,
        "choices": list(CHOICES_BY_CODE.get(f["code"], ())),
    }


def _list_trials(env: ToolEnv, _args) -> dict:
    plan_id = env.ctx.plan.plan_id if env.ctx.plan else None
    return {"trials": trial_summaries(env.store, plan_id, with_folds=True)}


def _compare_trials(env: ToolEnv, args: CompareArgs) -> dict:
    a, b = env.store.trial(args.trial_a), env.store.trial(args.trial_b)
    for tid, t in ((args.trial_a, a), (args.trial_b, b)):
        if t is None or t["status"] != "completed" or t["stale"]:
            raise ToolError(f"{tid} is not a completed, current trial")
    if a["feature_plan_id"] != b["feature_plan_id"]:
        raise ToolError("trials use different feature plans; not comparable")
    fa = [f["macro_f1"] for f in a["result"]["folds"]]
    fb = [f["macro_f1"] for f in b["result"]["folds"]]
    diffs = [round(x - y, 6) for x, y in zip(fa, fb, strict=True)]  # same folds: paired
    return {
        "trial_a": args.trial_a,
        "trial_b": args.trial_b,
        "mean_diff": round(float(np.mean(diffs)), 6),
        "fold_diffs": diffs,
        "wins_a": int(sum(d > 0 for d in diffs)),
        "n_folds": len(diffs),
        "std_a": a["result"]["std_macro_f1"],
        "std_b": b["result"]["std_macro_f1"],
    }


def _train_model_gated(_env: ToolEnv, _args) -> dict:
    raise ToolError("train_model runs only through the engine after reviewer approval")


def default_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        Tool(
            "inspect_profile",
            "Column roles and summary statistics of development rows (opaque column ids).",
            frozenset({"auditor"}),  # the only role that reasons about individual columns
            NoArgs,
            ProfileOut,
            _inspect_profile,
        )
    )
    reg.register(
        Tool(
            "scan_data_risks",
            "Validation findings plus per-fold single-column leakage signals; persists "
            "findings as evidence ids F01, F02, ...",
            frozenset({"auditor"}),
            NoArgs,
            FindingsOut,
            _scan_data_risks,
            resources="one stump per column per fold (seconds at most)",
        )
    )
    reg.register(
        Tool(
            "list_trials",
            "Trials for the current feature plan with per-fold macro F1.",
            frozenset({"supervisor", "designer", "reviewer"}),
            NoArgs,
            TrialsOut,
            _list_trials,
        )
    )
    reg.register(
        Tool(
            "compare_trials",
            "Paired per-fold macro-F1 differences of two completed trials (same folds).",
            frozenset({"supervisor", "reviewer"}),
            CompareArgs,
            CompareOut,
            _compare_trials,
        )
    )
    reg.register(
        Tool(
            "train_model",
            "Cross-validate an approved proposal on the frozen development folds.",
            frozenset({"designer"}),
            TrainArgs,
            TrialsOut,
            _train_model_gated,
            gated=True,
            resources="consumes 1 candidate trial; reserved before execution",
        )
    )
    return reg
