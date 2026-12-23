"""Per-role, per-situation action menus: what the model may choose *this turn*, the JSON
schema that constrains its output, a Pydantic model that re-validates it, and the mapping
from a chosen action to an ``AgentDecision``.

Division of labour:

* This module filters actions by *preconditions the engine also enforces* (e.g. design
  needs a clear audit, a revision request needs revision headroom). It never ranks actions,
  never applies thresholds and never decides for the model.
* Validation here covers levels 1-2 (JSON syntax and schema: types, enums, required fields).
  Levels 3-4 (semantics: bounds, duplicates, ids, budgets; authorization: role, tool,
  routing) stay in the engine, which treats every decision as untrusted.
* Protocol rule: the supervisor's judgement stop ``insufficient_improvement`` is offered only
  in reply to a reviewer ``review_result`` (budget stops are always available when true).
* Deterministic glue, documented and recorded: ``revision_of`` is set from the revision
  request being answered; an auditor ``ask_human`` always includes every blocking
  ("clarify") finding; ``report_clear`` cites all current findings.

The output is a flat JSON object. Every property is required and nullable, so the model
writes fields in a fixed order (action, action fields, summary, evidence) and uses null for
fields of actions it did not choose.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from experimentlab.config import AppConfig
from experimentlab.orchestration.budget_rules import MULTI_AGENT, physical_minimum
from experimentlab.orchestration.contracts import AgentDecision, AgentObservation, ToolCall
from experimentlab.orchestration.errors import InvalidDecision
from experimentlab.orchestration.evidence import hypothesis_problem

SCHEMA_VERSION = "p6-schema-v3"

REQUESTED_CHANGES = ["simpler", "reduce_variance", "controlled_comparison", "different_family"]
VERDICTS = ["continue", "recommend_stop", "improvement_not_supported", "high_variance"]
SUMMARY_MAX = 300


# ----------------------------------------------------------------------------- fields


@dataclass(frozen=True)
class FieldDef:
    kind: str  # string | integer | number | enum | id_enum | string_list | id_list
    doc: str
    minimum: float | None = None
    maximum: float | None = None
    values: tuple[str, ...] = ()  # for enum


FIELDS: dict[str, FieldDef] = {
    # supervisor
    "allocated_trials": FieldDef("integer", "candidate trials to allocate", 1),
    "requested_change": FieldDef("enum", "change requested", values=tuple(REQUESTED_CHANGES)),
    "guidance": FieldDef("string", "short guidance for the recipient"),
    "trial_a": FieldDef("id_enum", "first trial id"),
    "trial_b": FieldDef("id_enum", "second trial id"),
    "stop_reason": FieldDef("enum", "why the run stops"),
    "best_trial": FieldDef("id_enum", "best supported trial id"),
    # auditor
    "finding_ids": FieldDef("id_list", "finding ids for the human"),
    "note": FieldDef("string", "short note on non-blocking findings"),
    "detail": FieldDef("string", "short explanation"),
    # designer
    "family": FieldDef("enum", "model family", values=("logistic_regression", "random_forest")),
    "alpha": FieldDef("number", "logistic regularisation strength", 0.001, 1000),
    "class_weight": FieldDef("enum", "class weighting", values=("balanced", "balanced_subsample")),
    "n_estimators": FieldDef("integer", "forest size", 10, 500),
    "max_depth": FieldDef("integer", "forest max depth", 1, 32),
    "min_samples_leaf": FieldDef("integer", "forest min leaf size", 1, 50),
    "max_features": FieldDef("enum", "forest features per split", values=("sqrt", "log2")),
    "hypothesis": FieldDef(
        "string", "one testable sentence of at least 6 words: the expected effect and why"
    ),
    "rationale": FieldDef("string", "label of at most five words"),
    "success_criterion": FieldDef("string", "measurable outcome"),
    "builds_on": FieldDef("id_enum", "trial id this extends"),
    # reviewer
    "reasons": FieldDef("string_list", "one to three concrete reasons"),
    "verdict": FieldDef("enum", "results verdict", values=tuple(VERDICTS)),
    "tests": FieldDef("string", "what this experiment tests, one sentence"),
    "comparison_id": FieldDef("id_enum", "engine comparison id the verdict rests on"),
}

RF_FIELDS = ("n_estimators", "max_depth", "min_samples_leaf", "max_features")


@dataclass
class Option:
    name: str
    description: str
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    build: Callable[[dict], AgentDecision] | None = None

    @property
    def fields(self) -> tuple[str, ...]:
        return self.required + self.optional


@dataclass
class Situation:
    """The action menu for one decision, plus the dynamic enumerations it uses."""

    role: str
    options: list[Option]
    enums: dict[str, list[str]] = field(default_factory=dict)  # field -> allowed values
    evidence_ids: list[str] = field(default_factory=list)
    limits: dict[str, tuple[float, float]] = field(default_factory=dict)  # field -> bounds
    notes: list[str] = field(default_factory=list)  # deterministic glue applied (recorded)

    # ---------------------------------------------------------------- schema
    def field_names(self) -> list[str]:
        out: list[str] = []
        for o in self.options:
            out += [f for f in o.fields if f not in out]
        return out

    def _values(self, name: str) -> list[str]:
        return self.enums.get(name, list(FIELDS[name].values))

    def _bounds(self, name: str) -> tuple[float | None, float | None]:
        fd = FIELDS[name]
        lo, hi = self.limits.get(name, (fd.minimum, fd.maximum))
        return lo, hi

    def _prop(self, name: str) -> dict:
        fd = FIELDS[name]
        if fd.kind in ("enum", "id_enum"):
            values = self._values(name)
            return {"enum": [*values, None]} if values else {"type": "null"}
        if fd.kind in ("string_list", "id_list"):
            items = {"type": "string"}
            if fd.kind == "id_list":
                values = self._values(name)
                if not values:
                    return {"type": "null"}
                items = {"enum": values}
            return {"type": ["array", "null"], "items": items, "minItems": 1, "maxItems": 5}
        prop: dict[str, Any] = {"type": [fd.kind, "null"]}
        lo, hi = self._bounds(name)
        if lo is not None:
            prop["minimum"] = lo
        if hi is not None:
            prop["maximum"] = hi
        return prop

    def json_schema(self) -> dict:
        props: dict[str, Any] = {"action": {"enum": [o.name for o in self.options]}}
        for name in self.field_names():
            props[name] = self._prop(name)
        props["summary"] = {"type": "string"}
        evidence: dict[str, Any] = {"type": "array", "maxItems": 8}
        if self.evidence_ids:
            evidence |= {"items": {"enum": self.evidence_ids}, "minItems": 1}
        else:
            evidence["maxItems"] = 0
        props["evidence"] = evidence
        return {
            "type": "object",
            "properties": props,
            "required": list(props),
            "additionalProperties": False,
        }

    def schema_hash(self) -> str:
        text = json.dumps(self.json_schema(), sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    # ---------------------------------------------------------------- parsing
    def _py_type(self, name: str) -> Any:
        fd = FIELDS[name]
        if fd.kind in ("enum", "id_enum"):
            values = self._values(name)
            return (Literal[tuple(values)] | None) if values else None
        if fd.kind == "string_list":
            return list[str] | None
        if fd.kind == "id_list":
            values = self._values(name)
            return (list[Literal[tuple(values)]] | None) if values else None
        return {"string": str, "integer": int, "number": float}[fd.kind] | None

    def model(self) -> type[BaseModel]:
        """Pydantic mirror of ``json_schema`` (types and enums only; the engine checks bounds)."""
        fields: dict[str, Any] = {
            "action": (Literal[tuple(o.name for o in self.options)], ...),
        }
        for name in self.field_names():
            fields[name] = (self._py_type(name), None)
        ev = Literal[tuple(self.evidence_ids)] if self.evidence_ids else str
        fields["summary"] = (str, ...)
        fields["evidence"] = (list[ev], ...)
        return create_model(
            f"Decision_{self.role}",
            __config__=ConfigDict(extra="forbid"),
            **fields,
        )

    def parse(self, data: Any) -> tuple[Option, dict]:
        """Validate parsed JSON against the schema (level 2). Raises InvalidDecision."""
        if not isinstance(data, dict):
            raise InvalidDecision("schema_invalid", "the reply must be a JSON object")
        try:
            out = self.model().model_validate(data).model_dump()
        except ValidationError as exc:
            raise InvalidDecision("schema_invalid", _validation_text(exc)) from None
        option = next(o for o in self.options if o.name == out["action"])
        missing = [f for f in option.required if out.get(f) in (None, "", [])]
        if missing:
            raise InvalidDecision(
                "schema_invalid", f"action {option.name!r} requires non-null {missing}"
            )
        if not out["summary"].strip():
            raise InvalidDecision("schema_invalid", "summary must not be empty")
        if self.evidence_ids and not out["evidence"]:
            raise InvalidDecision("schema_invalid", "cite at least one evidence id")
        return option, out


def _validation_text(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors()[:4]:
        loc = ".".join(str(x) for x in err["loc"]) or "<root>"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)[:300]


# ----------------------------------------------------------------------------- helpers


def trim(text: str | None, limit: int) -> str:
    """Shorten free text at a word boundary (display fields only)."""
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    cut = text[: limit - 1].rsplit(" ", 1)[0]
    return cut + "…"


def _evidence(out: dict) -> tuple[str, ...]:
    return tuple(dict.fromkeys(out["evidence"]))[:8]


def message(out: dict, recipient: str, mtype: str, payload: dict, memory=None) -> AgentDecision:
    return AgentDecision(
        kind="message",
        recipient=recipient,
        message_type=mtype,
        payload=payload,
        summary=trim(out["summary"], SUMMARY_MAX),
        evidence=_evidence(out),
        memory_update=memory or {},
    )


def tool(out: dict, name: str, args: dict, memory=None) -> AgentDecision:
    return AgentDecision(
        kind="tool",
        tool_call=ToolCall(tool=name, arguments=args),
        summary=trim(out["summary"], SUMMARY_MAX),
        evidence=_evidence(out),
        memory_update=memory or {},
    )


def _drop_none(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None}


def _last(obs: AgentObservation):
    return obs.inbox[-1] if obs.inbox else None


def _completed_ids(trials: list[dict]) -> list[str]:
    return [t["trial_id"] for t in trials if t["status"] == "completed"]


def _nameable_best(v: dict, done: list[str]) -> list[str]:
    """Trials a best_trial claim may name without contradicting the engine's measured
    ranking (selection.claim_problem). Older views without a ranking fall back to all."""
    ranking = v.get("ranking")
    if ranking is None:
        return done
    return [r["trial_id"] for r in ranking if r.get("may_be_named_best")]


# ----------------------------------------------------------------------------- roles


def supervisor_situation(obs: AgentObservation, config: AppConfig) -> Situation:
    v, b = obs.view, obs.budget
    last = _last(obs)
    lt = last.message_type if last else None
    trials = v.get("trials", [])
    done = _completed_ids(trials)
    candidates_done = [
        t["trial_id"] for t in trials if t["status"] == "completed" and not t["is_baseline"]
    ]
    remaining = int(b.get("candidate_trials_remaining", 0))
    sit = Situation(
        "supervisor",
        [],
        enums={"trial_a": done, "trial_b": done, "best_trial": _nameable_best(v, done)},
    )

    if not v.get("audit_clear"):
        sit.options.append(
            Option(
                "delegate_audit",
                "ask the data auditor to audit the current task specification",
                optional=("guidance",),
                build=lambda o: message(
                    o,
                    "auditor",
                    "delegate_task",
                    _drop_none({"task": "audit", "guidance": o["guidance"]}),
                ),
            )
        )
    if (
        v.get("audit_clear")
        and v.get("data_ready")
        and not v.get("open_human_requests")
        and remaining > 0
        and int(b.get("decisions_remaining", 0)) >= physical_minimum(MULTI_AGENT)
    ):
        sit.limits["allocated_trials"] = (1, remaining)
        sit.options.append(
            Option(
                "delegate_design",
                f"allocate 1 to {remaining} candidate trials to the designer",
                required=("allocated_trials",),
                optional=("requested_change", "guidance"),
                build=lambda o: message(
                    o,
                    "designer",
                    "delegate_task",
                    _drop_none(
                        {
                            "task": "design",
                            "allocated_trials": o["allocated_trials"],
                            "requested_change": o["requested_change"],
                            "guidance": trim(o["guidance"], 300) or None,
                        }
                    ),
                ),
            )
        )
    if candidates_done and not v.get("results_review_current"):
        # Not offered again for unchanged evidence (the engine rejects such a repeat).
        sit.options.append(
            Option(
                "request_results_review",
                "ask the independent reviewer to judge the results so far",
                optional=("guidance",),
                build=lambda o: message(
                    o,
                    "reviewer",
                    "delegate_task",
                    _drop_none(
                        {"task": "review_results", "guidance": trim(o["guidance"], 300) or None}
                    ),
                ),
            )
        )
    if len(done) >= 2:
        sit.options.append(_compare_option())

    reasons: list[str] = []
    if lt == "review_result":
        reasons.append("reviewer_recommended_stop")
    if lt == "rejection":
        reasons.append("unresolved_disagreement")
    if lt == "failure":
        # "no eligible experiments" is the designer's report, never an engine hand-back after
        # another role's invalid output, and never true once the candidate budget is used up
        if last.sender == "designer" and remaining > 0:
            reasons.append("no_eligible_experiments")
        reasons.append("unrecoverable_failure")
    if remaining <= 0:
        reasons.append("candidate_budget_exhausted")
    left = int(b.get("decisions_remaining", 0))
    if left <= 0:
        reasons.append("decision_budget_exhausted")
    elif left < int(b.get("decisions_needed_for_next_experiment", 0)):
        reasons.append("insufficient_decision_budget")  # engine-computed reserve
    if candidates_done and lt == "review_result":
        # Protocol rule: a stop on a *judgement* (not a budget) follows an independent
        # results review. The supervisor still decides whether and when to ask for one.
        reasons.append("insufficient_improvement")
    if not sit.options and not reasons:
        reasons.append("unrecoverable_failure")
    if reasons:
        sit.enums["stop_reason"] = reasons
        sit.options.append(
            Option(
                "stop",
                "end the run (reason must be true; best_trial is the best supported trial)",
                required=("stop_reason",),
                optional=("best_trial",),
                build=lambda o: message(
                    o,
                    "engine",
                    "completion",
                    {"reason": o["stop_reason"], "best_trial": o["best_trial"]},
                ),
            )
        )
    return sit


def _compare_option() -> Option:
    return Option(
        "compare_trials",
        "tool: paired per-fold macro-F1 differences of two completed trials",
        required=("trial_a", "trial_b"),
        build=lambda o: tool(
            o, "compare_trials", {"trial_a": o["trial_a"], "trial_b": o["trial_b"]}
        ),
    )


def auditor_situation(obs: AgentObservation, config: AppConfig) -> Situation:
    v, mem = obs.view, obs.memory
    version = v["task_spec_version"]
    findings = v.get("findings", [])
    clarify = [f["finding_id"] for f in findings if f["severity"] == "clarify"]
    warnings = [
        f["finding_id"]
        for f in findings
        if f["severity"] == "warning" and f.get("choices") and not v.get("answered_requests")
    ]
    by_id = {f["finding_id"]: f for f in findings}
    sit = Situation("auditor", [])

    if not v.get("scan_done"):
        sit.options.append(
            Option(
                "scan_data_risks",
                "tool: run the validation and leakage scan for this task-spec version",
                build=lambda o: tool(o, "scan_data_risks", {}),
            )
        )
    if v.get("data_ready") and mem.get("inspected_version") != version:
        sit.options.append(
            Option(
                "inspect_profile",
                "tool: development-row profile (class counts, per-column statistics)",
                build=lambda o: tool(
                    o, "inspect_profile", {}, memory={"inspected_version": version}
                ),
            )
        )
    if v.get("scan_done") and (clarify or warnings):
        sit.enums["finding_ids"] = clarify + warnings

        def ask(o: dict) -> AgentDecision:
            chosen = list(dict.fromkeys([*clarify, *(o["finding_ids"] or [])]))
            added = [f for f in clarify if f not in (o["finding_ids"] or [])]
            if added:
                sit.notes.append(f"blocking findings added to the question: {added}")
            questions = [{"finding_id": f, "choices": by_id[f]["choices"]} for f in chosen]
            return message(o, "human", "human_clarification_request", {"questions": questions})

        sit.options.append(
            Option(
                "ask_human",
                "ask the human to decide findings (all 'clarify' findings are always included)",
                required=("finding_ids",),
                build=ask,
            )
        )
    if v.get("scan_done") and not clarify and not v.get("setup_error"):
        sit.options.append(
            Option(
                "report_clear",
                "tell the supervisor nothing blocks training",
                optional=("note",),
                build=lambda o: message(
                    o,
                    "supervisor",
                    "findings",
                    {
                        "status": "clear",
                        "finding_ids": list(by_id),
                        "note": trim(o["note"], 300),
                    },
                ),
            )
        )
    if v.get("setup_error") or (v.get("scan_done") and not v.get("data_ready") and not clarify):
        sit.options.append(
            Option(
                "report_failure",
                "tell the supervisor the audit cannot proceed",
                required=("detail",),
                build=lambda o: message(
                    o,
                    "supervisor",
                    "failure",
                    {"reason": "cannot_proceed", "detail": trim(o["detail"], 300)},
                ),
            )
        )
    if not sit.options:  # e.g. a human answer arrived but the scan already ran: nothing left
        sit.options.append(
            Option(
                "report_failure",
                "tell the supervisor the audit cannot proceed",
                required=("detail",),
                build=lambda o: message(
                    o,
                    "supervisor",
                    "failure",
                    {"reason": "cannot_proceed", "detail": trim(o["detail"], 300)},
                ),
            )
        )
    return sit


def designer_situation(obs: AgentObservation, config: AppConfig) -> Situation:
    v, b = obs.view, obs.budget
    last = _last(obs)
    revision_of = (
        last.payload.get("proposal_id")
        if last is not None and last.message_type == "revision_request"
        else None
    )
    sit = Situation("designer", [], enums={"builds_on": _completed_ids(v.get("trials", []))})

    def propose(o: dict) -> AgentDecision:
        family = o["family"]
        spec: dict[str, Any] = {"family": family, "name": trim(o["rationale"], 40)}
        if family == "logistic_regression":
            spec |= _drop_none({"alpha": o["alpha"], "class_weight": o["class_weight"]})
            ignored = [f for f in RF_FIELDS if o.get(f) is not None]
        else:
            spec |= _drop_none({f: o[f] for f in (*RF_FIELDS, "class_weight")})
            ignored = ["alpha"] if o.get("alpha") is not None else []
        if ignored:
            sit.notes.append(f"fields not used by {family} ignored: {ignored}")
        payload = _drop_none(
            {
                "spec": spec,
                "hypothesis": trim(o["hypothesis"], 300),
                "rationale": trim(o["rationale"], 40),
                "success_criterion": trim(o["success_criterion"], 200),
                "builds_on": o["builds_on"],
                "revision_of": revision_of,
            }
        )
        if revision_of:
            sit.notes.append(f"revision_of set to {revision_of} (answering its revision request)")
        return message(o, "reviewer", "experiment_proposal", payload)

    if (
        int(b.get("candidate_trials_remaining", 0)) > 0
        and int(b.get("allocation_remaining", 0)) > 0
    ):
        sit.options.append(
            Option(
                "propose",
                "send one untried experiment to the reviewer"
                + (f" (this revises {revision_of})" if revision_of else ""),
                required=("family", "hypothesis", "rationale", "success_criterion"),
                optional=(
                    "alpha",
                    "class_weight",
                    "n_estimators",
                    "max_depth",
                    "min_samples_leaf",
                    "max_features",
                    "builds_on",
                ),
                build=propose,
            )
        )
    sit.options.append(
        Option(
            "report_no_experiment",
            "tell the supervisor no untried experiment is worth a trial",
            required=("detail",),
            build=lambda o: message(
                o,
                "supervisor",
                "failure",
                {"reason": "no_eligible_experiment", "detail": trim(o["detail"], 300)},
            ),
        )
    )
    return sit


def reviewer_situation(obs: AgentObservation, config: AppConfig) -> Situation:
    v = obs.view
    last = _last(obs)
    trials = v.get("trials", [])
    done = _completed_ids(trials)
    has_candidate = any(t["status"] == "completed" and not t["is_baseline"] for t in trials)
    is_baseline = {t["trial_id"]: t["is_baseline"] for t in trials}
    comps = [
        c["comparison_id"]
        for c in v.get("comparisons", [])
        if not (is_baseline.get(c["trial_a"]) and is_baseline.get(c["trial_b"]))
    ]
    sit = Situation(
        "reviewer",
        [],
        enums={
            "trial_a": done,
            "trial_b": done,
            "best_trial": _nameable_best(v, done),
            "comparison_id": comps,
        },
    )
    if last is not None and last.message_type == "experiment_proposal":
        pid = last.payload["proposal_id"]
        prop = next((p for p in v.get("proposals", []) if p["proposal_id"] == pid), None)
        revision = prop["revision"] if prop else 0

        def review(mtype: str, to: str) -> Callable[[dict], AgentDecision]:
            def build(o: dict) -> AgentDecision:
                payload = {
                    "proposal_id": pid,
                    "reasons": [trim(r, 200) for r in o["reasons"]][:5],
                }
                if mtype != "approval" and o["requested_change"]:
                    payload["requested_change"] = o["requested_change"]
                if mtype == "approval":
                    payload["tests"] = trim(o["tests"], 200)
                return message(o, to, mtype, payload)

            return build

        blocked = hypothesis_problem(prop["payload"]) if prop else None
        if blocked:  # the approval rule would refuse it: offer only revision or rejection
            sit.notes.append(
                f"approve is not available: {pid}'s hypothesis is not a testable statement "
                f"({blocked})"
            )
        else:
            sit.options.append(
                Option(
                    "approve",
                    f"approve {pid} for training (evidence must cite {pid} and the completed "
                    "trial(s) you weighed it against; say what it tests)",
                    ("reasons", "tests"),
                    (),
                    review("approval", "engine"),
                )
            )
        if revision < config.budget.max_revisions_per_lineage:
            sit.options.append(
                Option(
                    "request_revision",
                    f"send {pid} back to the designer with a requested change"
                    + (
                        f" (required: its hypothesis is not testable, {blocked})" if blocked else ""
                    ),
                    ("reasons", "requested_change"),
                    (),
                    review("revision_request", "designer"),
                )
            )
        sit.options.append(
            Option(
                "reject",
                f"reject {pid} and escalate to the supervisor",
                ("reasons",),
                ("requested_change",),
                review("rejection", "supervisor"),
            )
        )
    elif not (has_candidate and len(done) >= 2 and not comps):
        # With a completed candidate, a verdict must rest on an engine comparison: until one
        # exists only compare_trials is offered.
        needs_comparison = has_candidate and len(done) >= 2
        sit.options.append(
            Option(
                "review_result",
                "give the supervisor a verdict on the results so far"
                + (
                    " (cite a comparison_id; best_trial must be one the ranking allows)"
                    if needs_comparison
                    else ""
                ),
                ("verdict", "reasons", "comparison_id", "best_trial")
                if needs_comparison
                else ("verdict", "reasons"),
                ("requested_change",) if needs_comparison else ("best_trial", "requested_change"),
                lambda o: message(
                    o,
                    "supervisor",
                    "review_result",
                    _drop_none(
                        {
                            "verdict": o["verdict"],
                            "reasons": [trim(r, 200) for r in o["reasons"]][:5],
                            "best_trial": o["best_trial"],
                            "requested_change": o["requested_change"],
                            "comparison_id": o.get("comparison_id"),
                        }
                    ),
                ),
            )
        )
    if len(done) >= 2:
        sit.options.append(_compare_option())
    return sit


SITUATIONS = {
    "supervisor": supervisor_situation,
    "auditor": auditor_situation,
    "designer": designer_situation,
    "reviewer": reviewer_situation,
}


def situation_for(obs: AgentObservation, config: AppConfig) -> Situation:
    return SITUATIONS[obs.role](obs, config)
