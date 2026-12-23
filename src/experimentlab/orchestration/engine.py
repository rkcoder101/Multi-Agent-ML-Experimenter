"""The orchestration engine: observe -> decide -> validate -> act, one step at a time.

The engine is deliberately *not* an agent. It holds no opinions; it enforces:

* the lifecycle and stage state machines (state.py);
* tool existence, role permissions, argument schemas, message routing rules, payload
  schemas, evidence references, budgets and duplicate checks — before anything executes;
* engine-only actions: assigning ids, running gated training after a reviewer approval,
  reserving a trial *before* training, persisting every step in one SQLite transaction.

A policy (scripted now, local LLM in Phase 4) only ever returns an ``AgentDecision``. If it
is invalid, the engine records why, offers one repair (``budget.repairs_per_decision``),
then counts an invalid decision and routes a failure notice to the supervisor.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

from experimentlab.config import AppConfig
from experimentlab.contracts import ExperimentSpec, TaskSpec, TrialResult
from experimentlab.hashing import canonical_json
from experimentlab.orchestration import budget_rules as br
from experimentlab.orchestration.context import RunContext, build_context
from experimentlab.orchestration.contracts import (
    CHOICES_BY_CODE,
    MESSAGE_RULES,
    PAYLOAD_MODELS,
    ROLES,
    AgentDecision,
    AgentMessage,
    RunState,
)
from experimentlab.orchestration.errors import (
    ContextOverflow,
    InvalidDecision,
    OwnershipError,
    PolicyUnavailable,
)
from experimentlab.orchestration.evidence import (
    EvidenceRuleError,
    check_approval,
    check_completion,
    check_review_request,
    check_review_result,
    comparisons,
    compatibility,
    eligible_trials,
    evidence_state,
    resolve_result_citations,
    visible_event_ids,
)
from experimentlab.orchestration.policies import Policy
from experimentlab.orchestration.state import (
    STAGE_OF_ACTOR,
    TERMINAL,
    InvalidTransition,
    RunStatus,
    Stage,
    check_lifecycle,
    check_stage,
)
from experimentlab.orchestration.store import RunStore
from experimentlab.orchestration.tools import ToolEnv, ToolError, ToolRegistry, default_registry
from experimentlab.orchestration.views import (
    _audit_clear,
    build_observation,
    reserve_inputs,
    scan_done,
)
from experimentlab.selection import NoEligibleTrial, choose
from experimentlab.training.candidates import BASELINES
from experimentlab.training.cv import cross_validate_spec, trial_key

_SPEC = TypeAdapter(ExperimentSpec)

# Reasons only the engine may record; a policy claiming them is rejected.
ENGINE_ONLY_REASONS = frozenset(
    {
        "user_cancelled",
        "timeout",
        "max_steps_reached",
        "repeated_invalid_decisions",
        "task_not_eligible",
        "no_progress",
        "context_overflow",
        "token_budget_exhausted",
    }
)
FAILED_REASONS = frozenset(
    {
        "unrecoverable_failure",
        "repeated_invalid_decisions",
        "task_not_eligible",
        "no_progress",
        "max_steps_reached",
        "context_overflow",
    }
)


class DecisionRejected(ValueError):
    """A decision failed engine validation; nothing was executed.

    ``category`` is ``unauthorized`` (role, tool, routing or stage not allowed: level 4) or
    ``semantic_invalid`` (ids, evidence, budgets, duplicates, state: level 3).
    """

    def __init__(self, message: str, category: str = "semantic_invalid"):
        super().__init__(message)
        self.category = category


class SimulatedCrash(BaseException):
    """Test fault: escapes every ``except Exception`` like a real crash would."""


@dataclass
class Faults:
    """Deterministic fault injection for recovery tests and the crash demo."""

    crash_after_reservation: int | None = None  # crash once candidate #N is reserved
    crash: Callable[[], None] = field(default=lambda: _raise_crash())


def _raise_crash() -> None:
    raise SimulatedCrash("simulated crash after trial reservation")


def spec_sha(spec: TaskSpec) -> str:
    return hashlib.sha256(canonical_json(spec.model_dump(mode="json")).encode()).hexdigest()


def status_for(reason: str) -> RunStatus:
    if reason == "user_cancelled":
        return RunStatus.CANCELLED
    return RunStatus.FAILED if reason in FAILED_REASONS else RunStatus.COMPLETED


class Orchestrator:
    workflow = br.MULTI_AGENT  # decision costs per stage (stage-aware reserve)
    required_roles: tuple[str, ...] = ROLES
    strategy = "multi_agent"

    def __init__(
        self,
        store: RunStore,
        policies: dict[str, Policy],
        *,
        config: AppConfig,
        data_path: Path | str,
        registry: ToolRegistry | None = None,
        clock: Callable[[], float] = time.monotonic,
        trainer: Callable[..., TrialResult] = cross_validate_spec,
        faults: Faults | None = None,
    ):
        missing = set(self.required_roles) - set(policies)
        if missing:
            raise ValueError(f"missing policies for roles: {sorted(missing)}")
        self.store = store
        self.policies = policies
        self.config = config
        self.data_path = Path(data_path)
        self.registry = registry or default_registry()
        self.clock = clock
        self.trainer = trainer
        self.faults = faults or Faults()
        self._last_obs = None  # observation of the decision being validated
        self.state: RunState = store.load_state()
        self.versions: dict[str, str] = json.loads(store.run_row()["versions_json"])
        self._last_tick = clock()
        self._baselines_ok = False
        self._ctx: RunContext | None = None

    # ================================================================= state helpers
    def _save(self, **update: Any) -> None:
        self.state = self.state.model_copy(update=update)
        self.store.save_state(self.state)

    def _budget(self, **update: Any) -> None:
        self._save(budget=self.state.budget.model_copy(update=update))

    def _event(self, kind: str, actor: str, summary: str, payload=None, **kw) -> str:
        return self.store.add_event(kind, actor, summary, payload, budget=self.state.budget, **kw)

    def _set_status(self, new: RunStatus, summary: str) -> None:
        old = RunStatus(self.state.status)
        check_lifecycle(old, new)
        self._save(status=new.value)
        self._event("state_change", "engine", summary, {"from": old.value, "to": new.value})

    def _route(self, actor: str, message_id: str | None) -> None:
        new_stage = STAGE_OF_ACTOR[actor]
        check_stage(Stage(self.state.stage), new_stage)
        self._save(next_actor=actor, pending_message_id=message_id, stage=new_stage.value)

    def _tick(self) -> None:
        now = self.clock()
        spent = max(0.0, now - self._last_tick)
        self._last_tick = now
        self._budget(active_seconds=round(self.state.budget.active_seconds + spent, 4))

    def terminate(self, reason: str, detail: str = "", best_trial: str | None = None) -> None:
        """End the run. ``best_trial`` is the agent's claim (a recommendation); the engine's
        deterministic CV selection is recorded beside it and is the only one ever used."""
        new = status_for(reason)
        with self.store.tx():
            self._save(termination_reason=reason, termination_detail=detail[:300])
            self._set_status(new, f"run {new.value.lower()}: {reason}")
            self._event(
                "run_terminated",
                "engine",
                f"{reason}{': ' + detail if detail else ''}",
                {
                    "reason": reason,
                    "detail": detail,
                    "status": new.value,
                    "best_trial": best_trial,  # agent recommendation (unverified)
                    "engine_selection": self._selection_preview(),
                    "decision_budget": self._budget_record(),
                },
            )

    def _needed_for_next(self) -> int | None:
        """Stage-aware reserve now: decisions another experiment plus a proper close need."""
        ctx = self._ctx
        if ctx is None or not ctx.ready:
            return None
        _cand, has_comparison = reserve_inputs(ctx, self.store)
        return br.needed_for_experiment(self.workflow, has_comparison=has_comparison)

    def _budget_record(self) -> dict:
        b = self.state.budget
        return br.budget_record(
            limit=b.decisions_limit,
            used=b.decisions_used,
            required_reserve=self._needed_for_next(),
            workflow=self.workflow.name,
        )

    def _selection_preview(self) -> dict | None:
        """Deterministic CV selection at stop time (a preview; finalization locks it)."""
        ctx = self._ctx
        if ctx is None or not ctx.ready:
            return None
        eligible = eligible_trials(self.store, compatibility(ctx, self.config, self.versions))
        try:
            chosen, band, _why = choose(eligible, self.config.selection.tolerance)
        except NoEligibleTrial:
            return {"trial_id": None, "reason": "no eligible trial"}
        return {"trial_id": chosen.trial_id, "tied_band": [c.trial_id for c in band]}

    def _eligible(self, ctx: RunContext):
        return eligible_trials(self.store, compatibility(ctx, self.config, self.versions))

    def message(self, event_id: str) -> AgentMessage:
        e = self.store.event(event_id)
        if e is None or e["kind"] != "message":
            raise KeyError(event_id)
        return AgentMessage(
            message_id=e["event_id"],
            run_id=self.state.run_id,
            sender=e["actor"],
            recipient=e["recipient"],
            message_type=e["message_type"],
            parent_id=e["parent_id"],
            timestamp=e["ts"],
            payload=e["payload"],
            evidence=tuple(e["evidence"]),
            summary=e["summary"],
        )

    # ================================================================= main loop
    def run(self, max_steps: int | None = None) -> RunState:
        """Advance the run until it terminates, pauses, waits for a human or ``max_steps``
        agent/engine steps have been taken in this session."""
        if RunStatus(self.state.status) in TERMINAL:
            return self.state
        if self.state.status == RunStatus.WAITING_FOR_HUMAN:
            return self.state
        if not self.store.claim_owner():  # atomic: one executing process per run
            raise OwnershipError(f"run {self.state.run_id} is executed by another live process")
        try:
            return self._run(max_steps)
        finally:
            self.store.release_owner()

    def _run(self, max_steps: int | None) -> RunState:
        if self.store.flags()["cancel"]:
            self.terminate("user_cancelled", "cancel requested before the run continued")
            return self.state
        with self.store.tx():
            if self.state.status == RunStatus.CREATED:
                self._set_status(RunStatus.VALIDATING, "validating task and data")
            elif self.state.status == RunStatus.PAUSED:
                self.store.set_flag("pause_requested", False)
                self._save(pause_reason="")
                self._set_status(RunStatus.RUNNING, "resumed")
            elif self.state.status == RunStatus.RUNNING:  # no live owner: previous process died
                self._event(
                    "run_recovered",
                    "engine",
                    "resuming a run left RUNNING by a process that exited without a clean stop",
                    {"pending_message_id": self.state.pending_message_id},
                )
        ctx = self._prepare()
        self._ctx = ctx
        if self.state.status != RunStatus.RUNNING:
            return self.state

        b = self.state.budget
        hard_cap = 2 * b.decisions_limit + 2 * b.candidate_trials_limit + 20
        for steps in range(hard_cap):
            if self.state.status != RunStatus.RUNNING:
                return self.state
            self._tick()
            if ctx.ready and not self._baselines_ok and self._audit_ok(ctx):
                self._ensure_baselines(ctx)  # only after the audit of this spec version is clear
                self._baselines_ok = True
            flags = self.store.flags()
            if flags["cancel"]:
                self.terminate("user_cancelled", "cancel requested")
                return self.state
            if flags["pause"] or (max_steps is not None and steps >= max_steps):
                with self.store.tx():
                    self.store.set_flag("pause_requested", False)
                    why = "pause requested" if flags["pause"] else f"session step limit {max_steps}"
                    self._set_status(RunStatus.PAUSED, f"paused ({why})")
                return self.state
            b = self.state.budget
            if b.active_seconds >= b.wall_time_limit:
                self.terminate("timeout", f"active time {b.active_seconds:.1f}s")
                return self.state
            if self.state.next_actor == "engine":
                self._execute_approved(ctx)
            else:
                if b.decisions_remaining <= 0:
                    self.terminate("decision_budget_exhausted", f"{b.decisions_used} used")
                    return self.state
                if self._design_cannot_finish(b):
                    self.terminate(
                        "insufficient_decision_budget",
                        f"{b.decisions_remaining} decision(s) left: a proposal and its review "
                        f"need {br.physical_minimum(self.workflow)}",
                    )
                    return self.state
                self._agent_turn(ctx)
        if self.state.status == RunStatus.RUNNING:
            self.terminate("max_steps_reached", f"hard cap of {hard_cap} steps")
        return self.state

    def _audit_ok(self, ctx: RunContext) -> bool:
        """Baselines run once the audit of the current task spec is clear."""
        return _audit_clear(self.store, ctx.spec_version)

    def _design_cannot_finish(self, b) -> bool:
        """The designer is about to start a proposal that could not be reviewed: stop with
        the true reason instead of spending the last decisions on it."""
        return self.state.next_actor == "designer" and b.decisions_remaining < br.physical_minimum(
            self.workflow
        )

    # ================================================================= preparation
    def _prepare(self) -> RunContext | None:
        row = self.store.task_spec_row(self.state.task_spec_version)
        spec = TaskSpec.model_validate_json(row["spec_json"])
        if spec_sha(spec) != row["spec_sha256"]:
            raise RuntimeError("stored task spec does not match its hash; refusing to run")
        ctx = build_context(
            self.data_path,
            spec,
            self.state.task_spec_version,
            self.config,
            expected_sha256=self.store.run_row()["dataset_sha256"],
        )
        with self.store.tx():
            if self.state.status == RunStatus.VALIDATING:
                errors = [i for i in ctx.eligibility.issues if i.severity == "error"]
                if errors or ctx.setup_error is not None:
                    codes = [i.code for i in errors] or [ctx.setup_error.code]
                    self.terminate("task_not_eligible", ", ".join(codes))
                    return None
                self._set_status(
                    RunStatus.RUNNING,
                    f"task spec v{ctx.spec_version} validated "
                    f"({'data ready' if ctx.ready else 'row-level questions open'})",
                )
            if ctx.plan is not None and ctx.plan.plan_id != self.state.feature_plan_id:
                self._change_plan(ctx)
            for aid in self.store.interrupt_reserved_attempts():
                self._event(
                    "decision_interrupted",
                    "engine",
                    f"decision attempt {aid} was reserved but never finished (crash during the "
                    "policy call); it stays counted against the decision budget",
                    {"attempt_id": aid},
                )
            for t in self.store.reserved_trials():
                eid = self._event(
                    "trial_interrupted",
                    "engine",
                    f"{t['trial_id']} was reserved but never finished (crash); counted as an "
                    "attempt, not a result",
                    {"trial_id": t["trial_id"], "proposal_id": t["proposal_id"]},
                    evidence=(t["trial_id"],),
                )
                self.store.mark_interrupted(t["trial_id"], eid)
        return ctx

    def _change_plan(self, ctx: RunContext) -> None:
        old = self.state.feature_plan_id
        stale = self.store.mark_stale(ctx.plan.plan_id)
        abandoned = []
        for p in self.store.proposals():
            if p["feature_plan_id"] != ctx.plan.plan_id and p["status"] in (
                "pending",
                "approved",
                "revision_requested",
            ):
                self.store.set_proposal_status(p["proposal_id"], "abandoned")
                abandoned.append(p["proposal_id"])
        self._save(feature_plan_id=ctx.plan.plan_id)
        if old is not None:
            self._event(
                "feature_plan_changed",
                "engine",
                f"feature plan {old[:8]} -> {ctx.plan.plan_id[:8]}; {len(stale)} trial(s) "
                f"marked stale, {len(abandoned)} proposal(s) abandoned",
                {"old": old, "new": ctx.plan.plan_id, "stale": stale, "abandoned": abandoned},
            )

    def _train(self, spec, ctx: RunContext) -> TrialResult:
        return self.trainer(
            spec,
            ctx.dev,
            ctx.plan,
            dataset_fingerprint=ctx.dataset_fp,
            seed=self.config.seed,
            n_jobs=self.config.training.n_jobs,
            max_categories=self.config.data.max_categories,
            max_encoded_width=self.config.data.max_encoded_width,
            versions=self.versions,
        )

    def _key(self, spec, ctx: RunContext) -> str:
        return trial_key(
            spec.spec_id,
            ctx.dataset_fp,
            ctx.dev.split_id,
            ctx.plan.plan_id,
            self.config.seed,
            self.versions,
        )

    def _ensure_baselines(self, ctx: RunContext) -> None:
        """Fixed baselines run once per feature plan, outside the candidate budget."""
        for spec in BASELINES:
            key = self._key(spec, ctx)
            if self.store.completed_trial_for_key(key) is not None:
                continue
            with self.store.tx():
                rid = self._event(
                    "trial_reserved", "engine", f"baseline {spec.name}", {"spec_id": spec.spec_id}
                )
                tid = self.store.reserve_trial(key, spec, None, True, ctx.plan.plan_id, rid)
            result = self._train(spec, ctx)
            with self.store.tx():
                eid = self._event(
                    "baseline_result",
                    "engine",
                    f"{tid} {spec.name}: {_score(result)}",
                    _result_payload(tid, None, result),
                    evidence=(tid,),
                    parent_id=rid,
                )
                self.store.finish_trial(tid, result.status, result.model_dump_json(), eid)

    # ================================================================= agent turn
    def _agent_turn(self, ctx: RunContext) -> None:
        """One decision turn: up to 1 + repairs policy calls.

        Each call is (1) reserved and charged in a short committed transaction, (2) made with
        no database lock held (an LLM call can take many seconds), (3) validated and applied
        or rejected in a second short transaction. A crash between (1) and (3) leaves a
        ``reserved`` attempt that is marked ``interrupted`` on resume and stays counted.
        """
        role = self.state.next_actor
        policy = self.policies[role]
        pending = self.state.pending_message_id
        inbox = (self.message(pending),) if pending else ()
        error: str | None = None
        for attempt in range(1 + self.config.budget.repairs_per_decision):
            b = self.state.budget
            if b.decisions_remaining <= 0:
                return  # the main loop records decision_budget_exhausted
            if b.token_limit is not None and b.tokens_used >= b.token_limit:
                self.terminate("token_budget_exhausted", f"{b.tokens_used} tokens reported")
                return
            with self.store.tx():  # (1) reserve before calling
                aid = self.store.reserve_attempt(
                    role, pending, attempt, getattr(policy, "name", type(policy).__name__)
                )
                self._budget(decisions_used=b.decisions_used + 1)
            obs = self._observe(role, ctx, inbox, error)
            self._last_obs = obs  # what this agent could see: bounds evidence resolution
            decision, outcome, category = None, None, None
            if hasattr(policy, "last_inference"):
                policy.last_inference = None
            try:  # (2) no transaction is open here
                decision = policy.decide(obs)
                if not isinstance(decision, AgentDecision):
                    decision = AgentDecision.model_validate(decision)
            except PolicyUnavailable as exc:
                self._policy_unavailable(aid, role, policy, exc, pending)
                return
            except InvalidDecision as exc:
                outcome, category, error = exc.category, exc.category, exc.detail
            except ValidationError as exc:
                outcome, category, error = "schema_invalid", "schema_invalid", _short(exc)
            except Exception as exc:  # a broken policy is an invalid decision, never a crash
                outcome, category = "policy_error", type(exc).__name__
                error = f"policy error {type(exc).__name__}: {_short(exc)}"
            inference = getattr(policy, "last_inference", None)
            with self.store.tx():  # (3) validate + apply, or record the rejection
                if outcome is None:
                    try:
                        checked = self._validate(role, decision, ctx, inbox)
                    except DecisionRejected as exc:
                        outcome, category, error = exc.category, exc.category, _short(exc)
                    except InvalidTransition as exc:
                        outcome, category, error = "unauthorized", "unauthorized", _short(exc)
                self._count_tokens(inference)
                if outcome is None:
                    event_id = self._apply(role, decision, checked, ctx, pending)
                    self.store.finish_attempt(
                        aid,
                        "accepted",
                        inference=inference,
                        action=_action_label(decision),
                        evidence=decision.evidence,
                        decision_event_id=event_id,
                        response_text=_raw(inference, self.config),
                    )
                    return
                self.store.finish_attempt(
                    aid,
                    outcome,
                    category=category,
                    feedback=error,
                    inference=inference,
                    action=_action_label(decision) if decision else None,
                    evidence=decision.evidence if decision else (),
                    response_text=_raw(inference, self.config),
                )
                self._event(
                    "decision_rejected",
                    role,
                    error,
                    {
                        "attempt": attempt,
                        "attempt_id": aid,
                        "category": category,
                        "policy": getattr(policy, "name", "?"),
                        "decision": decision.model_dump(mode="json") if decision else None,
                    },
                    parent_id=pending,
                )
        with self.store.tx():  # no valid decision after the allowed repair(s)
            invalid = self.state.budget.invalid_decisions + 1
            self._budget(invalid_decisions=invalid)
            if invalid >= self.state.budget.invalid_limit:
                self.terminate("repeated_invalid_decisions", f"last error from {role}: {error}")
                return
            if inbox and inbox[-1].message_type == "experiment_proposal":
                # the proposal was never validly reviewed: it must not linger as "pending"
                self.store.set_proposal_status(inbox[-1].payload["proposal_id"], "abandoned")
            eid = self._event(
                "message",
                "engine",
                f"{role} produced no valid decision; returning control to the supervisor",
                {"reason": "cannot_proceed", "detail": f"{role}: {error}"[:300]},
                recipient="supervisor",
                message_type="failure",
                parent_id=pending,
            )
            self._route("supervisor", eid)

    def _observe(self, role: str, ctx: RunContext, inbox, error: str | None):
        return build_observation(role, ctx, self.store, self.state, inbox, error)

    def _count_tokens(self, inference: dict | None) -> None:
        if not inference:
            return
        used = sum(inference.get(k) or 0 for k in ("prompt_tokens", "output_tokens"))
        if used:
            self._budget(tokens_used=self.state.budget.tokens_used + used)

    def _policy_unavailable(self, aid, role, policy, exc: PolicyUnavailable, pending) -> None:
        """Transport/model failure: never retried in a loop, never replaced by another policy."""
        inference = getattr(policy, "last_inference", None)
        with self.store.tx():
            self._count_tokens(inference)
            outcome = "context_overflow" if isinstance(exc, ContextOverflow) else "transport_error"
            self.store.finish_attempt(
                aid, outcome, category=exc.category, feedback=exc.detail, inference=inference
            )
            self._event(
                "inference_failed",
                role,
                f"{role}: {exc.category}: {exc.detail}"[:300],
                {
                    "attempt_id": aid,
                    "category": exc.category,
                    "policy": getattr(policy, "name", "?"),
                },
                parent_id=pending,
            )
            if isinstance(exc, ContextOverflow):
                self.terminate("context_overflow", exc.detail)
                return
            reason = f"inference unavailable ({exc.category}): {exc.detail}"[:300]
            self._save(pause_reason=reason)
            self._set_status(RunStatus.PAUSED, f"paused: {reason}")

    # ----------------------------------------------------------------- validation
    def _validate(self, role: str, d: AgentDecision, ctx: RunContext, inbox) -> dict:
        for ev in d.evidence:
            if not self.store.evidence_exists(ev):
                raise DecisionRejected(f"evidence id {ev!r} does not exist in this run")
        # A cited engine result event may stand for the trial it reports (verified against
        # stored records); the rules see the resolved ids, the record keeps the original.
        eligible = {c.trial_id for c in self._eligible(ctx)} if ctx.ready else set()
        resolved, audit = resolve_result_citations(
            self.store, d.evidence, eligible, visible_event_ids(self._last_obs)
        )
        checked_d = d.model_copy(update={"evidence": resolved}) if resolved != d.evidence else d
        try:
            checked = self._validate_decision(role, checked_d, ctx, inbox)
        except DecisionRejected as exc:
            refused = [f"{r['cited']} ({r['not_resolved']})" for r in audit if "not_resolved" in r]
            if refused:
                raise DecisionRejected(
                    f"{exc}; cited result events not accepted as trial evidence: "
                    + "; ".join(refused),
                    exc.category,
                ) from None
            raise
        if audit:
            checked["evidence_resolution"] = audit
        return checked

    def _validate_decision(self, role: str, d: AgentDecision, ctx: RunContext, inbox) -> dict:
        if d.kind == "tool":
            return self._validate_tool(role, d, inbox)
        return self._validate_message(role, d, ctx, inbox)

    def _validate_tool(self, role: str, d: AgentDecision, inbox=()) -> dict:
        name = d.tool_call.tool
        tool = self.registry.get(name)
        if tool is None:
            raise DecisionRejected(
                f"unknown tool {name!r}; allowed: {self.registry.allowed(role)}", "unauthorized"
            )
        if role not in tool.roles:
            raise DecisionRejected(f"role {role} is not permitted to call {name}", "unauthorized")
        if tool.gated:
            raise DecisionRejected(
                f"{name} is gated: it runs only after a reviewer approval", "unauthorized"
            )
        try:
            args = tool.input_model.model_validate(d.tool_call.arguments)
        except ValidationError as exc:
            raise DecisionRejected(f"invalid arguments for {name}: {_short(exc)}") from None
        args_json = args.model_dump(mode="json")
        turn = inbox[-1].message_id if inbox else None
        for e in self.store.events(("tool_call",)):  # read-only tools are deterministic
            if (
                e["actor"] == role
                and e["parent_id"] == turn
                and e["payload"].get("tool") == name
                and e["payload"].get("arguments") == args_json
            ):
                raise DecisionRejected(
                    f"repeated tool call: {name}({canonical_json(args_json)}) was already made "
                    f"this turn ({e['event_id']}); its result is unchanged, so choose a "
                    "different action"
                )
        return {"tool": tool, "args": args_json}

    def _validate_message(self, role: str, d: AgentDecision, ctx: RunContext, inbox) -> dict:
        mtype, to = d.message_type, d.recipient
        rule = MESSAGE_RULES.get(mtype)
        if rule is None:
            raise DecisionRejected(f"agents cannot send {mtype!r} messages", "unauthorized")
        senders, recipients = rule
        if role not in senders:
            raise DecisionRejected(f"{role} may not send {mtype}", "unauthorized")
        if to not in recipients:
            raise DecisionRejected(
                f"{mtype} must go to {sorted(recipients)}, not {to}", "unauthorized"
            )
        try:
            payload = PAYLOAD_MODELS[mtype].model_validate(d.payload)
        except ValidationError as exc:
            raise DecisionRejected(f"invalid {mtype} payload: {_short(exc)}") from None
        if to in STAGE_OF_ACTOR and mtype != "completion":  # completion ends the run
            check_stage(Stage(self.state.stage), STAGE_OF_ACTOR[to])
        last = inbox[-1] if inbox else None
        b = self.state.budget
        plan_id = ctx.plan.plan_id if ctx.plan else None
        extra: dict[str, Any] = {}

        if mtype == "delegate_task" and payload.task == "audit":
            if _audit_clear(self.store, ctx.spec_version):
                raise DecisionRejected(
                    f"repeated request: the audit of task spec v{ctx.spec_version} is already "
                    "clear and nothing has changed since; choose another action"
                )
        elif mtype == "delegate_task" and payload.task == "review_results":
            state = evidence_state(self._eligible(ctx), plan_id)
            self._rule(check_review_request, self.store, state)
            extra["evidence_state"] = state
        elif mtype == "delegate_task" and payload.task == "design":
            if not _audit_clear(self.store, ctx.spec_version):
                raise DecisionRejected("design requires a clear audit of the current task spec")
            if not ctx.ready:
                raise DecisionRejected("development data is not ready")
            if self.store.human_requests("open"):
                raise DecisionRejected("open human clarification requests must be answered first")
            if not 1 <= payload.allocated_trials <= b.candidate_trials_remaining:
                raise DecisionRejected(
                    f"allocated_trials must be 1..{b.candidate_trials_remaining} (remaining)"
                )
            if b.decisions_remaining < br.physical_minimum(self.workflow):
                raise DecisionRejected(
                    f"insufficient decision budget for a design cycle: a proposal and its "
                    f"review need {br.physical_minimum(self.workflow)} more decisions, "
                    f"{b.decisions_remaining} remain; stop with insufficient_decision_budget"
                )
        elif mtype == "findings":
            if not self._scanned(ctx.spec_version):
                raise DecisionRejected("findings require a successful scan_data_risks this version")
            current = {f["finding_id"]: f for f in self.store.findings(ctx.spec_version)}
            unknown = [f for f in payload.finding_ids if f not in current]
            if unknown:
                raise DecisionRejected(f"findings {unknown} are not from this spec version")
            blocking = [f for f, v in current.items() if v["severity"] == "clarify"]
            if payload.status == "clear" and blocking:
                raise DecisionRejected(f"cannot report clear: {blocking} need human decisions")
        elif mtype == "human_clarification_request":
            current = {f["finding_id"]: f for f in self.store.findings(ctx.spec_version)}
            for q in payload.questions:
                f = current.get(q.finding_id)
                if f is None or f["severity"] not in ("clarify", "warning"):
                    raise DecisionRejected(f"{q.finding_id} is not a finding of this spec version")
                if not CHOICES_BY_CODE.get(f["code"]):
                    raise DecisionRejected(f"{f['code']} has no human choices to offer")
                bad = set(q.choices) - set(CHOICES_BY_CODE.get(f["code"], ()))
                if bad:
                    raise DecisionRejected(f"choices {sorted(bad)} not allowed for {f['code']}")
            extra["request_id"] = self.store.next_id("H")
        elif mtype == "experiment_proposal":
            if not ctx.ready:
                raise DecisionRejected("development data is not ready")
            if b.candidate_trials_remaining <= 0:
                raise DecisionRejected("candidate trial budget exhausted")
            if b.allocation_remaining <= 0:
                raise DecisionRejected("no candidate trials allocated by the supervisor")
            spec_id = payload.spec.spec_id
            seen = {t["spec_id"] for t in self.store.trials(plan_id)} | {
                p["spec_id"] for p in self.store.proposals(plan_id) if p["status"] != "abandoned"
            }
            if spec_id in seen:
                raise DecisionRejected(f"duplicate experiment: spec {spec_id[:8]} already tried")
            if payload.builds_on is not None:
                t = self.store.trial(payload.builds_on)
                if t is None or t["status"] != "completed" or t["feature_plan_id"] != plan_id:
                    raise DecisionRejected(f"builds_on {payload.builds_on} is not a current trial")
            if last is not None and last.message_type == "revision_request":
                if payload.revision_of != last.payload["proposal_id"]:
                    raise DecisionRejected("a revision must set revision_of to the reviewed id")
            elif payload.revision_of is not None:
                raise DecisionRejected("revision_of is only valid in reply to a revision_request")
            extra["proposal_id"] = self.store.next_id("P")
            extra["spec_id"] = spec_id
        elif mtype in ("approval", "revision_request", "rejection"):
            if last is None or last.message_type != "experiment_proposal":
                raise DecisionRejected(f"{mtype} must answer an experiment_proposal")
            if payload.proposal_id != last.payload["proposal_id"]:
                raise DecisionRejected("review must reference the proposal under review")
            prop = self.store.proposal(payload.proposal_id)
            if prop is None or prop["status"] != "pending":
                raise DecisionRejected(f"{payload.proposal_id} is not pending review")
            if mtype == "revision_request" and (
                prop["revision"] >= self.config.budget.max_revisions_per_lineage
            ):
                raise DecisionRejected("revision limit reached for this lineage; reject instead")
            if mtype == "approval":
                self._rule(
                    check_approval,
                    payload.model_dump(mode="json"),
                    d.evidence,
                    prop,
                    self._eligible(ctx),
                )
        elif mtype == "review_result":
            if not (
                last is not None
                and last.message_type == "delegate_task"
                and last.payload.get("task") == "review_results"
            ):
                raise DecisionRejected("review_result is only valid when results were requested")
            self._check_trial(payload.best_trial, plan_id)
            eligible = self._eligible(ctx)
            self._rule(
                check_review_result,
                payload.model_dump(mode="json"),
                d.evidence,
                eligible,
                comparisons(self.store, eligible),
                tolerance=self.config.selection.tolerance,
                candidates_remaining=b.candidate_trials_remaining,
            )
            extra["evidence_state"] = evidence_state(eligible, plan_id)
        elif mtype == "completion":
            reason = payload.reason
            if reason in ENGINE_ONLY_REASONS:
                raise DecisionRejected(f"{reason!r} is recorded by the engine, not an agent")
            if reason == "candidate_budget_exhausted" and b.candidate_trials_remaining > 0:
                raise DecisionRejected("candidate budget is not exhausted")
            needs = {
                "reviewer_recommended_stop": "review_result",
                "unresolved_disagreement": "rejection",
                "no_eligible_experiments": "failure",
            }.get(reason)
            if needs and (last is None or last.message_type != needs):
                raise DecisionRejected(f"{reason} must follow a {needs} message")
            if reason == "no_eligible_experiments":
                if last.sender != "designer":
                    raise DecisionRejected(
                        "no_eligible_experiments must follow the designer's report that no "
                        f"untried experiment is worth a trial; this failure came from "
                        f"{last.sender}"
                    )
                if b.candidate_trials_remaining <= 0:
                    raise DecisionRejected(
                        "the candidate budget is exhausted: the accurate reason is "
                        "candidate_budget_exhausted"
                    )
            self._check_trial(payload.best_trial, plan_id)
            self._rule(
                check_completion,
                payload.model_dump(mode="json"),
                d.evidence,
                self.store,
                self._eligible(ctx),
                tolerance=self.config.selection.tolerance,
                decisions_remaining=b.decisions_remaining,
                needed_for_next=self._needed_for_next() or 0,
            )
        return {"payload": payload.model_dump(mode="json"), **extra}

    @staticmethod
    def _rule(check, *args, **kwargs) -> None:
        """Run an evidence rule; a failure is a repairable semantic rejection."""
        try:
            check(*args, **kwargs)
        except EvidenceRuleError as exc:
            raise DecisionRejected(str(exc)) from None

    def _check_trial(self, trial_id: str | None, plan_id: str | None) -> None:
        if trial_id is None:
            return
        t = self.store.trial(trial_id)
        if t is None or t["status"] != "completed" or t["feature_plan_id"] != plan_id or t["stale"]:
            raise DecisionRejected(f"{trial_id} is not a completed trial of the current plan")

    def _scanned(self, version: int) -> bool:
        return scan_done(self.store, version)

    # ----------------------------------------------------------------- apply
    def _apply(self, role: str, d: AgentDecision, checked: dict, ctx: RunContext, pending) -> str:
        """Execute a validated decision; returns the id of the event that records it."""
        hops = self.state.budget.hops_without_progress + 1
        self._budget(hops_without_progress=hops)
        memory = self.store.memory(role)
        if d.kind == "tool":
            event_id = self._apply_tool(role, d, checked, ctx, pending, memory)
        else:
            event_id = self._apply_message(role, d, checked, ctx, pending, memory)
        if (
            self.state.status == RunStatus.RUNNING
            and self.state.budget.hops_without_progress
            >= self.state.budget.max_hops_without_progress
        ):
            self.terminate("no_progress", f"{hops} agent hops without a trial or audit result")
        return event_id

    def _apply_tool(self, role, d, checked, ctx, pending, memory) -> str:
        tool, args = checked["tool"], checked["args"]
        call_id = self._event(
            "tool_call",
            role,
            d.summary,
            {"tool": tool.name, "arguments": args}
            | (
                {"evidence_resolution": checked["evidence_resolution"]}
                if "evidence_resolution" in checked
                else {}
            ),
            evidence=d.evidence,
            parent_id=pending,
        )
        try:
            output, ok, error = (
                self.registry.run(tool.name, ToolEnv(ctx, self.store), args),
                True,
                None,
            )
        except (ToolError, ValidationError) as exc:
            output, ok, error = {}, False, _short(exc)
        result_id = self._event(
            "tool_result",
            "engine",
            f"{tool.name} {'ok' if ok else 'failed: ' + (error or '')}",
            {
                "tool": tool.name,
                "ok": ok,
                "output": output,
                "error": error,
                "spec_version": ctx.spec_version,
            },
            recipient=role,
            parent_id=call_id,
        )
        if ok:
            memory |= d.memory_update
        memory["last_tool_result"] = {
            "tool": tool.name,
            "ok": ok,
            "output": output,
            "error": error,
            "event_id": result_id,
        }
        self.store.save_memory(role, memory)
        return call_id

    def _apply_message(self, role, d, checked, ctx, pending, memory) -> str:
        mtype, to = d.message_type, d.recipient
        payload = dict(checked["payload"])
        if mtype == "findings":
            payload["spec_version"] = ctx.spec_version
        if mtype == "experiment_proposal":
            payload["proposal_id"] = checked["proposal_id"]
        if mtype == "human_clarification_request":
            payload["request_id"] = checked["request_id"]
        if "evidence_state" in checked:  # engine-computed: which trials a review is about
            payload["evidence_state"] = checked["evidence_state"]
        if "evidence_resolution" in checked:  # original citations stay in ``evidence``
            payload["evidence_resolution"] = checked["evidence_resolution"]
        eid = self._event(
            "message",
            role,
            d.summary,
            payload,
            recipient=to,
            message_type=mtype,
            evidence=d.evidence,
            parent_id=pending,
        )
        memory |= d.memory_update
        self.store.save_memory(role, memory)
        review = {"event_id": eid, "reasons": payload.get("reasons", [])}

        if mtype == "experiment_proposal":
            proposal = {
                k: v for k, v in payload.items() if k not in ("proposal_id", "evidence_resolution")
            }
            self.store.add_proposal(
                proposal, checked["spec_id"], ctx.plan.plan_id, eid, checked["proposal_id"]
            )
        elif mtype == "approval":
            self.store.set_proposal_status(payload["proposal_id"], "approved", review)
            self._route("engine", eid)
            return eid
        elif mtype == "revision_request":
            self.store.set_proposal_status(payload["proposal_id"], "revision_requested", review)
            self._budget(revision_requests=self.state.budget.revision_requests + 1)
        elif mtype == "rejection":
            self.store.set_proposal_status(payload["proposal_id"], "rejected", review)
            self._budget(escalations=self.state.budget.escalations + 1)
        elif mtype == "findings" and payload["status"] == "clear":
            self._budget(hops_without_progress=0)
        elif mtype == "delegate_task" and payload["task"] == "design":
            self._budget(allocation_remaining=payload["allocated_trials"])
        elif mtype == "human_clarification_request":
            self.store.add_human_request(payload["questions"], eid, checked["request_id"])
            self._save(next_actor="human", pending_message_id=eid)
            self._set_status(
                RunStatus.WAITING_FOR_HUMAN, f"waiting for answer to {payload['request_id']}"
            )
            return eid
        elif mtype == "completion":
            self.terminate(payload["reason"], d.summary, payload.get("best_trial"))
            return eid
        self._route(to, eid)
        return eid

    # ================================================================= gated training
    def _execute_approved(self, ctx: RunContext) -> None:
        approval = self.message(self.state.pending_message_id)
        pid = approval.payload["proposal_id"]
        prop = self.store.proposal(pid)
        spec = _SPEC.validate_python(prop["payload"]["spec"])
        b = self.state.budget
        key = self._key(spec, ctx)
        existing = self.store.completed_trial_for_key(key)
        if (
            existing is not None
            or b.candidate_trials_remaining <= 0
            or prop["status"] != "approved"
        ):
            why = (
                f"duplicate of completed {existing['trial_id']}"
                if existing
                else "candidate budget exhausted"
                if b.candidate_trials_remaining <= 0
                else f"proposal status is {prop['status']}"
            )
            with self.store.tx():
                self.store.set_proposal_status(pid, "abandoned")
                eid = self._event(
                    "message",
                    "engine",
                    f"{pid} not executed: {why}",
                    {"ok": False, "proposal_id": pid, "status": "not_run", "failure_reason": why},
                    recipient="supervisor",
                    message_type="tool_result",
                    evidence=(pid,) + ((existing["trial_id"],) if existing else ()),
                    parent_id=approval.message_id,
                )
                self._route("supervisor", eid)
            return

        self._train_candidate(spec, ctx, pid, approval.message_id, recipient="supervisor")

    def _train_candidate(
        self, spec, ctx: RunContext, pid: str | None, parent_id: str | None, recipient: str
    ) -> tuple[str, TrialResult, str]:
        """Reserve, train and record one candidate trial. Shared by every strategy (the
        multi-agent route after a reviewer approval, the single-agent gate, random search),
        so all of them use the same reservation, training tool, trial key and records."""
        b = self.state.budget
        key = self._key(spec, ctx)
        label = f"for {pid}" if pid else "(random search)"
        with self.store.tx():  # 1) reserve and charge the budget BEFORE training
            rid = self._event(
                "trial_reserved",
                "engine",
                f"reserve candidate {b.candidate_trials_used + 1}/{b.candidate_trials_limit} "
                f"{label}",
                {"proposal_id": pid, "spec_id": spec.spec_id, "trial_key": key},
                evidence=(pid,) if pid else (),
                parent_id=parent_id,
            )
            tid = self.store.reserve_trial(key, spec, pid, False, ctx.plan.plan_id, rid)
            self._budget(
                candidate_trials_used=b.candidate_trials_used + 1,
                allocation_remaining=max(0, b.allocation_remaining - 1),
            )
        if self.faults.crash_after_reservation == self.state.budget.candidate_trials_used:
            self.faults.crash()

        result = self._train(spec, ctx)  # 2) deterministic training tool (Phase 2 code)

        with self.store.tx():  # 3) record the result and hand control on
            eid = self._event(
                "message",
                "engine",
                f"train_model {tid} {label}: {_score(result)}",
                _result_payload(tid, pid, result),
                recipient=recipient,
                message_type="tool_result",
                evidence=(tid, pid) if pid else (tid,),
                parent_id=rid,
            )
            self.store.finish_trial(tid, result.status, result.model_dump_json(), eid)
            if pid:
                self.store.set_proposal_status(pid, "executed")
            self._budget(hops_without_progress=0)
            if recipient in STAGE_OF_ACTOR:
                self._route(recipient, eid)
        return tid, result, eid


# ===================================================================== helpers


_DOC_LINK = re.compile(r"\s*For further information visit \S+")


def _short(exc: BaseException) -> str:
    """One-line error text for feedback; drops Pydantic's documentation links."""
    text = _DOC_LINK.sub("", str(exc))
    return " ".join(text.split())[:300]


def _score(r: TrialResult) -> str:
    if r.status == "completed":
        return f"macro F1 {r.mean_macro_f1:.3f} ± {r.std_macro_f1:.3f}"
    return f"failed ({(r.failure_reason or '')[:80]})"


def _result_payload(trial_id: str, proposal_id: str | None, r: TrialResult) -> dict:
    n_excluded = len({c for f in r.folds for c in f.excluded_features})  # names stay in store
    return {
        "ok": r.status == "completed",
        "trial_id": trial_id,
        "proposal_id": proposal_id,
        "status": r.status,
        "spec_id": r.spec_id,
        "mean_macro_f1": r.mean_macro_f1,
        "std_macro_f1": r.std_macro_f1,
        "fold_macro_f1": [round(f.macro_f1, 4) for f in r.folds],
        "failure_reason": r.failure_reason,
        "n_excluded_features": n_excluded,
    }


def _action_label(d: AgentDecision) -> str:
    return f"tool:{d.tool_call.tool}" if d.kind == "tool" else f"{d.message_type}->{d.recipient}"


def _raw(inference: dict | None, config: AppConfig) -> str | None:
    """Raw model text is stored only when explicitly enabled (debugging)."""
    if not inference or not config.ollama.record_responses:
        return None
    return inference.get("response_text")
