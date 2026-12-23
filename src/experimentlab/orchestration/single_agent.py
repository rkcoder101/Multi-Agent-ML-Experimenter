"""Benchmark strategy C: one agent with the combined observations and tools.

A genuine single agent, not four roles in disguise: one policy, one private memory, one
observation that merges what the four roles see (data profile and audit findings, trials
with per-fold scores, engine ranking and comparisons, budgets) and one action menu:

    scan_data_risks | inspect_profile | compare_trials    read-only tools (same handlers)
    run_experiment                                        propose and train one spec
    stop                                                  end the run with a reason

There is no reviewer. Its authorisation stage is replaced by a documented deterministic
**validation gate** that every ``run_experiment`` must pass before training:

  G1 audit    scan_data_risks ran for the current task spec; no finding needs a human
              decision; development data is ready
  G2 budget   a candidate trial remains (the decision budget is enforced as usual)
  G3 bounds   the spec validates against the shared contract (search_space.py)
  G4 novelty  no trial or proposal on this feature plan has the same canonical spec_id
  G5 evidence the hypothesis is a testable statement (6+ words, not a copy of the label or
              success criterion); once trials exist, the decision cites at least one
              completed trial; a ``builds_on`` trial is completed, current and cited

G5 mirrors the proposal half of the multi-agent approval rule (evidence.check_approval);
the reviewer's own fields (``tests``, reasons) have no counterpart because there is no
reviewer. A judgement stop (``insufficient_improvement``) must cite an engine paired
comparison involving a candidate, as the reviewer's results review must; budget stops must
be true (budget_rules.py, single-agent workflow costs); a named best trial must not
contradict the measured results (selection.claim_problem). If the scan finds something
that needs a human, the run ends ``task_not_eligible``: this strategy has no human channel.

Training runs in the engine step after the gate (as after a reviewer approval), outside
the decision transaction, so the reservation is committed before training and a crash
leaves an interrupted, counted attempt. The production multi-agent workflow is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import TypeAdapter, ValidationError

from experimentlab.contracts import ExperimentSpec
from experimentlab.hashing import canonical_json
from experimentlab.orchestration import budget_rules as br
from experimentlab.orchestration.contracts import AgentDecision, ExperimentProposal
from experimentlab.orchestration.engine import (
    DecisionRejected,
    Orchestrator,
    _short,
)
from experimentlab.orchestration.evidence import (
    EvidenceRuleError,
    comparisons,
    hypothesis_problem,
)
from experimentlab.orchestration.tools import _agent_finding, trial_summaries
from experimentlab.orchestration.views import _engine_facts, reserve_inputs, scan_done
from experimentlab.selection import claim_problem

AGENT = "agent"
AGENT_TOOLS = ("scan_data_risks", "inspect_profile", "compare_trials")
SINGLE_STOP_REASONS = (
    "candidate_budget_exhausted",
    "decision_budget_exhausted",
    "insufficient_decision_budget",
    "insufficient_improvement",
    "no_eligible_experiments",
    "unrecoverable_failure",
)
GATE_VERSION = "single-agent-gate-v1"
_SPEC = TypeAdapter(ExperimentSpec)


@dataclass(frozen=True)
class SingleAgentObservation:
    """Duck-compatible with AgentObservation for the shared context builder."""

    run_id: str
    view: dict[str, Any]
    memory: dict[str, Any]
    budget: dict[str, Any]
    last_error: str | None = None
    role: str = AGENT
    stage: str = "single_agent"
    inbox: tuple = field(default=())


class SingleAgentOrchestrator(Orchestrator):
    workflow = br.SINGLE_AGENT
    required_roles: tuple[str, ...] = (AGENT,)
    strategy = "single_agent"

    # ----------------------------------------------------------------- routing
    def _run(self, max_steps):
        if self.state.next_actor not in (AGENT, "engine"):
            with self.store.tx():
                self._save(next_actor=AGENT, stage="single_agent")
        return super()._run(max_steps)

    def _route(self, actor: str, message_id: str | None) -> None:
        """Only two actors exist: the agent and the engine (gated training). A hand-back
        the shared engine code addresses to "supervisor" (e.g. after an invalid decision)
        goes to the agent; its observation carries the state, not an inbox message."""
        if actor == "engine":
            self._save(next_actor="engine", pending_message_id=message_id)
        else:
            self._save(next_actor=AGENT, pending_message_id=None)

    def _audit_ok(self, ctx) -> bool:
        return (
            ctx.ready
            and ctx.setup_error is None
            and scan_done(self.store, ctx.spec_version)
            and not self._clarify(ctx)
        )

    def _clarify(self, ctx) -> list[str]:
        return [
            f["finding_id"]
            for f in self.store.findings(ctx.spec_version)
            if f["severity"] == "clarify"
        ]

    # ----------------------------------------------------------------- observation
    def _observe(self, role, ctx, inbox, error):
        plan_id = ctx.plan.plan_id if ctx.plan else None
        dev = ctx.dev
        view: dict[str, Any] = {
            "task_spec_version": ctx.spec_version,
            "data_ready": ctx.ready,
            # data shape (designer's view)
            "dev_rows": len(dev.y) if dev is not None else 0,
            "minority_share": round(float(min(dev.y.mean(), 1 - dev.y.mean())), 4)
            if dev is not None
            else None,
            "n_numeric": len(ctx.plan.numeric) if ctx.plan else 0,
            "n_categorical": len(ctx.plan.categorical) if ctx.plan else 0,
            # audit (auditor's view)
            "eligibility": [
                {"code": i.code, "severity": i.severity, "column": i.column}
                for i in ctx.eligibility.issues
            ],
            "declared_exclusions": ctx.spec.declared_exclusions,
            "confirmed_features": list(ctx.spec.confirmed_features),
            "findings": [_agent_finding(f) for f in self.store.findings(ctx.spec_version)],
            "setup_error": ctx.setup_error.code if ctx.setup_error else None,
            "scan_done": scan_done(self.store, ctx.spec_version),
            "columns": [dict(c) for c in ctx.columns],
            "answered_requests": [],
            # trials with folds (designer / reviewer view)
            "trials": trial_summaries(self.store, plan_id, with_folds=True),
        }
        if ctx.ready:
            view |= _engine_facts(ctx, self.store, plan_id, with_folds=True)
        has_candidate, has_comparison = reserve_inputs(ctx, self.store)
        b = self.state.budget
        budget = {
            "decisions_remaining": b.decisions_remaining,
            "candidate_trials_remaining": b.candidate_trials_remaining,
        } | br.budget_view(
            self.workflow,
            remaining=b.decisions_remaining,
            has_candidate=has_candidate,
            has_comparison=has_comparison,
        )
        return SingleAgentObservation(
            run_id=self.state.run_id,
            view=view,
            memory=self.store.memory(AGENT),
            budget=budget,
            last_error=error,
        )

    # ----------------------------------------------------------------- validation
    def _validate_decision(self, role: str, d: AgentDecision, ctx, inbox) -> dict:
        # existence checks and result-event resolution: Orchestrator._validate
        if d.kind == "tool":
            name = d.tool_call.tool
            if name not in AGENT_TOOLS:
                raise DecisionRejected(
                    f"tool {name!r} is not available; allowed: {list(AGENT_TOOLS)}",
                    "unauthorized",
                )
            tool = self.registry.get(name)
            try:
                args = tool.input_model.model_validate(d.tool_call.arguments)
            except ValidationError as exc:
                raise DecisionRejected(f"invalid arguments for {name}: {_short(exc)}") from None
            args_json = args.model_dump(mode="json")
            for e in self.store.events(("tool_call",)):
                if (
                    e["actor"] == AGENT
                    and e["payload"].get("tool") == name
                    and e["payload"].get("arguments") == args_json
                ):  # scan/profile are fixed per spec version; a comparison of two trials too
                    raise DecisionRejected(
                        f"repeated tool call: {name}({canonical_json(args_json)}) was already "
                        f"made ({e['event_id']}) and its result cannot have changed; choose a "
                        "different action"
                    )
            return {"tool": tool, "args": args_json}
        if d.recipient != "engine" or d.message_type not in ("experiment_proposal", "completion"):
            raise DecisionRejected(
                "the single agent may only run an experiment or stop", "unauthorized"
            )
        if d.message_type == "experiment_proposal":
            return self._gate(d, ctx)
        return self._check_stop(d, ctx)

    def _gate(self, d: AgentDecision, ctx) -> dict:
        """The deterministic validation gate (G1-G5) that replaces reviewer approval."""
        b = self.state.budget
        plan_id = ctx.plan.plan_id if ctx.plan else None
        if not self._audit_ok(ctx):  # G1
            raise DecisionRejected(
                "G1 audit: run scan_data_risks for the current task spec first"
                if not scan_done(self.store, ctx.spec_version)
                else "G1 audit: the data is not ready for training"
            )
        if b.candidate_trials_remaining <= 0:  # G2
            raise DecisionRejected("G2 budget: candidate trial budget exhausted; stop instead")
        try:  # G3
            payload = ExperimentProposal.model_validate(d.payload)
        except ValidationError as exc:
            raise DecisionRejected(f"G3 bounds: invalid experiment: {_short(exc)}") from None
        spec_id = payload.spec.spec_id
        seen = {t["spec_id"] for t in self.store.trials(plan_id)} | {  # G4
            p["spec_id"] for p in self.store.proposals(plan_id) if p["status"] != "abandoned"
        }
        if spec_id in seen:
            raise DecisionRejected(f"G4 novelty: duplicate experiment: spec {spec_id[:8]} tried")
        try:  # G5
            _check_evidence(payload.model_dump(mode="json"), d.evidence, self._eligible(ctx))
        except EvidenceRuleError as exc:
            raise DecisionRejected(f"G5 evidence: {exc}") from None
        if payload.builds_on is not None:
            t = self.store.trial(payload.builds_on)
            if t is None or t["status"] != "completed" or t["feature_plan_id"] != plan_id:
                raise DecisionRejected(f"G5 evidence: builds_on {payload.builds_on} is not current")
        return {
            "payload": payload.model_dump(mode="json"),
            "proposal_id": self.store.next_id("P"),
            "spec_id": spec_id,
        }

    def _check_stop(self, d: AgentDecision, ctx) -> dict:
        from experimentlab.orchestration.contracts import Completion

        try:
            payload = Completion.model_validate(d.payload)
        except ValidationError as exc:
            raise DecisionRejected(f"invalid stop: {_short(exc)}") from None
        reason = payload.reason
        b = self.state.budget
        if reason not in SINGLE_STOP_REASONS:
            raise DecisionRejected(f"{reason!r} is not a stop reason of the single agent")
        if not d.evidence:
            raise DecisionRejected("a stop must cite the evidence it rests on")
        if reason == "candidate_budget_exhausted" and b.candidate_trials_remaining > 0:
            raise DecisionRejected("candidate budget is not exhausted")
        if reason == "no_eligible_experiments" and b.candidate_trials_remaining <= 0:
            raise DecisionRejected(
                "the candidate budget is exhausted: the accurate reason is "
                "candidate_budget_exhausted"
            )
        eligible = self._eligible(ctx)
        has_candidate, has_comparison = reserve_inputs(ctx, self.store)
        need = br.needed_for_experiment(self.workflow, has_comparison=has_comparison)
        problem = br.budget_stop_problem(
            reason, remaining=b.decisions_remaining, needed_for_next=need
        )
        if problem:
            raise DecisionRejected(problem)
        if reason == "insufficient_improvement" and has_candidate and len(eligible) >= 2:
            kinds = {c.trial_id: c.is_baseline for c in eligible}
            usable = [
                c["comparison_id"]
                for c in comparisons(self.store, eligible)
                if not (kinds.get(c["trial_a"]) and kinds.get(c["trial_b"]))
            ]
            if not set(usable) & set(d.evidence):
                raise DecisionRejected(
                    "insufficient_improvement is a judgement: cite an engine comparison "
                    "involving a candidate ("
                    + (", ".join(usable) if usable else "none yet: call compare_trials first")
                    + ")"
                )
        if payload.best_trial is not None:
            t = self.store.trial(payload.best_trial)
            if t is None or t["status"] != "completed" or t["stale"]:
                raise DecisionRejected(f"{payload.best_trial} is not a completed current trial")
            why = claim_problem(payload.best_trial, eligible, self.config.selection.tolerance)
            if why:
                raise DecisionRejected(f"contradicts the measured results: {why}")
        return {"payload": payload.model_dump(mode="json")}

    # ----------------------------------------------------------------- apply
    def _apply_tool(self, role, d, checked, ctx, pending, memory) -> str:
        event_id = super()._apply_tool(role, d, checked, ctx, pending, memory)
        if checked["tool"].name == "scan_data_risks":
            blocking = self._clarify(ctx)
            if blocking:
                self.terminate(
                    "task_not_eligible",
                    f"findings {blocking} need a human decision; the single-agent benchmark "
                    "strategy has no human channel",
                )
            elif self._audit_ok(ctx):
                self._budget(hops_without_progress=0)  # audit result = progress
        return event_id

    def _apply_message(self, role, d, checked, ctx, pending, memory) -> str:
        payload = dict(checked["payload"])
        if "evidence_resolution" in checked:  # original citations stay in ``evidence``
            payload["evidence_resolution"] = checked["evidence_resolution"]
        if d.message_type == "completion":
            eid = self._event(
                "message",
                AGENT,
                d.summary,
                payload,
                recipient="engine",
                message_type="completion",
                evidence=d.evidence,
            )
            memory |= d.memory_update
            self.store.save_memory(AGENT, memory)
            self.terminate(payload["reason"], d.summary, payload.get("best_trial"))
            return eid
        pid = checked["proposal_id"]
        payload["proposal_id"] = pid
        eid = self._event(
            "message",
            AGENT,
            d.summary,
            payload,
            recipient="engine",
            message_type="experiment_proposal",
            evidence=d.evidence,
        )
        proposal = {
            k: v for k, v in payload.items() if k not in ("proposal_id", "evidence_resolution")
        }
        self.store.add_proposal(proposal, checked["spec_id"], ctx.plan.plan_id, eid, pid)
        gate = self._event(
            "gate_passed",
            "engine",
            f"{pid} passed the deterministic validation gate ({GATE_VERSION}: audit, budget, "
            "bounds, novelty, evidence)",
            {"proposal_id": pid, "gate": GATE_VERSION, "checks": ["G1", "G2", "G3", "G4", "G5"]},
            evidence=(pid,),
            parent_id=eid,
        )
        self.store.set_proposal_status(pid, "approved", {"event_id": gate, "reasons": ["gate"]})
        memory |= d.memory_update
        self.store.save_memory(AGENT, memory)
        self._route("engine", gate)
        return eid

    def _execute_approved(self, ctx) -> None:
        gate = self.store.event(self.state.pending_message_id)
        pid = gate["payload"]["proposal_id"]
        prop = self.store.proposal(pid)
        spec = _SPEC.validate_python(prop["payload"]["spec"])
        b = self.state.budget
        existing = self.store.completed_trial_for_key(self._key(spec, ctx))
        if existing is not None or b.candidate_trials_remaining <= 0:
            with self.store.tx():
                self.store.set_proposal_status(pid, "abandoned")
                self._event(
                    "message",
                    "engine",
                    f"{pid} not executed",
                    {"ok": False, "proposal_id": pid, "status": "not_run"},
                    recipient=AGENT,
                    message_type="tool_result",
                    evidence=(pid,),
                    parent_id=gate["event_id"],
                )
                self._route(AGENT, None)
            return
        tid, result, eid = self._train_candidate(spec, ctx, pid, gate["event_id"], recipient=AGENT)
        with self.store.tx():
            memory = self.store.memory(AGENT)
            memory["last_tool_result"] = {
                "tool": "run_experiment",
                "ok": result.status == "completed",
                "output": {"trial_id": tid},
                "error": None,
                "event_id": eid,
            }
            self.store.save_memory(AGENT, memory)
            self._route(AGENT, None)

    def _design_cannot_finish(self, b) -> bool:
        return False


def _check_evidence(prop: dict, evidence: tuple[str, ...], eligible) -> None:
    """G5: the proposal half of evidence.check_approval, applied to the agent's own proposal."""
    problem = hypothesis_problem(prop)
    if problem:
        raise EvidenceRuleError(
            f"the hypothesis is not a meaningful testable statement ({problem}); write one "
            "sentence stating the expected effect on CV macro F1 and why"
        )
    done = [c.trial_id for c in eligible]
    if done and not set(done) & set(evidence):
        raise EvidenceRuleError(
            "cite at least one completed trial this experiment was weighed against "
            f"(available: {', '.join(done)})"
        )
    builds_on = prop.get("builds_on")
    if builds_on and builds_on not in evidence:
        raise EvidenceRuleError(f"the experiment builds on {builds_on}; cite it")


# =========================================================================== scripted agent


class ScriptedSingleAgent:
    """Deterministic single-agent policy for offline tests and demos of the single-agent
    engine. NOT a benchmark strategy (strategy B is the scripted four-role workflow) and
    never reported as an LLM evaluation."""

    name = "scripted-single-v1/agent"
    kind = "scripted"
    LADDER = (
        {"family": "logistic_regression", "alpha": 1.0, "class_weight": "balanced"},
        {"family": "random_forest", "n_estimators": 200, "max_depth": 8, "min_samples_leaf": 5},
        {
            "family": "random_forest",
            "n_estimators": 200,
            "max_depth": 8,
            "min_samples_leaf": 5,
            "class_weight": "balanced",
        },
        {"family": "random_forest", "n_estimators": 300, "max_depth": 16, "min_samples_leaf": 2},
        {"family": "logistic_regression", "alpha": 0.1},
        {"family": "logistic_regression", "alpha": 10.0, "class_weight": "balanced"},
    )

    def decide(self, obs) -> AgentDecision:
        v, b = obs.view, obs.budget
        if not v["scan_done"]:
            return AgentDecision(
                kind="tool",
                tool_call={"tool": "scan_data_risks", "arguments": {}},
                summary="Scan the data for risks before any training.",
            )
        trials = [t for t in v["trials"] if t["status"] == "completed"]
        ids = [t["trial_id"] for t in trials]
        tried = {canonical_json({k: x for k, x in t["spec"].items()}) for t in v["trials"]}
        ranking = v.get("ranking") or []
        best = next((r["trial_id"] for r in ranking if r["may_be_named_best"]), None)
        left = b["decisions_remaining"]
        if (
            b["candidate_trials_remaining"] > 0
            and left >= b["decisions_needed_for_next_experiment"]
        ):
            for spec in self.LADDER:
                full = _SPEC.validate_python(spec).model_dump(mode="json", exclude={"name"})
                if canonical_json(full) in tried:
                    continue
                return AgentDecision(
                    kind="message",
                    recipient="engine",
                    message_type="experiment_proposal",
                    payload={
                        "spec": {**spec, "name": "ladder"},
                        "hypothesis": "this configuration may raise mean macro F1 over the "
                        "best measured trial",
                        "rationale": "next ladder step",
                        "success_criterion": "mean macro F1 above the current best trial",
                        "builds_on": None,
                    },
                    summary="Run the next untried configuration of a fixed ladder.",
                    evidence=tuple(ids[:2]),
                )
        comps = v.get("comparisons") or []
        cand = [t["trial_id"] for t in trials if not t["is_baseline"]]
        if cand and not comps and len(trials) >= 2 and left >= 2:
            base = next(
                t["trial_id"] for t in trials if t["is_baseline"] and t["family"] != "majority"
            )
            top = best if best in cand else cand[0]
            return AgentDecision(
                kind="tool",
                tool_call={
                    "tool": "compare_trials",
                    "arguments": {"trial_a": top, "trial_b": base},
                },
                summary="Compare the best candidate with the logistic baseline per fold.",
            )
        if b["candidate_trials_remaining"] <= 0:
            reason = "candidate_budget_exhausted"
        elif left <= 0:
            reason = "decision_budget_exhausted"
        elif left < b["decisions_needed_for_next_experiment"]:
            reason = "insufficient_decision_budget"
        else:
            reason = "no_eligible_experiments"
        if cand and comps and reason == "no_eligible_experiments":
            reason = "insufficient_improvement"
        return AgentDecision(
            kind="message",
            recipient="engine",
            message_type="completion",
            payload={"reason": reason, "best_trial": best},
            summary=f"Stop: {reason}.",
            evidence=tuple(x for x in ([c["comparison_id"] for c in comps[-1:]] + ids[:1]) if x),
        )
