"""Benchmark strategy A: seeded random search, with no agents and no LLM.

It runs inside the same engine as the agent workflows (``Orchestrator``) and reuses its
preparation, audit scan, fixed baselines, trial reservation, training tool, trial keys,
budgets, crash recovery, termination record and selection preview. Only the decision
source differs: the next candidate is the next untried spec of a seeded sequence drawn from
the shared search space (``search_space.random_sequence``).

Audit gate: the same deterministic ``scan_data_risks`` scan the auditor uses runs first
(recorded as an engine tool call). If it finds anything that needs a human decision, the
run ends ``task_not_eligible``: random search has no one to ask.

Resume: the sequence depends only on the seed. On resume, completed and failed specs are
skipped; an interrupted spec (crash during training) is retried if budget remains, the same
rule as the agent workflows.
"""

from __future__ import annotations

from experimentlab.orchestration.engine import Orchestrator
from experimentlab.orchestration.state import TERMINAL, RunStatus
from experimentlab.orchestration.tools import ToolEnv
from experimentlab.orchestration.views import scan_done
from experimentlab.search_space import SPACE_VERSION, random_sequence

POLICY_NAME = f"random-search/{SPACE_VERSION}"


class RandomSearchOrchestrator(Orchestrator):
    required_roles: tuple[str, ...] = ()
    strategy = "random_search"

    def __init__(self, store, policies=None, *, search_seed: int, **kw):
        super().__init__(store, policies or {}, **kw)
        self.search_seed = search_seed

    def _run(self, max_steps: int | None):
        if self.store.flags()["cancel"]:
            self.terminate("user_cancelled", "cancel requested before the run continued")
            return self.state
        with self.store.tx():
            if self.state.status == RunStatus.CREATED:
                self._set_status(RunStatus.VALIDATING, "validating task and data")
            elif self.state.status == RunStatus.PAUSED:
                self.store.set_flag("pause_requested", False)
                self._set_status(RunStatus.RUNNING, "resumed")
            elif self.state.status == RunStatus.RUNNING:
                self._event("run_recovered", "engine", "resuming random search after a crash")
            self._save(next_actor="engine")
        ctx = self._prepare()
        self._ctx = ctx
        if self.state.status != RunStatus.RUNNING:
            return self.state

        if not scan_done(self.store, ctx.spec_version):
            self._engine_tool("scan_data_risks", ctx)
        clarify = [f for f in self.store.findings(ctx.spec_version) if f["severity"] == "clarify"]
        if clarify or not ctx.ready or ctx.setup_error is not None:
            why = (
                f"findings {[f['finding_id'] for f in clarify]} need a human decision"
                if clarify
                else "development data is not ready"
            )
            self.terminate("task_not_eligible", f"random search cannot proceed: {why}")
            return self.state
        self._ensure_baselines(ctx)
        self._baselines_ok = True

        steps = 0
        while self.state.budget.candidate_trials_remaining > 0:
            self._tick()
            flags = self.store.flags()
            if flags["cancel"]:
                self.terminate("user_cancelled", "cancel requested")
                return self.state
            if flags["pause"] or (max_steps is not None and steps >= max_steps):
                with self.store.tx():
                    self.store.set_flag("pause_requested", False)
                    self._set_status(RunStatus.PAUSED, "paused")
                return self.state
            b = self.state.budget
            if b.active_seconds >= b.wall_time_limit:
                self.terminate("timeout", f"active time {b.active_seconds:.1f}s")
                return self.state
            spec = self._next_spec(ctx)
            if spec is None:
                self.terminate("no_eligible_experiments", "the sampler found no untried spec")
                return self.state
            self._train_candidate(spec, ctx, None, None, recipient="engine")
            steps += 1
        if RunStatus(self.state.status) not in TERMINAL:
            self._tick()
            self.terminate(
                "candidate_budget_exhausted",
                f"{self.state.budget.candidate_trials_used} sampled configurations "
                f"(seed {self.search_seed})",
            )
        return self.state

    def _route(self, actor: str, message_id: str | None) -> None:
        """No agents to route to: the engine drives every step."""
        self._save(next_actor="engine", pending_message_id=None)

    def _next_spec(self, ctx):
        """First spec of the seeded sequence not yet completed or failed on this plan."""
        plan_id = ctx.plan.plan_id
        done = {
            t["spec_id"]
            for t in self.store.trials(plan_id)
            if t["status"] in ("completed", "failed")
        }
        limit = self.state.budget.candidate_trials_limit
        for spec in random_sequence(self.search_seed, 4 * limit + 4):
            if spec.spec_id not in done:
                return spec
        return None

    def _engine_tool(self, name: str, ctx) -> dict:
        """Run a read-only tool as the engine (no agent), recorded like an agent's call."""
        with self.store.tx():
            call = self._event(
                "tool_call",
                "engine",
                f"deterministic audit gate: {name}",
                {"tool": name, "arguments": {}},
            )
            output = self.registry.run(name, ToolEnv(ctx, self.store), {})
            self._event(
                "tool_result",
                "engine",
                f"{name} ok",
                {
                    "tool": name,
                    "ok": True,
                    "output": output,
                    "error": None,
                    "spec_version": ctx.spec_version,
                },
                parent_id=call,
            )
        return output

    def _budget_record(self) -> dict:
        b = self.state.budget
        return {
            "total": b.decisions_limit,
            "consumed": b.decisions_used,
            "remaining": b.decisions_remaining,
            "required_reserve": None,
            "workflow": "random_search (no agent decisions)",
            "rule": "not applicable",
        }
