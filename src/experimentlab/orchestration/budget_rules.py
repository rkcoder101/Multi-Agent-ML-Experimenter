"""Stage-aware decision reserve and budget termination reasons (Phase 6).

Replaces the fixed ``decision_reserve = 7`` of Phases 4-5. A fixed reserve was arbitrary:
with a 14-decision budget it held back half the budget, and the stop it allowed was
labelled ``decision_budget_exhausted`` while six decisions were left (Phase 5 review A).

Here the reserve is *derived* from the message rules: the number of agent decisions the
workflow must still make to finish what the next operation starts. Nothing is a tuned
percentage.

Multi-agent workflow (four roles, engine message rules):

    one more experiment  supervisor delegate_task(design)
                         designer   experiment_proposal
                         reviewer   approval                      -> 3 decisions
    reviewed close       supervisor delegate_task(review_results)
                         reviewer   [compare_trials, only if no paired comparison of a
                                     candidate exists yet: the evidence rule requires one]
                         reviewer   review_result
                         supervisor completion                    -> 3, or 4

Single-agent workflow (benchmark strategy C, ``single_agent.py``):

    one more experiment  run_experiment                            -> 1 decision
    evidence-backed close [compare_trials, if no paired comparison of a candidate exists]
                         stop                                      -> 1, or 2

A stop that needs no judgement (no completed candidate) costs only the completion.

Counts are taken *after* the decision being made: the engine reserves a decision before it
calls the policy, so ``decisions_remaining`` in an observation already excludes it.

Termination reasons recorded for budgets:

* ``decision_budget_exhausted``: no decision remains.
* ``insufficient_decision_budget``: decisions remain, but fewer than the next operation
  needs (another experiment followed by a proper close). The record names the reserve.

Revision rounds and repairs are not reserved in advance: they are not certain to happen,
and reserving for them would cost every run decisions it may never need. If one happens in
the last cycle the engine ends the run with ``decision_budget_exhausted``, which is then
literally true.
"""

from __future__ import annotations

from dataclasses import dataclass

RULE_VERSION = "stage-aware-reserve-v1"


@dataclass(frozen=True)
class Workflow:
    name: str
    experiment: int  # decisions from "start one more experiment" to the training call
    close: int  # decisions for an evidence-backed close when a comparison already exists
    comparison: int = 1  # extra decision when no paired comparison of a candidate exists


MULTI_AGENT = Workflow("multi_agent", experiment=3, close=3)
SINGLE_AGENT = Workflow("single_agent", experiment=1, close=1)


def close_cost(wf: Workflow, *, has_candidate: bool, has_comparison: bool) -> int:
    """Decisions for a proper close, including the closing decision itself."""
    if not has_candidate:
        return 1  # nothing to judge: the completion alone
    return wf.close + (0 if has_comparison else wf.comparison)


def needed_for_experiment(wf: Workflow, *, has_comparison: bool) -> int:
    """Decisions that must remain *after* a decision that starts one more experiment, so
    that the experiment can run and the run can still close with evidence afterwards.
    After a new trial a candidate exists, so the close is a judged close."""
    return (wf.experiment - 1) + close_cost(wf, has_candidate=True, has_comparison=has_comparison)


def needed_for_close(wf: Workflow, *, has_candidate: bool, has_comparison: bool) -> int:
    """Decisions that must remain after a decision that starts a reviewed close."""
    return close_cost(wf, has_candidate=has_candidate, has_comparison=has_comparison) - 1


def physical_minimum(wf: Workflow) -> int:
    """Decisions that must remain after starting an experiment for it to reach training at
    all (multi-agent: proposal + approval). The engine refuses to start one with fewer."""
    return wf.experiment - 1


def budget_view(wf: Workflow, *, remaining: int, has_candidate: bool, has_comparison: bool) -> dict:
    """Engine-computed reserve figures shown to policies (scripted and LLM alike)."""
    return {
        "decisions_needed_for_next_experiment": needed_for_experiment(
            wf, has_comparison=has_comparison
        ),
        "decisions_needed_to_close": needed_for_close(
            wf, has_candidate=has_candidate, has_comparison=has_comparison
        ),
    }


def budget_stop_problem(reason: str, *, remaining: int, needed_for_next: int) -> str | None:
    """Why a claimed budget stop is untrue, or None. ``remaining`` excludes the stop."""
    if reason == "decision_budget_exhausted" and remaining != 0:
        return (
            f"decision_budget_exhausted is not true: {remaining} decisions remain. If they "
            f"are too few for another experiment and a proper close ({needed_for_next}), "
            "the reason is insufficient_decision_budget"
        )
    if reason == "insufficient_decision_budget":
        if remaining == 0:
            return "no decision remains: the reason is decision_budget_exhausted"
        if remaining >= needed_for_next:
            return (
                f"insufficient_decision_budget is not true: {remaining} decisions remain and "
                f"another experiment with a proper close needs {needed_for_next}"
            )
    return None


def budget_record(*, limit: int, used: int, required_reserve: int | None, workflow: str) -> dict:
    """What a termination records about the decision budget."""
    return {
        "total": limit,
        "consumed": used,
        "remaining": limit - used,
        "required_reserve": required_reserve,
        "workflow": workflow,
        "rule": RULE_VERSION,
    }
