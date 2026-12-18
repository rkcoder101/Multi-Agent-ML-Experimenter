"""Two explicit state machines.

Run lifecycle (persisted ``runs.status``):

    CREATED -> VALIDATING -> RUNNING -> COMPLETED
                   |  ^        |  |  \\-> FAILED / CANCELLED
                   |  |        |  +-> PAUSED -> RUNNING
                   |  +--------+-> WAITING_FOR_HUMAN -> VALIDATING (after a validated answer)
                   +-> FAILED (task not eligible)

Workflow stage inside RUNNING (persisted ``runs.stage``): who holds the turn.

    SUPERVISING -> AUDITING | PLANNING | REVIEWING
    AUDITING    -> AUDITING (tool) | SUPERVISING
    PLANNING    -> PLANNING (repair) | REVIEWING | SUPERVISING
    REVIEWING   -> REVIEWING (tool) | EXECUTING (approval only) | PLANNING | SUPERVISING
    EXECUTING   -> SUPERVISING

PLANNING -> EXECUTING is deliberately absent: nothing trains without a reviewer approval.
"""

from __future__ import annotations

from enum import StrEnum


class RunStatus(StrEnum):
    CREATED = "CREATED"
    VALIDATING = "VALIDATING"
    RUNNING = "RUNNING"
    WAITING_FOR_HUMAN = "WAITING_FOR_HUMAN"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class Stage(StrEnum):
    SUPERVISING = "SUPERVISING"
    AUDITING = "AUDITING"
    PLANNING = "PLANNING"
    REVIEWING = "REVIEWING"
    EXECUTING = "EXECUTING"


TERMINAL = frozenset({RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED})

LIFECYCLE: dict[RunStatus, frozenset[RunStatus]] = {
    RunStatus.CREATED: frozenset({RunStatus.VALIDATING, RunStatus.CANCELLED}),
    RunStatus.VALIDATING: frozenset({RunStatus.RUNNING, RunStatus.FAILED, RunStatus.CANCELLED}),
    RunStatus.RUNNING: frozenset(
        {
            RunStatus.WAITING_FOR_HUMAN,
            RunStatus.PAUSED,
            RunStatus.COMPLETED,
            RunStatus.FAILED,
            RunStatus.CANCELLED,
        }
    ),
    RunStatus.WAITING_FOR_HUMAN: frozenset({RunStatus.VALIDATING, RunStatus.CANCELLED}),
    RunStatus.PAUSED: frozenset({RunStatus.RUNNING, RunStatus.CANCELLED}),
    RunStatus.COMPLETED: frozenset(),
    RunStatus.FAILED: frozenset(),
    RunStatus.CANCELLED: frozenset(),
}

STAGES: dict[Stage, frozenset[Stage]] = {
    Stage.SUPERVISING: frozenset({Stage.AUDITING, Stage.PLANNING, Stage.REVIEWING}),
    Stage.AUDITING: frozenset({Stage.SUPERVISING}),
    Stage.PLANNING: frozenset({Stage.REVIEWING, Stage.SUPERVISING}),
    Stage.REVIEWING: frozenset({Stage.EXECUTING, Stage.PLANNING, Stage.SUPERVISING}),
    Stage.EXECUTING: frozenset({Stage.SUPERVISING}),
}

STAGE_OF_ACTOR = {
    "supervisor": Stage.SUPERVISING,
    "auditor": Stage.AUDITING,
    "designer": Stage.PLANNING,
    "reviewer": Stage.REVIEWING,
    "engine": Stage.EXECUTING,
}


class InvalidTransition(RuntimeError):
    pass


def check_lifecycle(old: RunStatus, new: RunStatus) -> RunStatus:
    if new not in LIFECYCLE[old]:
        raise InvalidTransition(f"run status {old} -> {new} is not allowed")
    return new


def check_stage(old: Stage, new: Stage) -> Stage:
    """Staying in the same stage (a tool call or a repair) is always allowed."""
    if new != old and new not in STAGES[old]:
        raise InvalidTransition(f"stage {old} -> {new} is not allowed")
    return new
