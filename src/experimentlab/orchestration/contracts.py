"""Typed contracts for agent communication. Reuses Phase 2 records (ExperimentSpec,
TrialResult); everything here forbids unknown fields.

Trust boundary: an ``AgentDecision`` is untrusted input from a policy (later an LLM).
The engine validates it, then creates the ``AgentMessage`` itself, assigning ids, sender and
timestamp. Agents cannot create ``tool_result`` messages, choose proposal/trial ids or
write scores; those come only from the engine.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from experimentlab.contracts import ExperimentSpec

Role = Literal["supervisor", "auditor", "designer", "reviewer"]
Participant = Literal["supervisor", "auditor", "designer", "reviewer", "engine", "human"]
ROLES: tuple[Role, ...] = ("supervisor", "auditor", "designer", "reviewer")

MessageType = Literal[
    "delegate_task",
    "findings",
    "experiment_proposal",
    "approval",
    "rejection",
    "revision_request",
    "review_result",
    "tool_result",
    "human_clarification_request",
    "human_response",
    "completion",
    "failure",
]

TerminationReason = Literal[
    "candidate_budget_exhausted",
    "decision_budget_exhausted",
    "insufficient_decision_budget",
    "no_eligible_experiments",
    "insufficient_improvement",
    "reviewer_recommended_stop",
    "unresolved_disagreement",
    "no_progress",
    "repeated_invalid_decisions",
    "max_steps_reached",
    "timeout",
    "task_not_eligible",
    "unrecoverable_failure",
    "user_cancelled",
    "context_overflow",
    "token_budget_exhausted",
]

RequestedChange = Literal["simpler", "reduce_variance", "controlled_comparison", "different_family"]


class _Rec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ----------------------------------------------------------------------------- decisions


class ToolCall(_Rec):
    tool: str = Field(min_length=1, max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)


class AgentDecision(_Rec):
    """What a policy returns: exactly one tool call OR one message, plus a short summary.

    ``summary`` is a concise, evidence-based justification. It is not hidden reasoning,
    and none is requested or stored.
    """

    kind: Literal["tool", "message"]
    tool_call: ToolCall | None = None
    recipient: Participant | None = None
    message_type: MessageType | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    summary: str = Field(min_length=1, max_length=300)
    evidence: tuple[str, ...] = Field(default=(), max_length=20)
    memory_update: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one_action(self) -> AgentDecision:
        if self.kind == "tool" and (self.tool_call is None or self.message_type is not None):
            raise ValueError("a tool decision needs tool_call and no message fields")
        if self.kind == "message" and (
            self.tool_call is not None or self.recipient is None or self.message_type is None
        ):
            raise ValueError("a message decision needs recipient and message_type, no tool_call")
        return self


# ----------------------------------------------------------------------------- payloads


class DelegateTask(_Rec):
    task: Literal["audit", "design", "review_results"]
    guidance: str = Field(default="", max_length=300)
    allocated_trials: int = Field(default=0, ge=0, le=50)
    requested_change: RequestedChange | None = None


class Findings(_Rec):
    status: Literal["clear", "needs_clarification"]
    finding_ids: tuple[str, ...] = ()
    note: str = Field(default="", max_length=300)


class ExperimentProposal(_Rec):
    spec: ExperimentSpec
    hypothesis: str = Field(min_length=10, max_length=300)
    rationale: str = Field(min_length=3, max_length=40)
    success_criterion: str = Field(min_length=5, max_length=200)
    builds_on: str | None = Field(default=None, description="Trial id this proposal extends.")
    revision_of: str | None = Field(default=None, description="Proposal id being revised.")


class ProposalReview(_Rec):
    """Payload of approval / revision_request / rejection."""

    proposal_id: str
    reasons: tuple[str, ...] = Field(min_length=1, max_length=5)
    requested_change: RequestedChange | None = None
    tests: str | None = Field(
        default=None, max_length=200, description="What the experiment tests (required to approve)."
    )


class ReviewResult(_Rec):
    verdict: Literal["continue", "recommend_stop", "improvement_not_supported", "high_variance"]
    reasons: tuple[str, ...] = Field(min_length=1, max_length=5)
    best_trial: str | None = None
    requested_change: RequestedChange | None = None
    comparison_id: str | None = Field(
        default=None, description="Event id of the engine-computed compare_trials result cited."
    )


class HumanQuestion(_Rec):
    finding_id: str
    choices: tuple[str, ...] = Field(min_length=1)


class HumanClarificationRequest(_Rec):
    questions: tuple[HumanQuestion, ...] = Field(min_length=1, max_length=20)


class Completion(_Rec):
    reason: TerminationReason
    best_trial: str | None = None


class Failure(_Rec):
    reason: Literal["no_eligible_experiment", "cannot_proceed"]
    detail: str = Field(default="", max_length=300)


PAYLOAD_MODELS: dict[str, type[BaseModel]] = {
    "delegate_task": DelegateTask,
    "findings": Findings,
    "experiment_proposal": ExperimentProposal,
    "approval": ProposalReview,
    "revision_request": ProposalReview,
    "rejection": ProposalReview,
    "review_result": ReviewResult,
    "human_clarification_request": HumanClarificationRequest,
    "completion": Completion,
    "failure": Failure,
}

# message_type -> (allowed senders, allowed recipients). Agents can never send tool_result
# or human_response: those are created by the engine and the human CLI respectively.
MESSAGE_RULES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "delegate_task": (frozenset({"supervisor"}), frozenset({"auditor", "designer", "reviewer"})),
    "findings": (frozenset({"auditor"}), frozenset({"supervisor"})),
    "human_clarification_request": (frozenset({"auditor"}), frozenset({"human"})),
    "experiment_proposal": (frozenset({"designer"}), frozenset({"reviewer"})),
    "approval": (frozenset({"reviewer"}), frozenset({"engine"})),
    "revision_request": (frozenset({"reviewer"}), frozenset({"designer"})),
    "rejection": (frozenset({"reviewer"}), frozenset({"supervisor"})),
    "review_result": (frozenset({"reviewer"}), frozenset({"supervisor"})),
    "failure": (frozenset({"auditor", "designer", "reviewer"}), frozenset({"supervisor"})),
    "completion": (frozenset({"supervisor"}), frozenset({"engine"})),
}

# Human answer choices allowed per finding code (mapped to TaskSpec fields by the engine).
CHOICES_BY_CODE: dict[str, tuple[str, ...]] = {
    "possible_identifier": ("identifier", "exclude", "keep_as_feature"),
    "possible_entity_grouping": ("identifier", "exclude", "keep_as_feature"),
    "temporal_column": ("exclude", "keep_as_feature"),
    "high_cardinality": ("exclude", "keep_as_feature"),
    "possible_leakage": ("unavailable_at_prediction", "exclude", "keep_as_feature"),
    "duplicate_rows": ("drop_exact", "keep"),
    "missing_target_values": ("drop_rows",),
}


# ----------------------------------------------------------------------------- records


class AgentMessage(_Rec):
    message_id: str
    run_id: str
    sender: Participant
    recipient: Participant
    message_type: MessageType
    parent_id: str | None = None
    timestamp: str
    payload: dict[str, Any] = Field(default_factory=dict)
    evidence: tuple[str, ...] = ()
    summary: str = ""


class ToolResult(_Rec):
    tool: str
    ok: bool
    output: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class BudgetState(_Rec):
    decisions_used: int = 0
    decisions_limit: int
    candidate_trials_used: int = 0
    candidate_trials_limit: int
    invalid_decisions: int = 0
    invalid_limit: int = 3
    revision_requests: int = 0
    escalations: int = 0
    hops_without_progress: int = 0
    max_hops_without_progress: int = 12
    allocation_remaining: int = 0
    active_seconds: float = 0.0
    wall_time_limit: float
    tokens_used: int = 0  # prompt + output tokens *reported* by the model (never estimated)
    token_limit: int | None = None  # local mode only

    @property
    def decisions_remaining(self) -> int:
        return self.decisions_limit - self.decisions_used

    @property
    def candidate_trials_remaining(self) -> int:
        return self.candidate_trials_limit - self.candidate_trials_used


class RunState(_Rec):
    run_id: str
    mode: Literal["scripted", "local"] = "scripted"
    status: str
    stage: str
    next_actor: str
    pending_message_id: str | None = None
    task_spec_version: int = 1
    feature_plan_id: str | None = None
    termination_reason: TerminationReason | None = None
    termination_detail: str = ""
    pause_reason: str = ""  # why the run is PAUSED (e.g. inference unavailable)
    budget: BudgetState


class AgentObservation(_Rec):
    """Everything a policy may see for one decision. Built by views.py per role."""

    run_id: str
    role: Role
    stage: str
    inbox: tuple[AgentMessage, ...] = ()
    view: dict[str, Any] = Field(default_factory=dict)
    memory: dict[str, Any] = Field(default_factory=dict)
    budget: dict[str, int | float] = Field(default_factory=dict)
    last_error: str | None = None
