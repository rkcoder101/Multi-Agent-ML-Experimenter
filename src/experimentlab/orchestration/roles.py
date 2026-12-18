"""Agent identities: role, responsibilities and permissions. No decision logic lives here.

Permissions have one source of truth each: tool permissions are on each Tool (tools.py),
message permissions are in contracts.MESSAGE_RULES. ``AgentSpec`` only describes the agent
for traces and documentation, and derives its permission lists from those tables.
"""

from __future__ import annotations

from dataclasses import dataclass

from experimentlab.orchestration.contracts import MESSAGE_RULES, ROLES, Role


@dataclass(frozen=True)
class AgentSpec:
    role: Role
    agent_id: str
    title: str
    responsibilities: tuple[str, ...]

    def message_types(self) -> list[str]:
        return sorted(t for t, (senders, _) in MESSAGE_RULES.items() if self.role in senders)


AGENTS: dict[str, AgentSpec] = {
    "supervisor": AgentSpec(
        "supervisor",
        "agent.supervisor",
        "Supervisor",
        (
            "delegate audit, design and result review",
            "allocate candidate trials",
            "resolve disagreements using recorded evidence",
            "decide when to stop (never overrides validation rules)",
        ),
    ),
    "auditor": AgentSpec(
        "auditor",
        "agent.auditor",
        "Data auditor",
        (
            "inspect the development-data profile and risk scan",
            "flag identifiers, leakage signals and data-quality issues",
            "request human clarification; never trains models",
        ),
    ),
    "designer": AgentSpec(
        "designer",
        "agent.designer",
        "Experiment designer",
        (
            "propose bounded experiment specs with a hypothesis",
            "adapt to reviewer feedback and measured results",
            "never repeat completed experiments",
        ),
    ),
    "reviewer": AgentSpec(
        "reviewer",
        "agent.reviewer",
        "Independent reviewer",
        (
            "approve, reject or request revision of proposals",
            "check fold variability and unsupported improvement claims",
            "recommend stopping; never edits results, never sees the holdout",
        ),
    ),
}

assert set(AGENTS) == set(ROLES)
