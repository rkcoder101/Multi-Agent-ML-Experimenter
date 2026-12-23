"""Exceptions a policy may raise. They let the engine tell *what kind* of failure happened
without knowing anything about how a policy works (rules, a local LLM, a test double).

    InvalidDecision     the policy produced output, but not a usable decision
                        (malformed JSON, schema violation, empty or truncated response).
                        Repairable: the engine records it and allows the configured repair.
    PolicyUnavailable   the policy could not produce output at all (service down, model
                        missing, HTTP error, timeout). Not repaired or retried automatically:
                        the run is PAUSED with the reason, and `run resume` tries again.
    ContextOverflow     the minimum required context does not fit the model's window.
                        The run FAILS with ``context_overflow``; a config change is needed.

Engine-side rejections (unknown tool, permission, evidence, budget, ...) are raised by the
engine itself as ``DecisionRejected``; policies never decide whether an action is allowed.
"""

from __future__ import annotations

# Validation levels, in the order a decision passes them.
SYNTAX = ("invalid_json", "empty_response", "truncated_response")  # level 1: is it JSON?
SCHEMA = ("schema_invalid",)  # level 2: does it match the decision schema?
SEMANTIC = ("semantic_invalid",)  # level 3: do ids, budgets, state make sense?
AUTHORIZATION = ("unauthorized",)  # level 4: may this role do this, now?
TRANSPORT = ("unavailable", "timeout", "http_error", "model_unavailable", "context_overflow")


class PolicyError(Exception):
    def __init__(self, category: str, detail: str):
        super().__init__(f"{category}: {detail}")
        self.category = category
        self.detail = detail[:500]


class InvalidDecision(PolicyError):
    """Output was produced but is not a valid decision (levels 1-2). Repairable."""


class PolicyUnavailable(PolicyError):
    """No output could be produced (transport/model problem). The run pauses."""


class ContextOverflow(PolicyUnavailable):
    """The required context cannot fit the configured window. The run fails."""


class OwnershipError(RuntimeError):
    """Another live process already executes this run; it was not started twice."""
