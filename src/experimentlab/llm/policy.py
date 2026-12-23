"""``LocalLLMPolicy``: a role policy whose decisions come from a local model.

Pipeline for one decision (each step separate and testable):

    observation --actions.situation_for--> action menu + schema
                --context.build_turn_context--> bounded, sanitised user message
                --provider.chat--> raw model text            (no DB transaction is open)
                --_parse--> JSON syntax, then schema         (levels 1-2, here)
                --option.build--> AgentDecision              (engine: levels 3-4)

Failures are typed for the engine: ``InvalidDecision`` (repairable output problems),
``PolicyUnavailable`` (transport/model problems: the run pauses), ``ContextOverflow``.
There is no fallback to scripted decisions anywhere in this module.

``last_inference`` holds metadata for the engine's attempt record. The raw response text is
included only for optional debugging storage (``ollama.record_responses``); prompts are
never stored, only their version and hashes.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from typing import Any

from experimentlab.config import AppConfig
from experimentlab.llm.actions import SCHEMA_VERSION, situation_for
from experimentlab.llm.client import OllamaError
from experimentlab.llm.context import OUTPUT_MARGIN_TOKENS, build_turn_context, estimate_tokens
from experimentlab.llm.prompts import PROMPT_VERSION, prompt_hash, system_prompt
from experimentlab.llm.provider import ChatProvider, FaultInjectingProvider, OllamaProvider
from experimentlab.orchestration.contracts import ROLES, AgentDecision, AgentObservation
from experimentlab.orchestration.errors import InvalidDecision, PolicyUnavailable


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class LocalLLMPolicy:
    kind = "local"

    def __init__(self, role: str, provider: ChatProvider, config: AppConfig) -> None:
        if role not in ROLES:
            raise ValueError(role)
        self.role = role
        self.provider = provider
        self.config = config
        self.name = f"local-{PROMPT_VERSION}/{role}"
        self.last_inference: dict | None = None
        self.model_info: dict | None = None

    def preflight(self) -> dict:
        """Check the model is installed locally. Raises PolicyUnavailable otherwise."""
        try:
            self.model_info = self.provider.preflight()
        except OllamaError as exc:
            raise PolicyUnavailable(exc.category, exc.detail) from None
        return self.model_info

    # ------------------------------------------------------------------ decide
    # hooks (the single-agent policy overrides these; llm/single_agent.py)
    def _situation(self, obs):
        return situation_for(obs, self.config)

    def _system(self) -> str:
        return system_prompt(self.role)

    def _prompt_meta(self) -> dict:
        return {"prompt_version": PROMPT_VERSION, "prompt_hash": prompt_hash(self.role)}

    def _context(self, obs, sit, max_tokens: int):
        return build_turn_context(
            obs, sit, max_tokens=max_tokens, folds=self.config.budget.cv_folds
        )

    def decide(self, obs: AgentObservation) -> AgentDecision:
        sit = self._situation(obs)
        system = self._system()
        settings = self.provider.settings()
        options = settings.get("options", {})
        num_ctx = self.config.ollama.num_ctx  # the run's config is the single source
        num_predict = self.config.ollama.num_predict
        budget = num_ctx - num_predict - estimate_tokens(system) - OUTPUT_MARGIN_TOKENS
        meta: dict[str, Any] = {
            "provider": settings.get("provider"),
            "model": settings.get("model"),
            "digest": (self.model_info or {}).get("digest"),
            **self._prompt_meta(),
            "schema_version": SCHEMA_VERSION,
            "options": options,
            "keep_alive": settings.get("keep_alive"),
            "repair": bool(obs.last_error),
            "actions_offered": [o.name for o in sit.options],
            "started_utc": _now(),
        }
        self.last_inference = meta
        ctx = self._context(obs, sit, max(0, budget))  # ContextOverflow before any call
        schema = sit.json_schema()
        meta |= {
            "schema_hash": sit.schema_hash(),
            "context_tokens_est": ctx.est_tokens,
            "context_level": ctx.level,
            "truncated": ctx.truncated,
            "context_hash": hashlib.sha256(ctx.text.encode()).hexdigest()[:16],
        }
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": ctx.text},
        ]
        t0 = time.monotonic()
        try:
            result = self.provider.chat(messages, schema)
        except OllamaError as exc:
            meta |= {"finished_utc": _now(), "wall_ms": round((time.monotonic() - t0) * 1000, 1)}
            meta["failure"] = exc.category
            raise PolicyUnavailable(exc.category, exc.detail) from None
        meta |= result.metadata() | {"finished_utc": _now(), "response_text": result.content}
        fault = getattr(self.provider, "last_fault", None)
        if fault:  # controlled demo only (FaultInjectingProvider): label the attempt
            meta["fault_injected"] = fault
            self.provider.last_fault = None
        option, out = self._parse(result.content, result.done_reason, sit)
        decision = option.build(out)
        meta["action"] = option.name
        if sit.notes:
            meta["policy_notes"] = list(sit.notes)
        return decision

    @staticmethod
    def _parse(content: str, done_reason: str | None, sit):
        if not content or not content.strip():
            raise InvalidDecision("empty_response", "the model returned an empty reply")
        if done_reason == "length":
            raise InvalidDecision(
                "truncated_response",
                "the reply hit the output token limit before the JSON was complete; "
                "keep summary and text fields short",
            )
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise InvalidDecision(
                "invalid_json", f"reply is not valid JSON ({exc.msg} at char {exc.pos})"
            ) from None
        return sit.parse(data)


def local_policies(
    config: AppConfig, provider: ChatProvider | None = None, *, corrupt_role: str | None = None
) -> dict:
    """One shared provider (one loaded model) for all four roles. No network call here.

    ``corrupt_role`` (TEST/DEMO ONLY) wraps the provider in FaultInjectingProvider."""
    if config.mode != "local":
        raise ValueError("local_policies requires mode='local'")
    provider = provider or OllamaProvider(config.ollama)
    if corrupt_role is not None:
        provider = FaultInjectingProvider(provider, corrupt_role)
    return {role: LocalLLMPolicy(role, provider, config) for role in ROLES}


def preflight(policies: dict) -> dict | None:
    """Run the shared provider's preflight once; returns model info for local policies."""
    p = policies.get("supervisor") or next(iter(policies.values()), None)
    if getattr(p, "kind", "scripted") != "local":
        return None
    info = p.preflight()
    for other in policies.values():
        other.model_info = info
    return info
