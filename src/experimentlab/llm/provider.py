"""Model communication behind a small protocol, so policies can run against a test double.

``ChatProvider`` is the only thing ``LocalLLMPolicy`` needs from a model: ``preflight``
(is the configured model usable, and what exactly is it?) and ``chat`` (one structured
request). Providers raise ``OllamaError`` for transport and model problems; they never
interpret the model's answer.

One provider instance is shared by all four role policies, so the model is loaded once and
calls are strictly sequential (the engine makes one decision at a time).
"""

from __future__ import annotations

from typing import Protocol

from experimentlab.config import OllamaConfig
from experimentlab.llm.client import ChatResult, OllamaClient, OllamaError


class ChatProvider(Protocol):
    name: str

    def preflight(self) -> dict: ...

    def settings(self) -> dict: ...

    def chat(self, messages: list[dict], schema: dict) -> ChatResult: ...


class OllamaProvider:
    name = "ollama"

    def __init__(self, cfg: OllamaConfig, client: OllamaClient | None = None) -> None:
        if cfg.model is None:
            raise OllamaError("refused", "ollama.model is not configured")
        self.cfg = cfg
        self.client = client or OllamaClient(
            cfg.base_url,
            connect_timeout=cfg.connect_timeout_seconds,
            read_timeout=cfg.timeout_seconds,
        )
        self._info: dict | None = None

    def options(self) -> dict:
        opts = {
            "temperature": self.cfg.temperature,
            "num_ctx": self.cfg.num_ctx,
            "num_predict": self.cfg.num_predict,
        }
        if self.cfg.seed is not None:
            opts["seed"] = self.cfg.seed
        return opts

    def settings(self) -> dict:
        return {
            "provider": self.name,
            "model": self.cfg.model,
            "options": self.options(),
            "keep_alive": self.cfg.keep_alive,
            "timeout_seconds": self.cfg.timeout_seconds,
        }

    def preflight(self) -> dict:
        """Server reachable, model installed locally and not remote. Cached per process."""
        if self._info is None:
            version = self.client.version()
            info = self.client.check_model(self.cfg.model)
            self._info = {"provider": self.name, "ollama_version": version, **info}
        return self._info

    def chat(self, messages: list[dict], schema: dict) -> ChatResult:
        return self.client.chat(
            self.cfg.model,
            messages,
            schema,
            options=self.options(),
            keep_alive=self.cfg.keep_alive,
        )


class FaultInjectingProvider:
    """TEST/DEMO ONLY: wraps a real provider and corrupts the first reply for one role.

    Used for the labelled controlled scenario "an invalid decision is corrected": the
    corruption sets an out-of-range hyperparameter (or an invented evidence id), the engine
    rejects it, and the *real* model must repair it from the engine's feedback. The fault is
    recorded on the attempt (``fault_injected``) and in the run's model description.
    """

    controlled_fault = True  # start_run refuses this provider unless controlled_demo=True

    def __init__(self, inner: ChatProvider, role: str) -> None:
        self.inner = inner
        self.role = role
        self.name = inner.name
        self.done = False
        self.last_fault: str | None = None

    def preflight(self) -> dict:
        return {**self.inner.preflight(), "fault_injection": f"corrupt first {self.role} reply"}

    def settings(self) -> dict:
        return self.inner.settings()

    def chat(self, messages: list[dict], schema: dict) -> ChatResult:
        import json
        from dataclasses import replace

        result = self.inner.chat(messages, schema)
        if self.done or f"You are the {_TITLES[self.role]}." not in messages[0]["content"]:
            return result
        try:
            data = json.loads(result.content)
        except json.JSONDecodeError:
            return result
        self.done = True
        if data.get("family") == "random_forest":
            before, data["max_depth"] = data.get("max_depth"), 999
            self.last_fault = f"max_depth {before} -> 999 (bound 1..32)"
        elif data.get("family") == "logistic_regression":
            before, data["alpha"] = data.get("alpha"), 1e6
            self.last_fault = f"alpha {before} -> 1e6 (bound 0.001..1000)"
        else:
            data["evidence"] = ["T99"]
            self.last_fault = "evidence -> ['T99'] (invented id)"
        return replace(result, content=json.dumps(data))


_TITLES = {
    "supervisor": "supervisor",
    "auditor": "data auditor",
    "designer": "experiment designer",
    "reviewer": "independent reviewer",
}
