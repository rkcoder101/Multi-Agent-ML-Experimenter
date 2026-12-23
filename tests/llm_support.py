"""Test doubles for the local-LLM path: a fake ChatProvider and canned responders.

Nothing here talks to a network. A run driven by these is a *mocked* run, never evidence
of model behaviour.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import ClassVar

from experimentlab.config import AppConfig, validate_config
from experimentlab.llm.client import ChatResult, OllamaError
from experimentlab.llm.policy import local_policies

FAKE_INFO = {
    "provider": "fake",
    "model": "fake-model:test",
    "digest": "0" * 64,
    "ollama_version": "test",
}


def reply(obj, *, done_reason="stop", prompt_tokens=100, output_tokens=40) -> ChatResult:
    content = obj if isinstance(obj, str) else json.dumps(obj)
    return ChatResult(
        content=content,
        done_reason=done_reason,
        model="fake-model:test",
        wall_ms=1.0,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        load_ms=0.1,
        prompt_eval_ms=0.2,
        eval_ms=0.3,
        total_ms=0.6,
    )


@dataclass
class Call:
    role: str
    system: str
    user: str
    schema: dict


Responder = Callable[[Call], "ChatResult | str | dict | Exception"]


@dataclass
class FakeProvider:
    responder: Responder
    name: str = "fake"
    calls: list[Call] = field(default_factory=list)
    preflight_error: OllamaError | None = None

    def preflight(self) -> dict:
        if self.preflight_error:
            raise self.preflight_error
        return dict(FAKE_INFO)

    def settings(self) -> dict:
        return {
            "provider": self.name,
            "model": FAKE_INFO["model"],
            "options": {"temperature": 0.0, "seed": 42, "num_ctx": 4096, "num_predict": 400},
            "keep_alive": "10m",
        }

    def chat(self, messages, schema) -> ChatResult:
        role = _role_of(messages[0]["content"])
        call = Call(role, messages[0]["content"], messages[1]["content"], schema)
        self.calls.append(call)
        out = self.responder(call)
        if isinstance(out, Exception):
            raise out
        if isinstance(out, ChatResult):
            return out
        return reply(out)


def _role_of(system: str) -> str:
    for role, title in (
        ("supervisor", "You are the supervisor."),
        ("auditor", "You are the data auditor."),
        ("designer", "You are the experiment designer."),
        ("reviewer", "You are the independent reviewer."),
        ("agent", "You are the only agent in ExperimentLab"),
    ):
        if title in system:
            return role
    raise AssertionError("unknown role prompt")


def local_config(tmp_path, **overrides) -> AppConfig:
    raw = {
        "mode": "local",
        "runs_dir": str(tmp_path / "runs"),
        "ollama": {"model": "fake-model:test"},
    }
    for k, v in overrides.items():
        raw.setdefault(k, {}).update(v) if isinstance(v, dict) else raw.__setitem__(k, v)
    return validate_config(raw)


def fake_policies(config: AppConfig, responder: Responder) -> tuple[dict, FakeProvider]:
    provider = FakeProvider(responder)
    return local_policies(config, provider), provider


# ----------------------------------------------------------------------------- responders


def allowed(call: Call) -> list[str]:
    return call.schema["properties"]["action"]["enum"]


def blank(call: Call, action: str, **fields) -> dict:
    """A schema-shaped reply: every property present, unused ones null."""
    out = {k: None for k in call.schema["properties"]}
    out["action"] = action
    out["summary"] = f"{call.role} chooses {action} based on the cited evidence."
    ev = call.schema["properties"]["evidence"].get("items", {}).get("enum", [])
    out["evidence"] = ev[:1]
    out.update(fields)
    return out


def first_enum(call: Call, name: str):
    values = call.schema["properties"][name].get("enum", [])
    return next((v for v in values if v is not None), None)


class AutoModel:
    """A deterministic stand-in for a reasonable model, used to drive whole mocked runs.

    Picks actions in a fixed preference order from whatever the schema offers. Designer
    proposals walk through distinct forest depths so they are not duplicates.
    """

    PREFERENCE: ClassVar[dict[str, list[str]]] = {
        "supervisor": [
            "delegate_audit",
            "stop",
            "request_results_review",
            "delegate_design",
        ],
        "auditor": ["scan_data_risks", "ask_human", "report_clear", "report_failure"],
        "designer": ["propose", "report_no_experiment"],
        "reviewer": ["approve", "review_result", "reject"],
    }

    def __init__(self, max_candidates: int = 2):
        self.depth = 2
        self.proposed = 0
        self.max_candidates = max_candidates
        self.reviewed = False

    def __call__(self, call: Call) -> dict:
        acts = allowed(call)
        role = call.role
        if role == "supervisor":
            if "delegate_audit" in acts:
                return blank(call, "delegate_audit")
            if "stop" in acts and (
                "reviewer_recommended_stop" in call.schema["properties"]["stop_reason"]["enum"]
            ):
                return blank(
                    call,
                    "stop",
                    stop_reason="reviewer_recommended_stop",
                    best_trial=first_enum(call, "best_trial"),
                )
            if (
                "stop" in acts
                and "candidate_budget_exhausted"
                in (call.schema["properties"]["stop_reason"]["enum"])
            ):
                return blank(call, "stop", stop_reason="candidate_budget_exhausted")
            if self.proposed >= self.max_candidates and "request_results_review" in acts:
                return blank(call, "request_results_review")
            return blank(call, "delegate_design", allocated_trials=1)
        if role == "auditor":
            if "scan_data_risks" in acts:
                return blank(call, "scan_data_risks")
            if "ask_human" in acts:
                ids = call.schema["properties"]["finding_ids"]["items"]["enum"]
                return blank(call, "ask_human", finding_ids=ids[:1])
            return blank(call, acts[0] if acts[0] != "inspect_profile" else acts[-1], note="ok")
        if role == "designer":
            self.proposed += 1
            self.depth += 2
            return blank(
                call,
                "propose",
                family="random_forest",
                n_estimators=50,
                max_depth=self.depth,
                min_samples_leaf=2,
                hypothesis="A forest may capture interactions the linear baseline misses.",
                rationale="explore forest",
                success_criterion="mean macro F1 above the logistic baseline",
            )
        if role == "reviewer":
            ev = call.schema["properties"]["evidence"].get("items", {}).get("enum", [])
            if "approve" in acts:
                cite = [i for i in ev if i.startswith("P")][-1:] + [
                    i for i in ev if i.startswith("T")
                ][:2]
                return blank(
                    call,
                    "approve",
                    reasons=["bounded, untried and consistent with recorded variance"],
                    tests="whether a deeper forest beats the logistic baseline",
                    evidence=cite,
                )
            if "review_result" not in acts:  # a verdict needs an engine comparison first
                trials = call.schema["properties"]["trial_a"]["enum"]
                done = [t for t in trials if t is not None]
                return blank(call, "compare_trials", trial_a=done[-1], trial_b=done[1])
            best = first_enum(call, "best_trial")
            return blank(
                call,
                "review_result",
                verdict="recommend_stop",
                reasons=["the best candidate is supported by the comparison"],
                best_trial=best,
                comparison_id=first_enum(call, "comparison_id")
                if "comparison_id" in call.schema["properties"]
                else None,
                evidence=[best] if best else ev[:1],
            )
        raise AssertionError(role)
