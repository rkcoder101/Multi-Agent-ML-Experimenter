"""Diagnostics for local mode: model check, structured-generation smoke test, a dry-run
decision probe for one role, and inference statistics of a run.

``check`` and ``probe`` call the local model but never write to a run: a probe is a
diagnostic outside the run's accounting and is labelled as such.
"""

from __future__ import annotations

import json
import statistics
from typing import Any

from experimentlab.config import AppConfig
from experimentlab.llm.client import OllamaClient, OllamaError
from experimentlab.llm.provider import OllamaProvider

SMOKE_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"enum": ["ok", "error"]},
        "sum": {"type": "integer"},
        "summary": {"type": "string"},
    },
    "required": ["status", "sum", "summary"],
    "additionalProperties": False,
}
SMOKE_MESSAGES = [
    {
        "role": "system",
        "content": "You are a connectivity test. Reply with one JSON object only.",
    },
    {
        "role": "user",
        "content": 'Set "status" to "ok", "sum" to 17 + 25, and "summary" to one short '
        "sentence confirming you can produce structured output.",
    },
]


def _loaded(client: OllamaClient, model: str) -> dict | None:
    for m in client.ps():
        if m.get("name") == model or m.get("model") == model:
            size, vram = m.get("size"), m.get("size_vram")
            out: dict[str, Any] = {"size_bytes": size, "size_vram_bytes": vram}
            if isinstance(size, int) and isinstance(vram, int) and size > 0:
                gpu = round(100 * vram / size)
                out["processor"] = f"{100 - gpu}%/{gpu}% CPU/GPU"
            ctx = m.get("context_length")
            if isinstance(ctx, int):
                out["context_length"] = ctx
            return out
    return None


def check(config: AppConfig, generate: bool = True) -> dict:
    """Preflight the configured model; optionally run one structured generation."""
    if config.ollama.model is None:
        return {"ok": False, "category": "refused", "detail": "ollama.model is not configured"}
    provider = OllamaProvider(config.ollama)
    report: dict[str, Any] = {"base_url": config.ollama.base_url, "settings": provider.settings()}
    try:
        report["model"] = provider.preflight()
    except OllamaError as exc:
        return report | {"ok": False, "category": exc.category, "detail": exc.detail}
    if not generate:
        return report | {"ok": True}
    try:
        result = provider.chat(SMOKE_MESSAGES, SMOKE_SCHEMA)
    except OllamaError as exc:
        return report | {"ok": False, "category": exc.category, "detail": exc.detail}
    smoke: dict[str, Any] = result.metadata()
    try:
        data = json.loads(result.content)
        valid = (
            isinstance(data, dict)
            and set(data) == {"status", "sum", "summary"}
            and data["status"] in ("ok", "error")
            and isinstance(data["sum"], int)
        )
        smoke |= {"valid_json": True, "schema_valid": valid, "sum_correct": data.get("sum") == 42}
        smoke["reply"] = data
    except json.JSONDecodeError:
        smoke |= {"valid_json": False, "schema_valid": False}
    if smoke.get("eval_ms") and smoke.get("output_tokens"):
        smoke["output_tokens_per_s"] = round(smoke["output_tokens"] / (smoke["eval_ms"] / 1000), 1)
    try:
        smoke["loaded"] = _loaded(provider.client, config.ollama.model)
    except OllamaError:
        smoke["loaded"] = None
    return report | {"ok": bool(smoke.get("schema_valid")), "smoke": smoke}


# ----------------------------------------------------------------------------- probe


def probe(config: AppConfig, run_id: str, role: str) -> dict:
    """Dry run: what would ``role`` decide on the run's current state? Validated by the
    engine's own checks, then discarded. Nothing is written to the run."""
    from experimentlab.contracts import TaskSpec
    from experimentlab.llm.policy import local_policies, preflight
    from experimentlab.orchestration.context import build_context
    from experimentlab.orchestration.engine import DecisionRejected, Orchestrator
    from experimentlab.orchestration.errors import InvalidDecision, PolicyUnavailable
    from experimentlab.orchestration.service import open_store, stored_config
    from experimentlab.orchestration.views import build_observation

    store = open_store(config, run_id)
    run_config = stored_config(store)
    if run_config.mode != "local":
        run_config = run_config.model_copy(
            update={"mode": "local", "ollama": config.ollama}
        )  # probing a scripted run with the *current* local model settings
    policies = local_policies(run_config)
    out: dict[str, Any] = {"run_id": run_id, "role": role, "dry_run": True}
    try:
        out["model"] = preflight(policies)
    except PolicyUnavailable as exc:
        return out | {"outcome": "transport_error", "detail": str(exc)}
    engine = Orchestrator(
        store, policies, config=run_config, data_path=store.run_row()["data_path"]
    )
    state = engine.state
    spec = TaskSpec.model_validate_json(store.task_spec_row(state.task_spec_version)["spec_json"])
    ctx = build_context(  # read-only: no state transition, nothing marked or written
        store.run_row()["data_path"],
        spec,
        state.task_spec_version,
        run_config,
        expected_sha256=store.run_row()["dataset_sha256"],
    )
    pending = state.pending_message_id if state.next_actor == role else None
    inbox = (engine.message(pending),) if pending else ()
    obs = build_observation(role, ctx, store, state, inbox)
    policy = policies[role]
    try:
        decision = policy.decide(obs)
    except PolicyUnavailable as exc:
        return out | {"outcome": "transport_error", "detail": str(exc)}
    except InvalidDecision as exc:
        return out | {
            "outcome": exc.category,
            "detail": exc.detail,
            "inference": _public(policy.last_inference),
        }
    out["inference"] = _public(policy.last_inference)
    out["decision"] = decision.model_dump(mode="json")
    try:
        engine._validate(role, decision, ctx, inbox)
        out["outcome"] = "valid (engine checks passed; not applied)"
    except DecisionRejected as exc:
        out["outcome"] = f"rejected by engine ({exc.category}): {exc}"
    except Exception as exc:  # e.g. an invalid stage transition for an off-turn role
        out["outcome"] = f"rejected by engine: {exc}"
    return out


def _public(meta: dict | None) -> dict | None:
    if meta is None:
        return None
    return {k: v for k, v in meta.items() if k != "response_text"}


# ----------------------------------------------------------------------------- stats


def run_stats(store) -> dict:
    """Inference statistics from the authoritative ``decision_attempts`` table."""
    attempts = store.attempts()
    by_role: dict[str, dict] = {}
    for a in attempts:
        r = by_role.setdefault(a["role"], {"calls": 0, "accepted": 0, "tokens": 0})
        r["calls"] += 1
        r["accepted"] += a["outcome"] == "accepted"
        r["tokens"] += (a["prompt_tokens"] or 0) + (a["output_tokens"] or 0)
    latencies = [a["latency_ms"] for a in attempts if a["latency_ms"] is not None]
    first = [a for a in attempts if a["attempt_no"] == 0 and a["status"] == "finished"]
    repairs = [a for a in attempts if a["attempt_no"] > 0 and a["status"] == "finished"]
    outcomes: dict[str, int] = {}
    for a in attempts:
        key = a["outcome"] or a["status"]
        outcomes[key] = outcomes.get(key, 0) + 1
    tool_results = store.events(("tool_result",))
    reported_p = [a["prompt_tokens"] for a in attempts if a["prompt_tokens"] is not None]
    reported_o = [a["output_tokens"] for a in attempts if a["output_tokens"] is not None]
    trials = store.trials(include_stale=True)
    return {
        "attempts": len(attempts),
        "decisions_used": store.load_state().budget.decisions_used,
        "by_role": by_role,
        "outcomes": outcomes,
        "first_attempt_valid": f"{sum(a['outcome'] == 'accepted' for a in first)}/{len(first)}",
        "repairs_succeeded": f"{sum(a['outcome'] == 'accepted' for a in repairs)}/{len(repairs)}",
        "invalid_rate": round(
            sum(a["outcome"] not in ("accepted", None, "interrupted") for a in attempts)
            / max(1, len(attempts)),
            3,
        ),
        "prompt_tokens_reported": sum(reported_p) if reported_p else None,
        "output_tokens_reported": sum(reported_o) if reported_o else None,
        "attempts_without_token_counts": len(attempts) - len(reported_p),
        "latency_ms_mean": round(statistics.fmean(latencies), 1) if latencies else None,
        "latency_ms_median": round(statistics.median(latencies), 1) if latencies else None,
        "inference_seconds_total": round(sum(latencies) / 1000, 1) if latencies else None,
        "agent_tool_calls": f"{sum(bool(e['payload'].get('ok')) for e in tool_results)} ok / "
        f"{len(tool_results)}",
        "trials": {
            st: sum(t["status"] == st for t in trials)
            for st in ("completed", "failed", "interrupted", "reserved")
        },
    }
