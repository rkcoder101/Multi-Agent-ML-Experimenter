"""Run lifecycle service shared by the CLI (and later the UI).

start -> runs/<run_id>/state.sqlite + task_spec.v1.json, then the engine runs
resume -> refuses if the CSV, stored task spec, config or library versions changed
pause / cancel -> set a flag the live engine checks between steps; with no live owner
                  process the transition is applied directly
answer -> validates a human answer, writes task_spec.vN.json (the input file is never
          modified), records a human_response event and returns the run to VALIDATING
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

from experimentlab.config import AppConfig
from experimentlab.contracts import TaskSpec
from experimentlab.data.loader import load_csv
from experimentlab.hashing import canonical_json
from experimentlab.orchestration.context import FingerprintMismatch
from experimentlab.orchestration.contracts import CHOICES_BY_CODE, BudgetState, RunState
from experimentlab.orchestration.engine import Faults, Orchestrator, spec_sha
from experimentlab.orchestration.policies import Policy, Thresholds, scripted_policies
from experimentlab.orchestration.report import write_report
from experimentlab.orchestration.state import TERMINAL, RunStatus, Stage
from experimentlab.orchestration.store import RunStore
from experimentlab.service import library_versions, load_task_spec

RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
DB_NAME = "state.sqlite"


class RunError(RuntimeError):
    """A run operation was refused; the message says why and what to do."""


def _config_json(config: AppConfig) -> str:
    return canonical_json(config.model_dump(mode="json"))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def run_dir(config: AppConfig, run_id: str) -> Path:
    if not RUN_ID.match(run_id) or ".." in run_id:
        raise RunError(f"invalid run id {run_id!r}")
    return Path(config.runs_dir) / run_id


def open_store(config: AppConfig, run_id: str) -> RunStore:
    path = run_dir(config, run_id) / DB_NAME
    if not path.exists():
        raise RunError(f"no run {run_id!r} under {config.runs_dir}")
    return RunStore(path)


def _write_spec_file(directory: Path, version: int, spec: TaskSpec) -> Path:
    path = directory / f"task_spec.v{version}.json"
    path.write_text(json.dumps(spec.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    return path


def make_policies(config: AppConfig) -> dict[str, Policy]:
    """The policies for the configured mode. There is no fallback between modes."""
    if config.mode == "scripted":
        return scripted_policies(Thresholds.from_config(config.scripted_policy))
    from experimentlab.llm.policy import local_policies  # only imported in local mode

    return local_policies(config)


def check_policies(config: AppConfig, policies: dict[str, Policy]) -> dict | None:
    """Refuse a mode/policy mismatch (a scripted run is never labelled local, or vice
    versa) and, in local mode, confirm the model is installed and local before any budget is
    spent. Returns the model description recorded with the run."""
    kinds = {getattr(p, "kind", "scripted") for p in policies.values()}
    if kinds != {config.mode}:
        raise RunError(f"config mode is {config.mode!r} but the policies are {sorted(kinds)}")
    if config.mode != "local":
        return None
    from experimentlab.llm.policy import preflight
    from experimentlab.orchestration.errors import PolicyUnavailable

    try:
        return preflight(policies)
    except PolicyUnavailable as exc:
        raise RunError(
            f"local model not usable ({exc.category}): {exc.detail}. Nothing was started; "
            "check `experimentlab llm check` and `ollama list`."
        ) from None


def run_strategy(store: RunStore) -> tuple[str, dict]:
    """The strategy a run was created with (Phase 6); older runs are multi_agent."""
    created = store.events(("run_created",))
    payload = created[0]["payload"] if created else {}
    return payload.get("strategy") or "multi_agent", payload.get("strategy_detail") or {}


def _engine(store, config, data_path, policies=None, **kw) -> Orchestrator:
    strategy, detail = run_strategy(store)
    if strategy == "random_search":
        from experimentlab.orchestration.random_search import RandomSearchOrchestrator

        return RandomSearchOrchestrator(
            store,
            {},
            config=config,
            data_path=data_path,
            search_seed=int(detail["search_seed"]),
            **kw,
        )
    if strategy == "single_agent":
        from experimentlab.orchestration.single_agent import SingleAgentOrchestrator

        return SingleAgentOrchestrator(
            store,
            policies if policies is not None else single_agent_policies(config),
            config=config,
            data_path=data_path,
            **kw,
        )
    return Orchestrator(
        store,
        policies if policies is not None else make_policies(config),
        config=config,
        data_path=data_path,
        **kw,
    )


def single_agent_policies(config: AppConfig) -> dict[str, Policy]:
    """Policies of benchmark strategy C. Local mode: the single-agent LLM policy; scripted
    mode: the deterministic test policy (never reported as an LLM evaluation)."""
    if config.mode == "scripted":
        from experimentlab.orchestration.single_agent import ScriptedSingleAgent

        return {"agent": ScriptedSingleAgent()}
    from experimentlab.llm.single_agent import single_agent_policy

    return {"agent": single_agent_policy(config)}


def _finish(store: RunStore, directory: Path, state: RunState) -> RunState:
    if RunStatus(state.status) in TERMINAL:
        write_report(store, directory)
    return state


# ============================================================================ start


def start_run(
    data_path: Path | str,
    task_path: Path | str,
    config: AppConfig,
    *,
    run_id: str | None = None,
    policies: dict[str, Policy] | None = None,
    max_steps: int | None = None,
    faults: Faults | None = None,
    controlled_demo: bool = False,
    **engine_kw,
) -> tuple[str, RunState]:
    """Create and execute a run. ``controlled_demo`` must be True to accept policies that
    inject faults (the CLI's diagnostic ``--corrupt-first-reply``); the dashboard and the
    ordinary workflow never set it."""
    run_id, store, policies = _create(
        data_path,
        task_path,
        config,
        run_id=run_id,
        policies=policies,
        controlled_demo=controlled_demo,
    )
    engine = _engine(store, config, data_path, policies, faults=faults, **engine_kw)
    return run_id, _finish(store, run_dir(config, run_id), engine.run(max_steps))


def start_strategy_run(
    strategy: str,
    data_path: Path | str,
    task_path: Path | str,
    config: AppConfig,
    *,
    run_id: str | None = None,
    policies: dict[str, Policy] | None = None,
    search_seed: int | None = None,
    max_steps: int | None = None,
    **engine_kw,
) -> tuple[str, RunState]:
    """Create and execute a run of any strategy: ``multi_agent`` (the production workflow,
    scripted or local), ``single_agent`` or ``random_search`` (Phase 6 benchmark
    strategies). All share the store, training tool, selection and finalization."""
    if strategy not in ("multi_agent", "single_agent", "random_search"):
        raise RunError(f"unknown strategy {strategy!r}")
    detail = {"search_seed": search_seed} if strategy == "random_search" else {}
    if strategy == "random_search" and search_seed is None:
        raise RunError("random search needs a search seed")
    run_id, store, policies = _create(
        data_path,
        task_path,
        config,
        run_id=run_id,
        policies=policies,
        strategy=strategy,
        strategy_detail=detail,
    )
    engine = _engine(store, config, data_path, policies, **engine_kw)
    return run_id, _finish(store, run_dir(config, run_id), engine.run(max_steps))


def create_run(
    data_path: Path | str,
    task_path: Path | str,
    config: AppConfig,
    *,
    run_id: str | None = None,
) -> str:
    """Create a run (status CREATED) without executing it. The dashboard creates runs this
    way and hands execution to a background worker, which calls ``resume_run``. Data,
    limits, the task spec and (local mode) the model are checked here, synchronously."""
    run_id, _, _ = _create(data_path, task_path, config, run_id=run_id)
    return run_id


def _create(
    data_path,
    task_path,
    config: AppConfig,
    *,
    run_id=None,
    policies=None,
    controlled_demo=False,
    strategy: str = "multi_agent",
    strategy_detail: dict | None = None,
) -> tuple[str, RunStore, dict[str, Policy]]:
    if (
        policies is not None
        and not controlled_demo
        and any(
            getattr(getattr(p, "provider", None), "controlled_fault", False)
            for p in policies.values()
        )
    ):
        raise RunError(
            "fault-injecting policies are a controlled diagnostic only; refusing to start an "
            "ordinary run with them"
        )
    spec = load_task_spec(task_path)
    ds = load_csv(data_path, config.data)  # fingerprint + limits before anything is created
    if policies is None:
        policies = (
            {}
            if strategy == "random_search"
            else single_agent_policies(config)
            if strategy == "single_agent"
            else make_policies(config)
        )
    if strategy == "random_search":
        if config.mode != "scripted" or policies:
            raise RunError("random search uses no policies and runs in scripted (no-LLM) mode")
        model_info = None
    else:
        model_info = check_policies(config, policies)  # local mode: model must be usable now
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = run_id or f"{stamp}-{spec.dataset_name}-{ds.fingerprint[:8]}"
    directory = run_dir(config, run_id)
    store = RunStore.create(directory / DB_NAME)
    b = config.budget
    state = RunState(
        run_id=run_id,
        mode=config.mode,
        status=RunStatus.CREATED.value,
        stage=Stage.SUPERVISING.value,
        next_actor="supervisor",
        budget=BudgetState(
            decisions_limit=b.decision_calls,
            candidate_trials_limit=b.candidate_trials,
            wall_time_limit=float(b.wall_time_seconds),
            invalid_limit=b.invalid_decisions,
            max_hops_without_progress=b.max_hops_without_progress,
            token_limit=config.ollama.max_total_tokens if config.mode == "local" else None,
        ),
    )
    cfg = _config_json(config)
    with store.tx():
        store.init_run(
            state,
            Path(data_path).resolve(),
            ds.fingerprint,
            cfg,
            _sha(cfg),
            library_versions(),
        )
        store.add_task_spec(1, spec.model_dump_json(), spec_sha(spec), "input task spec file")
        store.add_event(
            "run_created",
            "engine",
            f"run created ({config.mode} mode) for {spec.dataset_name}",
            {
                "mode": config.mode,
                "model": model_info,
                "scripted_policy": config.scripted_policy.model_dump()
                if config.mode == "scripted"
                else None,
                "dataset_file": Path(data_path).name,
                "dataset_sha256": ds.fingerprint,
                "config_sha256": _sha(cfg),
                "policies": {r: getattr(p, "name", "?") for r, p in policies.items()},
                "strategy": strategy,
                "strategy_detail": strategy_detail or {},
            },
            budget=state.budget,
        )
    _write_spec_file(directory, 1, spec)
    return run_id, store, policies


# ============================================================================ resume


def stored_config(store: RunStore) -> AppConfig:
    row = store.run_row()
    if _sha(row["config_json"]) != row["config_sha256"]:
        raise RunError("stored configuration does not match its hash; refusing to resume")
    from experimentlab.config import migrate_stored_config

    raw, _dropped = migrate_stored_config(json.loads(row["config_json"]))
    return AppConfig.model_validate(raw)


def resume_run(
    config: AppConfig,
    run_id: str,
    *,
    policies: dict[str, Policy] | None = None,
    max_steps: int | None = None,
    faults: Faults | None = None,
    **engine_kw,
) -> RunState:
    store = open_store(config, run_id)
    state = store.load_state()
    if store.finalization() is not None:
        raise RunError(
            f"run {run_id} has a finalization record; no further experiments may run on it"
        )
    if RunStatus(state.status) in TERMINAL:
        raise RunError(f"run {run_id} already ended: {state.status} ({state.termination_reason})")
    if state.status == RunStatus.WAITING_FOR_HUMAN:
        raise RunError(f"run {run_id} is waiting for a human answer; use `run answer` first")
    if store.owner_alive():
        raise RunError(f"run {run_id} is being executed by another process")
    row = store.run_row()
    stored = json.loads(row["versions_json"])
    now = library_versions()
    changed = {
        k: (stored.get(k), now.get(k))
        for k in set(stored) | set(now)
        if stored.get(k) != now.get(k)
    }
    if changed:
        raise RunError(f"library versions changed since the run started: {changed}")
    run_config = stored_config(store)
    run_config = run_config.model_copy(update={"runs_dir": config.runs_dir})
    strategy, _detail = run_strategy(store)
    if policies is None:  # the run's own mode and strategy; never switched on resume
        policies = (
            single_agent_policies(run_config)
            if strategy == "single_agent"
            else {}
            if strategy == "random_search"
            else make_policies(run_config)
        )
    if strategy != "random_search":
        check_policies(run_config, policies)
    try:
        engine = _engine(store, run_config, row["data_path"], policies, faults=faults, **engine_kw)
        result = engine.run(max_steps)
    except FingerprintMismatch as exc:
        raise RunError(str(exc)) from None
    return _finish(store, run_dir(config, run_id), result)


# ============================================================================ pause / cancel


def pause_run(config: AppConfig, run_id: str) -> str:
    store = open_store(config, run_id)
    state = store.load_state()
    if state.status != RunStatus.RUNNING:
        return f"nothing to pause: run is {state.status}"
    if store.owner_alive():
        store.set_flag("pause_requested", True)
        return "pause requested; the engine pauses before its next step"
    engine = _engine(store, stored_config(store), store.run_row()["data_path"])
    with store.tx():
        engine._set_status(RunStatus.PAUSED, "paused (no live process; e.g. after a crash)")
    return "paused"


def cancel_run(config: AppConfig, run_id: str) -> str:
    store = open_store(config, run_id)
    state = store.load_state()
    if RunStatus(state.status) in TERMINAL:
        return f"run already ended: {state.status}"
    if store.owner_alive():
        store.set_flag("cancel_requested", True)
        return "cancel requested; the engine stops before its next step"
    engine = _engine(store, stored_config(store), store.run_row()["data_path"])
    engine.terminate("user_cancelled", "cancelled from the CLI")
    write_report(store, run_dir(config, run_id))
    return "cancelled"


# ============================================================================ human answers

FIELD_FOR_CHOICE = {
    "identifier": "identifier_columns",
    "exclude": "excluded_columns",
    "keep_as_feature": "confirmed_features",
    "unavailable_at_prediction": "unavailable_at_prediction",
}


def pending_questions(config: AppConfig, run_id: str) -> list[dict]:
    """Open questions with the human-facing explanation (the human may see all-row counts)."""
    store = open_store(config, run_id)
    findings = {f["finding_id"]: f for f in store.findings()}
    out = []
    for req in store.human_requests("open"):
        for q in req["questions"]:
            f = findings[q["finding_id"]]
            out.append(
                {
                    "request_id": req["request_id"],
                    "finding_id": f["finding_id"],
                    "code": f["code"],
                    "column": f["column_name"],
                    "explanation": f["human_message"],
                    "choices": q["choices"],
                }
            )
    return out


def answer_request(config: AppConfig, run_id: str, request_id: str, answers: dict[str, str]) -> int:
    """Apply validated answers {finding_id: choice}; returns the new task-spec version."""
    store = open_store(config, run_id)
    state = store.load_state()
    if state.status != RunStatus.WAITING_FOR_HUMAN:
        raise RunError(f"run is {state.status}, not waiting for a human answer")
    req = next((r for r in store.human_requests("open") if r["request_id"] == request_id), None)
    if req is None:
        raise RunError(f"{request_id} is not an open request of run {run_id}")
    asked = {q["finding_id"]: q["choices"] for q in req["questions"]}
    if set(answers) != set(asked):
        raise RunError(f"answer exactly these findings: {sorted(asked)}")
    findings = {f["finding_id"]: f for f in store.findings()}
    row = store.task_spec_row(state.task_spec_version)
    spec = TaskSpec.model_validate_json(row["spec_json"])
    update: dict[str, list] = {k: list(getattr(spec, k)) for k in FIELD_FOR_CHOICE.values()}
    scalar: dict[str, str] = {}
    for fid, choice in answers.items():
        f = findings[fid]
        if choice not in asked[fid] or choice not in CHOICES_BY_CODE.get(f["code"], ()):
            raise RunError(f"{choice!r} is not a valid choice for {fid}; options: {asked[fid]}")
        if f["code"] == "duplicate_rows":
            scalar["duplicate_policy"] = choice
        elif f["code"] == "missing_target_values":
            scalar["missing_target_policy"] = choice
        else:
            col = f["column_name"]
            if col not in update[FIELD_FOR_CHOICE[choice]]:
                update[FIELD_FOR_CHOICE[choice]].append(col)
    try:
        new_spec = TaskSpec.model_validate(
            spec.model_dump() | {k: tuple(v) for k, v in update.items()} | scalar
        )
    except ValueError as exc:
        raise RunError(f"answers produce an inconsistent task spec: {exc}") from None

    version = max(r["version"] for r in store.task_spec_versions()) + 1
    directory = run_dir(config, run_id)
    engine = _engine(store, stored_config(store), store.run_row()["data_path"])
    with store.tx():
        eid = engine._event(
            "message",
            "human",
            f"answered {request_id}: " + ", ".join(f"{k}={v}" for k, v in sorted(answers.items())),
            {"request_id": request_id, "answers": answers, "task_spec_version": version},
            recipient="auditor",
            message_type="human_response",
            evidence=(request_id, *sorted(answers)),
            parent_id=req["created_event_id"],
        )
        store.answer_human_request(request_id, answers)
        store.add_task_spec(
            version, new_spec.model_dump_json(), spec_sha(new_spec), f"answer to {request_id}", eid
        )
        engine._save(
            task_spec_version=version,
            next_actor="auditor",
            pending_message_id=eid,
            budget=engine.state.budget.model_copy(update={"hops_without_progress": 0}),
        )
        engine._set_status(RunStatus.VALIDATING, f"task spec v{version} recorded; revalidating")
    _write_spec_file(directory, version, new_spec)
    return version


# ============================================================================ queries


def run_status(config: AppConfig, run_id: str) -> dict:
    store = open_store(config, run_id)
    s = store.load_state()
    b = s.budget
    trials = store.trials(include_stale=True)
    created = store.events(("run_created",))
    model = (created[0]["payload"].get("model") or {}) if created else {}
    return {
        "run_id": s.run_id,
        "mode": s.mode,
        "model": model.get("model"),
        "status": s.status,
        "stage": s.stage,
        "next_actor": s.next_actor,
        "task_spec_version": s.task_spec_version,
        "termination_reason": s.termination_reason,
        "termination_detail": s.termination_detail,
        "pause_reason": s.pause_reason,
        "budget": {
            "decisions": f"{b.decisions_used}/{b.decisions_limit}",
            "candidate_trials": f"{b.candidate_trials_used}/{b.candidate_trials_limit}",
            "invalid_decisions": b.invalid_decisions,
            "revision_requests": b.revision_requests,
            "escalations": b.escalations,
            "active_seconds": b.active_seconds,
            "tokens_reported": b.tokens_used,
            "token_limit": b.token_limit,
        },
        "trials": {
            st: sum(t["status"] == st for t in trials)
            for st in ("completed", "failed", "interrupted", "reserved")
        },
        "stale_trials": sum(bool(t["stale"]) for t in trials),
        "open_questions": len(store.human_requests("open")),
        "finalization": (store.finalization() or {}).get("status"),
    }


def list_runs(config: AppConfig) -> list[dict]:
    root = Path(config.runs_dir)
    out = []
    for db in sorted(root.glob(f"*/{DB_NAME}")):
        try:
            s = RunStore(db).load_state()
        except Exception:
            continue
        out.append({"run_id": s.run_id, "status": s.status, "reason": s.termination_reason or ""})
    return out
