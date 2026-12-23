"""Machine-readable benchmark configuration and the protocol fingerprint.

A benchmark is defined by a TOML file (``configs/benchmark/*.toml``) validated here. The
*fingerprint* is a SHA-256 over everything that could change a result: the benchmark
config, the resolved application config of every strategy, prompt versions and hashes, the
action-schema version, scripted thresholds, the selection rule, the reserve rule, the
single-agent gate, the search space, dataset and task-spec hashes, library versions, the
hashes of the implementation modules that decide or measure, and the protocol document.

``benchmark plan`` freezes the fingerprint into the benchmark folder. Every later command
(run, resume, finalize, report) recomputes it and refuses to continue on a mismatch, so a
prompt, threshold, rule or budget cannot change after results were seen without creating a
new, separately versioned benchmark.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from experimentlab.config import AppConfig, ConfigError, validate_config
from experimentlab.hashing import canonical_json, file_sha256, sha256_text

STRATEGIES = ("random_search", "scripted_multi_agent", "llm_single_agent", "llm_multi_agent")
LLM_STRATEGIES = ("llm_single_agent", "llm_multi_agent")
STRATEGY_LABELS = {
    "random_search": "A random search",
    "scripted_multi_agent": "B scripted multi-agent",
    "llm_single_agent": "C LLM single agent",
    "llm_multi_agent": "D LLM multi-agent",
}
# Implementation modules whose source is part of the fingerprint.
FINGERPRINTED_SOURCES = (
    "orchestration/engine.py",
    "orchestration/single_agent.py",
    "orchestration/random_search.py",
    "orchestration/policies.py",
    "orchestration/evidence.py",
    "orchestration/budget_rules.py",
    "orchestration/views.py",
    "orchestration/tools.py",
    "llm/actions.py",
    "llm/context.py",
    "llm/prompts.py",
    "llm/policy.py",
    "llm/single_agent.py",
    "llm/client.py",
    "llm/provider.py",
    "search_space.py",
    "selection.py",
    "training/candidates.py",
    "training/cv.py",
    "training/features.py",
    "training/metrics.py",
    "training/pipeline.py",
    "orchestration/service.py",
    "data/splits.py",
    "finalization/service.py",
    "finalization/metrics.py",
    "finalize.py",
    "benchmark/datasets.py",
    "benchmark/records.py",
    "benchmark/analysis.py",
    "benchmark/runner.py",
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BenchBudget(_Strict):
    candidate_trials: int = Field(6, ge=1, le=20)
    cv_folds: int = Field(3, ge=2, le=10)
    decision_calls: int = Field(24, ge=4, le=200, description="Total per LLM run, all roles.")
    repairs_per_decision: int = Field(1, ge=0, le=1)
    wall_time_seconds: int = Field(1800, ge=60, le=86_400)
    max_total_tokens: int = Field(250_000, ge=1000, le=5_000_000)


class BenchModel(_Strict):
    model: str = "qwen2.5:7b"
    digest: str | None = Field(None, description="Expected model digest (frozen before a run).")
    base_url: str = "http://127.0.0.1:11434"
    temperature: float = 0.0
    num_ctx: int = 4096
    num_predict: int = 400
    timeout_seconds: float = 120.0
    keep_alive: str = "10m"
    warmup: bool = Field(True, description="Untimed warm-up call before each LLM run.")


class BenchAnalysis(_Strict):
    practical_tie: float = Field(
        0.01, ge=0.0, le=0.2, description="|holdout macro-F1 difference| treated as a tie."
    )
    bootstrap_resamples: int = Field(2000, ge=200, le=20_000)
    bootstrap_seed: int = 20261219


class BenchmarkConfig(_Strict):
    benchmark_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{1,40}$")
    kind: Literal["pilot", "full", "exploratory"]
    protocol_version: str
    protocol_doc: str = "docs/benchmark-protocol.md"
    tasks: tuple[str, ...] = Field(min_length=1)
    seeds: tuple[int, ...] = Field(min_length=1)
    strategies: tuple[str, ...] = STRATEGIES
    order_seed: int = 20261219
    holdout_fraction: float = 0.2
    budget: BenchBudget = BenchBudget()
    model: BenchModel = BenchModel()
    analysis: BenchAnalysis = BenchAnalysis()

    @field_validator("strategies")
    @classmethod
    def _known(cls, v):
        bad = set(v) - set(STRATEGIES)
        if bad:
            raise ValueError(f"unknown strategies {sorted(bad)}; known: {list(STRATEGIES)}")
        if len(set(v)) != len(v):
            raise ValueError("duplicate strategy")
        return v

    @field_validator("tasks", "seeds")
    @classmethod
    def _unique(cls, v):
        if len(set(v)) != len(v):
            raise ValueError("duplicates are not allowed")
        return v


def load_benchmark_config(path: Path | str) -> BenchmarkConfig:
    path = Path(path)
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        cfg = BenchmarkConfig.model_validate(raw)
    except FileNotFoundError as exc:
        raise ConfigError(f"benchmark config not found: {path}") from exc
    except (tomllib.TOMLDecodeError, ValueError) as exc:
        raise ConfigError(f"invalid benchmark config {path}: {exc}") from exc
    from experimentlab.benchmark.datasets import TASKS

    unknown = [t for t in cfg.tasks if t not in TASKS]
    if unknown:
        raise ConfigError(f"unknown benchmark tasks {unknown}; known: {sorted(TASKS)}")
    roles = {TASKS[t].role for t in cfg.tasks}
    if cfg.kind == "pilot" and roles != {"pilot"}:
        raise ConfigError("a pilot benchmark may use pilot tasks only (final tasks stay unused)")
    if cfg.kind != "pilot" and roles != {"final"}:
        raise ConfigError("a full or exploratory benchmark uses final tasks only")
    return cfg


def cell_config(cfg: BenchmarkConfig, strategy: str, seed: int, runs_dir: Path) -> AppConfig:
    """The application config of one benchmark cell. Identical for every strategy except
    ``mode`` (LLM strategies run locally; A and B use no model)."""
    b, m = cfg.budget, cfg.model
    raw = {
        "mode": "local" if strategy in LLM_STRATEGIES else "scripted",
        "seed": seed,
        "runs_dir": str(runs_dir),
        "budget": {
            "candidate_trials": b.candidate_trials,
            "cv_folds": b.cv_folds,
            "decision_calls": b.decision_calls,
            "repairs_per_decision": b.repairs_per_decision,
            "wall_time_seconds": b.wall_time_seconds,
        },
        "training": {"holdout_fraction": cfg.holdout_fraction, "n_jobs": 1},
        "ollama": {
            "base_url": m.base_url,
            "model": m.model,
            "temperature": m.temperature,
            "seed": seed,
            "num_ctx": m.num_ctx,
            "num_predict": m.num_predict,
            "timeout_seconds": m.timeout_seconds,
            "keep_alive": m.keep_alive,
            "max_total_tokens": b.max_total_tokens,
        },
    }
    return validate_config(raw, source=f"benchmark cell {strategy}/{seed}")


def _prompt_record() -> dict:
    from experimentlab.llm.actions import SCHEMA_VERSION
    from experimentlab.llm.prompts import PROMPT_VERSION, prompt_hash
    from experimentlab.llm.single_agent import SINGLE_PROMPT_VERSION, single_prompt_hash
    from experimentlab.orchestration.contracts import ROLES

    return {
        "multi_agent": {
            "version": PROMPT_VERSION,
            "hashes": {r: prompt_hash(r) for r in ROLES},
        },
        "single_agent": {"version": SINGLE_PROMPT_VERSION, "hash": single_prompt_hash()},
        "action_schema_version": SCHEMA_VERSION,
    }


def components(cfg: BenchmarkConfig, datasets: dict[str, dict], root: Path | None = None) -> dict:
    """Everything the fingerprint covers (also written to benchmark_protocol.json)."""
    from experimentlab import search_space
    from experimentlab.orchestration import budget_rules
    from experimentlab.orchestration.evidence import RESOLUTION_VERSION
    from experimentlab.orchestration.policies import POLICY_VERSION
    from experimentlab.orchestration.single_agent import GATE_VERSION
    from experimentlab.selection import SELECTION_RULE_VERSION as RULE_VERSION
    from experimentlab.service import library_versions

    pkg = Path(__file__).resolve().parents[1]
    root = root or Path.cwd()
    doc = root / cfg.protocol_doc
    resolved = {}
    for s in cfg.strategies:
        c = cell_config(cfg, s, 0, Path("runs")).model_dump(mode="json")
        c.pop("runs_dir")
        c["seed"] = "<cell seed>"
        c["ollama"]["seed"] = "<cell seed>"
        resolved[s] = c
    return {
        "benchmark_config": cfg.model_dump(mode="json"),
        "resolved_cell_configs": resolved,
        "prompts": _prompt_record(),
        "scripted_policy": {
            "version": POLICY_VERSION,
            "thresholds": AppConfig().scripted_policy.model_dump(),
        },
        "selection_rule": {"version": RULE_VERSION, "tolerance": AppConfig().selection.tolerance},
        "reserve_rule": budget_rules.RULE_VERSION,
        "single_agent_gate": GATE_VERSION,
        "evidence_resolution": RESOLUTION_VERSION,
        "search_space": search_space.describe(),
        "datasets": {
            t: {"sha256": d["sha256"], "task_spec_sha256": d["task_spec_sha256"]}
            for t, d in sorted(datasets.items())
        },
        "library_versions": library_versions(),
        "source_sha256": {
            rel: file_sha256(pkg / rel) for rel in FINGERPRINTED_SOURCES if (pkg / rel).exists()
        },
        "protocol_doc_sha256": file_sha256(doc) if doc.exists() else None,
    }


def fingerprint(comp: dict) -> str:
    return sha256_text(canonical_json(comp))
