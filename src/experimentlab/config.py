"""Application configuration: defaults, TOML loading and strict validation.

Design rules enforced here (see docs/design.md):
- Unknown keys are errors, so a typo such as ``cv_fold`` cannot silently fall back to a default.
- Budgets are bounded; no unbounded searches.
- Inference may only target a loopback Ollama endpoint over plain HTTP; remote hosts,
  ``0.0.0.0``, credentials in URLs and cloud model tags are rejected.
- ``local`` mode must name a model explicitly; modes never switch silently.
"""

from __future__ import annotations

import ipaddress
import re
import tomllib
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

Mode = Literal["scripted", "local"]

_LOOPBACK_NAMES = {"localhost"}


# A plain local model tag: name[:tag], no registry host, namespace or path.
LOCAL_TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._\-]*(:[A-Za-z0-9._\-]+)?")


def is_cloud_tag(model: str) -> bool:
    """Cloud-hosted Ollama models carry 'cloud' in the tag (e.g. 'x:20b-cloud')."""
    tag = model.split(":", 1)[1] if ":" in model else ""
    return "cloud" in tag.lower() or model.lower().endswith("-cloud")


class ConfigError(ValueError):
    """Raised when a configuration file cannot be read or fails validation."""


def is_loopback_host(host: str | None) -> bool:
    """Return True only for loopback hosts (127.0.0.0/8, ::1, 'localhost')."""
    if not host:
        return False
    if host.lower() in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BudgetConfig(_Strict):
    """Per-run bounds (project defaults)."""

    candidate_trials: int = Field(6, ge=1, le=50, description="Attempts beyond fixed baselines.")
    cv_folds: int = Field(3, ge=2, le=10)
    decision_calls: int = Field(24, ge=1, le=200, description="Cap on agent decisions.")
    repairs_per_decision: int = Field(1, ge=0, le=1)
    wall_time_seconds: int = Field(1800, ge=10, le=86_400)
    # Mandatory engine safety constraints (apply to every policy, scripted or LLM).
    invalid_decisions: int = Field(3, ge=1, le=20, description="Invalid decisions before FAILED.")
    max_hops_without_progress: int = Field(12, ge=4, le=100)
    max_revisions_per_lineage: int = Field(2, ge=0, le=5)
    # Phase 6: the decision reserve is derived per workflow stage
    # (orchestration/budget_rules.py); the fixed ``decision_reserve`` key was removed.


class ScriptedPolicyConfig(_Strict):
    """Heuristics of the deterministic scripted policies only. They are *not* safety
    constraints: the engine enforces budgets and permissions regardless of these values."""

    min_delta: float = Field(0.005, ge=0.0, le=0.5, description="Smallest improvement that counts.")
    var_threshold: float = Field(0.03, gt=0.0, le=0.5, description="Fold sd that is 'high'.")
    patience: int = Field(
        2, ge=1, le=20, description="Non-improving candidates before a stop review."
    )
    max_revisions: int = Field(2, ge=0, le=5, description="Revision requests before escalation.")
    imbalance_share: float = Field(0.4, gt=0.0, le=0.5)


class SelectionConfig(_Strict):
    """Predeclared model-selection rule (selection.py). Development CV only, never holdout."""

    tolerance: float = Field(
        0.005,
        ge=0.0,
        le=0.1,
        description="Mean CV macro-F1 gap treated as a tie; inside it the simpler model wins.",
    )


class DashboardConfig(_Strict):
    """Local dashboard and its background workers (jobs.py). Localhost only."""

    max_active_jobs: int = Field(
        1, ge=1, le=2, description="Background jobs (runs or finalizations) at the same time."
    )
    poll_seconds: float = Field(
        2.0, ge=1.0, le=10.0, description="Refresh interval while a job is active."
    )
    stale_queue_seconds: float = Field(
        60.0,
        ge=10.0,
        le=600.0,
        description="A queued job whose worker never started is abandoned after this long.",
    )


class DataLimits(_Strict):
    """Resource limits checked before or while loading a CSV. Exceeding any is a hard error.

    Initial conservative defaults approved at the Phase 1 review for a 15 GiB / 12-thread
    laptop. Each limit can be raised in config, but only up to the hard ceiling in ``le``.
    """

    max_file_mb: float = Field(50.0, gt=0, le=500)
    max_rows: int = Field(100_000, ge=50, le=1_000_000)
    max_columns: int = Field(100, ge=2, le=1_000)
    max_categories: int = Field(
        50, ge=2, le=500, description="One-hot cap per categorical feature (incl. 'infrequent')."
    )
    max_encoded_width: int = Field(2_000, ge=10, le=20_000)
    max_matrix_mb: float = Field(
        256.0, gt=0, le=4_096, description="Cap on the estimated encoded training matrix."
    )
    min_rows: int = Field(50, ge=20, le=10_000)
    min_minority_count: int = Field(20, ge=10, le=10_000)


class TrainingConfig(_Strict):
    """Deterministic training settings. CV folds come from ``budget.cv_folds``."""

    holdout_fraction: float = Field(0.2, ge=0.1, le=0.3)
    n_jobs: int = Field(1, ge=1, le=2, description="Random forest workers; BLAS stays at 1.")


_KEEP_ALIVE = re.compile(r"^(-1|0|\d{1,5}(s|m|h)?)$")


class OllamaConfig(_Strict):
    """Local inference settings. Only used in ``local`` mode.

    One model serves all four roles, called sequentially. Temperature 0 and a fixed seed make
    outputs *more* repeatable, not guaranteed identical.
    """

    base_url: str = "http://127.0.0.1:11434"
    model: str | None = None
    timeout_seconds: float = Field(120.0, gt=0, le=600, description="Per-request read timeout.")
    connect_timeout_seconds: float = Field(5.0, gt=0, le=60)
    temperature: float = Field(0.0, ge=0.0, le=1.0)
    seed: int | None = Field(42, ge=0, le=2**31 - 1)
    num_ctx: int = Field(4096, ge=1024, le=32_768, description="Context window (tokens).")
    num_predict: int = Field(400, ge=64, le=4096, description="Max output tokens per request.")
    keep_alive: str = Field("10m", description="How long Ollama keeps the model loaded.")
    max_total_tokens: int = Field(
        250_000, ge=1_000, le=10_000_000, description="Cumulative prompt+output tokens per run."
    )
    record_responses: bool = Field(
        False, description="Store raw model responses in the run database (debug only)."
    )

    @field_validator("keep_alive")
    @classmethod
    def _keep_alive(cls, value: str) -> str:
        if not _KEEP_ALIVE.match(value):
            raise ValueError("keep_alive must look like '10m', '300', '1h', '0' or '-1'")
        return value

    @field_validator("base_url")
    @classmethod
    def _loopback_only(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme != "http":
            raise ValueError("base_url must use http:// to a loopback address")
        if parts.username or parts.password:
            raise ValueError("base_url must not contain credentials")
        if not is_loopback_host(parts.hostname):
            raise ValueError(
                f"base_url host {parts.hostname!r} is not loopback; "
                "only 127.0.0.1, ::1 or localhost are allowed"
            )
        if parts.path not in ("", "/") or parts.query or parts.fragment:
            raise ValueError("base_url must not include a path, query or fragment")
        return value.rstrip("/")

    @field_validator("model")
    @classmethod
    def _no_cloud_tags(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("model must not be empty")
        if is_cloud_tag(value):
            raise ValueError(f"cloud model tag {value!r} is not allowed; use a local model")
        if not LOCAL_TAG.fullmatch(value):
            raise ValueError(
                f"model {value!r} must be a plain local tag such as 'qwen2.5:7b' "
                "(no registry host, namespace or path)"
            )
        return value


class AppConfig(_Strict):
    mode: Mode = "scripted"
    seed: int = Field(42, ge=0, le=2**32 - 1)
    runs_dir: Path = Path("runs")
    budget: BudgetConfig = BudgetConfig()
    data: DataLimits = DataLimits()
    training: TrainingConfig = TrainingConfig()
    ollama: OllamaConfig = OllamaConfig()
    scripted_policy: ScriptedPolicyConfig = ScriptedPolicyConfig()
    selection: SelectionConfig = SelectionConfig()
    dashboard: DashboardConfig = DashboardConfig()

    @model_validator(mode="after")
    def _local_mode_needs_model(self) -> AppConfig:
        if self.mode == "local" and self.ollama.model is None:
            raise ValueError("mode='local' requires ollama.model (e.g. 'qwen2.5:7b')")
        return self


# Keys removed in Phase 6. A user config that still has one is refused with this hint; a
# configuration *stored in an older run database* is migrated by ``migrate_stored_config``.
REMOVED_KEYS = {
    ("budget", "decision_reserve"): "the decision reserve is now derived per workflow stage "
    "(see docs/design.md, stage-aware reserve); delete this key",
    ("scripted_policy", "reserve_decisions"): "the scripted supervisor now uses the engine's "
    "stage-aware reserve; delete this key",
}


def migrate_stored_config(raw: dict) -> tuple[dict, list[str]]:
    """Drop Phase 4-5 keys from a configuration stored in an older run database, so old
    runs stay readable (report, finalization). Returns the migrated dict and the dropped
    keys; callers record them. User-supplied files are never migrated silently."""
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in raw.items()}
    dropped = []
    for section, key in REMOVED_KEYS:
        if isinstance(out.get(section), dict) and key in out[section]:
            del out[section][key]
            dropped.append(f"{section}.{key}")
    return out, dropped


def load_config(path: Path | str | None = None) -> AppConfig:
    """Load config from a TOML file, or return defaults when ``path`` is None.

    Raises ConfigError with a human-readable message on any problem.
    """
    if path is None:
        return AppConfig()
    path = Path(path)
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc
    return validate_config(raw, source=str(path))


def validate_config(raw: dict, source: str = "<dict>") -> AppConfig:
    removed = [
        f"  - {s}.{k}: {hint}"
        for (s, k), hint in REMOVED_KEYS.items()
        if isinstance(raw.get(s), dict) and k in raw[s]
    ]
    if removed:
        raise ConfigError("\n".join([f"invalid configuration in {source}: removed keys", *removed]))
    try:
        return AppConfig.model_validate(raw)
    except ValidationError as exc:
        lines = [f"invalid configuration in {source}:"]
        for err in exc.errors():
            loc = ".".join(str(p) for p in err["loc"]) or "<root>"
            lines.append(f"  - {loc}: {err['msg']}")
        raise ConfigError("\n".join(lines)) from exc
