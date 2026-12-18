"""Deterministic data preparation for a run, rebuilt identically on every start/resume.

The FinalizationService returned by ``seal`` is dropped right here. No orchestration
object (engine, tools, views, policies) ever holds a reference to holdout rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from experimentlab.config import AppConfig
from experimentlab.contracts import (
    DatasetProfile,
    FeaturePlan,
    TaskSpec,
    ValidationIssue,
    ValidationReport,
)
from experimentlab.data.loader import DataValidationError, load_csv
from experimentlab.data.profile import profile_development
from experimentlab.data.splits import DevelopmentSet, make_split_plan, seal
from experimentlab.data.validation import apply_resolutions, audit_columns, check_eligibility
from experimentlab.training.features import build_feature_plan


class FingerprintMismatch(RuntimeError):
    """The input CSV changed since the run started; resuming would mix datasets."""


@dataclass
class RunContext:
    config: AppConfig
    spec: TaskSpec
    spec_version: int
    dataset_fp: str
    eligibility: ValidationReport
    dev: DevelopmentSet | None = None
    plan: FeaturePlan | None = None
    profile: DatasetProfile | None = None
    dev_issues: list[ValidationIssue] = field(default_factory=list)
    setup_error: ValidationIssue | None = None
    columns: list[dict] = field(default_factory=list)  # name -> opaque id + dev-row stats

    @property
    def column_ids(self) -> dict[str, str]:
        return {c["name"]: c["column_id"] for c in self.columns}

    @property
    def ready(self) -> bool:
        """True when development data, folds and a feature plan exist."""
        return self.dev is not None and self.plan is not None


def build_context(
    data_path: Path | str,
    spec: TaskSpec,
    spec_version: int,
    config: AppConfig,
    expected_sha256: str | None = None,
) -> RunContext:
    ds = load_csv(data_path, config.data)
    if expected_sha256 is not None and ds.fingerprint != expected_sha256:
        raise FingerprintMismatch(
            f"dataset changed: expected sha256 {expected_sha256[:12]}…, found "
            f"{ds.fingerprint[:12]}…; refusing to resume against modified input"
        )
    eligibility = check_eligibility(ds, spec, config.data)
    ctx = RunContext(config, spec, spec_version, ds.fingerprint, eligibility)
    ctx.columns = _column_catalog(ds.frame, spec)
    if eligibility.status != "ok":
        return ctx  # row-level questions or errors must be resolved before any split

    frame = apply_resolutions(ds.frame, spec)
    split = make_split_plan(
        frame,
        spec,
        ds.fingerprint,
        seed=config.seed,
        holdout_fraction=config.training.holdout_fraction,
        n_folds=config.budget.cv_folds,
    )
    dev, _finalizer = seal(frame, spec, split)
    del _finalizer, frame  # holdout is unreachable from here on
    try:
        plan = build_feature_plan(dev, spec, config.data)
    except DataValidationError as exc:
        ctx.setup_error = exc.issue
        return ctx
    ctx.dev, ctx.plan = dev, plan
    ctx.profile = profile_development(dev, plan)
    ctx.dev_issues = audit_columns(dev.X, spec, config.data)
    by_name = {c.name: c for c in ctx.profile.columns}
    for c in ctx.columns:  # statistics from development rows only, never all rows
        p = by_name.get(c["name"])
        if p is not None:
            c.update(role=p.role, missing_fraction=p.missing_fraction, n_unique=p.n_unique)
    return ctx


def _column_catalog(frame, spec: TaskSpec) -> list[dict]:
    """Opaque ids for every column (C001, C002, ... in file order; the target is TARGET).

    Real names stay in application code and in human-facing output; LLM prompts only ever
    see the ids. Before the split no per-column statistics are attached (they would include
    holdout rows); after it, ``build_context`` adds development-row statistics.
    """
    out, i = [], 0
    for name in frame.columns:
        if name == spec.target_column:
            out.append({"name": name, "column_id": "TARGET", "dtype": "target"})
            continue
        i += 1
        kind = "numeric" if frame[name].dtype.kind in "biuf" else "categorical"
        out.append({"name": name, "column_id": f"C{i:03d}", "dtype": kind})
    return out
