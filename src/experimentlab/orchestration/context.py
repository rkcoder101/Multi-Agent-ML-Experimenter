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
    return ctx
