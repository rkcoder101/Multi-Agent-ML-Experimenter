"""Application service shared by the CLI (and, from Phase 5, the Streamlit UI).

Phase 2 pipeline, in order:
  load_csv -> validate_dataset (eligibility on all rows; column audit on dev rows only)
  -> apply_resolutions -> make_split_plan -> seal
  -> build_feature_plan (dev rows) -> profile_development (dev rows)
  -> cross_validate_spec for each spec on the same folds -> write artifacts
The holdout goes into the FinalizationService at ``seal`` and is never scored here.
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from experimentlab import __version__
from experimentlab.config import AppConfig
from experimentlab.contracts import (
    DatasetProfile,
    FeaturePlan,
    SplitPlan,
    TaskSpec,
    TrialResult,
    ValidationReport,
)
from experimentlab.data.loader import LoadedDataset, load_csv
from experimentlab.data.profile import profile_development
from experimentlab.data.splits import make_split_plan, seal
from experimentlab.data.validation import apply_resolutions, validate_dataset
from experimentlab.finalize import FinalizationService
from experimentlab.training.candidates import phase2_specs
from experimentlab.training.cv import cross_validate_spec
from experimentlab.training.features import build_feature_plan

VERSIONED_PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "pydantic", "threadpoolctl")


class TaskNotReady(RuntimeError):
    """Validation returned errors or open clarifications; nothing was split or trained."""

    def __init__(self, report: ValidationReport):
        super().__init__(f"task not ready: {report.status}")
        self.report = report


def library_versions() -> dict[str, str]:
    out = {"python": platform.python_version(), "experimentlab": __version__}
    out.update({p: metadata.version(p) for p in VERSIONED_PACKAGES})
    return out


def load_task_spec(path: Path | str) -> TaskSpec:
    return TaskSpec.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def validate_task(
    data_path: Path | str, spec: TaskSpec, config: AppConfig
) -> tuple[LoadedDataset, ValidationReport]:
    ds = load_csv(data_path, config.data)
    report = validate_dataset(
        ds,
        spec,
        config.data,
        seed=config.seed,
        holdout_fraction=config.training.holdout_fraction,
        n_folds=config.budget.cv_folds,
    )
    return ds, report


@dataclass
class BaselineRun:
    run_id: str
    run_dir: Path
    report: ValidationReport
    split: SplitPlan
    features: FeaturePlan
    profile: DatasetProfile
    results: list[TrialResult]
    finalizer: FinalizationService
    rows_used: int


def run_baseline(
    data_path: Path | str,
    spec: TaskSpec,
    config: AppConfig,
    specs=None,
    run_id: str | None = None,
) -> BaselineRun:
    ds, report = validate_task(data_path, spec, config)
    if report.status != "ok":
        raise TaskNotReady(report)

    frame = apply_resolutions(ds.frame, spec)
    split = make_split_plan(
        frame,
        spec,
        ds.fingerprint,
        seed=config.seed,
        holdout_fraction=config.training.holdout_fraction,
        n_folds=config.budget.cv_folds,
    )
    dev, finalizer = seal(frame, spec, split)
    del frame  # from here on only development rows are reachable
    features = build_feature_plan(dev, spec, config.data)
    profile = profile_development(dev, features)

    versions = library_versions()
    specs = specs if specs is not None else phase2_specs(config.budget.candidate_trials)
    results = [
        cross_validate_spec(
            s,
            dev,
            features,
            dataset_fingerprint=ds.fingerprint,
            seed=config.seed,
            n_jobs=config.training.n_jobs,
            max_categories=config.data.max_categories,
            max_encoded_width=config.data.max_encoded_width,
            versions=versions,
        )
        for s in specs
    ]

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = run_id or f"{stamp}-{spec.dataset_name}-{ds.fingerprint[:8]}"
    run_dir = Path(config.runs_dir) / run_id
    run = BaselineRun(
        run_id, run_dir, report, split, features, profile, results, finalizer, len(split.dev_rows)
    )
    _write_artifacts(run, ds, spec, config, versions)
    return run


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_artifacts(run: BaselineRun, ds, spec, config, versions) -> None:
    run.run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "run_id": run.run_id,
        "phase": 2,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": {
            "name": spec.dataset_name,
            "file": ds.source_name,  # file name only, never an absolute path
            "sha256": ds.fingerprint,
            "size_bytes": ds.size_bytes,
            "rows_in_file": len(ds.frame),
            "rows_after_resolutions": len(run.split.dev_rows) + len(run.split.holdout_rows),
        },
        "split_id": run.split.split_id,
        "feature_plan_id": run.features.plan_id,
        "seed": config.seed,
        "config": config.model_dump(mode="json"),
        "task_spec": spec.model_dump(mode="json"),
        "versions": versions,
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "python_executable_in_venv": sys.prefix != sys.base_prefix,
        "holdout": {
            "rows": run.finalizer.holdout_size,
            "scores_computed": run.finalizer.scores_computed,
            "denied_requests": run.finalizer.denied_requests,
        },
    }
    _dump(run.run_dir / "manifest.json", manifest)
    _dump(run.run_dir / "validation.json", run.report.model_dump(mode="json"))
    _dump(run.run_dir / "split.json", run.split.model_dump(mode="json"))
    _dump(run.run_dir / "feature_plan.json", run.features.model_dump(mode="json"))
    _dump(run.run_dir / "profile.json", run.profile.model_dump(mode="json"))
    _dump(run.run_dir / "results.json", [r.model_dump(mode="json") for r in run.results])
    (run.run_dir / "results.md").write_text(results_table(run.results) + "\n", encoding="utf-8")


def results_table(results: list[TrialResult]) -> str:
    head = (
        "| spec | spec_id | status | macro F1 mean ± sd | per-fold macro F1 | accuracy | "
        "fit s | width |\n| --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    rows = []
    for r in results:
        if r.status == "completed":
            folds = ", ".join(f"{f.macro_f1:.3f}" for f in r.folds)
            width = max(f.encoded_width for f in r.folds)
            rows.append(
                f"| {r.spec.name or r.spec.family} | {r.spec_id[:8]} | completed | "
                f"{r.mean_macro_f1:.3f} ± {r.std_macro_f1:.3f} | {folds} | "
                f"{r.mean_accuracy:.3f} | {r.total_fit_seconds:.2f} | {width} |"
            )
        else:
            rows.append(
                f"| {r.spec.name or r.spec.family} | {r.spec_id[:8]} | failed (fold "
                f"{r.failed_fold}): {r.failure_reason} | | | | | |"
            )
    return "\n".join([head, *rows])
