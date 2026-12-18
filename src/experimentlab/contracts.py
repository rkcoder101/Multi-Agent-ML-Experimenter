"""Typed records shared across the application.

Implemented so far: TaskSpec (Phase 1, extended in Phase 2), ValidationIssue/Report,
FeaturePlan, SplitPlan, DatasetProfile, ExperimentSpec, FoldResult, TrialResult.
Planned: Review, AgentMessage, RunState (Phase 3), FinalReport (Phase 5).

All records forbid unknown fields, so a misspelt key is an error, not a silent default.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from experimentlab.hashing import stable_id


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- task


class TaskSpec(_Record):
    """A user-confirmed description of the prediction task.

    Human resolutions of validation questions are explicit, recorded fields:
    ``excluded_columns``, ``confirmed_features``, ``duplicate_policy`` and
    ``missing_target_policy``. Nothing is dropped or kept by a silent default.
    """

    dataset_name: str = Field(min_length=1)
    task_type: Literal["binary_classification"] = "binary_classification"
    objective: Literal["macro_f1"] = "macro_f1"
    target_column: str = Field(min_length=1)
    positive_label: str | int
    prediction_time: str = Field(
        min_length=1, description="When a prediction is made, in plain words."
    )
    unavailable_at_prediction: tuple[str, ...] = Field(
        default=(), description="Columns not known at prediction time; excluded from features."
    )
    identifier_columns: tuple[str, ...] = Field(
        default=(), description="Row/entity identifiers; never used as features."
    )
    excluded_columns: tuple[str, ...] = Field(
        default=(), description="Other columns the user chose to exclude."
    )
    confirmed_features: tuple[str, ...] = Field(
        default=(), description="Flagged columns the user confirmed are valid features."
    )
    duplicate_policy: Literal["unresolved", "keep", "drop_exact"] = "unresolved"
    missing_target_policy: Literal["unresolved", "drop_rows"] = "unresolved"
    rows_independent: bool = Field(description="True if rows do not share entities.")
    time_ordered: bool = Field(description="True if row order/time matters for splitting.")
    synthetic: bool = False
    notes: str = ""

    @model_validator(mode="after")
    def _column_roles_are_consistent(self) -> TaskSpec:
        excluded = (
            set(self.unavailable_at_prediction)
            | set(self.identifier_columns)
            | set(self.excluded_columns)
        )
        if self.target_column in excluded | set(self.confirmed_features):
            raise ValueError(
                "target_column must not appear in unavailable_at_prediction, "
                "identifier_columns, excluded_columns or confirmed_features"
            )
        both = excluded & set(self.confirmed_features)
        if both:
            raise ValueError(f"columns both excluded and confirmed: {sorted(both)}")
        return self

    @property
    def declared_exclusions(self) -> dict[str, str]:
        """Column -> reason, for every column the user excluded."""
        out: dict[str, str] = {}
        for col in self.identifier_columns:
            out[col] = "identifier (user-declared)"
        for col in self.unavailable_at_prediction:
            out[col] = "unavailable at prediction time (user-declared)"
        for col in self.excluded_columns:
            out[col] = "excluded by user"
        return out


# --------------------------------------------------------------------------- validation

Severity = Literal["error", "clarify", "warning"]


class ValidationIssue(_Record):
    """error: cannot proceed. clarify: needs an explicit human answer in the TaskSpec.
    warning: proceeds; recorded for the report."""

    code: str
    severity: Severity
    message: str
    column: str | None = None
    guidance: str = ""
    details: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class ValidationReport(_Record):
    status: Literal["ok", "needs_clarification", "invalid"]
    dataset_fingerprint: str
    n_rows: int
    n_columns: int
    class_counts: dict[str, int] = Field(default_factory=dict)
    issues: tuple[ValidationIssue, ...] = ()

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def clarifications(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "clarify"]


# --------------------------------------------------------------------------- features


class FeaturePlan(_Record):
    """Which columns are used, how they are typed, and the resource estimate."""

    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    excluded: dict[str, str]
    estimated_width: int
    estimated_dense_mb: float
    estimated_sparse_mb: float

    @property
    def plan_id(self) -> str:
        return stable_id(
            {"numeric": self.numeric, "categorical": self.categorical, "excluded": self.excluded}
        )


# --------------------------------------------------------------------------- splits


class FoldIndices(_Record):
    """Row numbers refer to the 0-based data row in the original CSV."""

    train_rows: tuple[int, ...]
    val_rows: tuple[int, ...]


class SplitPlan(_Record):
    dataset_fingerprint: str
    seed: int
    holdout_fraction: float
    n_folds: int
    dev_rows: tuple[int, ...]
    holdout_rows: tuple[int, ...]
    folds: tuple[FoldIndices, ...]

    @property
    def split_id(self) -> str:
        return stable_id(self.model_dump(mode="json"))


# --------------------------------------------------------------------------- profile


class ColumnProfile(_Record):
    column_id: str = Field(description="Opaque id (c001, ...) for later agent prompts.")
    name: str
    role: Literal["numeric", "categorical", "excluded"]
    missing_fraction: float
    n_unique: int
    numeric_summary: dict[str, float] | None = None
    top_categories: dict[str, int] | None = None
    exclusion_reason: str | None = None


class DatasetProfile(_Record):
    """Computed on development rows only; the holdout is never profiled."""

    source: Literal["development_rows"] = "development_rows"
    n_rows: int
    class_counts: dict[str, int]
    columns: tuple[ColumnProfile, ...]


# --------------------------------------------------------------------------- experiments


class _SpecBase(_Record):
    name: str = Field(default="", description="Display label; not part of spec_id.")

    @property
    def spec_id(self) -> str:
        return stable_id(self.model_dump(mode="json", exclude={"name"}))


class MajoritySpec(_SpecBase):
    family: Literal["majority"] = "majority"


class LogisticSpec(_SpecBase):
    family: Literal["logistic_regression"] = "logistic_regression"
    alpha: float = Field(1.0, ge=1e-3, le=1e3, description="Regularization strength = 1/C.")
    class_weight: Literal["balanced"] | None = None
    max_iter: int = Field(1000, ge=100, le=5000)


class RandomForestSpec(_SpecBase):
    family: Literal["random_forest"] = "random_forest"
    n_estimators: int = Field(200, ge=10, le=500)
    max_depth: int = Field(8, ge=1, le=32)
    min_samples_leaf: int = Field(1, ge=1, le=50)
    max_features: Literal["sqrt", "log2"] | Annotated[float, Field(gt=0.0, le=1.0)] = "sqrt"
    class_weight: Literal["balanced", "balanced_subsample"] | None = None


ExperimentSpec = Annotated[
    MajoritySpec | LogisticSpec | RandomForestSpec, Field(discriminator="family")
]


class FoldResult(_Record):
    fold: int
    n_train: int
    n_val: int
    macro_f1: float
    accuracy: float
    precision: dict[str, float]
    recall: dict[str, float]
    encoded_width: int
    excluded_features: dict[str, str] = Field(
        default_factory=dict, description="Columns dropped in this training fold, with reason."
    )
    fit_seconds: float
    predict_seconds: float


class TrialResult(_Record):
    trial_key: str = Field(description="Hash of spec, dataset, split, feature plan, versions.")
    spec_id: str
    spec: ExperimentSpec
    status: Literal["completed", "failed"]
    dataset_fingerprint: str
    split_id: str
    feature_plan_id: str
    seed: int
    folds: tuple[FoldResult, ...] = ()
    mean_macro_f1: float | None = None
    std_macro_f1: float | None = Field(None, description="Sample std (ddof=1) across folds.")
    mean_accuracy: float | None = None
    total_fit_seconds: float = 0.0
    total_predict_seconds: float = 0.0
    failure_reason: str | None = None
    failed_fold: int | None = None
    warnings: tuple[str, ...] = Field(default=(), description="Distinct warnings raised.")
