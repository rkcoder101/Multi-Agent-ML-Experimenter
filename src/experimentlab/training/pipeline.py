"""sklearn Pipelines: every learned statistic and every data-dependent column decision lives
inside the Pipeline, so it is fitted only on the rows passed to ``fit``, which in CV is
one training fold.

  drop_uninformative  DropUninformativeColumns: drops columns that are constant or empty
                      *in this training fold* and records why (``dropped_``)
  numeric             SimpleImputer(median, add_indicator) -> StandardScaler (linear only)
  categorical         SimpleImputer(constant '__missing__') -> OneHotEncoder(
                          handle_unknown='infrequent_if_exist', max_categories=cap, sparse)
Columns reach the numeric/categorical branches through dtype selectors, so a column dropped
in one fold simply is not selected there. Unseen categories at predict time map to the
fold's 'infrequent' column if one was learned, otherwise to all zeros; they never raise.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from experimentlab.contracts import FeaturePlan, LogisticSpec, MajoritySpec, RandomForestSpec
from experimentlab.training.features import SPARSE_THRESHOLD

MISSING_TOKEN = "__missing__"


class NoUsableFeatures(ValueError):
    """Every planned feature is constant or empty in the training rows."""


class DropUninformativeColumns(TransformerMixin, BaseEstimator):
    """Select the planned feature columns and drop those with no information in ``fit`` rows.

    A column is uninformative if it is entirely missing, or has a single distinct value
    with no missing values. A column with one value plus missing values is kept, because
    its missingness indicator can carry signal. The target is never among ``columns``.
    """

    def __init__(self, columns=()):
        self.columns = columns

    def fit(self, X, y=None):
        dropped: dict[str, str] = {}
        for col in self.columns:
            s = X[col]
            if s.isna().all():
                dropped[col] = "all missing in training fold"
            elif s.nunique(dropna=False) <= 1:
                dropped[col] = "constant in training fold"
        kept = [c for c in self.columns if c not in dropped]
        if not kept:
            raise NoUsableFeatures(
                f"no usable features in training rows: all {len(self.columns)} planned "
                "columns are constant or empty"
            )
        self.dropped_ = dropped
        self.kept_ = kept
        return self

    def transform(self, X):
        check_is_fitted(self, "kept_")
        return X[self.kept_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "kept_")
        return np.asarray(self.kept_, dtype=object)


def build_preprocessor(scale_numeric: bool, max_categories: int) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))
    cat = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_TOKEN)),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    max_categories=max_categories,
                    sparse_output=True,
                ),
            ),
        ]
    )
    # Loader normalisation guarantees: numeric dtype = numeric feature, object = categorical.
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), make_column_selector(dtype_include=np.number)),
            ("cat", cat, make_column_selector(dtype_include=object)),
        ],
        remainder="drop",
        sparse_threshold=SPARSE_THRESHOLD,
    )


def build_estimator(spec, seed: int, n_jobs: int):
    if isinstance(spec, MajoritySpec):
        return DummyClassifier(strategy="most_frequent")
    if isinstance(spec, LogisticSpec):
        # solver pinned: sklearn 1.10's 'auto' "may change without a deprecation warning"
        return LogisticRegression(
            alpha=spec.alpha,
            class_weight=spec.class_weight,
            max_iter=spec.max_iter,
            solver="lbfgs",
        )
    if isinstance(spec, RandomForestSpec):
        return RandomForestClassifier(
            n_estimators=spec.n_estimators,
            max_depth=spec.max_depth,
            min_samples_leaf=spec.min_samples_leaf,
            max_features=spec.max_features,
            class_weight=spec.class_weight,
            random_state=seed,
            n_jobs=n_jobs,
        )
    raise TypeError(f"unsupported spec {type(spec).__name__}")


def build_pipeline(spec, plan: FeaturePlan, seed: int, n_jobs: int, max_categories: int):
    scale = isinstance(spec, LogisticSpec)  # trees and the dummy are scale-invariant
    return Pipeline(
        [
            ("drop_uninformative", DropUninformativeColumns(plan.numeric + plan.categorical)),
            ("prep", build_preprocessor(scale_numeric=scale, max_categories=max_categories)),
            ("model", build_estimator(spec, seed, n_jobs)),
        ]
    )
