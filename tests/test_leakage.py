"""Leakage prevention: preprocessing statistics come only from each training fold, and
holdout rows never reach fit or predict.

``test_cv_fits_only_on_training_fold_rows`` is the canary: if cross-validation ever fitted
a pipeline (or its imputer/scaler/encoder) on development rows outside the training fold,
or touched holdout rows, it fails.
"""

import numpy as np
import pandas as pd
import pytest

import experimentlab.training.cv as cv_mod
from conftest import FAST_SPECS, spec_for, write_csv
from experimentlab.config import DataLimits
from experimentlab.contracts import LogisticSpec
from experimentlab.data.loader import load_csv
from experimentlab.data.splits import make_split_plan, seal
from experimentlab.data.validation import validate_dataset
from experimentlab.service import run_baseline
from experimentlab.training.cv import cross_validate_spec
from experimentlab.training.features import build_feature_plan
from experimentlab.training.pipeline import build_pipeline

LIMITS = DataLimits()
CANARY = "ONLY_IN_ONE_VAL_FOLD"


def _leaky_frame(n=240, seed=3):
    """x1 has very different scales across rows, so fold medians/means differ clearly."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n) * np.where(np.arange(n) % 2 == 0, 1.0, 50.0)
    x1[rng.random(n) < 0.1] = np.nan
    color = rng.choice(["red", "green", "blue"], size=n).astype(object)
    y = (rng.random(n) < 0.4).astype(int)
    x2 = rng.normal(size=n).round(4)  # keeps rows distinct (no duplicate-row clarification)
    return pd.DataFrame({"x1": x1.round(4), "x2": x2, "color": color, "y": y})


@pytest.fixture
def prepared(tmp_path):
    spec = spec_for()
    frame = _leaky_frame()
    ds = load_csv(write_csv(tmp_path, frame), LIMITS)
    report = validate_dataset(ds, spec, LIMITS)
    assert report.status == "ok"
    plan = make_split_plan(ds.frame, spec, ds.fingerprint, 0, 0.2, 3)
    dev, vault = seal(ds.frame, spec, plan)
    # Plant a category that appears in exactly one validation row of fold 0.
    val_pos = dev.folds[0][1][0]
    dev.X.iloc[val_pos, dev.X.columns.get_loc("color")] = CANARY
    features = build_feature_plan(dev, spec, LIMITS)
    return dev, vault, features, ds


def _spy(monkeypatch):
    calls, pipes = [], []
    real = cv_mod.build_pipeline

    def spy(*args, **kwargs):
        pipe = real(*args, **kwargs)
        fit, predict = pipe.fit, pipe.predict

        def rec_fit(X, y, **kw):
            calls.append(("fit", frozenset(X.index)))
            return fit(X, y, **kw)

        def rec_predict(X, **kw):
            calls.append(("predict", frozenset(X.index)))
            return predict(X, **kw)

        pipe.fit, pipe.predict = rec_fit, rec_predict
        pipes.append(pipe)
        return pipe

    monkeypatch.setattr(cv_mod, "build_pipeline", spy)
    return calls, pipes


def _cv(spec, dev, features, ds):
    return cross_validate_spec(
        spec,
        dev,
        features,
        dataset_fingerprint=ds.fingerprint,
        seed=0,
        n_jobs=1,
        max_categories=50,
        max_encoded_width=2000,
        versions={},
    )


def test_cv_fits_only_on_training_fold_rows(prepared, monkeypatch):
    dev, vault, features, ds = prepared
    calls, pipes = _spy(monkeypatch)
    result = _cv(LogisticSpec(), dev, features, ds)
    assert result.status == "completed"
    holdout = set(vault.holdout_row_numbers)
    assert len(pipes) == len(dev.folds) == 3

    for k, (tr, va) in enumerate(dev.folds):
        train_rows = frozenset(dev.X.index[tr])
        val_rows = frozenset(dev.X.index[va])
        assert calls[2 * k] == ("fit", train_rows)
        assert calls[2 * k + 1] == ("predict", val_rows)
        assert train_rows.isdisjoint(holdout) and val_rows.isdisjoint(holdout)

        # Learned statistics equal training-fold statistics, not dev-wide ones.
        prep = pipes[k].named_steps["prep"]
        num = prep.named_transformers_["num"]
        x_train = dev.X.iloc[tr]["x1"]
        assert num.named_steps["impute"].statistics_[0] == pytest.approx(x_train.median())
        imputed = x_train.fillna(x_train.median())
        assert num.named_steps["scale"].mean_[0] == pytest.approx(imputed.mean())
        assert x_train.median() != pytest.approx(dev.X["x1"].median())  # test is sensitive

        cats = prep.named_transformers_["cat"].named_steps["onehot"].categories_[0]
        if k == 0:  # the canary row is a validation row only in fold 0
            assert CANARY not in cats, "encoder learned a category from validation rows"
        else:  # in folds 1-2 it is a training row, so it must be learned (test is sensitive)
            assert CANARY in cats


def test_unseen_category_at_predict_time_is_handled(prepared):
    dev, _, features, _ = prepared
    tr, va = dev.folds[0]
    pipe = build_pipeline(LogisticSpec(), features, 0, 1, 50)
    pipe.fit(dev.X.iloc[tr], dev.y[tr])
    X_new = dev.X.iloc[va].copy()
    X_new["color"] = "never_seen_colour"
    pred = pipe.predict(X_new)  # must not raise
    assert len(pred) == len(va)
    enc = pipe.named_steps["prep"].named_transformers_["cat"]
    encoded = enc.transform(X_new[["color"]])
    assert encoded.sum() == 0  # no infrequent bin learned -> all-zero row


def test_unseen_category_maps_to_infrequent_bin_when_capped():
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"city": [f"c{i}" for i in rng.integers(0, 30, 300)]}, dtype=object)
    from experimentlab.contracts import FeaturePlan

    plan = FeaturePlan(
        numeric=(),
        categorical=("city",),
        excluded={},
        estimated_width=5,
        estimated_dense_mb=0,
        estimated_sparse_mb=0,
    )
    pipe = build_pipeline(LogisticSpec(), plan, 0, 1, max_categories=5)
    pipe.fit(train, rng.integers(0, 2, 300))
    prep = pipe.named_steps["prep"]
    out = prep.transform(pd.DataFrame({"city": ["brand_new"]}, dtype=object))
    names = list(prep.get_feature_names_out())
    assert len(names) == 5 and names[-1].endswith("infrequent_sklearn")
    assert out.toarray()[0, -1] == 1.0


def test_end_to_end_never_touches_holdout(fixture_csv, config, monkeypatch):
    path, spec = fixture_csv
    calls, _ = _spy(monkeypatch)
    run = run_baseline(path, spec, config, specs=FAST_SPECS)
    holdout = set(run.split.holdout_rows)
    touched = set().union(*(rows for _, rows in calls))
    assert touched and touched.isdisjoint(holdout)
    assert touched == set(run.split.dev_rows)
    assert run.finalizer.scores_computed == 0 and run.finalizer.denied_requests == 0
    assert {c for c, _ in calls} == {"fit", "predict"}


def _plan_for(frame, spec, tmp_path, max_categories=50):
    limits = DataLimits(max_categories=max_categories)
    ds = load_csv(write_csv(tmp_path, frame), limits)
    split = make_split_plan(ds.frame, spec, ds.fingerprint, 0, 0.2, 3)
    dev, _ = seal(ds.frame, spec, split)
    return dev, build_feature_plan(dev, spec, limits), ds


def test_uninformative_exclusion_is_decided_per_training_fold(tmp_path):
    """'rare' is constant except in rows that fold 0 validates on, so only fold 0's training
    rows see it as constant. A dev-wide rule would keep it in all folds."""
    frame = _leaky_frame()
    frame["const"] = 5
    spec = spec_for()
    dev, plan, ds = _plan_for(frame, spec, tmp_path)
    val0_rows = list(dev.X.index[dev.folds[0][1][:5]])
    dev.X["rare"] = 0.0
    dev.X.loc[val0_rows, "rare"] = 1.0
    plan = plan.model_copy(update={"numeric": (*plan.numeric, "rare")})

    result = _cv(LogisticSpec(), dev, plan, ds)
    assert result.status == "completed"
    excl = [f.excluded_features for f in result.folds]
    assert all(e.get("const") == "constant in training fold" for e in excl)
    assert excl[0].get("rare") == "constant in training fold"
    assert "rare" not in excl[1] and "rare" not in excl[2]
    assert all("y" not in e for e in excl)  # the target is never a feature candidate


def test_no_usable_features_in_a_fold_fails_the_trial_gracefully(tmp_path):
    frame = _leaky_frame()
    spec = spec_for()
    dev, plan, ds = _plan_for(frame, spec, tmp_path)
    val0_rows = list(dev.X.index[dev.folds[0][1][:5]])
    dev.X["rare"] = 0.0
    dev.X.loc[val0_rows, "rare"] = 1.0
    only_rare = plan.model_copy(update={"numeric": ("rare",), "categorical": ()})
    result = _cv(LogisticSpec(), dev, only_rare, ds)
    assert result.status == "failed" and result.failed_fold == 0
    assert result.failure_reason.startswith("NoUsableFeatures")


def test_high_cardinality_grouping_is_learned_per_training_fold(tmp_path):
    """Each fold keeps the top (max_categories - 1) levels of *its own training rows*."""
    rng = np.random.default_rng(14)  # seed chosen: no count ties at the cut-off
    n = 600
    levels = [f"L{i:02d}" for i in range(12)]
    weights = np.linspace(1.0, 0.6, len(levels))
    city = rng.choice(levels, size=n, p=weights / weights.sum())
    frame = pd.DataFrame(
        {"x1": rng.normal(size=n).round(6), "city": city, "y": rng.integers(0, 2, n)}
    )
    spec = spec_for(confirmed_features=("city",))
    dev, plan, _ds = _plan_for(frame, spec, tmp_path, max_categories=5)
    dev_top = set(dev.X["city"].value_counts().index[:4])

    differs = False
    for tr, _ in dev.folds:
        pipe = build_pipeline(LogisticSpec(), plan, 0, 1, 5)
        pipe.fit(dev.X.iloc[tr], dev.y[tr])
        enc = pipe.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"]
        infrequent = set(enc.infrequent_categories_[0])
        frequent = set(enc.categories_[0]) - infrequent
        counts = dev.X.iloc[tr]["city"].value_counts()
        assert frequent == set(counts.index[:4])  # learned from this fold's training rows
        assert counts.iloc[3] > counts.iloc[4]  # no tie at the cut-off, so the check is exact
        differs |= frequent != dev_top
    assert differs, "fixture must make at least one fold differ from dev-wide grouping"
