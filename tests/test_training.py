"""Metrics, spec bounds, determinism, failure recording and the service/CLI path."""

import json

import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError

import experimentlab.training.cv as cv_mod
from conftest import FAST_SPECS
from experimentlab.cli import main
from experimentlab.config import validate_config
from experimentlab.contracts import ExperimentSpec, LogisticSpec, RandomForestSpec
from experimentlab.service import TaskNotReady, run_baseline
from experimentlab.training.candidates import phase2_specs
from experimentlab.training.metrics import fold_metrics, summarize

NAMES = ("neg", "pos")


def test_metrics_hand_computed():
    # class 0: TP3 FP1 FN1 -> P=R=F1=0.75 ; class 1: TP1 FP1 FN1 -> P=R=F1=0.5
    m = fold_metrics(np.array([0, 0, 0, 0, 1, 1]), np.array([0, 0, 0, 1, 1, 0]), NAMES)
    assert m["macro_f1"] == pytest.approx(0.625)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["precision"] == pytest.approx({"neg": 0.75, "pos": 0.5})
    assert m["recall"] == pytest.approx({"neg": 0.75, "pos": 0.5})


def test_metrics_majority_predictor_counts_both_classes():
    # Predicting only class 0: F1(neg)=6/7, F1(pos)=0 -> macro 3/7, not 6/7.
    with np.errstate(all="raise"):
        m = fold_metrics(np.array([0, 0, 0, 1]), np.array([0, 0, 0, 0]), NAMES)
    assert m["macro_f1"] == pytest.approx(3 / 7)
    assert m["precision"]["pos"] == 0.0


def test_summarize_uses_sample_std():
    mean, std = summarize([0.5, 0.7])
    assert mean == pytest.approx(0.6) and std == pytest.approx(0.141421, abs=1e-6)
    assert summarize([0.4]) == (0.4, 0.0)


@pytest.mark.parametrize(
    "raw",
    [
        {"family": "random_forest", "n_estimators": 5000},
        {"family": "random_forest", "max_depth": None},
        {"family": "random_forest", "max_features": 1.5},
        {"family": "logistic_regression", "alpha": 0},
        {"family": "logistic_regression", "penalty": "l1"},  # unknown parameter
        {"family": "xgboost"},
    ],
)
def test_spec_bounds_enforced(raw):
    with pytest.raises(ValidationError):
        TypeAdapter(ExperimentSpec).validate_python(raw)


def test_spec_id_is_stable_and_ignores_display_name():
    a = RandomForestSpec(name="a", n_estimators=50)
    b = TypeAdapter(ExperimentSpec).validate_python(
        {"family": "random_forest", "n_estimators": 50, "name": "b"}
    )
    assert a.spec_id == b.spec_id
    assert a.spec_id != RandomForestSpec(n_estimators=51).spec_id


def test_candidate_budget_caps_random_forests():
    assert len(phase2_specs(1)) == 3 and len(phase2_specs(6)) == 5


def test_n_jobs_bounds():
    assert validate_config({"training": {"n_jobs": 2}}).training.n_jobs == 2
    with pytest.raises(ValueError):
        validate_config({"training": {"n_jobs": 3}})


def _scores(run):
    return [
        (r.spec_id, r.trial_key, r.mean_macro_f1, r.std_macro_f1, [f.macro_f1 for f in r.folds])
        for r in run.results
    ]


def test_reruns_are_deterministic_and_n_jobs_invariant(fixture_csv, tmp_path):
    path, spec = fixture_csv
    c1 = validate_config({"runs_dir": str(tmp_path / "r1")})
    c2 = validate_config({"runs_dir": str(tmp_path / "r2"), "training": {"n_jobs": 2}})
    a = run_baseline(path, spec, c1, specs=FAST_SPECS, run_id="a")
    b = run_baseline(path, spec, c1, specs=FAST_SPECS, run_id="b")
    c = run_baseline(path, spec, c2, specs=FAST_SPECS, run_id="c")
    assert a.split.split_id == b.split.split_id == c.split.split_id
    assert _scores(a) == _scores(b) == _scores(c)


def test_failures_are_recorded_not_raised(fixture_csv, config, monkeypatch):
    path, spec = fixture_csv
    real = cv_mod.build_pipeline
    count = {"n": 0}

    def flaky(*args, **kwargs):
        count["n"] += 1
        if count["n"] == 2:
            raise RuntimeError("simulated training failure")
        return real(*args, **kwargs)

    monkeypatch.setattr(cv_mod, "build_pipeline", flaky)
    run = run_baseline(path, spec, config, specs=(LogisticSpec(),))
    r = run.results[0]
    assert r.status == "failed" and r.failed_fold == 1 and len(r.folds) == 1
    assert "simulated training failure" in r.failure_reason
    assert r.mean_macro_f1 is None


def test_artifacts_record_reproducibility_metadata(fixture_csv, config):
    path, spec = fixture_csv
    run = run_baseline(path, spec, config, specs=FAST_SPECS, run_id="meta")
    manifest = json.loads((run.run_dir / "manifest.json").read_text())
    assert manifest["dataset"]["file"] == "churn.csv"  # no absolute path
    assert len(manifest["dataset"]["sha256"]) == 64
    assert manifest["split_id"] == run.split.split_id
    assert {"scikit-learn", "numpy", "pandas", "python"} <= set(manifest["versions"])
    assert manifest["holdout"] == {
        "rows": len(run.split.holdout_rows),
        "scores_computed": 0,
        "denied_requests": 0,
    }
    split = json.loads((run.run_dir / "split.json").read_text())
    assert set(split["dev_rows"]).isdisjoint(split["holdout_rows"])
    for f in run.results:
        assert max(x.encoded_width for x in f.folds) <= run.features.estimated_width


def test_not_ready_task_trains_nothing(fixture_csv, config):
    path, spec = fixture_csv
    bad = spec.model_copy(update={"identifier_columns": ()})  # customer_id now undeclared
    with pytest.raises(TaskNotReady) as info:
        run_baseline(path, bad, config, specs=FAST_SPECS)
    assert info.value.report.status == "needs_clarification"
    assert not config.runs_dir.exists()


def test_cli_validate_exit_codes_and_baseline(fixture_csv, tmp_path, capsys):
    path, spec = fixture_csv
    ok = tmp_path / "ok.json"
    ok.write_text(spec.model_dump_json())
    clarify = tmp_path / "clarify.json"
    clarify.write_text(spec.model_copy(update={"identifier_columns": ()}).model_dump_json())
    invalid = tmp_path / "invalid.json"
    invalid.write_text(spec.model_copy(update={"target_column": "nope"}).model_dump_json())
    assert main(["validate", "--data", str(path), "--task", str(ok)]) == 0
    assert main(["validate", "--data", str(path), "--task", str(clarify)]) == 3
    assert main(["validate", "--data", str(path), "--task", str(invalid)]) == 2
    capsys.readouterr()

    cfg = tmp_path / "c.toml"
    cfg.write_text(f'runs_dir = "{tmp_path / "runs"}"\n[budget]\ncandidate_trials = 1\n')
    assert main(["baseline", "--data", str(path), "--task", str(ok), "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "SEALED (scores computed: 0)" in out and "logistic baseline" in out


def test_cli_dataset_breast_cancer(tmp_path, capsys):
    assert main(["dataset", "breast-cancer", "--out", str(tmp_path)]) == 0
    csv, task = tmp_path / "breast_cancer.csv", tmp_path / "breast_cancer.task.json"
    assert main(["validate", "--data", str(csv), "--task", str(task)]) == 0
    assert "malignant" in capsys.readouterr().out
