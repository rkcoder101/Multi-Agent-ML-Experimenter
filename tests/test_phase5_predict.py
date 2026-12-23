"""Phase 5A export and prediction: verified bundle, reload equivalence, schema validation,
label/probability output, row order, trusted-path loading and the CLI."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest
from pydantic import TypeAdapter

from experimentlab.cli import EXIT_OK, main
from experimentlab.contracts import ExperimentSpec
from experimentlab.finalization import artifacts as art
from experimentlab.finalization import service as fsvc
from experimentlab.finalization.service import finalize_run
from experimentlab.fixtures import make_fixture
from experimentlab.orchestration.service import RunError, open_store, run_dir
from experimentlab.predict import (
    PredictionInputError,
    load_trusted_model,
    predict_csv,
    predict_frame,
    predict_records,
    read_input_bytes,
    write_predictions,
)
from experimentlab.training.pipeline import build_pipeline
from final_support import RUN_ID, build_base_run, clone, config_for

EXPECTED_FILES = {
    "model.joblib",
    "model_metadata.json",
    "input_schema.json",
    "selection.json",
    "metrics.json",
    "experiments.csv",
    "report.md",
    "environment.json",
    "results.json",
}


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    root = tmp_path_factory.mktemp("final")
    build_base_run(root)
    finalize_run(config_for(root), RUN_ID, confirm=True)
    return root


@pytest.fixture(scope="module")
def cfg_ro(base):
    """Read-only use of the finalized base run."""
    return config_for(base)


@pytest.fixture
def cfg(base, tmp_path):
    return clone(base, tmp_path / "copy")


@pytest.fixture(scope="module")
def new_rows():
    return make_fixture(seed=7, n_rows=50).drop(columns=["churned"])


def bundle(cfg):
    return run_dir(cfg, RUN_ID) / art.ARTIFACT_DIR


# ----------------------------------------------------------------------------- bundle


def test_bundle_contains_every_artifact_with_matching_hashes(cfg_ro):
    d = bundle(cfg_ro)
    manifest = json.loads((d / "manifest.json").read_text())
    assert set(manifest["files"]) == EXPECTED_FILES
    check = art.verify_bundle(
        run_dir(cfg_ro, RUN_ID), open_store(cfg_ro, RUN_ID).finalization()["manifest_sha256"]
    )
    assert check["ok"], check["problems"]
    schema = json.loads((d / "input_schema.json").read_text())
    assert schema["target_column"] == "churned"
    assert "customer_id" not in {f["name"] for f in schema["required_features"]}
    exp = pd.read_csv(d / "experiments.csv")
    assert len(exp) == len(open_store(cfg_ro, RUN_ID).trials(include_stale=True))
    assert exp["selected"].sum() == 1


def test_report_separates_cv_from_holdout_and_labels_agent_commentary(cfg_ro):
    report = (bundle(cfg_ro) / "report.md").read_text()
    for heading in ("Development cross-validation", "Sealed holdout", "Limitations"):
        assert heading.lower() in report.lower(), heading
    assert "unverified" in report.lower()
    metrics = json.loads((bundle(cfg_ro) / "metrics.json").read_text())
    assert {"development_cv", "holdout", "holdout_minus_cv_macro_f1"} <= set(metrics)


@pytest.mark.parametrize(
    "tamper, problem",
    [
        (
            lambda d: (d / "model.joblib").write_bytes((d / "model.joblib").read_bytes() + b"x"),
            "model.joblib: hash mismatch",
        ),
        (lambda d: (d / "report.md").write_text("edited"), "report.md: hash mismatch"),
        (lambda d: (d / "extra.txt").write_text("x"), "unexpected files"),
        (lambda d: (d / "selection.json").unlink(), "selection.json: missing"),
        (
            lambda d: (d / "manifest.json").write_text(
                (d / "manifest.json").read_text().replace('"run_id": "fin"', '"run_id": "other"')
            ),
            "manifest does not match the run database",
        ),
    ],
)
def test_tampered_bundles_are_detected_and_the_model_is_not_loaded(cfg, tamper, problem):
    tamper(bundle(cfg))
    fin = open_store(cfg, RUN_ID).finalization()
    check = art.verify_bundle(run_dir(cfg, RUN_ID), fin["manifest_sha256"])
    assert not check["ok"] and any(problem in p for p in check["problems"]), check
    with pytest.raises(RunError, match="refusing to load the model"):
        load_trusted_model(cfg, RUN_ID)
    # finalize returns the stored result and reports the failed integrity check
    again = finalize_run(cfg, RUN_ID)
    assert again["stored_result"] and not again["integrity"]["ok"]


def test_a_symlinked_model_file_is_refused(cfg, tmp_path):
    d = bundle(cfg)
    outside = tmp_path / "evil.joblib"
    outside.write_bytes((d / "model.joblib").read_bytes())
    (d / "model.joblib").unlink()
    os.symlink(outside, d / "model.joblib")
    with pytest.raises(RunError, match="symlink"):
        load_trusted_model(cfg, RUN_ID)


@pytest.mark.parametrize("bad_id", ["../fin", "fin/../../x", "/etc", ""])
def test_run_ids_cannot_point_outside_the_runs_directory(cfg_ro, bad_id):
    with pytest.raises((RunError, ValueError)):
        load_trusted_model(cfg_ro, bad_id)


def test_an_unfinalized_run_has_no_loadable_model(tmp_path):
    cfg = config_for(tmp_path)
    build_base_run(tmp_path)
    with pytest.raises(RunError, match="not finalized"):
        load_trusted_model(cfg, RUN_ID)


# ----------------------------------------------------------------------------- equivalence


def test_reloaded_pipeline_matches_an_in_memory_refit_exactly(cfg_ro, new_rows):
    store = open_store(cfg_ro, RUN_ID)
    rc = fsvc._run_config(cfg_ro, store)
    sealed = fsvc._Sealed(store, rc)
    spec = TypeAdapter(ExperimentSpec).validate_python(
        store.finalization()["selection"]["selected"]["spec"]
    )
    fresh = build_pipeline(spec, sealed.plan, rc.seed, rc.training.n_jobs, rc.data.max_categories)
    fresh.fit(sealed.dev.X, sealed.dev.y)
    model = load_trusted_model(cfg_ro, RUN_ID)
    reloaded, _ = predict_frame(model, new_rows)
    model.pipeline = fresh
    in_memory, _ = predict_frame(model, new_rows)
    pd.testing.assert_frame_equal(reloaded, in_memory, check_exact=True)


# ----------------------------------------------------------------------------- input schema


def test_reordered_extra_and_target_columns_do_not_change_predictions(cfg_ro, new_rows):
    model = load_trusted_model(cfg_ro, RUN_ID)
    ref, _ = predict_frame(model, new_rows)
    messy = new_rows[list(reversed(new_rows.columns))].assign(note="x", churned=1)
    out, report = predict_frame(model, messy)
    pd.testing.assert_frame_equal(ref, out)
    assert report["ignored_columns"]["extra"] == ["note"]
    assert report["ignored_columns"]["target"] == ["churned"]


def test_missing_values_and_unseen_categories_are_accepted(cfg_ro, new_rows):
    model = load_trusted_model(cfg_ro, RUN_ID)
    rows = new_rows.copy()
    rows.loc[0, "plan"] = "never-seen-plan"
    rows.loc[1, "age"] = np.nan
    rows.loc[2, "region"] = np.nan
    out, _ = predict_frame(model, rows)
    assert len(out) == len(rows) and out["prediction"].notna().all()


def test_missing_columns_and_non_numeric_values_are_rejected_with_every_problem(cfg_ro, new_rows):
    model = load_trusted_model(cfg_ro, RUN_ID)
    bad = new_rows.drop(columns=["tenure_months"]).astype({"age": object})
    bad.loc[3, "age"] = "forty"
    with pytest.raises(PredictionInputError) as err:
        predict_frame(model, bad)
    text = " ".join(err.value.problems)
    assert "tenure_months" in text and "'age' must be numeric" in text and "forty" in text


@pytest.mark.parametrize(
    "data, problem",
    [
        (b"", "empty"),
        (b"\xff\xfe\x00bad", "not UTF-8"),
        (b"a,b\n1,2,3,4\n", "could not be parsed"),
    ],
)
def test_malformed_csv_input_is_rejected(cfg_ro, data, problem):
    model = load_trusted_model(cfg_ro, RUN_ID)
    with pytest.raises(PredictionInputError, match=problem):
        read_input_bytes(data, model.schema, cfg_ro.data)


def test_output_has_original_labels_probabilities_and_input_order(cfg_ro, new_rows):
    model = load_trusted_model(cfg_ro, RUN_ID)
    shuffled = new_rows.sample(frac=1.0, random_state=3).reset_index(drop=True)
    out, _ = predict_frame(model, shuffled)
    assert out["input_row"].tolist() == list(range(len(shuffled)))
    assert out["customer_id"].tolist() == shuffled["customer_id"].tolist()
    assert set(out["prediction"]) <= set(model.class_labels)
    p = out[[f"probability_{c}" for c in model.class_labels]].to_numpy()
    assert np.allclose(p.sum(axis=1), 1.0)
    # the label is the class with the higher probability (default decision rule)
    assert (np.array(model.class_labels)[p.argmax(axis=1)] == out["prediction"]).all()
    single, _ = predict_records(model, [shuffled.iloc[0].to_dict()])
    assert single["prediction"][0] == out["prediction"][0]


def test_prediction_never_refits(cfg_ro, new_rows, monkeypatch):
    model = load_trusted_model(cfg_ro, RUN_ID)

    def no_fit(*_a, **_k):
        raise AssertionError("prediction must not fit")

    monkeypatch.setattr(model.pipeline, "fit", no_fit)
    predict_frame(model, new_rows)


def test_writing_predictions_refuses_overwrite_and_same_file(cfg_ro, new_rows, tmp_path):
    inp = tmp_path / "in.csv"
    new_rows.to_csv(inp, index=False)
    out = tmp_path / "out.csv"
    predict_csv(cfg_ro, RUN_ID, inp, out)
    with pytest.raises(PredictionInputError, match="--force"):
        predict_csv(cfg_ro, RUN_ID, inp, out)
    with pytest.raises(PredictionInputError, match="differ from the input"):
        predict_csv(cfg_ro, RUN_ID, inp, inp, force=True)
    with pytest.raises(PredictionInputError, match=r"\.csv"):
        write_predictions(pd.DataFrame({"a": [1]}), tmp_path / "out.txt")


# ----------------------------------------------------------------------------- CLI


def test_cli_finalize_requires_confirm_and_predict_round_trip(cfg, new_rows, tmp_path, capsys):
    # a fresh, unfinalized run for the confirm check
    fresh_root = tmp_path / "fresh"
    build_base_run(fresh_root)
    rd = ["--runs-dir", str(fresh_root / "runs")]
    assert main(["run", "finalize", RUN_ID, *rd]) != EXIT_OK
    assert "confirm" in capsys.readouterr().err.lower()
    assert open_store(config_for(fresh_root), RUN_ID).finalization() is None

    rd = ["--runs-dir", str(cfg.runs_dir)]
    assert main(["run", "results", RUN_ID, *rd]) == EXIT_OK
    assert "holdout" in capsys.readouterr().out
    inp, out = tmp_path / "in.csv", tmp_path / "pred.csv"
    new_rows.to_csv(inp, index=False)
    assert (
        main(["predict", "--run-id", RUN_ID, "--input", str(inp), "--output", str(out), *rd])
        == EXIT_OK
    )
    cli = pd.read_csv(out)
    direct, _ = predict_frame(load_trusted_model(cfg, RUN_ID), new_rows)
    assert cli["prediction"].astype(str).tolist() == direct["prediction"].astype(str).tolist()
