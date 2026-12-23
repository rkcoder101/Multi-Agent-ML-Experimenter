"""Finalization: lock the CV selection, refit on all development rows, evaluate the sealed
holdout once, export a verified bundle. Shared by the CLI and the dashboard.

States (``finalization.status`` in the run database)::

    (none) -> in_progress -> selection_locked -> evaluated -> finalized
                  \\______________\\_______________\\-> failed (stage + error kept)

Guarantees (and their limits):

* Selection uses development CV only and is persisted, with its SHA-256, *before* the
  holdout is touched. A persisted selection is never recomputed or changed; recovery reuses
  it. The holdout result can therefore never influence which model is chosen.
* Holdout metrics are stored only in the finalization table and the exported bundle. They
  are never written to the event log, never put in an agent observation, and the run is
  terminal, so no agent can act on them.
* Idempotent: a finalized run returns its stored result (after verifying the bundle)
  without fitting or scoring anything.
* Concurrency: one finalizer per run, enforced by an in-process lock plus an owner token
  (pid and process start time) claimed inside a SQLite write transaction.
* Crash recovery is explicit (``recover=True`` / ``--recover``) and resumes from the last
  recorded stage. Before each holdout evaluation, ``holdout_evaluations_started`` is
  committed; ``..._completed`` after the metrics are stored. If a process dies between the
  two, the holdout may have been scored once without the result being saved; a recovery
  then scores it again (deterministic refit, same locked model) and both counters show it.
  So this is not exactly-once execution across crashes: it is at most one *persisted*
  evaluation per run, with every evaluation attempt counted and logged.
* Export is atomic (``artifacts.py``): the bundle appears complete or not at all.
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
import time
from pathlib import Path

import numpy as np
from pydantic import TypeAdapter

from experimentlab.config import AppConfig
from experimentlab.contracts import ExperimentSpec, TaskSpec
from experimentlab.data.loader import load_csv
from experimentlab.data.splits import make_split_plan, seal
from experimentlab.data.validation import apply_resolutions, check_eligibility
from experimentlab.finalization import artifacts as art
from experimentlab.finalize import SelectionLock
from experimentlab.hashing import canonical_json, sha256_text
from experimentlab.orchestration.service import RunError, open_store, run_dir, stored_config
from experimentlab.orchestration.state import TERMINAL, RunStatus
from experimentlab.orchestration.store import RunStore, utc_now
from experimentlab.procs import token_alive, token_for
from experimentlab.selection import Compatibility, NoEligibleTrial, select_model
from experimentlab.service import library_versions
from experimentlab.training.features import build_feature_plan
from experimentlab.training.pipeline import build_pipeline

_SPEC = TypeAdapter(ExperimentSpec)
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
REFERENCE_ROWS = 200  # development rows used for the serialisation round-trip check


class SimulatedFinalizationCrash(BaseException):
    """Test fault: escapes ``except Exception`` like a killed process."""


def _lock_for(path: Path) -> threading.Lock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(str(Path(path).resolve()), threading.Lock())


def _sha_json(obj) -> str:
    return sha256_text(canonical_json(obj))


# ----------------------------------------------------------------------------- data


class _Sealed:
    """Development rows, the holdout vault and the feature plan, rebuilt from the run's
    stored inputs and verified against the run's records."""

    def __init__(self, store: RunStore, config: AppConfig):
        row = store.run_row()
        state = store.load_state()
        spec_row = store.task_spec_row(state.task_spec_version)
        self.spec = TaskSpec.model_validate_json(spec_row["spec_json"])
        self.spec_version = state.task_spec_version
        self.spec_sha = _sha_json(self.spec.model_dump(mode="json"))
        if self.spec_sha != spec_row["spec_sha256"]:
            raise RunError("stored task spec does not match its hash")
        ds = load_csv(row["data_path"], config.data)
        if ds.fingerprint != row["dataset_sha256"]:
            raise RunError(
                "the input CSV changed since the run started (sha256 differs); refusing to "
                "finalize against different data"
            )
        eligibility = check_eligibility(ds, self.spec, config.data)
        if eligibility.status != "ok":
            raise RunError(f"task spec v{self.spec_version} is not eligible: {eligibility.status}")
        frame = apply_resolutions(ds.frame, self.spec)
        split = make_split_plan(
            frame,
            self.spec,
            ds.fingerprint,
            seed=config.seed,
            holdout_fraction=config.training.holdout_fraction,
            n_folds=config.budget.cv_folds,
        )
        self.dev, self.vault = seal(frame, self.spec, split)
        del frame
        self.plan = build_feature_plan(self.dev, self.spec, config.data)
        if self.plan.plan_id != state.feature_plan_id:
            raise RunError("the rebuilt feature plan differs from the run's; refusing")
        self.dataset_fp = ds.fingerprint
        self.split = split

    def compat(self, config: AppConfig, versions: dict) -> Compatibility:
        return Compatibility(
            dataset_fingerprint=self.dataset_fp,
            split_id=self.dev.split_id,
            feature_plan_id=self.plan.plan_id,
            seed=config.seed,
            versions=versions,
            n_folds=config.budget.cv_folds,
            task_spec_version=self.spec_version,
            task_spec_sha256=self.spec_sha,
        )


def _run_config(config: AppConfig, store: RunStore) -> AppConfig:
    return stored_config(store).model_copy(update={"runs_dir": config.runs_dir})


def _check_versions(store: RunStore) -> dict:
    stored = json.loads(store.run_row()["versions_json"])
    now = library_versions()
    changed = {
        k: (stored.get(k), now.get(k))
        for k in set(stored) | set(now)
        if stored.get(k) != now.get(k)
    }
    if changed:
        raise RunError(
            f"library versions changed since the run (refit would not reproduce it): {changed}"
        )
    return stored


def agent_recommendation(store: RunStore) -> dict | None:
    ends = store.events(("run_terminated",))
    if not ends:
        return None
    end = ends[-1]
    claim = end["payload"].get("best_trial")
    if not claim:
        return None
    return {"trial_id": claim, "source_event": end["event_id"], "by": "supervisor (stop)"}


# ----------------------------------------------------------------------------- preview


def recommend(config: AppConfig, run_id: str) -> dict:
    """The deterministic CV selection *now* (not locked, no holdout). Safe to call often."""
    from experimentlab.orchestration.context import build_context
    from experimentlab.orchestration.evidence import compatibility

    store = open_store(config, run_id)
    rc = _run_config(config, store)
    state = store.load_state()
    row = store.task_spec_row(state.task_spec_version)
    spec = TaskSpec.model_validate_json(row["spec_json"])
    ctx = build_context(
        store.run_row()["data_path"],
        spec,
        state.task_spec_version,
        rc,
        expected_sha256=store.run_row()["dataset_sha256"],
    )
    versions = json.loads(store.run_row()["versions_json"])
    compat = compatibility(ctx, rc, versions)
    if compat is None:
        raise RunError("development data is not ready for this run (task spec not eligible)")
    record = select_model(
        store.trials(include_stale=True),
        compat,
        tolerance=rc.selection.tolerance,
        agent_recommendation=agent_recommendation(store),
    )
    record["locked"] = False
    return record


# ----------------------------------------------------------------------------- finalize


def _event(store: RunStore, kind: str, summary: str, payload: dict | None = None) -> None:
    store.add_event(kind, "engine", summary, payload or {}, budget=store.load_state().budget)


def _result(store: RunStore, directory: Path, *, stored: bool, verify: bool = True) -> dict:
    fin = store.finalization()
    out = {
        "run_id": store.load_state().run_id,
        "status": fin["status"],
        "stored_result": stored,
        "selection": fin["selection"],
        "metrics": fin["metrics"],
        "manifest_sha256": fin["manifest_sha256"],
        "model_sha256": fin["model_sha256"],
        "fits": fin["fits"],
        "holdout_evaluations_started": fin["holdout_evaluations_started"],
        "holdout_evaluations_completed": fin["holdout_evaluations_completed"],
        "attempts": fin["attempts"],
        "started_utc": fin["started_utc"],
        "finished_utc": fin["finished_utc"],
        "failed_stage": fin["failed_stage"],
        "error": fin["error"],
        "artifact_dir": str(directory / art.ARTIFACT_DIR),
    }
    if verify and fin["status"] == "finalized":
        out["integrity"] = art.verify_bundle(directory, fin["manifest_sha256"])
    return out


def finalization_status(config: AppConfig, run_id: str) -> dict | None:
    store = open_store(config, run_id)
    if store.finalization() is None:
        return None
    return _result(store, run_dir(config, run_id), stored=True)


def finalize_run(
    config: AppConfig,
    run_id: str,
    *,
    confirm: bool = False,
    recover: bool = False,
    faults: dict | None = None,
) -> dict:
    """Finalize a terminal run (see the module docstring for guarantees)."""
    faults = faults or {}
    store = open_store(config, run_id)
    directory = run_dir(config, run_id)
    fin = store.finalization()
    if fin is not None and fin["status"] == "finalized":
        return _result(store, directory, stored=True)  # idempotent: nothing refit or scored
    if not confirm:
        raise RunError(
            "finalization fits the selected pipeline on all development rows and scores the "
            "sealed holdout once; confirm explicitly (CLI: --confirm)"
        )
    state = store.load_state()
    if RunStatus(state.status) not in TERMINAL:
        raise RunError(
            f"run {run_id} is {state.status}; finalize only after it has stopped "
            "(wait for it to finish, or cancel it)"
        )
    lock = _lock_for(store.path)
    if not lock.acquire(blocking=False):
        raise RunError(f"finalization of {run_id} is already in progress in this process")
    try:
        _claim(store, recover)
        return _finalize(store, config, directory, faults)
    finally:
        lock.release()


def _claim(store: RunStore, recover: bool) -> None:
    mine = token_for()
    with store.tx():
        fin = store.finalization()
        if fin is None:
            store.create_finalization(mine)
            store.log_finalization("started", {"owner": mine})
            _event(store, "finalization_started", "finalization started (explicitly confirmed)")
            return
        if fin["status"] == "finalized":
            return
        if fin["owner_token"] and fin["owner_token"] != mine and token_alive(fin["owner_token"]):
            raise RunError("finalization is already in progress in another process")
        locked_for_batch = (
            fin["status"] == "selection_locked"
            and fin["owner_token"] is None
            and fin["failed_stage"] is None
            and fin["metrics"] is None
        )
        if locked_for_batch:  # lock_selection() finished cleanly: continue, nothing to recover
            store.update_finalization(owner_token=mine)
            store.log_finalization("continue_after_lock", {"owner": mine})
            return
        if not recover:
            where = fin["failed_stage"] or fin["status"]
            raise RunError(
                f"a previous finalization stopped at stage '{where}'"
                + (f" ({fin['error']})" if fin["error"] else "")
                + ". Nothing is repeated silently: rerun with --recover to continue from the "
                "recorded stage (the locked selection is reused)"
            )
        resume_status = (
            "evaluated"
            if fin["metrics"] is not None
            else "selection_locked"
            if fin["selection"] is not None
            else "in_progress"
        )
        store.update_finalization(
            status=resume_status,
            owner_token=mine,
            attempts=fin["attempts"] + 1,
            failed_stage=None,
            error=None,
        )
        store.log_finalization(
            "recovery",
            {"from_status": fin["status"], "failed_stage": fin["failed_stage"], "owner": mine},
        )
        _event(store, "finalization_recovered", f"finalization recovery from {resume_status}")


def _hook(faults: dict, name: str) -> None:
    if faults.get(name):
        raise SimulatedFinalizationCrash(name)


def _finalize(store: RunStore, config: AppConfig, directory: Path, faults: dict) -> dict:
    stage = "prepare"
    try:
        if store.finalization()["status"] == "finalized":
            return _result(store, directory, stored=True)
        rc = _run_config(config, store)
        versions = _check_versions(store)
        removed = art.cleanup_partials(directory)
        if removed:
            store.log_finalization("partial_bundles_removed", {"dirs": removed})
        sealed = _Sealed(store, rc)

        stage = "selection"
        _lock(store, rc, sealed, versions)
        _hook(faults, "after_selection_locked")
        fin = store.finalization()
        selection = fin["selection"]
        if _sha_json(selection) != fin["selection_sha256"]:
            raise RunError("stored selection does not match its hash; refusing to continue")

        stage = "refit"
        spec = _SPEC.validate_python(selection["selected"]["spec"])
        pipe = build_pipeline(
            spec, sealed.plan, rc.seed, rc.training.n_jobs, rc.data.max_categories
        )
        t0 = time.perf_counter()
        pipe.fit(sealed.dev.X, sealed.dev.y)
        fit_seconds = round(time.perf_counter() - t0, 4)
        ref_X = sealed.dev.X.iloc[:REFERENCE_ROWS]
        ref_pred = np.asarray(pipe.predict(ref_X))
        ref_proba = np.asarray(pipe.predict_proba(ref_X))
        dev_sha = hashlib.sha256(
            np.asarray(pipe.predict_proba(sealed.dev.X)).round(12).tobytes()
        ).hexdigest()
        with store.tx():
            store.update_finalization(fits=store.finalization()["fits"] + 1)
            store.log_finalization("refit", {"rows": len(sealed.dev.y), "seconds": fit_seconds})

        stage = "holdout_evaluation"
        fin = store.finalization()
        if fin["metrics"] is None:
            repeat = fin["holdout_evaluations_started"] > fin["holdout_evaluations_completed"]
            with store.tx():
                store.update_finalization(
                    holdout_evaluations_started=fin["holdout_evaluations_started"] + 1
                )
                store.log_finalization(
                    "holdout_evaluation_started",
                    {
                        "repeat_after_interruption": repeat,
                        "note": "selection was locked before the first evaluation"
                        if repeat
                        else "",
                    },
                )
                _event(
                    store,
                    "holdout_evaluation_started",
                    "sealed holdout evaluation started for the locked selection"
                    + (" (repeat after an interrupted evaluation)" if repeat else ""),
                )
            _hook(faults, "during_holdout_evaluation")
            persisted = store.finalization()["selection_sha256"]
            sel_lock = SelectionLock(
                selection["selected_trial_id"], _sha_json(selection), persisted
            )
            holdout = sealed.vault.evaluate_locked(pipe, sel_lock, sealed.dev.class_names)
            rows = holdout.pop("_row_predictions")
            metrics = _metrics_record(selection, holdout, sealed)
            with store.tx():
                store.save_holdout_predictions(sealed.dev.split_id, rows, _sha_json(rows))
                fin = store.finalization()
                store.update_finalization(
                    status="evaluated",
                    metrics_json=json.dumps(metrics, sort_keys=True),
                    dev_prediction_sha256=dev_sha,
                    holdout_evaluations_completed=fin["holdout_evaluations_completed"] + 1,
                )
                store.log_finalization("holdout_evaluated", {"rows": holdout["n_rows"]})
                _event(  # the metrics themselves are deliberately not in the event log
                    store,
                    "holdout_evaluated",
                    "sealed holdout evaluated once; metrics stored in the finalization record",
                )
        elif fin["dev_prediction_sha256"] != dev_sha:
            raise RunError("the refit pipeline differs from the evaluated one; refusing export")
        _hook(faults, "after_evaluation")

        stage = "export"
        fin = store.finalization()
        files = _bundle_files(store, sealed, rc, selection, fin["metrics"], pipe, spec, fit_seconds)
        tmp, manifest = art.stage_bundle(directory, files, store.load_state().run_id)
        check = _roundtrip_check(tmp / art.MODEL_FILE, pipe, ref_X, ref_pred, ref_proba)
        if not check["identical_labels"] or check["max_abs_probability_diff"] > 1e-12:
            raise RunError(f"reloaded model predictions differ: {check}")
        _hook(faults, "before_publish")
        final = directory / art.ARTIFACT_DIR
        if final.exists():  # a crash after the rename but before the database update
            prior = art.verify_bundle(directory, None)
            prior_manifest = prior.get("manifest") or {}
            same_model = (prior_manifest.get("files", {}).get(art.MODEL_FILE) or {}).get(
                "sha256"
            ) == manifest["files"][art.MODEL_FILE]["sha256"]
            if prior["ok"] and same_model:
                import shutil

                shutil.rmtree(tmp)
                manifest = prior_manifest
                store.log_finalization("adopted_existing_bundle", {})
            else:
                aside = directory / f"artifacts.invalid-{int(time.time())}"
                final.rename(aside)
                store.log_finalization("invalid_bundle_moved_aside", {"to": aside.name})
                art.publish_bundle(directory, tmp)
        else:
            art.publish_bundle(directory, tmp)
        with store.tx():
            store.update_finalization(
                status="finalized",
                manifest_json=json.dumps(manifest, sort_keys=True),
                manifest_sha256=art.manifest_sha(manifest),
                model_sha256=manifest["files"][art.MODEL_FILE]["sha256"],
                finished_utc=utc_now(),
                owner_token=None,
            )
            store.log_finalization("finalized", {"manifest_sha256": art.manifest_sha(manifest)})
            _event(
                store,
                "finalized",
                f"finalized: {selection['selected_trial_id']} exported "
                f"(manifest {art.manifest_sha(manifest)[:12]})",
            )
        return _result(store, directory, stored=False) | {"roundtrip": check}
    except Exception as exc:
        reason = exc.args[0] if exc.args else type(exc).__name__
        if isinstance(exc, NoEligibleTrial):
            reason = f"no valid model: {reason}"
        with store.tx():
            store.update_finalization(
                status="failed", failed_stage=stage, error=str(reason)[:500], owner_token=None
            )
            store.log_finalization("failed", {"stage": stage, "error": str(reason)[:500]})
            _event(store, "finalization_failed", f"finalization failed at {stage}: {reason}"[:300])
        raise RunError(f"finalization failed at {stage}: {reason}") from exc


def _lock(store: RunStore, rc: AppConfig, sealed: _Sealed, versions: dict) -> dict:
    """Persist the development-CV selection and its hash (idempotent). Never reads the
    holdout; a persisted selection is returned unchanged."""
    fin = store.finalization()
    if fin["selection"] is not None:
        return fin["selection"]
    selection = select_model(
        store.trials(include_stale=True),
        sealed.compat(rc, versions),
        tolerance=rc.selection.tolerance,
        agent_recommendation=agent_recommendation(store),
    )
    sha = _sha_json(selection)
    with store.tx():
        store.update_finalization(
            status="selection_locked",
            selection_json=json.dumps(selection, sort_keys=True),
            selection_sha256=sha,
            selection_locked_utc=utc_now(),
        )
        store.log_finalization(
            "selection_locked", {"trial_id": selection["selected_trial_id"], "sha": sha}
        )
        _event(
            store,
            "selection_locked",
            f"selection locked: {selection['selected_trial_id']} (development CV only, "
            f"{selection['rule_version']})",
            {"trial_id": selection["selected_trial_id"], "selection_sha256": sha},
        )
    return selection


def lock_selection(config: AppConfig, run_id: str) -> dict:
    """Lock the CV selection of a terminal run *without* touching the holdout (benchmark
    stage 1: every selection of a benchmark is locked before any holdout is scored).

    Returns ``{"status": "selection_locked", "selection": ..., "selection_sha256": ...}``,
    or the stored record if already locked. With no eligible trial the finalization is
    recorded as failed at stage ``selection`` and RunError is raised. A later
    ``finalize_run(confirm=True)`` continues from the lock without ``--recover``."""
    store = open_store(config, run_id)
    fin = store.finalization()
    if fin is not None and fin["selection"] is not None:
        return {
            "status": fin["status"],
            "selection": fin["selection"],
            "selection_sha256": fin["selection_sha256"],
        }
    state = store.load_state()
    if RunStatus(state.status) not in TERMINAL:
        raise RunError(f"run {run_id} is {state.status}; lock a selection only after it stopped")
    lock = _lock_for(store.path)
    if not lock.acquire(blocking=False):
        raise RunError(f"finalization of {run_id} is already in progress in this process")
    try:
        _claim(store, recover=fin is not None)
        try:
            rc = _run_config(config, store)
            selection = _lock(store, rc, _Sealed(store, rc), _check_versions(store))
        except Exception as exc:
            reason = exc.args[0] if exc.args else type(exc).__name__
            if isinstance(exc, NoEligibleTrial):
                reason = f"no valid model: {reason}"
            with store.tx():
                store.update_finalization(
                    status="failed",
                    failed_stage="selection",
                    error=str(reason)[:500],
                    owner_token=None,
                )
                store.log_finalization("failed", {"stage": "selection", "error": str(reason)})
            raise RunError(f"selection lock failed: {reason}") from exc
        with store.tx():
            store.update_finalization(owner_token=None)
            store.log_finalization("locked_for_batch", {"selection_sha256": _sha_json(selection)})
        fin = store.finalization()
        return {
            "status": fin["status"],
            "selection": fin["selection"],
            "selection_sha256": fin["selection_sha256"],
        }
    finally:
        lock.release()


def _roundtrip_check(path: Path, pipe, X, pred, proba) -> dict:
    import joblib

    loaded = joblib.load(path)
    pred2 = np.asarray(loaded.predict(X))
    proba2 = np.asarray(loaded.predict_proba(X))
    return {
        "rows": len(X),
        "identical_labels": bool(np.array_equal(pred, pred2)),
        "max_abs_probability_diff": float(np.max(np.abs(proba - proba2))) if len(X) else 0.0,
    }


def _metrics_record(selection: dict, holdout: dict, sealed: _Sealed) -> dict:
    sel = selection["selected"]
    cv = {
        "mean_macro_f1": sel["mean_macro_f1"],
        "std_macro_f1": sel["std_macro_f1"],
        "fold_macro_f1": sel["fold_macro_f1"],
        "mean_accuracy": sel["mean_accuracy"],
        "n_folds": len(sel["fold_macro_f1"]),
        "development_rows": len(sealed.dev.y),
        "class_counts": {
            sealed.dev.class_names[0]: int((sealed.dev.y == 0).sum()),
            sealed.dev.class_names[1]: int((sealed.dev.y == 1).sum()),
        },
    }
    return {
        "selected_trial_id": selection["selected_trial_id"],
        "development_cv": cv,
        "holdout": holdout,
        "holdout_minus_cv_macro_f1": round(holdout["macro_f1"] - cv["mean_macro_f1"], 6),
        "holdout_minus_cv_accuracy": round(holdout["accuracy"] - (cv["mean_accuracy"] or 0), 6)
        if cv["mean_accuracy"] is not None
        else None,
        "baseline_comparison_cv": selection["baseline_comparison"],
        "notes": [
            "Development CV and holdout are reported separately; the holdout was scored once, "
            "after the selection was locked, and was not used for any choice.",
            "A difference between CV and holdout scores of a few hundredths is expected from "
            "sampling noise on small data and is not evidence of a problem by itself.",
            "No statistical significance is claimed for differences between models.",
        ],
    }


def _bundle_files(store, sealed, rc, selection, metrics, pipe, spec, fit_seconds) -> dict:
    import joblib

    from experimentlab.finalization.report import (
        build_final_report,
        environment_record,
        experiment_rows,
        experiments_csv,
        input_schema,
        results_record,
    )

    buf = io.BytesIO()
    joblib.dump(pipe, buf, compress=3)
    schema = input_schema(sealed, pipe)
    state = store.load_state()
    meta = {
        "format": "experimentlab-model-v1",
        "run_id": state.run_id,
        "selected_trial_id": selection["selected_trial_id"],
        "model_family": spec.family,
        "hyperparameters": {k: v for k, v in spec.model_dump(mode="json").items() if k != "name"},
        "spec_id": spec.spec_id,
        "pipeline_steps": [name for name, _ in pipe.steps],
        "features_used": [f["name"] for f in schema["required_features"]],
        "class_labels": schema["class_labels"],
        "positive_label": schema["positive_label"],
        "label_encoding": {schema["class_labels"][0]: 0, schema["class_labels"][1]: 1},
        "training_rows": len(sealed.dev.y),
        "training_data": "all development rows (holdout excluded)",
        "dataset_fingerprint": sealed.dataset_fp,
        "split_id": sealed.dev.split_id,
        "feature_plan_id": sealed.plan.plan_id,
        "task_spec_version": sealed.spec_version,
        "task_spec_sha256": sealed.spec_sha,
        "seed": rc.seed,
        "training_config": {
            "n_jobs": rc.training.n_jobs,
            "max_categories": rc.data.max_categories,
            "holdout_fraction": rc.training.holdout_fraction,
            "cv_folds": rc.budget.cv_folds,
        },
        "fit_seconds": fit_seconds,
        "trained_utc": utc_now(),
        "versions": json.loads(store.run_row()["versions_json"]),
        "serialization": {
            "format": "joblib (pickle-based)",
            "load_only_with": "experimentlab predict / the dashboard, which verify hashes first",
            "compatibility": "requires the same experimentlab, scikit-learn, numpy and pandas "
            "versions (see environment.json); never load bundles from untrusted sources",
        },
    }
    rows = experiment_rows(store, selection)
    files = {
        art.MODEL_FILE: buf.getvalue(),
        "input_schema.json": art.json_bytes(schema),
        "model_metadata.json": art.json_bytes(meta),
        "selection.json": art.json_bytes(selection),
        "metrics.json": art.json_bytes(metrics),
        "experiments.csv": experiments_csv(rows),
        "environment.json": art.json_bytes(environment_record(store)),
    }
    files["results.json"] = art.json_bytes(
        results_record(store, selection, metrics, schema, meta, rows)
    )
    files["report.md"] = build_final_report(
        store, selection, metrics, schema, meta, rows, sorted([*files, "report.md"])
    ).encode("utf-8")
    return files
