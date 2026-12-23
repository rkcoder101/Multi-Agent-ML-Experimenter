"""Phase 5A finalization: sealed until confirmed, CV-only selection locked before the
holdout, development-only refit, one persisted holdout evaluation, idempotency, concurrency
protection, crash recovery from every stage and no experimentation afterwards."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from experimentlab.finalization import artifacts as art
from experimentlab.finalization import service as fsvc
from experimentlab.finalization.service import (
    SimulatedFinalizationCrash,
    finalize_run,
    recommend,
)
from experimentlab.finalize import FinalizationService, HoldoutSealedError, SelectionLock
from experimentlab.orchestration.service import RunError, open_store, resume_run, run_dir
from experimentlab.procs import token_for
from final_support import RUN_ID, build_base_run, clone


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    root = tmp_path_factory.mktemp("base")
    build_base_run(root)
    return root


@pytest.fixture
def cfg(base, tmp_path):
    return clone(base, tmp_path / "copy")


def _store(cfg):
    return open_store(cfg, RUN_ID)


def _events_text(store) -> str:
    return json.dumps([[e["summary"], e["payload"]] for e in store.events()], default=str)


# ----------------------------------------------------------------------------- before


def test_holdout_stays_sealed_until_an_explicit_confirmation(cfg):
    rec = recommend(cfg, RUN_ID)  # a preview: no lock, no holdout
    assert rec["locked"] is False and rec["holdout_used"] is False
    store = _store(cfg)
    assert store.finalization() is None
    with pytest.raises(RunError, match="confirm explicitly"):
        finalize_run(cfg, RUN_ID)
    assert store.finalization() is None  # nothing created, nothing scored
    assert not (run_dir(cfg, RUN_ID) / art.ARTIFACT_DIR).exists()


def test_a_running_run_cannot_be_finalized(tmp_path, fixture_csv, config):
    from experimentlab.orchestration.service import start_run
    from orch_support import write_task

    csv, spec = fixture_csv
    _, state = start_run(csv, write_task(tmp_path, spec), config, run_id="mid", max_steps=2)
    assert state.status not in ("COMPLETED", "CANCELLED", "FAILED")
    with pytest.raises(RunError, match="finalize only after it has stopped"):
        finalize_run(config, "mid", confirm=True)


def test_vault_refuses_evaluation_without_a_persisted_lock():
    vault = FinalizationService(np.zeros((3, 1)), np.array([0, 1, 0]), "s")
    with pytest.raises(HoldoutSealedError):
        vault.evaluate_locked(object(), SelectionLock("T1", "a", "b"), ("n", "p"))
    with pytest.raises(HoldoutSealedError):
        vault.score()
    assert vault.scores_computed == 0 and vault.denied_requests == 2


# ----------------------------------------------------------------------------- finalize


def test_finalize_locks_cv_selection_before_scoring_and_is_idempotent(cfg, monkeypatch):
    preview = recommend(cfg, RUN_ID)  # (calls select_model too; taken before the spies)
    calls = []
    real_select, real_eval = fsvc.select_model, FinalizationService.evaluate_locked
    monkeypatch.setattr(
        fsvc, "select_model", lambda *a, **k: calls.append("select") or real_select(*a, **k)
    )

    def eval_spy(self, *a, **k):
        calls.append("evaluate")
        return real_eval(self, *a, **k)

    monkeypatch.setattr(FinalizationService, "evaluate_locked", eval_spy)
    first = finalize_run(cfg, RUN_ID, confirm=True)
    assert calls == ["select", "evaluate"]  # selection strictly before the holdout
    assert first["status"] == "finalized" and first["stored_result"] is False
    assert first["selection"]["selected_trial_id"] == preview["selected_trial_id"]
    assert first["fits"] == 1
    assert first["holdout_evaluations_started"] == first["holdout_evaluations_completed"] == 1
    assert first["integrity"]["ok"], first["integrity"]

    store = _store(cfg)
    kinds = [e["kind"] for e in store.events()]
    assert kinds.index("selection_locked") < kinds.index("holdout_evaluation_started")

    second = finalize_run(cfg, RUN_ID, confirm=True)  # no refit, no rescoring
    third = finalize_run(cfg, RUN_ID)  # a stored result needs no confirmation
    assert calls == ["select", "evaluate"]
    for again in (second, third):
        assert again["stored_result"] is True
        assert again["metrics"] == first["metrics"]
        assert again["fits"] == 1 and again["holdout_evaluations_started"] == 1


def test_refit_uses_all_development_rows_and_no_holdout_row(cfg, monkeypatch):
    seen = {}
    real = fsvc.build_pipeline

    def spy(*a, **k):
        pipe = real(*a, **k)
        fit = pipe.fit

        def recording_fit(X, y):
            seen["rows"] = set(X.index)
            del pipe.__dict__["fit"]  # restore the class method so the model pickles
            return fit(X, y)

        pipe.fit = recording_fit
        return pipe

    monkeypatch.setattr(fsvc, "build_pipeline", spy)
    finalize_run(cfg, RUN_ID, confirm=True)
    store = _store(cfg)
    sealed = fsvc._Sealed(store, fsvc._run_config(cfg, store))
    assert seen["rows"] == set(sealed.dev.X.index)
    assert not seen["rows"] & set(sealed.vault.holdout_row_numbers)
    m = store.finalization()["metrics"]
    assert m["holdout"]["n_rows"] == sealed.vault.holdout_size
    assert m["development_cv"]["development_rows"] == len(sealed.dev.y)


def test_holdout_metrics_never_reach_the_event_log_or_agents(cfg):
    result = finalize_run(cfg, RUN_ID, confirm=True)
    h = result["metrics"]["holdout"]
    text = _events_text(_store(cfg))
    for key in ("macro_f1", "accuracy", "balanced_accuracy", "roc_auc"):
        assert repr(h[key]) not in text and f"{h[key]:.4f}" not in text, key
    # the run is terminal and has a finalization record: no agent can act again
    with pytest.raises(RunError, match="no further experiments"):
        resume_run(cfg, RUN_ID)


def test_holdout_result_cannot_change_the_locked_selection(cfg, monkeypatch):
    """Mutation guard: even an absurd holdout result leaves the selection untouched."""
    preview = recommend(cfg, RUN_ID)
    real_eval = FinalizationService.evaluate_locked

    def skewed(self, *a, **k):
        out = real_eval(self, *a, **k)
        return out | {"macro_f1": 0.0, "accuracy": 0.0}

    monkeypatch.setattr(FinalizationService, "evaluate_locked", skewed)
    result = finalize_run(cfg, RUN_ID, confirm=True)
    sel = result["selection"]
    preview.pop("selected_utc"), preview.pop("locked")
    assert {k: v for k, v in sel.items() if k != "selected_utc"} == preview


# ----------------------------------------------------------------------------- concurrency


def test_second_finalizer_in_the_same_process_is_refused(cfg):
    lock = fsvc._lock_for(_store(cfg).path)
    with lock, pytest.raises(RunError, match="already in progress in this process"):
        finalize_run(cfg, RUN_ID, confirm=True)


def test_live_owner_in_another_process_blocks_finalization_even_with_recover(cfg):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        store = _store(cfg)
        with store.tx():
            store.create_finalization(token_for(proc.pid))
        with pytest.raises(RunError, match="in progress in another process"):
            finalize_run(cfg, RUN_ID, confirm=True, recover=True)
    finally:
        proc.kill()
        proc.wait()
    # the owner is gone: explicit recovery may now take over
    result = finalize_run(cfg, RUN_ID, confirm=True, recover=True)
    assert result["status"] == "finalized"


# ----------------------------------------------------------------------------- recovery


@pytest.mark.parametrize(
    "fault, status_after_crash, started, completed",
    [
        ("after_selection_locked", "selection_locked", 1, 1),
        ("during_holdout_evaluation", "selection_locked", 2, 1),
        ("after_evaluation", "evaluated", 1, 1),
        ("before_publish", "evaluated", 1, 1),
    ],
)
def test_recovery_from_each_interrupted_stage(cfg, fault, status_after_crash, started, completed):
    with pytest.raises(SimulatedFinalizationCrash):
        finalize_run(cfg, RUN_ID, confirm=True, faults={fault: True})
    store = _store(cfg)
    fin = store.finalization()
    assert fin["status"] == status_after_crash
    sha = fin["selection_sha256"]
    assert not (run_dir(cfg, RUN_ID) / art.ARTIFACT_DIR).exists()  # nothing half-published
    with pytest.raises(RunError, match="--recover"):  # nothing repeats silently
        finalize_run(cfg, RUN_ID, confirm=True)
    result = finalize_run(cfg, RUN_ID, confirm=True, recover=True)
    assert result["status"] == "finalized" and result["integrity"]["ok"]
    assert result["attempts"] == 2
    assert store.finalization()["selection_sha256"] == sha  # the locked selection is reused
    assert result["holdout_evaluations_started"] == started
    assert result["holdout_evaluations_completed"] == completed
    assert not list(run_dir(cfg, RUN_ID).glob(".artifacts.tmp-*"))
    if fault == "during_holdout_evaluation":
        log = [e for e in store.finalization_log() if e["step"] == "holdout_evaluation_started"]
        assert [e["detail"]["repeat_after_interruption"] for e in log] == [False, True]


def test_crash_after_publish_adopts_the_identical_bundle(cfg, monkeypatch):
    real = art.publish_bundle

    def publish_then_die(run_dir_, tmp):
        real(run_dir_, tmp)
        raise SimulatedFinalizationCrash("after publish, before the database update")

    monkeypatch.setattr(art, "publish_bundle", publish_then_die)
    with pytest.raises(SimulatedFinalizationCrash):
        finalize_run(cfg, RUN_ID, confirm=True)
    monkeypatch.setattr(art, "publish_bundle", real)
    result = finalize_run(cfg, RUN_ID, confirm=True, recover=True)
    assert result["status"] == "finalized" and result["integrity"]["ok"]
    kinds = [e["step"] for e in _store(cfg).finalization_log()]
    assert "adopted_existing_bundle" in kinds


def test_failure_is_recorded_with_its_stage_and_changed_data_is_refused(cfg):
    store = _store(cfg)
    data = store.run_row()["data_path"]
    with open(data, "a", encoding="utf-8") as fh:
        fh.write("C99999,40,10,1,50.0,basic,east,card,0\n")
    with pytest.raises(RunError, match="input CSV changed"):
        finalize_run(cfg, RUN_ID, confirm=True)
    fin = store.finalization()
    assert fin["status"] == "failed" and fin["failed_stage"] == "prepare"
    assert fin["holdout_evaluations_started"] == 0
    assert not (run_dir(cfg, RUN_ID) / art.ARTIFACT_DIR).exists()


def test_partial_temporary_bundles_are_removed(cfg):
    stray = run_dir(cfg, RUN_ID) / ".artifacts.tmp-deadbeef"
    stray.mkdir()
    (stray / "model.joblib").write_bytes(b"partial")
    finalize_run(cfg, RUN_ID, confirm=True)
    assert not stray.exists()
    log = _store(cfg).finalization_log()
    assert any(e["step"] == "partial_bundles_removed" for e in log)


def test_owner_token_is_cleared_after_success(cfg):
    finalize_run(cfg, RUN_ID, confirm=True)
    assert _store(cfg).finalization()["owner_token"] is None
