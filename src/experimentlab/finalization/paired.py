"""Paired holdout comparison of two *finalized* runs on the same data and split (Phase 6).

Used by the benchmark analysis after batch finalization: every selection of the benchmark
was locked before any holdout was scored, so this comparison cannot influence a choice.
The holdout labels stay inside the vault (``FinalizationService.paired_difference``); this
module only checks that the two runs are comparable and passes their stored predictions.
"""

from __future__ import annotations

from experimentlab.config import AppConfig
from experimentlab.finalization.service import _check_versions, _run_config, _Sealed
from experimentlab.orchestration.service import RunError, open_store


def _finalized(config: AppConfig, run_id: str):
    store = open_store(config, run_id)
    fin = store.finalization()
    if fin is None or fin["status"] != "finalized":
        raise RunError(f"run {run_id} is not finalized")
    preds = store.holdout_predictions()
    if preds is None:
        raise RunError(f"run {run_id} has no stored holdout predictions")
    return store, preds


def paired_holdout_comparison(
    config_a: AppConfig,
    run_a: str,
    config_b: AppConfig,
    run_b: str,
    *,
    resamples: int = 2000,
    seed: int = 20261219,
) -> dict:
    """Macro-F1 difference (a minus b) on the shared holdout, with a paired bootstrap."""
    store_a, pa = _finalized(config_a, run_a)
    store_b, pb = _finalized(config_b, run_b)
    ra, rb = store_a.run_row(), store_b.run_row()
    if ra["dataset_sha256"] != rb["dataset_sha256"]:
        raise RunError("the runs use different datasets; not a paired comparison")
    if pa["split_id"] != pb["split_id"]:
        raise RunError("the runs use different splits; not a paired comparison")
    if pa["predictions"]["rows"] != pb["predictions"]["rows"]:
        raise RunError("holdout row order differs between the runs")
    rc = _run_config(config_a, store_a)
    _check_versions(store_a)
    sealed = _Sealed(store_a, rc)
    if sealed.dev.split_id != pa["split_id"]:
        raise RunError("the rebuilt split differs from the stored predictions' split")
    out = sealed.vault.paired_difference(
        pa["predictions"]["rows"],
        pa["predictions"]["predicted"],
        pb["predictions"]["predicted"],
        resamples=resamples,
        seed=seed,
    )
    return out | {"run_a": run_a, "run_b": run_b, "split_id": pa["split_id"]}
