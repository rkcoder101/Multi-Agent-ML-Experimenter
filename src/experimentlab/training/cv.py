"""Deterministic cross-validation of one ExperimentSpec on the frozen development folds.

This is the function Phase 3 will expose to agents as a validated ``train`` tool: input is
a typed spec, output is a typed TrialResult, and failures are returned, never raised.
Parallelism: folds run sequentially; only the random forest uses ``n_jobs`` (1-2), and
BLAS/OpenMP pools are pinned to 1 thread, so there is no nested parallelism.
"""

from __future__ import annotations

import time
import warnings

from threadpoolctl import threadpool_limits

from experimentlab.contracts import FeaturePlan, FoldResult, TrialResult
from experimentlab.data.splits import DevelopmentSet
from experimentlab.hashing import stable_id
from experimentlab.training.metrics import fold_metrics, summarize
from experimentlab.training.pipeline import build_pipeline


class EncodedWidthExceeded(RuntimeError):
    pass


def trial_key(spec_id, dataset_fp, split_id, plan_id, seed, versions) -> str:
    return stable_id(
        {
            "spec": spec_id,
            "dataset": dataset_fp,
            "split": split_id,
            "features": plan_id,
            "seed": seed,
            "versions": versions,
        }
    )


def cross_validate_spec(
    spec,
    dev: DevelopmentSet,
    plan: FeaturePlan,
    *,
    dataset_fingerprint: str,
    seed: int,
    n_jobs: int,
    max_categories: int,
    max_encoded_width: int,
    versions: dict[str, str],
) -> TrialResult:
    base = dict(
        trial_key=trial_key(
            spec.spec_id, dataset_fingerprint, dev.split_id, plan.plan_id, seed, versions
        ),
        spec_id=spec.spec_id,
        spec=spec,
        dataset_fingerprint=dataset_fingerprint,
        split_id=dev.split_id,
        feature_plan_id=plan.plan_id,
        seed=seed,
    )
    folds: list[FoldResult] = []
    caught: list[str] = []
    wlist: list[warnings.WarningMessage] = []
    fold_no = 0
    try:
        with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            for fold_no, (tr, va) in enumerate(dev.folds):
                pipe = build_pipeline(spec, plan, seed, n_jobs, max_categories)
                t0 = time.perf_counter()
                pipe.fit(dev.X.iloc[tr], dev.y[tr])
                t1 = time.perf_counter()
                pred = pipe.predict(dev.X.iloc[va])
                t2 = time.perf_counter()
                width = len(pipe.named_steps["prep"].get_feature_names_out())
                if width > max_encoded_width:
                    raise EncodedWidthExceeded(f"encoded width {width} > {max_encoded_width}")
                m = fold_metrics(dev.y[va], pred, dev.class_names)
                folds.append(
                    FoldResult(
                        fold=fold_no,
                        n_train=len(tr),
                        n_val=len(va),
                        encoded_width=width,
                        excluded_features=pipe.named_steps["drop_uninformative"].dropped_,
                        fit_seconds=round(t1 - t0, 4),
                        predict_seconds=round(t2 - t1, 4),
                        **m,
                    )
                )
            caught = sorted({f"{w.category.__name__}: {str(w.message)[:160]}" for w in wlist})
    except Exception as exc:  # recorded, never swallowed silently
        caught = sorted({f"{w.category.__name__}: {str(w.message)[:160]}" for w in wlist})
        return TrialResult(
            **base,
            status="failed",
            folds=tuple(folds),
            failure_reason=f"{type(exc).__name__}: {str(exc)[:300]}",
            failed_fold=fold_no,
            warnings=tuple(caught),
        )

    mean_f1, std_f1 = summarize([f.macro_f1 for f in folds])
    mean_acc, _ = summarize([f.accuracy for f in folds])
    return TrialResult(
        **base,
        status="completed",
        folds=tuple(folds),
        mean_macro_f1=round(mean_f1, 6),
        std_macro_f1=round(std_f1, 6),
        mean_accuracy=round(mean_acc, 6),
        total_fit_seconds=round(sum(f.fit_seconds for f in folds), 4),
        total_predict_seconds=round(sum(f.predict_seconds for f in folds), 4),
        warnings=tuple(caught),
    )
