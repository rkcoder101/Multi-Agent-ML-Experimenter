"""Helpers for orchestration tests: task files, a fast fake trainer, injectable policies."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from experimentlab.contracts import FoldResult, TaskSpec, TrialResult
from experimentlab.orchestration.contracts import ROLES, AgentDecision, AgentObservation
from experimentlab.orchestration.policies import scripted_policies
from experimentlab.orchestration.service import open_store, start_run
from experimentlab.training.cv import trial_key


def write_task(tmp_path: Path, spec: TaskSpec, name: str = "task.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(spec.model_dump(mode="json")), encoding="utf-8")
    return path


def default_scores(spec) -> list[float]:
    """Deterministic fold scores by spec: logistic baseline 0.70, first forest improves,
    everything else is slightly worse, so scripted runs stop after a short, known route."""
    if spec.family == "majority":
        return [0.40, 0.40, 0.40]
    if spec.family == "logistic_regression":
        return (
            [0.70, 0.71, 0.72]
            if spec.alpha == 1.0 and spec.class_weight is None
            else [
                0.69,
                0.70,
                0.71,
            ]
        )
    if spec.max_depth == 8 and spec.min_samples_leaf == 5 and spec.n_estimators == 200:
        return [0.75, 0.76, 0.77] if spec.class_weight else [0.73, 0.74, 0.75]
    return [0.74, 0.75, 0.76]


class FakeTrainer:
    """Same signature as cross_validate_spec; records every call; no sklearn work."""

    def __init__(self, scores: Callable[[object], list[float] | None] = default_scores):
        self.scores = scores
        self.calls: list[str] = []

    def __call__(
        self,
        spec,
        dev,
        plan,
        *,
        dataset_fingerprint,
        seed,
        n_jobs,
        max_categories,
        max_encoded_width,
        versions,
    ) -> TrialResult:
        self.calls.append(spec.spec_id)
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
        folds_scores = self.scores(spec)
        if folds_scores is None:
            return TrialResult(
                **base, status="failed", failure_reason="RuntimeError: injected", failed_fold=0
            )
        folds = tuple(
            FoldResult(
                fold=i,
                n_train=100,
                n_val=50,
                macro_f1=s,
                accuracy=s,
                precision={"0": s, "1": s},
                recall={"0": s, "1": s},
                encoded_width=5,
                fit_seconds=0.0,
                predict_seconds=0.0,
            )
            for i, s in enumerate(folds_scores)
        )
        import numpy as np

        arr = np.array(folds_scores)
        return TrialResult(
            **base,
            status="completed",
            folds=folds,
            mean_macro_f1=round(float(arr.mean()), 6),
            std_macro_f1=round(float(arr.std(ddof=1)), 6),
            mean_accuracy=round(float(arr.mean()), 6),
        )


class Forced:
    """Wraps a policy: the first decisions come from ``script`` (callables taking the
    observation, or ready decisions), then the wrapped policy takes over."""

    def __init__(self, inner, script):
        self.inner = inner
        self.script = list(script)
        self.name = f"forced/{getattr(inner, 'name', '?')}"
        self.seen: list[AgentObservation] = []

    def decide(self, obs: AgentObservation) -> AgentDecision:
        self.seen.append(obs)
        if self.script:
            item = self.script.pop(0)
            return item(obs) if callable(item) else item
        return self.inner.decide(obs)


class Recording:
    """Wraps a policy and keeps every observation it was shown."""

    def __init__(self, inner):
        self.inner = inner
        self.name = getattr(inner, "name", "?")
        self.seen: list[AgentObservation] = []

    def decide(self, obs):
        self.seen.append(obs)
        return self.inner.decide(obs)


def policies(**overrides):
    out = scripted_policies()
    out.update(overrides)
    assert set(out) == set(ROLES)
    return out


def run(tmp_path, config, csv: Path, spec: TaskSpec, run_id="r1", **kw):
    task = write_task(tmp_path, spec, f"{run_id}.task.json")
    kw.setdefault("trainer", FakeTrainer())
    _, state = start_run(csv, task, config, run_id=run_id, **kw)
    return state, open_store(config, run_id)


def tool(name, args=None, summary="test", evidence=()):
    return AgentDecision(
        kind="tool",
        tool_call={"tool": name, "arguments": args or {}},
        summary=summary,
        evidence=evidence,
    )


def msg(recipient, mtype, payload, summary="test", evidence=()):
    return AgentDecision(
        kind="message",
        recipient=recipient,
        message_type=mtype,
        payload=payload,
        summary=summary,
        evidence=evidence,
    )


def rejections(store) -> list[str]:
    return [e["summary"] for e in store.events(("decision_rejected",))]
