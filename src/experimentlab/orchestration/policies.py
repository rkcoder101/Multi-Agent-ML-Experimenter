"""Decision policies. ``Policy`` is the single interface the engine depends on.

Implemented: deterministic scripted policies (one per role) — explicit rules over the
observation (measured scores, fold variability, reviewer feedback, budgets). These are NOT
LLM reasoning and are never reported as LLM evaluations. Phase 4 adds a local-LLM policy
behind the same ``decide(observation) -> AgentDecision`` interface; the engine, tools,
views and validation stay unchanged.

Every rule reads the observation; none keys on dataset names or known scores.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import TypeAdapter

from experimentlab.contracts import (
    ExperimentSpec,
    LogisticSpec,
    MajoritySpec,
    RandomForestSpec,
)
from experimentlab.orchestration.contracts import AgentDecision, AgentObservation, ToolCall

POLICY_VERSION = "scripted-v1"


class Policy(Protocol):
    name: str

    def decide(self, observation: AgentObservation) -> AgentDecision: ...


@dataclass(frozen=True)
class Thresholds:
    """Shared, documented constants for the scripted rules."""

    min_delta: float = 0.005  # an improvement smaller than this does not count
    var_threshold: float = 0.03  # fold sd above this is "high variance"
    patience: int = 2  # consecutive non-improving candidates before a stop review
    max_revisions: int = 2  # revision requests per proposal lineage before escalation
    imbalance_share: float = 0.4  # minority share below this prefers class weighting
    # The decision reserve is not a threshold here: the engine computes it per workflow
    # stage (budget_rules.py) and shows it in the observation's budget.

    @classmethod
    def from_config(cls, cfg) -> Thresholds:
        """Build from ``AppConfig.scripted_policy`` (validated TOML ``[scripted_policy]``)."""
        return cls(**cfg.model_dump())


def _message(recipient, mtype, payload, summary, evidence=(), memory=None) -> AgentDecision:
    return AgentDecision(
        kind="message",
        recipient=recipient,
        message_type=mtype,
        payload=payload,
        summary=summary[:300],
        evidence=tuple(dict.fromkeys(e for e in evidence if e)),
        memory_update=memory or {},
    )


def _tool(name, args, summary, evidence=(), memory=None) -> AgentDecision:
    return AgentDecision(
        kind="tool",
        tool_call=ToolCall(tool=name, arguments=args),
        summary=summary[:300],
        evidence=tuple(dict.fromkeys(e for e in evidence if e)),
        memory_update=memory or {},
    )


def _completed(trials: list[dict]) -> list[dict]:
    return [t for t in trials if t["status"] == "completed"]


def _logistic_baseline(trials: list[dict]) -> dict | None:
    return next(
        (
            t
            for t in _completed(trials)
            if t["is_baseline"] and t["family"] == "logistic_regression"
        ),
        None,
    )


def _best(trials: list[dict], candidates_only: bool = False) -> dict | None:
    pool = [
        t
        for t in _completed(trials)
        if t["family"] != "majority" and not (candidates_only and t["is_baseline"])
    ]
    return max(pool, key=lambda t: (t["mean_macro_f1"], -int(t["trial_id"][1:])), default=None)


BUDGET_STOPS = (
    "candidate_budget_exhausted",
    "decision_budget_exhausted",
    "insufficient_decision_budget",
)


def _decision_stop(b) -> str:
    """The true decision-budget reason now (budget_rules.budget_stop_problem)."""
    return (
        "decision_budget_exhausted"
        if b["decisions_remaining"] <= 0
        else "insufficient_decision_budget"
    )


def no_improvement_streak(trials: list[dict], min_delta: float) -> int:
    """Consecutive most-recent candidates (completed or failed) that did not beat the best
    earlier result by ``min_delta``. Interrupted attempts (crashes) are not evidence about
    the model, so they are ignored here even though they consumed budget."""
    best = max((t["mean_macro_f1"] for t in _completed(trials) if t["is_baseline"]), default=0.0)
    streak = 0
    results = (t for t in trials if not t["is_baseline"] and t["status"] in ("completed", "failed"))
    for t in sorted(results, key=lambda t: t["trial_id"]):
        score = t["mean_macro_f1"] if t["status"] == "completed" else None
        if score is not None and score > best + min_delta:
            best, streak = score, 0
        else:
            streak += 1
            if score is not None:
                best = max(best, score)
    return streak


# ============================================================================ supervisor


class ScriptedSupervisor:
    name = f"{POLICY_VERSION}/supervisor"

    def __init__(self, th: Thresholds = Thresholds()):
        self.th = th

    def decide(self, obs: AgentObservation) -> AgentDecision:
        v, b, mem = obs.view, obs.budget, obs.memory
        last = obs.inbox[-1] if obs.inbox else None
        kind = last.message_type if last else None
        trials = v["trials"]

        if not v["audit_clear"]:
            return _message(
                "auditor",
                "delegate_task",
                {"task": "audit"},
                f"Audit required for task spec v{v['task_spec_version']} before any design.",
            )

        if kind == "review_result":
            p = last.payload
            if p["verdict"] in ("recommend_stop", "improvement_not_supported"):
                # A budget that forced the stop check is the binding cause; otherwise the
                # reviewer's verdict decided. Either way the verdict is in the summary.
                trigger = mem.get("stop_trigger")
                reason = trigger if trigger in BUDGET_STOPS else "reviewer_recommended_stop"
                if reason in ("decision_budget_exhausted", "insufficient_decision_budget"):
                    reason = _decision_stop(b)  # re-derived: the count moved since the trigger
                return _message(
                    "engine",
                    "completion",
                    {"reason": reason, "best_trial": p.get("best_trial")},
                    f"Stop ({reason}); reviewer verdict '{p['verdict']}': {p['reasons'][0]}",
                    evidence=(last.message_id, p.get("best_trial")),
                )
            if p.get("requested_change") and self._can_continue(b) and not mem.get("overruled"):
                return self._delegate_design(
                    b,
                    p["requested_change"],
                    f"Reviewer flagged '{p['verdict']}' and asked for '{p['requested_change']}'"
                    "; budget allows one more cycle, so the request takes precedence over my "
                    "own stop signal.",
                    evidence=(last.message_id,),
                    memory={"overruled": True},
                )
            return self._stop(
                b, trials, f"reviewer verdict '{p['verdict']}' but no budget", v.get("last_review")
            )

        if kind == "rejection":
            if b["escalations"] >= 2 or not self._can_continue(b):
                return _message(
                    "engine",
                    "completion",
                    {"reason": "unresolved_disagreement"},
                    f"Reviewer escalated {b['escalations']} lineage(s); stopping instead of "
                    "looping on rejected proposals.",
                    evidence=(last.message_id,),
                )
            return self._delegate_design(
                b,
                "different_family",
                "Reviewer rejected a lineage after repeated revisions; redirecting the designer "
                "to a different model family.",
                evidence=(last.message_id,),
            )

        if kind == "failure" and last.payload.get("reason") == "no_eligible_experiment":
            return _message(
                "engine",
                "completion",
                {"reason": "no_eligible_experiments", "best_trial": self._best_id(trials)},
                "Designer reports no untried eligible experiment within bounds.",
                evidence=(last.message_id,),
            )

        streak = no_improvement_streak(trials, self.th.min_delta)
        out_of_trials = b["candidate_trials_remaining"] <= 0
        should_stop = out_of_trials or not self._can_continue(b) or streak >= self.th.patience
        if should_stop:
            has_candidate = any(not t["is_baseline"] for t in _completed(trials))
            if (
                has_candidate
                and not mem.get("final_review")
                and b["decisions_remaining"] >= b.get("decisions_needed_to_close", 3)
            ):
                if out_of_trials:
                    why, trigger = "candidate budget used", "candidate_budget_exhausted"
                elif streak >= self.th.patience:
                    why = f"{streak} candidates without improvement"
                    trigger = "insufficient_improvement"
                else:
                    why = "too few decisions for another experiment and a reviewed close"
                    trigger = "insufficient_decision_budget"
                return _message(
                    "reviewer",
                    "delegate_task",
                    {"task": "review_results", "guidance": f"Stop check: {why}."},
                    f"Considering stopping ({why}); asking the independent reviewer to check "
                    "whether the best result is supported.",
                    evidence=self._recent_ids(trials),
                    memory={"final_review": True, "stop_trigger": trigger},
                )
            return self._stop(b, trials, f"streak={streak}", v.get("last_review"))

        guidance = ""
        change = None
        if kind == "tool_result" and not last.payload.get("ok", True):
            guidance = f"Last trial failed ({last.payload.get('failure_reason', '')[:80]})."
            change = "different_family"
        return self._delegate_design(
            b,
            change,
            f"Allocating 1 of {b['candidate_trials_remaining']} remaining candidate trials; "
            f"no-improvement streak {streak} < patience {self.th.patience}. {guidance}",
            evidence=self._recent_ids(trials) + ((last.message_id,) if last else ()),
        )

    # helpers -------------------------------------------------------------------------
    def _can_continue(self, b) -> bool:
        """Another experiment fits: a candidate trial and the engine's stage-aware reserve
        (decisions for the cycle plus a reviewed close afterwards)."""
        return b["candidate_trials_remaining"] >= 1 and b["decisions_remaining"] >= b.get(
            "decisions_needed_for_next_experiment", 6
        )

    def _delegate_design(self, b, change, summary, evidence=(), memory=None) -> AgentDecision:
        payload = {"task": "design", "allocated_trials": 1}
        if change:
            payload["requested_change"] = change
        return _message("designer", "delegate_task", payload, summary, evidence, memory)

    def _stop(self, b, trials, why, last_review=None) -> AgentDecision:
        if b["candidate_trials_remaining"] <= 0:
            reason = "candidate_budget_exhausted"
        elif b["decisions_remaining"] < b.get("decisions_needed_for_next_experiment", 6):
            reason = _decision_stop(b)
        else:
            reason = "insufficient_improvement"
        best = self._best_id(trials)
        return _message(
            "engine",
            "completion",
            {"reason": reason, "best_trial": best},
            f"Stopping: {reason} ({why}); best development-CV trial {best}.",
            evidence=(best, (last_review or {}).get("event_id")),
        )

    @staticmethod
    def _best_id(trials) -> str | None:
        best = _best(trials)
        return best["trial_id"] if best else None

    @staticmethod
    def _recent_ids(trials) -> tuple[str, ...]:
        done = [t["trial_id"] for t in trials if t["status"] in ("completed", "failed")]
        return tuple(done[-2:])


# ============================================================================ auditor


class ScriptedAuditor:
    name = f"{POLICY_VERSION}/auditor"

    def decide(self, obs: AgentObservation) -> AgentDecision:
        v, mem = obs.view, obs.memory
        version = v["task_spec_version"]
        if mem.get("scanned_version") != version:
            return _tool(
                "scan_data_risks",
                {},
                f"Scanning task spec v{version}: validation findings plus per-fold "
                "single-column leakage signals on development rows.",
                memory={"scanned_version": version},
            )
        if v.get("setup_error"):
            return _message(
                "supervisor",
                "failure",
                {"reason": "cannot_proceed", "detail": f"setup error {v['setup_error']}"},
                f"Cannot audit: data preparation failed with {v['setup_error']}.",
            )
        findings = v["findings"]
        blocking = [f for f in findings if f["severity"] == "clarify"]
        if blocking:
            questions = [{"finding_id": f["finding_id"], "choices": f["choices"]} for f in blocking]
            codes = ", ".join(f"{f['code']}[{f['column'] or 'rows'}]" for f in blocking)
            return _message(
                "human",
                "human_clarification_request",
                {"questions": questions},
                f"{len(blocking)} finding(s) need a human decision before training: {codes}.",
                evidence=tuple(f["finding_id"] for f in blocking),
            )
        warnings = [f for f in findings if f["severity"] == "warning"]
        note = "; ".join(f"{f['code']}[{f['column'] or 'rows'}]" for f in warnings)[:300]
        return _message(
            "supervisor",
            "findings",
            {"status": "clear", "finding_ids": [f["finding_id"] for f in findings], "note": note},
            f"Audit clear for v{version}: no blocking findings; {len(warnings)} warning(s) "
            "recorded.",
            evidence=tuple(f["finding_id"] for f in findings),
        )


# ============================================================================ designer

CLAIMS_IMPROVEMENT = {"deepen_best", "more_trees"}


def _rf(**kw) -> RandomForestSpec:
    base = {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 5}
    base.update(kw)
    base["max_depth"] = max(1, min(32, base["max_depth"]))
    base["min_samples_leaf"] = max(1, min(50, base["min_samples_leaf"]))
    base["n_estimators"] = max(10, min(500, base["n_estimators"]))
    return RandomForestSpec(**base)


def _lr(**kw) -> LogisticSpec:
    base = {"alpha": 1.0}
    base.update(kw)
    base["alpha"] = max(1e-3, min(1e3, base["alpha"]))
    return LogisticSpec(**base)


_SPEC = TypeAdapter(ExperimentSpec)


def _as_spec(trial: dict):
    """Rebuild a validated spec from a trial summary (Phase 2 discriminated union)."""
    return _SPEC.validate_python(trial["spec"])


def _named(spec, label: str):
    return spec.model_copy(update={"name": label})


def _describe(spec) -> str:
    if isinstance(spec, RandomForestSpec):
        cw = spec.class_weight or "none"
        return (
            f"rf n={spec.n_estimators} depth={spec.max_depth} leaf={spec.min_samples_leaf} cw={cw}"
        )
    if isinstance(spec, LogisticSpec):
        return f"logistic alpha={spec.alpha:g} cw={spec.class_weight or 'none'}"
    return "majority"


class ScriptedDesigner:
    name = f"{POLICY_VERSION}/designer"

    def __init__(self, th: Thresholds = Thresholds()):
        self.th = th

    def decide(self, obs: AgentObservation) -> AgentDecision:
        v = obs.view
        trials = v["trials"]
        tried = {t["spec_id"] for t in trials} | {
            p["spec_id"] for p in v["proposals"] if p["status"] != "abandoned"
        }
        last = obs.inbox[-1] if obs.inbox else None
        request, revision_of, ref, evidence = None, None, None, []
        if last is not None and last.message_type == "revision_request":
            request = last.payload.get("requested_change")
            revision_of = last.payload["proposal_id"]
            evidence.append(last.message_id)
            ref_id = next((e for e in last.evidence if e.startswith("T")), None)
            ref = next((t for t in trials if t["trial_id"] == ref_id), None)
        elif last is not None and last.message_type == "delegate_task":
            request = last.payload.get("requested_change")
            evidence.append(last.message_id)

        for spec, rationale, builds_on, hypothesis in self._moves(request, ref, v):
            if spec.spec_id in tried:
                continue
            criterion = self._criterion(builds_on, trials)
            payload: dict[str, Any] = {
                "spec": spec.model_dump(mode="json"),
                "hypothesis": hypothesis,
                "rationale": rationale,
                "success_criterion": criterion,
            }
            if builds_on:
                payload["builds_on"] = builds_on["trial_id"]
            if revision_of:
                payload["revision_of"] = revision_of
            return _message(
                "reviewer",
                "experiment_proposal",
                payload,
                f"Propose {_describe(spec)} ({rationale}). {hypothesis}",
                evidence=(*evidence, builds_on["trial_id"] if builds_on else None),
            )
        return _message(
            "supervisor",
            "failure",
            {"reason": "no_eligible_experiment", "detail": f"{len(tried)} specs already tried"},
            "Every candidate move within bounds has been tried or rejected.",
            evidence=tuple(evidence),
        )

    def _criterion(self, ref, trials) -> str:
        base = ref or _best(trials)
        if not base:
            return "complete all folds without failure"
        return (
            f"mean macro F1 > {base['mean_macro_f1'] + self.th.min_delta:.3f} "
            f"(ref {base['trial_id']}) with fold sd <= {self.th.var_threshold}"
        )

    def _moves(self, request, ref, v):
        trials = v["trials"]
        done = _completed(trials)
        base = _logistic_baseline(trials)
        best = _best(trials)
        imbalanced = (v.get("minority_share") or 0.5) < self.th.imbalance_share
        cw = "balanced" if imbalanced else None
        rf_trials = [t for t in done if t["family"] == "random_forest"]
        last_rf = rf_trials[-1] if rf_trials else None
        moves: list[tuple] = []

        # 1) feedback first: the reviewer's or supervisor's requested change
        anchor = ref or (last_rf if last_rf else best)
        if request and anchor:
            s = _as_spec(anchor)
            if request == "simpler":
                moves.append(self._simplify(s, anchor, "simpler"))
            elif request == "reduce_variance":
                moves.append(self._reduce_variance(s, anchor))
            elif request == "controlled_comparison":
                moves.append(self._toggle_cw(s, anchor, "controlled_comparison"))
            elif request == "different_family":
                if isinstance(s, RandomForestSpec):
                    moves.append(
                        (
                            _named(_lr(alpha=0.1, class_weight=cw), "logistic weak-reg"),
                            "different_family",
                            base,
                            "Switching family after forest problems: weaker regularisation "
                            "may let the linear model fit better.",
                        )
                    )
                else:
                    moves.append(
                        (
                            _named(_rf(class_weight=cw), "rf medium"),
                            "different_family",
                            base,
                            "Switching to a forest after linear problems.",
                        )
                    )

        # 2) exploration and exploitation driven by measured results
        if not any(t["family"] == "random_forest" for t in trials):
            moves.append(
                (
                    _named(_rf(class_weight=cw), "rf medium" + (" balanced" if cw else "")),
                    "explore_family",
                    base,
                    "A non-linear forest may capture interactions the logistic baseline "
                    f"({base['mean_macro_f1']:.3f}) misses"
                    + (" ; minority share is low, so classes are weighted." if cw else ".")
                    if base
                    else "Explore a non-linear forest.",
                )
            )
        if best and best["family"] == "random_forest":
            s = _as_spec(best)
            if (best["std_macro_f1"] or 0) > self.th.var_threshold:
                moves.append(self._reduce_variance(s, best))
            moves.append(
                (
                    _named(
                        s.model_copy(update={"max_depth": min(32, s.max_depth * 2)}), "rf deeper"
                    ),
                    "deepen_best",
                    best,
                    f"Best trial {best['trial_id']} ({best['mean_macro_f1']:.3f}) is a forest "
                    "with low fold variance; more depth may add capacity.",
                )
            )
            moves.append(self._toggle_cw(s, best, "toggle_class_weight"))
            moves.append(
                (
                    _named(
                        s.model_copy(update={"n_estimators": min(500, s.n_estimators + 100)}),
                        "rf more trees",
                    ),
                    "more_trees",
                    best,
                    f"More trees should reduce variance around {best['trial_id']}.",
                )
            )
        else:
            if (
                last_rf
                and best
                and best["mean_macro_f1"] - last_rf["mean_macro_f1"]
                < 2 * (last_rf["std_macro_f1"] or 0)
            ):
                s = _as_spec(last_rf)
                moves.append(
                    (
                        _named(
                            s.model_copy(update={"max_depth": min(32, s.max_depth * 2)}),
                            "rf deeper",
                        ),
                        "deepen_promising",
                        last_rf,
                        f"Forest {last_rf['trial_id']} trails the best by less than two fold sds; "
                        "more depth may close the gap.",
                    )
                )
            if imbalanced:
                moves.append(
                    (
                        _named(_lr(class_weight="balanced"), "logistic balanced"),
                        "balance_classes",
                        base,
                        "Minority class is under-represented; class weighting may raise "
                        "minority recall and macro F1.",
                    )
                )
            moves.append(
                (
                    _named(_lr(alpha=0.1), "logistic weak-reg"),
                    "weaken_regularization",
                    base,
                    "The linear model leads; weaker regularisation may fit it better.",
                )
            )
            moves.append(
                (
                    _named(_lr(alpha=10.0), "logistic strong-reg"),
                    "strengthen_regularization",
                    base,
                    "Stronger regularisation may generalise better across folds.",
                )
            )
            moves.append(
                (
                    _named(_rf(max_depth=4, min_samples_leaf=10, class_weight=cw), "rf shallow"),
                    "simpler_forest",
                    base,
                    "A shallow forest is a low-variance non-linear comparison.",
                )
            )
        # 3) bounded fallback grid, so 'no eligible experiment' is a real exhaustion
        for depth in (4, 8, 16):
            for leaf in (1, 5, 10):
                for weight in (None, "balanced"):
                    moves.append(
                        (
                            _named(
                                _rf(max_depth=depth, min_samples_leaf=leaf, class_weight=weight),
                                "rf grid",
                            ),
                            "grid_fallback",
                            None,
                            "Untried point of the bounded forest grid.",
                        )
                    )
        return moves

    def _simplify(self, s, anchor, rationale):
        if isinstance(s, RandomForestSpec):
            spec = s.model_copy(
                update={
                    "max_depth": max(2, s.max_depth // 2),
                    "min_samples_leaf": min(50, max(2, s.min_samples_leaf * 2)),
                }
            )
        else:
            spec = s.model_copy(update={"alpha": min(1e3, s.alpha * 10)})
        return (
            _named(spec, "simpler"),
            rationale,
            anchor,
            f"Reviewer asked for a simpler model than {anchor['trial_id']} "
            f"(fold sd {anchor['std_macro_f1'] or 0:.3f}); halving depth / doubling leaf size.",
        )

    def _reduce_variance(self, s, anchor):
        if isinstance(s, RandomForestSpec):
            spec = s.model_copy(
                update={
                    "min_samples_leaf": min(50, max(2, s.min_samples_leaf * 2)),
                    "n_estimators": min(500, s.n_estimators + 100),
                }
            )
        else:
            spec = s.model_copy(update={"alpha": min(1e3, s.alpha * 10)})
        return (
            _named(spec, "lower variance"),
            "reduce_variance",
            anchor,
            f"{anchor['trial_id']} has fold sd {anchor['std_macro_f1'] or 0:.3f}; larger leaves "
            "and "
            "more trees should stabilise it.",
        )

    def _toggle_cw(self, s, anchor, rationale):
        if isinstance(s, MajoritySpec):
            s = _lr()
        flip = None if s.class_weight else "balanced"
        return (
            _named(s.model_copy(update={"class_weight": flip}), "class-weight toggle"),
            rationale,
            anchor,
            f"Controlled comparison: identical to {anchor['trial_id']} except class_weight={flip}.",
        )


# ============================================================================ reviewer


def _complexity_order(spec: dict) -> tuple:
    rank = {"majority": 0, "logistic_regression": 1, "random_forest": 2}[spec["family"]]
    return rank


def more_complex(spec: dict, ref: dict) -> bool:
    """True if ``spec`` adds capacity relative to ``ref`` (same family) or is a more
    flexible family."""
    a, b = _complexity_order(spec), _complexity_order(ref)
    if a != b:
        return a > b
    if spec["family"] == "random_forest":
        return (
            spec["max_depth"] > ref["max_depth"]
            or spec["min_samples_leaf"] < ref["min_samples_leaf"]
        )
    if spec["family"] == "logistic_regression":
        return spec["alpha"] < ref["alpha"]
    return False


class ScriptedReviewer:
    name = f"{POLICY_VERSION}/reviewer"

    def __init__(self, th: Thresholds = Thresholds()):
        self.th = th

    def decide(self, obs: AgentObservation) -> AgentDecision:
        last = obs.inbox[-1] if obs.inbox else None
        if last is not None and last.message_type == "experiment_proposal":
            return self._review_proposal(obs, last)
        return self._review_results(obs, last)

    def _review_proposal(self, obs, msg) -> AgentDecision:
        v = obs.view
        pid = msg.payload["proposal_id"]
        prop = next(p for p in v["proposals"] if p["proposal_id"] == pid)
        spec = prop["payload"]["spec"]
        rationale = prop["payload"]["rationale"]
        trials = v["trials"]
        done = _completed(trials)
        same_family = [t for t in done if t["family"] == spec["family"] and not t["is_baseline"]]
        ref = same_family[-1] if same_family else None
        problem = None
        if (
            ref
            and (ref["std_macro_f1"] or 0) > self.th.var_threshold
            and more_complex(spec, ref["spec"])
        ):
            problem = (
                "simpler",
                f"{ref['trial_id']} has fold sd {ref['std_macro_f1']:.3f} > "
                f"{self.th.var_threshold}; adding capacity is likely to increase variance. "
                "Request a simpler comparison.",
                ref["trial_id"],
            )
        elif rationale in CLAIMS_IMPROVEMENT and prop["payload"].get("builds_on"):
            built = next((t for t in done if t["trial_id"] == prop["payload"]["builds_on"]), None)
            base = _logistic_baseline(trials)
            if built and base:
                gain = built["mean_macro_f1"] - base["mean_macro_f1"]
                noise = max(built["std_macro_f1"] or 0, base["std_macro_f1"] or 0)
                if gain <= noise:
                    problem = (
                        "controlled_comparison",
                        f"Claimed improvement of {built['trial_id']} over baseline "
                        f"{base['trial_id']} is {gain:+.3f}, within fold sd {noise:.3f}; "
                        "unsupported. Request a controlled one-factor comparison.",
                        built["trial_id"],
                    )
        if problem is None:
            # Minimum evidence for an approval (engine rule): cite the proposal, the trials it
            # is weighed against (and the one it builds on), and say what it tests.
            anchor = ref or _best(trials) or (done[0] if done else None)
            builds_on = prop["payload"].get("builds_on")
            return _message(
                "engine",
                "approval",
                {
                    "proposal_id": pid,
                    "reasons": [
                        f"{rationale}: bounded, untried, and consistent with recorded variance"
                    ],
                    "tests": (
                        f"whether {spec['family'].replace('_', ' ')} with these settings beats "
                        f"{anchor['trial_id'] if anchor else 'the baselines'} on mean CV macro F1"
                    ),
                },
                f"Approve {pid} ({rationale}).",
                evidence=(
                    pid,
                    msg.message_id,
                    anchor["trial_id"] if anchor else None,
                    builds_on,
                ),
            )
        change, reason, ref_id = problem
        if prop["revision"] >= self.th.max_revisions:
            return _message(
                "supervisor",
                "rejection",
                {"proposal_id": pid, "reasons": [reason], "requested_change": change},
                f"Reject {pid}: revision limit {self.th.max_revisions} reached; escalating.",
                evidence=(msg.message_id, ref_id),
            )
        return _message(
            "designer",
            "revision_request",
            {"proposal_id": pid, "reasons": [reason], "requested_change": change},
            f"Revise {pid}: {reason}",
            evidence=(msg.message_id, ref_id),
        )

    def _review_results(self, obs, msg) -> AgentDecision:
        v, mem = obs.view, obs.memory
        trials = v["trials"]
        best = _best(trials, candidates_only=True)
        base = _logistic_baseline(trials)
        if best is None or base is None:
            return _message(
                "supervisor",
                "review_result",
                {"verdict": "improvement_not_supported", "reasons": ["no completed candidate"]},
                "Nothing to compare against the baseline.",
                evidence=(msg.message_id,) if msg else (),
            )
        last = mem.get("last_tool_result") or {}
        out = last.get("output", {})
        if not (
            last.get("tool") == "compare_trials"
            and out.get("trial_a") == best["trial_id"]
            and out.get("trial_b") == base["trial_id"]
        ):
            return _tool(
                "compare_trials",
                {"trial_a": best["trial_id"], "trial_b": base["trial_id"]},
                f"Paired fold comparison of best candidate {best['trial_id']} vs logistic "
                f"baseline {base['trial_id']} before giving a stop recommendation.",
                evidence=(best["trial_id"], base["trial_id"]),
            )
        gain, n, wins = out["mean_diff"], out["n_folds"], out["wins_a"]
        noise = max(out["std_a"], out["std_b"])
        detail = f"{best['trial_id']} vs {base['trial_id']}: mean diff {gain:+.3f}, wins {wins}/{n}"
        ev = (best["trial_id"], base["trial_id"], last.get("event_id"))
        if gain <= noise or wins < n:
            return _message(
                "supervisor",
                "review_result",
                {
                    "verdict": "improvement_not_supported",
                    "reasons": [f"{detail}; not larger than fold sd {noise:.3f} in every fold"],
                    "best_trial": base["trial_id"] if gain <= 0 else best["trial_id"],
                    "comparison_id": last.get("event_id"),
                },
                f"No candidate reliably beats the logistic baseline ({detail}).",
                evidence=ev,
            )
        if out["std_a"] > self.th.var_threshold:
            return _message(
                "supervisor",
                "review_result",
                {
                    "verdict": "high_variance",
                    "reasons": [f"{detail}, but fold sd {out['std_a']:.3f} is high"],
                    "best_trial": best["trial_id"],
                    "requested_change": "reduce_variance",
                    "comparison_id": last.get("event_id"),
                },
                f"Improvement looks real but unstable ({detail}); request a lower-variance run.",
                evidence=ev,
            )
        return _message(
            "supervisor",
            "review_result",
            {
                "verdict": "recommend_stop",
                "reasons": [f"{detail}; gain exceeds fold sd {noise:.3f} in all folds"],
                "best_trial": best["trial_id"],
                "comparison_id": last.get("event_id"),
            },
            f"Best result is supported ({detail}); further search is unlikely to change the "
            "conclusion.",
            evidence=ev,
        )


def scripted_policies(th: Thresholds = Thresholds()) -> dict[str, Policy]:
    return {
        "supervisor": ScriptedSupervisor(th),
        "auditor": ScriptedAuditor(),
        "designer": ScriptedDesigner(th),
        "reviewer": ScriptedReviewer(th),
    }
