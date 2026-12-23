"""Local-LLM policy for benchmark strategy C (one agent, ``orchestration/single_agent.py``).

Reuses the multi-agent LLM machinery so the two LLM strategies differ only in architecture:
the same provider and model settings, the same flat all-required JSON schema format
(``actions.Situation``), the same field definitions and bounds (``actions.FIELDS``, checked
against ``search_space.py``), the same sanitised context sections (``context._Builder``:
opaque column ids, cleaned free text, staged truncation) and the same validation levels.

What differs is what an architecture is: one system prompt with the combined
responsibilities of the four roles (minus the independent review, which the engine's
deterministic gate replaces), one observation with the combined view, and one action menu.
"""

from __future__ import annotations

import hashlib
from typing import Any

from experimentlab.config import AppConfig
from experimentlab.llm.actions import (
    RF_FIELDS,
    Option,
    Situation,
    _drop_none,
    _nameable_best,
    message,
    tool,
    trim,
)
from experimentlab.llm.context import _Builder, build_turn_context
from experimentlab.llm.policy import LocalLLMPolicy
from experimentlab.llm.provider import ChatProvider, OllamaProvider
from experimentlab.orchestration.contracts import AgentDecision
from experimentlab.search_space import DIMENSIONS

SINGLE_PROMPT_VERSION = "p6-single-v3"


def bounds_text() -> str:
    """The model families and bounds, generated from the shared search space."""
    lr = DIMENSIONS["logistic_regression"]
    rf = DIMENSIONS["random_forest"]
    return (
        "Model families and bounds:\n"
        f"- logistic_regression: alpha (regularisation strength, 1/C) {lr['alpha'][1]:g} to "
        f'{lr["alpha"][2]:g}; class_weight "balanced" or null.\n'
        f"- random_forest: n_estimators {rf['n_estimators'][1]} to {rf['n_estimators'][2]}; "
        f"max_depth {rf['max_depth'][1]} to {rf['max_depth'][2]}; min_samples_leaf "
        f'{rf["min_samples_leaf"][1]} to {rf["min_samples_leaf"][2]}; max_features "sqrt" or '
        '"log2"; class_weight "balanced", "balanced_subsample" or null.\n'
        "Preprocessing (imputation, scaling, one-hot encoding) is fixed and fitted inside each "
        "fold.\n"
    )


SYSTEM_PROMPT = """\
You are the only agent in ExperimentLab, searching for a good binary classifier on a \
tabular dataset. Deterministic engine code trains every model, computes every score, \
enforces budgets and permissions, and rejects invalid actions. Before any experiment is \
trained, the engine's validation gate checks the audit, the budget, the bounds, that the \
configuration is untried, and that your proposal is supported by evidence. You choose one \
action per turn.

Rules for every turn:
- Choose exactly one action from ALLOWED ACTIONS in the turn message and fill that action's \
fields. Set fields that belong to other actions to null.
- Base the decision on the observations in the turn message. Put the ids you relied on \
(E..., T..., P..., F...) in "evidence". Never invent ids, scores or results; you cannot run \
code or read files. Mention only ids listed in EVIDENCE IDS; new trial ids are assigned by \
the engine later.
- "summary": one or two plain sentences, under 40 words, stating the decision and the \
evidence it rests on. Do not write step-by-step reasoning.
- Scores, rankings, comparisons and budgets in the turn message are computed by the engine \
and are authoritative. Refer to trials and comparisons by id; do not restate or recompute \
numbers, and do not claim a budget is used up unless the turn message says so.
- Columns are identified only by opaque ids (C001, ...). Real names are not available.
- Reply with one JSON object matching the required schema. No markdown, no extra text.

Your job:
Objective: find the model with the best development cross-validation macro F1 that the \
evidence actually supports, within the trial and decision budgets, and stop when further \
search is unlikely to change the conclusion. You never see holdout data.
- Audit first: run scan_data_risks for the current task specification before any \
experiment. Findings with severity "clarify" need a human decision, which this run cannot \
obtain: if one exists, stop. inspect_profile shows development-row column statistics.
- Fixed baselines (majority class, logistic regression) run automatically once the audit \
is clear and do not use the candidate budget.
- Propose one untried experiment at a time (run_experiment) with a falsifiable \
hypothesis (one sentence of at least six words: expected effect and why) grounded in \
cited evidence, a measurable success_criterion (for example a mean \
macro F1 above a cited trial or a fold standard deviation limit) and a short rationale \
label of at most five words. builds_on: the trial you extend, or null. Once trials exist, \
cite at least one completed trial you weighed the experiment against.
- Read the measured trials (mean, standard deviation and per-fold scores) and revise your \
next experiment accordingly. Use compare_trials for paired per-fold differences before \
judging an improvement; an improvement smaller than the fold-to-fold standard deviation \
may be noise.
- Stop with a reason that is literally true. A stop for insufficient_improvement must cite \
an engine comparison involving a candidate. best_trial must be one the RANKING allows. The \
BUDGET line states how many decisions another experiment followed by a proper close needs \
(decisions_needed_for_next_experiment).
""" + bounds_text()


def single_prompt_hash() -> str:
    return hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16]


# ----------------------------------------------------------------------------- menu


def single_agent_situation(obs: Any, config: AppConfig) -> Situation:
    v, b, mem = obs.view, obs.budget, obs.memory
    trials = v.get("trials", [])
    done = [t["trial_id"] for t in trials if t["status"] == "completed"]
    cand = [t["trial_id"] for t in trials if t["status"] == "completed" and not t["is_baseline"]]
    findings = v.get("findings", [])
    clarify = [f["finding_id"] for f in findings if f["severity"] == "clarify"]
    version = v["task_spec_version"]
    remaining = int(b.get("candidate_trials_remaining", 0))
    left = int(b.get("decisions_remaining", 0))
    sit = Situation(
        "agent",
        [],
        enums={
            "trial_a": done,
            "trial_b": done,
            "best_trial": _nameable_best(v, done),
            "builds_on": done,
        },
    )
    if not v.get("scan_done"):
        sit.options.append(
            Option(
                "scan_data_risks",
                "tool: validation and leakage scan for this task-spec version (required "
                "before any experiment)",
                build=lambda o: tool(o, "scan_data_risks", {}),
            )
        )
    if v.get("data_ready") and mem.get("inspected_version") != version:
        sit.options.append(
            Option(
                "inspect_profile",
                "tool: development-row profile (class counts, per-column statistics)",
                build=lambda o: tool(
                    o, "inspect_profile", {}, memory={"inspected_version": version}
                ),
            )
        )
    if len(done) >= 2:
        sit.options.append(
            Option(
                "compare_trials",
                "tool: paired per-fold macro-F1 differences of two completed trials",
                required=("trial_a", "trial_b"),
                build=lambda o: tool(
                    o, "compare_trials", {"trial_a": o["trial_a"], "trial_b": o["trial_b"]}
                ),
            )
        )

    def run_experiment(o: dict) -> AgentDecision:
        family = o["family"]
        spec: dict[str, Any] = {"family": family, "name": trim(o["rationale"], 40)}
        if family == "logistic_regression":
            spec |= _drop_none({"alpha": o["alpha"], "class_weight": o["class_weight"]})
            ignored = [f for f in RF_FIELDS if o.get(f) is not None]
        else:
            spec |= _drop_none({f: o[f] for f in (*RF_FIELDS, "class_weight")})
            ignored = ["alpha"] if o.get("alpha") is not None else []
        if ignored:
            sit.notes.append(f"fields not used by {family} ignored: {ignored}")
        payload = _drop_none(
            {
                "spec": spec,
                "hypothesis": trim(o["hypothesis"], 300),
                "rationale": trim(o["rationale"], 40),
                "success_criterion": trim(o["success_criterion"], 200),
                "builds_on": o["builds_on"],
            }
        )
        return message(o, "engine", "experiment_proposal", payload)

    if v.get("scan_done") and v.get("data_ready") and not clarify and remaining > 0:
        sit.options.append(
            Option(
                "run_experiment",
                "propose one untried experiment; the engine's validation gate checks it and "
                "then trains it on the development folds",
                required=("family", "hypothesis", "rationale", "success_criterion"),
                optional=(
                    "alpha",
                    "class_weight",
                    "n_estimators",
                    "max_depth",
                    "min_samples_leaf",
                    "max_features",
                    "builds_on",
                ),
                build=run_experiment,
            )
        )

    reasons: list[str] = []
    if remaining <= 0:
        reasons.append("candidate_budget_exhausted")
    if left <= 0:
        reasons.append("decision_budget_exhausted")
    elif left < int(b.get("decisions_needed_for_next_experiment", 0)):
        reasons.append("insufficient_decision_budget")
    if cand:
        reasons.append("insufficient_improvement")
    if v.get("scan_done") and remaining > 0:
        reasons.append("no_eligible_experiments")
    if clarify or v.get("setup_error") or not sit.options:
        reasons.append("unrecoverable_failure")
    if reasons:
        sit.enums["stop_reason"] = reasons
        sit.options.append(
            Option(
                "stop",
                "end the run (reason must be true; best_trial is the best supported trial)",
                required=("stop_reason",),
                optional=("best_trial",),
                build=lambda o: message(
                    o,
                    "engine",
                    "completion",
                    {"reason": o["stop_reason"], "best_trial": o["best_trial"]},
                ),
            )
        )
    return sit


# ----------------------------------------------------------------------------- context


class _SingleBuilder(_Builder):
    def inbox(self) -> str:
        return (
            "YOU ARE THE ONLY AGENT: the sections below combine the data, audit and results "
            "views; experiment results appear in TRIALS."
        )

    def tool_result(self, level: int, truncated: dict) -> str:
        last = self.obs.memory.get("last_tool_result") or {}
        if last.get("tool") == "run_experiment":
            tid = (last.get("output") or {}).get("trial_id")
            self.cite(tid, last.get("event_id"))
            return (
                f"YOUR LAST EXPERIMENT: {tid} (result event {last.get('event_id')}); its "
                "scores are in TRIALS."
            )
        return super().tool_result(level, truncated)


class SingleAgentLLMPolicy(LocalLLMPolicy):
    """One local-model agent with the combined responsibilities (strategy C)."""

    def __init__(self, provider: ChatProvider, config: AppConfig) -> None:
        self.role = "agent"
        self.provider = provider
        self.config = config
        self.name = f"local-{SINGLE_PROMPT_VERSION}/agent"
        self.last_inference = None
        self.model_info = None

    def _situation(self, obs):
        return single_agent_situation(obs, self.config)

    def _system(self) -> str:
        return SYSTEM_PROMPT

    def _prompt_meta(self) -> dict:
        return {"prompt_version": SINGLE_PROMPT_VERSION, "prompt_hash": single_prompt_hash()}

    def _context(self, obs, sit, max_tokens: int):
        return build_turn_context(
            obs,
            sit,
            max_tokens=max_tokens,
            folds=self.config.budget.cv_folds,
            builder=_SingleBuilder,
        )


def single_agent_policy(config: AppConfig, provider: ChatProvider | None = None):
    if config.mode != "local":
        raise ValueError("the single-agent LLM policy requires mode='local'")
    return SingleAgentLLMPolicy(provider or OllamaProvider(config.ollama), config)
