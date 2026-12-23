"""Minimum-evidence rules and fact checks for agent decisions (Phase 5, from the Phase 4
review). Deterministic, applied by the engine to every policy (scripted or local LLM)
before a decision is executed. A failed rule is a ``semantic_invalid`` rejection with
actionable feedback, so the agent gets one repair.

What the rules require (and what they deliberately do not):

* Approval of a proposal: the proposal's hypothesis is meaningful (at least six words and
  not a copy of its label or success criterion); the approval states what the experiment
  tests; it cites the proposal and, when completed trials exist, at least one completed
  trial of the current feature plan it was weighed against (and the trial the proposal
  builds on, if any); and at least one reason has four or more words. The rules never force
  a rejection rate: a reviewer may approve every proposal that meets them.
* Results review (``review_result``): when a candidate has completed, the review cites an
  engine-computed paired comparison (``comparison_id``, a compare_trials result) involving a
  candidate, names the best trial, and that claim must not contradict the measured results
  (``selection.claim_problem``). ``high_variance`` must request a change; ``continue`` needs
  candidate budget. Fold variability is enforced structurally (the cited comparison holds
  per-fold differences and both standard deviations), not by judging the wording.
* Stop (``completion``): cites evidence; a judgement stop (``insufficient_improvement``)
  follows an independent results review when a candidate completed, and cites a review; a
  claimed budget stop must be true (``decision_budget_exhausted``: none left;
  ``insufficient_decision_budget``: fewer left than another experiment plus a proper close
  needs, see budget_rules.py); a named best trial must not contradict the measured results.
* Repeated requests: a results review is not requested again for the same evidence (the
  same completed trials of the same feature plan); an audit is not requested again when the
  current task spec already has a clear audit. A repeat is allowed as soon as the evidence
  changes. A rejected repeat costs one repair, not the run.

Free-text summaries are never parsed for facts. They are stored and shown as unverified
agent commentary; the facts come from the engine's records.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict

from experimentlab.config import AppConfig
from experimentlab.hashing import canonical_json, sha256_text
from experimentlab.orchestration.context import RunContext
from experimentlab.orchestration.store import RunStore
from experimentlab.selection import Candidate, Compatibility, claim_problem, partition, rank

MIN_REASON_WORDS = 4
MIN_HYPOTHESIS_WORDS = 6
MIN_TESTS_WORDS = 4


class EvidenceRuleError(ValueError):
    """A decision lacks the evidence its kind requires, or contradicts recorded facts."""


def _words(text: str | None) -> int:
    return len((text or "").split())


def _norm(text: str | None) -> str:
    return " ".join((text or "").lower().split())


RESOLUTION_VERSION = "result-event-resolution-v1"  # review decision A (Phase 6)
RESULT_EVENTS = {("baseline_result", None), ("message", "tool_result")}
_EVENT_ID = re.compile(r"\bE\d{4,}\b")


def visible_event_ids(obs) -> frozenset[str]:
    """Event ids that appear anywhere in the observation the engine built for a decision:
    exactly what the deciding agent could have seen (and what an LLM menu offers)."""
    if obs is None:
        return frozenset()
    data = obs.model_dump(mode="json") if hasattr(obs, "model_dump") else asdict(obs)
    return frozenset(_EVENT_ID.findall(json.dumps(data, default=str)))


def resolve_result_citations(
    store: RunStore,
    evidence: tuple[str, ...],
    eligible_trial_ids: set[str],
    visible: frozenset[str],
) -> tuple[tuple[str, ...], list[dict]]:
    """Resolve citations of engine *result events* to the trial they report.

    A cited event counts as citing trial T only if all of these hold, checked against stored
    engine records: the event exists in this run's store and was written by the engine as a
    training result (``baseline_result`` or ``tool_result``); exactly one trial names it as
    its ``finished_event_id`` and the event payload names the same trial; the trial is
    completed, not stale and eligible (current feature plan); and the event id was visible
    to the deciding agent. Otherwise the citation stays what it was (an event id) and is
    *not* counted as trial evidence. Nothing is removed and no requirement is relaxed: the
    resolved trial id is only added to the evidence the rules check.

    Returns ``(evidence_for_rules, audit)``; ``audit`` holds one record per result-event
    citation: ``{"cited", "resolved_to"}`` or ``{"cited", "not_resolved"}``.
    """
    out = list(evidence)
    audit: list[dict] = []
    by_event: dict[str, list[dict]] | None = None
    for ev in evidence:
        if not ev.startswith("E"):
            continue
        e = store.event(ev)
        if e is None or e["actor"] != "engine":
            continue
        if (e["kind"], e["message_type"]) not in RESULT_EVENTS:
            continue  # an ordinary event citation: not a claim about a trial
        if by_event is None:
            by_event = {}
            for t in store.trials(include_stale=True):
                if t.get("finished_event_id"):
                    by_event.setdefault(t["finished_event_id"], []).append(t)
        trials = by_event.get(ev, [])
        named = (e["payload"] or {}).get("trial_id")
        if named is None and not trials:
            continue  # a tool result about no trial (e.g. a comparison): an ordinary citation
        why = None
        if len(trials) != 1:
            why = "ambiguous: not exactly one trial recorded by this result event"
        elif named != trials[0]["trial_id"]:
            why = f"the event names {named}, the store links it to {trials[0]['trial_id']}"
        elif ev not in visible:
            why = "the event was not shown to this agent"
        elif trials[0]["status"] != "completed":
            why = f"{trials[0]['trial_id']} is {trials[0]['status']}, not completed"
        elif trials[0]["stale"]:
            why = f"{trials[0]['trial_id']} is stale (an earlier task specification)"
        elif trials[0]["trial_id"] not in eligible_trial_ids:
            why = f"{trials[0]['trial_id']} is not an eligible trial of the current plan"
        if why:
            audit.append({"cited": ev, "not_resolved": why})
            continue
        tid = trials[0]["trial_id"]
        audit.append({"cited": ev, "resolved_to": tid})
        if tid not in out:
            out.append(tid)
    return tuple(out), audit


def hypothesis_problem(prop: dict) -> str | None:
    """Why a proposal's hypothesis is not a testable statement, or None. One rule for the
    reviewer's approval check, the reviewer's action menu and the single-agent gate."""
    hyp = prop.get("hypothesis") or ""
    if _words(hyp) < MIN_HYPOTHESIS_WORDS:
        return f"{_words(hyp)} words, needs {MIN_HYPOTHESIS_WORDS}+"
    if _norm(hyp) in (_norm(prop.get("rationale")), _norm(prop.get("success_criterion"))):
        return "it repeats the label or the success criterion"
    return None


def compatibility(ctx: RunContext, config: AppConfig, versions: dict) -> Compatibility | None:
    if not ctx.ready:
        return None
    return Compatibility(
        dataset_fingerprint=ctx.dataset_fp,
        split_id=ctx.dev.split_id,
        feature_plan_id=ctx.plan.plan_id,
        seed=config.seed,
        versions=versions,
        n_folds=config.budget.cv_folds,
        task_spec_version=ctx.spec_version,
        task_spec_sha256=sha256_text(canonical_json(ctx.spec.model_dump(mode="json"))),
    )


def eligible_trials(store: RunStore, compat: Compatibility | None) -> list[Candidate]:
    if compat is None:
        return []
    return partition(store.trials(plan_id=compat.feature_plan_id), compat)[0]


def evidence_state(eligible: list[Candidate], plan_id: str | None) -> list[str]:
    """The evidence a results review is about: the completed trials of the current plan."""
    return [plan_id or "-", *sorted(c.trial_id for c in eligible)]


def comparisons(store: RunStore, eligible: list[Candidate]) -> list[dict]:
    """Successful compare_trials results whose two trials are both currently eligible."""
    ids = {c.trial_id for c in eligible}
    out = []
    for e in store.events(("tool_result",)):
        p = e["payload"]
        if p.get("tool") != "compare_trials" or not p.get("ok"):
            continue
        o = p.get("output") or {}
        if o.get("trial_a") in ids and o.get("trial_b") in ids:
            out.append({"comparison_id": e["event_id"], **o})
    return out


def latest_review(store: RunStore) -> dict | None:
    reviews = [e for e in store.events(("message",)) if e["message_type"] == "review_result"]
    return reviews[-1] if reviews else None


def review_is_current(store: RunStore, state: list[str]) -> dict | None:
    """The latest review_result given for exactly this evidence state, if any."""
    for e in reversed(store.events(("message",))):
        if e["message_type"] == "review_result" and e["payload"].get("evidence_state") == state:
            return e
    return None


def _cite_list(ids) -> str:
    return ", ".join(ids) if ids else "none"


# ----------------------------------------------------------------------------- rules


def check_review_request(store: RunStore, state: list[str]) -> None:
    prior = review_is_current(store, state)
    if prior is not None:
        p = prior["payload"]
        raise EvidenceRuleError(
            f"repeated request: a results review for exactly these trials "
            f"({_cite_list(state[1:])}) was already given at {prior['event_id']} (verdict "
            f"{p.get('verdict')}, best {p.get('best_trial') or 'none'}). No trial has completed "
            "since, so the answer cannot change; choose another action (stop, design another "
            "trial, or compare trials)"
        )


def check_approval(
    payload: dict, evidence: tuple[str, ...], proposal: dict, eligible: list[Candidate]
) -> None:
    pid = proposal["proposal_id"]
    prop = proposal["payload"]
    problem = hypothesis_problem(prop)
    if problem:
        raise EvidenceRuleError(
            f"cannot approve {pid}: its hypothesis is not a meaningful testable statement "
            f"({problem}); request a revision or reject instead"
        )
    if _words(payload.get("tests")) < MIN_TESTS_WORDS:
        raise EvidenceRuleError(
            f"an approval must state what {pid} tests (field 'tests', at least "
            f"{MIN_TESTS_WORDS} words)"
        )
    if not any(_words(r) >= MIN_REASON_WORDS for r in payload.get("reasons", [])):
        raise EvidenceRuleError(
            f"an approval needs at least one concrete reason of {MIN_REASON_WORDS}+ words"
        )
    if pid not in evidence and proposal.get("created_event_id") not in evidence:
        raise EvidenceRuleError(f"an approval must cite the proposal under review ({pid})")
    done = [c.trial_id for c in eligible]
    if done and not set(done) & set(evidence):
        raise EvidenceRuleError(
            f"an approval must cite at least one completed trial it was weighed against "
            f"(available: {_cite_list(done)})"
        )
    builds_on = prop.get("builds_on")
    if builds_on and builds_on not in evidence:
        raise EvidenceRuleError(f"{pid} builds on {builds_on}; the approval must cite it")


def check_review_result(
    payload: dict,
    evidence: tuple[str, ...],
    eligible: list[Candidate],
    comps: list[dict],
    *,
    tolerance: float,
    candidates_remaining: int,
) -> None:
    if not any(_words(r) >= MIN_REASON_WORDS for r in payload.get("reasons", [])):
        raise EvidenceRuleError(
            f"a results review needs at least one concrete reason of {MIN_REASON_WORDS}+ words"
        )
    has_candidate = any(not c.is_baseline for c in eligible)
    best = payload.get("best_trial")
    if has_candidate and len(eligible) >= 2:
        cid = payload.get("comparison_id")
        usable = {c["comparison_id"]: c for c in comps}
        if cid is None:
            raise EvidenceRuleError(
                "a results review must cite an engine-computed comparison (comparison_id); "
                + (
                    f"available: {_cite_list(list(usable))}"
                    if usable
                    else "none exists yet: call compare_trials first"
                )
            )
        comp = usable.get(cid)
        if comp is None:
            raise EvidenceRuleError(
                f"{cid} is not a comparison of current trials; available: "
                f"{_cite_list(list(usable))}"
            )
        kinds = {c.trial_id: c.is_baseline for c in eligible}
        if kinds[comp["trial_a"]] and kinds[comp["trial_b"]]:
            raise EvidenceRuleError(
                f"{cid} compares two baselines; cite a comparison that includes a candidate"
            )
        if best is None:
            raise EvidenceRuleError("a results review must name best_trial")
        if best not in evidence:
            raise EvidenceRuleError(f"cite the trial you name as best ({best}) in evidence")
    if best is not None and (why := claim_problem(best, eligible, tolerance)):
        raise EvidenceRuleError(f"contradicts the measured results: {why}")
    verdict = payload.get("verdict")
    if verdict == "high_variance" and not payload.get("requested_change"):
        raise EvidenceRuleError("a high_variance verdict must request a change")
    if verdict == "continue" and candidates_remaining <= 0:
        raise EvidenceRuleError("verdict 'continue' contradicts the budget: no candidate left")


def check_completion(
    payload: dict,
    evidence: tuple[str, ...],
    store: RunStore,
    eligible: list[Candidate],
    *,
    tolerance: float,
    decisions_remaining: int,
    needed_for_next: int,
) -> None:
    reason = payload["reason"]
    if not evidence:
        raise EvidenceRuleError("a stop must cite the evidence it rests on")
    reviews = [e for e in store.events(("message",)) if e["message_type"] == "review_result"]
    review_ids = {e["event_id"] for e in reviews}
    if reason == "insufficient_improvement":
        if any(not c.is_baseline for c in eligible) and not reviews:
            raise EvidenceRuleError(
                "insufficient_improvement is a judgement: ask the independent reviewer for a "
                "results review first (request_results_review)"
            )
        if reviews and not review_ids & set(evidence):
            raise EvidenceRuleError(
                f"cite the results review the stop rests on ({reviews[-1]['event_id']})"
            )
    if reason == "reviewer_recommended_stop" and not review_ids & set(evidence):
        raise EvidenceRuleError("reviewer_recommended_stop must cite the review_result")
    from experimentlab.orchestration.budget_rules import budget_stop_problem

    problem = budget_stop_problem(
        reason, remaining=decisions_remaining, needed_for_next=needed_for_next
    )
    if problem:
        raise EvidenceRuleError(problem)
    best = payload.get("best_trial")
    if best is not None and (why := claim_problem(best, eligible, tolerance)):
        raise EvidenceRuleError(f"contradicts the measured results: {why}")


def ranking_view(eligible: list[Candidate], tolerance: float) -> list[dict]:
    """Engine facts for agents: eligible trials by mean CV macro F1 (no holdout)."""
    from experimentlab.selection import defensible_best

    ok = set(defensible_best(eligible, tolerance))
    return [
        {
            "trial_id": c.trial_id,
            "kind": "baseline" if c.is_baseline else "candidate",
            "family": c.family,
            "mean_macro_f1": round(c.mean, 4),
            "std_macro_f1": round(c.std, 4),
            "may_be_named_best": c.trial_id in ok,
        }
        for c in rank(eligible)
    ]
