"""Deterministic final outputs built from verified records only: the input schema, the
experiment table (CSV), machine-readable results (JSON) and the Markdown report.

Facts (scores, rankings, budgets, selection, holdout metrics) come from the run database
and the finalization record. Agent summaries are quoted in a separate, clearly labelled
"unverified commentary" section and never feed a fact. No model is asked to write any part
of the report, and holdout results are never sent to an agent.
"""

from __future__ import annotations

import csv
import io
import json
import platform
from importlib import metadata

from experimentlab.contracts import TaskSpec
from experimentlab.orchestration.report import mode_note
from experimentlab.orchestration.store import RunStore
from experimentlab.selection import describe_spec

PARAM_KEYS = (
    "alpha",
    "class_weight",
    "n_estimators",
    "max_depth",
    "min_samples_leaf",
    "max_features",
)


def _f(x, nd: int = 4) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


# ----------------------------------------------------------------------------- schema


def input_schema(sealed, pipe) -> dict:
    drop = pipe.named_steps["drop_uninformative"]
    numeric = set(sealed.plan.numeric)
    neg, pos = sealed.dev.class_names
    return {
        "format": "experimentlab-input-schema-v1",
        "target_column": sealed.spec.target_column,
        "class_labels": [neg, pos],
        "positive_label": pos,
        "required_features": [
            {"name": c, "kind": "numeric" if c in numeric else "categorical"} for c in drop.kept_
        ],
        "unused_features": [{"name": c, "reason": why} for c, why in drop.dropped_.items()],
        "excluded_columns": dict(sealed.plan.excluded),
        "identifier_columns": list(sealed.spec.identifier_columns),
        "rules": {
            "column_order": "any; columns are selected by name",
            "missing_values": "allowed in every feature (imputed as in training)",
            "unseen_categories": "allowed (encoded as the infrequent bucket or all zeros)",
            "numeric_features": "must parse as numbers; otherwise the row set is rejected",
            "target_and_extra_columns": "ignored and reported, never used",
        },
    }


# ----------------------------------------------------------------------------- experiments


def experiment_rows(store: RunStore, selection: dict | None) -> list[dict]:
    """One row per trial (including stale and failed), with its hypothesis, reviewer
    decision, eligibility for selection and whether it was selected."""
    eligible = {e["trial_id"]: e for e in (selection or {}).get("eligible", [])}
    excluded = {e["trial_id"]: e["reason"] for e in (selection or {}).get("excluded", [])}
    chosen = (selection or {}).get("selected_trial_id")
    rows = []
    for t in store.trials(include_stale=True):
        r = t["result"] or {}
        spec = t["spec"]
        prop = store.proposal(t["proposal_id"]) if t["proposal_id"] else None
        review = (prop or {}).get("review") or {}
        params = {k: spec[k] for k in PARAM_KEYS if k in spec}
        if t["status"] == "completed" and t["stale"]:
            status = "invalidated (stale feature plan)"
        else:
            status = t["status"]
        rows.append(
            {
                "trial_id": t["trial_id"],
                "kind": "baseline" if t["is_baseline"] else "candidate",
                "family": spec["family"],
                "model": describe_spec(spec),
                "hyperparameters": json.dumps(params, sort_keys=True),
                "proposal_id": t["proposal_id"] or "",
                "hypothesis": (prop or {}).get("payload", {}).get("hypothesis", "")
                if prop
                else "fixed baseline",
                "rationale": (prop or {}).get("payload", {}).get("rationale", "") if prop else "",
                "status": status,
                "mean_cv_macro_f1": r.get("mean_macro_f1"),
                "std_cv_macro_f1": r.get("std_macro_f1"),
                "fold_macro_f1": json.dumps([round(f["macro_f1"], 6) for f in r.get("folds", [])]),
                "mean_cv_accuracy": r.get("mean_accuracy"),
                "fit_seconds": r.get("total_fit_seconds"),
                "reviewer_decision": (prop or {}).get("status", "") if prop else "",
                "reviewer_reasons": "; ".join(review.get("reasons", []))[:300],
                "eligible_for_selection": t["trial_id"] in eligible,
                "exclusion_reason": excluded.get(t["trial_id"], ""),
                "selected": t["trial_id"] == chosen,
                "failure_reason": (r.get("failure_reason") or "")[:200],
            }
        )
    return rows


def experiments_csv(rows: list[dict]) -> bytes:
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return buf.getvalue().encode("utf-8")


# ----------------------------------------------------------------------------- records


def environment_record(store: RunStore) -> dict:
    run_versions = json.loads(store.run_row()["versions_json"])
    extra = {}
    for pkg in ("joblib", "streamlit", "altair"):
        try:
            extra[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            extra[pkg] = None
    return {
        "python": platform.python_version(),
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "run_versions": run_versions,
        "other_packages": extra,
        "note": "Load model.joblib only with these library versions (pickle compatibility).",
    }


def _activity(store: RunStore) -> dict:
    msgs = store.events(("message",))
    by_sender: dict[str, int] = {}
    for e in msgs:
        by_sender[e["actor"]] = by_sender.get(e["actor"], 0) + 1
    attempts = store.attempts()
    return {
        "messages_by_sender": dict(sorted(by_sender.items())),
        "tool_calls": len(store.events(("tool_call",))),
        "decision_attempts": len(attempts),
        "rejected_decisions": len(store.events(("decision_rejected",))),
        "repairs": sum(1 for a in attempts if a["attempt_no"] > 0),
        "human_requests": len(store.human_requests()),
        "events": len(store.events()),
    }


def _commentary(store: RunStore) -> list[dict]:
    """Agent free text worth quoting; labelled unverified wherever it is shown."""
    out = []
    for e in store.events(("message",)):
        if e["message_type"] in ("review_result", "completion") or (
            e["message_type"] == "approval"
        ):
            out.append(
                {
                    "event_id": e["event_id"],
                    "agent": e["actor"],
                    "type": e["message_type"],
                    "text": e["summary"],
                }
            )
    return out


def results_record(store, selection, metrics, schema, meta, rows) -> dict:
    s = store.load_state()
    b = s.budget
    created = store.events(("run_created",))
    info = (created[0]["payload"] if created else {}) or {}
    out = {
        "run_id": s.run_id,
        "mode": s.mode,
        "model_info": info.get("model"),
        "status": s.status,
        "termination_reason": s.termination_reason,
        "termination_detail": s.termination_detail,
        "budget": b.model_dump(),
        "activity": _activity(store),
        "trials": rows,
        "selection": selection,
        "metrics": metrics,
        "input_schema": schema,
        "model_metadata": meta,
        "agent_commentary_unverified": _commentary(store),
    }
    if s.mode == "local":
        from experimentlab.llm.diagnostics import run_stats

        out["inference"] = run_stats(store)
    return out


# ----------------------------------------------------------------------------- markdown


def _limitations(store, spec, selection, metrics, schema) -> list[str]:
    hold = metrics["holdout"]
    cv = metrics["development_cv"]
    out = [
        f"The holdout has {hold['n_rows']} rows, so one row changes accuracy by "
        f"{100 / max(hold['n_rows'], 1):.1f} percentage points; the 95% bootstrap interval for "
        f"holdout macro F1 is {_f(hold['macro_f1_bootstrap_95'][0], 3)}-"
        f"{_f(hold['macro_f1_bootstrap_95'][1], 3)}.",
        f"Development CV used {cv['n_folds']} folds of {cv['development_rows']} rows; fold "
        f"standard deviation {_f(cv['std_macro_f1'])} indicates how much scores move with "
        "the split alone.",
        "Differences between models smaller than the fold standard deviation are not "
        "evidence that one model is better. No significance test was run.",
    ]
    minority = min(hold["positive_rate"], 1 - hold["positive_rate"])
    if minority < 0.3:
        out.append(
            f"Class imbalance: the minority class is {minority:.0%} of the holdout; accuracy is "
            "inflated by the majority class, so read macro F1 and per-class recall."
        )
    out.append(
        "The holdout comes from the same file and time as the training rows. Performance on "
        "data from another period, population or collection process may differ."
    )
    if spec.synthetic:
        out.append("The dataset is synthetic; results describe the generator, not real users.")
    if selection["warnings"]:
        out += selection["warnings"]
    if schema["unused_features"]:
        out.append(
            "Some planned features carried no information in the final training rows and are "
            "unused by the model (see Feature exclusions)."
        )
    if store.load_state().mode == "local":
        out.append(
            "Agent decisions came from a local language model. They were validated by the "
            "engine, but their summaries are unverified commentary."
        )
    return out


def build_final_report(store, selection, metrics, schema, meta, rows, files) -> str:
    s = store.load_state()
    b = s.budget
    spec = TaskSpec.model_validate_json(store.task_spec_row(s.task_spec_version)["spec_json"])
    hold, cv = metrics["holdout"], metrics["development_cv"]
    sel = selection["selected"]
    act = _activity(store)
    L: list[str] = [
        f"# ExperimentLab final report — run `{s.run_id}`",
        "",
        mode_note(store),
        "",
        "Everything in this report except the section *Agent commentary (unverified)* is "
        "rendered from engine records. Development cross-validation and holdout results are "
        "kept in separate sections.",
        "",
        "## 1. Task",
        "",
        f"- Dataset: `{spec.dataset_name}` (sha256 `{selection['dataset_fingerprint'][:16]}…`)"
        + (" — synthetic" if spec.synthetic else ""),
        f"- Target: `{spec.target_column}`; positive class `{schema['positive_label']}`; "
        "binary classification; objective: macro F1",
        f"- Prediction time: {spec.prediction_time}",
        f"- Rows independent: {spec.rows_independent}; time ordered: {spec.time_ordered}",
        "",
        "## 2. Data",
        "",
        f"- Development rows: {cv['development_rows']} (class counts "
        f"{json.dumps(cv.get('class_counts', {}), sort_keys=True)}); sealed holdout rows: "
        f"{hold['n_rows']} (stratified 20%, seed {meta['seed']})",
        f"- Features used by the model: {len(schema['required_features'])} "
        f"({sum(f['kind'] == 'numeric' for f in schema['required_features'])} numeric, "
        f"{sum(f['kind'] == 'categorical' for f in schema['required_features'])} categorical)",
        "",
        "### Data-quality findings",
        "",
        "| id | spec v | code | severity | column |",
        "| --- | --- | --- | --- | --- |",
    ]
    findings = store.findings()
    L += [
        f"| {f['finding_id']} | v{f['spec_version']} | {f['code']} | {f['severity']} | "
        f"{f['column_name'] or '—'} |"
        for f in findings
    ] or ["| — | — | none | — | — |"]
    L += ["", "### Feature exclusions", ""]
    L += [f"- `{c}` — {why}" for c, why in schema["excluded_columns"].items()] or [
        "- none declared in the task spec"
    ]
    L += [f"- `{u['name']}` — unused: {u['reason']}" for u in schema["unused_features"]]
    L += ["", "### Human decisions", ""]
    reqs = store.human_requests()
    L += [
        f"- {r['request_id']} [{r['status']}]: {json.dumps(r['answers'], sort_keys=True)}"
        for r in reqs
    ] or ["- none were needed"]
    for v in store.task_spec_versions():
        L.append(f"- task spec v{v['version']}: {v['reason']}")

    L += [
        "",
        "## 3. Execution",
        "",
        f"- Status {s.status}; termination reason `{s.termination_reason}`",
        f"- Agent messages by sender: {json.dumps(act['messages_by_sender'], sort_keys=True)}; "
        f"tool calls {act['tool_calls']}; decision calls {act['decision_attempts']}; rejected "
        f"decisions {act['rejected_decisions']}; repairs {act['repairs']}; human requests "
        f"{act['human_requests']}",
        f"- Budget used: decisions {b.decisions_used}/{b.decisions_limit}, candidate trials "
        f"{b.candidate_trials_used}/{b.candidate_trials_limit}, active time "
        f"{b.active_seconds:.1f} s of {b.wall_time_limit:.0f} s",
    ]
    counts = {
        st: sum(r["kind"] == "candidate" and r["status"] == st for r in rows)
        for st in ("completed", "failed", "interrupted")
    }
    L.append(
        f"- Candidate attempts: {counts['completed']} completed, {counts['failed']} failed, "
        f"{counts['interrupted']} interrupted"
    )
    if s.mode == "local":
        from experimentlab.llm.diagnostics import run_stats

        st = run_stats(store)
        L.append(
            f"- Inference: {st['attempts']} calls, first-attempt valid "
            f"{st['first_attempt_valid']}, "
            f"repairs succeeded {st['repairs_succeeded']}, tokens reported prompt "
            f"{st['prompt_tokens_reported']} / output {st['output_tokens_reported']} "
            f"({st['attempts_without_token_counts']} calls without counts; never estimated), "
            f"median latency {st['latency_ms_median']} ms, total inference "
            f"{st['inference_seconds_total']} s"
        )
    fit_total = sum(r["fit_seconds"] or 0 for r in rows)
    L.append(
        f"- Model fitting during CV: {fit_total:.2f} s in total; final refit "
        f"{meta['fit_seconds']:.2f} s"
    )

    L += [
        "",
        "## 4. Experiment history (development CV, macro F1)",
        "",
        "| trial | kind | model | mean ± sd | folds | status | reviewer | eligible |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        L.append(
            f"| {r['trial_id']}{' **selected**' if r['selected'] else ''} | {r['kind']} | "
            f"{r['model']} | {_f(r['mean_cv_macro_f1'])} ± {_f(r['std_cv_macro_f1'])} | "
            f"{r['fold_macro_f1']} | {r['status']} | {r['reviewer_decision'] or '—'} | "
            f"{'yes' if r['eligible_for_selection'] else r['exclusion_reason'] or 'no'} |"
        )
    hyps = [r for r in rows if r["kind"] == "candidate" and r["hypothesis"]]
    if hyps:
        L += ["", "### Candidate hypotheses (as proposed by the designer)", ""]
        L += [f"- {r['trial_id']} ({r['proposal_id']}): {r['hypothesis']}" for r in hyps]
    reviews = [e for e in store.events(("message",)) if e["message_type"] == "review_result"]
    L += ["", "### Reviewer results verdicts", ""]
    L += [
        f"- {e['event_id']}: verdict `{e['payload'].get('verdict')}`, best "
        f"{e['payload'].get('best_trial') or '—'}, comparison "
        f"{e['payload'].get('comparison_id') or '—'}"
        for e in reviews
    ] or ["- none"]

    L += [
        "",
        "## 5. Model selection (development CV only)",
        "",
        f"Rule `{selection['rule_version']}`: {selection['criteria']}",
        "",
        f"- **Selected: {selection['selected_trial_id']}** — {selection['selected_description']}",
        f"- Mean CV macro F1 {_f(sel['mean_macro_f1'])} ± {_f(sel['std_macro_f1'])} (folds "
        f"{', '.join(_f(x) for x in sel['fold_macro_f1'])})",
        f"- Tie-breaking: {selection['tie_breaking']}",
    ]
    rec = selection.get("agent_recommendation")
    if rec:
        L.append(
            f"- Agent recommendation at stop: {rec['trial_id']} ({rec['by']}, "
            f"{rec['source_event']}) — "
            + ("agrees with" if rec["agrees_with_selection"] else "differs from")
            + " the deterministic selection, which is the one used."
        )
    L += [f"- Excluded: {e['trial_id']} — {e['reason']}" for e in selection["excluded"]]
    L += [f"- Warning: {w}" for w in selection["warnings"]]
    L += [
        "",
        "| baseline | baseline CV mean | selected - baseline | per-fold differences |",
        "| --- | --- | --- | --- |",
    ]
    for c in selection["baseline_comparison"]:
        L.append(
            f"| {c['baseline_trial_id']} ({c['family']}) | {_f(c['baseline_mean_macro_f1'])} | "
            f"{c['selected_minus_baseline']:+.4f} | {c['per_fold_differences']} |"
        )

    cm = hold["confusion_matrix"]
    neg, pos = cm["labels"]
    L += [
        "",
        "## 6. Final holdout evaluation (scored once, after the selection was locked)",
        "",
        "| metric | development CV (mean ± sd) | holdout |",
        "| --- | --- | --- |",
        f"| macro F1 | {_f(cv['mean_macro_f1'])} ± {_f(cv['std_macro_f1'])} | "
        f"{_f(hold['macro_f1'])} (95% bootstrap {_f(hold['macro_f1_bootstrap_95'][0], 3)}-"
        f"{_f(hold['macro_f1_bootstrap_95'][1], 3)}) |",
        f"| accuracy | {_f(cv['mean_accuracy'])} | {_f(hold['accuracy'])} |",
        f"| balanced accuracy | — | {_f(hold['balanced_accuracy'])} |",
        f"| ROC-AUC (positive `{pos}`) | — | {_f(hold['roc_auc'])} |",
        f"| average precision | — | {_f(hold['average_precision'])} |",
        "",
        f"Holdout - CV macro F1: {metrics['holdout_minus_cv_macro_f1']:+.4f}.",
        "",
        "| class | precision | recall | F1 | support |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, m in hold["per_class"].items():
        L.append(
            f"| {name}{' (positive)' if name == pos else ''} | {_f(m['precision'])} | "
            f"{_f(m['recall'])} | {_f(m['f1'])} | {m['support']} |"
        )
    mat = cm["matrix"]
    L += [
        "",
        "Confusion matrix (rows = true class, columns = predicted class):",
        "",
        f"| true \\ predicted | {neg} | {pos} |",
        "| --- | --- | --- |",
        f"| {neg} | {mat[0][0]} | {mat[0][1]} |",
        f"| {pos} | {mat[1][0]} | {mat[1][1]} |",
    ]
    if hold["undefined"]:
        L += [
            "",
            "Undefined or degenerate metrics: " + json.dumps(hold["undefined"], sort_keys=True),
        ]

    L += ["", "## 7. Limitations", ""]
    L += [f"- {x}" for x in _limitations(store, spec, selection, metrics, schema)]

    L += [
        "",
        "## 8. Reproduction",
        "",
        "```bash",
        "uv sync --frozen",
        f"uv run experimentlab run report {s.run_id}        # run report (CV only)",
        f"uv run experimentlab run results {s.run_id}       # stored final results",
        f"uv run experimentlab predict --run-id {s.run_id} --input new.csv "
        "--output predictions.csv",
        "```",
        "",
        f"The exported pipeline was refit on all development rows with seed {meta['seed']} and "
        f"library versions {json.dumps(meta['versions'], sort_keys=True)}.",
        "",
        "## 9. Agent commentary (unverified)",
        "",
        "Free text written by the agents. It was not checked for factual accuracy and does not "
        "determine any number or the selected model.",
        "",
    ]
    L += [
        f"- {c['event_id']} {c['agent']} ({c['type']}): “{c['text']}”" for c in _commentary(store)
    ] or ["- none"]
    L += ["", "## 10. Artifacts", "", "Hashes are in `manifest.json`.", ""]
    L += [f"- `{f}`" for f in files]
    return "\n".join(L) + "\n"
