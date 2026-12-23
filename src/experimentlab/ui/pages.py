"""ExperimentLab dashboard pages (Streamlit). Launched through ``ui/app.py`` by
``experimentlab ui`` (127.0.0.1 only).

Every action goes through the same services as the CLI: ``create_run``, ``jobs.submit``
(background worker), ``pause_run``, ``cancel_run``, ``answer_request``, ``recommend``,
``finalize_run`` (via a worker job) and ``predict``. The page itself never trains, scores
or loads a model from a user-supplied path. Long work runs in a detached worker process,
so page reruns, refreshes and closed tabs cannot start duplicate jobs (see ``jobs.py``).
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import streamlit as st

from experimentlab import jobs
from experimentlab.config import ConfigError, load_config, validate_config
from experimentlab.orchestration.service import (
    RunError,
    answer_request,
    cancel_run,
    create_run,
    open_store,
    pause_run,
    pending_questions,
)
from experimentlab.ui import charts
from experimentlab.ui import data as vm

# ============================================================================ setup

STATUS_TEXT = {
    "CREATED": "Created, not started",
    "VALIDATING": "Validating the task",
    "RUNNING": "Running",
    "WAITING_FOR_HUMAN": "Waiting for your answer",
    "PAUSED": "Paused",
    "COMPLETED": "Completed",
    "FAILED": "Failed",
    "CANCELLED": "Cancelled",
}


@st.cache_resource
def _base_config():
    path = os.environ.get("EXPERIMENTLAB_CONFIG")
    config = load_config(path) if path else load_config(None)
    runs = os.environ.get("EXPERIMENTLAB_RUNS_DIR")
    if runs:
        config = config.model_copy(update={"runs_dir": Path(runs)})
    return config


CFG = _base_config()


@contextmanager
def store_for(run_id: str):
    store = open_store(CFG, run_id)
    try:
        yield store
    finally:
        store.close()


def request_id(action: str, run_id: str) -> str:
    """One id per click: kept in the session until the job exists, so a rerun of the same
    click maps to the same job (jobs.submit dedupes on it)."""
    key = f"req::{action}::{run_id}"
    if key not in st.session_state:
        st.session_state[key] = jobs.new_request_id()
    return st.session_state[key]


def clear_request(action: str, run_id: str) -> None:
    st.session_state.pop(f"req::{action}::{run_id}", None)


def submit_job(kind: str, run_id: str, action: str, options: dict | None = None) -> bool:
    try:
        job = jobs.submit(CFG, kind, run_id, request_id(action, run_id), options=options)
    except jobs.JobConflict as exc:
        st.warning(f"Not started: {exc}.")
        return False
    except (RunError, ValueError) as exc:
        st.error(str(exc))
        return False
    clear_request(action, run_id)
    st.session_state["run_id"] = run_id
    if job["created"]:
        st.toast(f"{kind.capitalize()} job {job['job_id']} started")
    return True


def pick_run(label: str = "Run", *, only=None, key: str = "run_pick") -> str | None:
    ids = vm.run_ids(CFG)
    if only is not None:
        ids = [r for r in ids if only(r)]
    if not ids:
        st.info("No runs yet. Start one on the New experiment page.")
        return None
    linked = st.query_params.get("run")
    current = st.session_state.get("run_id")
    if linked in ids and f"linked::{key}" not in st.session_state:
        st.session_state[f"linked::{key}"] = True  # a ?run=<id> link selects once
        current = linked
    index = ids.index(current) if current in ids else 0
    chosen = st.selectbox(label, ids, index=index, key=key)
    st.session_state["run_id"] = chosen
    return chosen


def fmt(x, nd=4):
    return "n/a" if x is None or (isinstance(x, float) and pd.isna(x)) else f"{x:.{nd}f}"


def run_active_job(run_id: str) -> dict | None:
    return next(
        (j for j in jobs.list_jobs(CFG, run_id, limit=5) if j["status"] in jobs.ACTIVE), None
    )


def show_chart(chart) -> None:
    """Charts carry their own styling (charts.py); Streamlit's chart theme is off so the
    spec's colours and height are used as written."""
    h = getattr(chart, "height", None)
    st.altair_chart(
        chart, width="stretch", height=h if isinstance(h, int) else "content", theme=None
    )


def kv_table(d: dict) -> pd.DataFrame:
    rows = []
    for k, v in d.items():
        if isinstance(v, (dict, list)):
            v = json.dumps(v, default=str)
            v = v if len(v) <= 300 else v[:300] + "..."
        rows.append({"field": k, "value": str(v)})
    return pd.DataFrame(rows)


# ============================================================================ sidebar


def sidebar() -> None:
    with st.sidebar:
        st.markdown("**ExperimentLab**  \nLocal multi-agent ML experimentation")
        active = jobs.active_jobs(CFG)
        if active:
            j = active[0]
            st.markdown(f"Active job: **{j['kind']}** of `{j['run_id']}` ({j['status']})")
        else:
            st.caption("No background job running.")
        st.caption(
            f"Runs folder: `{CFG.runs_dir}`  \nRuns on this machine only; nothing is sent "
            "to external services."
        )


# ============================================================================ pages


def page_overview() -> None:
    st.title("Overview")
    st.caption(
        "Supply a tabular CSV and a binary target. Four agents (supervisor, data auditor, "
        "experiment designer, independent reviewer) plan and challenge experiments; the "
        "engine trains, scores with development cross-validation and enforces budgets. "
        "The sealed holdout is scored once, only when you finalize."
    )
    table = vm.runs_table(CFG)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Runs", len(table))
    c2.metric(
        "Finalized",
        int((table["finalization"] == "finalized").sum()) if "finalization" in table else 0,
    )
    c3.metric("Active jobs", len(jobs.active_jobs(CFG)))
    c4.metric("Local-model runs", int((table["mode"] == "local").sum()) if "mode" in table else 0)
    st.subheader("Recent runs")
    if table.empty:
        st.info("No runs yet. Use New experiment to start one.")
    else:
        st.dataframe(
            table[
                [
                    "run_id",
                    "dataset",
                    "mode",
                    "status",
                    "stop_reason",
                    "best_cv_macro_f1",
                    "finalization",
                    "created",
                ]
            ].head(15),
            hide_index=True,
            width="stretch",
            column_config={
                "best_cv_macro_f1": st.column_config.NumberColumn("best CV macro F1", format="%.4f")
            },
        )
    st.subheader("Modes")
    st.markdown(
        "- **Scripted**: deterministic decision rules. Reproducible and offline; not an LLM "
        "evaluation.\n"
        "- **Local model**: one model served by Ollama on 127.0.0.1 makes every agent "
        "decision, sequentially, through a JSON schema. The engine validates each decision "
        "and remains the source of truth for scores, rankings and budgets."
    )


# ----------------------------------------------------------------------------- new


def page_new() -> None:
    st.title("New experiment")
    st.info(
        "Supported: binary classification on independent rows (no time order, no shared "
        "entities), numeric and categorical features, objective macro F1. Time series, "
        "grouped data, regression and multi-label tasks are refused with guidance."
    )
    source = st.radio(
        "Data source", ["Built-in demo", "Upload a CSV"], horizontal=True, key="src_kind"
    )
    demo = None
    path: Path | None = None
    if source == "Built-in demo":
        demos = vm.demo_datasets(CFG)
        key = st.selectbox(
            "Demo dataset", list(demos), format_func=lambda k: demos[k].label, key="demo_key"
        )
        demo = demos[key]
        (st.warning if demo.controlled else st.caption)(demo.note)
        path = demo.csv
    else:
        up = st.file_uploader(
            f"CSV file (up to {CFG.data.max_file_mb:g} MB)", type=["csv"], key="upload"
        )
        if up is not None:
            try:
                path = vm.save_upload(CFG, up.name, up.getvalue())
            except vm.UploadError as exc:
                st.error(str(exc))
                return
    if path is None:
        return

    from experimentlab.data.loader import DataValidationError, load_csv

    try:
        ds = load_csv(path, CFG.data)
    except DataValidationError as exc:
        st.error(f"{exc.issue.message}. {exc.issue.guidance}")
        return
    frame = ds.frame
    st.subheader("Preview")
    st.caption(f"{len(frame)} rows, {frame.shape[1]} columns. First 20 rows:")
    st.dataframe(frame.head(20), width="stretch")
    with st.expander("Column types, missing values and distinct counts"):
        st.dataframe(vm.column_summary(frame), hide_index=True, width="stretch")

    spec0 = demo.spec if demo else None
    cols = list(frame.columns)
    st.subheader("Confirm the task")
    with st.form("task_form"):
        c1, c2 = st.columns(2)
        name = c1.text_input(
            "Dataset name",
            value=spec0.dataset_name if spec0 else Path(path).stem,
        )
        target = c2.selectbox(
            "Target column",
            cols,
            index=cols.index(spec0.target_column) if spec0 else len(cols) - 1,
        )
        labels = [str(v) for v in frame[target].dropna().unique()[:20]]
        default_pos = str(spec0.positive_label) if spec0 else (labels[-1] if labels else "")
        positive = c1.selectbox(
            "Positive class",
            labels,
            index=labels.index(default_pos) if default_pos in labels else 0,
            help="The class treated as 'positive' in per-class metrics.",
        )
        when = c2.text_input(
            "When is a prediction made?",
            value=spec0.prediction_time if spec0 else "",
            placeholder="e.g. at the start of the billing month",
        )
        others = [c for c in cols if c != target]
        ids = st.multiselect(
            "Identifier columns (never used as features)",
            others,
            default=[c for c in (spec0.identifier_columns if spec0 else ()) if c in others],
        )
        unavailable = st.multiselect(
            "Columns not known at prediction time (excluded)",
            others,
            default=[c for c in (spec0.unavailable_at_prediction if spec0 else ()) if c in others],
        )
        excluded = st.multiselect(
            "Other columns to exclude",
            others,
            default=[c for c in (spec0.excluded_columns if spec0 else ()) if c in others],
        )
        c3, c4 = st.columns(2)
        independent = c3.radio(
            "Do rows describe independent entities (no entity appears in several rows)?",
            ["Yes", "No"],
            index=0 if (spec0 is None or spec0.rows_independent) else 1,
            horizontal=True,
        )
        ordered = c4.radio(
            "Does time order matter for splitting?",
            ["No", "Yes"],
            index=1 if (spec0 is not None and spec0.time_ordered) else 0,
            horizontal=True,
        )
        st.markdown("**Mode and budget**")
        c5, c6, c7, c8 = st.columns(4)
        mode = c5.selectbox("Mode", ["scripted", "local"], format_func=str.capitalize)
        candidates = c6.number_input(
            "Candidate trials", 1, 10, value=min(CFG.budget.candidate_trials, 10)
        )
        decisions = c7.number_input(
            "Decision calls", 8, 60, value=min(max(CFG.budget.decision_calls, 8), 60)
        )
        minutes = c8.number_input(
            "Wall-time limit (min)", 1, 120, value=max(1, CFG.budget.wall_time_seconds // 60)
        )
        model = st.text_input(
            "Local model (Ollama tag; local mode only)",
            value=CFG.ollama.model or "qwen2.5:7b",
            help="Must already be installed (`ollama list`). Nothing is downloaded.",
        )
        confirmed = st.checkbox(
            "I confirm the target, prediction time, excluded columns and row independence."
        )
        go = st.form_submit_button("Check and start", type="primary")
    if not go:
        return
    if not confirmed:
        st.error("Confirm the task description first.")
        return
    try:
        spec = vm.build_task_spec(
            {
                "dataset_name": name,
                "target_column": target,
                "positive_label": _label_value(frame[target], positive),
                "prediction_time": when,
                "identifier_columns": ids,
                "unavailable_at_prediction": unavailable,
                "excluded_columns": excluded,
                "rows_independent": independent == "Yes",
                "time_ordered": ordered == "Yes",
                "synthetic": bool(spec0.synthetic) if spec0 else False,
                "notes": spec0.notes if spec0 else "uploaded through the dashboard",
            }
        )
    except ValueError as exc:
        st.error(f"Task description is not valid: {exc}")
        return
    raw = CFG.model_dump(mode="json")
    raw["mode"] = mode
    raw["budget"] |= {
        "candidate_trials": int(candidates),
        "decision_calls": int(decisions),
        "wall_time_seconds": int(minutes) * 60,
    }
    if mode == "local":
        raw["ollama"]["model"] = model.strip()
    try:
        run_config = validate_config(raw, "dashboard settings")
    except ConfigError as exc:
        st.error(str(exc))
        return
    from experimentlab.service import validate_task

    _, report = validate_task(path, spec, run_config)
    blocking = [i for i in report.issues if i.severity == "error"]
    if blocking:
        st.error("The task cannot run as described:")
        for i in blocking:
            st.markdown(f"- **{i.code}** {i.message}  \n  {i.guidance}")
        return
    for i in report.issues:
        if i.severity == "clarify":
            st.warning(
                f"Needs your decision during the run: {i.message} (the run will pause and ask)"
            )
    task_path = vm.write_task_file(CFG, spec)
    try:
        run_id = create_run(path, task_path, run_config)
    except (RunError, ValueError) as exc:
        st.error(f"Could not create the run: {exc}")
        return
    if submit_job("run", run_id, f"start::{run_id}"):
        st.success(f"Run `{run_id}` created and started in the background.")
        if "workspace" in PAGES:
            st.page_link(PAGES["workspace"], label="Open the live agent workspace")


def _label_value(series: pd.Series, text: str):
    for v in series.dropna().unique():
        if str(v) == text:
            return v.item() if hasattr(v, "item") else v
    return text


# ----------------------------------------------------------------------------- workspace


def page_workspace() -> None:
    st.title("Live agent workspace")
    run_id = pick_run(key="ws_run")
    if run_id is None:
        return
    active = run_active_job(run_id) is not None

    @st.fragment(run_every=CFG.dashboard.poll_seconds if active else None)
    def live():
        job = run_active_job(run_id)
        if active and job is None:
            st.rerun()  # the job ended: one full rerun, then polling stops
        with store_for(run_id) as store:
            _workspace_body(store, run_id, job)

    live()


def _workspace_body(store, run_id: str, job: dict | None) -> None:
    s = store.load_state()
    b = s.budget
    summary = vm.run_summary(store)
    mode_text = (
        "Scripted (deterministic rules, no LLM)"
        if s.mode == "scripted"
        else (f"Local model: {summary['model']}")
    )
    st.markdown(
        f"**{STATUS_TEXT.get(s.status, s.status)}** · stage {s.stage.lower()} · {mode_text}"
        + (f" · stopped: {s.termination_reason}" if s.termination_reason else "")
    )
    if s.termination_detail:
        st.caption(s.termination_detail)
    if s.pause_reason and s.status in ("PAUSED", "WAITING_FOR_HUMAN"):
        st.caption(f"Paused: {s.pause_reason}")

    _controls(store, run_id, s, job)

    c = st.columns(5)
    c[0].metric("Decisions", f"{b.decisions_used}/{b.decisions_limit}")
    c[1].metric("Candidate trials", f"{b.candidate_trials_used}/{b.candidate_trials_limit}")
    c[2].metric("Invalid decisions", f"{b.invalid_decisions}/{b.invalid_limit}")
    c[3].metric("Active time", f"{b.active_seconds:.0f} s")
    c[4].metric("Best CV macro F1", fmt(summary["best_cv_macro_f1"]))
    st.progress(min(1.0, b.decisions_used / max(1, b.decisions_limit)), "decision budget used")

    st.subheader("Agents")
    cards = st.columns(4)
    for col, a in zip(cards, vm.agent_states(store, job is not None), strict=True):
        with col.container(border=True):
            st.markdown(f"**{a['label']}**  \n{a['status']}")
            st.caption(a["duty"])
            n = a["actions"]
            st.markdown(f"{n} action{'s' if n != 1 else ''} · {a['messages_received']} received")
            st.caption(f"Last: {a['last_summary'][:160]}")

    hand = vm.handoffs(store)
    if not hand.empty:
        st.subheader("Handoffs")
        st.caption(
            "Each dot is a message or tool call in its sender's lane; the line joins it to "
            "the recipient. Hover for the content."
        )
        lanes = [vm.LANE_LABELS[k] for k in vm.LANES]
        show_chart(charts.handoff_lanes(hand, lanes))

    if s.mode == "local":
        from experimentlab.llm.diagnostics import run_stats

        st.subheader("Inference")
        rs = run_stats(store)
        c = st.columns(5)
        c[0].metric("Model calls", rs["attempts"])
        c[1].metric("First attempt valid", rs["first_attempt_valid"])
        c[2].metric("Repairs that worked", rs["repairs_succeeded"])
        c[3].metric("Median latency", f"{(rs['latency_ms_median'] or 0) / 1000:.1f} s")
        tok = (rs["prompt_tokens_reported"] or 0) + (rs["output_tokens_reported"] or 0)
        c[4].metric("Tokens (reported)", tok if rs["prompt_tokens_reported"] is not None else "n/a")

    _timeline(store)

    rej = vm.rejected_decisions(store)
    if not rej.empty:
        with st.expander(f"Rejected proposals and invalid decisions ({len(rej)})"):
            st.dataframe(rej, hide_index=True, width="stretch")


def _controls(store, run_id: str, s, job: dict | None) -> None:
    terminal = vm.is_terminal(s.status)
    if job is not None:
        st.info(
            f"Background job {job['job_id']} is {job['status']} (started "
            f"{job['started_utc'] or job['created_utc']}). This page refreshes every "
            f"{CFG.dashboard.poll_seconds:g} s while it runs."
        )
    last = next(iter(jobs.list_jobs(CFG, run_id, limit=1)), None)
    if job is None and last and last["status"] in ("failed", "abandoned"):
        st.error(
            f"The last background job {last['status']}: {last['error'] or 'no detail'}."
            + (" Resume to continue from the last checkpoint." if not terminal else "")
        )
        with st.expander("Worker log (last lines)"):
            st.code(jobs.log_tail(CFG, run_id) or "(empty)", language=None)

    if s.status == "WAITING_FOR_HUMAN":
        _questions(run_id)
        return
    if terminal:
        return
    c1, _, c3 = st.columns(3)
    if job is None:
        label = "Start" if s.status == "CREATED" else "Resume"
        if c1.button(label, type="primary", key=f"resume-{run_id}") and submit_job(
            "run", run_id, "resume"
        ):
            st.rerun()
    elif c1.button("Pause", key=f"pause-{run_id}"):
        st.toast(pause_run(CFG, run_id))
    if c3.button("Cancel run", key=f"cancel-{run_id}"):
        st.session_state[f"confirm-cancel-{run_id}"] = True
    if st.session_state.get(f"confirm-cancel-{run_id}"):
        st.warning("Cancel ends the run for good (completed trials are kept).")
        if st.button("Yes, cancel the run", key=f"cancel-yes-{run_id}"):
            st.session_state.pop(f"confirm-cancel-{run_id}")
            st.toast(cancel_run(CFG, run_id))
            st.rerun()


def _questions(run_id: str) -> None:
    qs = pending_questions(CFG, run_id)
    if not qs:
        return
    st.warning("The run is paused until you answer. Your answer is saved before it resumes.")
    with st.form(f"answer-{run_id}"):
        answers = {}
        for q in qs:
            st.markdown(f"**Column `{q['column']}`** ({q['code'].replace('_', ' ')})")
            st.markdown(q["explanation"])
            answers[q["finding_id"]] = st.radio(
                "Your decision",
                q["choices"],
                key=f"ans-{q['finding_id']}",
                format_func=lambda c: c.replace("_", " "),
            )
        go = st.form_submit_button("Save answer and resume", type="primary")
    if go:
        try:
            version = answer_request(CFG, run_id, qs[0]["request_id"], answers)
        except RunError as exc:
            st.error(str(exc))
            return
        st.success(f"Saved as task spec v{version}.")
        if submit_job("run", run_id, f"answer::{qs[0]['request_id']}"):
            st.rerun()


def _timeline(store) -> None:
    tl = vm.timeline(store)
    if tl.empty:
        return
    st.subheader("Timeline")
    c1, c2 = st.columns(2)
    who = c1.multiselect(
        "Participants",
        list(vm.LANES),
        default=list(vm.LANES),
        format_func=lambda k: vm.LANE_LABELS[k],
        key="tl_who",
    )
    types = sorted(tl["type"].unique())
    kind = c2.multiselect("Event types", types, default=types, key="tl_types")
    view = tl[tl["from"].isin(who) & tl["type"].isin(kind)]
    st.dataframe(
        view[["seq", "time", "from", "to", "type", "summary", "evidence"]],
        hide_index=True,
        width="stretch",
        height=360,
    )
    if not view.empty:
        pick = st.selectbox(
            "Inspect event",
            view["seq"].tolist()[::-1],
            format_func=lambda q: f"#{q} {tl.loc[tl['seq'] == q, 'summary'].iloc[0][:90]}",
            key="tl_pick",
        )
        e = tl[tl["seq"] == pick].iloc[0]
        details = vm.event_details(e)
        st.dataframe(kv_table(details), hide_index=True, width="stretch")
        with st.expander("Raw payload (JSON)"):
            st.json(e["payload"], expanded=False)


# ----------------------------------------------------------------------------- compare


def page_compare() -> None:
    st.title("Experiment comparison")
    run_id = pick_run(key="cmp_run")
    if run_id is None:
        return
    with store_for(run_id) as store:
        trials = vm.trials_frame(store)
    if trials.empty:
        st.info("No trials yet.")
        return
    focus = None
    try:
        from experimentlab.finalization.service import recommend

        rec = recommend(CFG, run_id)
        focus = rec["selected_trial_id"]
        st.markdown(
            f"Highlighted: **{focus}**, the trial the predeclared rule selects from "
            f"development CV ({rec['rule_version']}). {rec['tie_breaking']}"
        )
    except Exception as exc:  # no eligible trial yet, or data changed
        st.caption(f"No CV selection yet: {exc}")
    st.dataframe(
        trials.drop(columns=["folds"]),
        hide_index=True,
        width="stretch",
        column_config={
            "mean_cv_macro_f1": st.column_config.NumberColumn("mean CV macro F1", format="%.4f"),
            "fold_sd": st.column_config.NumberColumn("fold sd", format="%.4f"),
            "fit_seconds": st.column_config.NumberColumn("fit time (s)", format="%.2f"),
        },
    )
    done = trials[trials["status"] == "completed"]
    if done.empty:
        return
    st.subheader("Mean development-CV macro F1")
    st.caption("Bars: mean over folds. Whiskers: plus or minus one fold standard deviation.")
    show_chart(charts.cv_bars(trials, focus))
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Fold variability")
        st.caption("Dots: each fold's score. Tick: the trial's mean.")
        show_chart(charts.fold_dots(vm.fold_long(done), done, focus))
    with c2:
        st.subheader("Best so far")
        st.caption("Best mean CV macro F1 after each completed trial; grey dots: each trial.")
        show_chart(charts.best_so_far(vm.best_so_far(trials)))
    st.subheader("Training time against score")
    show_chart(charts.time_vs_score(trials, focus))


# ----------------------------------------------------------------------------- results


def page_results() -> None:
    from experimentlab.finalization.service import finalization_status, recommend

    st.title("Final results and export")
    run_id = pick_run(key="res_run")
    if run_id is None:
        return
    with store_for(run_id) as store:
        s = store.load_state()
    fin = finalization_status(CFG, run_id)
    job = run_active_job(run_id)

    @st.fragment(run_every=CFG.dashboard.poll_seconds if job else None)
    def watch():
        if job and run_active_job(run_id) is None:
            st.rerun()
        if job:
            st.info(f"Finalization job {job['job_id']} is {job['status']}...")

    watch()

    if fin is None or fin["status"] != "finalized":
        if not vm.is_terminal(s.status):
            st.info(
                f"The run is {STATUS_TEXT.get(s.status, s.status).lower()}. Finalize after it "
                "has stopped."
            )
            return
        try:
            rec = recommend(CFG, run_id)
        except Exception as exc:
            st.error(f"No model can be selected: {exc}")
            return
        st.subheader("Selection from development CV (not yet locked)")
        st.markdown(f"**{rec['selected_trial_id']}**: {rec['selected_description']}")
        st.caption(rec["tie_breaking"])
        if rec.get("agent_recommendation"):
            a = rec["agent_recommendation"]
            st.caption(
                f"Agents' recommendation (unverified commentary): {a['trial_id']} — "
                + ("agrees" if a["agrees_with_selection"] else "differs; the rule decides")
            )
        for w in rec["warnings"]:
            st.warning(w)
        st.dataframe(
            pd.DataFrame(rec["eligible"])[
                ["trial_id", "kind", "family", "mean_macro_f1", "std_macro_f1"]
            ],
            hide_index=True,
            width="stretch",
        )
        if fin is not None and fin["status"] == "failed":
            st.error(f"Finalization failed at {fin['failed_stage']}: {fin['error']}")
        st.markdown(
            "Finalizing locks this selection, refits it on all development rows, scores the "
            "sealed holdout **once** and exports a verified bundle. It cannot be undone, and "
            "no further experiments can run on this run afterwards."
        )
        ok = st.checkbox("I understand; score the holdout once.", key=f"fin-ok-{run_id}")
        recover = fin is not None and fin["status"] != "finalized"
        label = "Recover finalization" if recover else "Finalize"
        if st.button(label, type="primary", disabled=not ok or job is not None) and submit_job(
            "finalize", run_id, "finalize", {"recover": recover}
        ):
            st.rerun()
        return
    _final_view(run_id, fin)


def _final_view(run_id: str, fin: dict) -> None:
    sel, m = fin["selection"], fin["metrics"]
    cv, h = m["development_cv"], m["holdout"]
    st.markdown(f"Selected **{sel['selected_trial_id']}**: {sel['selected_description']}")
    st.caption(sel["tie_breaking"])
    for w in sel.get("warnings", []):
        st.warning(w)
    integrity = fin.get("integrity") or {}
    if integrity.get("ok"):
        st.caption(f"Bundle verified against its manifest (sha256 {fin['manifest_sha256'][:12]}…).")
    else:
        st.error("Bundle verification FAILED: " + "; ".join(integrity.get("problems", [])))

    st.subheader("Development cross-validation (used for selection)")
    c = st.columns(4)
    c[0].metric("Mean CV macro F1", fmt(cv["mean_macro_f1"]))
    c[1].metric("Fold sd", fmt(cv["std_macro_f1"]))
    c[2].metric("Folds", cv["n_folds"])
    c[3].metric("Development rows", cv["development_rows"])

    st.subheader("Sealed holdout (scored once, after the selection was locked)")
    c = st.columns(5)
    c[0].metric("Macro F1", fmt(h["macro_f1"]))
    c[1].metric("Accuracy", fmt(h["accuracy"]))
    c[2].metric("Balanced accuracy", fmt(h["balanced_accuracy"]))
    c[3].metric("ROC-AUC", fmt(h["roc_auc"]))
    c[4].metric("Average precision", fmt(h["average_precision"]))
    lo, hi = h["macro_f1_bootstrap_95"]
    st.caption(
        f"Holdout minus CV macro F1: {m['holdout_minus_cv_macro_f1']:+.4f}. Holdout rows: "
        f"{h['n_rows']}. Bootstrap 95% interval for holdout macro F1: {lo:.3f} to {hi:.3f} "
        "(describes sampling noise only). No threshold was tuned."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Confusion matrix**")
        show_chart(charts.confusion(h["confusion_matrix"]))
    with c2:
        st.markdown("**Per class**")
        per = pd.DataFrame(h["per_class"]).T.reset_index(names="class")
        st.dataframe(
            per[["class", "precision", "recall", "f1", "support"]],
            hide_index=True,
            width="stretch",
            column_config={
                k: st.column_config.NumberColumn(k, format="%.4f")
                for k in ("precision", "recall", "f1")
            },
        )
    for k, v in (h.get("undefined") or {}).items():
        st.caption(f"{k}: {v}")
    st.caption(
        f"Fits: {fin['fits']}. Holdout evaluations started {fin['holdout_evaluations_started']}, "
        f"completed {fin['holdout_evaluations_completed']}."
    )

    st.subheader("Downloads")
    try:
        st.download_button(
            "Download the full bundle (.zip)",
            vm.bundle_zip(CFG, run_id),
            file_name=f"{run_id}-artifacts.zip",
            mime="application/zip",
            type="primary",
        )
        files = sorted((fin.get("integrity") or {}).get("files", {}))
        cols = st.columns(3)
        for i, name in enumerate(f for f in files if f != "model.joblib"):
            cols[i % 3].download_button(
                name,
                vm.artifact_bytes(CFG, run_id, name),
                file_name=name,
                key=f"dl-{name}",
            )
        with st.expander("Report preview"):
            st.markdown(vm.artifact_bytes(CFG, run_id, "report.md").decode("utf-8"))
    except RunError as exc:
        st.error(str(exc))


# ----------------------------------------------------------------------------- predict


def page_predict() -> None:
    from experimentlab.predict import (
        PredictionInputError,
        load_trusted_model,
        predict_frame,
        read_input_bytes,
    )

    st.title("Predictions")
    table = vm.runs_table(CFG)
    finalized = (
        set(table.loc[table["finalization"] == "finalized", "run_id"])
        if "finalization" in table
        else set()
    )
    run_id = pick_run("Finalized run", only=lambda r: r in finalized, key="pred_run")
    if run_id is None:
        return
    try:
        model = load_trusted_model(CFG, run_id)
    except RunError as exc:
        st.error(str(exc))
        return
    req = [f"{f['name']} ({f['kind']})" for f in model.schema["required_features"]]
    st.caption(
        "Required columns, in any order: " + ", ".join(req) + ". The target is not needed; "
        "extra columns are ignored. Unseen categories and missing values are accepted."
    )
    up = st.file_uploader("CSV to score", type=["csv"], key=f"pred-up-{run_id}")
    if up is None:
        return
    try:
        raw = read_input_bytes(up.getvalue(), model.schema, CFG.data)
        out, report = predict_frame(model, raw)
    except PredictionInputError as exc:
        st.error("The file does not match the model's input schema:")
        for p in exc.problems:
            st.markdown(f"- {p}")
        return
    counts = ", ".join(f"{k}: {v}" for k, v in report["prediction_counts"].items())
    st.success(f"{report['rows']} rows scored ({counts}).")
    for kind, cols in report.get("ignored_columns", {}).items():
        st.caption(f"Ignored {kind.replace('_', ' ')} columns: {', '.join(cols)}")
    st.dataframe(out.head(200), hide_index=True, width="stretch")
    st.download_button(
        "Download predictions (.csv)",
        out.to_csv(index=False, lineterminator="\n").encode("utf-8"),
        file_name=f"predictions-{run_id}.csv",
        mime="text/csv",
        type="primary",
    )


# ----------------------------------------------------------------------------- history


def page_history() -> None:
    st.title("Run history and inference statistics")
    table = vm.runs_table(CFG)
    if table.empty:
        st.info("No runs yet.")
        return
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "best_cv_macro_f1": st.column_config.NumberColumn("best CV macro F1", format="%.4f")
        },
    )
    st.subheader("Background jobs")
    jl = jobs.list_jobs(CFG, limit=50)
    if jl:
        st.dataframe(
            pd.DataFrame(jl)[
                [
                    "job_id",
                    "run_id",
                    "kind",
                    "status",
                    "created_utc",
                    "finished_utc",
                    "result",
                    "error",
                ]
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("No dashboard jobs yet (CLI runs do not appear here).")
    local = table[table["mode"] == "local"]["run_id"].tolist() if "mode" in table else []
    st.subheader("Inference statistics (local-model runs)")
    if not local:
        st.caption("No local-model runs.")
        return
    from experimentlab.llm.diagnostics import run_stats

    rows = []
    for rid in local:
        with store_for(rid) as store:
            rs = run_stats(store)
        rows.append(
            {
                "run_id": rid,
                "model calls": rs["attempts"],
                "first attempt valid": rs["first_attempt_valid"],
                "repairs that worked": rs["repairs_succeeded"],
                "invalid rate": rs["invalid_rate"],
                "median latency (s)": (rs["latency_ms_median"] or 0) / 1000,
                "inference time (s)": rs["inference_seconds_total"],
                "prompt tokens": rs["prompt_tokens_reported"],
                "output tokens": rs["output_tokens_reported"],
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Token counts are as reported by Ollama; missing counts are not estimated.")


# ============================================================================ navigation

PAGE_FUNCS = {
    "overview": (page_overview, "Overview"),
    "new": (page_new, "New experiment"),
    "workspace": (page_workspace, "Live agent workspace"),
    "compare": (page_compare, "Experiment comparison"),
    "results": (page_results, "Final results and export"),
    "predict": (page_predict, "Predictions"),
    "history": (page_history, "Run history"),
}
PAGES: dict = {}


def _setup() -> None:
    st.set_page_config(page_title="ExperimentLab", layout="wide", initial_sidebar_state="expanded")


def main() -> None:
    _setup()
    PAGES.clear()
    for key, (func, title) in PAGE_FUNCS.items():
        if key == "overview":  # the default page lives at "/"
            PAGES[key] = st.Page(func, title=title, default=True)
        else:
            PAGES[key] = st.Page(func, title=title, url_path=key)
    sidebar()
    st.navigation(list(PAGES.values())).run()


def render(key: str) -> None:
    """Render one page without navigation (used by the UI tests)."""
    _setup()
    sidebar()
    PAGE_FUNCS[key][0]()
