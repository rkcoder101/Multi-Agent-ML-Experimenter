"""Phase 5B dashboard: view models and charts (no browser) and the Streamlit pages through
``streamlit.testing.v1.AppTest`` (headless; exercises reruns and widgets, not pixels).
Worker behaviour is tested at the service level in test_phase5_jobs.py."""

from __future__ import annotations

import os

import pytest

from experimentlab import jobs
from experimentlab.finalization.service import finalize_run
from experimentlab.ui import charts
from experimentlab.ui import data as vm
from final_support import RUN_ID, build_base_run, config_for

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


@pytest.fixture(scope="module")
def ui_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("ui")
    build_base_run(root)
    finalize_run(config_for(root), RUN_ID, confirm=True)
    return root


@pytest.fixture
def app_env(ui_root, monkeypatch):
    monkeypatch.setenv("EXPERIMENTLAB_RUNS_DIR", str(ui_root / "runs"))
    # the pages module caches its config per process: reload it per test
    import importlib
    import sys

    sys.modules.pop("experimentlab.ui.pages", None)
    importlib.invalidate_caches()
    return config_for(ui_root)


def page(key: str, run: str | None = RUN_ID):
    at = AppTest.from_string(
        f"from experimentlab.ui.pages import render\nrender({key!r})", default_timeout=60
    )
    if run:
        at.query_params["run"] = run
    return at


def problems(at) -> list[str]:
    return [e.value for e in at.exception]


# ----------------------------------------------------------------------------- view models


@pytest.mark.parametrize(
    "name, expected",
    [
        ("../../etc/passwd.csv", "passwd.csv"),
        ("..\\..\\win.csv", "win.csv"),
        (".hidden.csv", "hidden.csv"),
        ("my data (1).CSV", "my_data_1.csv"),
        ("", "upload.csv"),
    ],
)
def test_upload_names_are_sanitised(name, expected):
    assert vm.sanitize_filename(name) == expected


def test_uploads_stay_in_the_upload_area_and_respect_limits(tmp_path):
    cfg = config_for(tmp_path).model_copy(
        update={"data": config_for(tmp_path).data.model_copy(update={"max_file_mb": 0.001})}
    )
    path = vm.save_upload(cfg, "../../evil.csv", b"a,b\n1,2\n")
    root = (tmp_path / "runs" / vm.UPLOAD_DIR).resolve()
    assert path.is_relative_to(root) and path.name == "evil.csv"
    with pytest.raises(vm.UploadError, match="limit"):
        vm.save_upload(cfg, "big.csv", b"x" * 5000)
    with pytest.raises(vm.UploadError, match=r"\.csv"):
        vm.save_upload(cfg, "data.xlsx", b"a")
    with pytest.raises(vm.UploadError, match="empty"):
        vm.save_upload(cfg, "e.csv", b"")


def test_task_form_requires_the_confirmations():
    good = {
        "dataset_name": "d",
        "target_column": "y",
        "positive_label": 1,
        "prediction_time": "at signup",
        "rows_independent": True,
        "time_ordered": False,
    }
    assert vm.build_task_spec(good).target_column == "y"
    with pytest.raises(ValueError, match="prediction_time"):
        vm.build_task_spec(good | {"prediction_time": " "})
    with pytest.raises(ValueError, match="target_column"):
        vm.build_task_spec(good | {"identifier_columns": ["y"]})


def test_view_models_on_a_finalized_run(ui_root):
    from experimentlab.orchestration.service import open_store

    cfg = config_for(ui_root)
    table = vm.runs_table(cfg)
    assert table.loc[0, "finalization"] == "finalized" and table.loc[0, "mode"] == "scripted"
    store = open_store(cfg, RUN_ID)
    trials = vm.trials_frame(store)
    assert {"baseline", "candidate"} <= set(trials["kind"])
    assert len(vm.fold_long(trials)) == 3 * len(trials)
    progress = vm.best_so_far(trials)
    assert progress["best"].is_monotonic_increasing
    states = vm.agent_states(store, job_active=False)
    assert [s["role"] for s in states] == ["supervisor", "auditor", "designer", "reviewer"]
    assert all(s["status"] == "finished" for s in states)
    assert set(vm.handoffs(store)["from"]) <= set(vm.LANE_LABELS.values())
    assert vm.bundle_zip(cfg, RUN_ID)[:2] == b"PK"
    with pytest.raises(Exception, match="not part of the bundle"):
        vm.artifact_bytes(cfg, RUN_ID, "../state.sqlite")


def test_event_details_keep_sender_when_payload_has_from_and_to():
    row = {
        "event_id": "E0008",
        "parent_id": "",
        "from": "engine",
        "to": "",
        "evidence": "",
        "payload": {"from": "RUNNING", "to": "WAITING_FOR_HUMAN"},
    }
    d = vm.event_details(row)
    assert d["sender"] == "engine" and d["recipient"] == "-"
    assert d["payload · from"] == "RUNNING"


def test_charts_have_one_colour_scale_type_per_layer_stack(ui_root):
    """Guards the blank-confusion-matrix bug: two colour encodings of different types in
    one layered chart make Vega-Lite fail silently in the browser."""
    from experimentlab.orchestration.service import open_store

    store = open_store(config_for(ui_root), RUN_ID)
    trials = vm.trials_frame(store)
    done = trials[trials["status"] == "completed"]
    built = [
        charts.cv_bars(trials, "T03"),
        charts.fold_dots(vm.fold_long(done), done, "T03"),
        charts.best_so_far(vm.best_so_far(trials)),
        charts.time_vs_score(trials, "T03"),
        charts.handoff_lanes(vm.handoffs(store), [vm.LANE_LABELS[k] for k in vm.LANES]),
        charts.confusion({"labels": [0, 1], "matrix": [[49, 28], [14, 29]]}),
    ]
    for chart in built:
        spec = chart.to_dict()
        types = {
            layer["encoding"]["color"].get("type")
            for layer in spec.get("layer", [spec])
            if "field" in layer.get("encoding", {}).get("color", {})
        }
        assert len(types) <= 1, (spec.get("layer", [{}])[0].get("mark"), types)
        fields = [
            enc.get("field")
            for layer in spec.get("layer", [spec])
            for enc in layer.get("encoding", {}).values()
            if isinstance(enc, dict)
        ]
        assert not {"true", "false", "null"} & set(fields)


# ----------------------------------------------------------------------------- pages


@pytest.mark.parametrize(
    "key, title",
    [
        ("overview", "Overview"),
        ("new", "New experiment"),
        ("workspace", "Live agent workspace"),
        ("compare", "Experiment comparison"),
        ("results", "Final results and export"),
        ("predict", "Predictions"),
        ("history", "Run history and inference statistics"),
    ],
)
def test_every_page_renders_without_errors(app_env, key, title):
    at = page(key)
    at.run()
    assert not problems(at), problems(at)
    assert at.title[0].value == title


def test_results_page_separates_cv_and_holdout(app_env):
    at = page("results")
    at.run()
    heads = [h.value for h in at.subheader]
    assert any("Development cross-validation" in h for h in heads)
    assert any("Sealed holdout" in h for h in heads)
    labels = [m.label for m in at.metric]
    assert "Mean CV macro F1" in labels and "Macro F1" in labels


def test_new_experiment_offers_no_diagnostic_fault_option(app_env):
    at = page("new", run=None)
    at.run()
    texts = " ".join(
        [str(w.label) for w in at.checkbox]
        + [str(w.label) for w in at.selectbox]
        + [str(w.label) for w in at.radio]
        + [str(w.label) for w in at.text_input]
    ).lower()
    assert "corrupt" not in texts and "fault" not in texts
    modes = next(s for s in at.selectbox if s.label == "Mode")
    assert set(modes.options) == {"Scripted", "Local"}


def test_starting_from_the_page_creates_one_job_across_reruns(app_env, monkeypatch):
    """Submit the demo form, then rerun the page several times (as Streamlit does on every
    interaction or refresh): exactly one run and one job exist."""
    monkeypatch.setattr(jobs, "_spawn", lambda *_a, **_k: os.getpid())  # no real worker
    before = set(vm.run_ids(app_env))
    at = page("new", run=None)
    at.run()
    next(c for c in at.checkbox if c.label.startswith("I confirm")).check()
    next(b for b in at.button if b.label == "Check and start").click()
    at.run()
    assert not problems(at), problems(at)
    assert any("created and started" in s.value for s in at.success), [e.value for e in at.error]
    for _ in range(3):
        at.run()
    new = set(vm.run_ids(app_env)) - before
    assert len(new) == 1
    (run_id,) = new
    assert len(jobs.list_jobs(app_env, run_id)) == 1
    # a second click while the job is queued is refused, not duplicated
    ws = page("workspace", run=run_id)
    ws.run()
    assert not problems(ws), problems(ws)
    with pytest.raises(jobs.JobConflict):
        jobs.submit(app_env, "run", run_id, "other-click", spawn=False)
    for j in jobs.list_jobs(app_env, run_id):  # tidy: withdraw the never-started job
        jobs.cancel_queued(app_env, j["job_id"])


def test_workspace_shows_a_failed_job_and_its_log(app_env):
    from experimentlab.fixtures import FIXTURE_TASK_SPEC
    from experimentlab.orchestration.service import create_run, run_dir
    from orch_support import write_task

    cfg = app_env
    root = cfg.runs_dir.parent
    rid = create_run(root / "churn.csv", write_task(root, FIXTURE_TASK_SPEC, "t2.json"), cfg)
    job = jobs.submit(cfg, "finalize", rid, "early", spawn=False)
    (run_dir(cfg, rid) / jobs.LOG_NAME).write_text("worker: job failed: example\n")
    assert jobs.run_job(cfg, job["job_id"]) == 1
    at = page("workspace", run=rid)
    at.run()
    assert not problems(at)
    assert any("The last background job failed" in e.value for e in at.error)
    assert any(b.label == "Start" for b in at.button)
