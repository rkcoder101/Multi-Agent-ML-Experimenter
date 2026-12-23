"""View models for the dashboard: plain functions over the run store and the services that
the CLI uses too. No Streamlit import here, so every function is unit-tested directly.

File safety: uploaded CSVs are written only under ``<runs_dir>/.uploads/<sha256[:16]>/``
with a sanitised name; the user never supplies a path. Demo datasets are generated into
``<runs_dir>/.demo-data/``. Run ids are validated by ``orchestration.service.run_dir``.
"""

from __future__ import annotations

import io
import json
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from experimentlab.config import AppConfig
from experimentlab.contracts import TaskSpec
from experimentlab.hashing import canonical_json, sha256_text
from experimentlab.orchestration.contracts import ROLES
from experimentlab.orchestration.service import DB_NAME, RunError, open_store, run_dir
from experimentlab.orchestration.state import TERMINAL, RunStatus
from experimentlab.orchestration.store import RunStore

UPLOAD_DIR = ".uploads"
DEMO_DIR = ".demo-data"
ROLE_LABELS = {
    "supervisor": "Supervisor",
    "auditor": "Data auditor",
    "designer": "Experiment designer",
    "reviewer": "Independent reviewer",
}
ROLE_DUTY = {
    "supervisor": "Allocates trials, routes requests, decides when to stop",
    "auditor": "Profiles training data; flags identifiers, leakage, duplicates",
    "designer": "Proposes bounded experiments with a hypothesis",
    "reviewer": "Challenges proposals and results; may reject",
}
LANES = ("human", *ROLES, "engine")
LANE_LABELS = {"human": "You", "engine": "Engine (tools)"} | ROLE_LABELS
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


class UploadError(ValueError):
    pass


# ----------------------------------------------------------------------------- files


def sanitize_filename(name: str) -> str:
    """A safe display/file name: no directories, no leading dots, ``.csv`` suffix."""
    base = Path(str(name).replace("\\", "/")).name
    stem = _SAFE.sub("_", Path(base).stem).strip("._-")[:60] or "upload"
    return f"{stem}.csv"


def save_upload(config: AppConfig, name: str, data: bytes) -> Path:
    """Store an uploaded CSV inside the app's own upload area; returns its path."""
    if not data:
        raise UploadError("the uploaded file is empty")
    limit = int(config.data.max_file_mb * 1024 * 1024)
    if len(data) > limit:
        raise UploadError(f"the file is larger than the {config.data.max_file_mb:g} MB limit")
    if not str(name).lower().endswith(".csv"):
        raise UploadError("only .csv files are accepted")
    root = (Path(config.runs_dir) / UPLOAD_DIR).resolve()
    digest = sha256_text(data.hex())[:16]
    folder = root / digest
    path = (folder / sanitize_filename(name)).resolve()
    if path.parent != folder or folder.parent != root:  # pragma: no cover - defensive
        raise UploadError("refusing to write outside the upload area")
    folder.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return path


def write_task_file(config: AppConfig, spec: TaskSpec) -> Path:
    body = json.dumps(spec.model_dump(mode="json"), indent=2) + "\n"
    folder = (Path(config.runs_dir) / UPLOAD_DIR / "tasks").resolve()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{sha256_text(canonical_json(spec.model_dump(mode='json')))[:16]}.task.json"
    if not path.exists():
        path.write_text(body, encoding="utf-8")
    return path


@dataclass(frozen=True)
class Demo:
    key: str
    label: str
    note: str
    csv: Path
    spec: TaskSpec
    controlled: bool = False


def demo_datasets(config: AppConfig) -> dict[str, Demo]:
    """Built-in demos, generated deterministically into the app's demo folder, each with
    its documented task spec (the same files the CLI writes)."""
    from experimentlab.data.builtin import write_breast_cancer
    from experimentlab.fixtures import write_fixture
    from experimentlab.service import load_task_spec

    root = Path(config.runs_dir) / DEMO_DIR
    files = {
        "churn": (root / "synthetic_churn_seed42.csv", root / "synthetic_churn_seed42.task.json"),
        "leaky": (
            root / "synthetic_churn_leaky_seed42.csv",
            root / "synthetic_churn_leaky_seed42.task.json",
        ),
        "breast_cancer": (root / "breast_cancer.csv", root / "breast_cancer.task.json"),
    }
    if not all(p.exists() for pair in files.values() for p in pair):
        write_fixture(root, seed=42, n_rows=600, variant="base")
        write_fixture(root, seed=42, n_rows=600, variant="leaky")
        write_breast_cancer(root)
    text = {
        "churn": (
            "Synthetic customer churn (600 rows, mixed types, missing values)",
            "Seeded synthetic data (seed 42) with a documented task spec.",
            False,
        ),
        "leaky": (
            "CONTROLLED: churn with an injected post-outcome column",
            "Synthetic fixture for the human-clarification demo. One column is recorded "
            "after the outcome and is not declared in the task spec; the auditor should flag "
            "it and the run should stop and ask you.",
            True,
        ),
        "breast_cancer": (
            "Breast cancer diagnosis (569 rows, 30 numeric features)",
            "Wisconsin Diagnostic Breast Cancer data bundled with scikit-learn (no download).",
            False,
        ),
    }
    return {
        key: Demo(key, text[key][0], text[key][1], csv, load_task_spec(task), text[key][2])
        for key, (csv, task) in files.items()
    }


# ----------------------------------------------------------------------------- data preview


def column_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in frame.columns:
        s = frame[c]
        numeric = pd.api.types.is_numeric_dtype(s)
        rows.append(
            {
                "column": c,
                "type": "numeric" if numeric else "text/categorical",
                "missing": f"{s.isna().mean():.1%}",
                "distinct": int(s.nunique(dropna=True)),
                "examples": ", ".join(str(v) for v in s.dropna().unique()[:3]),
            }
        )
    return pd.DataFrame(rows)


def build_task_spec(form: dict) -> TaskSpec:
    """TaskSpec from the confirmation form. Raises ValueError with readable messages."""
    from pydantic import ValidationError

    def as_tuple(key):
        return tuple(str(c) for c in form.get(key) or ())

    raw = {
        "dataset_name": (form.get("dataset_name") or "").strip() or "dataset",
        "target_column": form.get("target_column") or "",
        "positive_label": form.get("positive_label"),
        "prediction_time": (form.get("prediction_time") or "").strip(),
        "identifier_columns": as_tuple("identifier_columns"),
        "unavailable_at_prediction": as_tuple("unavailable_at_prediction"),
        "excluded_columns": as_tuple("excluded_columns"),
        "confirmed_features": as_tuple("confirmed_features"),
        "rows_independent": bool(form.get("rows_independent")),
        "time_ordered": bool(form.get("time_ordered")),
        "synthetic": bool(form.get("synthetic")),
        "notes": (form.get("notes") or "").strip(),
    }
    for key in ("duplicate_policy", "missing_target_policy"):
        if form.get(key):
            raw[key] = form[key]
    try:
        return TaskSpec.model_validate(raw)
    except ValidationError as exc:
        msgs = []
        for e in exc.errors():
            loc = ".".join(str(p) for p in e["loc"]) or "task"
            msgs.append(f"{loc}: {e['msg']}")
        raise ValueError("; ".join(msgs)) from None


# ----------------------------------------------------------------------------- runs


def run_ids(config: AppConfig) -> list[str]:
    root = Path(config.runs_dir)
    if not root.is_dir():
        return []
    out = []
    for db in root.glob(f"*/{DB_NAME}"):
        try:
            run_dir(config, db.parent.name)
        except RunError:
            continue
        out.append(db.parent.name)
    return sorted(out, key=lambda r: (db_mtime(config, r), r), reverse=True)


def db_mtime(config: AppConfig, run_id: str) -> float:
    try:
        return (Path(config.runs_dir) / run_id / DB_NAME).stat().st_mtime
    except OSError:
        return 0.0


def _dataset_name(store: RunStore) -> str:
    try:
        state = store.load_state()
        spec = json.loads(store.task_spec_row(state.task_spec_version)["spec_json"])
        return spec.get("dataset_name", "")
    except Exception:
        return ""


def run_summary(store: RunStore) -> dict:
    s = store.load_state()
    b = s.budget
    trials = store.trials()
    done = [t for t in trials if t["status"] == "completed" and t["result"]]
    best = max((t["result"]["mean_macro_f1"] for t in done), default=None)
    created = store.events(("run_created",))
    model = ((created[0]["payload"].get("model") or {}) if created else {}).get("model")
    fin = store.finalization()
    return {
        "run_id": s.run_id,
        "dataset": _dataset_name(store),
        "mode": s.mode,
        "model": model or ("-" if s.mode == "scripted" else "?"),
        "status": s.status,
        "stop_reason": s.termination_reason or "",
        "decisions": f"{b.decisions_used}/{b.decisions_limit}",
        "candidates": f"{b.candidate_trials_used}/{b.candidate_trials_limit}",
        "invalid": b.invalid_decisions,
        "best_cv_macro_f1": best,
        "active_seconds": round(b.active_seconds, 1),
        "tokens": b.tokens_used,
        "finalization": fin["status"] if fin else "not finalized",
        "created": store.run_row()["created_utc"],
    }


def runs_table(config: AppConfig) -> pd.DataFrame:
    rows = []
    for rid in run_ids(config):
        try:
            store = open_store(config, rid)
            rows.append(run_summary(store))
            store.close()
        except Exception as exc:  # a broken run must not break the page
            rows.append({"run_id": rid, "status": f"unreadable ({type(exc).__name__})"})
    return pd.DataFrame(rows)


def is_terminal(status: str) -> bool:
    try:
        return RunStatus(status) in TERMINAL
    except ValueError:
        return False


# ----------------------------------------------------------------------------- agents


def agent_states(store: RunStore, job_active: bool) -> list[dict]:
    """One card per role: what it is doing now, its last action, and its activity."""
    state = store.load_state()
    events = store.events()
    out = []
    for role in ROLES:
        mine = [e for e in events if e["actor"] == role]
        last = mine[-1] if mine else None
        inbox = [e for e in events if e["recipient"] == role and e["actor"] != role]
        if is_terminal(state.status):
            status = "finished"
        elif state.status == "WAITING_FOR_HUMAN":
            status = "waiting for you" if role == "supervisor" else "idle"
        elif state.next_actor == role:
            status = "working" if job_active and state.status == "RUNNING" else "next"
        else:
            status = "idle"
        out.append(
            {
                "role": role,
                "label": ROLE_LABELS[role],
                "duty": ROLE_DUTY[role],
                "status": status,
                "actions": len(mine),
                "messages_received": len(inbox),
                "last_action": (last["message_type"] or last["kind"]) if last else "",
                "last_summary": last["summary"] if last else "No actions yet",
                "last_ts": last["ts"] if last else "",
            }
        )
    return out


def timeline(store: RunStore) -> pd.DataFrame:
    rows = []
    for e in store.events():
        rows.append(
            {
                "seq": e["seq"],
                "time": e["ts"][11:19],
                "ts": e["ts"],
                "from": e["actor"],
                "to": e["recipient"] or "",
                "event": e["kind"],
                "type": e["message_type"] or e["kind"],
                "summary": e["summary"],
                "evidence": ", ".join(e["evidence"]),
                "event_id": e["event_id"],
                "parent_id": e["parent_id"] or "",
                "payload": e["payload"],
            }
        )
    return pd.DataFrame(rows)


def event_details(e) -> dict:
    """Metadata of one timeline row, then its payload under a prefix, so payload keys
    (a state change carries "from" and "to") never overwrite the event's own fields."""
    meta = {
        "event": e["event_id"],
        "replying to": e["parent_id"] or "-",
        "sender": e["from"],
        "recipient": e["to"] or "-",
        "evidence cited": e["evidence"] or "-",
    }
    return meta | {f"payload · {k}": v for k, v in (e["payload"] or {}).items()}


def handoffs(store: RunStore) -> pd.DataFrame:
    """Agent-to-agent (and human) messages, for the handoff swimlane."""
    rows = []
    for e in store.events():
        actor = e["actor"]
        if actor not in LANES:
            continue
        if e["kind"] not in ("message", "tool_call", "tool_result", "decision_rejected"):
            continue
        rows.append(
            {
                "seq": e["seq"],
                "from": LANE_LABELS.get(actor, actor),
                "to": LANE_LABELS.get(e["recipient"] or "", e["recipient"] or ""),
                "kind": e["message_type"] or e["kind"],
                "summary": e["summary"][:140],
                "time": e["ts"][11:19],
            }
        )
    return pd.DataFrame(rows)


def rejected_decisions(store: RunStore) -> pd.DataFrame:
    rows = []
    for e in store.events():
        if e["kind"] in ("decision_rejected", "invalid_decision") or (
            e["message_type"] == "rejection"
        ):
            rows.append(
                {
                    "seq": e["seq"],
                    "time": e["ts"][11:19],
                    "by": e["actor"],
                    "summary": e["summary"],
                }
            )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- trials


def trials_frame(store: RunStore) -> pd.DataFrame:
    from experimentlab.selection import describe_spec

    rows = []
    for t in store.trials(include_stale=True):
        r = t["result"] or {}
        folds = [f.get("macro_f1") for f in r.get("folds") or []]
        fit = r.get("total_fit_seconds") or sum(
            f.get("fit_seconds", 0) or 0 for f in r.get("folds") or []
        )
        rows.append(
            {
                "trial": t["trial_id"],
                "kind": "baseline" if t["is_baseline"] else "candidate",
                "family": t["spec"].get("family", ""),
                "configuration": describe_spec(t["spec"]),
                "status": "invalidated" if t["stale"] else t["status"],
                "mean_cv_macro_f1": r.get("mean_macro_f1"),
                "fold_sd": r.get("std_macro_f1"),
                "folds": folds,
                "fit_seconds": round(fit, 3) if folds else None,
                "proposal": t.get("proposal_id") or "",
            }
        )
    return pd.DataFrame(rows)


def fold_long(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, t in trials.iterrows():
        for i, v in enumerate(t["folds"] or []):
            if v is not None:
                rows.append({"trial": t["trial"], "fold": i + 1, "macro_f1": v})
    return pd.DataFrame(rows)


def best_so_far(trials: pd.DataFrame) -> pd.DataFrame:
    done = trials[trials["status"] == "completed"].dropna(subset=["mean_cv_macro_f1"])
    done = done.sort_values("trial")
    best, rows = None, []
    for _, t in done.iterrows():
        best = t["mean_cv_macro_f1"] if best is None else max(best, t["mean_cv_macro_f1"])
        rows.append({"trial": t["trial"], "best": best, "this": t["mean_cv_macro_f1"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- export


def bundle_zip(config: AppConfig, run_id: str) -> bytes:
    """All verified artifacts of a finalized run as one zip (built in memory)."""
    from experimentlab.finalization import artifacts as art

    store = open_store(config, run_id)
    fin = store.finalization()
    if fin is None or fin["status"] != "finalized":
        raise RunError("the run is not finalized")
    directory = run_dir(config, run_id)
    check = art.verify_bundle(directory, fin["manifest_sha256"])
    if not check["ok"]:
        raise RunError("artifact bundle failed verification: " + "; ".join(check["problems"]))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in [*sorted(check["files"]), art.MANIFEST_FILE]:
            zf.write(directory / art.ARTIFACT_DIR / name, arcname=f"{run_id}/{name}")
    return buf.getvalue()


def artifact_bytes(config: AppConfig, run_id: str, name: str) -> bytes:
    """One file of a verified bundle, by its manifest name only."""
    from experimentlab.finalization import artifacts as art

    store = open_store(config, run_id)
    fin = store.finalization()
    if fin is None or fin["status"] != "finalized":
        raise RunError("the run is not finalized")
    check = art.verify_bundle(run_dir(config, run_id), fin["manifest_sha256"])
    if name not in check["files"] and name != art.MANIFEST_FILE:
        raise RunError(f"{name!r} is not part of the bundle")
    if not check["ok"]:
        raise RunError("artifact bundle failed verification")
    return (run_dir(config, run_id) / art.ARTIFACT_DIR / name).read_bytes()
