"""CLI run commands, including a real process kill (os._exit) and resume."""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys

from experimentlab.cli import EXIT_CLARIFY, EXIT_KILLED, EXIT_OK, EXIT_USAGE, main
from experimentlab.orchestration.service import open_store
from orch_support import write_task


def _args(tmp_path, csv, spec, run_id):
    task = write_task(tmp_path, spec, f"{run_id}.json")
    return [
        "--data",
        str(csv),
        "--task",
        str(task),
        "--runs-dir",
        str(tmp_path / "runs"),
        "--run-id",
        run_id,
    ]


def test_run_start_status_trace_list(tmp_path, fixture_csv, capsys):
    csv, spec = fixture_csv
    assert main(["run", "start", *_args(tmp_path, csv, spec, "c1")]) == EXIT_OK
    out = capsys.readouterr().out
    assert "scripted mode: deterministic rules, no LLM" in out and "COMPLETED" in out
    rd = ["--runs-dir", str(tmp_path / "runs")]
    assert main(["run", "status", "c1", "--json", *rd]) == EXIT_OK
    st = json.loads(capsys.readouterr().out)
    assert st["mode"] == "scripted" and st["termination_reason"]
    assert main(["run", "trace", "c1", "--agent", "reviewer", *rd]) == EXIT_OK
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines and all("reviewer" in line for line in lines)
    assert main(["run", "list", *rd]) == EXIT_OK
    assert "c1  COMPLETED" in capsys.readouterr().out
    assert main(["run", "history", "c1", *rd]) == EXIT_OK
    assert "run_terminated" in capsys.readouterr().out
    assert main(["run", "status", "nope", *rd]) == EXIT_USAGE


def test_human_question_round_trip(tmp_path, leaky_csv, capsys):
    csv, spec = leaky_csv
    rd = ["--runs-dir", str(tmp_path / "runs")]
    assert main(["run", "start", *_args(tmp_path, csv, spec, "h1")]) == EXIT_CLARIFY
    assert "WAITING_FOR_HUMAN" in capsys.readouterr().out
    assert main(["run", "questions", "h1", "--json", *rd]) == EXIT_CLARIFY
    q = json.loads(capsys.readouterr().out)[0]
    assert q["column"] == "account_closed_flag"
    assert main(["run", "answer", "h1", q["request_id"], "--choice", "F01", *rd]) == EXIT_USAGE
    assert main(["run", "resume", "h1", *rd]) == EXIT_USAGE  # still waiting
    assert (
        main(
            [
                "run",
                "answer",
                "h1",
                q["request_id"],
                "--choice",
                f"{q['finding_id']}=unavailable_at_prediction",
                *rd,
            ]
        )
        == EXIT_OK
    )
    capsys.readouterr()
    assert main(["run", "resume", "h1", *rd]) == EXIT_OK
    assert "COMPLETED" in capsys.readouterr().out


def test_process_killed_after_reservation_then_resumed(tmp_path, fixture_csv):
    csv, spec = fixture_csv
    cmd = [
        sys.executable,
        "-m",
        "experimentlab.cli",
        "run",
        "start",
        *_args(tmp_path, csv, spec, "k1"),
        "--fault",
        "crash-after-reservation",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert proc.returncode == EXIT_KILLED, proc.stderr
    assert "FAULT INJECTED" in proc.stderr
    runs = tmp_path / "runs"
    store = open_store_at(runs, "k1")
    assert store.load_state().status == "RUNNING" and len(store.reserved_trials()) == 1
    assert main(["run", "resume", "k1", "--runs-dir", str(runs)]) == EXIT_OK
    store = open_store_at(runs, "k1")
    statuses = [t["status"] for t in store.trials()]
    assert statuses.count("interrupted") == 1 and "reserved" not in statuses
    assert store.load_state().status == "COMPLETED"


def open_store_at(runs, run_id):
    from experimentlab.config import validate_config

    return open_store(validate_config({"runs_dir": str(runs)}), run_id)


def test_run_help_states_both_modes(capsys):
    with contextlib.suppress(SystemExit):
        main(["run", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "'scripted' (deterministic rules, no model)" in out
    assert "'local' (a local Ollama model)" in out
