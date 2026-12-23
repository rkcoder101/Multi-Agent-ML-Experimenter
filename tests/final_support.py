"""Helpers for Phase 5 tests: one real scripted run per module, cloned per test.

The base run uses the real trainer on a 300-row churn fixture (a few seconds). Tests that
change state work on a copy (``clone``): the run directory and the CSV are copied and the
copied run database is pointed at the copied CSV.
"""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

from experimentlab.config import AppConfig, validate_config
from experimentlab.fixtures import FIXTURE_TASK_SPEC, fixture_csv_bytes, make_fixture
from experimentlab.orchestration.service import DB_NAME, start_run
from orch_support import write_task

RUN_ID = "fin"


def config_for(root: Path) -> AppConfig:
    return validate_config({"runs_dir": str(root / "runs")})


def build_base_run(root: Path) -> tuple[AppConfig, str]:
    root.mkdir(parents=True, exist_ok=True)
    csv = root / "churn.csv"
    csv.write_bytes(fixture_csv_bytes(make_fixture(42, 300)))
    task = write_task(root, FIXTURE_TASK_SPEC)
    config = config_for(root)
    _, state = start_run(csv, task, config, run_id=RUN_ID)
    assert state.status == "COMPLETED", state
    return config, RUN_ID


def clone(base_root: Path, dst: Path) -> AppConfig:
    shutil.copytree(base_root, dst)
    db = dst / "runs" / RUN_ID / DB_NAME
    con = sqlite3.connect(db)
    with con:
        con.execute("UPDATE run SET data_path = ?", (str((dst / "churn.csv").resolve()),))
    con.close()
    return config_for(dst)
