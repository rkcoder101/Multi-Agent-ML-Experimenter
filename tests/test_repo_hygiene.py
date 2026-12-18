"""Guards the .gitignore: source must be trackable, generated data must not be.

Regression test for a real Phase 2 bug: an unanchored ``data/`` pattern also ignored the
``src/experimentlab/data/`` package, which would have been silently left out of commits.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or not (REPO / ".git").exists(), reason="needs a git checkout"
)


def _ignored(paths: list[str]) -> set[str]:
    proc = subprocess.run(
        ["git", "check-ignore", "--no-index", *paths],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    return set(proc.stdout.split())


def test_all_source_and_test_files_are_trackable():
    files = [
        str(p.relative_to(REPO))
        for p in [*REPO.glob("src/**/*.py"), *REPO.glob("tests/**/*.py")]
        if "__pycache__" not in p.parts
    ]
    assert files
    assert _ignored(files) == set()


def test_generated_and_private_artifacts_are_ignored():
    paths = [
        "data/fixtures/x.csv",
        "runs/r1/results.json",
        ".venv/bin/python",
        ".env",
        "model.joblib",
        "events.sqlite",
        "notes.tmp",
        "elsewhere/raw.csv",
    ]
    assert _ignored(paths) == set(paths)
