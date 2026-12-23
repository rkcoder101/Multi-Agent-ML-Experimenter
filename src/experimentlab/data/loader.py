"""Safe local CSV loading with resource limits checked as early as possible.

Order of checks (cheapest first, so oversized input is rejected before it is parsed):
  1. path is an existing ``.csv`` file          -> invalid_csv
  2. file size <= max_file_mb                   -> limit_file_size
  3. header: non-empty, unique names, <= max_columns  -> invalid_csv / limit_columns
  4. parse at most max_rows + 1 rows            -> limit_rows (never silently truncated)
CSV content is untrusted data: it is parsed, never executed, and the path is only read.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from experimentlab.config import DataLimits
from experimentlab.contracts import ValidationIssue
from experimentlab.hashing import file_sha256


class DataValidationError(ValueError):
    """A hard failure that stops processing. Carries a structured issue."""

    def __init__(self, issue: ValidationIssue):
        super().__init__(f"[{issue.code}] {issue.message}")
        self.issue = issue


def _fail(code: str, message: str, guidance: str = "", **details) -> DataValidationError:
    return DataValidationError(
        ValidationIssue(
            code=code, severity="error", message=message, guidance=guidance, details=details
        )
    )


@dataclass(frozen=True)
class LoadedDataset:
    frame: pd.DataFrame  # index = 0-based data-row number in the original file
    fingerprint: str  # SHA-256 of the raw file bytes
    source_name: str
    size_bytes: int


def _read_header(path: Path) -> list[str]:
    try:
        with open(path, encoding="utf-8-sig", newline="") as fh:
            header = next(csv.reader(fh), None)
    except UnicodeDecodeError as exc:
        raise _fail("invalid_csv", f"file is not UTF-8 text: {exc.reason}") from exc
    except csv.Error as exc:
        raise _fail("invalid_csv", f"unreadable CSV header: {exc}") from exc
    if not header or all(not h.strip() for h in header):
        raise _fail("invalid_csv", "CSV has no header row", "First line must name the columns.")
    return header


MAX_RAGGED_EXAMPLES = 5


def ragged_rows(lines, n_fields: int) -> list[tuple[int, int]]:
    """(data row, field count) for rows whose field count differs from the header's.

    pandas does not reject these reliably: a row with extra fields silently becomes an
    index (or is truncated with ``index_col=False``), so every reader checks with the
    ``csv`` module first. ``lines`` yields the text *after* the header. Blank lines are
    skipped (pandas skips them too). At most ``MAX_RAGGED_EXAMPLES`` are returned.
    """
    bad = []
    i = -1
    for row in csv.reader(lines):
        if not row:
            continue
        i += 1  # 0-based data row, as in the loaded frame's index
        if len(row) != n_fields:
            bad.append((i, len(row)))
            if len(bad) >= MAX_RAGGED_EXAMPLES:
                break
    return bad


def ragged_message(bad: list[tuple[int, int]], n_fields: int) -> str:
    shown = ", ".join(f"data row {r} has {n}" for r, n in bad)
    return f"rows with a different number of fields than the header's {n_fields}: {shown}"


def load_csv(path: Path | str, limits: DataLimits) -> LoadedDataset:
    path = Path(path)
    if not path.is_file():
        raise _fail("invalid_csv", f"file not found: {path.name}")
    if path.suffix.lower() != ".csv":
        raise _fail("invalid_csv", f"expected a .csv file, got {path.suffix or 'no extension'!r}")

    size = path.stat().st_size
    if size == 0:
        raise _fail("invalid_csv", "file is empty")
    max_bytes = int(limits.max_file_mb * 1024 * 1024)
    if size > max_bytes:
        raise _fail(
            "limit_file_size",
            f"file is {size / 1024**2:.1f} MB; limit is {limits.max_file_mb} MB",
            "Use a smaller sample or raise data.max_file_mb (hard ceiling 500).",
            observed=size,
            limit=max_bytes,
        )

    header = _read_header(path)
    if len(header) > limits.max_columns:
        raise _fail(
            "limit_columns",
            f"{len(header)} columns; limit is {limits.max_columns}",
            "Select fewer columns or raise data.max_columns (hard ceiling 1000).",
            observed=len(header),
            limit=limits.max_columns,
        )
    stripped = [h.strip() for h in header]
    if any(not h for h in stripped):
        raise _fail("invalid_csv", "header contains an empty column name")
    dupes = sorted({h for h in stripped if stripped.count(h) > 1})
    if dupes:
        raise _fail("invalid_csv", f"duplicate column names: {dupes}")

    try:
        with open(path, encoding="utf-8-sig", newline="") as fh:
            next(csv.reader(fh), None)  # skip the header (validated above)
            bad = ragged_rows(fh, len(header))
    except (UnicodeDecodeError, csv.Error) as exc:
        raise _fail("invalid_csv", f"CSV could not be parsed: {exc}") from exc
    if bad:
        raise _fail(
            "invalid_csv",
            ragged_message(bad, len(header)),
            "Every row must have one value per column (quote values that contain commas).",
        )
    try:
        frame = pd.read_csv(
            path,
            encoding="utf-8-sig",
            nrows=limits.max_rows + 1,
            on_bad_lines="error",
            low_memory=False,
        )
    except UnicodeDecodeError as exc:
        raise _fail("invalid_csv", f"file is not UTF-8 text: {exc.reason}") from exc
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        first_line = str(exc).strip().splitlines()[0][:200]
        raise _fail("invalid_csv", f"CSV could not be parsed: {first_line}") from exc

    if len(frame) > limits.max_rows:
        raise _fail(
            "limit_rows",
            f"more than {limits.max_rows} data rows",
            "Sample the data or raise data.max_rows (hard ceiling 1,000,000). "
            "Rows are never silently truncated.",
            limit=limits.max_rows,
        )
    if len(frame) == 0:
        raise _fail("invalid_csv", "CSV has a header but no data rows")

    frame.columns = stripped
    frame = normalize_frame(frame)
    return LoadedDataset(
        frame=frame, fingerprint=file_sha256(path), source_name=path.name, size_bytes=size
    )


def normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Stateless type normalisation (no statistics are learned, so no leakage risk).

    Non-numeric columns (object, bool, category) become object columns holding ``str``
    values or ``np.nan``, so mixed-type columns such as ``[1, "a"]`` encode consistently.
    """
    out = frame.copy()
    out.index = pd.RangeIndex(len(out))
    for col in out.columns:
        s = out[col]
        if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
            out[col] = s.map(lambda v: np.nan if pd.isna(v) else str(v)).astype(object)
    return out
