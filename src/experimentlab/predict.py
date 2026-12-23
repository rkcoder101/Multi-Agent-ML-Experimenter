"""Prediction with an exported, finalized pipeline (shared by the CLI and the dashboard).

* Only a finalized run's own bundle is loaded, after hash checks against the manifest and
  the run database (``finalization.artifacts.trusted_model_path``). There is no way to
  load a model file from an arbitrary path or an upload.
* Input is validated against ``input_schema.json``: required feature columns must be
  present (any order; selected by name), numeric features must parse as numbers, missing
  values are allowed (imputed), unseen categories are allowed (encoded as infrequent or
  all-zero), the target and other extra columns are ignored and reported, never used.
* Nothing is fitted here: the stored pipeline only transforms and predicts.
* Output keeps the input row order (``input_row`` is the 0-based data row), echoes the task
  spec's identifier columns when present, and returns the original class labels plus one
  probability column per class.
"""

from __future__ import annotations

import csv
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from experimentlab.config import AppConfig, DataLimits
from experimentlab.data.loader import ragged_message, ragged_rows
from experimentlab.finalization.artifacts import (
    ARTIFACT_DIR,
    ArtifactError,
    trusted_model_path,
)

SCHEMA_FORMAT = "experimentlab-input-schema-v1"
MAX_EXAMPLES = 3


class PredictionInputError(ValueError):
    """The input does not match the model's schema. ``problems`` lists every issue."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


@dataclass
class LoadedModel:
    run_id: str
    pipeline: object
    schema: dict
    metadata: dict

    @property
    def class_labels(self) -> list[str]:
        return list(self.schema["class_labels"])


def load_trusted_model(config: AppConfig, run_id: str) -> LoadedModel:
    """Load the finalized model of ``run_id`` from its own run directory (verified)."""
    import joblib

    from experimentlab.orchestration.service import RunError, open_store, run_dir

    store = open_store(config, run_id)  # validates the run id and its location
    fin = store.finalization()
    if fin is None or fin["status"] != "finalized":
        raise RunError(f"run {run_id} is not finalized; there is no trusted model to load")
    directory = run_dir(config, run_id)
    try:
        path = trusted_model_path(directory, fin["model_sha256"], fin["manifest_sha256"])
    except ArtifactError as exc:
        raise RunError(f"refusing to load the model: {exc}") from None
    schema = json.loads((directory / ARTIFACT_DIR / "input_schema.json").read_text("utf-8"))
    meta = json.loads((directory / ARTIFACT_DIR / "model_metadata.json").read_text("utf-8"))
    return LoadedModel(run_id, joblib.load(path), schema, meta)


# ----------------------------------------------------------------------------- input


def _examples(values) -> str:
    shown = [repr(str(v))[:40] for v in list(dict.fromkeys(values))[:MAX_EXAMPLES]]
    return ", ".join(shown)


def prepare_frame(raw: pd.DataFrame, schema: dict) -> tuple[pd.DataFrame, dict]:
    """Validate and coerce raw input columns. Returns (features, report)."""
    problems: list[str] = []
    cols = [str(c).strip() for c in raw.columns]
    dupes = sorted({c for c in cols if cols.count(c) > 1})
    if dupes:
        raise PredictionInputError([f"duplicate column names: {dupes}"])
    raw = raw.copy()
    raw.columns = cols
    required = schema["required_features"]
    names = [f["name"] for f in required]
    missing = [n for n in names if n not in raw.columns]
    if missing:
        problems.append(f"missing required feature columns: {missing}")
    if len(raw) == 0:
        problems.append("the input has no data rows")
    known = set(names) | {f["name"] for f in schema.get("unused_features", [])}
    ignored = {
        "target": [c for c in raw.columns if c == schema["target_column"]],
        "excluded_by_task_spec": [c for c in raw.columns if c in schema["excluded_columns"]],
        "unused_by_model": [
            f["name"] for f in schema.get("unused_features", []) if f["name"] in raw.columns
        ],
    }
    ignored["extra"] = [
        c
        for c in raw.columns
        if c not in known and c != schema["target_column"] and c not in schema["excluded_columns"]
    ]
    out = {}
    for f in required:
        name = f["name"]
        if name not in raw.columns:
            continue
        s = raw[name]
        if f["kind"] == "numeric":
            num = pd.to_numeric(s, errors="coerce")
            bad = s[num.isna() & s.notna() & (s.astype(str).str.strip() != "")]
            if len(bad):
                problems.append(
                    f"column {name!r} must be numeric; {len(bad)} row(s) are not numbers "
                    f"(e.g. {_examples(bad.tolist())})"
                )
            out[name] = num.astype(float)
        else:
            out[name] = s.map(lambda v: np.nan if pd.isna(v) else str(v)).astype(object)
    if problems:
        raise PredictionInputError(problems)
    X = pd.DataFrame(out, index=pd.RangeIndex(len(raw)))[names]
    report = {"rows": len(X), "ignored_columns": {k: v for k, v in ignored.items() if v}}
    return X, report


def read_input_csv(path: Path | str, schema: dict, limits: DataLimits) -> pd.DataFrame:
    """Read a prediction CSV with the training-time limits; categoricals stay text."""
    path = Path(path)
    if not path.is_file() or path.suffix.lower() != ".csv":
        raise PredictionInputError([f"expected an existing .csv file, got {path.name!r}"])
    size = path.stat().st_size
    if size == 0:
        raise PredictionInputError(["file is empty"])
    if size > limits.max_file_mb * 1024 * 1024:
        raise PredictionInputError([f"file exceeds the {limits.max_file_mb} MB limit"])
    return _read(path.read_bytes(), schema, limits)


def read_input_bytes(data: bytes, schema: dict, limits: DataLimits) -> pd.DataFrame:
    if not data:
        raise PredictionInputError(["file is empty"])
    if len(data) > limits.max_file_mb * 1024 * 1024:
        raise PredictionInputError([f"file exceeds the {limits.max_file_mb} MB limit"])
    return _read(data, schema, limits)


def _read(data: bytes, schema: dict, limits: DataLimits) -> pd.DataFrame:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise PredictionInputError([f"file is not UTF-8 text: {exc.reason}"]) from None
    buf = io.StringIO(text, newline="")
    try:
        header = next(csv.reader(buf), None)
        bad = ragged_rows(buf, len(header)) if header else []
    except csv.Error as exc:
        raise PredictionInputError([f"CSV could not be parsed: {exc}"]) from None
    if not header:
        raise PredictionInputError(["CSV has no header row"])
    if bad:
        raise PredictionInputError([f"CSV could not be parsed: {ragged_message(bad, len(header))}"])
    if len(header) > limits.max_columns:
        raise PredictionInputError([f"{len(header)} columns; limit is {limits.max_columns}"])
    cats = {f["name"] for f in schema["required_features"] if f["kind"] == "categorical"}
    try:
        frame = pd.read_csv(
            io.StringIO(text),
            dtype={c: str for c in header if c.strip() in cats},
            nrows=limits.max_rows + 1,
            on_bad_lines="error",
            low_memory=False,
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        first = str(exc).strip().splitlines()[0][:200] if str(exc).strip() else "parse error"
        raise PredictionInputError([f"CSV could not be parsed: {first}"]) from None
    if len(frame) > limits.max_rows:
        raise PredictionInputError([f"more than {limits.max_rows} rows (never truncated)"])
    return frame


# ----------------------------------------------------------------------------- predict


def predict_frame(model: LoadedModel, raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    X, report = prepare_frame(raw, model.schema)
    labels = model.class_labels  # [negative, positive]; encoded 0 / 1
    pred = np.asarray(model.pipeline.predict(X), dtype=int)
    out = pd.DataFrame({"input_row": np.arange(len(X))})
    raw_cols = [str(c).strip() for c in raw.columns]
    for c in model.schema.get("identifier_columns", []):
        if c in raw_cols:
            out[c] = raw.iloc[:, raw_cols.index(c)].to_numpy()
    out["prediction"] = [labels[i] for i in pred]
    if hasattr(model.pipeline, "predict_proba"):
        proba = np.asarray(model.pipeline.predict_proba(X))
        classes = [int(c) for c in model.pipeline.classes_]
        for code, name in enumerate(labels):
            col = proba[:, classes.index(code)] if code in classes else np.zeros(len(X))
            out[f"probability_{name}"] = col
        report["probabilities"] = True
    else:  # pragma: no cover - all supported estimators provide probabilities
        report["probabilities"] = False
    report["prediction_counts"] = {lab: int((out["prediction"] == lab).sum()) for lab in labels}
    return out, report


def predict_records(model: LoadedModel, records: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Single (or few) records as dicts; same validation as a CSV."""
    if not records:
        raise PredictionInputError(["no records given"])
    return predict_frame(model, pd.DataFrame.from_records(records))


def write_predictions(frame: pd.DataFrame, output: Path, *, force: bool = False) -> Path:
    output = Path(output)
    if output.suffix.lower() != ".csv":
        raise PredictionInputError(["the output file must end in .csv"])
    if output.exists() and not force:
        raise PredictionInputError([f"{output} exists; pass --force to overwrite it"])
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(f".{output.name}.tmp")
    frame.to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, output)
    return output


def predict_csv(
    config: AppConfig, run_id: str, input_path, output_path, *, force: bool = False
) -> dict:
    inp, outp = Path(input_path), Path(output_path)
    if outp.exists() and inp.resolve() == outp.resolve():
        raise PredictionInputError(["the output file must differ from the input file"])
    model = load_trusted_model(config, run_id)
    raw = read_input_csv(inp, model.schema, config.data)
    frame, report = predict_frame(model, raw)
    write_predictions(frame, outp, force=force)
    return report | {"output": str(outp), "run_id": run_id}
