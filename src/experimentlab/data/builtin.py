"""Built-in offline demo datasets with documented task specs.

``breast_cancer``: the Wisconsin Diagnostic Breast Cancer data bundled inside scikit-learn
(no download). 569 rows, 30 numeric features computed from digitised images of fine
needle aspirates. Target ``diagnosis`` in {malignant, benign}; positive = malignant.
"""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer

from experimentlab.contracts import TaskSpec

BREAST_CANCER_SPEC = TaskSpec(
    dataset_name="breast_cancer",
    target_column="diagnosis",
    positive_label="malignant",
    prediction_time="After the aspirate image features are measured, before diagnosis.",
    rows_independent=True,
    time_ordered=False,
    synthetic=False,
    notes=(
        "sklearn.datasets.load_breast_cancer (WDBC, UCI). Bundled with scikit-learn, so no "
        "network access is needed. Assumes one row per patient; the bundled copy has no "
        "patient identifier to verify this. Development dataset (Phase 2 onward); not "
        "eligible for the Phase 6 benchmark."
    ),
)


def write_breast_cancer(out_dir: Path | str) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bunch = load_breast_cancer(as_frame=True)
    frame = bunch.frame.rename(columns={"target": "diagnosis"})
    frame["diagnosis"] = frame["diagnosis"].map(dict(enumerate(bunch.target_names)))
    csv_path = out_dir / "breast_cancer.csv"
    spec_path = out_dir / "breast_cancer.task.json"
    frame.to_csv(csv_path, index=False, lineterminator="\n")
    spec_path.write_text(
        json.dumps(BREAST_CANCER_SPEC.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
    )
    return csv_path, spec_path
