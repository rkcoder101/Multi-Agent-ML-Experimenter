"""Phase 6 benchmark machinery on the PILOT task only (final tasks are never trained in
tests). Non-LLM strategies only; each cell runs in a real child process."""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score

from experimentlab.benchmark import analysis, charts, report, runner
from experimentlab.benchmark.protocol import (
    STRATEGIES,
    BenchmarkConfig,
    cell_config,
    load_benchmark_config,
)
from experimentlab.config import ConfigError
from experimentlab.finalization.paired import paired_holdout_comparison
from experimentlab.finalize import _macro_f1
from experimentlab.orchestration.service import open_store

PILOT = """
benchmark_id = "{bid}"
kind = "pilot"
protocol_version = "test-v1"
protocol_doc = "protocol.md"
tasks = ["pilot_moons"]
seeds = [9001]
strategies = ["random_search", "scripted_multi_agent"]
[budget]
candidate_trials = 3
"""


def write_cfg(root: Path, bid: str = "tb", body: str = PILOT) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "protocol.md").write_text("# test protocol\n", encoding="utf-8")
    p = root / f"{bid}.toml"
    p.write_text(body.format(bid=bid), encoding="utf-8")
    return p


def planned(root: Path, bid: str = "tb") -> Path:
    out = runner.plan(write_cfg(root, bid), root / "b", repo_root=root)
    return Path(out["bench_dir"])


def run_all(bench: Path, root: Path) -> dict:
    return runner.run(bench, repo_root=root, echo=lambda *_: None)


@pytest.fixture(scope="module")
def developed(tmp_path_factory):
    root = tmp_path_factory.mktemp("bench")
    bench = planned(root)
    out = run_all(bench, root)
    assert out["counts"] == {"developed": 2}, out
    return root, bench


def copy_of(developed, tmp_path) -> tuple[Path, Path]:
    root, bench = developed
    dst = tmp_path / "copy"
    shutil.copytree(root, dst)
    return dst, dst / "b" / bench.name


def cells(bench: Path) -> dict[str, dict]:
    con = sqlite3.connect(bench / runner.DB)
    con.row_factory = sqlite3.Row
    rows = {r["cell_id"]: dict(r) for r in con.execute("SELECT * FROM cells")}
    con.close()
    return rows


# ----------------------------------------------------------------------------- config


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (('tasks = ["pilot_moons"]', 'tasks = ["linear_mixed"]'), "pilot tasks only"),
        (('kind = "pilot"', 'kind = "full"'), "final tasks only"),
        (("seeds = [9001]", "seeds = [1, 1]"), "duplicates"),
        (('"scripted_multi_agent"]', '"ensemble"]'), "unknown strategies"),
    ],
)
def test_config_rules(tmp_path, change, match):
    p = write_cfg(tmp_path, "cc", PILOT.replace(*change))
    with pytest.raises(ConfigError, match=match):
        load_benchmark_config(p)


def test_full_config_files_validate_and_are_counterbalanced():
    full = load_benchmark_config("configs/benchmark/full.toml")
    order = runner.cell_order(full)
    assert len(order) == 48 and sum(s.startswith("llm") for *_, s in order) == 24
    assert len(full.tasks) == 4 and "credit_g" in full.tasks and len(full.seeds) == 3
    assert full.budget.decision_calls == 30  # review decision B: one cap shared by all roles
    blocks = [order[i : i + 4] for i in range(0, 48, 4)]
    for b in blocks:  # every (task, seed) block holds every strategy exactly once
        assert len({(t, s) for t, s, _ in b}) == 1
        assert sorted(x for *_, x in b) == sorted(STRATEGIES)
    firsts = {b[0][2] for b in blocks}
    assert len(firsts) > 1  # no strategy always runs first
    assert runner.cell_order(full) == order  # recorded seed -> same order
    pilot = load_benchmark_config("configs/benchmark/pilot.toml")
    assert pilot.budget == full.budget and pilot.model == full.model


def test_cell_configs_differ_only_in_mode():
    cfg = load_benchmark_config("configs/benchmark/full.toml")
    dumps = []
    for s in STRATEGIES:
        d = cell_config(cfg, s, 101, Path("runs")).model_dump(mode="json")
        assert d["mode"] == ("local" if s.startswith("llm") else "scripted")
        d.pop("mode")
        dumps.append(d)
    assert all(d == dumps[0] for d in dumps)
    assert dumps[0]["budget"]["decision_calls"] == cfg.budget.decision_calls
    assert dumps[0]["training"]["n_jobs"] == 1


# ----------------------------------------------------------------------------- freeze


def test_plan_is_idempotent_and_a_protocol_change_is_refused(tmp_path):
    bench = planned(tmp_path)
    fp = runner.status(bench)["fingerprint"]
    again = runner.plan(tmp_path / "tb.toml", tmp_path / "b", repo_root=tmp_path)
    assert again["fingerprint"] == fp
    (tmp_path / "protocol.md").write_text("# edited after the freeze\n", encoding="utf-8")
    with pytest.raises(runner.BenchmarkError, match="fingerprint"):
        runner.verify_frozen(bench, repo_root=tmp_path)
    with pytest.raises(runner.BenchmarkError, match="fingerprint"):
        runner.run(bench, repo_root=tmp_path)
    with pytest.raises(runner.BenchmarkError, match="frozen"):
        runner.plan(tmp_path / "tb.toml", tmp_path / "b", repo_root=tmp_path)


def test_full_kind_requires_explicit_confirmation(tmp_path, monkeypatch):
    bench = planned(tmp_path)
    full = load_benchmark_config("configs/benchmark/full.toml")
    monkeypatch.setattr(runner, "verify_frozen", lambda *a, **k: "x")
    monkeypatch.setattr(runner, "load_frozen_config", lambda _: full)
    with pytest.raises(runner.BenchmarkError, match="confirm-full"):
        runner.run(bench, repo_root=tmp_path)
    explo = BenchmarkConfig.model_validate({**full.model_dump(), "kind": "exploratory"})
    monkeypatch.setattr(runner, "load_frozen_config", lambda _: explo)
    with pytest.raises(runner.BenchmarkError, match="confirm-full"):
        runner.run(bench, repo_root=tmp_path)


# ----------------------------------------------------------------------------- holdout lock


def test_development_locks_selection_without_touching_the_holdout(developed):
    _root, bench = developed
    cfg = runner.load_frozen_config(bench)
    for cid, c in cells(bench).items():
        assert c["status"] == "developed" and c["holdout_json"] is None
        rec = json.loads(c["record_json"])
        assert rec["selection"]["selection_locked"]
        assert not any(k.startswith("holdout") for k in rec["development"])
        fin = open_store(
            cell_config(cfg, c["strategy"], c["seed"], bench / "runs"), cid
        ).finalization()
        assert fin["status"] == "selection_locked"
        assert fin["metrics"] is None and fin["holdout_evaluations_completed"] == 0
    rows = report.raw_rows(bench)
    assert all(r.get("holdout_macro_f1") is None for r in rows)


def test_finalize_refuses_while_any_cell_is_open(tmp_path):
    bench = planned(tmp_path)
    with pytest.raises(runner.BenchmarkError, match="not closed"):
        runner.finalize(bench, repo_root=tmp_path, echo=lambda *_: None)


def test_batch_finalize_scores_each_holdout_once(developed, tmp_path):
    root, bench = copy_of(developed, tmp_path)
    first = runner.finalize(bench, repo_root=root, echo=lambda *_: None)
    assert first["finalized_now"] == 2 and first["selections_manifest_sha256"]
    second = runner.finalize(bench, repo_root=root, echo=lambda *_: None)
    assert second["finalized_now"] == 0  # nothing re-scored
    cfg = runner.load_frozen_config(bench)
    for cid, c in cells(bench).items():
        assert c["status"] == "finalized"
        fin = open_store(
            cell_config(cfg, c["strategy"], c["seed"], bench / "runs"), cid
        ).finalization()
        assert fin["holdout_evaluations_completed"] == 1
    manifest = json.loads((bench / "selection_manifest.json").read_text())
    assert manifest["sha256"] == first["selections_manifest_sha256"]


# ----------------------------------------------------------------------------- resume


def test_interrupted_cell_resumes_and_completed_cells_are_not_rerun(developed, tmp_path):
    root, bench = copy_of(developed, tmp_path)
    con = sqlite3.connect(bench / runner.DB)
    with con:  # simulate a benchmark process killed while this cell was running
        con.execute("UPDATE cells SET status='running', record_json=NULL WHERE position=1")
    con.close()
    before = cells(bench)
    out = run_all(bench, root)
    assert out["executed_now"] == 1
    after = cells(bench)
    target = next(c for c, r in before.items() if r["position"] == 1)
    other = next(c for c in before if c != target)
    assert after[target]["status"] == "developed"
    assert after[target]["sessions"] == before[target]["sessions"] + 1
    assert after[other]["sessions"] == before[other]["sessions"]  # untouched
    con = sqlite3.connect(bench / runner.DB)
    kinds = [k for (k,) in con.execute("SELECT kind FROM log WHERE cell_id=?", (target,))]
    con.close()
    assert "interrupted" in kinds
    assert run_all(bench, root)["executed_now"] == 0


# ----------------------------------------------------------------------------- analysis


def test_outcome_threshold_and_missing_values():
    assert analysis.outcome(0.004, 0.01) == "tie"
    assert analysis.outcome(-0.02, 0.01) == "loss"
    assert analysis.outcome(0.01, 0.01) == "win"
    assert analysis.outcome(None, 0.01) is None
    rows = [
        {"task_id": "t", "seed": 1, "strategy": "random_search", "holdout_macro_f1": 0.80},
        {"task_id": "t", "seed": 1, "strategy": "llm_multi_agent", "holdout_macro_f1": None},
        {"task_id": "t", "seed": 2, "strategy": "random_search", "holdout_macro_f1": 0.70},
        {"task_id": "t", "seed": 2, "strategy": "llm_multi_agent", "holdout_macro_f1": 0.75},
    ]
    _detail, summary = analysis.paired(rows, 0.01)
    (s,) = summary
    assert (s["strategy_a"], s["strategy_b"]) == ("llm_multi_agent", "random_search")
    assert s["pairs"] == 1 and s["excluded_pairs"] == 1 and s["excluded"] == "t/s1"
    assert s["mean_difference"] == pytest.approx(0.05) and s["wins_a"] == 1
    agg = analysis.aggregate(
        [{**r, "completed": r["holdout_macro_f1"] is not None, "total_tokens": None} for r in rows]
    )
    llm = next(a for a in agg if a["scope"] == "all" and a["strategy"] == "llm_multi_agent")
    assert llm["total_tokens_mean"] is None  # missing is not zero
    assert llm["with_holdout"] == 1 and llm["planned_runs"] == 2


def test_vectorised_macro_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (50, 120))
    p = np.where(rng.random((50, 120)) < 0.8, y, 1 - y)
    p[0] = 1  # one class never predicted: zero_division=0 convention
    want = [f1_score(y[i], p[i], average="macro", zero_division=0) for i in range(50)]
    assert _macro_f1(y, p) == pytest.approx(want, abs=1e-12)


def test_paired_holdout_comparison_agrees_with_the_stored_scores(developed, tmp_path):
    root, bench = copy_of(developed, tmp_path)
    runner.finalize(bench, repo_root=root, echo=lambda *_: None)
    cfg = runner.load_frozen_config(bench)
    rows = {r["strategy"]: r for r in report.raw_rows(bench)}
    a, b = rows["scripted_multi_agent"], rows["random_search"]
    out = paired_holdout_comparison(
        cell_config(cfg, a["strategy"], a["seed"], bench / "runs"),
        a["cell_id"],
        cell_config(cfg, b["strategy"], b["seed"], bench / "runs"),
        b["cell_id"],
        resamples=300,
        seed=5,
    )
    assert out["delta_macro_f1"] == pytest.approx(
        a["holdout_macro_f1"] - b["holdout_macro_f1"], abs=1e-9
    )
    lo, hi = out["bootstrap_95"]
    assert lo <= out["delta_macro_f1"] <= hi
    again = paired_holdout_comparison(
        cell_config(cfg, a["strategy"], a["seed"], bench / "runs"),
        a["cell_id"],
        cell_config(cfg, b["strategy"], b["seed"], bench / "runs"),
        b["cell_id"],
        resamples=300,
        seed=5,
    )
    assert again == out  # seeded and read-only: no extra holdout evaluation recorded
    store = open_store(cell_config(cfg, a["strategy"], a["seed"], bench / "runs"), a["cell_id"])
    assert store.finalization()["holdout_evaluations_completed"] == 1


# ----------------------------------------------------------------------------- report


def test_report_rebuilds_identically_and_hides_holdout_before_finalize(developed, tmp_path):
    _root, bench = copy_of(developed, tmp_path)
    one = report.write_report(bench)
    assert one["holdout_revealed"] is False
    res = bench / "results"
    first = {p.name: p.read_bytes() for p in res.glob("*") if p.is_file()}
    report.write_report(bench)
    second = {p.name: p.read_bytes() for p in res.glob("*") if p.is_file()}
    assert first == second
    md = (res / "benchmark_report.md").read_text()
    assert md.startswith("# PILOT RESULTS") and "Holdout revealed: **no**" in md
    assert "holdout F1" not in md
    for name in charts.CHARTS:
        assert (res / "charts" / name).read_text().startswith("<svg")


def test_charts_are_explicit_about_missing_data_and_keep_colors_fixed():
    svg = charts.tokens_by_architecture([])
    assert "No LLM runs" in svg
    rows = [
        {
            "task_id": "t",
            "seed": 1,
            "strategy": "llm_multi_agent",
            "cv_macro_f1": 0.8,
            "wall_seconds": 10.0,
        }
    ]
    assert charts.COLOR["llm_multi_agent"] in charts.quality_vs_time(rows, "cv_macro_f1", "CV")
    assert charts.COLOR["random_search"] not in charts.quality_vs_time(rows, "cv_macro_f1", "CV")


def test_unavailable_model_leaves_the_llm_cell_resumable_not_failed(tmp_path):
    body = (
        PILOT.replace(
            'strategies = ["random_search", "scripted_multi_agent"]',
            'strategies = ["llm_single_agent"]',
        )
        + '[model]\nbase_url = "http://127.0.0.1:9"\ntimeout_seconds = 5\n'
    )
    out = runner.plan(write_cfg(tmp_path, "nollm", body), tmp_path / "b", repo_root=tmp_path)
    bench = Path(out["bench_dir"])
    res = run_all(bench, tmp_path)
    assert res["counts"] == {"interrupted": 1}
    (c,) = cells(bench).values()
    assert "model unavailable" in c["error"]
    assert c["record_json"] is None  # no development record, no selection
    assert not (bench / "runs" / c["run_id"]).exists()  # never silently run as scripted


def test_vault_paired_difference_has_the_right_sign_and_value():
    import pandas as pd

    from experimentlab.finalize import FinalizationService

    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 200)
    good = np.where(rng.random(200) < 0.9, y, 1 - y)
    bad = np.where(rng.random(200) < 0.6, y, 1 - y)
    X = pd.DataFrame({"x": np.zeros(200)}, index=range(1000, 1200))
    vault = FinalizationService(X, y, "split-x")
    out = vault.paired_difference(list(X.index), good.tolist(), bad.tolist(), resamples=400)
    want = f1_score(y, good, average="macro") - f1_score(y, bad, average="macro")
    assert want > 0.1 and out["delta_macro_f1"] == pytest.approx(want, abs=1e-12)
    assert out["share_resamples_a_better"] > 0.95
    assert out["n_rows"] == 200 and out["disagreeing_rows"] == int((good != bad).sum())
    with pytest.raises(Exception, match="row order"):
        vault.paired_difference(list(X.index)[::-1], good.tolist(), bad.tolist())


# ----------------------------------------------------------------------------- views


def _row(strategy, task="t", seed=1, **kw):
    base = {
        "cell_id": f"{task}__s{seed}__{strategy}",
        "task_id": task,
        "seed": seed,
        "strategy": strategy,
        "status": "finalized",
        "run_status": "COMPLETED",
        "completed": True,
        "selection_locked": True,
        "selected_is_baseline": False,
        "termination_reason": "candidate_budget_exhausted",
    }
    return {**base, **kw}


def test_outcomes_separate_deliberate_baseline_from_failed_fallback():
    done_base = _row("random_search", selected_is_baseline=True)
    failed_fb = _row(
        "llm_multi_agent",
        run_status="FAILED",
        completed=False,
        selected_is_baseline=True,
        termination_reason="unrecoverable_failure",
        rejections_by_class={"evidence_validation": 3, "invalid_arguments": 1},
        last_rejection_class="hypothesis_rule",
    )
    assert analysis.run_outcome(done_base) == "completed_baseline_selected"
    assert analysis.run_outcome(failed_fb) == "failed_fallback_baseline"
    assert analysis.failure_category(done_base) is None
    assert analysis.failure_category(failed_fb) == "evidence_validation"
    assert analysis.run_outcome(_row("x", status="interrupted", completed=False)) == (
        "not_terminal"
    )


@pytest.mark.parametrize(
    ("kw", "category"),
    [
        ({"termination_reason": "repeated_invalid_decisions"}, "repeated_invalid_decisions"),
        ({"termination_reason": "context_overflow"}, "model_inference"),
        ({"termination_reason": "no_progress"}, "orchestration_failure"),
        (
            {"termination_reason": "unrecoverable_failure", "inference_failures": 2},
            "model_inference",
        ),
        (
            {
                "termination_reason": "unrecoverable_failure",
                "failed_trials": 2,
                "successful_trials": 0,
            },
            "training_failure",
        ),
        (
            {
                "termination_reason": "unrecoverable_failure",
                "last_rejection_class": "invalid_arguments",
            },
            "invalid_structured_decision",
        ),
        (
            {"run_status": None, "status": "failed", "error": "cell timed out after 2700 s"},
            "timeout",
        ),
        ({"run_status": None, "status": "failed", "error": "process exited 1"}, "infrastructure"),
        ({"status": "interrupted"}, "infrastructure"),
    ],
)
def test_failure_categories(kw, category):
    r = _row("llm_single_agent", **{"run_status": "FAILED", "completed": False, **kw})
    assert analysis.failure_category(r) == category


def test_completed_stop_categories():
    assert analysis.stop_category(_row("a")) == "candidate_budget_used"
    assert analysis.stop_category(_row("a", termination_reason="timeout")) == "timeout"
    assert (
        analysis.stop_category(_row("a", termination_reason="insufficient_decision_budget"))
        == "budget_exhaustion"
    )
    assert analysis.stop_category(_row("a", termination_reason="no_improvement")) == (
        "agent_early_stop"
    )
    assert analysis.stop_category(_row("a", completed=False)) is None


def test_predictive_view_excludes_failed_fallbacks_and_discloses_the_pair():
    rows = [
        _row("random_search", holdout_macro_f1=0.80, cv_macro_f1=0.8),
        _row(
            "llm_multi_agent",
            holdout_macro_f1=0.70,
            cv_macro_f1=0.7,
            completed=False,
            run_status="FAILED",
            termination_reason="unrecoverable_failure",
        ),
    ]
    agg = {a["strategy"]: a for a in analysis.aggregate(rows) if a["scope"] == "all"}
    d = agg["llm_multi_agent"]
    assert d["with_holdout"] == 0 and d["holdout_macro_f1_mean"] is None  # predictive view
    assert d["fallback_inclusive_n"] == 1 and d["fallback_inclusive_holdout_macro_f1_mean"] == 0.7
    assert d["failed_runs"] == 1 and d["failed_with_fallback_selection"] == 1
    _, main = analysis.paired(analysis.predictive_rows(rows), 0.01)
    pair = next(
        p
        for p in main
        if {p["strategy_a"], p["strategy_b"]} == {"random_search", "llm_multi_agent"}
    )
    assert pair["pairs"] == 0 and pair["excluded_pairs"] == 1
    _, fb = analysis.paired(rows, 0.01)
    pair = next(
        p for p in fb if {p["strategy_a"], p["strategy_b"]} == {"random_search", "llm_multi_agent"}
    )
    assert pair["pairs"] == 1
    scopes = {a["scope"] for a in analysis.aggregate(rows)}
    assert scopes == {"all", "t", "seed 1"}


def test_selection_record_reads_the_baseline_kind():
    from experimentlab.benchmark.records import selection_record

    class _Store:
        def __init__(self, kind):
            self.kind = kind

        def finalization(self):
            sel = {
                "selected_trial_id": "T02",
                "selected": {
                    "kind": self.kind,
                    "family": "logistic_regression",
                    "spec": {},
                    "mean_macro_f1": 0.8,
                    "std_macro_f1": 0.01,
                    "fold_macro_f1": [0.8, 0.8, 0.8],
                },
                "eligible": [],
            }
            return {"selection": sel, "selection_sha256": "x"}

    assert selection_record(_Store("baseline"))["selected_is_baseline"] is True
    assert selection_record(_Store("candidate"))["selected_is_baseline"] is False


def test_integrity_checks_pass_then_detect_tampering(developed, tmp_path):
    from experimentlab.benchmark.integrity import verify

    root, bench = copy_of(developed, tmp_path)
    before = {c["check"]: c["result"] for c in verify(bench, repo_root=root)["checks"]}
    assert before["matrix"] == before["paired_splits"] == before["equal_budgets"] == "PASS"
    assert before["holdout_sealed_during_development"] == "PASS"
    assert before["selection_manifest"] == before["holdout_once"] == "SKIP"
    runner.finalize(bench, repo_root=root, echo=lambda *_: None)
    after = verify(bench, repo_root=root)
    assert after["ok"], after
    assert {c["check"]: c["result"] for c in after["checks"]}["holdout_once"] == "PASS"
    # a tampered manifest file is detected
    m = json.loads((bench / "selection_manifest.json").read_text())
    first = next(iter(m["selections"]))
    m["selections"][first] = "0" * 64
    (bench / "selection_manifest.json").write_text(json.dumps(m))
    res = {c["check"]: c["result"] for c in verify(bench, repo_root=root)["checks"]}
    assert res["selection_manifest"] == "FAIL"
    # a changed protocol document is detected
    (root / "protocol.md").write_text("# edited\n", encoding="utf-8")
    res = {c["check"]: c["result"] for c in verify(bench, repo_root=root)["checks"]}
    assert res["frozen"] == "FAIL"


@pytest.mark.parametrize(
    ("outcome", "feedback", "cls"),
    [
        ("schema_invalid", "x", "invalid_structured_decision"),
        ("invalid_json", None, "invalid_structured_decision"),
        (
            "semantic_invalid",
            "invalid experiment_proposal payload: 1 validation error for ExperimentProposal "
            "spec.logistic_regression.alpha Input should be greater than or equal to 0.001",
            "invalid_arguments",
        ),
        (
            "semantic_invalid",
            "G4 novelty: duplicate experiment: spec a697 tried",
            "duplicate_proposal",
        ),
        (
            "semantic_invalid",
            "G5 evidence: the hypothesis is not a meaningful testable statement",
            "hypothesis_rule",
        ),
        (
            "semantic_invalid",
            "an approval must cite at least one completed trial it was weighed against",
            "evidence_validation",
        ),
        ("semantic_invalid", "the stop reason is not true", "invalid_semantic_decision"),
        ("unauthorized", "role x may not", "unauthorized_action"),
        ("transport_error", "refused", "model_inference"),
        ("policy_error", "KeyError", "policy_error"),
    ],
)
def test_rejection_classes(outcome, feedback, cls):
    from experimentlab.benchmark.records import rejection_class

    assert rejection_class(outcome, feedback) == cls
