"""Command-line interface.

Exit codes: 0 success · 1 doctor found a FAIL · 2 usage, config or invalid data ·
3 the task needs human clarification (edit the task spec JSON and rerun).

Phase 1: doctor, config, fixture. Phase 2: dataset, validate, baseline.
Phase 3: ``run start|status|list|history|trace|questions|answer|pause|resume|cancel`` —
multi-agent runs. Phase 4: ``llm check|probe`` and ``run stats``. The mode comes from the
config: ``scripted`` (deterministic rules, no model) or ``local`` (a local Ollama model).
Ollama is never needed for scripted mode, help, baselines or the offline tests.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from experimentlab import __version__
from experimentlab.config import ConfigError, load_config
from experimentlab.contracts import ValidationReport
from experimentlab.data.builtin import write_breast_cancer
from experimentlab.data.loader import DataValidationError
from experimentlab.doctor import format_results, run_doctor
from experimentlab.fixtures import write_fixture
from experimentlab.orchestration.service import RunError
from experimentlab.service import (
    TaskNotReady,
    load_task_spec,
    results_table,
    run_baseline,
    validate_task,
)

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_CLARIFY = 0, 1, 2, 3
EXIT_KILLED = 137  # used only by the injected crash fault


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="experimentlab",
        description="ExperimentLab: local multi-agent ML experimentation (binary, tabular).",
        epilog="Exit codes: 0 ok, 1 doctor FAIL, 2 invalid input/config, 3 needs clarification "
        "(or a run waiting for a human answer).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    doc = sub.add_parser("doctor", help="Check the local environment (Ollama is optional).")
    doc.add_argument("--config", type=Path, help="TOML config file (default: built-in defaults)")
    doc.add_argument("--no-ollama", action="store_true", help="Skip the loopback Ollama probe.")
    doc.add_argument("--json", action="store_true", help="Machine-readable output.")

    cfg = sub.add_parser("config", help="Validate or show configuration.")
    cfg_sub = cfg.add_subparsers(dest="config_command", metavar="ACTION", required=True)
    val = cfg_sub.add_parser("validate", help="Validate a TOML config file.")
    val.add_argument("path", type=Path)
    show = cfg_sub.add_parser("show", help="Print the effective configuration as JSON.")
    show.add_argument("--config", type=Path)

    fx = sub.add_parser("fixture", help="Write the seeded synthetic binary fixture and task spec.")
    fx.add_argument("--seed", type=int, default=42)
    fx.add_argument("--rows", type=int, default=600)
    fx.add_argument("--out", type=Path, default=Path("data/fixtures"))
    fx.add_argument(
        "--variant",
        choices=["base", "leaky"],
        default="base",
        help="'leaky' = CONTROLLED fixture with an injected post-outcome column (demo D).",
    )

    ds = sub.add_parser("dataset", help="Write a bundled offline dataset and its task spec.")
    ds.add_argument("name", choices=["breast-cancer"])
    ds.add_argument("--out", type=Path, default=Path("data/datasets"))

    for name, help_text in (
        ("validate", "Load a CSV and check the task; no split, no training."),
        ("baseline", "Validate, split, seal the holdout and cross-validate the Phase 2 models."),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--data", type=Path, required=True, help="Local CSV file.")
        p.add_argument("--task", type=Path, required=True, help="Task spec JSON.")
        p.add_argument("--config", type=Path, help="TOML config file.")
        p.add_argument("--json", action="store_true", help="Machine-readable output.")
    _add_run_parser(sub)
    _add_llm_parser(sub)
    pd_ = sub.add_parser(
        "predict",
        help="Predict with a finalized run's exported pipeline (verified before loading).",
    )
    pd_.add_argument("--run-id", required=True, help="A finalized run.")
    pd_.add_argument("--input", type=Path, required=True, help="CSV with the feature columns.")
    pd_.add_argument("--output", type=Path, required=True, help="Where to write predictions.")
    pd_.add_argument("--force", action="store_true", help="Overwrite an existing output file.")
    pd_.add_argument("--config", type=Path, help="TOML config file.")
    pd_.add_argument("--runs-dir", type=Path, help="Override the runs directory.")
    pd_.add_argument("--json", action="store_true")
    ui = sub.add_parser("ui", help="Launch the local dashboard (127.0.0.1 only).")
    ui.add_argument("--port", type=int, default=8501)
    ui.add_argument("--config", type=Path, help="TOML config file.")
    ui.add_argument("--runs-dir", type=Path, help="Override the runs directory.")
    _add_benchmark_parser(sub)
    wk = sub.add_parser(
        "worker",
        help="Internal: execute one dashboard job (started by the dashboard, not by hand).",
    )
    wk.add_argument("job_id")
    wk.add_argument("--config", type=Path, help="TOML config file.")
    wk.add_argument("--runs-dir", type=Path, help="Override the runs directory.")
    return parser


def _add_benchmark_parser(sub) -> None:
    bm = sub.add_parser(
        "benchmark",
        help="Phase 6 strategy benchmark: validate, plan, pilot, run, status, resume, "
        "finalize, report.",
    )
    acts = bm.add_subparsers(dest="bench_command", metavar="ACTION", required=True)
    common = {
        "--root": dict(
            type=Path,
            default=Path("benchmarks"),
            help="Folder holding benchmark folders (default: benchmarks/).",
        ),
        "--source-dir": dict(
            type=Path,
            default=Path("data/benchmark"),
            help="Where user-supplied public datasets live.",
        ),
    }

    def add(name, text, *, config=False, bench=False):
        p = acts.add_parser(name, help=text)
        if config:
            p.add_argument("config", type=Path, help="Benchmark TOML (configs/benchmark/).")
        if bench:
            p.add_argument("bench_dir", type=Path, help="Benchmark folder created by plan.")
        for flag, kw in common.items():
            if flag == "--root" and bench:
                continue
            p.add_argument(flag, **kw)
        p.add_argument("--json", action="store_true")
        return p

    add("validate", "Validate a benchmark config and show its cells (writes nothing).", config=True)
    add(
        "plan",
        "Materialise data, freeze the protocol fingerprint and the cell matrix.",
        config=True,
    )
    pi = add("pilot", "Plan and run a pilot config (pilot tasks only).", config=True)
    pi.add_argument("--max-cells", type=int)
    for name, text in (
        ("run", "Run open cells of a planned benchmark, in order."),
        ("resume", "Same as run: continue after an interruption."),
    ):
        r = add(name, text, bench=True)
        r.add_argument("--max-cells", type=int)
        r.add_argument(
            "--confirm-full",
            action="store_true",
            help="Required to execute a FULL benchmark (explicit approval).",
        )
    add("status", "Cell matrix and counts.", bench=True)
    add(
        "finalize",
        "Lock the selection manifest, then score every holdout once (batch).",
        bench=True,
    )
    add("report", "Rebuild every result artifact and chart from persisted records.", bench=True)
    add(
        "verify",
        "Read-only integrity checks: matrix, fingerprint, paired splits, equal budgets, "
        "sealed holdout, selection manifest, one holdout evaluation per run.",
        bench=True,
    )
    cell = acts.add_parser("_cell", help=argparse.SUPPRESS)
    cell.add_argument("bench_dir", type=Path)
    cell.add_argument("cell_id")
    cell.add_argument("--source-dir", type=Path, default=Path("data/benchmark"))


def _benchmark_command(args) -> int:
    from experimentlab.benchmark import report, runner
    from experimentlab.benchmark.protocol import load_benchmark_config

    cmd = args.bench_command
    if cmd == "_cell":
        rec = runner.execute_cell(args.bench_dir, args.cell_id, source_dir=args.source_dir)
        return EXIT_OK if rec["selection"].get("selection_locked") else EXIT_FAIL
    try:
        if cmd == "validate":
            cfg = load_benchmark_config(args.config)
            cells = runner.cell_order(cfg)
            out = {
                "benchmark_id": cfg.benchmark_id,
                "kind": cfg.kind,
                "cells": len(cells),
                "llm_cells": sum(c[2] in ("llm_single_agent", "llm_multi_agent") for c in cells),
                "order": [runner.cell_id(*c) for c in cells],
            }
        elif cmd in ("plan", "pilot"):
            cfg = load_benchmark_config(args.config)
            if cmd == "pilot" and cfg.kind != "pilot":
                raise runner.BenchmarkError("`benchmark pilot` takes a pilot config only")
            out = runner.plan(args.config, args.root, source_dir=args.source_dir)
            out.pop("datasets", None)
            if cmd == "pilot":
                out = runner.run(
                    out["bench_dir"], max_cells=args.max_cells, source_dir=args.source_dir
                )
                report.write_report(runner.bench_dir_for(cfg, args.root))
        elif cmd in ("run", "resume"):
            out = runner.run(
                args.bench_dir,
                max_cells=args.max_cells,
                allow_full=args.confirm_full,
                source_dir=args.source_dir,
            )
        elif cmd == "status":
            out = runner.status(args.bench_dir)
        elif cmd == "finalize":
            out = runner.finalize(args.bench_dir, source_dir=args.source_dir)
            out |= report.write_report(args.bench_dir)
        elif cmd == "verify":
            from experimentlab.benchmark.integrity import verify

            out = verify(args.bench_dir, source_dir=args.source_dir)
            print(json.dumps(out, indent=2))
            return EXIT_OK if out["ok"] else EXIT_FAIL
        else:
            out = report.write_report(args.bench_dir)
    except (runner.BenchmarkError, ConfigError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if args.json or cmd in ("plan", "report", "validate"):
        print(json.dumps(out, indent=2, default=str))
    else:
        print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2, default=str))
        for r in out.get("rows", []):
            print(
                f"  {r['position'] + 1:>3} {r['cell_id']:<48} {r['status']:<12} "
                f"{r['wall_seconds']:>7.0f}s  {r['error'] or ''}"
            )
    return EXIT_OK


def _add_llm_parser(sub) -> None:
    llm = sub.add_parser(
        "llm",
        help="Local-model diagnostics (local mode): check the model, probe a role.",
        description="Loopback Ollama only. Nothing is downloaded; nothing leaves the machine.",
    )
    acts = llm.add_subparsers(dest="llm_command", metavar="ACTION", required=True)
    ck = acts.add_parser(
        "check", help="Is the configured model installed locally? Run one structured reply."
    )
    ck.add_argument("--config", type=Path, help="TOML config with an [ollama] model.")
    ck.add_argument("--no-generate", action="store_true", help="Only check availability.")
    ck.add_argument("--json", action="store_true")
    pr = acts.add_parser(
        "probe",
        help="Dry run: what would ROLE decide on a run's current state? Not recorded.",
    )
    pr.add_argument("run_id")
    pr.add_argument(
        "--role", required=True, choices=["supervisor", "auditor", "designer", "reviewer"]
    )
    pr.add_argument("--config", type=Path, help="TOML config with an [ollama] model.")
    pr.add_argument("--runs-dir", type=Path, help="Override the runs directory.")
    pr.add_argument("--json", action="store_true")


def _add_run_parser(sub) -> None:
    run = sub.add_parser(
        "run",
        help="Multi-agent runs: start, inspect, pause, resume, cancel.",
        description="The config's mode decides who makes agent decisions: 'scripted' "
        "(deterministic rules, no model) or 'local' (a local Ollama model). Every run records "
        "its mode; a run never switches mode.",
    )
    acts = run.add_subparsers(dest="run_command", metavar="ACTION", required=True)

    def common(p, with_id=True):
        if with_id:
            p.add_argument("run_id")
        p.add_argument("--config", type=Path, help="TOML config file.")
        p.add_argument("--runs-dir", type=Path, help="Override the runs directory.")
        p.add_argument("--json", action="store_true", help="Machine-readable output.")

    st = acts.add_parser("start", help="Create a run and execute it until it stops or pauses.")
    st.add_argument("--data", type=Path, required=True)
    st.add_argument("--task", type=Path, required=True)
    st.add_argument("--run-id", help="Explicit run id (default: timestamp-dataset-sha).")
    st.add_argument(
        "--corrupt-first-reply",
        choices=["designer", "reviewer", "supervisor", "auditor"],
        help="DIAGNOSTIC ONLY (local mode, CLI only; never offered by the dashboard): corrupt "
        "this role's first model reply so the engine rejects it and the model must repair it. "
        "The run is labelled CONTROLLED in its report.",
    )
    common(st, with_id=False)
    for p in (st, rs := acts.add_parser("resume", help="Continue a paused or crashed run.")):
        p.add_argument("--steps", type=int, help="Pause after N steps in this session.")
        p.add_argument(
            "--fault",
            choices=["crash-after-reservation"],
            help="TEST ONLY: kill the process right after the Nth candidate is reserved.",
        )
        p.add_argument("--fault-at", type=int, default=1, help="N for --fault (default 1).")
    common(rs)
    for name, text in (
        ("status", "Lifecycle, stage, budgets and trial counts."),
        ("history", "Lifecycle events: state changes, crashes recovered, human answers."),
        ("questions", "Open human questions with explanations and choices."),
        ("pause", "Pause before the next step."),
        ("cancel", "Cancel the run (terminal)."),
        ("report", "Rebuild and print report.md from the run database."),
        ("stats", "Decision attempts, tokens, latency and validity (local mode)."),
    ):
        common(acts.add_parser(name, help=text))
    tr = acts.add_parser("trace", help="Event timeline: actor -> recipient, action, evidence.")
    tr.add_argument("--agent", choices=["supervisor", "auditor", "designer", "reviewer"])
    tr.add_argument("--verbose", action="store_true", help="Include message payloads.")
    common(tr)
    an = acts.add_parser("answer", help="Answer an open human question.")
    common(an)
    an.add_argument("request_id")
    an.add_argument(
        "--choice",
        action="append",
        required=True,
        metavar="FINDING=CHOICE",
        help="e.g. F03=unavailable_at_prediction (repeat for each finding)",
    )
    common(acts.add_parser("list", help="List runs."), with_id=False)
    common(
        acts.add_parser(
            "recommend",
            help="Deterministic CV selection right now (not locked; the holdout stays sealed).",
        )
    )
    fz = acts.add_parser(
        "finalize",
        help="Lock the CV selection, refit on development rows, score the sealed holdout once, "
        "export the pipeline and reports.",
    )
    common(fz)
    fz.add_argument(
        "--confirm", action="store_true", help="Required: authorises the one-time holdout use."
    )
    fz.add_argument(
        "--recover",
        action="store_true",
        help="Continue an interrupted or failed finalization from its recorded stage.",
    )
    common(acts.add_parser("results", help="Stored final results of a finalized run."))
    ex = acts.add_parser("export", help="Verify the exported bundle; optionally zip a copy.")
    common(ex)
    ex.add_argument("--zip", type=Path, help="Write a .zip copy of the verified bundle here.")


def _run_config(args):
    config = load_config(args.config)
    if args.runs_dir is not None:
        config = config.model_copy(update={"runs_dir": args.runs_dir})
    return config


def _faults(args):
    from experimentlab.orchestration.engine import Faults

    if not getattr(args, "fault", None):
        return None

    def die() -> None:  # a real, unclean process exit: no cleanup, no commit
        print(
            f"FAULT INJECTED: process killed after reserving candidate {args.fault_at}",
            file=sys.stderr,
            flush=True,
        )
        os._exit(EXIT_KILLED)

    return Faults(crash_after_reservation=args.fault_at, crash=die)


def _print_state(config, run_id: str, as_json: bool) -> int:
    from experimentlab.orchestration import service as runs

    st = runs.run_status(config, run_id)
    if as_json:
        print(json.dumps(st, indent=2))
    else:
        print(f"run {st['run_id']} [{mode_label(st)}]")
        print(
            f"  status {st['status']}  stage {st['stage']}  next {st['next_actor']}  "
            f"task spec v{st['task_spec_version']}"
        )
        if st["termination_reason"]:
            print(f"  stopped: {st['termination_reason']} — {st['termination_detail']}")
        if st.get("pause_reason"):
            print(f"  paused because: {st['pause_reason']}")
        b = st["budget"]
        print(
            f"  decisions {b['decisions']}  candidate trials {b['candidate_trials']}  "
            f"invalid {b['invalid_decisions']}  revisions {b['revision_requests']}  "
            f"escalations {b['escalations']}  active {b['active_seconds']:.1f}s"
        )
        if st["mode"] == "local":
            print(f"  tokens reported {b['tokens_reported']}/{b['token_limit']}")
        print(
            f"  trials {st['trials']}  stale {st['stale_trials']}  "
            f"open questions {st['open_questions']}"
        )
        if st["open_questions"]:
            print(f"  -> experimentlab run questions {run_id}")
    return EXIT_CLARIFY if st["status"] == "WAITING_FOR_HUMAN" else EXIT_OK


def mode_label(st: dict) -> str:
    if st["mode"] == "local":
        return f"local mode: decisions by local model {st.get('model') or '?'} via Ollama"
    return "scripted mode: deterministic rules, no LLM"


def _llm_command(args) -> int:
    from experimentlab.llm import diagnostics

    if args.llm_command == "check":
        config = load_config(args.config)
        out = diagnostics.check(config, generate=not args.no_generate)
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            m = out.get("model") or {}
            print(
                f"endpoint {out.get('base_url')}  model {(out.get('settings') or {}).get('model')}"
            )
            if m:
                print(
                    f"  installed locally: {m.get('model')} digest {str(m.get('digest'))[:12]} "
                    f"{m.get('parameter_size')} {m.get('quantization')} "
                    f"({m.get('size_bytes', 0) / 1e9:.2f} GB); Ollama {m.get('ollama_version')}"
                )
            if "smoke" in out:
                sm = out["smoke"]
                print(
                    f"  structured reply: valid_json={sm.get('valid_json')} "
                    f"schema_valid={sm.get('schema_valid')} sum_correct={sm.get('sum_correct')}"
                )
                print(
                    f"  wall {sm.get('wall_ms')} ms, load {sm.get('load_ms')} ms, prompt tokens "
                    f"{sm.get('prompt_tokens')}, output tokens {sm.get('output_tokens')} "
                    f"({sm.get('output_tokens_per_s')} tok/s); loaded: {sm.get('loaded')}"
                )
            if not out.get("ok"):
                print(f"  NOT USABLE ({out.get('category')}): {out.get('detail')}")
            else:
                print("  OK")
        return EXIT_OK if out.get("ok") else EXIT_FAIL
    config = _run_config(args)
    out = diagnostics.probe(config, args.run_id, args.role)
    print(json.dumps(out, indent=2) if args.json else _probe_text(out))
    return EXIT_OK if str(out.get("outcome", "")).startswith("valid") else EXIT_FAIL


def _probe_text(out: dict) -> str:
    inf = out.get("inference") or {}
    lines = [
        f"DRY RUN (not recorded): role {out['role']} on run {out['run_id']}",
        f"  outcome: {out.get('outcome')}" + (f" — {out['detail']}" if out.get("detail") else ""),
    ]
    if inf:
        lines.append(
            f"  model {inf.get('model')} prompt {inf.get('prompt_version')} "
            f"({inf.get('prompt_hash')}); actions offered {inf.get('actions_offered')}"
        )
        lines.append(
            f"  wall {inf.get('wall_ms')} ms, prompt tokens {inf.get('prompt_tokens')} "
            f"(estimated {inf.get('context_tokens_est')}), output tokens {inf.get('output_tokens')}"
        )
    if out.get("decision"):
        d = out["decision"]
        target = d.get("message_type") or (d.get("tool_call") or {}).get("tool")
        lines.append(f"  decision: {d['kind']} {target} -> {d.get('recipient') or 'tools'}")
        lines.append(f"  summary: {d['summary']}")
        lines.append(f"  evidence: {d['evidence']}")
        lines.append(f"  payload: {json.dumps(d.get('payload') or d.get('tool_call'))[:400]}")
    return "\n".join(lines)


def _run_command(args) -> int:
    from experimentlab.orchestration import service as runs
    from experimentlab.orchestration.report import build_report, history_rows, trace_lines

    config = _run_config(args)
    cmd = args.run_command
    if cmd == "start":
        policies = None
        if args.corrupt_first_reply:
            if config.mode != "local":
                raise runs.RunError("--corrupt-first-reply needs a local-mode config")
            from experimentlab.llm.policy import local_policies

            policies = local_policies(config, corrupt_role=args.corrupt_first_reply)
        run_id, _ = runs.start_run(
            args.data,
            args.task,
            config,
            run_id=args.run_id,
            max_steps=args.steps,
            faults=_faults(args),
            policies=policies,
            controlled_demo=bool(args.corrupt_first_reply),
        )
        return _print_state(config, run_id, args.json)
    if cmd == "resume":
        runs.resume_run(config, args.run_id, max_steps=args.steps, faults=_faults(args))
        return _print_state(config, args.run_id, args.json)
    if cmd == "status":
        return _print_state(config, args.run_id, args.json)
    if cmd == "list":
        rows = runs.list_runs(config)
        print(
            json.dumps(rows, indent=2)
            if args.json
            else "\n".join(f"{r['run_id']}  {r['status']}  {r['reason']}" for r in rows)
            or "no runs"
        )
        return EXIT_OK
    if cmd in ("pause", "cancel"):
        fn = runs.pause_run if cmd == "pause" else runs.cancel_run
        print(fn(config, args.run_id))
        return EXIT_OK
    if cmd in ("recommend", "finalize", "results", "export"):
        return _final_command(config, args)
    store = runs.open_store(config, args.run_id)
    if cmd == "trace":
        if args.json:
            print(json.dumps(store.events(), indent=2))
        else:
            print("\n".join(trace_lines(store, args.agent, args.verbose)))
        return EXIT_OK
    if cmd == "history":
        rows = history_rows(store)
        print(
            json.dumps(rows, indent=2)
            if args.json
            else "\n".join(
                f"{r['event_id']} {r['ts']} {r['kind']:<18} {r['summary']}" for r in rows
            )
        )
        return EXIT_OK
    if cmd == "report":
        print(build_report(store))
        return EXIT_OK
    if cmd == "stats":
        from experimentlab.llm.diagnostics import run_stats

        print(json.dumps(run_stats(store), indent=2))
        return EXIT_OK
    if cmd == "questions":
        qs = runs.pending_questions(config, args.run_id)
        if args.json:
            print(json.dumps(qs, indent=2))
        for q in [] if args.json else qs:
            print(
                f"{q['request_id']} {q['finding_id']} [{q['code']}] column "
                f"{q['column'] or '(rows)'}\n  {q['explanation']}\n  choices: "
                f"{', '.join(q['choices'])}"
            )
        if not qs and not args.json:
            print("no open questions")
        return EXIT_CLARIFY if qs else EXIT_OK
    if cmd == "answer":
        answers = {}
        for item in args.choice:
            fid, sep, choice = item.partition("=")
            if not sep:
                raise runs.RunError(f"--choice must look like F01=exclude, got {item!r}")
            answers[fid.strip()] = choice.strip()
        version = runs.answer_request(config, args.run_id, args.request_id, answers)
        print(
            f"recorded; task spec v{version} written (input file unchanged). "
            f"Continue with: experimentlab run resume {args.run_id}"
        )
        return EXIT_OK
    raise ValueError(cmd)  # pragma: no cover


def _final_command(config, args) -> int:
    from experimentlab.finalization import service as fin

    cmd = args.run_command
    if cmd == "recommend":
        rec = fin.recommend(config, args.run_id)
        if args.json:
            print(json.dumps(rec, indent=2))
            return EXIT_OK
        print(
            f"recommended (development CV only, not locked): {rec['selected_trial_id']} — "
            f"{rec['selected_description']}"
        )
        print(f"  {rec['tie_breaking']}")
        for e in rec["eligible"]:
            print(
                f"  {e['trial_id']:<4} {e['kind']:<9} mean {e['mean_macro_f1']:.4f} ± "
                f"{e['std_macro_f1']:.4f}  {e['family']}"
            )
        for e in rec["excluded"]:
            print(f"  {e['trial_id']:<4} excluded: {e['reason']}")
        if rec.get("agent_recommendation"):
            a = rec["agent_recommendation"]
            print(
                f"  agent recommendation (unverified): {a['trial_id']} — "
                + ("agrees" if a["agrees_with_selection"] else "differs")
            )
        print("  holdout: sealed (finalize with --confirm to score it once)")
        return EXIT_OK
    if cmd == "finalize":
        out = fin.finalize_run(config, args.run_id, confirm=args.confirm, recover=args.recover)
        return _print_final(out, args.json)
    out = fin.finalization_status(config, args.run_id)
    if out is None or out["status"] != "finalized":
        state = "not started" if out is None else f"{out['status']} ({out.get('error')})"
        print(f"run {args.run_id} is not finalized: {state}", file=sys.stderr)
        return EXIT_USAGE
    if cmd == "results":
        return _print_final(out, args.json)
    integ = out["integrity"]
    if args.zip is not None:
        import zipfile

        if args.zip.suffix != ".zip" or args.zip.exists():
            print("error: --zip must be a new .zip path", file=sys.stderr)
            return EXIT_USAGE
        if not integ["ok"]:
            print("error: bundle failed verification; not exporting", file=sys.stderr)
            return EXIT_FAIL
        base = Path(out["artifact_dir"])
        with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for name in sorted([*integ["files"], "manifest.json"]):
                zf.write(base / name, f"{args.run_id}/{name}")
    if args.json:
        print(json.dumps(integ | {"zip": str(args.zip) if args.zip else None}, indent=2))
    else:
        print(f"bundle {out['artifact_dir']}: {'VERIFIED' if integ['ok'] else 'FAILED'}")
        for name, f in sorted(integ["files"].items()):
            print(f"  {name:<20} {f['bytes']:>9} B  sha256 {f['sha256'][:16]}…")
        for p in integ["problems"]:
            print(f"  problem: {p}")
        if args.zip:
            print(f"  zip copy: {args.zip}")
    return EXIT_OK if integ["ok"] else EXIT_FAIL


def _print_final(out: dict, as_json: bool) -> int:
    if as_json:
        print(json.dumps(out, indent=2, default=str))
        return EXIT_OK
    sel, m = out["selection"], out["metrics"]
    h, cv = m["holdout"], m["development_cv"]
    print(
        f"run {out['run_id']}: {out['status']}"
        + (" (stored result; nothing refit or rescored)" if out["stored_result"] else "")
    )
    print(f"  selected {sel['selected_trial_id']}: {sel['selected_description']}")
    print(f"  development CV macro F1 {cv['mean_macro_f1']:.4f} ± {cv['std_macro_f1']:.4f}")
    print(
        f"  holdout ({h['n_rows']} rows): macro F1 {h['macro_f1']:.4f}, accuracy "
        f"{h['accuracy']:.4f}, balanced accuracy {h['balanced_accuracy']:.4f}, ROC-AUC "
        f"{h['roc_auc'] if h['roc_auc'] is None else round(h['roc_auc'], 4)}"
    )
    print(f"  holdout - CV macro F1: {m['holdout_minus_cv_macro_f1']:+.4f}")
    print(
        f"  fits {out['fits']}; holdout evaluations started "
        f"{out['holdout_evaluations_started']}, completed {out['holdout_evaluations_completed']}"
    )
    if out.get("integrity"):
        print(
            f"  bundle {'verified' if out['integrity']['ok'] else 'FAILED'}: {out['artifact_dir']}"
        )
    return EXIT_OK


def _predict_command(args) -> int:
    from experimentlab.predict import PredictionInputError, predict_csv

    config = _run_config(args)
    try:
        out = predict_csv(config, args.run_id, args.input, args.output, force=args.force)
    except PredictionInputError as exc:
        for p in exc.problems:
            print(f"error: {p}", file=sys.stderr)
        return EXIT_USAGE
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"wrote {out['output']} ({out['rows']} rows; counts {out['prediction_counts']})")
        for kind, cols in out["ignored_columns"].items():
            print(f"  ignored {kind} columns: {cols}")
    return EXIT_OK


def _ui_command(args) -> int:
    import subprocess

    app = Path(__file__).parent / "ui" / "app.py"
    env = dict(os.environ)
    if args.config:
        env["EXPERIMENTLAB_CONFIG"] = str(args.config.resolve())
    if args.runs_dir:
        env["EXPERIMENTLAB_RUNS_DIR"] = str(args.runs_dir.resolve())
    config = _run_config(args)
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app),
        *ui_flags(args.port, upload_mb=int(config.data.max_file_mb)),
    ]
    print(f"ExperimentLab dashboard: http://127.0.0.1:{args.port} (local only; Ctrl+C stops)")
    return subprocess.call(cmd, env=env)


def ui_flags(port: int, upload_mb: int = 50) -> list[str]:
    """Loopback only, no telemetry, no file watcher, uploads capped at the CSV limit."""
    return [
        "--server.address=127.0.0.1",
        f"--server.port={port}",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
        "--server.fileWatcherType=none",
        f"--server.maxUploadSize={max(1, upload_mb)}",
        "--server.enableCORS=true",
        "--server.enableXsrfProtection=true",
        "--client.toolbarMode=minimal",
        "--theme.base=light",
        "--theme.primaryColor=#1b64be",
        "--theme.backgroundColor=#ffffff",
        "--theme.secondaryBackgroundColor=#f5f6f8",
        "--theme.textColor=#191919",
        "--theme.linkColor=#1b64be",
        "--theme.borderColor=#e3e5e8",
        "--theme.sidebar.backgroundColor=#f5f6f8",
        "--client.showErrorDetails=type",
    ]


def format_report(report: ValidationReport) -> str:
    lines = [
        f"validation: {report.status.upper()} ({report.n_rows} rows, {report.n_columns} columns,"
        f" classes {report.class_counts})"
    ]
    for i in report.issues:
        where = f" [{i.column}]" if i.column else ""
        lines.append(f"  {i.severity.upper():<8} {i.code}{where}: {i.message}")
        if i.guidance and i.severity != "warning":
            lines.append(f"           -> {i.guidance}")
    return "\n".join(lines)


def _exit_for(report: ValidationReport) -> int:
    return {"ok": EXIT_OK, "needs_clarification": EXIT_CLARIFY}.get(report.status, EXIT_USAGE)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return EXIT_USAGE

    try:
        if args.command == "doctor":
            config = load_config(args.config)
            results = run_doctor(config, probe_ollama_enabled=not args.no_ollama)
            print(format_results(results, as_json=args.json))
            return EXIT_FAIL if any(r.status == "FAIL" for r in results) else EXIT_OK

        if args.command == "config":
            if args.config_command == "validate":
                config = load_config(args.path)
                print(f"OK: {args.path} is valid (mode={config.mode})")
            else:
                config = load_config(args.config)
                print(json.dumps(config.model_dump(mode="json"), indent=2))
            return EXIT_OK

        if args.command == "fixture":
            files = write_fixture(args.out, seed=args.seed, n_rows=args.rows, variant=args.variant)
            print(
                f"wrote {files.csv_path} ({files.n_rows} rows, positive rate "
                f"{files.positive_rate:.3f})"
            )
            print(f"wrote {files.spec_path}")
            print(f"sha256 {files.sha256}")
            return EXIT_OK

        if args.command == "dataset":
            csv_path, spec_path = write_breast_cancer(args.out)
            print(f"wrote {csv_path}\nwrote {spec_path}")
            return EXIT_OK

        if args.command == "run":
            return _run_command(args)

        if args.command == "llm":
            return _llm_command(args)

        if args.command == "predict":
            return _predict_command(args)

        if args.command == "ui":
            return _ui_command(args)

        if args.command == "benchmark":
            return _benchmark_command(args)

        if args.command == "worker":
            from experimentlab.jobs import run_job

            return run_job(_run_config(args), args.job_id)

        if args.command in ("validate", "baseline"):
            config = load_config(args.config)
            spec = load_task_spec(args.task)
            if args.command == "validate":
                _, report = validate_task(args.data, spec, config)
                print(report.model_dump_json(indent=2) if args.json else format_report(report))
                return _exit_for(report)
            run = run_baseline(args.data, spec, config)
            if args.json:
                print(json.dumps([r.model_dump(mode="json") for r in run.results], indent=2))
            else:
                print(format_report(run.report))
                print(
                    f"split {run.split.split_id}: dev {len(run.split.dev_rows)} rows "
                    f"({config.budget.cv_folds} folds), holdout {run.finalizer.holdout_size} rows "
                    f"SEALED (scores computed: {run.finalizer.scores_computed})"
                )
                print(
                    f"features: {len(run.features.numeric)} numeric, "
                    f"{len(run.features.categorical)} categorical, "
                    f"excluded {run.features.excluded or '{}'}; "
                    f"estimated width {run.features.estimated_width}"
                )
                print(results_table(run.results))
                print(f"artifacts: {run.run_dir}")
            return EXIT_OK
    except TaskNotReady as exc:
        print(format_report(exc.report), file=sys.stderr)
        return _exit_for(exc.report)
    except DataValidationError as exc:
        i = exc.issue
        print(f"error: [{i.code}] {i.message}", file=sys.stderr)
        if i.guidance:
            print(f"  -> {i.guidance}", file=sys.stderr)
        return EXIT_USAGE
    except RunError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except ValidationError as exc:
        print(f"error: invalid task spec: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    parser.error(f"unknown command {args.command!r}")
    return EXIT_USAGE  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
