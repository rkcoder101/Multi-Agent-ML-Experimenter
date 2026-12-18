"""Command-line interface.

Exit codes: 0 success · 1 doctor found a FAIL · 2 usage, config or invalid data ·
3 the task needs human clarification (edit the task spec JSON and rerun).

Phase 1: doctor, config, fixture. Phase 2: dataset, validate, baseline.
Phase 3: ``run start|status|list|history|trace|questions|answer|pause|resume|cancel`` —
multi-agent runs in SCRIPTED mode (deterministic rules, no language model).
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
    return parser


def _add_run_parser(sub) -> None:
    run = sub.add_parser(
        "run",
        help="Multi-agent runs (scripted mode): start, inspect, pause, resume, cancel.",
        description="All agent decisions in this phase come from deterministic scripted "
        "policies. No language model is called.",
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
        print(f"run {st['run_id']} [{st['mode']} mode: deterministic rules, no LLM]")
        print(
            f"  status {st['status']}  stage {st['stage']}  next {st['next_actor']}  "
            f"task spec v{st['task_spec_version']}"
        )
        if st["termination_reason"]:
            print(f"  stopped: {st['termination_reason']} — {st['termination_detail']}")
        b = st["budget"]
        print(
            f"  decisions {b['decisions']}  candidate trials {b['candidate_trials']}  "
            f"invalid {b['invalid_decisions']}  revisions {b['revision_requests']}  "
            f"escalations {b['escalations']}  active {b['active_seconds']:.1f}s"
        )
        print(
            f"  trials {st['trials']}  stale {st['stale_trials']}  "
            f"open questions {st['open_questions']}"
        )
        if st["open_questions"]:
            print(f"  -> experimentlab run questions {run_id}")
    return EXIT_CLARIFY if st["status"] == "WAITING_FOR_HUMAN" else EXIT_OK


def _run_command(args) -> int:
    from experimentlab.orchestration import service as runs
    from experimentlab.orchestration.report import build_report, history_rows, trace_lines

    config = _run_config(args)
    cmd = args.run_command
    if cmd == "start":
        run_id, _ = runs.start_run(
            args.data,
            args.task,
            config,
            run_id=args.run_id,
            max_steps=args.steps,
            faults=_faults(args),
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
