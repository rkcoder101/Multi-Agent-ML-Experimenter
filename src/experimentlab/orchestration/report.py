"""Human-readable outputs rebuilt from the SQLite store alone: report.md and the trace.

Everything here is a *view* of persisted events and rows, so a report can be regenerated
for any run (including crashed or cancelled ones) without re-running anything.
"""

from __future__ import annotations

import json
from pathlib import Path

from experimentlab.contracts import TaskSpec
from experimentlab.orchestration.store import RunStore

SCRIPTED_NOTE = (
    "Mode: **scripted**. Every agent decision below was made by deterministic rules "
    "(policies.py, `scripted-v1`) — not by a language model. This is not an LLM evaluation."
)


def mode_note(store: RunStore) -> str:
    """How decisions were made in this run. Read from the run's own records only."""
    s = store.load_state()
    created = store.events(("run_created",))
    info = (created[0]["payload"].get("model") or {}) if created else {}
    if s.mode != "local":
        return SCRIPTED_NOTE
    if info.get("provider") != "ollama":
        return (
            f"Mode: **local, MOCKED provider** (`{info.get('provider')}`). Decisions came from a "
            "test double, not a language model. This is not an LLM evaluation."
        )
    policies = (created[0]["payload"].get("policies") or {}) if created else {}
    version = next(iter(policies.values()), "?")
    controlled = (
        f" **CONTROLLED SCENARIO:** fault injection `{info['fault_injection']}`; the corrupted "
        "attempt is marked `fault_injected` in the attempt records."
        if info.get("fault_injection")
        else ""
    )
    return (
        f"Mode: **local**. Agent decisions were made by the local model "
        f"`{info.get('model')}` (digest `{str(info.get('digest'))[:12]}`, "
        f"{info.get('parameter_size')} {info.get('quantization')}) through Ollama "
        f"{info.get('ollama_version')} on loopback, policy `{version.split('/')[0]}`. Every "
        "decision was validated by the deterministic engine before anything executed; "
        "training, scores and budgets are engine code." + controlled
    )


def _fmt(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}"


def _spec_text(spec: dict) -> str:
    f = spec["family"]
    if f == "random_forest":
        return (
            f"rf n={spec['n_estimators']} depth={spec['max_depth']} "
            f"leaf={spec['min_samples_leaf']} cw={spec.get('class_weight') or 'none'}"
        )
    if f == "logistic_regression":
        return f"logistic alpha={spec['alpha']:g} cw={spec.get('class_weight') or 'none'}"
    return "majority"


def trace_lines(store: RunStore, role: str | None = None, verbose: bool = False) -> list[str]:
    """One line per event: id, actor -> recipient, action, evidence, budget after."""
    lines = []
    for e in store.events():
        if role and role not in (e["actor"], e["recipient"]):
            continue
        b = e["budget"] or {}
        budget = (
            f"[d {b.get('decisions_used', 0)}/{b.get('decisions_limit', 0)} "
            f"c {b.get('candidate_trials_used', 0)}/{b.get('candidate_trials_limit', 0)}]"
            if b
            else ""
        )
        if e["kind"] == "message":
            action = e["message_type"]
            arrow = f"{e['actor']} -> {e['recipient']}"
        elif e["kind"] == "tool_call":
            action = f"tool_call {e['payload']['tool']}({json.dumps(e['payload']['arguments'])})"
            arrow = f"{e['actor']} -> tools"
        elif e["kind"] == "tool_result":
            ok = "ok" if e["payload"]["ok"] else "FAILED"
            action = f"tool_result {e['payload']['tool']} {ok}"
            arrow = f"tools -> {e['recipient']}"
        else:
            action = e["kind"]
            arrow = e["actor"]
        ev = f" evidence={','.join(e['evidence'])}" if e["evidence"] else ""
        lines.append(f"{e['event_id']} {arrow:<24} {action:<28} {budget} {e['summary']}{ev}")
        if verbose and e["kind"] == "message":
            lines.append("      payload " + json.dumps(e["payload"], sort_keys=True)[:600])
    return lines


def history_rows(store: RunStore) -> list[dict]:
    """Lifecycle history: state changes, pauses, crashes recovered, human answers."""
    keep = {
        "run_created",
        "run_recovered",
        "state_change",
        "trial_interrupted",
        "feature_plan_changed",
        "run_terminated",
    }
    out = []
    for e in store.events():
        if e["kind"] in keep or e["message_type"] in (
            "human_clarification_request",
            "human_response",
        ):
            out.append(
                {
                    "event_id": e["event_id"],
                    "ts": e["ts"],
                    "kind": e["kind"],
                    "summary": e["summary"],
                }
            )
    return out


def build_report(store: RunStore) -> str:
    s = store.load_state()
    b = s.budget
    row = store.run_row()
    lines = [
        f"# ExperimentLab run {s.run_id}",
        "",
        mode_note(store),
        "",
        f"- Status: **{s.status}** — termination reason `{s.termination_reason}`",
        f"- Detail: {s.termination_detail or '—'}",
        f"- Dataset sha256: `{row['dataset_sha256'][:16]}…`; "
        f"config sha256 `{row['config_sha256'][:12]}…`",
        f"- Feature plan: `{(s.feature_plan_id or '—')[:12]}`; "
        f"task spec version v{s.task_spec_version}",
        "- Holdout: sealed and **not scored** (finalisation is Phase 5). All scores are "
        "development cross-validation macro F1.",
        "",
        "## Budget",
        "",
        "| item | used | limit |",
        "| --- | --- | --- |",
        f"| decision calls | {b.decisions_used} | {b.decisions_limit} |",
        f"| candidate trials (beyond baselines) | {b.candidate_trials_used} | "
        f"{b.candidate_trials_limit} |",
        f"| invalid decisions | {b.invalid_decisions} | {b.invalid_limit} |",
        f"| revision requests | {b.revision_requests} | — |",
        f"| escalations (rejections) | {b.escalations} | — |",
        f"| active seconds | {b.active_seconds:.1f} | {b.wall_time_limit:.0f} |",
    ]
    if b.token_limit is not None:
        lines.append(f"| tokens reported by the model | {b.tokens_used} | {b.token_limit} |")
    counts = {
        st: sum(t["status"] == st for t in store.trials(include_stale=True) if not t["is_baseline"])
        for st in ("completed", "failed", "interrupted")
    }
    lines += [
        "",
        f"Candidate attempts: {counts['completed']} completed, {counts['failed']} failed, "
        f"{counts['interrupted']} interrupted (an interrupted attempt still counts against the "
        "candidate budget).",
        "",
        "## Task spec versions and human decisions",
        "",
    ]
    for v in store.task_spec_versions():
        lines.append(f"- v{v['version']}: {v['reason']} (sha `{v['spec_sha256'][:10]}`)")
    for r in store.human_requests():
        lines.append(f"  - {r['request_id']} [{r['status']}] answers: {json.dumps(r['answers'])}")
    spec = TaskSpec.model_validate_json(store.task_spec_row(s.task_spec_version)["spec_json"])
    lines += ["", "## Excluded features", "", "Declared in the task spec (whole run):", ""]
    lines += [f"- `{c}` — {why}" for c, why in spec.declared_exclusions.items()] or ["- none"]
    lines += ["", "Dropped inside training folds (decided on each fold's training rows only):", ""]
    per_fold: dict[str, set] = {}
    for t in store.trials():
        for f in (t["result"] or {}).get("folds", []):
            for col, why in f.get("excluded_features", {}).items():
                per_fold.setdefault(f"`{col}` — {why}", set()).add(
                    f"{t['trial_id']}/fold{f['fold']}"
                )
    lines += [f"- {k} ({', '.join(sorted(v))})" for k, v in sorted(per_fold.items())] or ["- none"]

    lines += [
        "",
        "## Findings",
        "",
        "| id | spec v | code | severity | column |",
        "| --- | --- | --- | --- | --- |",
    ]
    if not store.findings():
        lines.append("| — | — | none | — | — |")
    for f in store.findings():
        lines.append(
            f"| {f['finding_id']} | v{f['spec_version']} | {f['code']} | {f['severity']} | "
            f"{f['column_name'] or '—'} |"
        )

    lines += [
        "",
        "## Trials (development CV, macro F1)",
        "",
        "| trial | kind | spec | proposal | status | mean ± sd | folds | note |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for t in store.trials(include_stale=True):
        r = t["result"] or {}
        folds = ", ".join(f"{f['macro_f1']:.3f}" for f in r.get("folds", []))
        note = "stale (older feature plan)" if t["stale"] else (r.get("failure_reason") or "")[:60]
        lines.append(
            f"| {t['trial_id']} | {'baseline' if t['is_baseline'] else 'candidate'} | "
            f"{_spec_text(t['spec'])} | {t['proposal_id'] or '—'} | {t['status']} | "
            f"{_fmt(r.get('mean_macro_f1'))} ± {_fmt(r.get('std_macro_f1'))} | {folds} | {note} |"
        )

    lines += [
        "",
        "## Proposals and reviews",
        "",
        "| proposal | lineage/rev | spec | rationale | status | review |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for p in store.proposals():
        review = "; ".join((p["review"] or {}).get("reasons", []))[:160]
        lines.append(
            f"| {p['proposal_id']} | {p['lineage_id']}/r{p['revision']} | "
            f"{_spec_text(p['payload']['spec'])} | "
            f"{p['payload']['rationale']} | {p['status']} | {review} |"
        )
    if s.mode == "local":
        from experimentlab.llm.diagnostics import run_stats

        st = run_stats(store)
        lines += [
            "",
            "## Inference (decision attempts)",
            "",
            f"- Attempts: {st['attempts']} (= decisions used {st['decisions_used']}); "
            f"outcomes {json.dumps(st['outcomes'], sort_keys=True)}",
            f"- First-attempt valid: {st['first_attempt_valid']}; repairs succeeded: "
            f"{st['repairs_succeeded']}; invalid rate {st['invalid_rate']}",
            f"- Tokens reported: prompt {st['prompt_tokens_reported']}, output "
            f"{st['output_tokens_reported']} ({st['attempts_without_token_counts']} attempts "
            "without reported counts; never estimated)",
            f"- Latency per call: mean {st['latency_ms_mean']} ms, median "
            f"{st['latency_ms_median']} ms; total inference {st['inference_seconds_total']} s",
            "- Calls by role: "
            + ", ".join(
                f"{r} {v['accepted']}/{v['calls']} accepted" for r, v in st["by_role"].items()
            ),
        ]
    final = [e for e in store.events(("run_terminated",))]
    if final:
        lines += [
            "",
            "Best development-CV trial named at stop: "
            f"{final[-1]['payload'].get('best_trial') or '—'}",
        ]
    lines += [
        "",
        f"Events recorded: {len(store.events())}. "
        f"Full trace: `experimentlab run trace {s.run_id}`.",
        "",
    ]
    return "\n".join(lines)


def write_report(store: RunStore, directory: Path) -> Path:
    path = Path(directory) / "report.md"
    path.write_text(build_report(store), encoding="utf-8")
    (Path(directory) / "trace.txt").write_text(
        "\n".join(trace_lines(store)) + "\n", encoding="utf-8"
    )
    return path
