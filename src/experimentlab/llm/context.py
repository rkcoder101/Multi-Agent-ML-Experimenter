"""Bounded, role-specific turn context for a local model.

Input: the ``AgentObservation`` the engine built for the role (views.py already enforces
what each role may see). Output: the user message text, the evidence ids it shows, and a
record of any truncation.

Privacy rules applied here (on top of views.py):

* Columns appear only as opaque ids (``C001``…, ``TARGET``). Real column names, category
  values, class labels, file names, dataset names and task-spec free text never reach the
  prompt. The ``objective`` string from the view (which names the target) is not used.
* Finding details keep only numeric and boolean values (plus ``scope``).
* Training failure reasons keep only their leading error code, since an exception message
  can quote a data value.
* Free text written by agents (hypotheses, reasons, guidance) is shown as quoted JSON data.

Prioritisation: the turn header, budgets, the message being answered, repair feedback and
the action menu are *critical*. Trial and proposal histories, the column table and older
tool output are reduced in stages if the estimate exceeds the window. If even the critical
part does not fit, ``ContextOverflow`` is raised (the run then fails explicitly).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from experimentlab.llm.actions import FIELDS, Situation
from experimentlab.orchestration.contracts import AgentObservation
from experimentlab.orchestration.errors import ContextOverflow

CHARS_PER_TOKEN = 3.0  # deliberately pessimistic for JSON-heavy English text
OUTPUT_MARGIN_TOKENS = 64
_ID = re.compile(r"^(E\d{4,}|T\d{2,}|P\d{2,}|F\d{2,}|H\d{2,})$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


@dataclass
class TurnContext:
    text: str
    evidence_ids: list[str]
    est_tokens: int
    level: int  # 0 = full; higher = more reduced
    truncated: dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------------- sanitising


def clean_text(text: Any, limit: int = 300) -> str:
    text = _CONTROL.sub(" ", str(text))
    text = " ".join(text.split())
    return text[:limit]


def error_code(reason: Any) -> str | None:
    """'ValueError: could not convert ... "secret"' -> 'ValueError'."""
    if not reason:
        return None
    head = str(reason).split(":", 1)[0].strip()
    return clean_text(head, 60) if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_ .]{0,59}", head) else "error"


def _safe_detail(detail: dict) -> dict:
    out: dict[str, Any] = {}
    for k, v in detail.items():
        if k == "scope" and isinstance(v, str):
            out[k] = clean_text(v, 40)
        elif isinstance(v, bool) or (isinstance(v, int | float) and not isinstance(v, bool)):
            out[k] = round(v, 4) if isinstance(v, float) else v
    return out


def _j(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=True, default=str)


def _f(x: Any) -> str:
    return "null" if x is None else f"{x:.4f}"


def _spec_text(spec: dict | None) -> str:
    if not spec:
        return "?"
    keys = [k for k in spec if k not in ("family", "name")]
    inner = ", ".join(f"{k}={spec[k] if spec[k] is not None else 'null'}" for k in sorted(keys))
    return f"{spec['family']}({inner})"


def _payload(payload: dict) -> dict:
    """Message payload with failure reasons reduced to codes and text cleaned."""
    out: dict[str, Any] = {}
    for k, v in payload.items():
        if k == "failure_reason":
            out[k] = error_code(v)
        elif isinstance(v, str):
            out[k] = clean_text(v, 300)
        elif isinstance(v, list):
            out[k] = [clean_text(x, 200) if isinstance(x, str) else x for x in v][:10]
        elif isinstance(v, dict):
            out[k] = {
                clean_text(a, 40): (clean_text(b, 80) if isinstance(b, str) else b)
                for a, b in list(v.items())[:20]
            }
        else:
            out[k] = v
    return out


# ----------------------------------------------------------------------------- sections


class _Builder:
    def __init__(self, obs: AgentObservation, sit: Situation, folds: int | None):
        self.obs, self.sit, self.folds = obs, sit, folds
        self.ids: list[str] = []

    def cite(self, *ids: Any) -> None:
        for i in ids:
            if isinstance(i, str) and _ID.match(i) and i not in self.ids:
                self.ids.append(i)

    # --- critical -----------------------------------------------------------------
    def header(self) -> str:
        o = self.obs
        b = o.budget
        task = "binary classification; objective: macro F1 on development cross-validation" + (
            f" ({self.folds} folds)" if self.folds else ""
        )
        lines = [
            f"TURN: role={o.role} stage={o.stage}",
            f"TASK: {task}. Holdout data is sealed and never shown.",
            "BUDGET: "
            + ", ".join(
                f"{k}={b[k]}"
                for k in (
                    "decisions_remaining",
                    "candidate_trials_remaining",
                    "allocation_remaining",
                    "revision_requests",
                    "escalations",
                    "decisions_needed_for_next_experiment",
                    "decisions_needed_to_close",
                )
                if k in b
            ),
        ]
        return "\n".join(lines)

    def inbox(self) -> str:
        if not self.obs.inbox:
            return "MESSAGE TO YOU: none (start of the run or a new decision cycle)."
        m = self.obs.inbox[-1]
        self.cite(m.message_id, *m.evidence)
        for v in m.payload.values():
            if isinstance(v, str):
                self.cite(v)
        for v in m.payload.get("answers") or {}:
            self.cite(v)
        return (
            f"MESSAGE TO YOU: id={m.message_id} from={m.sender} type={m.message_type}\n"
            f"  payload={_j(_payload(m.payload))}\n"
            f"  summary={_j(clean_text(m.summary, 300))}"
            + (f"\n  evidence={_j(list(m.evidence))}" if m.evidence else "")
        )

    def repair(self) -> str:
        if not self.obs.last_error:
            return ""
        return (
            "REPAIR: your previous reply for this turn was rejected: "
            f"{_j(clean_text(self.obs.last_error, 300))}. Choose again and fix that problem."
        )

    def actions(self) -> str:
        lines = ["ALLOWED ACTIONS (choose exactly one):"]
        for i, opt in enumerate(self.sit.options, 1):
            lines.append(f"{i}. {opt.name}: {opt.description}")
            if opt.required:
                lines.append("   required: " + ", ".join(self._fdoc(f) for f in opt.required))
            if opt.optional:
                lines.append("   optional: " + ", ".join(self._fdoc(f) for f in opt.optional))
        names = ", ".join(self.sit.field_names())
        lines.append(
            'REPLY: one JSON object with keys "action"'
            + (f", {names}" if names else "")
            + ', "summary", "evidence". Use null for fields your action does not use.'
        )
        return "\n".join(lines)

    def _fdoc(self, name: str) -> str:
        fd = FIELDS[name]
        if fd.kind in ("enum", "id_enum", "id_list"):
            values = self.sit.enums.get(name, list(fd.values))
            return f"{name} ({fd.doc}; one of {'|'.join(values) or 'none'})"
        lo, hi = self.sit.limits.get(name, (fd.minimum, fd.maximum))
        if lo is not None and hi is not None:
            return f"{name} ({fd.doc}; {lo:g}..{hi:g})"
        return f"{name} ({fd.doc})"

    def evidence(self) -> str:
        if not self.ids:
            return "EVIDENCE IDS: none available yet; use an empty list."
        return "EVIDENCE IDS YOU MAY CITE: " + ", ".join(self.ids)

    # --- reducible ---------------------------------------------------------------
    def trials(self, level: int, truncated: dict) -> str:
        trials = self.obs.view.get("trials")
        if trials is None:
            return ""
        if not trials:
            return "TRIALS: none yet (baselines run automatically once the audit is clear)."
        keep = trials
        if level >= 1 and len(trials) > 8:
            base = [t for t in trials if t["is_baseline"]]
            done = [t for t in trials if t["status"] == "completed" and not t["is_baseline"]]
            best = sorted(done, key=lambda t: -(t["mean_macro_f1"] or 0))[:3]
            recent = [t for t in trials if not t["is_baseline"]][-3 if level >= 2 else -5 :]
            ids = {t["trial_id"] for t in base + best + recent}
            keep = [t for t in trials if t["trial_id"] in ids]
            truncated["trials_omitted"] = len(trials) - len(keep)
        lines = ["TRIALS (current feature plan; development CV macro F1):"]
        for t in keep:
            self.cite(t["trial_id"], t.get("proposal_id"))
            kind = "baseline" if t["is_baseline"] else "candidate"
            spec = _spec_text(t.get("spec")) if "spec" in t else clean_text(t["family"], 40)
            if t["status"] == "completed":
                score = f"mean={_f(t['mean_macro_f1'])} sd={_f(t['std_macro_f1'])}"
                if t.get("fold_macro_f1"):
                    score += f" folds={_j(t['fold_macro_f1'])}"
            else:
                score = f"status={t['status']}" + (
                    f" error={error_code(t.get('failure_reason'))}"
                    if t.get("failure_reason")
                    else ""
                )
            extra = f" proposal={t['proposal_id']}" if t.get("proposal_id") else ""
            if t.get("n_excluded_features"):
                extra += f" fold_dropped_features={t['n_excluded_features']}"
            lines.append(f"- {t['trial_id']} {kind} {spec} {score}{extra}")
        if truncated.get("trials_omitted"):
            lines.append(f"  ({truncated['trials_omitted']} other trials omitted for length)")
        return "\n".join(lines)

    def facts(self) -> str:
        """Engine-computed comparison of the best candidate with the logistic baseline.

        A measured fact (no threshold, no recommendation): small local models misread which
        of two close decimals is larger, so the difference is stated explicitly."""
        trials = self.obs.view.get("trials") or []
        done = [t for t in trials if t["status"] == "completed"]
        base = next(
            (t for t in done if t["is_baseline"] and t["family"] == "logistic_regression"), None
        )
        cands = [t for t in done if not t["is_baseline"]]
        if base is None or not cands:
            return ""
        best = max(cands, key=lambda t: (t["mean_macro_f1"], -int(t["trial_id"][1:])))
        self.cite(best["trial_id"], base["trial_id"])
        diff = best["mean_macro_f1"] - base["mean_macro_f1"]
        sd = max(best["std_macro_f1"] or 0.0, base["std_macro_f1"] or 0.0)
        line = (
            f"FACTS (computed by the engine; not a recommendation): highest-mean candidate "
            f"{best['trial_id']} mean={_f(best['mean_macro_f1'])} vs logistic baseline "
            f"{base['trial_id']} mean={_f(base['mean_macro_f1'])}: difference {diff:+.4f} "
            f"({'candidate higher' if diff > 0 else 'baseline higher or equal'}); larger fold "
            f"sd of the two {sd:.4f}"
        )
        fa, fb = best.get("fold_macro_f1"), base.get("fold_macro_f1")
        if fa and fb and len(fa) == len(fb):
            diffs = [round(x - y, 4) for x, y in zip(fa, fb, strict=True)]
            wins = sum(d > 0 for d in diffs)
            line += f"; per-fold differences {_j(diffs)} (candidate higher in {wins}/{len(diffs)})"
        return line + "."

    def engine_facts(self, level: int, truncated: dict) -> str:
        """Ranking, engine comparisons and the last results review (supervisor, reviewer).

        Agents cite these ids; they are not asked to restate or recompute the numbers."""
        v = self.obs.view
        if "ranking" not in v:
            return ""
        lines = []
        ranking = v.get("ranking") or []
        if ranking:
            for r in ranking:
                self.cite(r["trial_id"])
            order = " > ".join(r["trial_id"] for r in ranking)
            nameable = [r["trial_id"] for r in ranking if r.get("may_be_named_best")]
            lines.append(
                f"RANKING (engine; eligible trials by mean CV macro F1): {order}. A best_trial "
                f"claim may name: {', '.join(nameable) or 'none'} (others contradict the "
                "measured results and are rejected)."
            )
        comps = v.get("comparisons") or []
        keep = comps if level < 2 else comps[-3:]
        if len(keep) < len(comps):
            truncated["comparisons_omitted"] = len(comps) - len(keep)
        if keep:
            lines.append("COMPARISONS (engine-computed, paired per fold; cite by id):")
            for c in keep:
                self.cite(c["comparison_id"], c["trial_a"], c["trial_b"])
                folds = f" fold_diffs={_j(c['fold_diffs'])}" if c.get("fold_diffs") else ""
                lines.append(
                    f"- {c['comparison_id']}: {c['trial_a']} minus {c['trial_b']} "
                    f"mean_diff={c['mean_diff']:+.4f} {c['trial_a']}_higher_in="
                    f"{c['wins_a']}/{c['n_folds']} sd={c['std_a']:.4f}/{c['std_b']:.4f}{folds}"
                )
        last = v.get("last_review")
        if last:
            self.cite(last["event_id"])
            current = v.get("results_review_current")
            lines.append(
                f"LAST RESULTS REVIEW: {last['event_id']} verdict={last['verdict']} "
                f"best={last['best_trial'] or 'none'}"
                + (
                    " (given for exactly the current trials: a new review cannot change it)"
                    if current
                    else " (trials have completed since)"
                )
            )
        return "\n".join(lines)

    def proposals(self, level: int, truncated: dict) -> str:
        props = self.obs.view.get("proposals")
        if not props:
            return ""
        pending = None
        last = self.obs.inbox[-1] if self.obs.inbox else None
        if last is not None and last.message_type == "experiment_proposal":
            pending = last.payload.get("proposal_id")
        keep = props
        limit = {0: 12, 1: 6, 2: 3}.get(level, 2)
        if len(props) > limit:
            keep = [p for p in props if p["proposal_id"] == pending] + [
                p for p in props[-limit:] if p["proposal_id"] != pending
            ]
            truncated["proposals_omitted"] = len(props) - len(keep)
        lines = ["PROPOSALS:"]
        for p in keep:
            self.cite(p["proposal_id"])
            payload = p.get("payload") or {}
            spec = payload.get("spec") or p.get("spec")
            head = f"- {p['proposal_id']} status={p['status']} {_spec_text(spec)}"
            if "lineage_id" in p:
                head += f" lineage={p['lineage_id']} revision={p['revision']}"
            rationale = payload.get("rationale") or p.get("rationale")
            head += f" rationale={_j(clean_text(rationale, 40))}"
            lines.append(head)
            if p["proposal_id"] == pending:
                lines[-1] += " (under review: full payload in MESSAGE TO YOU)"
        if truncated.get("proposals_omitted"):
            lines.append(f"  ({truncated['proposals_omitted']} older proposals omitted)")
        return "\n".join(lines)

    def data(self, level: int, truncated: dict) -> str:
        v = self.obs.view
        if "dev_rows" in v:
            return (
                f"DATA (development rows only): rows={v['dev_rows']} "
                f"minority_share={v['minority_share']} numeric_features={v['n_numeric']} "
                f"categorical_features={v['n_categorical']}"
            )
        if "audit_clear" in v:
            return (
                f"AUDIT: clear_for_current_spec={str(v['audit_clear']).lower()} "
                f"open_human_requests={v['open_human_requests']} "
                f"data_ready={str(v['data_ready']).lower()} "
                f"task_spec_version={v['task_spec_version']}"
            )
        return ""

    def auditor(self, level: int, truncated: dict) -> str:
        v = self.obs.view
        if "findings" not in v:
            return ""
        ids = {c["name"]: c["column_id"] for c in v.get("columns", [])}

        def cid(name: Any) -> str | None:
            return ids.get(name, "unknown_column") if name else None

        lines = [
            f"AUDIT STATE: task_spec_version={v['task_spec_version']} "
            f"scan_done={str(v['scan_done']).lower()} data_ready={str(v['data_ready']).lower()}"
            + (f" setup_error={error_code(v['setup_error'])}" if v.get("setup_error") else "")
        ]
        if v.get("eligibility"):
            lines.append(
                "PRE-SPLIT CHECKS (all rows; codes only): "
                + _j(
                    [
                        {"code": i["code"], "severity": i["severity"], "column": cid(i["column"])}
                        for i in v["eligibility"]
                    ]
                )
            )
        excl = {cid(c): clean_text(r, 40) for c, r in (v.get("declared_exclusions") or {}).items()}
        if excl:
            lines.append(f"EXCLUDED BY TASK SPEC: {_j(excl)}")
        if v.get("confirmed_features"):
            lines.append(f"CONFIRMED FEATURES: {_j([cid(c) for c in v['confirmed_features']])}")
        if v["findings"]:
            lines.append("FINDINGS (current spec version):")
            for f in v["findings"]:
                self.cite(f["finding_id"])
                lines.append(
                    f"- {f['finding_id']} code={f['code']} severity={f['severity']} "
                    f"column={cid(f['column']) or 'rows'} detail={_j(_safe_detail(f['detail']))} "
                    f"human_choices={_j(f['choices'])}"
                )
        elif v["scan_done"]:
            lines.append("FINDINGS: none")
        for r in v.get("answered_requests", []):
            self.cite(r["request_id"], *r["answers"])
            lines.append(f"HUMAN ANSWER {r['request_id']}: {_j(r['answers'])}")
        cols = [c for c in v.get("columns", []) if c["column_id"] != "TARGET"]
        if cols:
            flagged = {cid(f["column"]) for f in v["findings"] if f.get("column")}
            show = cols if level < 2 else [c for c in cols if c["column_id"] in flagged]
            if len(show) < len(cols):
                truncated["columns_omitted"] = len(cols) - len(show)
            lines.append("COLUMNS (opaque ids; statistics from development rows when available):")
            for c in show:
                stats = "".join(
                    f" {k}={c[k]}" for k in ("role", "missing_fraction", "n_unique") if k in c
                )
                lines.append(f"- {c['column_id']} dtype={c['dtype']}{stats}")
            if truncated.get("columns_omitted"):
                lines.append(f"  ({truncated['columns_omitted']} unflagged columns omitted)")
        return "\n".join(lines)

    def tool_result(self, level: int, truncated: dict) -> str:
        last = self.obs.memory.get("last_tool_result")
        if not last:
            return ""
        turn = self.obs.inbox[-1].message_id if self.obs.inbox else "E0000"
        if _num(last.get("event_id")) <= _num(turn):
            return ""  # older than the message being answered: not part of this turn
        self.cite(last.get("event_id"))
        name = last.get("tool")
        if not last.get("ok"):
            return f"YOUR LAST TOOL RESULT: id={last.get('event_id')} {name} failed: " + _j(
                clean_text(last.get("error"), 200)
            )
        out = last.get("output") or {}
        if name == "compare_trials":
            self.cite(out.get("trial_a"), out.get("trial_b"))
            shown = {k: out.get(k) for k in out}
        elif name == "inspect_profile":
            counts = sorted((out.get("class_counts") or {}).values())
            shown = {
                "available": out.get("available"),
                "n_rows": out.get("n_rows"),
                "class_counts_sorted": counts,
            }  # class labels are data values: withheld
        elif name == "scan_data_risks":
            shown = {"findings": [f.get("finding_id") for f in out.get("findings", [])]}
        else:
            shown = {"ok": True}
        line = f"YOUR LAST TOOL RESULT: id={last.get('event_id')} {name} {_j(shown)}"
        if name == "compare_trials":
            line += (
                "\nThis comparison is already done; calling it again with the same trials "
                "is rejected."
            )
        return line


def _num(event_id: Any) -> int:
    try:
        return int(str(event_id)[1:])
    except ValueError:
        return 0


# ----------------------------------------------------------------------------- build


def build_turn_context(
    obs: AgentObservation,
    sit: Situation,
    *,
    max_tokens: int,
    folds: int | None = None,
    builder: type[_Builder] = _Builder,
) -> TurnContext:
    """Render the turn message within ``max_tokens`` (estimated), reducing in stages."""
    for level in range(4):
        b = builder(obs, sit, folds)
        truncated: dict[str, Any] = {}
        head = [b.header(), b.inbox()]
        body = [
            b.data(level, truncated),
            b.auditor(level, truncated),
            b.trials(level, truncated),
            b.facts(),
            b.engine_facts(level, truncated),
            b.proposals(level, truncated),
            b.tool_result(level, truncated),
        ]
        if level == 3:  # last resort: only what is needed to act
            body = [
                b.data(level, truncated),
                b.facts(),
                b.engine_facts(level, truncated),
                b.tool_result(level, truncated),
            ]
            truncated["histories_dropped"] = True
        tail = [b.repair(), b.actions()]
        sit.evidence_ids = list(b.ids)
        text = "\n\n".join(s for s in [*head, *body, *tail, b.evidence()] if s)
        est = estimate_tokens(text)
        if est <= max_tokens:
            return TurnContext(text, list(b.ids), est, level, truncated)
    raise ContextOverflow(
        "context_overflow",
        f"minimum {obs.role} context needs ~{est} tokens but only {max_tokens} are available; "
        "raise ollama.num_ctx or lower ollama.num_predict",
    )
