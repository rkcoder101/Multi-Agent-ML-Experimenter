# ExperimentLab

**A local multi-agent system for tabular ML experiments, with a benchmark that checks
whether the agents actually help.**

Give it a CSV and a binary target. Four agents then work the task together: a supervisor, a
data auditor, an experiment designer and an independent reviewer. They profile the data,
propose bounded experiments, challenge the results and recommend a reproducible
scikit-learn pipeline. Deterministic code owns everything that must be trustworthy:
- the splits, training and scoring;
- budgets and permissions;
- the sealed holdout, which is scored once.

The agents run on deterministic rules or on one local Ollama model. Nothing leaves the
machine: no paid APIs, no hosted inference, no data sent anywhere.

> **Status: all six phases built; Phase 6 (benchmark and release) is submitted for review.**
> A 48-run benchmark compared four strategies under equal budgets. The scripted agents
> matched random search. The local 7B LLM agents were far less reliable: 0/12 and 3/12
> runs completed. The engine refused every invalid decision instead of letting it through.
> See [results](#results-48-run-benchmark).

![Live agent workspace for a local-LLM run](docs/images/workspace-live-llm.png)

## Contents

- [What it does](#what-it-does) · [Architecture](#architecture) ·
  [A decision changed by evidence](#a-decision-changed-by-evidence)
- [Local LLM integration](#local-llm-integration) · [Experiment tracking](#experiment-tracking)
- [Evaluation methodology](#evaluation-methodology) · [Results](#results-48-run-benchmark)
- [Install and quick start](#install-and-quick-start) · [Commands](#commands) ·
  [Dashboard](#dashboard)
- [Verify](#verify) · [Limitations](#limitations) · [Troubleshooting](#troubleshooting)
- Docs: [design and architecture](docs/design.md) · [benchmark protocol](docs/benchmark-protocol.md)
  · [benchmark results](docs/benchmark-results.md) · [datasets](docs/datasets.md)
  · [limitations](docs/limitations.md) · [90-second demo](docs/demo.md)

## What it does

First, you confirm the facts that make a task valid: the target, what is known at
prediction time, which fields arrive later, and whether rows share entities or a time order.
Unsupported tasks are refused with guidance. These include time series, grouped,
regression and multilabel tasks.

| Role | What it may do | What it may not do |
|---|---|---|
| **Supervisor** | Routes work, allocates the remaining trials, resolves conflicts from recorded evidence, stops early | Override hard checks |
| **Data auditor** | Flags missingness, identifiers, duplicates and leakage; asks *you* when a field's availability is uncertain; proposes exclusions | Train models |
| **Experiment designer** | Proposes one bounded experiment at a time, with a hypothesis and a success criterion; revises after feedback | Exceed the search space |
| **Independent reviewer** | Approves, rejects or requests a simpler or controlled comparison, using the fold scores | Change scores, see the holdout |

Every agent message carries a run ID, an event ID, a parent ID, the sender and recipient, a
validated payload and the evidence IDs it relies on. The engine rejects anything it cannot
verify: an unknown tool, bad arguments, a fabricated or stale evidence ID, a duplicate
proposal or an over-budget request. Rejected proposals stay visible in the timeline.

## Architecture

```
 CSV + task spec ─► loader/validation ─► frozen split (80/20) + 3 folds ─► sealed holdout vault
                                   │
          ┌────────────── engine (state machine, SQLite event log, budgets) ──────────────┐
          │  observe ─► policy.decide (scripted rules | local Ollama, JSON schema) ─►      │
          │  validate (role, tool, args, evidence ids, budget) ─► act (tool / message)     │
          └──── supervisor ⇄ auditor ⇄ designer ⇄ reviewer ─── train tool (sklearn CV) ────┘
                                   │
         selection-v1 (CV only) ─► lock ─► refit on dev rows ─► holdout once ─► export bundle
```

- **One decision interface for both modes.** Scripted and LLM policies share it, so the
  engine validates both identically.
- **Training is a tool, not an agent.** It runs a scikit-learn pipeline with imputation,
  scaling and one-hot encoding fitted inside each fold.
- **Selection is a predeclared rule, not an agent's opinion.** The rule:
  1. Take the best mean development-CV macro F1.
  2. Treat trials within 0.005 of it as tied.
  3. Break ties by the simpler model, then the lower fold SD, then the ID.

More detail in [docs/design.md](docs/design.md): message flow, state machines, the
permission matrix, the LLM adapter, the reserve rule, evidence resolution, finalization and
the benchmark package.

## A decision changed by evidence

This is a real event log from the final benchmark: the local-LLM four-role team on a
nonlinear synthetic task, trimmed.

```
E0011 engine             baseline_result  T02 logistic baseline: macro F1 0.481
E0018/25/30 engine       tool_result      T03, T04, T05 (three logistic variants): 0.481 each
E0031 supervisor→designer delegate_task   "T05 mean F1 is close to baseline"   evidence [T05, P03]
E0032 designer→reviewer  proposal P04     random forest, balanced class weight  evidence [T05, P03]
E0035 engine             tool_result      T06 for P04: macro F1 0.843
E0043 reviewer           decision_rejected "an approval must cite the proposal under review (P06)"
E0044 reviewer→engine    approval P06     (repaired)
E0051 engine             selection_locked T07: within the 0.005 tie band of T06, and simpler
```

1. Three flat results changed the designer's next move from tuning logistic regression to
   trying a forest.
2. The engine refused an approval that did not cite what it approved.
3. The deterministic rule, not the supervisor's claim, chose the final model.

## Local LLM integration

- **Loopback only.** An adapter calls Ollama's `/api/chat` on 127.0.0.1 with streaming off.
  The `format` field carries a per-turn JSON schema, generation runs at temperature 0, and
  calls run one at a time with bounded timeouts. Redirects and remote hosts are refused.
- **Separate role contexts.** Each role has its own versioned prompt and sees only opaque
  column IDs (`C001`…) and aggregate statistics, never raw rows or column names.
- **The model only chooses.** It picks from an action menu, and the engine re-validates
  every reply: schema, role, tool arguments, cited IDs and budget.
  - A malformed reply gets one repair within the cap.
  - Repeated invalid decisions end the run with a recorded reason.
  - If the model service fails, the run **pauses**. It never silently switches to scripted
    decisions.
- **Every call is logged.** Each record holds the model tag and digest, the prompt
  version, latency, repairs, and token counts when Ollama returns them; missing counts are
  never inferred.
- **Tested model:** `qwen2.5:7b` (Q4_K_M) on a 4 GB laptop GPU with partial offload. The
  median was 11–18 s per decision.

## Experiment tracking

- **One SQLite database per run.** `runs/<run_id>/state.sqlite` holds the event log,
  decision attempts (including rejected ones), trial reservations, results and checkpoints.
- **Resume never repeats work.** A canonical experiment hash and persisted reservations
  mean a resumed run never retrains a completed trial. A killed process resumes from its
  checkpoint.
- **Cached evidence is tied to its context:** the dataset fingerprint, split, pipeline and
  library versions.
- **Finalization exports a verified bundle:**
  - files: `model.joblib`, input schema, selection, metrics, experiment table, Markdown
    report and environment manifest;
  - a SHA-256 manifest over all of them;
  - `predict` reloads the bundle and gives identical predictions.

![Final results page: CV and holdout shown separately](docs/images/final-results.png)

## Evaluation methodology

The benchmark asks: **does multi-agent coordination help, compared with simpler
strategies under equal budgets?**

| Strategy | Decisions made by |
|---|---|
| A: seeded random search | no agent |
| B: scripted four-role workflow | deterministic rules |
| C: single local-LLM agent | qwen2.5:7b, all tools in one context |
| D: four local-LLM roles | qwen2.5:7b, supervisor plus independent review |

- **Same conditions for every strategy:** identical splits per block, candidate space,
  baselines and selection rule. The limits are 6 candidates, 3 folds and 30 decision calls
  (C and D share the same total), with 120 s per call and 1800 s per run.
- **Data:** 4 tasks × 3 seeds = 48 runs. The tasks are three synthetic generators and the
  public `credit_g` dataset (see [datasets](docs/datasets.md)), none of them used during
  development.
- **Frozen in advance:** the protocol, prompts, code and data hashes were fingerprinted
  before the first run, and the runner refuses to continue if anything changes.
- **Holdout discipline:** all 48 selections were locked in a hashed manifest before any
  holdout was scored. Each holdout was scored exactly once. `benchmark verify` re-checks
  all of this from the stored records.
- **Honest reporting:**
  - failures are counted, never retried selectively;
  - paired comparisons use only blocks where both runs completed, and excluded pairs are
    disclosed;
  - fallback selections from failed runs are reported separately and labelled.

Full protocol: [docs/benchmark-protocol.md](docs/benchmark-protocol.md).

## Results (48-run benchmark)

| Strategy | Completed | Holdout macro F1 (completed runs) | Mean runtime | Tokens per run |
|---|---|---|---|---|
| A random search | 12/12 | 0.853 (n=12) | 4 s | n/a |
| B scripted multi-agent | 12/12 | 0.850 (n=12) | 5 s | n/a |
| C LLM single agent | **0/12** | n/a | 227 s | 32 k |
| D LLM multi-agent | **3/12** | 0.875 (n=3; not comparable to the row means above) | 211 s | 28 k |

These results are associations on four tasks; nothing here is a significance claim.
- **Scripted vs random search.** B and A tied in practice: over 12 pairs B had 2 wins, 8 ties
  and 2 losses, median Δ 0.000.
- **The LLM agents failed on reliability, not on search.**
  - C re-proposed experiments it had already run in all 12 runs.
  - D's designer repeated proposals or broke parameter bounds, and its reviewer approved
    without citing evidence.
  - The engine refused each of these decisions, so the failures are visible rather than
    silently accepted.
- **When D did finish, it did well.** It completed 3 runs, with 2 wins and 1 tie against A,
  both wins on the nonlinear task. Nine of its pairs are missing, so this is not evidence
  that it is better.
- **Splitting work across roles helped somewhat.** D's first-attempt validity was 89%
  against C's 57%, and it used 12% fewer tokens despite more calls, because each role's
  prompt is smaller.
- **The LLM reviewer approved all 33 proposals it validly reviewed.** The scripted
  reviewer requested 6 revisions and changed 7 experiments.

![Run outcomes per strategy](docs/images/benchmark/completion.svg)
![Holdout macro F1 by task](docs/images/benchmark/holdout_by_task.svg)

Full tables, paired intervals, failure categories and research-question answers:
[docs/benchmark-results.md](docs/benchmark-results.md). Raw per-run records are in
[docs/benchmark/](docs/benchmark/).

## Install and quick start

Requirements:
- Linux or macOS with Python 3.11 or 3.12;
- [uv](https://docs.astral.sh/uv/), whose `uv.lock` pins every package;
- optionally, for local mode: [Ollama](https://ollama.com/download) on loopback with an
  already-pulled model. ExperimentLab never downloads models.

```bash
uv sync --frozen                     # creates .venv exactly from uv.lock
uv run experimentlab doctor --no-ollama
uv run experimentlab fixture         # seeded synthetic churn CSV + task spec
uv run experimentlab run start --data data/fixtures/synthetic_churn_seed42.csv \
    --task data/fixtures/synthetic_churn_seed42.task.json --run-id demo-churn
uv run experimentlab run trace demo-churn              # who decided what, with evidence ids
uv run experimentlab run finalize demo-churn --confirm # lock, refit, score holdout once, export
uv run experimentlab ui                                # dashboard on http://127.0.0.1:8501
```

## Commands

| Command | What it does |
| --- | --- |
| `experimentlab doctor [--config F] [--no-ollama] [--json]` | Checks Python, the venv, packages, config, the runs dir, disk, memory and (optionally) loopback Ollama. Exits 1 only on a FAIL. |
| `experimentlab config validate F` / `config show` | Strictly validates a TOML config (unknown keys, bounds, loopback-only URL), or prints the effective one. |
| `experimentlab fixture [--seed N] [--rows N] [--variant leaky]` | Writes a seeded synthetic fixture, its task spec and a SHA-256. `leaky` injects a post-outcome column for the human-question demo. |
| `experimentlab dataset breast-cancer` | Writes the bundled (offline) breast cancer CSV and its task spec. |
| `experimentlab validate --data F.csv --task T.json` | Checks limits and task eligibility. Exit 0 ok, 3 needs clarification, 2 invalid. |
| `experimentlab baseline --data F.csv --task T.json` | Seals a 20% holdout and runs 3-fold CV of the baselines and bounded forests. |
| `experimentlab run start --data F.csv --task T.json [--run-id ID] [--config F]` | Starts a multi-agent run. Stops on completion, a pause or a human question (exit 3). |
| `experimentlab run status\|history\|trace\|report\|stats ID` | Inspects a run from its SQLite store (`trace --agent ROLE` filters). |
| `experimentlab run questions ID` / `run answer ID H01 --choice F01=CHOICE` | Answers the auditor's questions. Writes `task_spec.vN.json` and never edits your input. |
| `experimentlab run pause\|resume\|cancel ID`, `run list` | Lifecycle control. `resume` also recovers a crashed run. |
| `experimentlab run recommend ID` | CV-only preview of the selection; nothing is locked. |
| `experimentlab run finalize ID --confirm [--recover]` | Locks, refits, scores the holdout **once** and exports. Repeating it returns the stored result. |
| `experimentlab run results ID` / `run export ID [--zip F]` | The stored final result, and a verified bundle copy. |
| `experimentlab predict --run-id ID --input F.csv --output P.csv` | Scores new rows with a finalized run's pipeline (schema-checked, no refit). |
| `experimentlab llm check --config F` / `llm probe ID --role ROLE` | Local model check (digest, latency, tokens), and a dry-run decision. |
| `experimentlab ui [--port 8501]` | Local dashboard on 127.0.0.1 (telemetry off). |
| `experimentlab benchmark validate\|plan\|pilot\|run\|status\|resume\|finalize\|report\|verify` | The strategy benchmark (below). `run` on final tasks needs `--confirm-full`. |

Example configs: [default](configs/default.toml), [scripted](configs/scripted.toml),
[local qwen2.5:7b](configs/local-qwen2.5-7b.toml),
[local smoke test](configs/local-smoke.toml) (a few minutes) and
[tight budget](configs/demo-tight-budget.toml).

Local mode needs Ollama on 127.0.0.1:11434, with `ollama list` showing the model:

```bash
uv run experimentlab llm check --config configs/local-qwen2.5-7b.toml
uv run experimentlab run start --data data/fixtures/synthetic_churn_seed42.csv \
    --task data/fixtures/synthetic_churn_seed42.task.json \
    --config configs/local-smoke.toml --run-id local-smoke
uv run experimentlab run stats local-smoke
```

The benchmark (see [datasets](docs/datasets.md) for the `credit_g` download):

```bash
uv run experimentlab benchmark plan     configs/benchmark/full.toml       # freeze + fingerprint
uv run experimentlab benchmark run      benchmarks/final-p6-v2 --confirm-full
uv run experimentlab benchmark status   benchmarks/final-p6-v2
uv run experimentlab benchmark resume   benchmarks/final-p6-v2            # after an interruption
uv run experimentlab benchmark finalize benchmarks/final-p6-v2            # manifest, then holdouts
uv run experimentlab benchmark report   benchmarks/final-p6-v2            # rebuild tables + charts
uv run experimentlab benchmark verify   benchmarks/final-p6-v2            # integrity checks
```

**About the exported model.** A finalized bundle in `runs/<id>/artifacts/` is loaded only
after its hashes match its manifest and the run database. Those hashes *detect changes*;
they do not make a pickle safe. `model.joblib` is a pickle, and loading a pickle can
execute code. Never load a bundle you did not produce yourself.

## Dashboard

```bash
uv run experimentlab ui            # then open http://127.0.0.1:8501
```

| Page | What it shows |
|---|---|
| Overview | Summary of runs |
| New experiment | Demo or CSV upload, task confirmation, mode and budget |
| Live agent workspace | Agent cards, handoff lanes, budgets, filtered timeline, pause/resume/cancel, human questions |
| Experiment comparison | Comparison table and fold variability |
| Final results and export | CV and holdout shown separately, downloads |
| Predictions | Batch scoring of new rows |
| Run history | Past runs and background jobs |

Runs execute in a detached background worker, so a page refresh never starts a second job.
A killed worker is detected, and **Resume** continues from the checkpoint. The dashboard
binds only to 127.0.0.1.

![Experiment comparison page](docs/images/experiment-comparison.png)

## Verify

```bash
uv run ruff check . && uv run ruff format --check . && uv lock --check && uv run pytest -q
```

## Limitations

- **Small benchmark.** Four tasks and one local 7B model give n ≤ 12 per strategy, so the
  results are associations only.
- **Unreliable LLM decisions.** With this model they were the dominant failure mode, and
  results may differ with larger models.
- **Not yet measured:**
  - no reviewer ablation was run;
  - repeatability of LLM decisions across hardware is untested;
  - the manual dashboard acceptance check is pending.
- **Narrow scope.** Only independent-row binary classification with macro F1 is supported.
- **`credit_g` is for technical evaluation only.** Nothing here is suitable for credit
  decisions.

Full list: [docs/limitations.md](docs/limitations.md).

## Data policy

Raw data, `data/`, `runs/`, `benchmarks/`, databases, model files and environments are
git-ignored. Only aggregate benchmark records (no rows) are published under
`docs/benchmark/`. Develop with public or synthetic data only.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `doctor` warns that Ollama is unreachable | This is fine for scripted mode. For local mode, start `ollama serve` on 127.0.0.1, then run `experimentlab llm check --config configs/local-qwen2.5-7b.toml`. |
| `llm check`: model not installed | `ollama list` must show the configured tag. ExperimentLab never downloads models. |
| A run is `PAUSED` with "inference unavailable" | The model service stopped or timed out. Fix it, then run `experimentlab run resume ID`. |
| A run is `WAITING_FOR_HUMAN` (exit 3) | Run `run questions ID`, then `run answer ID H01 --choice F01=…`. |
| `config validate` names `decision_reserve` | That key was replaced by the stage-aware reserve rule. Delete it. |
| `benchmark run` refuses with "fingerprint changed" | Code, prompts, data or the protocol changed after the freeze. Plan a new, versioned benchmark ID. |
| A benchmark was interrupted (sleep, shutdown) | Run `benchmark status DIR`, then `benchmark resume DIR`. Completed cells are not rerun. |
| Low disk space | Run folders are small (KB–MB). The model weights (about 4.7 GB) are the large item. |

## Licence

No licence has been chosen yet, so all rights are reserved by default.
