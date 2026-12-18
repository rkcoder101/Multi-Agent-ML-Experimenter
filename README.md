# ExperimentLab

A local application where a small team of agents (supervisor, data auditor, experiment
designer, independent reviewer) profiles a tabular CSV, proposes and runs bounded
binary-classification experiments, challenges the results and recommends a reproducible
pipeline. Everything runs on your machine: no paid APIs, no hosted inference, no datasets
sent anywhere.

> **Status: Phase 4 of 6 (local LLM integration).** The four agents run either with
> **deterministic scripted policies** (default, offline) or with **one local Ollama model**
> (`mode = "local"`). In both modes the engine validates every decision and owns training,
> scores, budgets and permissions. Final holdout scoring, export and the dashboard
> (Phase 5) are not built yet. See [docs/design.md](docs/design.md).

## Requirements

- Linux/macOS, Python 3.11 or 3.12
- [uv](https://docs.astral.sh/uv/) (dependency manager; `uv.lock` pins every package)
- Optional, for local mode only: [Ollama](https://ollama.com/download) on loopback with a
  model you have already pulled (ExperimentLab never downloads models)

## Install (clean checkout)

```bash
uv sync --frozen          # creates .venv from uv.lock exactly; never edits the lock
uv run experimentlab --help
```

## Commands available now

| Command | What it does |
| --- | --- |
| `experimentlab doctor [--config F] [--no-ollama] [--json]` | Checks Python, venv, packages, config, runs dir, disk, memory and (optionally) loopback Ollama. Exit 1 only on a FAIL. |
| `experimentlab config validate F` | Strictly validates a TOML config (unknown keys, bounds, loopback-only URL). Exit 2 if invalid. |
| `experimentlab config show [--config F]` | Prints the effective configuration as JSON. |
| `experimentlab fixture [--seed N] [--rows N] [--out DIR]` | Writes the seeded synthetic churn fixture, its task spec JSON and a SHA-256. |
| `experimentlab dataset breast-cancer [--out DIR]` | Writes the bundled (offline) breast cancer CSV and its task spec. |
| `experimentlab validate --data F.csv --task T.json [--config F] [--json]` | Checks limits and task eligibility. Exit 0 ok, 3 needs clarification, 2 invalid. |
| `experimentlab baseline --data F.csv --task T.json [--config F] [--json]` | Validate, seal a stratified 20% holdout (never scored), 3-fold CV of majority, logistic and up to 3 random forests. Writes `runs/<run_id>/`. |

| `experimentlab fixture --variant leaky` | CONTROLLED fixture with an injected post-outcome column (human-question demo). |
| `experimentlab run start --data F.csv --task T.json [--run-id ID] [--config F] [--steps N]` | Start a multi-agent run (scripted policies). Stops on completion, a pause, or a human question (exit 3). |
| `experimentlab run status\|history\|trace\|report ID [--agent ROLE] [--json]` | Inspect a run from its SQLite store. |
| `experimentlab run questions ID` / `run answer ID H01 --choice F01=CHOICE` | See and answer human questions; writes `task_spec.vN.json`, never edits your input. |
| `experimentlab run pause\|resume\|cancel ID` | Lifecycle control; `resume` also recovers a crashed run. |
| `experimentlab run list` | All runs with status and stop reason. |
| `experimentlab run stats ID` | Decision attempts per role, outcomes, reported tokens, latency, first-attempt validity, repairs. |
| `experimentlab llm check --config F [--no-generate] [--json]` | Is the configured model installed locally (digest, size, quantisation)? Runs one structured reply and reports load time, latency, tokens and CPU/GPU split. |
| `experimentlab llm probe ID --role ROLE --config F` | Dry run: what would ROLE decide on the run's current state? Validated by the engine, then discarded (not recorded). |

Quick demo:

```bash
uv run experimentlab fixture
uv run experimentlab baseline --data data/fixtures/synthetic_churn_seed42.csv \
    --task data/fixtures/synthetic_churn_seed42.task.json
uv run experimentlab dataset breast-cancer
uv run experimentlab baseline --data data/datasets/breast_cancer.csv \
    --task data/datasets/breast_cancer.task.json
```

Multi-agent runs (scripted mode):

```bash
uv run experimentlab run start --data data/fixtures/synthetic_churn_seed42.csv \
    --task data/fixtures/synthetic_churn_seed42.task.json --run-id demo-churn
uv run experimentlab run trace demo-churn            # who decided what, with evidence ids
cat runs/demo-churn/report.md
```

Local mode (needs Ollama running on 127.0.0.1:11434 and `ollama list` showing the model):

```bash
uv run experimentlab llm check --config configs/local-qwen2.5-7b.toml
uv run experimentlab run start --data data/fixtures/synthetic_churn_seed42.csv \
    --task data/fixtures/synthetic_churn_seed42.task.json \
    --config configs/local-smoke.toml --run-id local-smoke
uv run experimentlab run stats local-smoke
```

If the model service stops mid-run, the run is **paused** with the reason (never switched
to scripted decisions); `run resume` continues once `llm check` passes again.

Example configs: [configs/default.toml](configs/default.toml) (all defaults),
[configs/scripted.toml](configs/scripted.toml),
[configs/local-qwen2.5-7b.toml](configs/local-qwen2.5-7b.toml),
[configs/local-smoke.toml](configs/local-smoke.toml) (small budget, a few minutes),
[configs/demo-tight-budget.toml](configs/demo-tight-budget.toml) (budget-exhaustion demo).

## Verify

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest -q
```

## Modes

- **scripted** (default): deterministic decision rules, fully offline. Never presented as an
  LLM evaluation. Its thresholds are set in `[scripted_policy]`.
- **local**: one locally installed Ollama model shared by the four roles, called one at a
  time over loopback. Each role has its own versioned prompt and sees only opaque column
  ids (`C001`…) and aggregate statistics, never raw rows, column names or category values.
  The model chooses from a per-turn action menu with a JSON schema; the engine re-validates
  every choice. Reports, `run status` and `run stats` always state the mode and model.

## Data policy

Raw data, `data/`, `runs/`, databases, model files and environments are git-ignored.
Develop only with public or synthetic data.
