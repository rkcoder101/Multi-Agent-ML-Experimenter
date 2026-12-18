# ExperimentLab design (Phase 1 plan)

Status: **plan**. Implemented so far: Phase 1 (config, TaskSpec, fixture, doctor, CLI) and
Phase 2 (data validation, sealed splits, in-fold pipelines, baselines; see §10).
Everything marked *(planned, Phase N)* is a design intent, not code.

## 1. Scope

Local app: the user supplies a tabular CSV, target column, objective (macro F1) and trial
budget. Four agent roles profile the data, propose bounded experiments, run deterministic
training, challenge results and recommend a reproducible pipeline. Initial scope is
independent-row **binary classification** with numeric and categorical features,
stratified splits and macro F1. Time-series, grouped, regression, multilabel and ambiguous
tasks are refused with guidance *(planned, Phase 2)*.

## 2. Zero-paid-API boundary

| Allowed | Not allowed |
| --- | --- |
| Local, offline computation only | Any call to a hosted LLM or paid inference API from the app |
| Deterministic scripted policies (offline) | API keys, billing, credits, extra usage |
| One local Ollama model on loopback (`127.0.0.1`/`::1`/`localhost`) | Remote hosts, `0.0.0.0`, cloud model tags, HTTP redirects, proxies |
| Public or synthetic data during development | Sending datasets anywhere |

Enforced in code today: `OllamaConfig` rejects non-loopback hosts, `https`, credentials,
URL paths and `*cloud*` tags (`src/experimentlab/config.py`); the doctor probe disables
proxies and refuses redirects (`src/experimentlab/doctor.py`). Internet is needed only
for `uv sync` and (Phase 4) model weights.

## 3. Message flow *(original plan; implemented form in §11)*

```
 User / CLI / UI ── TaskSpec + budget ──▶ RunService (same service for CLI and Streamlit)
                                              │
                                              ▼
                                         Supervisor ◀────────── summaries, budget left
                         route / allocate │      ▲ recommendations, stop?
          ┌───────────────────────────────┼──────┴────────────────────────┐
          ▼                               ▼                               ▼
    Data auditor                 Experiment designer             Independent reviewer
  (training-data profile)      (hypothesis + ExperimentSpec)   (fold scores, variance; no holdout)
          │ flag / exclusion?             │ proposed action               │ accept / reject /
          ▼                               ▼                               │ controlled comparison
   Human question (pause) ──▶  Tool gateway: schema, role permission, IDs, budget, dedupe
                                          │  (reservation persisted before execution)
                                          ▼
                         Deterministic trainer: sklearn Pipeline in each CV fold
                                          │
                                          ▼
                     TrialResult ──▶ Event log + checkpoints (SQLite) ──▶ evidence IDs
                                     artifacts in runs/<run_id>/ with SHA-256 hashes
```

Every arrow is an `AgentMessage` event (run ID, event ID, parent ID, sender, recipient,
action, validated payload, evidence IDs, timestamp). Agents only *choose actions*; numbers,
splits, permissions and budgets stay in deterministic code. The holdout sits behind a
finalization service that no agent can call *(Phase 5)*.

Decision interface (implemented in Phase 3 as `Policy.decide(observation) -> AgentDecision`,
one policy object per role): scripted policies now; a local Ollama policy in Phase 4
(JSON-schema structured output via `/api/chat`, `stream: false`). No silent fallback.

## 4. Module plan

| Module | Phase | Responsibility |
| --- | --- | --- |
| `config.py` | 1 ✅ | Defaults, TOML loading, strict validation, loopback guard |
| `contracts.py` | 1 ✅ (TaskSpec only) | Typed records; others added when first used |
| `fixtures.py` | 1 ✅ | Seeded synthetic binary fixture + documented TaskSpec |
| `doctor.py`, `cli.py` | 1 ✅ | Environment checks, CLI entry point |
| `data/` (loader, validation, splits, profile, builtin) | 2 ✅ | Limits, stratified 80/20 + 3 folds, fingerprints |
| `training/` (features, pipeline, metrics, cv, candidates) | 2 ✅ | Majority, logistic, bounded random forest |
| `finalize.py`, `service.py`, `hashing.py` | 2 ✅ | Sealed holdout service, shared CLI/UI service, stable ids |
| `orchestration/` (state, contracts, store, context, tools, views, engine, service, report) | 3A ✅ | State machines, typed tools, SQLite events/checkpoints, budgets, resume |
| `orchestration/` (roles, policies) | 3B ✅ | Four roles, scripted policies, feedback loops, human pause |
| `llm/ollama.py` | 4 | Loopback adapter, schema validation, repair |
| `finalize/`, `export/`, `ui/` | 5 | Selection, holdout once, export, Streamlit |
| `benchmark/` | 6 | Protocol, three strategies, tables |

## 5. Dependency workflow

- `uv` 0.8.22 manages a project-local `.venv`. `uv.lock` pins 19 entries: two numpy
  versions behind Python-version markers and Windows-only colorama. 17 packages are installed
  on this machine, including the project itself. `.python-version` = 3.12; `python-downloads = "never"` so
  uv uses the system interpreter and never fetches one.
- Install exactly: `uv sync --frozen` (fails rather than silently re-resolving).
- Add a dependency only in the phase that needs it: `uv add <pkg>` then commit `uv.lock`.
  scikit-learn/joblib arrive in Phase 2, Streamlit in Phase 5. No HTTP client library:
  stdlib `urllib` is enough for a loopback probe; reconsider in Phase 4.

## 6. Test strategy

| Layer | How | Status |
| --- | --- | --- |
| Contracts and config | Parametrized invalid inputs must fail with a field path | Phase 1 ✅ |
| Reproducibility | Same seed gives byte-identical CSV; golden SHA-256 pinned to locked versions | Phase 1 ✅ |
| CLI | `main(argv)` in-process; exit codes 0/1/2/3 | Phase 1–2 ✅ |
| Network safety | Local redirecting HTTP server; closed loopback port; non-loopback refusal with no traffic | Phase 1 ✅ |
| ML correctness | Split disjointness, fit-in-fold transforms (spy + canary), deterministic reruns, mutation-checked | Phase 2 ✅ |
| Orchestration | Fault injection + resume; trace assertions on event logs | Phase 3 |
| LLM adapter | Mocked malformed JSON / invented evidence / timeout; separate `live` marker, not run by default | Phase 4 |
| Lint | `ruff check` + `ruff format --check` | Phase 1 ✅ |

## 7. First demos

- Phase 1 (now): `doctor`, `config validate`, `fixture` (reproducible hash).
- Phase 2 (first ML demo): majority/logistic/random-forest CV on the fixture.
- Phase 3 (first agent demo): scripted trace on a controlled fixture with a post-outcome
  field, a human pause, a rejected high-variance trial and a budget stop, labelled *scripted*.

## 8. Machine-specific defaults (proposed, from observed environment)

Observed on the machine that will run the app (local laptop, not remote): Ubuntu 24.04.2,
Ryzen 5 5600H (12 threads), 15 GiB RAM with ~5.5 GiB available, no swap, RTX 3050 Laptop
4 GiB VRAM, **6.3 GiB free disk (97% used)**, Ollama 0.13.5 on 127.0.0.1:11434 with
`qwen2.5:7b` (4.7 GB) installed.

| Setting | Proposal | Reason |
| --- | --- | --- |
| Default mode | `scripted` | Offline, deterministic; Ollama optional |
| Budget | 6 candidates, 3 folds, 24 decisions, 1 repair, 1800 s | Project defaults |
| sklearn `n_jobs` (Phase 2) | 4 | Leave CPU and RAM for Ollama and the desktop |
| LLM calls | Sequential, temperature 0.1, timeout 120 s | Small VRAM, partial CPU offload likely |
| Local model (Phase 4) | Measure installed `qwen2.5:7b` first (no download); else ask about `qwen3:4b` / `qwen3:1.7b` | 4.7 GB model exceeds 4 GiB VRAM; disk is tight |

## 9. Unknowns

- Whether Ollama 0.13.5 honours `OLLAMA_NO_CLOUD`; it is not set in the service today.
- Real latency, memory use and JSON-schema reliability of any local model.
- Whether Ollama uses the NVIDIA GPU (not checked; Phase 4).
- An offline (network-disabled) run has not been rehearsed; planned for Phase 6.

## 10. Phase 2 data and training flow (implemented)

```
CSV ──load_csv──▶ size/header/column/row limits, UTF-8, parse      (hard errors)
    ──validate_dataset──▶ structural checks only, no feature-target statistics
        error   → stop (exit 2)   clarify → stop, edit TaskSpec (exit 3)   warning → continue
    ──apply_resolutions──▶ drop missing-target rows / exact duplicates only if the TaskSpec says so
    ──make_split_plan──▶ stratified 80/20 (seed), then StratifiedKFold(3, seed) on dev rows
    ──seal──▶ DevelopmentSet (dev rows)      FinalizationService (holdout; score() refuses)
    ──build_feature_plan──▶ types + width/memory estimate from dev rows (hard limits)
    ──profile_development──▶ descriptive profile of dev rows (opaque column ids)
    ──cross_validate_spec × specs──▶ same folds for all; Pipeline fitted per training fold
    ──artifacts──▶ runs/<run_id>/{manifest,validation,split,feature_plan,profile,results}.json
```

Decisions:
- Clarifications are answered in the TaskSpec (`identifier_columns`, `excluded_columns`,
  `confirmed_features`, `duplicate_policy`, `missing_target_policy`). That keeps every human
  decision recorded and makes rerunning a pure function of (CSV, TaskSpec, config).
  Phase 3 will write the same fields from a human pause.
- Constant and all-missing columns are excluded automatically, but (since the Phase 3
  revision) the decision is made **inside each training fold** by the
  `DropUninformativeColumns` pipeline step, recorded per fold with a reason, and surfaced
  in the run report. Suspicious columns (identifiers, dates, high cardinality, target
  look-alikes) are never removed automatically; they become human questions.
- Scaling only for logistic regression; trees and the dummy get imputation and encoding only.
- `ColumnTransformer(sparse_threshold=0.3)`: sparse output when the encoded matrix is less
  than 30% non-zero (wide one-hot), dense otherwise. Nothing calls `.toarray()`.
- BLAS/OpenMP are pinned to 1 thread during CV (`threadpoolctl`), and RF `n_jobs` ≤ 2:
  no nested parallelism.
- LogisticRegression uses `alpha` (= 1/C; `C` is deprecated in scikit-learn 1.10) and a
  pinned `solver="lbfgs"`, because `solver="auto"` may change between releases.

## 11. Phase 3 multi-agent orchestration (implemented, scripted mode)

All agent decisions in Phase 3 come from **deterministic scripted policies**
(`orchestration/policies.py`, version `scripted-v1`). No language model is called. The
local-LLM policy is Phase 4 and plugs into the same interface.

### Layers

```
 CLI (cli.py: run start|status|list|history|trace|questions|answer|pause|resume|cancel)
   │
 service.py ── start/resume/pause/cancel/answer; fingerprint, spec, config, version checks
   │
 engine.py (Orchestrator) ── observe → decide → validate → act, one SQLite transaction/step
   │        │                    │            │
   │   views.py            policies.py     tools.py (ToolRegistry: schemas, roles, gated)
   │   (per-role           (Policy protocol;  │
   │    observations)       4 scripted roles) └─ Phase 2 code: audit, cross_validate_spec
   │
 store.py (RunStore: runs/<run_id>/state.sqlite) ── context.py (load, split, seal, plan;
                                                    finalizer dropped immediately)
```

### Two state machines (state.py)

Lifecycle (`run.status`), separate from who holds the turn:

```
CREATED → VALIDATING → RUNNING → COMPLETED | FAILED | CANCELLED
              │  ▲        ├─→ PAUSED → RUNNING
              │  └────────┴─→ WAITING_FOR_HUMAN → VALIDATING (after a validated answer)
              └─→ FAILED (task_not_eligible)
```

Stage (`state.stage`) inside RUNNING:

```
SUPERVISING → AUDITING | PLANNING | REVIEWING
AUDITING    → SUPERVISING              (tool calls stay in AUDITING)
PLANNING    → REVIEWING | SUPERVISING  (no PLANNING → EXECUTING: nothing trains unreviewed)
REVIEWING   → EXECUTING (approval only) | PLANNING (revision) | SUPERVISING
EXECUTING   → SUPERVISING              (engine reports the trial result)
```

### One step

1. **Observe**: `build_observation(role, …)` gives the role its pending inbox message, its
   role-specific view, its private memory and a budget summary.
2. **Decide**: `policy.decide(observation) → AgentDecision` (one tool call or one message,
   a ≤300-character evidence-based summary, evidence ids, optional memory update).
   Counts one decision call.
3. **Validate** (engine, before anything runs): evidence ids exist; tool exists, role is
   authorised, tool is not gated, arguments match the input schema; message type is
   allowed for this sender and recipient, payload matches its schema, stage transition is
   legal; semantic checks (audit clear before design, open human questions block design,
   allocation and candidate budget, duplicate spec, `builds_on` is a completed current
   trial, a revision names the reviewed proposal, a review answers the pending proposal,
   engine-only stop reasons such as `timeout` cannot be claimed by an agent).
4. **Act**: run the tool or record the message; the engine assigns ids (E/P/H), enriches
   payloads (proposal id, spec version), routes to the recipient, updates budgets, all in
   one transaction. Invalid → `decision_rejected` event, one repair attempt with the error
   in `last_error`; still invalid → `invalid_decisions += 1`, a failure notice goes to the
   supervisor; three invalid decisions → FAILED `repeated_invalid_decisions`.

Gated training: an `approval` routes the turn to the engine, which (1) reserves the trial
and charges the candidate budget in a committed transaction, (2) runs the Phase 2
`cross_validate_spec`, (3) records the result and sends a `tool_result` message to the
supervisor.

### Roles and permissions

| Role | Allowed tools | May send |
| --- | --- | --- |
| supervisor | list_trials, compare_trials | delegate_task → auditor/designer/reviewer; completion → engine |
| auditor | inspect_profile, scan_data_risks | findings → supervisor; human_clarification_request → human; failure → supervisor |
| designer | list_trials (train_model is gated: engine-only after approval) | experiment_proposal → reviewer; failure → supervisor |
| reviewer | list_trials, compare_trials | approval → engine; revision_request → designer; rejection/review_result/failure → supervisor |

Only the engine creates `tool_result` messages; only the human CLI creates `human_response`.

### Visibility

| Role | Sees | Never sees |
| --- | --- | --- |
| supervisor | objective, audit status, open questions, trial summaries (mean/sd), its inbox | per-fold scores, column names |
| auditor | eligibility codes, declared exclusions, findings, human answers, dev-row profile | trials, scores |
| designer | dev row count, minority share, feature-type counts, trials with fold scores, proposals | column names, findings |
| reviewer | trials with fold scores, all proposals and their payloads | column names |

No observation contains holdout rows or holdout-derived numbers. Eligibility checks run on
all rows before the split, so their counts are withheld from agents (`scope: all_rows`)
and shown only to the human in `run questions`.

### Memory

- Working memory: the per-role observation built fresh each step (not persisted).
- Shared memory: the event log, trials, proposals and findings, exposed through views.
- Persistent private memory: the `memory` table, one JSON document per role.

### SQLite schema (one database per run)

| Table | Key columns |
| --- | --- |
| run | state_json (RunState), data_path, dataset_sha256, config_json + sha, versions_json, pause/cancel flags, owner_pid |
| task_specs | version, spec_json, spec_sha256, reason, source_event_id |
| events | seq, event_id (E0001…), ts, kind, actor, recipient, message_type, summary, payload_json, evidence_json, parent_id, budget_json |
| trials | trial_id, trial_key, spec_id, spec_json, proposal_id, is_baseline, feature_plan_id, status (reserved/completed/failed/interrupted), stale, result_json; UNIQUE (trial_key) WHERE status='completed' |
| proposals | proposal_id, lineage_id, revision, spec_id, payload_json, feature_plan_id, status, review_json |
| findings | finding_id, spec_version, code, severity, column_name, detail_json, human_message |
| human_requests | request_id, created_event_id, questions_json, status, answers_json |
| memory | role, memory_json |

### Budgets and stopping

Defaults: 6 candidate trials beyond the two fixed baselines, 3 folds, 24 decision calls
(every policy call counts, including repairs), 1 repair per decision, 3 invalid decisions,
12 agent hops without progress, 1,800 s of active wall time, RF `n_jobs` 1, and a hard
step cap of `2·decisions + 2·candidates + 20`. Failed and interrupted trials count as
attempts. Termination reasons: candidate_budget_exhausted, decision_budget_exhausted,
no_eligible_experiments, insufficient_improvement, reviewer_recommended_stop,
unresolved_disagreement, no_progress, repeated_invalid_decisions, max_steps_reached,
timeout, task_not_eligible, unrecoverable_failure, user_cancelled.

### Crash and resume semantics

- A reservation is committed before training. If the process dies, the trial stays
  `reserved`; on resume it becomes `interrupted` (still counted), and the still-approved
  proposal is re-executed with a new reservation if candidate budget remains.
- At most one completed trial per `trial_key` (hash of spec, dataset, split, feature plan,
  seed, library versions), enforced by a partial unique index.
- Resume refuses if the CSV hash, stored task spec hash, stored config hash or library
  versions differ; the run keeps using its stored config.
- A human answer writes `task_spec.vN.json` (the input file is never modified). A new
  feature plan marks older-plan trials `stale` and abandons their open proposals.
- Baselines run once per feature plan, only after the audit of the current spec is clear.

### Scripted rules (thresholds in `Thresholds`)

`min_delta` 0.005, `var_threshold` 0.03 (fold sd), `patience` 2 non-improving candidates,
`max_revisions` 2 per lineage, `imbalance_share` 0.4, `reserve_decisions` 7. The reviewer
asks for a simpler model when the same-family reference has fold sd above the threshold
and the proposal adds capacity; asks for a controlled comparison when an "improvement"
claim is within fold noise of the baseline; escalates (rejection) after the revision limit.
Results review: paired per-fold comparison of best candidate versus logistic baseline →
`improvement_not_supported`, `high_variance` (asks to reduce variance) or `recommend_stop`.
No rule refers to dataset names or known scores (tested).
