# ExperimentLab design (Phase 1 plan)

Status: Phases 1–4 implemented: config, TaskSpec, fixture, doctor and CLI (Phase 1); data
validation, sealed splits, in-fold pipelines and baselines (Phase 2, §10); the multi-agent
engine with scripted policies (Phase 3, §11); local-LLM policies through Ollama (Phase 4,
§12). Everything marked *(planned, Phase N)* is a design intent, not code.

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
URL paths, `*cloud*` tags and registry/namespace prefixes (`src/experimentlab/config.py`);
the doctor probe disables proxies and refuses redirects (`src/experimentlab/doctor.py`).
The inference client re-checks all of this on every request, requires every resolved
address to be loopback, connects to the resolved IP, never reads proxy variables, never
follows redirects and only uses a model already listed locally with real weights
(`src/experimentlab/llm/client.py`). Nothing in the app calls `/api/pull`. Internet is
needed only for `uv sync` and for downloading model weights, which is a manual step.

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
one policy object per role): scripted policies, and since Phase 4 `LocalLLMPolicy`
(JSON-schema structured output via `/api/chat`, `stream: false`; §12). No silent fallback.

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
| `llm/` (client, provider, prompts, actions, context, policy, diagnostics) | 4 ✅ | Loopback Ollama client, versioned prompts, per-situation schemas, bounded context, LocalLLMPolicy |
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
  the Phase 4 inference client uses stdlib `http.client` (no proxy support, no redirects).

## 6. Test strategy

| Layer | How | Status |
| --- | --- | --- |
| Contracts and config | Parametrized invalid inputs must fail with a field path | Phase 1 ✅ |
| Reproducibility | Same seed gives byte-identical CSV; golden SHA-256 pinned to locked versions | Phase 1 ✅ |
| CLI | `main(argv)` in-process; exit codes 0/1/2/3 | Phase 1–2 ✅ |
| Network safety | Local redirecting HTTP server; closed loopback port; non-loopback refusal with no traffic | Phase 1 ✅ |
| ML correctness | Split disjointness, fit-in-fold transforms (spy + canary), deterministic reruns, mutation-checked | Phase 2 ✅ |
| Orchestration | Fault injection + resume; trace assertions on event logs | Phase 3 ✅ |
| LLM adapter | Fake provider through the real engine (malformed JSON, invented evidence, timeouts, overflow, crash during inference); loopback test server for the client; live checks are separate CLI commands, not tests | Phase 4 ✅ |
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

### Scripted rules (thresholds in `Thresholds`, set by `[scripted_policy]` in TOML)

`min_delta` 0.005, `var_threshold` 0.03 (fold sd), `patience` 2 non-improving candidates,
`max_revisions` 2 per lineage, `imbalance_share` 0.4, `reserve_decisions` 7. The reviewer
asks for a simpler model when the same-family reference has fold sd above the threshold
and the proposal adds capacity; asks for a controlled comparison when an "improvement"
claim is within fold noise of the baseline; escalates (rejection) after the revision limit.
Results review: paired per-fold comparison of best candidate versus logistic baseline →
`improvement_not_supported`, `high_variance` (asks to reduce variance) or `recommend_stop`.
No rule refers to dataset names or known scores (tested).

## 12. Phase 4 local-LLM decisions (implemented)

The engine, tools, permissions, state machines, persistence, training and budgets are the
Phase 3 code. Phase 4 adds a second implementation of the same `Policy` interface.

### Layers (one decision)

```
AgentObservation (views.py: role-filtered, no holdout)
   │  llm/actions.py   situation_for(): action menu for this role *now* (engine
   │                   preconditions only), flat JSON schema, Pydantic mirror
   │  llm/context.py   build_turn_context(): bounded, sanitised user message + evidence ids
   │  llm/prompts.py   static, versioned system prompt for the role
   ▼
LocalLLMPolicy.decide ── provider.chat(messages, schema) ──▶ Ollama /api/chat (loopback)
   │  levels 1–2: JSON syntax, then schema (types, enums, required fields)  → InvalidDecision
   │  option.build(): chosen action → AgentDecision
   ▼
Orchestrator._agent_turn
   │  levels 3–4: evidence ids exist, bounds, duplicates, budgets, transitions (semantic);
   │              role, tool, routing, gating (authorization)               → DecisionRejected
   ▼
apply (events, tools, gated training) — unchanged from Phase 3
```

Model communication (`client.py`, `provider.py`), prompt construction (`prompts.py`),
context preparation (`context.py`), parsing and menus (`actions.py`), policy
(`policy.py`), engine validation and tool execution (`engine.py`) are separate modules.
The engine does not import anything from `llm/`; scripted mode never imports it (tested).

### Interface changes from Phase 3

- A policy may raise `InvalidDecision` (repairable), `PolicyUnavailable` (run pauses) or
  `ContextOverflow` (run fails) from `orchestration/errors.py`.
- A policy may expose `last_inference` (metadata for the attempt record), `kind`
  (`scripted` or `local`; the service refuses a run whose policies do not match the
  configured mode) and `preflight()`.
- `RunState` gained `mode` and `pause_reason`; `BudgetState` gained `tokens_used` and
  `token_limit`; new termination reasons `context_overflow` and `token_budget_exhausted`.
- Engine rejections carry a category (`semantic_invalid` or `unauthorized`).
- The auditor view gained `scan_done` and the column catalogue (`columns`: opaque id,
  dtype, development-row statistics); the designer view shows the spec of its proposals.
- Scripted thresholds moved to `[scripted_policy]`; engine safety limits
  (`invalid_decisions`, `max_hops_without_progress`, `max_revisions_per_lineage`) moved to
  `[budget]`. Defaults are unchanged and the scripted routes are identical (tested).

### Action menus

Each role gets only actions whose engine preconditions hold this turn; the menu never ranks
or recommends.

| Role | Actions (when offered) |
| --- | --- |
| Supervisor | `delegate_audit` (audit not clear), `delegate_design` (clear audit, data ready, trials left), `request_results_review` (a candidate completed), `compare_trials` (≥2 completed), `stop` with reasons that are true now |
| Auditor | `scan_data_risks` (not yet run for this spec version), `inspect_profile`, `ask_human` (blocking findings, or warnings before any human answer), `report_clear` (no blocking finding), `report_failure` |
| Designer | `propose` (family, bounded hyperparameters, hypothesis, rationale, success criterion, `builds_on`), `report_no_experiment` |
| Reviewer | for a proposal: `approve`, `request_revision` (revision headroom left), `reject`; for a results review: `review_result`; `compare_trials` |

Deterministic glue, recorded in `policy_notes`: `revision_of` is filled from the revision
request being answered; `ask_human` always includes every blocking finding; `report_clear`
cites all current findings. Protocol rule: the supervisor's judgement stop
`insufficient_improvement` is offered only in reply to a reviewer `review_result`; budget
stops are offered whenever they are true.

The JSON schema is flat, with every property required and nullable, so the model writes a
fixed order (action, fields, summary, evidence). Evidence and trial-id fields are
enumerations of ids shown in the turn message, so an invented id fails at the schema level
and the engine re-checks existence anyway. Hyperparameter bounds appear in the schema for
guidance but are enforced by the engine (`ExperimentSpec`), so out-of-range values are
level-3 rejections with feedback.

### Context and privacy

- Columns are `C001`… in file order (`TARGET` for the label); the mapping lives in
  `RunContext.columns`. Prompts never contain column names, category values, class labels,
  file or dataset names, or task-spec free text. The view's `objective` string (which
  names the target) is not used.
- Finding details are reduced to numbers and flags; all-row (pre-split) details were already
  withheld by `tools._agent_finding`. Training failure reasons are reduced to their error
  code.
- Text written by other agents (guidance, hypotheses, reasons) is shown as quoted JSON. The
  system prompt says such text is information, not instructions.
- Budget: `num_ctx − num_predict − system prompt − 64` tokens (estimate: characters ÷ 3).
  If over budget, trial history, proposal history and the column table are reduced in
  stages; the header, budgets, the message being answered, repair feedback, the action menu
  and an engine-computed comparison line are always kept. If even that does not fit, the run
  fails with `context_overflow` before any model call. Reductions are recorded per attempt.
- Each call starts from the current run state only: no conversation history, no memory
  shared between runs, no embeddings.

### Accounting, transactions and in-flight inference

One authoritative ledger: the `decision_attempts` table (schema v2, additive migration via
`PRAGMA user_version`). For every policy call:

1. short transaction: reserve an attempt row and increment `decisions_used`;
2. the model call, with **no** transaction open (WAL mode; `run status` and other readers
   work during inference, and another connection can even take a write lock);
3. short transaction: validate and apply, or record the rejection; finish the attempt
   row with outcome, category, feedback, metadata and reported tokens.

Invariant (tested after every scenario): `decisions_used == count(decision_attempts)`.

- Pause or cancel requested during inference: the flag is read after the current call
  finishes and its decision is applied (no call is abandoned half-way).
- Process killed during inference: the attempt stays `reserved`; on resume it becomes
  `interrupted` with a `decision_interrupted` event and stays counted. The turn is retried
  from the same pending message, so no tool executes twice.
- Transport failure (service down, timeout, HTTP error, model missing): the attempt is
  `transport_error`, an `inference_failed` event is written, and the run is **PAUSED** with
  `pause_reason`. Nothing is retried automatically and no scripted decision is substituted.
  `run resume` re-runs the preflight first.
- Output problems (`invalid_json`, `empty_response`, `truncated_response`,
  `schema_invalid`) and engine rejections (`semantic_invalid`, `unauthorized`) get one
  repair attempt with sanitised feedback. After that the turn counts one invalid decision
  and control returns to the supervisor; at `invalid_decisions` the run fails with
  `repeated_invalid_decisions`.
- An identical read-only tool call repeated within one turn is rejected (live finding,
  below). Training failures stay separate from inference failures (trial status `failed`).
- Tokens: only counts reported by Ollama are added (`tokens_used`); missing counts stay
  null and are never estimated. Exceeding `ollama.max_total_tokens` ends the run with
  `token_budget_exhausted`.

### Observability

Per attempt (`decision_attempts.inference_json`): provider, model, digest, prompt version
and hash, schema version and hash, options (temperature, seed, num_ctx, num_predict),
keep_alive, actions offered, context estimate, reduction level, context hash,
start/finish timestamps, wall/load/prompt-eval/eval/total durations, prompt/output
tokens, done_reason, chosen action and policy notes. Raw prompts are never stored. Raw
responses are stored only with `ollama.record_responses = true`. `run stats` and the
report summarise calls per role, outcomes, first-attempt validity, repairs, invalid rate,
tokens, mean/median latency and tool success.

### Prompt revisions (live findings)

| Version | Change | Evidence |
| --- | --- | --- |
| p4-v1 | first live version | `runs/phase4-smoke-1` |
| p4-v2 | engine-computed comparison line (best candidate vs logistic baseline: difference, larger fold sd, per-fold differences) | supervisor stated 0.6603 > 0.6616 when stopping |
| p4-v3 | "mention only ids you were shown"; `insufficient_improvement` stop only after a `review_result` | designer named a not-yet-existing "T03"; supervisor stopped twice after one candidate without review (`phase4-C-churn`) |
| p4-v4 | turn message says a shown comparison is already done; engine rejects identical tool calls within a turn | supervisor repeated `compare_trials(T03,T02)` six times (`phase4-C2-churn`) |
