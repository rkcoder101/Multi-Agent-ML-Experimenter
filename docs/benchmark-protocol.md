# Benchmark protocol: does multi-agent coordination help? (`bench-protocol-v1`, FROZEN)

Status: **frozen on 2026-12-22 for benchmark `final-p6-v2`**, before any final-task run.
The open settings of the interim draft were decided by the user's review (§13).
`benchmark plan configs/benchmark/full.toml` recorded the SHA-256 fingerprint of this
document together with the configuration, prompts, rules, datasets, library versions and
implementation sources (§12). Any later change to one of them changes the fingerprint, and
`run`, `finalize` and `report` refuse to continue. The fingerprint itself is recorded in
`benchmarks/final-p6-v2/bench.sqlite`, the results manifest and `docs/benchmark-results.md`.

## 1. Research question

Under the same data, splits, candidate space, training budget and selection rule, does a
four-role local-LLM team (supervisor, auditor, designer, independent reviewer) select
pipelines with higher **holdout macro F1** than (a) seeded random search, (b) the same
four-role workflow driven by deterministic rules, and (c) a single local-LLM agent with the
same tools? What does it cost in wall time, model calls, tokens, invalid actions and failed
runs?

This is a small engineering benchmark: 4 tasks × 3 seeds × 4 strategies = 48 runs
(24 with a local LLM). It can show *how often* and *by
how much* one strategy beat another on these tasks, and what that cost. It cannot establish
general superiority, and it is reported that way (§10).

## 2. Strategies

All four strategies use the same engine, training tool, store, selection rule and
finalization service. They differ only in who chooses the next action.

| ID | Strategy | Who decides | Model calls |
|---|---|---|---|
| A | `random_search` | `RandomSearchOrchestrator`: the first 6 distinct specs of `search_space.random_sequence(seed)` (space-v1); duplicates are impossible by construction | none |
| B | `scripted_multi_agent` | Phase 3 rule policies (`scripted-v1`) in the production four-role workflow | none |
| C | `llm_single_agent` | One `qwen2.5:7b` agent (`p6-single-v3`) sees the combined data, audit and results views and has all tools. The reviewer is replaced by a documented deterministic gate (`single-agent-gate-v1`, see below). | ≤ cap |
| D | `llm_multi_agent` | The production four-role workflow (`p6-v3`, action schema `p6-schema-v3`), each role backed by the same `qwen2.5:7b` | ≤ cap, shared by all roles |

Gate of strategy C (`orchestration/single_agent.py`). These are the checks the reviewer and
supervisor would otherwise make, applied as rules:

- G1: the audit is done and found no open clarification.
- G2: the budget allows the experiment.
- G3: the parameters are within bounds.
- G4: the spec is novel (canonical `spec_id`).
- G5: the hypothesis has at least 6 words and is not a copy of the label or criterion. Once any trial exists, the proposal must cite a completed trial, and `builds_on` must be cited.

A stop must also be literally true (same `budget_stop_problem` rule as D). The production
multi-agent workflow is not weakened for this.

## 3. Tasks (final benchmark)

The final tasks were never used for development, prompt writing or debugging. Before this
protocol, only generation determinism and eligibility were checked on them; no training and
no leakage scan was run. See `docs/datasets.md` for development, pilot and final datasets.

| Task | Role in the design | Rows | Positives | Provenance |
|---|---|---|---|---|
| `linear_mixed` | straightforward, mostly linear signal, mixed types | 1500 | 40.6% | `make_classification(…, random_state=1101)` + 2 binned categoricals + 4% MCAR |
| `hastie_nonlinear` | nonlinear radial boundary | 2000 | 50.5% | `make_hastie_10_2(2000, random_state=1201)` |
| `quality_imbalanced` | imbalanced, mixed types, quality problems | 2436 | 15.4% | `make_classification(…, random_state=1301)` + 120-level category, MCAR/MAR/65%-sparse column, constant column, 1.5% exact duplicates (`duplicate_policy = drop_exact`) |
| `credit_g` | real mixed-type data (7 integer, 13 categorical features) | 1000 | 30.0% (`bad`) | UCI Statlog German Credit (Hofmann 1994, CC BY 4.0, DOI 10.24432/C5NC77) via OpenML data id 31 v1; downloaded 2026-12-22 |

Dataset fingerprints (SHA-256 of the CSV the benchmark writes; full task-spec hashes are in
`benchmark_protocol.json`):

| Task | Rows × columns | CSV SHA-256 | Task-spec SHA-256 |
|---|---|---|---|
| `linear_mixed` | 1500 × 11 | `436e1204c84afa652e5038142478a71684257e1ae1aa9c1b72be4f966cffa341` | `8940905d4c27…` |
| `hastie_nonlinear` | 2000 × 11 | `321049d46599726b87316a1525fee8e263f3ea11a56bbfcfb0e085709bc09d2b` | `9cf6d10e0c59…` |
| `quality_imbalanced` | 2436 × 13 | `cfe72fcfc2f89c4b3a40e9631d2e2c53d7e17719441d12301d4370a79ef1f2dd` | `960372b13d02…` |
| `credit_g` | 1000 × 21 | `38b6dbf6fb4b0311a3ffc005730f42623128591fb36473ab3c22d270c0467632` | `b23e5069a5f9…` |

`credit_g` is used only for offline technical evaluation of search strategies. No model
trained on it is suitable for credit decisions. It contains sensitive attributes
(`personal_status` mixes sex and marital status; `age`; `foreign_worker`) and historical
labels; no fairness analysis is made. Its data card is in `docs/datasets.md`.

Pilot task (disjoint, never final): `pilot_moons` (900 rows, `make_moons` with noise
columns and missingness).

## 4. Split, folds and pairing

Per (task, seed) the engine creates a seeded stratified 80/20 holdout and three stratified
development folds from the cell seed. Each run of a (task, seed) block uses the same seed,
so all four strategies see the same holdout rows, the same folds and the same feature plan.
The fingerprinted `split_id` must match before any paired holdout comparison
(`finalization/paired.py`). Seeds: 101, 202, 303. Each seed changes the split, the folds,
the forest randomness, the random-search sequence and the Ollama sampling seed.

## 5. Budgets and fairness controls (identical per run)

| Item | Value |
|---|---|
| Candidate trials beyond the fixed baselines | 6 (failed attempts count) |
| Fixed baselines | majority and logistic (C=1) |
| CV folds | 3 |
| Decision calls (LLM strategies) | 30 per run **in total** (review decision B; 24 in the draft); D shares them across its four roles. A strategy need not use them all; consumption is recorded separately from the allowance |
| Repairs | 1 per malformed decision, counted inside the 30 |
| Invalid decisions | a run fails after 3 decisions that stay invalid after their repair |
| Wall time | 1800 s per run |
| Token cap | 250 000 reported tokens per run |
| Model | `qwen2.5:7b`, digest `845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e` (checked per cell), served by Ollama 0.13.5 on `127.0.0.1:11434` only |
| Generation | temperature 0, sampling seed = cell seed, `num_ctx` 4096, `num_predict` 400, JSON-schema `format`, `stream: false`, keep-alive 10 m |
| Timeouts | 120 s per model call; 1800 s run wall time; the parent kills a cell process after wall time + 900 s |
| Training | `n_jobs=1`, sequential, one run at a time |

Further fairness controls:

- **Isolation.** Every run is a separate SQLite run database and a separate OS process.
  There is no shared cache, memory or result reuse across runs or strategies.
- **Warm start.** Each LLM run starts with one warm-up call that is not counted against the
  budget, so no strategy pays the cold model load. Its duration and the model load time are
  recorded separately.
- **Run order.** Within each (task, seed) block the strategy order is a permutation seeded
  by `order_seed = 20261219` and recorded in `bench.sqlite`.
- **No padding.** Natural differences in calls and tokens are recorded, never padded.

Decision reserve (`stage-aware-reserve-v1`, Phase 5 review item A). The reserve is derived
from the workflow, not set as a percentage:

| Workflow | One more experiment | Reviewed close |
|---|---|---|
| D (multi-agent) | 3 decisions (delegate, propose, approve) | 3 decisions, or 4 without a prior paired comparison |
| C (single agent) | 1 decision | 1 decision, or 2 without a prior comparison |

Stop-reason rules:

- `decision_budget_exhausted` is recorded only when 0 decisions remain.
- `insufficient_decision_budget` is recorded when decisions remain but fewer than the next
  experiment plus its close needs.
- Every termination records total, consumed, remaining, required reserve, workflow and rule.

Evidence rules (same code for C and D; B's scripted policies obey them too):

- Every decision cites evidence IDs that exist in the run (`E…` events, `T…` trials,
  `P…` proposals, `F…` findings, `H…` human answers). A missing ID rejects the decision.
- Approvals, result reviews, stops and experiments must cite the specific trials or
  proposals the rules require (`orchestration/evidence.py`: `check_approval`,
  `check_review_result`, stop checks; single-agent gate G5).
- **Result-event resolution (`result-event-resolution-v1`, review decision A).** A cited
  engine result event (`baseline_result`, or a `tool_result` message of a training) also
  counts as citing the trial it reports, only if: the event is in this run's store and was
  written by the engine; exactly one trial records it as its `finished_event_id`, and the
  event payload names the same trial; that trial is completed, not stale and eligible under
  the current feature plan; and the event ID was in the observation shown to the deciding
  agent. Ambiguous, unrelated, fabricated, stale or unseen references are not resolved, and
  a rule that needed a trial then rejects the decision as before. Other tool results (for
  example `compare_trials`) are ordinary event citations. The original citation stays in the
  event's `evidence`; the audit (`cited` → `resolved_to`, or `not_resolved` with the reason)
  is stored in the payload as `evidence_resolution`. No other requirement changed.

## 6. Search space (`space-v1`) and preprocessing

Logistic regression:

- `alpha` from 1e-3 to 1e3 (log scale)
- `class_weight` ∈ {balanced, none}

Random forest:

- `n_estimators` from 10 to 500 (log scale)
- `max_depth` from 1 to 32
- `min_samples_leaf` from 1 to 50 (log scale)
- `max_features` ∈ {sqrt, log2}
- `class_weight` ∈ {balanced, balanced_subsample, none}

Preprocessing is fixed for every strategy and fitted inside each fold:

- median imputation and scaling for numeric columns
- most-frequent imputation and one-hot encoding for categorical columns, with unseen
  categories ignored and the encoded width capped

Duplicates are detected by the canonical spec hash.

## 7. Selection and holdout protection

**Selection.** `selection-v1` is applied by deterministic code, never by an agent:

1. Take the highest mean development-CV macro F1.
2. Treat trials within 0.005 of it as tied.
3. Among tied trials, choose the simpler family, then the lower fold SD, then the ID.

The logistic baseline is always eligible as a fallback.

**Execution order:**

1. **Develop.** Run every cell.
2. **Lock.** For each cell, `lock_selection` persists the immutable CV-only selection and its
   hash; the holdout is not touched.
3. **Commit the manifest.** `benchmark finalize` refuses until every cell is closed. It then
   writes the selection manifest (`selection_manifest.json` plus its SHA-256).
4. **Score.** Only after the manifest is committed is each holdout scored, once per run, in a
   batch.

Results are never fed back to agents, prompts or settings. Holdout predictions are stored, so
paired comparisons are recomputed later from them and the vault labels.

## 8. Metrics

**Primary:** holdout macro F1 of the locked selection.

**Secondary predictive:**

- development-CV macro F1 (mean, SD)
- holdout accuracy and balanced accuracy
- per-class F1
- ROC-AUC
- average precision
- holdout − CV gap
- CV gain over the logistic baseline

**Engineering:**

- time: wall (parent-measured), training (fits + predictions), inference, model load and
  warm-up
- candidate attempts, successes, failures and interruptions; tool calls; decisions; turns
- tokens: prompt and output as reported by Ollama; missing reports are counted, never
  estimated
- latency and validity: median latency, first-attempt validity, repair success, invalid and
  duplicate rates
- outcome: completion, early stop, termination reason, peak RSS of the run process

**Multi-agent (D and B):**

- handoffs; reviewer approvals, revision requests and rejections, and the rejection rate
- revised proposals and successful revisions; experiments changed after feedback
- evidence-backed decisions
- per-role decisions, tokens and latency

**Conventions:**

- Every rate is stored with its numerator and denominator.
- `None` / n/a means not applicable or not measured. It is never 0.
- No monetary estimates.

## 9. Failure handling and reporting views (predeclared)

Revised by the review of the interim report, before the freeze: the draft's rule (FAILED
runs' fallback selections inside the primary comparison) is replaced by separate views.

**Operational view: every planned run.** Per strategy: planned, completed, failed and
not-terminal runs; completion rate; resources; and each run's outcome:

- `completed_candidate_selected` / `completed_baseline_selected`: the run ended normally
  and `selection-v1` chose that trial. A completed run that selects a baseline is a valid
  result (the strategy found nothing better on development CV).
- `failed_fallback_baseline` / `failed_fallback_candidate`: the run FAILED; `selection-v1`
  still locked the best completed trial at the time it stopped. That is the product's
  fallback, **not** autonomous experimentation.
- `failed_no_selection`, `not_terminal`.

Each run that did not complete gets exactly one primary failure category, applied in this
order (`benchmark/analysis.py: failure_category`):

1. `infrastructure`: the cell is still interrupted, or its process ended without a run
   record (`timeout` if that process was killed at the cell time limit).
2. `repeated_invalid_decisions`: the engine's invalid-decision limit ended the run.
3. `model_inference`: context overflow, or any inference failure (model unreachable, a
   model call timed out) in the run.
4. `budget_exhaustion` / `timeout`, if such a stop ever ends a run as FAILED (in this engine
   these stops complete the run, so they normally appear as stop categories below).
5. `unrecoverable_failure` declared by an agent: the class of the last rejected decision
   before the stop (the one that caused the hand-back). Evidence, citation or hypothesis
   rules → `evidence_validation`; malformed output, out-of-bounds or wrongly typed
   arguments, duplicate proposals, unauthorized actions or other state rules →
   `invalid_structured_decision`; inference errors → `model_inference`. With no rejection:
   `training_failure` if trials failed and none succeeded.
6. Anything else: `orchestration_failure`.

Why a *completed* run stopped is reported separately: candidate budget used, agent early
stop, budget exhaustion (`decision_budget_exhausted`, `insufficient_decision_budget`,
`token_budget_exhausted`) or timeout. Non-fatal events are counted per strategy: failed
trials; rejected decision attempts by class (invalid structured output: schema, JSON, empty
or truncated reply; invalid arguments; duplicate proposal; hypothesis rule; evidence or
citation rule; other semantic; unauthorized), grouped as structured or evidence rejections
as in rule 5; inference failures; resumed runs. Classes of engine rejections are assigned
from the engine's rejection message (`benchmark/records.py: rejection_class`).

**Predictive view (primary): eligible COMPLETED runs only.** Holdout metrics are
summarized over runs that completed with a locked selection, with the denominator next to
every mean. Paired comparisons use only (task, seed) blocks where both runs completed; each
excluded pair is counted and named. Completion is reported in the same table, so
survivorship is visible.

**Fallback-inclusive view (secondary, labelled).** The same summaries including FAILED runs'
locked fallback selections, in a separate table titled "NOT autonomous experimentation".

Other rules:

- Benchmark cells have no human channel; a run that would need a human answer fails.
- An interrupted cell resumes its own run from the engine checkpoint. Completed trials are
  not rerun; the number of sessions is recorded.
- A model digest different from the frozen one fails the cell.
- Ollama unavailable: the run pauses and the cell stays interrupted and resumable. It is
  never silently switched to scripted mode.
- No failure is hidden, selectively retried or excluded. A failed cell is not rerun.

## 10. Statistical analysis (predeclared)

- **Unit of pairing:** a (task, seed) block. Report per-run and per-task values, mean,
  median and SD per strategy, and the paired difference (a − b) for every strategy pair.
- **Differences** are absolute macro-F1 units, also given ×100 as percentage points. They are
  never relative percentages.
- **Win/tie/loss** uses a practical tie threshold of |Δ| < 0.01 macro F1. This is a
  predeclared *practical-relevance* threshold, chosen as the smallest difference we would act
  on. It is not a noise estimate, and a tie does not mean equivalence.
- **Uncertainty.** For each paired difference, a paired percentile bootstrap over holdout
  rows (2000 resamples, seed 20261219) is computed inside the vault. It describes only the
  holdout-sampling uncertainty of the difference between two fixed fitted models on one
  split. It does not cover variation across seeds, tasks or training randomness. A CI for one
  model's score is not a CI for a difference, so only the paired interval is used.
- **No significance test** is applied. With 4 tasks, the seeds within a task are not
  independent replicates, and n ≤ 12 pairs is too small for the claim to mean much. Claims
  are descriptive, such as "D won 5, tied 4 and lost 3 of 12 paired runs against A, median
  Δ +0.012". They are associations on four tasks, not causal claims; no component (such as
  the reviewer) is credited with an effect without a controlled comparison.
- **Views.** Predictive summaries use the completed-runs view (§9); the fallback-inclusive
  view is separate. Results are broken down by dataset and by seed.
- **Resources** are compared as paired differences in wall time, decisions and tokens.
- Only special cases that occur (all-fallback tasks, identical selections, failures) are
  analysed and reported.

## 11. Run procedure and outputs

```bash
uv run experimentlab benchmark validate configs/benchmark/full.toml
uv run experimentlab benchmark plan     configs/benchmark/full.toml   # freeze
uv run experimentlab benchmark run      benchmarks/final-p6-v2 --confirm-full
uv run experimentlab benchmark status   benchmarks/final-p6-v2
uv run experimentlab benchmark resume   benchmarks/final-p6-v2 --confirm-full   # after any interruption
uv run experimentlab benchmark finalize benchmarks/final-p6-v2   # manifest, then batch holdout
uv run experimentlab benchmark report   benchmarks/final-p6-v2   # rebuild everything
uv run experimentlab benchmark verify   benchmarks/final-p6-v2   # read-only integrity checks
```

Outputs are written to `benchmarks/<id>/` and `results/`:

- `benchmark_protocol.json`
- `benchmark_manifest.json`
- `raw_results.csv` and `raw_results.json`
- `aggregate_results.csv`
- `paired_comparisons.csv` and `paired_summary.csv` (column `view`: completed runs,
  fallback-inclusive, development CV)
- `coordination.csv` and `failure_categories.csv`
- `failures.json`
- `environment.json`
- `benchmark_report.md`
- six SVG charts

Every output is rebuilt from `bench.sqlite` and the run databases.

## 12. Versioning and deviations

The fingerprint covers:

- the benchmark config and the resolved per-strategy app config
- prompt versions and hashes, and the action-schema version
- scripted thresholds, the selection rule, the reserve rule, the single-agent gate and the
  evidence-resolution rule
- the search space
- dataset and task-spec hashes
- library versions
- the source hashes of the deciding, training and measuring modules
- this document

If a defect is found after the freeze:

1. Document it here.
2. Bump `protocol_version`.
3. Plan a new benchmark ID.
4. Report results from the old ID separately as invalidated.

Nothing is edited in place after results are seen.

## 13. Settings decided before the freeze (review of the interim report, 2026-12-22)

| Open setting (interim draft) | Decision |
|---|---|
| Decision cap | **30** for both LLM strategies (was 24); D's four roles share 30. Candidates (6), folds (3), search space, baselines, training limits, wall time and token cap unchanged and equal |
| Real dataset | **Add `credit_g`** as a fourth task (download authorized; data card in `docs/datasets.md`) |
| Design size | **Full**: 4 tasks × 3 seeds × 4 strategies = 48 runs (24 LLM). The exploratory design is not run |
| Citation equivalence | **Approved** as deterministic result-event resolution (§5), `result-event-resolution-v1`, with regression tests, then checked by one validation pilot (`pilot-p6-v4`, §15). Prompts unchanged (p6-v3, p6-single-v3, p6-schema-v3): the menus already offered these event IDs |
| Reporting of failed runs | Operational and predictive views separated; fallback-inclusive results only in a labelled secondary view (§9) |

Environment at the freeze: Python 3.12.3; scikit-learn 1.10.0, numpy 2.5.5, pandas 2.3.3,
scipy 1.18.1, pydantic 2.14.4, threadpoolctl 3.8.0 (pinned by `uv.lock`); uv 0.8.22;
Ollama 0.13.5; Linux 6.17 x86_64, 14 GiB RAM, RTX 3050 Laptop GPU 4 GiB (the model is
partly offloaded to the GPU).

## 14. Limitations and threats to validity

- Only 4 tasks (3 synthetic, 1 small real dataset); small n.
- One 7B quantized model. Results may not transfer to other models or prompts.
- The scripted strategy B and the prompts were developed on the churn and breast-cancer
  fixtures. They may suit some data shapes better than others.
- The search space is small (two families). Random search is a strong baseline in small
  spaces.
- Wall times depend on this laptop (partial GPU offload of the model) and on Ollama scheduling.
- Seeds vary the split and the model sampling together, so their effects are not separated.

## 15. Pilot history (pilot task `pilot_moons` only; no final task was used)

Each pilot used a new benchmark ID. Earlier pilot folders are kept unchanged under
`benchmarks/`. Changes made between pilots fixed **correctness** problems (the menu offered
actions the validator rejects; stop reasons were not literally true). They were not tuned
for scores. After pilot v3, no prompt was changed. The only change after v3 was the
user-approved result-event resolution (with the cap and dataset decisions), checked by one
final validation pilot (v4). Remaining model failures are documented and measured by the
benchmark.

| Pilot | Prompts / schema | C (single LLM) | D (multi LLM) | Finding → change |
|---|---|---|---|---|
| `pilot-p6-v1` | p6-v1, p6-single-v1, p6-schema-v1 | FAILED `repeated_invalid_decisions` after 1 scan, 0 candidates | FAILED `repeated_invalid_decisions` after 2 candidates | Hypotheses shrank to 4–5 words (the rule needs 6+, but the model was never told). D's reviewer kept choosing `approve` after the engine said it was impossible. → The rule is stated in the prompt and field description, and `approve` is not offered for a proposal that fails it (p6-v2). |
| `pilot-p6-v2` | p6-v2, p6-single-v2, p6-schema-v2 | COMPLETED, 6/6 candidates, then stopped `no_eligible_experiments` | COMPLETED `no_eligible_experiments` after 0 candidates: the reviewer's invalid approval caused an engine hand-back, and the supervisor then claimed no experiments were left | That reason was accepted after *any* failure message, and with no candidates left. → Accepted only after the designer's own `report_no_experiment` and while candidates remain (p6-v3). |
| `pilot-p6-v3` | p6-v3, p6-single-v3, p6-schema-v3 | COMPLETED, 6/6 candidates | FAILED `unrecoverable_failure`, 0 candidates | D's reviewer cited `E0007` (the engine event reporting T02's result) instead of `T02`, and the approval rule refused it. → Not a prompt change: decided by the user as result-event resolution (§5, decision A), with the cap raised to 30 (decision B). |
| `pilot-p6-v4` (final validation pilot, cap 30, `result-event-resolution-v1`; prompts unchanged) | p6-v3, p6-single-v3, p6-schema-v3 | FAILED `repeated_invalid_decisions` after 3 candidates (CV 0.878): it re-proposed the exact spec of T05, which it had just trained, five times; the novelty gate refused each | FAILED `unrecoverable_failure` after 3 candidates: full four-role cycles ran (audit, 3 proposals, 3 reviewer approvals, one repaired after a missing trial citation, 3 trainings); then the designer proposed `alpha=0.0001` three times although schema, prompt and repair feedback all state the minimum 0.001, and the supervisor chose to stop | **No implementation defect found**: each refusal was a correct application of a predeclared rule, and termination, budgets (C 14/30, D 20/30) and the resume after a killed process were recorded correctly. Both failures are **model-reliability** failures of qwen2.5:7b and are documented, not fixed. No live agent cited a training-result event, so result-event resolution was exercised only by tests and by scripted strategy B (2 resolved, 0 refused). Reporting only (no behaviour change) was refined afterwards: rejection classes and the failure category of agent-declared failures (§9). |

Runtime estimate for the full design from pilots v3 and v4: an LLM cell took 1.5–5 min
(C: 261 s and 282 s; D: 94 s and about 4 min of engine time), the scripted cells seconds.
On the larger final tasks, training adds seconds to about a minute per cell. Expected total
for 48 cells: roughly 2–3 hours, sequential; the worst case allowed by the caps is
24 × 30 min of LLM cells plus the scripted cells (about 12–13 hours).
