# Benchmark results: `final-p6-v2`

> **BENCHMARK RESULTS (exploratory, 4 tasks).** 48 planned runs: 4 final tasks × 3 seeds ×
> 4 strategies, under the frozen protocol [benchmark-protocol.md](benchmark-protocol.md)
> (fingerprint `514dd2cdc198…e160`, frozen 2026-12-22 17:42:27 UTC). Every number below is
> taken from the stored records in [docs/benchmark/](benchmark/), rebuilt with
> `experimentlab benchmark report benchmarks/final-p6-v2`. With four tasks and at most 12
> pairs per comparison, the results describe **associations on these tasks**. They are not
> causal claims or general rankings, and no significance test was applied.

## At a glance

- **Reliability decided the outcome, not search quality.** Random search (A) and the
  scripted four-role workflow (B) completed 12 of 12 runs each. The local-LLM single agent
  (C) completed **0 of 12** and the local-LLM four-role team (D) **3 of 12**. Every failure
  began with model decisions that the engine correctly refused. No run failed because of an
  implementation defect. One LLM call was cut off by a machine shutdown, and that run
  resumed from its checkpoint.
- **On the 3 runs D completed, it matched or beat A and B.** D − A: 2 wins and 1 tie, mean
  +0.018 holdout macro F1. The wins were both on the nonlinear `hastie_nonlinear` task. Nine
  of D's 12 pairs are missing, so this is not evidence that D is better.
- **The LLM strategies took 44–58× the wall time of A and B:** about 211–227 s per run
  against 4–5 s. About 98% of that is model inference, and each run reported 28–32 k tokens.
- **B and A are practically tied** (12 pairs: 2 wins, 8 ties, 2 losses for B; median
  difference 0.000). On two of the four tasks, both selected the same logistic baseline.

![Run outcomes per strategy](images/benchmark/completion.svg)

## Execution

| Item | Value |
|---|---|
| Planned / developed / finalized cells | 48 / 48 / 48 (no duplicates, no missing cells) |
| Development sessions | 22 Dec 17:42:50–17:58:16 UTC (10 cells) and 23 Dec 05:32:30–06:46:26 UTC (the remaining 38 cells plus the 2 resumed ones). The laptop shut down in between |
| Sum of cell wall times | 89.4 min (A 0.8, B 1.0, C 45.5, D 42.1 min) |
| Interruptions | 2 cells, both resumed from their checkpoints. `linear_mixed__s303__llm_multi_agent`: an Ollama call failed as the machine shut down, and the run paused. `linear_mixed__s303__llm_single_agent`: killed together with the runner, and its first session's wall time was lost |
| Selection manifest | committed 23 Dec 06:46:56 UTC, SHA-256 `3cfa3eb985ba9070…`, 48 locked selections |
| Batch holdout scoring | 06:46:56–06:48:04 UTC, 48 runs, exactly 1 holdout evaluation each |
| Integrity (`benchmark verify`) | 8/8 PASS: matrix, frozen fingerprint, terminal, paired splits (12 blocks), equal budgets, holdout sealed during development, selection manifest, holdout once |
| Peak RSS of a run process | 208–216 MB |

## Main table (all tasks)

The operational columns count every planned run. The holdout columns use **completed runs
only** (the predictive view, protocol §9). Failed runs' fallback selections appear only in
the fallback-inclusive table further down.

| Strategy | Planned | Completed | Failed | Completion | Holdout macro F1 mean | Median | n | Runtime s mean | Median | Candidate attempts | Inference calls | Tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A random search | 12 | 12 | 0 | 1.00 | 0.853 | 0.858 | 12 | 3.9 | 3.7 | 6.0 | n/a | n/a |
| B scripted multi-agent | 12 | 12 | 0 | 1.00 | 0.850 | 0.860 | 12 | 4.8 | 3.6 | 2.8 | n/a | n/a |
| C LLM single agent | 12 | 0 | 12 | 0.00 | n/a | n/a | 0 | 227 | 218 | 3.4 | 12.8 | 32 312 |
| D LLM multi-agent | 12 | 3 | 9 | 0.25 | 0.875 | 0.873 | 3 | 211 | 217 | 2.8 | 17.8 | 28 282 |

A's and B's means are over all four tasks. D's mean covers 2 `hastie_nonlinear` runs and 1
`quality_imbalanced` run, so the three means are **not comparable** with each other; use the
paired table instead.

## Results by dataset (holdout macro F1, completed runs only)

| Task | A random search | B scripted | C LLM single | D LLM multi |
|---|---|---|---|---|
| `linear_mixed` | 0.990 (3/3) | 0.990 (3/3) | no completed run (0/3) | no completed run (0/3) |
| `hastie_nonlinear` | 0.850 ± 0.014 (3/3) | 0.855 ± 0.012 (3/3) | 0/3 | 0.876 ± 0.030 (2/3) |
| `quality_imbalanced` | 0.876 ± 0.027 (3/3) | 0.876 ± 0.027 (3/3) | 0/3 | 0.873 (1/3) |
| `credit_g` | 0.696 ± 0.018 (3/3) | 0.681 ± 0.032 (3/3) | 0/3 | 0/3 |

Cells show mean ± SD over seeds, then completed/planned. By seed, A and B completed 4/4 at
every seed. D completed 0/4 at seed 101, 1/4 at 202 and 2/4 at 303. The full by-seed table
is in [benchmark_report.md](benchmark/benchmark_report.md).

![Holdout macro F1 by task](images/benchmark/holdout_by_task.svg)

## Paired comparisons (holdout macro F1, a − b, completed runs only)

A pair is a (task, seed) block where **both** runs completed, and every excluded pair is
counted. A practical tie is |Δ| < 0.01. The 95% interval is the vault's paired bootstrap over
holdout rows (2000 resamples). It covers holdout sampling only, not variation across seeds or
tasks.

| a − b | Pairs (excluded) | Mean Δ | Median Δ | Min..max | Win / tie / loss for a |
|---|---|---|---|---|---|
| B − A | 12 (0) | −0.003 | 0.000 | −0.035..+0.021 | 2 / 8 / 2 |
| C − A | 0 (12) | n/a | n/a | n/a | — |
| D − A | 3 (9) | +0.018 | +0.020 | 0.000..+0.035 | 2 / 1 / 0 |
| C − B | 0 (12) | n/a | n/a | n/a | — |
| D − B | 3 (9) | +0.011 | +0.003 | 0.000..+0.030 | 1 / 2 / 0 |
| D − C | 0 (12) | n/a | n/a | n/a | — |

Per-block detail of the non-zero pairs:

| Block | a − b | Δ | Paired 95% interval | Holdout rows where predictions differ |
|---|---|---|---|---|
| `hastie_nonlinear` s202 | D − A | +0.020 | −0.002..+0.042 | 20 |
| `hastie_nonlinear` s303 | D − A | +0.035 | +0.012..+0.060 | 26 |
| `hastie_nonlinear` s202 | D − B | +0.003 | −0.017..+0.025 | 19 |
| `hastie_nonlinear` s303 | D − B | +0.030 | +0.007..+0.052 | 20 |
| `credit_g` s101 | B − A | −0.030 | −0.093..+0.036 | 34 |
| `credit_g` s202 | B − A | +0.021 | −0.023..+0.066 | 16 |
| `credit_g` s303 | B − A | −0.035 | −0.089..+0.019 | 28 |
| `hastie_nonlinear` s101 | B − A | −0.010 | −0.032..+0.013 | 22 |
| `hastie_nonlinear` s202 | B − A | +0.017 | −0.003..+0.037 | 17 |
| `hastie_nonlinear` s303 | B − A | +0.005 | −0.023..+0.033 | 34 |

The remaining pairs are exact ties, where both runs selected the same logistic baseline and
0 predictions differ: all six B − A pairs on `linear_mixed` and `quality_imbalanced`, plus
D − A and D − B on `quality_imbalanced` s303.

### Fallback-inclusive view (NOT autonomous experimentation)

This view shows what the product would deliver if failed runs' locked fallback selections
were accepted. It is not what the LLM strategies achieved.

| Strategy | Runs with a holdout score | Of which failed-run fallbacks | Mean | Median |
|---|---|---|---|---|
| A random search | 12 | 0 | 0.853 | 0.858 |
| B scripted multi-agent | 12 | 0 | 0.850 | 0.860 |
| C LLM single agent | 12 | 12 | 0.857 | 0.870 |
| D LLM multi-agent | 12 | 9 | 0.824 | 0.864 |

Paired and fallback-inclusive, D − A is 2/7/3 (mean −0.029, minimum −0.361) and C − A is
4/6/2 (mean +0.004).
- **D's −0.361 is `hastie_nonlinear` s101.** Its designer only tuned logistic regression on
  a radial-boundary task, and the run failed. The fallback was the logistic baseline
  (holdout 0.494).
- **C's fallbacks look competitive** because C usually trained 2–5 forests before failing,
  and the selection rule picks the best of them. That shows the engine's selection rule
  working, not the agent completing a run.

## Operational view: why runs ended

| Strategy | Completed: candidate selected | Completed: baseline selected | Failed: fallback baseline | Failed: fallback candidate |
|---|---|---|---|---|
| A random search | 8 | 4 | 0 | 0 |
| B scripted multi-agent | 5 | 7 | 0 | 0 |
| C LLM single agent | 0 | 0 | 7 | 5 |
| D LLM multi-agent | 2 | 1 | 7 | 2 |

"Completed: baseline selected" means the run ended normally and the predeclared rule found
no candidate better than the logistic baseline, which is a valid result. "Failed: fallback"
means the run failed and only the rule's fallback selection exists.

Primary failure category (one per failed run, protocol §9):

| Strategy | Repeated invalid decisions | Invalid structured decision | Evidence validation | Model inference | Others (infrastructure, budget, timeout, training, orchestration) |
|---|---|---|---|---|---|
| C LLM single agent | 12 | 0 | 0 | 0 | 0 |
| D LLM multi-agent | 1 | 4 | 3 | 1 | 0 |

- **C: all 12 runs hit the invalid-decision limit.** Every time, the last refused decision
  was a **duplicate proposal** (77 structured rejections in total, mostly duplicates). The
  agent re-proposed the exact spec of a trial it had already run, often alternating between
  two of them. Its context lists every trial with full parameters, and the repair message
  names the duplicate.
- **D: 8 of 9 failures were `unrecoverable_failure`,** declared by the supervisor after a role
  produced no valid decision. The causes:
  - duplicate or out-of-bounds designer proposals (4), e.g. `alpha=0.0001`, below the
    stated minimum of 0.001;
  - reviewer approvals that cited neither a trial nor the proposal (3);
  - one run that hit the invalid-decision limit.
- **The one "model inference" failure is really an infrastructure event.** In
  `linear_mixed__s303__llm_multi_agent`, an Ollama call failed while the machine was shutting
  down. The run paused, resumed in session 2 and later failed after duplicate designer
  proposals. The frozen rule 3 labels any run with an inference failure `model_inference`,
  and the label is reported as the rule produced it.
- **D's completed runs stopped for three different reasons:**
  - the candidate budget was used (6/6);
  - an agent stopped early (`insufficient_improvement`);
  - `insufficient_decision_budget`, after 5 candidates with 5 of 30 decisions left.
- **A and B never failed.** B always stopped early on its reviewer's or supervisor's
  recommendation, after 2.8 candidates on average.

## Decisions, tokens and latency

| Strategy | Decisions (all runs) | First-attempt valid | Repairs that worked | Invalid decisions | Median latency per call | Mean inference s per run | Mean tokens per run |
|---|---|---|---|---|---|---|---|
| B scripted multi-agent | 198 | 198/198 | n/a | 0 | n/a | n/a | n/a |
| C LLM single agent | 154 | 62/108 (57%) | 10/46 (22%) | 36 | 18.3 s | 222 | 32 312 |
| D LLM multi-agent | 214 | 173/194 (89%) | 6/20 (30%) | 14 | 11.4 s | 206 | 28 282 |

D's per-call prompts are shorter because each role sees only its own view: about 1 460 prompt
tokens per call, against about 2 340 for C. So D made 39% more calls per run than C, yet used
12% fewer tokens and slightly less inference time. Training took 1–3 s per run for every
strategy. For C and D, about 98% of wall time is model inference.

D per role (all 12 runs):

| Role | Decision attempts | Inference time |
|---|---|---|
| supervisor | 86 | 762 s |
| designer | 56 | 893 s |
| reviewer | 48 | 696 s |
| auditor | 24 | 122 s |

![Tokens per run](images/benchmark/tokens_by_architecture.svg)
![Where the time goes](images/benchmark/time_breakdown.svg)
![Quality versus time](images/benchmark/quality_vs_time.svg)
![Best development-CV so far](images/benchmark/best_so_far_cv.svg)

## Reviewer and coordination

| | B scripted reviewer | D LLM reviewer |
|---|---|---|
| Proposal reviews | 40: 34 approvals, 6 revision requests, 0 rejections | 33: 33 approvals, 0 revisions, 0 rejections |
| Results reviews | 12 | 1 |
| Experiments changed after reviewer feedback | 7 | 0 |
| Reviewer decision attempts refused by the engine | 0 | 12 of 48 (all evidence rules: missing trial or proposal citation) |
| Failure hand-backs caused by the reviewer | 0 | 4 of 13 in D (designer 8, supervisor 1) |
| Agent handoffs | 128 | 108 |

- **The scripted reviewer changed the course of 7 runs.** For example, it rejected a deeper
  forest because of high fold variance, and the designer proposed a simpler one (trace
  below).
- **The LLM reviewer approved every proposal it validly reviewed.** In this benchmark it
  added failure opportunities (4 hand-backs), and no critical review was observed. That is
  an association: the reviewer was not ablated, so no causal effect is claimed either way.
- **Result-event resolution (review decision A) ran live.** C cited a training-result event
  instead of the trial ID 5 times. All 5 resolved to the right trial (e.g. `E0013` → `T03`)
  and none were refused.
- **D's reviewer never cited result events in the final runs.** Its 12 refused attempts cited
  no trial or proposal at all, which resolution does not, and should not, repair.

## Research questions (associations on 4 tasks)

1. **Multi-agent (D) vs random search (A): inconclusive.**
   - In the 3 of 12 blocks where D completed, it won 2 and tied 1 (mean +0.018).
   - One win has a paired interval that excludes 0 (`hastie_nonlinear` s303, +0.035
     [+0.012, +0.060]).
   - D failed in the other 9 blocks, so the comparison covers only the runs that survived,
     all on 2 tasks.
   - Including fallbacks, D was worse on average (−0.029), driven by one failed run.
2. **LLM vs scripted.**
   - In this setup the scripted workflow (B) was far more reliable: 12/12 completions,
     against 0/12 for C and 3/12 for D.
   - B was about 44× faster per run than D.
   - On the 3 blocks where D completed, D vs B was 1 win and 2 ties.
   - There is no evidence here that local-LLM decisions improve on deterministic rules, and
     clear evidence that with this 7B model they are much less reliable.
3. **Multi-agent (D) vs single LLM agent (C).**
   - No predictive pair exists, because C never completed.
   - Operationally D was more reliable: 3/12 completions vs 0/12, first-attempt validity 89%
     vs 57%, and 14 invalid decisions vs 36.
   - The single agent's dominant failure, repeated duplicates, did not occur in the same form
     in D, where a supervisor and a designer split the work.
4. **Latency and token overhead.**
   - D made 17.8 calls per run against C's 12.8, but used 28.3 k tokens (C 32.3 k) and 206 s
     of inference (C 222 s).
   - Per call D was faster (median 11.4 s vs 18.3 s) because its role prompts are smaller.
   - Both took 44–58× the scripted strategies' wall time.
5. **Does the reviewer improve reliability or add failure opportunities?**
   - In D it added failure opportunities: 12 refused reviewer attempts and 4 of 13 failure
     hand-backs. It never requested a revision.
   - In B the rule-based reviewer requested 6 revisions and changed 7 experiments, and B
     tied A overall.
   - No ablation was run, so this is not a causal finding.
6. **Budget efficiency.**
   - The decision cap (30) did not bind: LLM runs ended with 5–21 decisions unused, and only
     one D run stopped on `insufficient_decision_budget`.
   - A used all 6 candidates every time. B used 2.8 on average and tied A. C and D used 3.4
     and 2.8 before failing.
   - Extra candidates helped only on `hastie_nonlinear`, where forests beat the logistic
     baseline.
7. **When each strategy does well or poorly.**
   - `linear_mixed` and `quality_imbalanced`: the logistic baseline was hard to beat. A and B
     selected it in 6 of 6 blocks, with identical holdout predictions, and D's one completed
     `quality_imbalanced` run did the same.
   - `hastie_nonlinear` (nonlinear): model choice mattered. D's two completed runs found the
     best forests (+0.020 and +0.035 over A), but its third run tuned only logistic
     regression and failed.
   - `credit_g` (small, real): the A vs B differences (−0.035 to +0.021) all have wide
     paired intervals that include 0.
   - The LLM strategies failed on every task, mostly where the designer repeated itself or
     violated a bound.

## A decision changed by evidence (real event log, live LLM run)

This trace is from `hastie_nonlinear__s202__llm_multi_agent` (strategy D, qwen2.5:7b, final
benchmark). It is trimmed from the SQLite event log, and the IDs are the engine's own.

```
E0011 engine            baseline_result  T02 logistic baseline: macro F1 0.481 ± 0.012
E0015 designer→reviewer proposal P01     "increased regularization to T02"
E0018 engine→supervisor tool_result      T03 for P01: macro F1 0.481 ± 0.012
E0025 engine→supervisor tool_result      T04 for P02 (reduced alpha): 0.481 ± 0.012
E0030 engine→supervisor tool_result      T05 for P03 (alpha=0.001):   0.481 ± 0.012
E0031 supervisor→designer delegate_task  "T05 mean F1 is close to baseline"   evidence [T05, P03]
E0032 designer→reviewer proposal P04     "random forest with balanced class weight to
                                          explore ensemble methods"            evidence [T05, P03]
E0035 engine→supervisor tool_result      T06 for P04: macro F1 0.843 ± 0.011
E0043 reviewer          decision_rejected "an approval must cite the proposal under review (P06)"
E0044 reviewer→engine   approval P06     (repaired: now cites P06, T07, P05)
E0047 supervisor→engine completion       "candidate budget exhausted; T06 has the highest mean"
E0051 engine            selection_locked T07 (selection-v1: T06 0.843 and T07 0.838 are within
                                          the 0.005 tie band; the simpler forest wins)
```

What the trace shows:
1. Three flat results on a nonlinear task changed the designer's next action from tuning
   logistic regression to a random forest (+0.36 CV macro F1).
2. The engine refused an approval that did not cite the proposal under review, then
   accepted the repaired one.
3. The final choice came from the deterministic selection rule, not from the supervisor's
   claim.

A scripted example of reviewer feedback changing a proposal comes from Phase 3
(`phase3-B-breast-cancer`). The reviewer cited T03's fold SD of 0.050 and requested a simpler
comparison instead of a deeper forest. The designer's revision, P03 (depth 4, leaf 10,
`revision_of=P02`), was approved.

## Validation pilots (pilot task only; not evidence about strategies)

| Pilot | C | D | Finding |
|---|---|---|---|
| v1 | FAILED, 0 candidates | FAILED, 2 candidates | The hypothesis rule was not stated to the model, and the reviewer was offered an approval it could not make. Fixed in p6-v2 |
| v2 | COMPLETED | COMPLETED, 0 candidates | `no_eligible_experiments` was accepted when it was untrue. Fixed in p6-v3 |
| v3 | COMPLETED, 6 candidates | FAILED, 0 candidates | The reviewer cited a result event instead of a trial, which led to review decision A |
| v4 | FAILED, 3 candidates (duplicates) | FAILED, 3 candidates (alpha below bound) | No implementation defect: model reliability, documented. 8/8 integrity checks PASS |

The pilot v3 details are kept in the appendix below. The pilot v4 records are in
`benchmarks/pilot-p6-v4/` (local, Git-ignored) and summarized in
[benchmark-protocol.md](benchmark-protocol.md) §15.

## Reproduce

```bash
uv run experimentlab benchmark validate configs/benchmark/full.toml
uv run experimentlab benchmark plan     configs/benchmark/full.toml      # freeze
uv run experimentlab benchmark run      benchmarks/final-p6-v2 --confirm-full
uv run experimentlab benchmark finalize benchmarks/final-p6-v2          # manifest, then holdouts
uv run experimentlab benchmark report   benchmarks/final-p6-v2          # rebuild all tables/charts
uv run experimentlab benchmark verify   benchmarks/final-p6-v2          # integrity checks
```

These commands need `data/benchmark/credit_g.csv` (see [datasets.md](datasets.md)) and
Ollama with `qwen2.5:7b` at the pinned digest. LLM decisions at temperature 0 with a fixed
seed are repeatable on the same machine and Ollama version, but not guaranteed across
hardware.

Published records:
- [raw_results.csv](benchmark/raw_results.csv): one row per run.
- [raw_results.json](benchmark/raw_results.json): adds per-role and trajectory details.
- [aggregate_results.csv](benchmark/aggregate_results.csv)
- [paired_comparisons.csv](benchmark/paired_comparisons.csv)
- [paired_summary.csv](benchmark/paired_summary.csv)
- [coordination.csv](benchmark/coordination.csv)
- [failure_categories.csv](benchmark/failure_categories.csv)
- [failures.json](benchmark/failures.json)
- [selection_manifest.json](benchmark/selection_manifest.json)
- [benchmark_protocol.json](benchmark/benchmark_protocol.json)
- [generated report](benchmark/benchmark_report.md)

**Deviation, disclosed:** after finalization, three charts had overlapping or clipped labels:
`completion`, `holdout_by_task` and `tokens_by_architecture`. I fixed the layout in
`benchmark/charts.py`, which is presentation code outside the fingerprint, and rebuilt the
report. All data files were byte-identical before and after, and `benchmark verify` still
passes.

## Appendix: pilot v3 details (development-CV only, recorded before the freeze)

### Pilot v3 (prompts p6-v3 / p6-single-v3, schema p6-schema-v3); 2026-12-22

| Strategy | Run status | Stop reason | Candidates | CV macro F1 of selection | Selected | Wall s | Decisions (first-attempt valid) | Reported tokens (prompt / output) | Median s per decision |
|---|---|---|---|---|---|---|---|---|---|
| A random search | COMPLETED | candidate_budget_exhausted | 6/6 | 0.883 | T08 forest | 4 | n/a | n/a | n/a |
| B scripted multi-agent | COMPLETED | reviewer_recommended_stop | 3/6 | 0.876 | T03 forest | 4 | 16 (16/16) | n/a | n/a |
| C LLM single agent | COMPLETED | candidate_budget_exhausted | 6/6 | 0.875 | T03 forest | 261 | 14 (12/13) | 34 384 (32 025 / 2 359) | 20.1 |
| D LLM multi-agent | **FAILED** | unrecoverable_failure | 0/6 | 0.851 (logistic fallback) | T02 logistic | 94 | 9 (7/8) | 11 554 (10 636 / 918) | 9.7 |

The logistic baseline's CV macro F1 is 0.851 on this split.

- **Decision budget at stop:**
  - C: 14/24 consumed, required reserve 1.
  - D: 9/24 consumed, required reserve 6.
  - B: 16/24 consumed, required reserve 5.
- **D per role:**

  | Role | Decisions | Seconds |
  |---|---|---|
  | supervisor | 4 | 34.5 |
  | auditor | 2 | 9.4 |
  | designer | 1 | 16.7 |
  | reviewer | 2 | 30.9 |
- **Model:** Ollama reported 5.4 GB loaded, 3.4 GB of it in GPU memory. Warm-up took 0.8–3.8 s.
- **Resources:** peak RSS per run process was about 0.21 GB. The whole pilot took 6 min 05 s,
  and each benchmark folder is under 1 MB.

### What the pilots found (all on the pilot task)

| Pilot | C | D | Defect found | Fix |
|---|---|---|---|---|
| v1 | FAILED, 0 candidates | FAILED, 2 candidates | Hypotheses of 4–5 words failed the 6-word rule the model was never told about. D's reviewer kept choosing an approval the engine forbids. | The rule is stated in the prompt and field description; the reviewer's menu hides `approve` for such a proposal. |
| v2 | COMPLETED, 6 candidates | COMPLETED, 0 candidates | `no_eligible_experiments` was accepted after the engine's hand-back for an invalid *reviewer* output, with 6 candidates left. C also used it after spending all 6 candidates. | Accepted only after the designer's own report, and while candidates remain. |
| v3 | COMPLETED, 6 candidates | FAILED, 0 candidates | D's reviewer cited `E0007`, the engine event that reports T02's result, where the rule wants the trial ID `T02`. It repeated this after the repair feedback. The supervisor then stopped with `unrecoverable_failure` after one hand-back. | **Not changed** (no pilot-driven changes after v3). Raised as a decision in the Phase 6 interim report. |

These failures are the kind of evidence the benchmark is meant to collect. With
qwen2.5:7b, the four-role workflow has more places where a single invalid output ends a
run. The engine contained every such case: it rejected the invalid decision, recorded
why, and ended the run with a truthful reason.

