# BENCHMARK RESULTS: final-p6-v2

- Protocol: `bench-protocol-v1` · fingerprint `514dd2cdc1980446` · frozen 2026-12-22T17:42:27+00:00
- Tasks: linear_mixed, hastie_nonlinear, quality_imbalanced, credit_g · seeds: 101, 202, 303 · strategies: 4 · cells: 48
- Budget per run: 6 candidates, 3 folds, 30 decision calls, 1800 s
- Model (LLM strategies): qwen2.5:7b digest `845dbda0ea48`
- Holdout revealed: **yes** (selection manifest `3cfa3eb985ba9070`, 2026-12-23T06:46:56+00:00)

## Main table (all tasks)

Operational columns count every planned run. The holdout macro F1 columns use COMPLETED runs only (n shown); failed runs' fallback selections are in a separate table below.

| Strategy | planned | completed | failed | completion | holdout macro F1 mean | median | n | runtime s mean | median | candidate attempts | inference calls | tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A random search | 12 | 12 | 0 | 1.00 | 0.853 | 0.858 | 12 | 4 | 4 | 6.0 | n/a | n/a |
| B scripted multi-agent | 12 | 12 | 0 | 1.00 | 0.850 | 0.860 | 12 | 5 | 4 | 2.8 | n/a | n/a |
| C LLM single agent | 12 | 0 | 12 | 0.00 | n/a | n/a | 0 | 227 | 218 | 3.4 | 12.8 | 32312 |
| D LLM multi-agent | 12 | 3 | 9 | 0.25 | 0.875 | 0.873 | 3 | 211 | 217 | 2.8 | 17.8 | 28282 |

## Operational view: outcomes and failure categories

| Strategy | completed: candidate selected | completed: baseline selected | failed: fallback baseline | failed: fallback candidate | failed: no selection | not terminal |
|---|---|---|---|---|---|---|
| A random search | 8 | 4 | 0 | 0 | 0 | 0 |
| B scripted multi-agent | 5 | 7 | 0 | 0 | 0 | 0 |
| C LLM single agent | 0 | 0 | 7 | 5 | 0 | 0 |
| D LLM multi-agent | 2 | 1 | 7 | 2 | 0 | 0 |

Primary failure category of each run that did not complete (one per run):

| Strategy | infrastructure | model inference | invalid structured decision | evidence validation | repeated invalid decisions | budget exhaustion | timeout | training failure | orchestration failure |
|---|---|---|---|---|---|---|---|---|---|
| A random search | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B scripted multi-agent | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C LLM single agent | 0 | 0 | 0 | 0 | 12 | 0 | 0 | 0 | 0 |
| D LLM multi-agent | 0 | 1 | 4 | 3 | 1 | 0 | 0 | 0 | 0 |

Why completed runs stopped, and non-fatal events:

| Strategy | candidate budget used | agent early stop | budget exhaustion | timeout | failed trials | structured-invalid attempts | evidence-invalid attempts | inference failures | resumed runs |
|---|---|---|---|---|---|---|---|---|---|
| A random search | 12 | 0 | 0 | 0 | 0 | n/a | n/a | n/a | 0 |
| B scripted multi-agent | 0 | 12 | 0 | 0 | 0 | 0 | 0 | n/a | 0 |
| C LLM single agent | 0 | 0 | 0 | 0 | 0 | 77 | 5 | 0 | 1 |
| D LLM multi-agent | 1 | 1 | 1 | 0 | 0 | 22 | 12 | 1 | 1 |

## Predictive view: holdout macro F1 by dataset and by seed (completed runs only)

| Scope | Strategy | n / planned | mean | median | sd | min..max |
|---|---|---|---|---|---|---|
| credit_g | A random search | 3 / 3 | 0.696 | 0.690 | 0.018 | 0.681..0.716 |
| credit_g | B scripted multi-agent | 3 / 3 | 0.681 | 0.687 | 0.032 | 0.646..0.710 |
| credit_g | C LLM single agent | 0 / 3 | n/a | n/a | n/a | n/a..n/a |
| credit_g | D LLM multi-agent | 0 / 3 | n/a | n/a | n/a | n/a..n/a |
| hastie_nonlinear | A random search | 3 / 3 | 0.850 | 0.854 | 0.014 | 0.835..0.862 |
| hastie_nonlinear | B scripted multi-agent | 3 / 3 | 0.855 | 0.852 | 0.012 | 0.845..0.867 |
| hastie_nonlinear | C LLM single agent | 0 / 3 | n/a | n/a | n/a | n/a..n/a |
| hastie_nonlinear | D LLM multi-agent | 2 / 3 | 0.876 | 0.876 | 0.030 | 0.855..0.897 |
| linear_mixed | A random search | 3 / 3 | 0.990 | 0.990 | 0.000 | 0.990..0.990 |
| linear_mixed | B scripted multi-agent | 3 / 3 | 0.990 | 0.990 | 0.000 | 0.990..0.990 |
| linear_mixed | C LLM single agent | 0 / 3 | n/a | n/a | n/a | n/a..n/a |
| linear_mixed | D LLM multi-agent | 0 / 3 | n/a | n/a | n/a | n/a..n/a |
| quality_imbalanced | A random search | 3 / 3 | 0.876 | 0.873 | 0.027 | 0.851..0.905 |
| quality_imbalanced | B scripted multi-agent | 3 / 3 | 0.876 | 0.873 | 0.027 | 0.851..0.905 |
| quality_imbalanced | C LLM single agent | 0 / 3 | n/a | n/a | n/a | n/a..n/a |
| quality_imbalanced | D LLM multi-agent | 1 / 3 | 0.873 | 0.873 | n/a | 0.873..0.873 |
| seed 101 | A random search | 4 / 4 | 0.853 | 0.853 | 0.112 | 0.716..0.990 |
| seed 101 | B scripted multi-agent | 4 / 4 | 0.843 | 0.848 | 0.124 | 0.687..0.990 |
| seed 101 | C LLM single agent | 0 / 4 | n/a | n/a | n/a | n/a..n/a |
| seed 101 | D LLM multi-agent | 0 / 4 | n/a | n/a | n/a | n/a..n/a |
| seed 202 | A random search | 4 / 4 | 0.855 | 0.870 | 0.127 | 0.690..0.990 |
| seed 202 | B scripted multi-agent | 4 / 4 | 0.864 | 0.878 | 0.117 | 0.710..0.990 |
| seed 202 | C LLM single agent | 0 / 4 | n/a | n/a | n/a | n/a..n/a |
| seed 202 | D LLM multi-agent | 1 / 4 | 0.855 | 0.855 | n/a | 0.855..0.855 |
| seed 303 | A random search | 4 / 4 | 0.852 | 0.868 | 0.127 | 0.681..0.990 |
| seed 303 | B scripted multi-agent | 4 / 4 | 0.844 | 0.870 | 0.143 | 0.646..0.990 |
| seed 303 | C LLM single agent | 0 / 4 | n/a | n/a | n/a | n/a..n/a |
| seed 303 | D LLM multi-agent | 2 / 4 | 0.885 | 0.885 | 0.017 | 0.873..0.897 |

## Paired differences (holdout macro F1, a - b, absolute units; completed runs only)

Practical tie threshold |Δ| < 0.01. Pairs are (task, seed) blocks where both runs completed; excluded pairs are counted. Win/tie/loss is descriptive; no significance test is applied (see protocol).

| a | b | pairs (excluded) | mean Δ | median Δ | min..max | win/tie/loss for a |
|---|---|---|---|---|---|---|
| B scripted multi-agent | A random search | 12 (0) | -0.003 | 0.000 | -0.035..0.021 | 2/8/2 |
| C LLM single agent | A random search | 0 (12) | n/a | n/a | n/a..n/a | 0/0/0 |
| D LLM multi-agent | A random search | 3 (9) | 0.018 | 0.020 | 0.000..0.035 | 2/1/0 |
| C LLM single agent | B scripted multi-agent | 0 (12) | n/a | n/a | n/a..n/a | 0/0/0 |
| D LLM multi-agent | B scripted multi-agent | 3 (9) | 0.011 | 0.003 | 0.000..0.030 | 1/2/0 |
| D LLM multi-agent | C LLM single agent | 0 (12) | n/a | n/a | n/a..n/a | 0/0/0 |

Development CV macro F1, same pairs rule:

| a | b | pairs (excluded) | mean Δ | median Δ | min..max | win/tie/loss for a |
|---|---|---|---|---|---|---|
| B scripted multi-agent | A random search | 12 (0) | 0.003 | 0.000 | -0.007..0.034 | 1/11/0 |
| C LLM single agent | A random search | 0 (12) | n/a | n/a | n/a..n/a | 0/0/0 |
| D LLM multi-agent | A random search | 3 (9) | 0.014 | 0.013 | 0.000..0.030 | 2/1/0 |
| C LLM single agent | B scripted multi-agent | 0 (12) | n/a | n/a | n/a..n/a | 0/0/0 |
| D LLM multi-agent | B scripted multi-agent | 3 (9) | 0.001 | 0.000 | -0.003..0.007 | 0/3/0 |
| D LLM multi-agent | C LLM single agent | 0 (12) | n/a | n/a | n/a..n/a | 0/0/0 |

## Fallback-inclusive view (NOT autonomous experimentation)

Adds runs that FAILED but still had a locked selection (whatever trial the selection rule found when the run stopped; usually a fixed baseline). These numbers measure what the system would deliver with its fallback, not what the strategy achieved.

| Strategy | runs with a holdout macro F1 | mean | median | of which failed-run fallbacks |
|---|---|---|---|---|
| A random search | 12 | 0.853 | 0.858 | 0 |
| B scripted multi-agent | 12 | 0.850 | 0.860 | 0 |
| C LLM single agent | 12 | 0.857 | 0.870 | 12 |
| D LLM multi-agent | 12 | 0.824 | 0.864 | 9 |

Paired, fallback-inclusive:

| a | b | pairs (excluded) | mean Δ | median Δ | min..max | win/tie/loss for a |
|---|---|---|---|---|---|---|
| B scripted multi-agent | A random search | 12 (0) | -0.003 | 0.000 | -0.035..0.021 | 2/8/2 |
| C LLM single agent | A random search | 12 (0) | 0.004 | 0.000 | -0.030..0.040 | 4/6/2 |
| D LLM multi-agent | A random search | 12 (0) | -0.029 | 0.000 | -0.361..0.035 | 2/7/3 |
| C LLM single agent | B scripted multi-agent | 12 (0) | 0.007 | 0.000 | 0.000..0.035 | 3/9/0 |
| D LLM multi-agent | B scripted multi-agent | 12 (0) | -0.027 | 0.000 | -0.351..0.042 | 2/8/2 |
| D LLM multi-agent | C LLM single agent | 12 (0) | -0.033 | 0.000 | -0.374..0.036 | 1/9/2 |

## Decision reliability and coordination (pooled over runs)

| Strategy | decisions | first-attempt valid | repairs succeeded | invalid decisions | evidence resolved / refused | handoffs | reviews (approve / revise / reject) | results reviews | changes after feedback |
|---|---|---|---|---|---|---|---|---|---|
| A random search | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| B scripted multi-agent | 198 | 198/198 | n/a | 0 | 21 / 0 | 128 | 40 (34 / 6 / 0) | 12 | 7 |
| C LLM single agent | 154 | 62/108 | 10/46 | 36 | 5 / 0 | n/a | n/a | n/a | n/a |
| D LLM multi-agent | 214 | 173/194 | 6/20 | 14 | 0 / 0 | 108 | 33 (33 / 0 / 0) | 1 | 0 |

## Per run

| cell | status | outcome | stop reason | CV F1 | holdout F1 | wall s | decisions | tokens | selected |
|---|---|---|---|---|---|---|---|---|---|
| linear_mixed__s101__llm_single_agent | finalized | failed_fallback_baseline | repeated_invalid_decisions | 0.982 | 0.990 | 257 | 14 | 34697 | T02 (logistic_regression) |
| linear_mixed__s101__scripted_multi_agent | finalized | completed_baseline_selected | reviewer_recommended_stop | 0.982 | 0.990 | 3 | 13 | n/a | T02 (logistic_regression) |
| linear_mixed__s101__random_search | finalized | completed_candidate_selected | candidate_budget_exhausted | 0.982 | 0.990 | 5 | n/a | n/a | T04 (logistic_regression) |
| linear_mixed__s101__llm_multi_agent | finalized | failed_fallback_baseline | unrecoverable_failure | 0.982 | 0.990 | 204 | 18 | 27868 | T02 (logistic_regression) |
| linear_mixed__s202__llm_multi_agent | finalized | failed_fallback_baseline | unrecoverable_failure | 0.982 | 0.990 | 87 | 9 | 11711 | T02 (logistic_regression) |
| linear_mixed__s202__llm_single_agent | finalized | failed_fallback_baseline | repeated_invalid_decisions | 0.982 | 0.990 | 289 | 16 | 39581 | T02 (logistic_regression) |
| linear_mixed__s202__scripted_multi_agent | finalized | completed_baseline_selected | reviewer_recommended_stop | 0.982 | 0.990 | 3 | 13 | n/a | T02 (logistic_regression) |
| linear_mixed__s202__random_search | finalized | completed_candidate_selected | candidate_budget_exhausted | 0.979 | 0.990 | 3 | n/a | n/a | T06 (logistic_regression) |
| linear_mixed__s303__random_search | finalized | completed_baseline_selected | candidate_budget_exhausted | 0.982 | 0.990 | 3 | n/a | n/a | T02 (logistic_regression) |
| linear_mixed__s303__llm_multi_agent | finalized | failed_fallback_candidate | unrecoverable_failure | 0.980 | 0.990 | 222 | 19 | 27957 | T03 (logistic_regression) |
| linear_mixed__s303__llm_single_agent | finalized | failed_fallback_baseline | repeated_invalid_decisions | 0.982 | 0.990 | 207 | 12 | 28228 | T02 (logistic_regression) |
| linear_mixed__s303__scripted_multi_agent | finalized | completed_baseline_selected | reviewer_recommended_stop | 0.982 | 0.990 | 3 | 13 | n/a | T02 (logistic_regression) |
| hastie_nonlinear__s101__llm_multi_agent | finalized | failed_fallback_baseline | unrecoverable_failure | 0.494 | 0.494 | 202 | 17 | 26539 | T02 (logistic_regression) |
| hastie_nonlinear__s101__random_search | finalized | completed_candidate_selected | candidate_budget_exhausted | 0.837 | 0.854 | 7 | n/a | n/a | T08 (random_forest) |
| hastie_nonlinear__s101__llm_single_agent | finalized | failed_fallback_candidate | repeated_invalid_decisions | 0.856 | 0.867 | 288 | 15 | 38830 | T03 (random_forest) |
| hastie_nonlinear__s101__scripted_multi_agent | finalized | completed_candidate_selected | insufficient_improvement | 0.844 | 0.845 | 10 | 22 | n/a | T04 (random_forest) |
| hastie_nonlinear__s202__scripted_multi_agent | finalized | completed_candidate_selected | reviewer_recommended_stop | 0.841 | 0.852 | 10 | 22 | n/a | T05 (random_forest) |
| hastie_nonlinear__s202__llm_single_agent | finalized | failed_fallback_candidate | repeated_invalid_decisions | 0.854 | 0.857 | 206 | 11 | 25798 | T04 (random_forest) |
| hastie_nonlinear__s202__random_search | finalized | completed_candidate_selected | candidate_budget_exhausted | 0.808 | 0.835 | 4 | n/a | n/a | T08 (random_forest) |
| hastie_nonlinear__s202__llm_multi_agent | finalized | completed_candidate_selected | candidate_budget_exhausted | 0.838 | 0.855 | 308 | 25 | 43471 | T07 (random_forest) |
| hastie_nonlinear__s303__scripted_multi_agent | finalized | completed_candidate_selected | reviewer_recommended_stop | 0.836 | 0.867 | 7 | 19 | n/a | T06 (random_forest) |
| hastie_nonlinear__s303__llm_single_agent | finalized | failed_fallback_candidate | repeated_invalid_decisions | 0.849 | 0.902 | 201 | 11 | 25759 | T03 (random_forest) |
| hastie_nonlinear__s303__llm_multi_agent | finalized | completed_candidate_selected | insufficient_decision_budget | 0.843 | 0.897 | 309 | 25 | 41864 | T06 (random_forest) |
| hastie_nonlinear__s303__random_search | finalized | completed_candidate_selected | candidate_budget_exhausted | 0.830 | 0.862 | 3 | n/a | n/a | T05 (random_forest) |
| quality_imbalanced__s101__scripted_multi_agent | finalized | completed_baseline_selected | reviewer_recommended_stop | 0.849 | 0.851 | 4 | 15 | n/a | T02 (logistic_regression) |
| quality_imbalanced__s101__random_search | finalized | completed_baseline_selected | candidate_budget_exhausted | 0.849 | 0.851 | 5 | n/a | n/a | T02 (logistic_regression) |
| quality_imbalanced__s101__llm_multi_agent | finalized | failed_fallback_baseline | unrecoverable_failure | 0.849 | 0.851 | 123 | 11 | 15763 | T02 (logistic_regression) |
| quality_imbalanced__s101__llm_single_agent | finalized | failed_fallback_baseline | repeated_invalid_decisions | 0.849 | 0.851 | 240 | 14 | 36879 | T02 (logistic_regression) |
| quality_imbalanced__s202__llm_multi_agent | finalized | failed_fallback_baseline | unrecoverable_failure | 0.851 | 0.905 | 239 | 20 | 33396 | T02 (logistic_regression) |
| quality_imbalanced__s202__random_search | finalized | completed_baseline_selected | candidate_budget_exhausted | 0.851 | 0.905 | 4 | n/a | n/a | T02 (logistic_regression) |
| quality_imbalanced__s202__scripted_multi_agent | finalized | completed_baseline_selected | reviewer_recommended_stop | 0.851 | 0.905 | 4 | 15 | n/a | T02 (logistic_regression) |
| quality_imbalanced__s202__llm_single_agent | finalized | failed_fallback_baseline | repeated_invalid_decisions | 0.851 | 0.905 | 166 | 10 | 24681 | T02 (logistic_regression) |
| quality_imbalanced__s303__scripted_multi_agent | finalized | completed_baseline_selected | reviewer_recommended_stop | 0.852 | 0.873 | 3 | 13 | n/a | T02 (logistic_regression) |
| quality_imbalanced__s303__random_search | finalized | completed_baseline_selected | candidate_budget_exhausted | 0.852 | 0.873 | 3 | n/a | n/a | T02 (logistic_regression) |
| quality_imbalanced__s303__llm_single_agent | finalized | failed_fallback_baseline | repeated_invalid_decisions | 0.852 | 0.873 | 230 | 13 | 34102 | T02 (logistic_regression) |
| quality_imbalanced__s303__llm_multi_agent | finalized | completed_baseline_selected | insufficient_improvement | 0.852 | 0.873 | 212 | 18 | 29221 | T02 (logistic_regression) |
| credit_g__s101__random_search | finalized | completed_candidate_selected | candidate_budget_exhausted | 0.670 | 0.716 | 5 | n/a | n/a | T07 (random_forest) |
| credit_g__s101__scripted_multi_agent | finalized | completed_baseline_selected | reviewer_recommended_stop | 0.664 | 0.687 | 3 | 15 | n/a | T02 (logistic_regression) |
| credit_g__s101__llm_multi_agent | finalized | failed_fallback_baseline | unrecoverable_failure | 0.664 | 0.687 | 114 | 11 | 15480 | T02 (logistic_regression) |
| credit_g__s101__llm_single_agent | finalized | failed_fallback_baseline | repeated_invalid_decisions | 0.664 | 0.687 | 162 | 10 | 24534 | T02 (logistic_regression) |
| credit_g__s202__llm_multi_agent | finalized | failed_fallback_baseline | unrecoverable_failure | 0.659 | 0.667 | 228 | 19 | 30034 | T02 (logistic_regression) |
| credit_g__s202__scripted_multi_agent | finalized | completed_candidate_selected | reviewer_recommended_stop | 0.691 | 0.710 | 4 | 20 | n/a | T03 (random_forest) |
| credit_g__s202__random_search | finalized | completed_candidate_selected | candidate_budget_exhausted | 0.694 | 0.690 | 4 | n/a | n/a | T08 (random_forest) |
| credit_g__s202__llm_single_agent | finalized | failed_fallback_candidate | repeated_invalid_decisions | 0.705 | 0.721 | 161 | 10 | 24480 | T03 (random_forest) |
| credit_g__s303__llm_multi_agent | finalized | failed_fallback_candidate | repeated_invalid_decisions | 0.674 | 0.689 | 282 | 22 | 36079 | T03 (logistic_regression) |
| credit_g__s303__llm_single_agent | finalized | failed_fallback_candidate | repeated_invalid_decisions | 0.680 | 0.653 | 324 | 18 | 50177 | T06 (random_forest) |
| credit_g__s303__scripted_multi_agent | finalized | completed_candidate_selected | reviewer_recommended_stop | 0.688 | 0.646 | 5 | 18 | n/a | T05 (random_forest) |
| credit_g__s303__random_search | finalized | completed_candidate_selected | candidate_budget_exhausted | 0.696 | 0.681 | 3 | n/a | n/a | T03 (logistic_regression) |

## Failures and anomalies

- `linear_mixed__s101__llm_single_agent` [repeated_invalid_decisions]: run FAILED (repeated_invalid_decisions); 3 invalid decision(s)
- `linear_mixed__s101__llm_multi_agent` [invalid_structured_decision]: run FAILED (unrecoverable_failure); 1 invalid decision(s)
- `linear_mixed__s202__llm_multi_agent` [evidence_validation]: run FAILED (unrecoverable_failure); 1 invalid decision(s)
- `linear_mixed__s202__llm_single_agent` [repeated_invalid_decisions]: run FAILED (repeated_invalid_decisions); 3 invalid decision(s)
- `linear_mixed__s303__llm_multi_agent` [model_inference]: run FAILED (unrecoverable_failure); 1 invalid decision(s); interrupted attempts 0, sessions 2
- `linear_mixed__s303__llm_single_agent` [repeated_invalid_decisions]: run FAILED (repeated_invalid_decisions); 3 invalid decision(s); interrupted attempts 0, sessions 2
- `hastie_nonlinear__s101__llm_multi_agent` [evidence_validation]: run FAILED (unrecoverable_failure); 1 invalid decision(s)
- `hastie_nonlinear__s101__llm_single_agent` [repeated_invalid_decisions]: run FAILED (repeated_invalid_decisions); 3 invalid decision(s)
- `hastie_nonlinear__s202__llm_single_agent` [repeated_invalid_decisions]: run FAILED (repeated_invalid_decisions); 3 invalid decision(s)
- `hastie_nonlinear__s303__llm_single_agent` [repeated_invalid_decisions]: run FAILED (repeated_invalid_decisions); 3 invalid decision(s)
- `hastie_nonlinear__s303__llm_multi_agent` [budget_exhaustion]: 2 invalid decision(s)
- `quality_imbalanced__s101__llm_multi_agent` [invalid_structured_decision]: run FAILED (unrecoverable_failure); 1 invalid decision(s)
- `quality_imbalanced__s101__llm_single_agent` [repeated_invalid_decisions]: run FAILED (repeated_invalid_decisions); 3 invalid decision(s)
- `quality_imbalanced__s202__llm_multi_agent` [evidence_validation]: run FAILED (unrecoverable_failure); 1 invalid decision(s)
- `quality_imbalanced__s202__llm_single_agent` [repeated_invalid_decisions]: run FAILED (repeated_invalid_decisions); 3 invalid decision(s)
- `quality_imbalanced__s303__llm_single_agent` [repeated_invalid_decisions]: run FAILED (repeated_invalid_decisions); 3 invalid decision(s)
- `quality_imbalanced__s303__llm_multi_agent` [agent_early_stop]: 1 invalid decision(s)
- `credit_g__s101__llm_multi_agent` [invalid_structured_decision]: run FAILED (unrecoverable_failure); 1 invalid decision(s)
- `credit_g__s101__llm_single_agent` [repeated_invalid_decisions]: run FAILED (repeated_invalid_decisions); 3 invalid decision(s)
- `credit_g__s202__llm_multi_agent` [invalid_structured_decision]: run FAILED (unrecoverable_failure); 1 invalid decision(s)
- `credit_g__s202__llm_single_agent` [repeated_invalid_decisions]: run FAILED (repeated_invalid_decisions); 3 invalid decision(s)
- `credit_g__s303__llm_multi_agent` [repeated_invalid_decisions]: run FAILED (repeated_invalid_decisions); 3 invalid decision(s)
- `credit_g__s303__llm_single_agent` [repeated_invalid_decisions]: run FAILED (repeated_invalid_decisions); 3 invalid decision(s)

## Charts

![holdout_by_task.svg](../images/benchmark/holdout_by_task.svg)
![quality_vs_time.svg](../images/benchmark/quality_vs_time.svg)
![tokens_by_architecture.svg](../images/benchmark/tokens_by_architecture.svg)
![time_breakdown.svg](../images/benchmark/time_breakdown.svg)
![best_so_far_cv.svg](../images/benchmark/best_so_far_cv.svg)
![completion.svg](../images/benchmark/completion.svg)

n/a = not applicable or not measured (never zero). Rates carry their numerators and denominators in raw_results.csv.
