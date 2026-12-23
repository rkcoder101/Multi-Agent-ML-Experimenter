# Dataset register

The rule: a dataset or generator used during development (Phases 2–5) must not be used
for the Phase 6 benchmark. Phase 6 picks its final tasks from the reserved list and freezes
them in `docs/benchmark-protocol.md` before any comparison runs.

## Used during development

| Dataset | First used | Source | Rows × cols | Target (positive) | Fingerprint (SHA-256 of CSV) |
| --- | --- | --- | --- | --- | --- |
| `synthetic_churn` seed 42, 600 rows | Phase 1 | `experimentlab fixture` (own generator, `fixtures.py`) | 600 × 9 | `churned` (1) | `2ef0c05d81da41a80e51a40789d48bf51678e51f743877e2a04860e3f980ccee` |
| `synthetic_churn`, other seeds/sizes | Phase 1–2 tests | same generator, generated in tests | varies | `churned` | n/a |
| `breast_cancer` (WDBC) | Phase 2 | `sklearn.datasets.load_breast_cancer`, bundled (no download) | 569 × 31 | `diagnosis` (malignant) | `7e115a871fc47b0002ff74842ddb6b61b08baf51b137f171c34af4d053c0b081` (exported by scikit-learn 1.10.0) |
| Small ad-hoc frames in `tests/` | Phase 2 | `numpy` seeded random | ≤ 400 rows | `y` | n/a |

The whole `synthetic_churn` generator family counts as development data, at any seed.

## Reserved candidates (as listed before Phase 6, kept for the record)

| Candidate | Why it fits | Offline? | Phase 6 outcome |
| --- | --- | --- | --- |
| `sklearn.datasets.make_hastie_10_2` | A different synthetic generator (binary, 10 numeric features) | yes (generated) | final task `hastie_nonlinear` |
| `sklearn.datasets.make_classification` with some features binned into categories, seeds ≥ 1000 | Second generator family, with mixed types | yes (generated) | final tasks `linear_mixed` (seed 1101) and `quality_imbalanced` (seed 1301) |
| `sklearn.datasets.load_digits` recast to binary (e.g. digit ≥ 5) | Real bundled data never used in development | yes (bundled) | **rejected**: each writer contributed many rows, but the bundled copy has no writer IDs, so rows are not independent and the grouping cannot be respected (a grouped task this app refuses) |
| One OpenML binary dataset (e.g. credit-g), chosen in Phase 6 | Real mixed-type data | needs a one-time download, which needs your approval | final task `credit_g` (download approved in the Phase 6 review, decision C; downloaded 2026-12-22) |

## Phase 6: pilot dataset (machinery and runtime only)

| Task | Source | Rows | Positives | SHA-256 of CSV (prefix) |
| --- | --- | --- | --- | --- |
| `pilot_moons` | `make_moons(900, noise=0.35, random_state=9001)` + 4 noise columns, one binned noisy category, 5% MCAR | 900 | 50.0% | `931b3c368836…` |

Disjoint from development data and from the final tasks. Pilot results are labelled PILOT
RESULTS and are not evidence about any strategy.

## Phase 6: final benchmark datasets (frozen in `docs/benchmark-protocol.md`)

Never used for development, prompt writing or debugging. Before the protocol, they were only
generated (to check determinism) and checked for eligibility: no training, no leakage scan,
no profiling by an agent.

| Task | Role | Source | Rows | Positives | SHA-256 of CSV (prefix) | Licence |
| --- | --- | --- | --- | --- | --- | --- |
| `linear_mixed` | straightforward | `make_classification(1500, …, random_state=1101)` + 2 binned categoricals + 4% MCAR | 1500 | 40.6% | `436e1204c84a…` | synthetic |
| `hastie_nonlinear` | nonlinear | `make_hastie_10_2(2000, random_state=1201)` | 2000 | 50.5% | `321049d46599…` | synthetic |
| `quality_imbalanced` | imbalanced, quality problems (offline fallback) | `make_classification(2400, …, random_state=1301)` + 120-level category, MCAR/MAR/65%-sparse column, constant column, 1.5% exact duplicates | 2436 | 15.4% | `cfe72fcfc2f8…` | synthetic |
| `credit_g` | real mixed-type | UCI Statlog German Credit, OpenML id 31 | 1000 | 30.0% ("bad") | `38b6dbf6fb4b…` | CC BY 4.0 |

Generators and specs: `src/experimentlab/benchmark/datasets.py`. `benchmark plan` writes the
CSVs and task specs into the benchmark folder and records their hashes in the fingerprint.

## `credit_g`: data card

Added as the fourth final task (review decision C). Used **only for offline technical
evaluation** of the experimentation strategies. Nothing here is, or should be read as, a
model suitable for credit decisions.

| Item | Record |
| --- | --- |
| Source | UCI Machine Learning Repository, "Statlog (German Credit Data)", donated by Prof. Dr. Hans Hofmann, 1994; DOI 10.24432/C5NC77 |
| Copy used | OpenML data id 31 (`credit-g`, version 1, status active, uploaded 2014-04-06), ARFF file id 31, OpenML MD5 `9a475053fed0c26ee95cd4525e50074c` (checked by `fetch_openml` on download) |
| Licence | CC BY 4.0 (stated on the UCI dataset page; OpenML lists "Public"). Attribution: Hofmann, H. (1994), Statlog (German Credit Data), UCI ML Repository |
| Redistribution | Allowed under CC BY 4.0 with attribution, but **this repository does not redistribute it**: the CSV lives in `data/benchmark/` (gitignored) and each user downloads it |
| Downloaded | 2026-12-22, with scikit-learn 1.10.0 `fetch_openml(data_id=31, parser="pandas")`, saved as CSV without the index |
| Fingerprint | SHA-256 of `data/benchmark/credit_g.csv` = `38b6dbf6fb4b0311a3ffc005730f42623128591fb36473ab3c22d270c0467632` (the copy `benchmark plan` writes is byte-identical) |
| Shape | 1000 rows × 21 columns (20 features + target); no missing values; no exact duplicate rows |
| Target | `class`; positive label `bad` (bad credit risk) = 300 rows (30.0%); `good` = 700 |
| Feature types | 7 integer: `duration`, `credit_amount`, `installment_commitment`, `residence_since`, `age`, `existing_credits`, `num_dependents`. 13 categorical (2–10 levels): `checking_status`, `credit_history`, `purpose`, `savings_status`, `employment`, `personal_status`, `other_parties`, `property_magnitude`, `other_payment_plans`, `housing`, `job`, `own_telephone`, `foreign_worker` |
| Task spec | independent rows (one per application, an assumption the source does not let us check), not time-ordered, prediction time "when the credit application is assessed", no columns declared unavailable at prediction time |
| Eligibility check | `validate_task` status `ok`, no issues (run before the protocol freeze; no training, profiling or leakage scan) |
| Sensitive attributes | `personal_status` mixes sex and marital status; `age`; `foreign_worker`. They are kept as ordinary features because the benchmark compares search strategies, not models for deployment. No fairness analysis is made, and none of the results says anything about fair lending |
| Known limitations | small (200-row holdout, so macro F1 has a wide interval); 1994 data, re-coded once already (the "corrected" UCI version is not used); the original task's 5:1 cost matrix is ignored (the objective is macro F1); the target labels reflect past lending decisions and can encode historical bias |

How to download `credit_g` (one time, needs internet and no account; already done on the
development machine):

```bash
mkdir -p data/benchmark
uv run python -c "from sklearn.datasets import fetch_openml; d=fetch_openml(data_id=31, as_frame=True, parser='pandas'); d.frame.to_csv('data/benchmark/credit_g.csv', index=False)"
sha256sum data/benchmark/credit_g.csv   # expect 38b6dbf6fb4b0311a3ffc005730f42623128591fb36473ab3c22d270c0467632
```

Expected: `data/benchmark/credit_g.csv` with 1000 rows and 21 columns (the target is
`class`, with values `good`/`bad`). `data/` is gitignored.
