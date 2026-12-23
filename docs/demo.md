# Demo and interview material

All numbers here come from the final benchmark `final-p6-v2`
([benchmark-results.md](benchmark-results.md)) or from recorded runs. Nothing is estimated.
The demo sequence below was rehearsed end to end on 2026-12-23 in a scratch runs folder.

## 90-second demo (scripted mode; offline; about 20 s of compute)

Preparation (not shown):
1. Run `uv sync --frozen`.
2. Write `new_rows.csv`: a few fixture rows without the target column.

| Time | Show | Say |
|---|---|---|
| 0–10 s | `uv run experimentlab doctor --no-ollama` | "Everything runs locally: Python, SQLite, scikit-learn. There are no paid APIs, and local mode uses Ollama on loopback only." |
| 10–25 s | `uv run experimentlab fixture --variant leaky`, then `uv run experimentlab run start --data data/fixtures/synthetic_churn_leaky_seed42.csv --task data/fixtures/synthetic_churn_leaky_seed42.task.json --run-id demo` | "The auditor found that `account_closed_flag` alone reaches CV macro F1 0.959 and looks post-outcome. It paused to ask *me*. The app never drops a column on correlation alone." |
| 25–40 s | `run questions demo`, `run answer demo H01 --choice F01=exclude`, `run resume demo` | "My answer is saved as task spec v2, without touching my input file, and the run continues from its checkpoint." |
| 40–55 s | `run trace demo --agent reviewer` | "Every proposal cites evidence IDs that the engine checked. Here the reviewer approves a controlled comparison, identical except for class weighting. It recommends stopping because T03 beat the baseline in 3 of 3 folds." |
| 55–70 s | `run finalize demo --confirm`, then run it again | "Selection uses CV only and is locked first. The holdout is scored once, and the second call returns the stored result: one evaluation, not two." |
| 70–90 s | `predict --run-id demo --input new_rows.csv --output p.csv`, then [benchmark-results.md](benchmark-results.md) | "The exported pipeline scores new rows and ignores the excluded columns. I also benchmarked four strategies over 48 runs under equal budgets. Scripted agents tied random search. The local 7B LLM agents completed only 0 and 3 of 12 runs, because the engine refused their invalid decisions." |

For a visual version, use `uv run experimentlab ui`: show the Live agent workspace, then
Final results.

For an example where review feedback *changes* a proposal, use the breast-cancer run from
Phase 3. The reviewer cited a fold SD of 0.050 and asked for a simpler forest, and the
designer's next proposal was depth 4 with `revision_of=P02`. The benchmark's live LLM trace
in [benchmark-results.md](benchmark-results.md) shows evidence changing the designer's
model family.

## Short description (portfolio page)

ExperimentLab is a local multi-agent system for tabular binary classification. Four roles
choose actions from engine-generated menus:
- a supervisor;
- a data auditor;
- an experiment designer;
- an independent reviewer.

The roles run on deterministic rules or on one local Ollama model with JSON-schema outputs.
A small state machine validates every decision and owns all numerical work: stratified
splits, per-fold scikit-learn pipelines, budgets and a sealed holdout scored once. Runs are
persisted in SQLite and resume without retraining. Finalization exports a hash-manifested
pipeline.

A fingerprinted 48-run benchmark compared the team with random search, scripted rules and a
single LLM agent. It found that reliability, not search quality, limited the local LLM
agents.

## Resume bullets (measured evidence only)

- Built a local multi-agent ML experimentation system in Python (scikit-learn, SQLite,
  Pydantic, Ollama, Streamlit). It has four role-separated agents, a deterministic validation
  engine and crash-safe resume, with 426 automated tests. Across a 48-run benchmark the
  engine refused all 116 invalid LLM decision attempts (duplicate, out-of-bounds or
  uncited), and the integrity checks found 0 holdout accesses before selection lock.
- Designed and ran a preregistered 48-run benchmark (4 datasets × 3 seeds × 4 strategies)
  with locked selections, single-use holdouts and automated integrity checks. It showed
  scripted agents matching random search (8 of 12 paired ties) and a local 7B LLM team
  completing 3/12 runs at about 44× the runtime, and I reported the negative results openly.

Each figure traces to a record:

| Figure | Source |
|---|---|
| 426 tests | `uv run pytest -q` |
| 116 refused attempts | `rejected_attempts`, C 82 + D 34, in [raw_results.csv](benchmark/raw_results.csv) |
| 0 holdout accesses before lock | the `holdout_sealed_during_development` and `holdout_once` checks of `benchmark verify` |
| 8 of 12 ties | B − A in [paired_summary.csv](benchmark/paired_summary.csv) |
| 3/12 and 44× | the main table (211 s vs 4.8 s mean runtime) |

## Interview questions and answers

1. **Your LLM agents failed most runs. Is the system broken?**
   - No, and the benchmark shows why. Each of the 21 failed LLM runs had refused decisions
     before it failed:
     - the single agent re-proposed experiments it had already run;
     - the team's designer broke a stated parameter bound (`alpha=0.0001` < 0.001);
     - its reviewer approved without citing the proposal.
   - No invalid decision reached training or scoring. The same engine completed 24 of 24
     runs with scripted policies.
   - The finding is that this 7B model is unreliable as a decision-maker here. I reported
     that instead of tuning prompts on the benchmark tasks.
2. **How do you prevent test-set leakage in a system that iterates?**
   - The holdout is sealed in a vault object, and agents never see it.
   - Selection uses development CV only (`selection-v1`). The vault refuses to score
     without a matching selection lock.
   - In the benchmark, all 48 selections were hashed into a manifest before the first
     holdout was scored.
   - `benchmark verify` checks from the records that no holdout event predates the manifest
     and that each run was scored exactly once.
3. **Did multi-agent coordination help?**
   - Not convincingly. The scripted team tied random search: 2 wins, 8 ties, 2 losses, and
     identical selections on two of four tasks.
   - The LLM team beat random search in 2 of the 3 pairs where it finished, both on the
     nonlinear task. Nine pairs are missing, so that is survivorship, not evidence.
   - Splitting the work did make the LLM more reliable than a single agent: 89% vs 57%
     first-attempt-valid decisions, 3/12 vs 0/12 completions, and 12% fewer tokens.
4. **How do you compare strategies fairly?**
   - Every strategy in a (task, seed) block shares the same holdout rows and folds.
   - The search space, baselines, budgets and selection rule are the same. Both LLM
     strategies get the same 30-decision cap, shared across roles for the team.
   - Each run gets its own process, LLM runs get a warm model, and the run order is
     counterbalanced.
   - The protocol, prompts, code and data hashes were fingerprinted before the first run.
   - Paired differences use only complete pairs, with the excluded pairs disclosed.
     Fallback selections from failed runs are reported in a separate, labelled view.
5. **What happens if the machine dies mid-run?** This happened during the benchmark: the
   laptop shut down while one LLM cell was waiting on a model call.
   - The engine recorded the failed call and paused the run. It never falls back to
     scripted decisions.
   - Each trial is reserved in SQLite before it runs, so on resume completed trials are
     found by their key and never retrained.
   - The next morning, `benchmark resume` finished the 38 remaining cells and the 2
     interrupted ones, and the integrity checks still passed 8 of 8.

## Trade-offs

1. **Safety vs model freedom.** Menus and schemas make a 7B model safe to use, but they do
   not make it competent. The engine turned every bad decision into a refusal: results
   stayed trustworthy, and failures became frequent. The fix is to make the menus match
   the validator, not to loosen the validator.
2. **Coordination overhead vs checks.** The four-role team needs about 3 decisions per
   experiment, against 1 for a single agent. Here the overhead was affordable: 5 to 21
   decisions were left at every stop. But the LLM reviewer never asked for a revision, so
   its checks did not pay for themselves in this benchmark.
3. **Reproducibility vs realism.** Opaque column IDs and aggregate statistics protect data
   and make runs reproducible, but they withhold domain meaning from the model. That may be
   one reason it struggled on the real `credit_g` task; this was not tested.
4. **Reporting vs a headline.** The fallback-inclusive view makes the single LLM agent look
   competitive (0.857), but those selections come from the engine's rule after the agent
   failed. Reporting them separately costs a nicer headline and keeps the claim honest.
