# Limitations

What ExperimentLab does not do, what has not been verified, and where its evidence is weak.

## Scope

- Only independent-row **binary** classification of tabular CSVs with numeric and
  categorical features. Time series, grouped rows, regression, multiclass and multilabel
  tasks are refused, with guidance.
- Two model families (logistic regression, random forest) and fixed preprocessing. A small
  search space makes random search a strong baseline.
- Limits on file size, rows, columns and cardinality (see `docs/design.md` §10). The app is
  built for small, laptop-sized data.

## Agents and the local model

- **Scripted mode** uses deterministic rules (`scripted-v1`). It is never an LLM
  evaluation and is labelled that way everywhere.
- **Local mode** was validated with one model, `qwen2.5:7b` (Q4_K_M); Ollama reported
  3.4 of 5.4 GB of the loaded model in GPU memory (partial offload) on this laptop. Smaller models
  were not usable for the multi-role schema in Phase 4. Results may not transfer to other
  models, quantizations or prompts.
- **Inference is slow.** In the final benchmark the median was 11.4 s (four roles) and 18.3 s
  (single agent) per decision. An LLM run averaged 211–227 s, against 4–5 s for random search
  and scripted rules. About 98% of an LLM run's wall time is model inference.
- **qwen2.5:7b is an unreliable structured decision-maker in this setting, and this decided
  the benchmark.** The single LLM agent completed **0 of 12** runs. Every run hit the
  invalid-decision limit after the agent re-proposed experiments it had already run. The
  four-role team completed **3 of 12**:
  - in 4 failed runs, the designer repeated proposals or broke a parameter bound;
  - in 3, the reviewer approved without citing the trial or proposal;
  - in 1, the run hit the invalid-decision limit;
  - in 1, inference failed during a machine shutdown.

  Earlier, in the final validation pilot, both LLM strategies failed after 3 candidates: the single agent re-proposed
  an experiment it had just run five times, and the multi-agent designer proposed
  `alpha=0.0001` three times although the JSON schema, the prompt and the repair message all
  state the minimum 0.001 (Ollama's structured output does not enforce numeric bounds). The
  engine refused every such decision, so the failures are safe and recorded, but they end
  runs. Earlier pilots showed reviewers citing an event instead of a trial ID and hypotheses
  that were too short.
- **The LLM reviewer never challenged a proposal.** It approved all 33 proposals it validly
  reviewed, requested no revisions, and caused 4 of D's 13 failure hand-backs. The scripted
  reviewer requested 6 revisions in 40 reviews.
- A four-role team gives a small model more places to fail: each experiment needs about three
  valid decisions from three roles, and a supervisor may end the run with
  `unrecoverable_failure` after a single hand-back (an allowed action, not overridden).
- The model sees only opaque column IDs and aggregate statistics. That protects the data,
  but it also limits how much domain reasoning the model can do.
- Agents choose from engine-generated action menus. They cannot invent tools, code or file
  paths. That is safe by design, and it is also why their choices are bounded.
- Ollama 0.13.5 does not support `OLLAMA_NO_CLOUD`. The app enforces loopback-only URLs and
  refuses cloud model tags, but it cannot verify the Ollama server's own isolation.

## Evaluation

- Holdout macro F1 is a single number per run, on a 20% split of small data. Its
  uncertainty is large. Comparisons of two models use the **paired** bootstrap of the
  difference (holdout-row sampling only), never two separate per-model intervals.
- The Phase 6 benchmark covers 4 tasks × 3 seeds × 4 strategies (48 runs). Seeds within a
  task are not independent replicates. No significance test is applied, and no general claim
  that one strategy is better is made. Results are associations on four exploratory tasks.
- Three of the four final tasks are synthetic. The real one, `credit_g` (1000 rows), gives a
  200-row holdout, so its macro F1 has a wide interval. It contains sensitive attributes and
  historical lending labels; it is used only to compare search strategies, and nothing
  trained on it is fit for credit decisions.
- The predictive comparison uses completed runs only. When an LLM strategy fails often, its
  predictive numbers describe only the runs that survived. In the final benchmark this
  leaves **0 pairs** for the single agent and **3 of 12** for the team, all on two tasks.
  Read the completion rates and the fallback-inclusive table alongside.
- Two benchmark cells were interrupted when the laptop shut down, and both resumed from
  their checkpoints. In one of them, the frozen failure rule labels the run
  `model_inference`, because its cut-off call counts as an inference failure, although the
  run failed later on duplicate proposals. The label is reported as the rule produced it.
- After finalization, three benchmark charts were re-laid out to fix clipped labels. The
  chart code is presentation-only and outside the fingerprint, and all data files were
  byte-identical before and after.
- The reviewer is never disabled in a controlled ablation, so no effect is attributed to it.
- Rejection classes in the failure tables are assigned from the engine's rejection
  messages (pattern matching), which is coarse.
- A run's wall time is measured by the benchmark parent. If the parent itself is killed
  (for example by a machine restart), that session's wall time is lost; the engine's active
  time is still recorded.
- Wall times depend on this machine (laptop, partial GPU offload) and on Ollama scheduling.

## Security model

- `model.joblib` is a pickle. Hash checks against the manifest and run database **detect
  changes**; they do not make an untrusted file safe. The app loads only bundles it
  generated itself, and you should never load one from elsewhere.
- CSV content and model output are treated as untrusted input. They are validated, and
  nothing is executed from them.
- The dashboard binds to 127.0.0.1 only, with no authentication. Do not expose it on a
  network.

## Verification status

- **Dashboard manual acceptance:** pending your own check (the checklist is in
  `docs/reviews/phase-5.md`). Automated tests and any automated browser click-through do not
  replace user acceptance testing.
- **Offline operation:** the app makes no outbound calls apart from loopback Ollama. See
  `docs/reviews/phase-6.md` for what was verified with networking actually disabled.
- **Installation** needs internet once (`uv sync`), and so does pulling the model weights
  (`ollama pull`).
