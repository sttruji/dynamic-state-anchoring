# Confirmation on an untouched set: does the depth repair hold on ASDiv?

**Written 23 November 2026, and frozen before any model is scored on ASDiv.** Its sha256 is in `PLAN.sha256` beside it.
Later changes are amendments made before the affected run, recorded with the previous hash. The notebook refuses to start
without a matching `PLAN.sha256`.

**Purpose.** The held-out study ([plan](../heldout_scale/PLAN.md), [results](../../../docs/LATENT_GATE_HELDOUT_RESULTS.md))
found that soft dedup holds the 6-step score at 24 steps on both GPT-2 models, and that at 1B it needs re-anchoring
(`dedup_anchor`, Amendment 1's B3). The paper's Limitations section names the weakness: re-anchoring "was designed after
the main held-out runs had revealed the position cost on the same held-out sets… it is not a clean confirmation, which
needs a set not yet used." GSM-Hard is also derived from GSM8K test, so the primary pool is not three independent sets.
This study scores the same four checkpoints, with the same policies, on a set no part of the project has touched.

## Models

The held-out study's four checkpoints, at the same pinned revisions and through the same loaders:

| Scale | Model | Primary rule |
|---|---|---|
| GPT-2 (124M) | SIM-CoT GPT-2 `internlm/SIM_COT-GPT2-CODI` | D2 |
| GPT-2 (124M) | CODI GPT-2 `zen-E/CODI-gpt2` | D2 |
| LLaMA-3.2 1B | CODI `zen-E/CODI-llama3.2-1b-Instruct` | R1 |
| LLaMA-3.2 1B | SIM-CoT `internlm/SIM_COT-LLaMA3-CODI-1B` | R1 |

All four were trained with 6 latent steps. No training runs in this study. 3B is out of scope.

## Data: `asdiv` (2,031 problems)

- **Source.** ASDiv v1.0 (Miao et al., 2020), `dataset/ASDiv.xml` at commit `883f90a` of
  `chaochun/nlu-asdiv-dataset`, pinned by sha256 in `dsa/bench/data.py`. Its 2,305 problems are grade-school word
  problems collected from the web, independent of GSM8K. The question is Body + " " + Question.
- **Never used here.** No model in this project had been scored on ASDiv before this plan. While the plan was built, one
  pipeline smoke test ran the evaluator on the first 8 problems with CODI GPT-2 on CPU (`plain` at 6 and 24,
  `dedup_soft` at 24). It checked only that the set loads and scores. Its records are not kept or reused, and 8 problems
  carry no information for the rules below.
- **Which problems are kept** (`scripts/latent_gate/confirm_overlap.py`, output committed as
  `provenance/asdiv_overlap.json`, run once before this plan was frozen):
  - the gold answer is one number, optionally followed by a unit in parentheses (146 dropped: ratios, times, names,
    fractions and multi-part answers);
  - no question the project has trained or evaluated on is the same after normalization (60 dropped, all MultiArith), a
    near-copy at token Jaccard ≥ 0.8 (43 dropped: MultiArith, SVAMP, GSM8K-Aug and GSM-Hard), or a variant at Jaccard ≥ 0.5
    with the same numbers (24 dropped, nearly all GSM8K-Aug training problems);
  - the sources screened are SVAMP and MultiArith (train and test), GSM-Hard, and GSM8K-Aug train (385,620), valid and
    test;
  - 1 within-ASDiv duplicate is dropped.
- **The file** is `eval/asdiv.jsonl`, 2,031 rows, locked in `provenance/bench_data_lock.json` (sha256 `788bc73e…`). Its
  normalized-question overlap with the GSM8K-Aug training corpus is 0.
- **Profile.** Mostly one or two operations (subtraction 430, addition 330, multiplication 219, division 209), with some
  GCD, LCM, geometry and algebra problems; 61 gold answers are not integers. It is easier than GSM8K and close in style
  to SVAMP, which was built from ASDiv-A.
- **Sensitivity subset.** 117 kept problems have a SVAMP question at Jaccard 0.5–0.8 with different numbers (listed in
  `asdiv_overlap.json` as `svamp_related_kept`). Every rule is rerun without them and reported beside the full set. The
  full set decides.

## Policies

Every policy is greedy at FP32, with a budget of 6 latent entries where one applies, defined as in
`scripts/latent_gate/batched.py` at the commit the notebook pins. Batches are the held-out study's: 64 for GPT-2, 32 for
LLaMA.

| Policy | Depths | Models |
|---|---|---|
| `plain` | 6, 12, 24 | all |
| `keep_first` | 12, 24 | all |
| `dedup_soft` | 12, 24 | all |
| `shift` | 6 (answer at its 24-step positions) | all |
| `anchor` | 12, 24 | LLaMA |
| `dedup_anchor` | 12, 24 | LLaMA |

`logn`, the discovery-only policies and attention shares are not run.

## Checks that must pass before any ASDiv scoring

- **C1. Tests.** `tests/test_latent_gate_confirm.py` and `tests/test_latent_gate_batched.py` pass at the pinned commit.
- **C2. The GPU.** The held-out study ran on an A100; this one may run on another GPU. For each model, the first 64
  `gsm8k_test` questions are rescored with the policies above at depths 6, 12 and 24, and compared with the committed
  held-out records (`results/latent_gate/heldout_scale/<model>/` and, for `anchor` and `dedup_anchor`,
  `<model>-anchor/`) by `scripts/latent_gate/check_batched.py`. Every shared policy and depth must agree on at least 95%
  of predictions (61 of 64), otherwise the notebook stops for that model. These 64 questions were already scored, so
  nothing new is seen. While the plan was built, this check ran for CODI GPT-2 on a laptop CPU: all 64 predictions
  agreed with the A100 records at every policy and depth.
- **C3. The data.** `scripts/setup_data.py --eval-only` rebuilds `eval/asdiv.jsonl` and checks it against the lock.

## Hypotheses and decision rules

These are tested for each model on the full ASDiv set, with exact two-sided paired sign tests and 95% paired Wald
intervals on accuracy differences, as in the held-out study. The noninferiority margin is 2 accuracy points.
`scripts/latent_gate/confirm_report.py` applies them.

- **D1, the drift.** `plain`@24 is below `plain`@6, at p < 0.05.
- **Primary, per model.** A repair holds if it beats `plain`@24 at p < 0.05 and the lower bound of its 95% interval
  against `plain`@6 is above −2 points.
  - **D2** for both GPT-2 models: `dedup_soft`@24.
  - **R1** for both 1B models: `dedup_anchor`@24.
- **Secondary, reported, not decisive.**
  - **D3:** the same rule for `keep_first`@24, on every model.
  - **D2 at 1B** (expected to fail, as on the held-out pool) and **R2**, `anchor`@24, on the 1B models.
- **G, a gain from depth.** Any repaired policy at 12 or 24 (`dedup_soft`, and `dedup_anchor` at 1B) beats `plain`@6, at
  p < 0.05 divided by the number of such tests for that model (Bonferroni: 2 on GPT-2, 4 at 1B).
- **G-S, the one prior exception.** On SVAMP, SIM-CoT GPT-2's `dedup_soft`@24 beat `plain`@6 (415 against 401,
  p = 0.016), which the paper reports but does not count as a claim. Here it is a single preregistered test: on
  SIM-CoT GPT-2, `dedup_soft`@24 beats `plain`@6 at p < 0.05. It passes only if the difference is positive.
- **The position split, descriptive.** Position is `shift`@6 − `plain`@6, and content is `plain`@24 − `shift`@6.

**Predictions, from the held-out study and SVAMP, stated for transparency.** Both 1B models drift, D2 fails there and
R1 holds, and most of their loss is position. SIM-CoT GPT-2 drifts and D2 holds, with no position cost. CODI GPT-2 may
not drift: on SVAMP it did not (−0.2 points, p = 0.89).

## What the paper may claim

- **The repair is confirmed on an untouched set** if at least one 1B model shows D1, and every model that shows D1
  passes its primary rule.
- **Re-anchoring is confirmed at 1B** if at least one 1B model shows D1, and R1 holds on every 1B model that does.
- **A model without D1** is reported as showing no drift on ASDiv; its repair is not tested there. It is not counted as a
  failure, as in the held-out plan.
- **A model with D1 whose primary rule fails** is reported as a failed replication, with its numbers, beside the
  held-out results it qualifies.
- **G.** If it fails on every model, "no policy at any depth beats stopping at 6 steps" is confirmed on new data. If it
  passes on a model, that gain is reported as found on ASDiv and needing its own confirmation.
- **G-S.** If it passes, SIM-CoT GPT-2's gain from soft dedup at 24 steps is confirmed on a second set, and the paper may
  state it as a finding for that model only. If it fails, the SVAMP result stays a single unreplicated observation.
- **The sensitivity subset** is reported beside the full set. If it disagrees on D1 or a primary rule, the paper says so.

## Order, cost and partial runs

- **Order.** C3, then each model in turn: C2, then ASDiv. GPT-2 models first (SIM-CoT, CODI), then CODI-1B, then
  SIM-CoT-1B. Results are written to Drive question by question, so a disconnect resumes where it stopped.
- **Cost.** About 2,031 questions × 12 readouts per 1B model. From the held-out runs' timings, roughly 1 hour per 1B
  model and 10–15 minutes per GPT-2 model on an A100; expect about 2× that on an L4 and 4–5× on a T4.
- **A partial run.** If the GPU budget runs out, the report covers the models that finished, and the first two claims
  need at least one finished 1B model. Models are never scored in part: a model's ASDiv rows are reported only when all
  2,031 are present.

## Not in this plan

- **GSM-Plus.** It perturbs the GSM8K test questions that shaped re-anchoring, so it is not independent of them.
- **MAWPS.** It overlaps MultiArith, 97% of its problems take one operation, and 20% of its answers are not integers.
- **3B, LOTUS, training, sampling,** and any policy or depth not listed above.

## Known limits

- **ASDiv is easier than GSM8K.** Most problems need one or two operations, so the drift may be smaller than on the
  held-out pool, and D1 may fail on some models, as it did for CODI GPT-2 on SVAMP.
- **Style overlap with SVAMP.** SVAMP was built from ASDiv-A. The screen removes near-copies, and the sensitivity subset
  removes looser relatives, but the two sets share a style.
- **A different GPU** can flip borderline greedy decisions. Every comparison here is within one run of one model, so this
  adds noise but no bias; C2 bounds it.
- **The noninferiority margin** is the held-out study's, unchanged.
