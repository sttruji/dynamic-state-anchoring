# ASDiv confirmation: results

The training-free depth repair, scored on a set no earlier run touched. The plan is frozen in `PLAN.md` and pinned by
`PLAN.sha256`; it was written before any model was scored on ASDiv. The code is `scripts/latent_gate/confirm_report.py`
and `notebooks/DSA_Latent_Gate_Confirm_Colab.ipynb`.

## The run (commit `1c4aa77`): the repair and re-anchoring are confirmed

- **Session:** Colab, Tesla T4, 1 December 2026, in two sessions. SIM-CoT-1B stopped at 1,632 of 2,031 questions and
  resumed from Drive.
- **Code:** commit `1c4aa77`, pinned in `commit.txt`. The notebook's C1 cell was edited by hand to the fix later committed
  as `b42d5e6`: the test command runs by path, because Colab's own `tests` package hid the repo's. The two commits have
  identical `scripts/`, `dsa/` and `tests/`.
- **Checks:**
  - **C3:** every evaluation file matched the lock.
  - **C1:** the tests passed.
  - **C2:** on all four models, 64 of 64 predictions matched the A100 held-out records at every policy and depth.
- **Time:** about 90 seconds per GPT-2 model and about 66 minutes per 1B model.
- **Files:**
  - `report.txt` and `verdict.json` are the verdict. Both were reproduced locally from the records, identical apart from
    the folder path.
  - `<model>/asdiv.jsonl` holds the records, with `run.json` for each model's settings.
  - `checks/` holds the C2 rescoring.

| Correct of 2,031 | `plain`@6 | `plain`@24 | `dedup_soft`@24 | `dedup_anchor`@24 | Primary rule |
|---|---:|---:|---:|---:|---|
| SIM-CoT GPT-2 | 995 | 917 | **1020** | – | D2 holds |
| CODI GPT-2 | 1007 | 956 | 1000 | – | D2 holds |
| CODI-1B | 1406 | 1380 | 1384 | **1406** | R1 holds |
| SIM-CoT-1B | 1396 | 1347 | 1362 | **1383** | R1 holds |

**The rules:**
- **D1 holds on every model.** 24 steps cost 3.8, 2.5, 1.3 and 2.4 points against 6, each at p < 0.01.
- **Every primary rule holds.**
  - **D2 on GPT-2:** soft dedup at 24 steps is +1.2 points against 6 steps on SIM-CoT, with interval [+0.5, +1.9], and
    −0.3 on CODI, with [−1.3, +0.6].
  - **R1 at 1B:** `dedup_anchor` at 24 steps is +0.0 against 6 steps on CODI-1B, with [−0.4, +0.4], and −0.6 on
    SIM-CoT-1B, with [−1.2, −0.0].
- **D2 fails at 1B, as on the held-out pool.** Soft dedup alone stays 1.1 and 1.7 points below 6 steps.
- **R2,** `anchor` alone, holds on both 1B models.
- **D3,** `keep_first`, holds on both GPT-2 models and on SIM-CoT-1B, and fails on CODI-1B.
- **G** passes on SIM-CoT GPT-2 only: soft dedup at 12 and 24 steps beats 6 steps, p = 0.0006 and 0.0008. It fails on
  the other three models.
- **G-S passes.** SIM-CoT GPT-2's SVAMP gain from soft dedup at 24 steps replicates: 1020 against 995, +39/−14,
  p = 0.0008.
- **The sensitivity subset,** without the 117 problems related to SVAMP, agrees on D1 and every primary rule.

**What the paper may claim, under the plan:**
- **The repair is confirmed on an untouched set,** and re-anchoring is confirmed at 1B, with both 1B models drifting.
- **SIM-CoT GPT-2's gain from soft dedup at 24 steps is a finding for that model.** It is +1.2 points on ASDiv and +1.4
  on SVAMP. On the held-out primary pool it was +0.1 (801 against 799), so the gain shows on the easier,
  one-to-two-operation sets and not on GSM8K-style problems.
- **"No policy at any depth beats stopping at 6 steps" is not confirmed** as a general statement. It still holds on the
  other three models.

## Against the predictions

| Prediction (PLAN.md) | Outcome |
|---|---|
| Both 1B models drift; D2 fails there and R1 holds | Yes |
| Most of the 1B loss is position | CODI-1B: yes, position −1.4 and content +0.1. **SIM-CoT-1B: no**, position −0.7 and content −1.7 |
| SIM-CoT GPT-2 drifts and D2 holds, with no position cost | Yes, position −0.0 |
| CODI GPT-2 may not drift, as on SVAMP | **It drifts**, −2.5 points, p < 0.001 |

The position split is descriptive. On the held-out pool, position was about two thirds of SIM-CoT-1B's loss. On ASDiv
it is under a third, yet re-anchoring still recovers the loss. This suggests that removing the position cost also
helps the model use the duplicated content.

## How far this goes

- **ASDiv is easy.** Most of its problems need one or two operations, so the drift is smaller than on GSM8K, and so is
  every gap here.
- **The only gain is small and model-specific:** +1.2 points, on one model, and absent on the harder held-out pool.
- **The style overlap with SVAMP** is bounded by the sensitivity subset, which agrees.
- **Nothing here is about 3B,** about training, or about why SIM-CoT GPT-2 alone gains.
