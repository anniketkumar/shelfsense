# Off-policy estimators in a made-up world

Can we tell how good a new policy is from the old policy's logs alone, and which estimator
gets closest? (issue #30)

- Code: `src/shelfsense/ope/estimators.py` (IPS, SNIPS, DM, DR), `src/shelfsense/ope/ci.py`
  (bootstrap intervals), `src/shelfsense/ope/synthetic.py`, `configs/ope.yaml`
  (`synthetic:`), `make ope-synthetic`
- Every number below: [`ope_synthetic.json`](ope_synthetic.json)
- Run: laptop CPU, about 45 seconds (most of it the bootstrap intervals). No ShelfSense data.

Words marked **(guess)** are explanations the numbers suggest but do not prove.

## 1. Short answer

**Yes, and Doubly Robust (DR) gets closest when its reward model is decent.** With the decent
model, DR's typical error is 0.023 clicks per round, against 0.025 for SNIPS, 0.049 for IPS
and 0.057 for the Direct Method (DM). DR is closest in all 3 seeds, but its lead over SNIPS is
small (about 7 %).

With a **poor** reward model DM is useless (off by 0.25) and DR drops to second place behind
SNIPS, while still being nearly unbiased. The 95 % intervals of IPS, SNIPS and DR hold the true
value 92 to 94 % of the time; DM's never do.

These are **made-up worlds**, so they only show that the code does what the textbook says.
Real logged data comes in #31 (Open Bandit Dataset, checked against the `obp` library).

## 2. The setup

- **World:** 10 items, each round a random context (5 numbers). The true click chance of an
  item is an S-curve (sigmoid) of how well it matches the context, plus an item bias; the average
  item is clicked about 28 % of the time.
- **Logging policy** (the old one that made the log): mostly follows a signal unrelated to
  clicks, partly the true one. True value: **0.426 ± 0.017** clicks per round.
- **Target policy** (the new one we want to judge): follows the true click chance, greedily.
  True value: **0.734 ± 0.017**, computed on 200,000 fresh contexts.
- **Per seed:** one world, 200 independent logs of 2,000 rounds each; every estimator runs on
  every log. **Bias** = average estimate - truth; **spread** = standard deviation of the
  estimates across logs; **RMSE** = how far off one log's estimate is, typically (both combined).
- **Reward models** for DM and DR, fitted on each log:
  - *decent* (`per_action`): one straight-line model per item. The truth is an S-curve, so
    it is close but not exact.
  - *poor* (`additive`): one model for all items; every item moves the same way with the
    context, so it cannot tell who likes what.
- **Intervals:** for the first 50 logs per seed, a 95 % percentile bootstrap interval
  (200 resamples), and whether it contains the truth ("coverage", should be about 0.95).
- **Seeds 0, 1, 2.** Same logs for both reward models; IPS and SNIPS do not use the model, so
  their rows are identical in both tables.

## 3. Results

Mean ± standard deviation over the 3 seeds. Values are clicks per round (truth ≈ 0.73).

**Decent reward model**

| Estimator | Bias | Spread | RMSE | 95 % CI coverage |
|---|---|---|---|---|
| IPS | +0.001 ± 0.002 | 0.049 ± 0.008 | 0.049 ± 0.008 | 0.94 ± 0.00 |
| SNIPS | -0.001 ± 0.001 | 0.025 ± 0.002 | 0.025 ± 0.002 | 0.93 ± 0.03 |
| DM | -0.055 ± 0.007 | 0.014 ± 0.001 | 0.057 ± 0.007 | 0.00 ± 0.00 |
| **DR** | -0.003 ± 0.002 | 0.023 ± 0.002 | **0.023 ± 0.002** | 0.93 ± 0.01 |

**Poor reward model**

| Estimator | Bias | Spread | RMSE | 95 % CI coverage |
|---|---|---|---|---|
| IPS | +0.001 ± 0.002 | 0.049 ± 0.008 | 0.049 ± 0.008 | 0.94 ± 0.00 |
| **SNIPS** | -0.001 ± 0.001 | 0.025 ± 0.002 | **0.025 ± 0.002** | 0.93 ± 0.03 |
| DM | -0.245 ± 0.024 | 0.014 ± 0.000 | 0.245 ± 0.024 | 0.00 ± 0.00 |
| DR | -0.002 ± 0.002 | 0.030 ± 0.003 | 0.030 ± 0.003 | 0.92 ± 0.02 |

Per seed, RMSE with the decent model (DR lowest every time):

| Seed | IPS | SNIPS | DM | DR |
|---|---|---|---|---|
| 0 | 0.058 | 0.025 | 0.065 | **0.023** |
| 1 | 0.049 | 0.027 | 0.059 | **0.025** |
| 2 | 0.039 | 0.023 | 0.048 | **0.021** |

## 4. What it means

1. **IPS is right on average but jumpy.** Its bias is about 0, but one log's estimate is
   typically 0.05 off: the target likes items the logging policy rarely showed, so a few
   clicks get large weights (in seed 0, the largest weight over 100,000 contexts is about 5,900).
2. **SNIPS halves that jumpiness** by dividing by the weights' own total, at the cost of a tiny
   bias (-0.001, too small to matter here).
3. **DM is steady but wrong.** Its spread is the smallest of all, yet it is off by 0.055 with
   the decent model and 0.245 with the poor one, and more data would not fix it. Its intervals
   are narrow around the wrong number, so they never contain the truth: a narrow interval is
   not the same as a correct one.
4. **DR takes the best of both.** With the decent model it is about as unbiased as IPS and a
   little steadier than SNIPS. With the poor model it is still nearly unbiased (-0.002): the
   IPS correction cancels the model's error, which is the "doubly robust" promise. It loses to
   SNIPS there because the correction has more to fix, so it moves more.
5. **DR's small negative bias with the decent model** (-0.003) probably comes from fitting the
   reward model on the same log it is then corrected with **(guess)**. Fitting the model on one
   half of the log and correcting on the other ("cross-fitting") should remove it; not tried.
6. **The intervals are honest for IPS, SNIPS and DR** (92 to 94 % against the 95 % target; with
   50 logs per seed, ±3 points is within normal luck).

The unit tests check the two halves of "doubly robust" separately
(`tests/ope/test_estimators.py`): with correct propensities and a model that says 0.5 for
everything, DR stays on target while DM is far off; with a correct model and wrong propensities,
DR stays on target while IPS is far off.

## 5. What this does not show

- Real logs: #31 runs the same estimators on the Open Bandit Dataset and compares them with
  `obp`.
- Slates: each round here shows one item. The ShelfSense bandit fills several slots; how the
  slot propensities in the impression log are turned into one estimate is decided in #32.
- Weight clipping (`clip=`) is implemented but switched off in this run.
