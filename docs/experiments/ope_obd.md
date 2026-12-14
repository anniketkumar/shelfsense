# Off-policy estimators against obp on the Open Bandit Dataset

Do our IPS, SNIPS, Direct Method and Doubly Robust give the same numbers as the `obp` library
on real logged data? (issue #31)

- Code: `src/shelfsense/ope/obd.py` (our side), `scripts/obp_reference/run_obp.py` (obp's
  side), `configs/ope.yaml` (`obd:`, read by both), `make obp-reference`, `make ope-obd`
- Every number below: full data in [`ope_obd.json`](ope_obd.json) (our side and the
  differences) and [`obp_reference.json`](obp_reference.json) (obp's side); obp's built-in
  sample in [`ope_obd_sample.json`](ope_obd_sample.json) and
  [`obp_reference_sample.json`](obp_reference_sample.json)
- Run: Colab CPU. Full data: obp's side 1 min 47 s, ours 10 s. Sample: 20 s and 2 min (most
  of it the bootstrap intervals)
- Data: the Open Bandit Dataset (OBD). Only numbers computed from it are in this repository,
  never the data itself (see [`docs/data_licences.md`](../data_licences.md)).

Words marked **(guess)** are explanations the numbers suggest but do not prove.

## 1. Short answer

**Yes. Every estimate matches obp to the last digits a computer stores**, on every seed, for
all four estimators and the two clipped variants: the largest relative difference is
1.8 × 10⁻¹⁵ on the full dataset (1,374,327 rows) and 3.8 × 10⁻¹⁶ on obp's 10,000-row sample,
the size of floating-point rounding (tolerance 10⁻⁹). The bootstrap 95% intervals, compared on
the sample, also agree: their ends are at most 7.4% of the interval's width apart, which is
what two different sets of random resamples give.

On the full data the estimates are also close to reality: the policy really earned
0.004953 clicks per impression, and IPS, SNIPS, DM and DR all say 0.00469 (5.2 to 5.4% low).

## 2. What is compared

| | |
|---|---|
| **Log** | OBD, `random` policy, `all` campaign: ZOZOTOWN showed 3 of 80 items uniformly at random, so every propensity is 1/80 |
| **Target policy** | Bernoulli Thompson Sampling with ZOZOTOWN's prior (obp's `BernoulliTS(is_zozotown_prior=True)`), its probabilities simulated 100,000 times per seed |
| **Reward model** (DM, DR) | Click rate of every (item, position) pair in the log; both sides compute it on their own and the two tables are compared (identical) |
| **Estimators** | IPS, SNIPS, DM, DR, plus IPS and DR with weights capped at 10 |
| **Seeds** | 0, 1, 2 (the target policy's simulation and the bootstrap) |
| **Tolerance** | Point estimates: relative difference ≤ 10⁻⁹. Interval ends: within 15% of obp's interval width |

The two sides share nothing but the CSV files and the target policy's probability table
(80 items × 3 positions, from obp). Each reads the CSV with its own code (obp: pandas; ours:
polars), and each runs its own estimator code.

**Why two environments.** obp's latest release (0.5.7, April 2023) installs only on Python
3.8 to 3.10; this project uses 3.11. So obp runs in a throwaway Python 3.10 environment
(`scripts/obp_reference/requirements.txt`), saves its numbers to JSON, and our side reads
that file. obp never becomes a dependency of ShelfSense.

**Positions.** obp's estimators take probabilities per item *and position*; ours take them
per item. Giving every row the column of its own position turns one into the other with no
loss, because that is exactly what obp does inside every estimator.

## 3. Results on obp's sample (10,000 rows, 3 seeds)

| Estimator | Our estimate (mean ± std over seeds) | Largest relative difference to obp | Largest interval-end gap (share of width) |
|---|---|---|---|
| IPS | 0.004551 ± 0.000021 | 1.9 × 10⁻¹⁶ | 7.4% |
| SNIPS | 0.004774 ± 0.000022 | 0 | 6.2% |
| DM | 0.004609 ± 0.000022 | 1.9 × 10⁻¹⁶ | 6.8% |
| DR | 0.004609 ± 0.000022 | 3.8 × 10⁻¹⁶ | 7.1% |
| IPS, clipped at 10 | 0.003587 ± 0.000020 | 1.2 × 10⁻¹⁶ | 5.6% |
| DR, clipped at 10 | 0.004609 ± 0.000022 | 1.9 × 10⁻¹⁶ | 5.1% |

The ± is how much the estimate moves between seeds, that is, between three simulations of
the target policy. It is **not** the uncertainty from the data; that is the interval below.

95% intervals, seed 0 (ours vs obp):

| Estimator | Ours | obp |
|---|---|---|
| IPS | 0.00157 to 0.00966 | 0.00162 to 0.00945 |
| SNIPS | 0.00164 to 0.01012 | 0.00169 to 0.00991 |
| DR | 0.00158 to 0.00968 | 0.00157 to 0.00955 |

## 4. Why some numbers look odd

- **DR equals DM, and clipped DR too.** Not a bug: with this reward model it must happen.
  The model is the click rate of each (item, position) pair, and the target policy's weight
  also depends only on the (item, position) pair. So within each pair, DR's correction
  (weight × (click - pair's click rate)) adds up to exactly 0, whatever the weight. obp
  gives the same equality. The made-up log in the tests (below) has a different weight and
  model for every round, so DR's correction is tested there.
- **Clipping changes IPS a lot.** The target policy puts about 25% of its weight on one
  item at one position, so that item's weight is 80 × 0.25 ≈ 19.7. Capping at 10 halves it,
  and with it a big share of IPS's clicks. Clipping trades this bias for less variance.
- **Our intervals are not identical to obp's.** Both are percentile bootstraps, but they
  draw different random resamples, and obp resamples each round's contribution with the
  rest held fixed (for SNIPS, the normalising total stays the one of the full log), while
  ours re-runs the whole estimator on every resample. Both are standard; the gap stays
  under 7.4% of the width here, so the tolerance is 15% **(guess: with room for other
  seeds; it is a choice, not a law)**.

## 5. Against the real answer

The Bernoulli TS policy really ran at ZOZOTOWN (the `bts` log), so its own click rate is
what the target policy really earned: **0.0042** on obp's sample. Our estimates (0.0046 for
DR) are 8 to 15% above it, and the intervals of IPS, SNIPS and DR (clipped or not) contain
it on every seed. DM's does not: its interval (0.00456 to 0.00469) is very narrow because the
bootstrap keeps the reward model fixed instead of refitting it on every resample, so the
model's own uncertainty is left out (obp does the same). On 10,000 rows the real click rate
itself rests on 42 clicks, so all of this only says "in the right range". The full data
(section 6) is the real test of this.

## 6. Full dataset (1,374,327 rows, 3 seeds)

Same evaluation on the whole `random` / `all` log. The intervals are not compared here
(`ci_max_rounds: 50000`): our bootstrap copies the full probability arrays for each of
1,000 resamples, which would take hours at this size **(guess, extrapolated from the
sample)**.

| Estimator | Our estimate (mean ± std over seeds) | Largest relative difference to obp | Off from the real value |
|---|---|---|---|
| IPS | 0.004694 ± 0.000002 | 1.8 × 10⁻¹⁶ | -5.2% |
| SNIPS | 0.004694 ± 0.000002 | 5.5 × 10⁻¹⁶ | -5.2% |
| DM | 0.004687 ± 0.000002 | 1.8 × 10⁻¹⁵ | -5.4% |
| DR | 0.004687 ± 0.000002 | 1.8 × 10⁻¹⁶ | -5.4% |
| IPS, clipped at 10 | 0.004204 ± 0.000004 | 2.1 × 10⁻¹⁶ | -15.1% |
| DR, clipped at 10 | 0.004687 ± 0.000002 | 9.2 × 10⁻¹⁶ | -5.4% |

- **Both readers saw the same log:** 1,374,327 rows, 80 items, 3 positions, logged click
  rate 0.003469, and identical reward-model tables (largest difference 0).
- **Real value** (click rate of the `bts` log, where the policy really ran): **0.004953**.
  The old random policy earned 0.003469, so the estimators correctly say the new policy is
  about 35% better; they put the gain a bit lower than it really was.
- **Why 5% low (guess, not tested).** Two likely reasons. First, the estimators answer "what
  would the policy have earned on the *random* log's traffic", and the `bts` log is a
  different share of visitors, whose click rate can differ by chance or by mix. Second, the
  target's probabilities are simulated from obp's published prior for the policy, which may
  not be exactly what the live policy played (for example if it kept learning while it ran).
  The 3 seeds agree to ±0.000002, so the gap is not from the simulation's randomness.
- **Clipping costs 10 points of accuracy here.** With every propensity equal (1/80) and only
  a few weights above 10, IPS's variance was never the problem on 1.4 million rows, so the
  clip only adds bias. A reminder that clipping is for small or skewed logs.
- **SNIPS ≈ IPS** on the full log: the weights average almost exactly 1 over 1.4 million
  rows, so dividing by their total changes almost nothing.

## 7. The made-up log in the tests

CI cannot install obp, so `scripts/obp_reference/make_golden.py` ran obp 0.5.7 once on a
small made-up log (200 rounds, 6 items, 3 positions; every round with its own target
probabilities, propensity and reward-model guesses) and saved inputs and answers in
`tests/ope/fixtures/obp_golden.json`. `tests/ope/test_obd.py` checks that our six numbers
equal obp's within 10⁻¹² (relative); here DR differs from DM and the clip really bites, so
every part of the formulas is covered. One difference found while making it: obp's DM
divides by each row's total probability, ours assumes it is 1. They agree whenever the
probabilities add up to 1, which `LoggedData` already checks (to 10⁻⁶).

## 8. How to rerun

```bash
make obp-reference                       # obp's side, on its built-in sample (about 20 s)
make ope-obd                             # our side + the comparison (about 2 min, intervals)
make obp-reference OBD_DIR=path/to/obd   # full data: both with OBD_DIR
make ope-obd OBD_DIR=path/to/obd
```

`make ope-obd` exits with an error, and lists every mismatch, if any number is outside the
tolerance.
