# The bandit on top of the ranker: replay and off-policy estimates

Is it worth letting a bandit change the first slots of the ranker's list? And can the
off-policy estimators tell, from logged traffic alone? (issue #32)

- Code: `src/shelfsense/bandit/replay.py`, `configs/bandit.yaml` (`replay:`),
  `make bandit-replay`
- Every number below: [`bandit_replay.json`](bandit_replay.json)
- Models: `ranker` version 2 (calibrated), `retriever` version 1. Result registered as
  `bandit-policy` version 1 (`@staging`)
- Run: Colab CPU, 8 cores: 53 minutes (building the two weeks 45 s, tuning 38 min, final
  learning 12 min, test week 2 min), peak memory 2.3 GB
- Data: H&M transactions (numbers only, never ids; see
  [`docs/data_licences.md`](../data_licences.md))

Words marked **(guess)** are explanations the numbers suggest but do not prove.

## 1. Short answer

**No lift. All three bandits do slightly worse than the ranker alone.** On the test week the
ranker's top 3 hold 44.66 purchases per 1,000 customers. LinUCB holds 43.50 ± 0.24, Linear TS
43.34 ± 0.22 and ε-greedy 43.49 ± 0.11 (mean ± std over 3 seeds). That is 1.2 to 1.3 purchases
per 1,000 fewer (about -2.6 to -3.0 %). For every policy and every seed, the 95 % interval of
the difference lies below 0.

From the logged week alone, the doubly robust (DR) estimate reaches the same direction
(-1.4 to -1.8 per 1,000), but its intervals are about 4 times wider. So on 2 of the 3 seeds it
cannot tell the bandits from the ranker. Its verdict is "no significant difference". The
estimators did their job: IPS, SNIPS and DR contained the true value in every one of the
12 cases (4 policies × 3 seeds). DM did not, because the calibrated probabilities run about
12 to 15 % high on the test week.

`bandit-policy@staging` is LinUCB (α = 0.01), the best of the three on the val week. It is
registered so serving and the simulated A/B test have a policy to load. These results say
it should not be expected to beat the ranker on purchases.

## 2. Set-up

The bandit chooses the **first 3 slots** from the ranker's **top 20**, ordered by
calibrated probability. Slots 4 to 12 stay as the ranker made them.

- **Rewards:** a shown article scores 1 if the customer really bought it that week (H&M), else
  0. The weeks only contain customers who bought something: val 72,019 customers, test 68,984.
- **Exact value (replay):** "bought or not" is known for every candidate, not only the shown
  ones. So the expected number of purchases a policy puts in the first 3 slots can be computed
  exactly. The 95 % interval comes from drawing customers again with replacement, 1,000 times.
- **What the bandit knows:** its starting guess is the calibrated ranker probability. It learns
  a correction from 66 features: a constant, the probability, and the product of the customer's
  and the article's two-tower vectors, number by number. With no feedback it ranks exactly like
  the ranker.
- **Learning:** the bandit only sees the reward of the 3 articles it showed (real bandit
  feedback), one customer at a time, in a shuffled order per seed.
- **Tuning (val week):** learn on 75 % of the customers, freeze, and measure the exact value on
  the other 25 %. The best mean over 3 seeds wins. The winner then learns on all of val, is
  frozen, and is judged on the test week, which it has never seen.
- **Logged week (for the estimators):** the ranker serves every test customer, but each slot is
  filled at random with 20 % chance. Its slates go to an impression log (#29) that passes the
  contract. From that log alone, IPS, SNIPS, DM and DR (#30) estimate each policy's value. One
  row is one shown article, and its propensity is the chance it is shown at all in the 3 slots.
  This is valid because buying an article does not depend on its slot. The bootstrap resamples
  whole customers.
- **Verdict rule:** "better" or "worse" only if the 95 % interval excludes 0 on every seed.
  Otherwise "no significant difference".

Each candidate is quite unlikely to be bought: 0.755 % on val, 0.650 % on test (purchases among
the top 20). Only 13 % of val customers and 12 % of test customers bought any of their 20
candidates.

## 3. Tuning on the val week

Held-out value (25 % of val customers), purchases in the first 3 slots per 1,000, mean ± std
over 3 seeds. Ranker only: **52.54 ± 1.08**.

| Policy | Setting | Held-out value | Lift vs ranker | Slots explored while learning |
| --- | --- | ---: | ---: | ---: |
| ε-greedy | **ε = 0 (chosen)** | 50.97 ± 0.45 | -1.57 ± 1.14 | 0 % |
| ε-greedy | ε = 0.01 | 50.76 ± 0.70 | -1.78 ± 0.94 | 0.9 % |
| ε-greedy | ε = 0.05 | 50.29 ± 1.01 | -2.25 ± 0.65 | 4.7 % |
| ε-greedy | ε = 0.1 | 49.79 ± 1.30 | -2.75 ± 0.95 | 9.5 % |
| LinUCB | α = 0.001 | 51.19 ± 0.93 | -1.35 ± 0.21 | 0.2 % |
| LinUCB | **α = 0.01 (chosen)** | **51.54 ± 1.72** | -1.00 ± 1.56 | 1.3 % |
| LinUCB | α = 0.1 | 51.10 ± 1.22 | -1.44 ± 1.20 | 11.5 % |
| LinUCB | α = 1 | 49.13 ± 0.77 | -3.41 ± 0.36 | 51.4 % |
| Linear TS | v = 0.001 | 51.08 ± 0.75 | -1.46 ± 0.55 | 0.7 % |
| Linear TS | **v = 0.01 (chosen)** | 51.33 ± 1.14 | -1.21 ± 0.32 | 6.2 % |
| Linear TS | v = 0.1 | 50.76 ± 0.88 | -1.78 ± 0.67 | 39.7 % |
| Linear TS | v = 0.5 | 46.79 ± 0.84 | -5.75 ± 0.60 | 73.8 % |

- **No setting beats the ranker on average.** Only one seed of LinUCB α = 0.01 came out
  above it (+0.78).
- **More exploration costs more:** within each policy, the value falls as the share of explored
  slots grows (ε 0 → 0.1, α 0.01 → 1, v 0.01 → 0.5). The #28 defaults (ε 0.1, α 1, v 0.5) would
  all have been clearly worse here.
- **Even ε = 0, which never explores, is worse than the ranker.** So the loss does not come
  from exploring. It comes from the **learned correction itself** (see section 6).
- LinUCB and Linear TS were chosen by small margins, well inside the seed spread. LinUCB
  (51.54) was registered over Linear TS (51.33). A different set of seeds could flip that order
  **(guess)**.

## 4. Test week: exact value (replay)

Purchases in the first 3 slots per 1,000 customers, mean ± std over 3 seeds. Lift = policy
minus ranker only, with each seed's 95 % bootstrap interval.

| Policy | Value | Lift | Lift intervals (seeds 0, 1, 2) | Slots changed vs ranker |
| --- | ---: | ---: | --- | ---: |
| ranker only | 44.66 | | | |
| ε-greedy (ε = 0) | 43.49 ± 0.11 | -1.17 ± 0.11 (-2.6 %) | [-1.88, -0.22], [-2.06, -0.41], [-2.12, -0.35] | 35 % |
| **LinUCB (α = 0.01)** | 43.50 ± 0.24 | -1.16 ± 0.24 (-2.6 %) | [-1.71, -0.03], [-2.13, -0.49], [-2.17, -0.39] | 35 % |
| Linear TS (v = 0.01) | 43.34 ± 0.22 | -1.32 ± 0.22 (-3.0 %) | [-2.37, -0.72], [-2.13, -0.48], [-1.91, -0.26] | 36 % |

The ranker-only value has no seed spread because it has no randomness. Its own interval is
43.02 to 46.39.

- **All three are significantly worse**: every interval lies below 0. The loss is small, but
  consistent.
- The bandits change about a third of the first 3 slots. So they are not just copying the
  ranker: they confidently move articles around, and those moves lose purchases on average.
- **No coverage gain either:** the first 3 slots across all test customers show 1,921 different
  articles with the ranker alone, and 1,896 to 1,902 with a bandit. The bandits move articles
  between the ranker's top 20, but do not bring in more of the catalogue.

## 5. Test week: estimates from the logged week

![Test-week value of each policy: true value and the four estimators, 95 % intervals](figures/bandit/replay.png)

Seed 0. Filled dot = exact value, hollow = estimators, bars = 95 % bootstrap intervals.

The logging policy (ranker + 20 % random slots) itself earned 42.05 ± 0.53 per 1,000. So the
exploration needed to collect the log costs about 6 % of the first-slot purchases.

Mean ± std over 3 seeds, per 1,000, and whether each seed's 95 % interval contains the true
value:

| Policy | True | IPS | SNIPS | DM | DR | Intervals containing the truth (IPS / SNIPS / DM / DR) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| ranker only | 44.66 | 45.04 ± 0.39 | 45.04 ± 0.33 | 51.16 | 45.05 ± 0.33 | 3/3, 3/3, 0/3, 3/3 |
| ε-greedy | 43.49 | 43.62 ± 1.76 | 43.55 ± 1.53 | 48.85 ± 0.30 | 43.61 ± 1.66 | 3/3, 3/3, 0/3, 3/3 |
| LinUCB | 43.50 | 43.44 ± 2.36 | 43.36 ± 2.00 | 48.97 ± 0.29 | 43.46 ± 2.27 | 3/3, 3/3, 0/3, 3/3 |
| Linear TS | 43.34 | 43.21 ± 1.97 | 43.17 ± 1.84 | 48.63 ± 0.12 | 43.24 ± 1.94 | 3/3, 3/3, 0/3, 3/3 |

DR estimate of the lift vs ranker only (per 1,000, each seed's 95 % interval):

| Policy | DR lift | Intervals (seeds 0, 1, 2) | True lift inside? |
| --- | ---: | --- | --- |
| ε-greedy | -1.44 ± 1.35 | [-5.50, 0.35], [-4.68, 1.66], [-3.89, 4.20] | 3/3 |
| LinUCB | -1.59 ± 1.96 | [-5.99, -0.48], [-4.73, 1.63], [-3.58, 4.76] | 3/3 |
| Linear TS | -1.81 ± 1.67 | [-6.24, -0.45], [-4.59, 2.19], [-3.97, 3.77] | 3/3 |

- **IPS, SNIPS and DR are accurate:** on average within 0.4 per 1,000 of the truth, and every
  interval contains it. For the ranker the intervals are about 3.5 per 1,000 wide. For the
  bandits they are about 6.5 to 9 wide, because the bandits often show articles the logging
  policy rarely showed, which gives those rows large weights.
- **DR barely improves on IPS here.** Its reward model (the calibrated probability) is too
  rough to explain much of the noise in single purchases **(guess)**. Each candidate has a
  small chance of being bought, and the 20 % logging exploration keeps the weights moderate.
- **DM is about 12 to 15 % too high for every policy**, with narrow intervals that miss the truth.
  The calibration curve was fitted on the val week. On the test week the calibrated
  probabilities run high, especially at the top of the list: the calibration section of the
  eval report already measured 18 % high on the top 12. DM trusts the probabilities fully. DR
  corrects them with the logged purchases, which is exactly its job.
- **The DR lift agrees in direction with the truth, but is about 4 times less certain.** Only
  seed 0 reaches "worse" for LinUCB and Linear TS. With real traffic, where the truth is
  unknown, this log would have given "no significant difference". The honest reading would
  have been "no evidence of a lift", not "worse".

## 6. Why the bandit does not help (guesses)

All of this is **(guess)**. The numbers above fit it, but nothing here tests it directly.

- **There is little left to learn on top of the ranker.** The ranker already uses the
  two-tower score and rank plus 16 other features. The bandit's features (the two-tower vectors) mostly
  repeat what the ranker already knows.
- **The calibration was fitted on the same val week the bandit learns from.** So on val the
  starting guess is already right on average, and the correction mostly learns noise. With
  about 11,000 purchases among 1.4 million val candidates, 66 learned weights pick up enough
  noise to reorder a third of the first slots.
- **One pass over one week is little data.** A bandit in production keeps learning from every
  request. Here it learned from 216,000 shown articles and then stopped.
- **What a real deployment would add, and this replay cannot measure:** articles a customer has
  never seen anywhere, so their purchase history says nothing about them, and changing tastes
  over weeks. Exploration exists for exactly these cases, and a replay on past purchases gives
  it no credit.

Things that might change the result, not tried here (out of scope for #32):

- a much stronger ridge penalty, so the correction stays near 0 unless the evidence is strong;
- features the ranker does not have;
- learning over several weeks.

## 7. Limits of this experiment

- **Simulated rewards.** A purchase on H&M's own site stands in for a click on our page.
  Showing an article could change whether it is bought, and this cannot capture that.
- **Frozen policies.** The bandits stop learning at the end of the val week.
- **Slot position is ignored.** A purchase counts the same in slot 1 and slot 3.
- **One logged week per seed, from one logging policy.** Interval widths depend on the 20 %
  exploration rate, which was a guess.
