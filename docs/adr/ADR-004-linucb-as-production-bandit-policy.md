# ADR-004: LinUCB or Linear Thompson Sampling as the production bandit policy

- **Status:** Accepted
- **Date:** 2026-12-14 (proposed 2026-12-11)
- **Related:** [ADR-001](ADR-001-two-stage-retrieval-and-ranking.md), [design.md §6](../design.md#6-cold-start), [design.md §10](../design.md#10-open-questions), #28, #32, [bandit policies write-up](../experiments/bandit-policies.md), [bandit replay write-up](../experiments/bandit-replay.md)

## Context

After the ranker orders the candidates, a contextual bandit may change the first slots of the
list ([ADR-001](ADR-001-two-stage-retrieval-and-ranking.md)). Both candidate policies keep
the same linear model: a guess of each article's chance of being bought, learnt from the
feedback so far. They differ in how they handle what they are unsure about:

- **LinUCB** adds a bonus for uncertainty (weight α) and always shows the highest
  "guess + bonus". It is **deterministic**: the same model and the same request always give
  the same list.
- **Linear Thompson Sampling (Linear TS)** draws a random version of the model (spread v) for
  every slot and shows the best article under that draw. It is **random**: unsure articles
  sometimes win a draw.

Two things matter for ShelfSense besides purchases:

- **Off-policy evaluation (OPE)** needs the logged **propensity** of every shown article
  (the chance the policy had of showing it). LinUCB's is always 1, which says nothing about
  the articles it did not show. Linear TS has real propensities, but there is no formula for
  them: `policies.py` estimates them by counting wins over extra random draws (100 in #32),
  so they carry an estimation error of a few percentage points.
- The API has 10 ms for the bandit re-rank and log ([design.md §7](../design.md#7-latency-budget)).

## Measurement

All numbers come from earlier runs; nothing new was run for this ADR. Mean ± std over 3 seeds.

**Made-up linear world** (#28, `make bandit-regret`, 3,000 rounds, untuned defaults α = 1, v = 0.5).
Regret = reward lost against always picking the best article, lower is better:

| Policy | Regret | Growth exponent (1 = never stops losing) | Time per 1,000 rounds |
|---|---:|---:|---:|
| **LinUCB** | **48.7 ± 3.2** | 0.10 ± 0.02 | 0.13 s |
| Linear TS | 67.8 ± 3.5 | 0.11 ± 0.02 | 0.18 s |

**ShelfSense data** (#32, `make bandit-replay`): the bandit chooses the first 3 slots from the
ranker's top 20; a slot scores 1 if the customer bought that article that week. Purchases in the
first 3 slots per 1,000 customers. The ranker alone scores 52.54 on the held-out val customers
and 44.66 on the test week.

| Policy (tuned setting) | Val, held out | Test, exact value | Test, per seed | Test, DR estimate of the lift | Slots explored while learning | Time to learn on 75 % of val (about 54,000 customers) |
|---|---:|---:|---|---:|---:|---:|
| **LinUCB (α = 0.01)** | **51.54 ± 1.72** | **43.50 ± 0.24** | 43.78, 43.36, 43.36 | -1.59 ± 1.96 | **1.3 %** | 72.3 s |
| Linear TS (v = 0.01) | 51.33 ± 1.14 | 43.34 ± 0.22 | 43.10, 43.38, 43.55 | -1.81 ± 1.67 | 6.2 % | 73.6 s |
| ε-greedy (ε = 0), for reference | 50.97 ± 0.45 | 43.49 ± 0.11 | | -1.44 ± 1.35 | 0 % | 32.0 s |

What the numbers say:

- **On real data the two are tied.** The gaps (0.21 on val, 0.16 on test) are smaller than the
  seed spread, and on the test week Linear TS is ahead on 2 of the 3 seeds. Neither measurement
  can pick a winner on purchases.
- **Neither beats the ranker alone.** Both lose about 2.6 to 3 % of the first-slot purchases on
  the test week, with every seed's 95 % interval below 0 ([bandit replay §4](../experiments/bandit-replay.md#4-test-week-exact-value-replay)).
- **In the made-up world LinUCB is clearly better** (48.7 vs 67.8, the intervals do not
  overlap). That world never changes, which is the case where Linear TS's extra randomness
  only costs reward.
- **At the tuned settings Linear TS explores about 5 times as many slots** (6.2 % vs 1.3 %)
  for no measured gain.
- **Compute cost is about the same:** 1.34 ms vs 1.36 ms per customer (choose 3 slots + learn),
  offline on a Colab CPU. The extra random draws of Linear TS cost little at 66 features.

## Decision

**Use LinUCB (α = 0.01) as the production bandit policy**, the version already registered as
`bandit-policy@staging` (version 1).

Rule: purchases first. They tie, so the choice falls to the other measured and practical
differences, all of which favour LinUCB or are equal:

1. It never did worse than Linear TS on average (val, test, made-up world).
2. It explores less at the same purchase level (1.3 % vs 6.2 % of slots).
3. It is deterministic, so a served list can be reproduced exactly from the model and the
   request, which makes bugs and support questions easier.
4. For OPE, a separate uniformly random share of slots (see Consequences) gives **exact**
   propensities, the set-up under which IPS, SNIPS and DR contained the true value in all
   12 of 12 cases in #32. Linear TS's propensities would be estimates.

## Alternatives considered

- **Linear TS (v = 0.01):** its own randomness gives every article a real propensity without
  a separate random share, and it may cope better with tastes that drift over weeks
  **(guess: the replay learns on one week and cannot test this)**. Rejected because it did not
  score higher on any measurement, explores more, and its propensities are estimates. It stays
  in `policies.py` and can be compared again in the simulated A/B test (#46) with a config
  change.
- **ε-greedy (ε = 0):** as good as either on the test week, and the cheapest, but with ε = 0
  it never explores, and with ε > 0 it keeps exploring at the same rate forever (worse in every
  setting tried, [bandit replay §3](../experiments/bandit-replay.md#3-tuning-on-the-val-week)).
  It also has no notion of "unsure about this new article", which design.md §6 relies on.
- **No bandit, ranker only:** it scored the most purchases in every test. Whether the bandit
  layer serves by default is not this ADR's question: it is decided by the simulated A/B
  test (#46). Ranker only stays the control arm there and the path the API falls back to.

## Consequences

- **+** One policy to serve, tune and explain. The model (matrices A and b) is the same shape
  as Linear TS's, so switching later is a config change plus re-registering.
- **+** Lists are reproducible, and the exploration share shown in the admin console is low.
- **−** LinUCB's propensities are 1, so **serving must add a uniformly random share of slots**
  for the impression log to support OPE of other policies (US-7). That share costs purchases:
  in #32 a 20 % random share **(guess value)** lost about 6 % of the first-slot purchases
  (42.05 vs 44.66 per 1,000). The share is set in the recommend endpoint (#37) and checked in
  the A/B test (#46).
- **−** The bandit is **not expected to lift purchases** over the ranker. Its case rests on
  new and rarely shown articles getting exposure (US-5), which the replay could not measure
  (the first 3 slots held 1,896 to 1,902 different articles with a bandit, vs 1,921 with the
  ranker alone). The simulated A/B test (#46) must measure coverage, not only clicks.
- **−** If tastes drift faster than LinUCB's bonus can follow, Linear TS may do better
  **(guess)**. A drift that the weekly report (#65) flags is the signal to compare them again.
