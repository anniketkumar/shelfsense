# Simulated A/B test: ranker only vs ranker + bandit

**Everything on this page is SIMULATED.** ShelfSense has no real traffic, so the shoppers
and their clicks come from the click simulator ([`click-simulator.md`](click-simulator.md)),
not from real shoppers. (issue #46)

- Code: `src/shelfsense/sim/ab_test.py`, `configs/sim.yaml` (`ab:`), `make ab-test`
- Every number below: [`ab_test.json`](ab_test.json)
- Models: `bandit-policy` version 2 (LinUCB, α = 0.01), `ranker` version 2 (calibrated),
  `retriever` version 1 (the bandit's features)
- Run: Colab CPU, 8 cores: 5 min 41 s (about 110 s per seed), peak memory 1.3 GB
- Data: H&M transactions (numbers only, never ids; see
  [`docs/data_licences.md`](../data_licences.md))

Words marked **(guess)** are explanations or settings the numbers do not prove.

## 1. Short answer

**No significant difference.** Over 14 simulated days and 3 seeds, the bandit did not change
the click rate (lift −0.66 % ± 0.83), coverage (−0.96 % ± 2.76) or novelty (+0.03 % ± 0.04).
No metric moved the same way, with an interval excluding 0, in every seed. The test was big
enough to catch a CTR lift of about **2.4 %**. So if the bandit helps at all in this
simulation, the lift is smaller than that. This agrees with the offline replay
([`bandit-replay.md`](bandit-replay.md)), which also found no lift.

## 2. How the test works

1. **Split.** Each of the 68,984 simulated shoppers gets a coin flip: **control** (ranker
   only) or **treatment** (ranker + bandit). 50/50, fixed for the whole test.
2. **14 days.** Each day each shopper visits with a 20 % chance **(guess)** and sees one page
   of 12 articles from their pool of 50. About 95.6 % of shoppers visit at least once.
   - Control: the ranker's top 12, every visit.
   - Treatment: built like the API builds it. The bandit picks the first 3 slots from the
     ranker's top 20, and the ranker fills the other 9 in its own order. The bandit starts
     from `bandit-policy@staging` and keeps learning from every click, like
     `POST /v1/feedback` teaches it (click = reward 0.2, the same as `configs/serving.yaml`).
3. **Clicks** come from the click model (look at the slot × like the article), with the
   hidden taste fixed per seed.
4. **Metrics, per arm:**
   - **CTR**: clicks per shown article.
   - **Coverage**: share of the 2,463 articles in the shoppers' pools that were shown at
     least once.
   - **Novelty**: average `-log2(popularity)` of the shown articles, in bits. Popularity =
     share of the 75,822 buyers of the last train week (2020-09-02 to 09-08) who bought the
     article **(guess: a 7-day window)**. Higher = less popular articles.
5. **Statistics.** The shopper is the unit that was split, and one shopper's clicks are not
   independent of each other, so every interval treats each shopper as one unit:
   - CTR and novelty: 95 % interval and two-sided p-value of the difference, from the delta
     method (the usual way for "clicks per impression" metrics). The relative lift's interval
     is built on the log scale.
   - Coverage: 95 % interval from a Poisson bootstrap over shoppers (200 draws).
   - **Sample-ratio check**: a chi-square test that the arms got about 50/50. It fails below
     p = 0.001 (a common strict threshold, because a failed split invalidates the whole test).
6. **3 seeds** (new taste, split, visits and clicks). "±" below is the standard deviation
   over seeds. A verdict of "better" or "worse" needs the interval to exclude 0 the same way
   in **every** seed.

## 3. Results (mean ± std over 3 seeds)

| Metric | Ranker only | Ranker + bandit | Lift | Verdict |
|---|---:|---:|---:|---|
| CTR | 2.887 % ± 0.025 | 2.868 % ± 0.016 | −0.66 % ± 0.83 | no significant difference |
| Coverage | 78.90 % ± 1.39 | 78.12 % ± 0.78 | −0.96 % ± 2.76 | no significant difference |
| Novelty (bits) | 8.1351 ± 0.0002 | 8.1376 ± 0.0036 | +0.03 % ± 0.04 | no significant difference |

Each arm had about 32,700 to 33,300 shoppers and 1.15 to 1.17 million shown articles per seed.

Per seed, lift with its 95 % interval and p-value:

| Seed | CTR | Coverage | Novelty |
|---|---|---|---|
| 0 | +0.00 % [−1.65, +1.69], p 0.997 | +2.15 % [−0.41, +4.35], p 0.09 | +0.03 % [−0.10, +0.16], p 0.63 |
| 1 | −1.60 % [−3.23, +0.07], p 0.060 | −3.09 % [−4.29, −0.51], p 0.02 | +0.07 % [−0.06, +0.20], p 0.26 |
| 2 | −0.39 % [−2.06, +1.30], p 0.650 | −1.94 % [−4.29, +0.12], p 0.07 | −0.01 % [−0.14, +0.11], p 0.84 |

![Lift of each metric with 95 % intervals per seed, and CTR by day for both arms (SIMULATED)](figures/sim/ab_test.png)

Left: lift of each metric, treatment vs control, with its 95 % interval, one marker per seed.
Right: click rate by day, mean over seeds. The two lines cross back and forth with no trend:
the bandit is not getting better over the 14 days.

## 4. Power analysis

From the control arm's spread (80 % power, 5 % significance, two-sided):

| | Value |
|---|---|
| Smallest CTR lift this test can detect | 2.38 % ± 0.01 (0.069 points) |
| Shoppers per arm in this test | 32,849 ± 117 |
| Shoppers per arm to detect a 5 % lift | 7,470 ± 72 |
| Shoppers per arm to detect a 2 % lift | 46,686 ± 452 |
| Shoppers per arm to detect a 1 % lift | 186,742 ± 1,807 |

The test was big enough for a 5 % lift but not for a 2 % one. A 1 % lift would need about
5.7 times as many shoppers as the test week has. A longer test helps only partly, because
it is the same shoppers coming back.

## 5. Checks

| Check | Result |
|---|---|
| Sample ratio (p ≥ 0.001) | passed: p = 0.034, 0.392, 0.953 |
| The bandit really acted | yes: about 25 % of its slots (24.9 to 25.7 %) were not the ranker's own top 3, and it learnt from about 1.15 million shown articles per seed |

Seed 0's sample-ratio p-value (0.034) is low but above the threshold. The split is a plain
coin flip per shopper, so this is chance: 1 seed in 30 would look like that.

## 6. What this shows

- **The bandit changes pages but not clicks.** It swaps one of its 3 slots in 4 for a
  different article from the ranker's top 20, and the click rate stays the same. So the
  articles it swaps in are about as good as the ones it swaps out, as far as the simulated
  shoppers are concerned **(guess)**.
- **There is room to do better.** A page with the best 12 articles from each pool would get
  3.67 % clicks ([`click-simulator.md`](click-simulator.md)), 27 % more than the ranker. The
  bandit does not find that room. Its features are the same two-tower vectors the ranker
  already uses, so it has little new information to learn from **(guess)**.
- **Same answer as the replay.** The offline replay on real purchases (issue #32) found the
  bandit slightly worse; this A/B test finds no significant difference. Both say the bandit
  does not beat the ranker here.
- **What it would take to show a small lift:** about 47,000 shoppers per arm for 2 %, and
  about 187,000 per arm for 1 % (section 4).

## 7. Limits

- **Simulated.** The shoppers and articles are real, but every click comes from the click
  model, whose settings are guesses ([`click-simulator.md`](click-simulator.md), section 6).
- **No fatigue.** A shopper who visits again sees the same control page and clicks it with the
  same chances. Real shoppers get bored of a page they have seen, which could favour a bandit
  that rotates articles **(guess)**.
- **Visits and the click reward are guesses** (20 % a day for 14 days; 0.2 per click).
- **Coverage counts only pool articles** (2,463), not the whole catalogue. Both arms already
  show about 79 % of them.
- **One bandit.** Only `bandit-policy@staging` (LinUCB, α = 0.01) was tested, starting from
  its saved state.
