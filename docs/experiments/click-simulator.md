# The click simulator: simulated shoppers and their sanity check

**Everything on this page is SIMULATED.** ShelfSense has no real traffic, so these clicks come
from a click model, not from real shoppers. (issue #45)

- Code: `src/shelfsense/sim/click_model.py`, `configs/sim.yaml` (`click:`), `make sim-check`
- Every number below: [`sim_check.json`](sim_check.json)
- Models: `ranker` version 2 (calibrated) is the served ranker. The truth model is not
  registered: it lives only inside the saved world (`PROCESSED_DIR/sim/world.npz`)
- Run: Colab CPU, 8 cores: 1 min 29 s (truth model 46 s), peak memory 2.4 GB
- Data: H&M transactions (numbers only, never ids; see
  [`docs/data_licences.md`](../data_licences.md))

Words marked **(guess)** are explanations or settings the numbers do not prove.

## 1. Short answer

The simulated shoppers behave sensibly, and all four sanity checks pass on every seed.
ranker@staging gets **2.89 %** clicks per shown article (mean over 3 seeds, spread below
0.01 points). The best possible page gets 3.67 %, the two-tower order 1.89 % and a random
page 1.27 %. About 30 % of shoppers click at least once on the ranker's page of 12.

## 2. How it works

- **Shoppers:** the 68,984 real test-week buyers. Each one has a pool of 50 articles: the
  50 that ranker@staging likes best for them. Every simulated page is picked from this pool.
  2,463 different articles appear across all pools.
- **What a shopper really likes (the truth):** a second LightGBM model that the served
  system never sees. It uses the same features and settings as the ranker, but it learns from
  the **val** week's purchases (5.72 M rows). Early stopping uses the last train week
  (6.73 M rows) and picked round 86. It is then calibrated with an isotonic curve (242 points)
  on every candidate of the **test** week. Its average chance in the pools is 0.483 %; the real
  purchase rate in the pools is 0.462 % and the served ranker's average is 0.535 %.
- **A click** = the shopper **looks** at the slot × the shopper **likes** the article:
  - looks at slot k: `(1 / k) ^ position_eta`
  - likes it: `sigmoid(log-odds(truth) + log(click_odds) + taste)`, where taste is random
    normal noise fixed per shopper, article and seed

## 3. Parameters

| Setting | Value | Meaning |
|---|---|---|
| `position_eta` | 1.0 **(guess)** | slot 2 is looked at half as often as slot 1, slot 3 a third, ... |
| `click_odds` | 10 **(guess)** | the odds of liking are 10 × the truth model's odds of buying |
| `taste_std` | 0.5 **(guess)** | personal taste no model can see (noise on the log-odds) |
| `pool_size` | 50 | articles per shopper that any page can pick from |
| `slots` | 12 | articles on one page (as in the API) |
| `truth_seed` | 100 | seed of the truth model (the ranker used seeds 0 to 2) |
| `seeds` | 0, 1, 2 | one simulated world each (different taste and different dice) |
| `ctr_min`, `ctr_max` | 0.5 %, 10 % **(guess)** | the believable range for the ranker's click rate |
| `max_z` | 4 | dice-rolled clicks must be within 4 standard errors of the exact rate |

## 4. Results (mean over 3 seeds)

| Page | Clicks per shown article (exact) | Clicks (dice-rolled) | Shoppers with ≥ 1 click |
|---|---|---|---|
| oracle (best possible) | 3.672 % | 3.685 % ± 0.034 | 37.3 % |
| ranker@staging | 2.886 % | 2.868 % ± 0.015 | 30.0 % |
| retriever (two-tower order) | 1.887 % | 1.891 % ± 0.007 | 20.7 % |
| random from the pool | 1.266 % | 1.278 % ± 0.010 | 14.4 % |

"±" is the standard deviation over the 3 seeds. The exact rates differ by less than 0.002
points between seeds.

The ranker's click rate by slot falls from 17.4 % in slot 1 to 5.9 % (slot 2), 3.1 %
(slot 3) and 0.46 % (slot 12).

## 5. Sanity checks

| Check | Result |
|---|---|
| ranker's click rate is between 0.5 % and 10 % | passed (2.89 %) |
| the click rate falls from each slot to the next | passed |
| oracle > ranker > random | passed (3.67 % > 2.89 % > 1.27 %) |
| dice-rolled clicks match the exact rate | passed (largest gap 2.1 standard errors) |

## 6. Limits

- Only the clicks are made up, but **the click model's settings are guesses**. The checks show
  that the clicks are believable, not that they are right.
- The ranker reaches 79 % of the best page's click rate. The truth model uses the same
  features as the ranker, so the ranker may look closer to the best page here than it would
  with real shoppers **(guess)**.
- A shopper's taste does not change over time, and seeing an article does not change what
  they like.
