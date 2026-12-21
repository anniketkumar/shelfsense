# Model card: ShelfSense recommender

A model card says what a model is for, how well it works, and where it falls short. This one
covers the three models the API serves together (`@production` in MLflow, see
[`configs/serving.yaml`](../configs/serving.yaml)):

| Model | Version | What it does | Details |
| --- | --- | --- | --- |
| `retriever` | 1 | Two-tower model + exact FAISS search: picks 200 candidates per customer from 105,542 articles | [eval report](eval_report.md#retrieval), [ADR-001](adr/ADR-001-two-stage-retrieval-and-ranking.md), [ADR-002](adr/ADR-002-faiss-index-type.md) |
| `ranker` | 2 | LightGBM (binary objective, 18 features): orders the 200 candidates; the top 12 is the list. Scores are calibrated (isotonic) | [eval report](eval_report.md#ranking), [ADR-003](adr/ADR-003-lightgbm-lambdarank-ranker.md) |
| `bandit-policy` | 2 | LinUCB (α = 0.01): may swap the first 3 slots for others from the ranker's top 20, and learns from clicks | [eval report](eval_report.md#bandit-layer-and-off-policy-evaluation), [ADR-004](adr/ADR-004-linucb-as-production-bandit-policy.md) |

Every number below comes from a logged MLflow run (experiment named in each section). All
offline scores are on the **test week, 2020-09-16 to 2020-09-22**, which no model saw while its
settings were chosen.

## 1. Intended use

**What it is for.** Given a shopper of an online clothing store, return the **12 articles** they
are most likely to buy next, in order, for a "Recommended for you" row. It also returns "similar
items" for a product page (nearest articles in the retriever's vector space).

**Who it is for.**

- **Shoppers** of the demo storefront, who pick a demo customer or browse as a new visitor.
- **People reading the project** (reviewers, hiring engineers) who want to see a full
  recommender: offline evaluation, serving, exploration, monitoring.

**Fits well:**

- Returning customers of a fashion catalogue like H&M's, a week or so after the training data
  ends.
- A ranked row of a few articles where a wrong pick costs little (the shopper scrolls past it).

**Not intended for (out of scope):**

- **Real shoppers or real money.** It was never tested on real traffic. Every "online" result is
  simulated ([`experiments/ab-test.md`](experiments/ab-test.md)).
- **Commercial use of the H&M-trained models.** The H&M data is for non-commercial research
  only ([data licences](data_licences.md)); the trained weights stay private, and the public demo
  runs on a made-up catalogue.
- **Decisions about people** (credit, pricing, who sees an offer). The models only order
  articles; they were not checked for fairness between groups of people.
- **Other catalogues or later seasons without retraining.** Tastes move fast (see Limitations);
  `make retrain` rebuilds everything from new data.

## 2. Data

| | |
| --- | --- |
| **Source** | H&M Personalized Fashion Recommendations (Kaggle): 105,542 articles, 1,371,980 customers, 31.8 million purchase rows (28.8 million after identical rows on the same day were merged into a `quantity` column) |
| **Dates** | 2018-09-20 to 2020-09-22 |
| **Licence** | Kaggle competition rules: non-commercial and academic research only; the data may not be shared ([details](data_licences.md)) |
| **Split** | By time ([ADR-006](adr/ADR-006-time-based-split-and-evaluation.md)): train up to 2020-09-08, validation week 09-09 to 09-15, test week 09-16 to 09-22 |
| **What the models learn from** | Purchases only (no clicks, views or returns). Customer features: purchase counts, recency, average price, online share, age bucket. Article features: product type, colour, department, price, age |
| **Checks** | Strict schemas on every table ([pandera](../src/shelfsense/data/schemas.py)); a leakage check that no feature uses data from the scored week |

What the data does **not** have, and why it matters:

- **No impressions.** We only know what people bought, not what they saw and skipped, so "not
  bought" is not the same as "not wanted".
- **No real clicks.** The click and add-to-cart events in the demo come from the click simulator
  ([`experiments/click-simulator.md`](experiments/click-simulator.md)).
- **One store, one country mix, two years.** Results may not carry over to other shops or
  seasons.
- **Images and article text are not used** by any model.

## 3. Metrics

### How it is scored

- **Who:** every customer who bought at least one article in the test week (68,984 customers).
  Customers who bought nothing can't be scored.
- **MAP@12** (main metric): rewards putting what the customer bought near the top of the 12.
  **Recall@12**: share of what they bought that is in the 12. **Recall@200**: the same for the
  retriever's 200 candidates. Higher is better for all three.
- **Spread:** models with randomness were trained with 3 seeds (mean ± standard deviation).
  The per-segment scores score one registered model, so their ± is a bootstrap over customers
  (the customers drawn again with replacement 200 times).

### Overall (MLflow experiments `baselines`, `retrieval`, `ranking`)

| Model | MAP@12 | NDCG@12 | Recall@12 | Recall@200 | Coverage@12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| popularity, last 14 days (baseline) | 0.00710 | 0.01405 | 0.0250 | 0.1748 | 0.011 % |
| item-item co-occurrence (baseline) | 0.01298 | 0.02244 | 0.0356 | 0.1654 | 11.1 % |
| two-tower retriever alone | 0.00802 ± 0.00019 | 0.01549 ± 0.00019 | 0.0261 ± 0.0004 | 0.1895 ± 0.0005 | 0.73 % |
| **retriever + ranker (served)** | **0.01778 ± 0.00003** | **0.02743 ± 0.00002** | **0.0378 ± 0.0000** | 0.1895 | 2.13 % |

The bandit layer does not change these offline numbers much: in replay it kept about 97 % of
the ranker's purchases in the first 3 slots, and the simulated A/B test found no significant
difference in click rate (−0.66 % ± 0.83) ([eval report](eval_report.md#bandit-layer-and-off-policy-evaluation)).

### By segment: new vs returning customers (MLflow experiment `model-card`)

- **Returning:** bought something before the test week (63,412 customers, 91.9 %).
- **New:** bought nothing before (5,572 customers, 8.1 %). They have no purchase history, so the
  retriever only has their age bucket, and the ranker's history features are empty.

`make segment-eval` scores the served models on each group separately (it trains nothing). One
run, `ranker` version 2 (`@production`) on `retriever` version 1, Colab CPU, 37 s. The ± is the
standard deviation over 200 bootstrap resamples of each group's customers.

| Model | Segment | MAP@12 | Recall@12 | NDCG@12 | Coverage@12 | Novelty@12 (bits) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| popularity, last 14 days | returning | 0.00714 ± 0.00020 | 0.0250 ± 0.0005 | 0.01412 | 0.011 % | 8.81 |
| popularity, last 14 days | new | 0.00673 ± 0.00070 | 0.0249 ± 0.0018 | 0.01316 | 0.011 % | 8.81 |
| retriever order (no ranker) | returning | 0.00832 ± 0.00020 | 0.0262 ± 0.0005 | 0.01578 | 0.72 % | 8.99 |
| retriever order (no ranker) | new | 0.00729 ± 0.00065 | 0.0256 ± 0.0017 | 0.01442 | 0.035 % | 8.35 |
| **retriever + ranker (served)** | returning | **0.01865 ± 0.00037** | **0.0389 ± 0.0006** | **0.02855** | 2.14 % | 9.06 |
| **retriever + ranker (served)** | new | **0.00754 ± 0.00065** | **0.0256 ± 0.0017** | **0.01476** | 0.035 % | 8.42 |
| retriever + ranker (served) | all | 0.01776 ± 0.00037 | 0.0378 ± 0.0006 | | | |

The "all" row (0.01776) matches the eval gate's score for this model version, which checks that
the segment run scores the same lists as before.

What this shows:

- **The model works much better for returning customers.** MAP@12 is 0.01865 for returning
  customers and 0.00754 for new ones, about 2.5× lower.
- **For new customers the ranker adds almost nothing.** Their MAP@12 is 0.00754 with the ranker,
  0.00729 in the retriever's own order and 0.00673 for plain popularity, and the three intervals
  overlap. Recall@12 is the same for all three (about 0.025). In practice, a new customer gets
  something very close to a best-seller list.
- **All of the ranker's gain is on returning customers** (0.00832 → 0.01865, 2.2×). That fits
  the feature importance: its strongest features are about the customer's own past purchases,
  which new customers don't have.
- **New customers all see nearly the same articles.** Only 0.035 % of the catalogue (about 37
  articles) appears in any new customer's top 12, against 2.14 % for returning customers. Their
  lists are also less novel (8.42 vs 9.06 bits), so they are shown the most popular articles.
- **The overall score hides this only a little,** because 92 % of test buyers are returning.
  A shop with more first-time visitors would see a lower overall score **(guess)**.

## 4. Limitations

- **Far from the retrieval target.** The PRD asked for Recall@200 ≥ 0.350 (2 × popularity); the
  retriever reaches 0.1895. About 81 % of what test customers bought is never among the 200
  candidates, so the ranker can't show it.
- **Absolute scores are low.** MAP@12 of 0.018 means that, for most customers, none of the 12
  articles is what they bought that week. That is normal for this dataset (the Kaggle winners
  scored about 0.037 **(to verify)**), but the list is a suggestion, not a prediction.
- **Tastes drift within weeks.** The learned models score lower on the test week than on validation,
  and recent popularity beats all-time popularity by 2.4×. Without `make retrain`, quality is
  expected to fall week by week **(guess: measured on one pair of weeks only)**. The weekly drift
  report (`make drift-report`, [runbook](runbook.md)) watches for this.
- **New articles.** 1,424 articles sold in the test week had never sold in train. The retriever
  can still embed them from their features, but their scores were not measured on their own.
- **The bandit has not shown a lift.** In replay it cost 2.6 to 3 % of purchases in the first 3
  slots; in the simulated A/B test the difference was not significant. It is kept for what replay
  can't measure (new articles, changing tastes), not because it is proven better
  ([ADR-004](adr/ADR-004-linucb-as-production-bandit-policy.md)).
- **Probabilities mean "chance of buying, given the customer shops this week".** Calibrated
  scores are right on that scale (test ECE 0.00024) but higher than a site-wide conversion rate.
- **Offline new customers vs served new visitors.** Offline, a new customer still gets
  two-tower candidates built from their age bucket alone. In the API, a visitor the store
  doesn't know gets the recent best sellers as candidates instead (design doc, cold start), so
  the popularity row of the segment table is the closer guide for them **(guess)**. The two
  are close anyway (MAP@12 0.00673 vs 0.00754).
- **Simulated online results.** Clicks, A/B tests and the demo's traffic come from a simulator
  whose click model is itself a guess fitted to purchases.

## 5. Popularity bias

**What it is.** A model trained on purchases sees best sellers far more often than anything
else, so it tends to recommend best sellers to everyone. Those then get shown and bought more,
which makes them look even better next time ("rich get richer"). Long-tail and new articles get
little exposure, and the store never learns whether anyone wants them (PRD §1).

**What we measured:**

| Model (test week) | Coverage@12 | Novelty@12 (bits) |
| --- | ---: | ---: |
| popularity, last 14 days | 0.011 % (the same 12 articles for everyone) | 8.81 |
| item-item co-occurrence | 11.1 % | 9.62 |
| two-tower retriever alone | 0.73 % | 8.92 |
| **retriever + ranker (served)** | **2.13 %** | **9.03** |

- **Coverage@12** is the share of the 105,542 articles that appear in at least one customer's
  12. **Novelty@12** is how surprising the shown articles are: higher = less popular (in bits;
  +1 bit means about half as many earlier buyers).
- **The served model is much more varied than popularity** (about 2,250 different articles in
  the top 12s instead of 12) **but far less than item-item** (11.1 %). Its novelty is close to the
  popularity list's: it mostly shows recent best sellers, re-ordered per customer.
- **Leaning on recent best sellers is partly what makes it accurate.** Recent popularity alone
  already reaches MAP@12 0.00710, and removing the ranker's own item popularity and age features
  made it *better*, which suggests the retriever already carries that signal **(guess)**.

**What limits it:**

- **Log-Q correction** in the retriever's loss lowers the score of articles just for being
  popular in the training batches.
- **The bandit** reserves the first 3 slots for possible swaps from the ranker's top 20. In the
  simulated A/B test, about 25 % of its slots were not the ranker's own top 3, but coverage did
  not change significantly (78.12 % vs 78.90 % over 14 simulated days).
- **Monitoring:** the Grafana dashboard shows the share of shown articles that came from
  exploration, and the weekly drift report compares the mix of shown articles (product group,
  colour, price) and the share of new visitors with the training data. Neither tracks catalogue coverage directly (an idea for later).

**Not done (ideas for later):** a diversity or exposure constraint in the final list, a
popularity penalty tuned on validation, and measuring scores for long-tail articles on their
own.
