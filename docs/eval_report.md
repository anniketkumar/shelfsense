# Evaluation report

Offline scores of every model on the same time split (ADR-006). Later models are added
here as they are built; each one has to beat the baselines below.

## How everything is scored

- **Data:** H&M transactions, split by time (`configs/data.yaml`). Validation week:
  2020-09-09 to 2020-09-15. Test week: 2020-09-16 to 2020-09-22.
- **Who is scored:** every customer who bought at least one article in that week, including
  customers with no history ("cold" customers). Customers who bought nothing can't be scored
  and are left out.
- **Metrics** (`src/shelfsense/eval/metrics.py`): MAP@12 and NDCG@12 for the final list of 12,
  Recall@200 for retrieval candidates, plus catalogue coverage and novelty. Higher is better
  for all of them, except that novelty only describes the list (higher = less popular items).
- **Choosing settings:** only on the validation week. The test week is scored once per model,
  after the settings are fixed.
- **Runs:** every number below comes from an MLflow run in the `baselines` experiment, which
  records the git commit, the data hash and the config.

## Baselines

### Popularity (`make baseline-popularity`)

Every customer gets the same list: the articles with the most units sold.

- **global:** over the whole history.
- **recent-Nd:** over the last N days of the history only.

For validation, the lists are built from train (up to 2020-09-08). For test, they are rebuilt
from train + validation (up to 2020-09-15), so "the last 7 days" is always the week just
before the scored week. The window length (7, 14 or 28 days) is chosen by validation MAP@12.
The method has no randomness, so every run gives exactly the same numbers (± 0); one run per
list is enough.

Results (real H&M data, one run on a Colab CPU runtime: 46 s, peak memory 5.6 GB). Val: 72,019
customers scored. Test: 68,984 customers scored. The test week is only scored for the global list
and the window chosen on validation (14 days).

| Model | Split | MAP@12 | NDCG@12 | Recall@12 | Recall@200 | Coverage@12 | Coverage@200 | Novelty@12 (bits) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| popularity-global | val | 0.00344 | 0.00632 | 0.0090 | 0.0643 | 0.011 % | 0.19 % | 6.13 |
| popularity-recent-7d | val | 0.00660 | 0.01260 | 0.0209 | 0.1676 | 0.011 % | 0.19 % | 9.02 |
| **popularity-recent-14d (chosen)** | val | **0.00700** | **0.01317** | **0.0223** | 0.1599 | 0.011 % | 0.19 % | 9.15 |
| popularity-recent-28d | val | 0.00559 | 0.01182 | 0.0210 | 0.1448 | 0.011 % | 0.19 % | 8.40 |
| popularity-global | test | 0.00290 | 0.00531 | 0.0077 | 0.0615 | 0.011 % | 0.19 % | 6.13 |
| **popularity-recent-14d (chosen)** | test | **0.00710** | **0.01405** | **0.0250** | **0.1748** | 0.011 % | 0.19 % | 8.81 |

All numbers are exact (± 0): the method has no randomness.

What this shows:

- **Recent beats all-history.** On the test week the 14-day list scores 2.4× the global list on
  MAP@12 (0.00710 vs 0.00290) and 2.8× on Recall@200 (0.175 vs 0.061). This matches the EDA
  finding that popularity drifts fast.
- **The window matters, but not by much.** 7 and 14 days are close on validation; 28 days is
  clearly worse. 7 days has the best validation Recall@200 (0.168 vs 0.160) while 14 days has the
  best MAP@12, so the best window depends on the metric.
- **Validation and test agree.** The chosen list scores about the same on both weeks (MAP@12
  0.00700 vs 0.00710), so the validation week looks like a fair stand-in for choosing settings
  **(guess: based on one pair of weeks only)**.
- **Coverage is as low as it can be.** Everyone sees the same 12 articles: 12 of 105,542
  (0.011 %). Personalised models should show far more of the catalogue.

### Item-item co-occurrence (`make baseline-itemitem`)

"Customers who bought this also bought ...". The first personalised baseline.

1. A **basket** is everything one customer bought on one day. Two different articles in the
   same basket are "bought together" once. Only baskets from the last N days of the history
   are used, and baskets with more than 30 articles are skipped.
2. Each article keeps its 50 most similar articles. Similarity is either the raw **count** of
   shared baskets, or **cosine** (the count divided by how many baskets each article is in, so
   best sellers don't become everyone's neighbour).
3. A customer's **seeds** are the 12 articles they bought most recently. Each candidate article
   scores the sum of its similarity to the seeds; the highest scores come first.
4. Lists shorter than 200 articles, and customers with no history at all, are **filled** from
   the 14-day popularity list, so every scored customer gets a full list.

The history length (28 or 84 days) and the similarity are chosen by validation MAP@12; the
chosen setting is rebuilt from train + validation and scored once on the test week. No
randomness, so every number is exact (± 0). "Personal share@12" = how much of the top 12 came
from item-item rather than from the popularity fill.

Results (real H&M data, one run on a Colab CPU runtime: 109 s, peak memory 10.0 GB). Same scored
customers as popularity (val 72,019, test 68,984). The test week is only scored for the setting
chosen on validation (count, 28 days).

| Model | Split | MAP@12 | NDCG@12 | Recall@12 | Recall@200 | Coverage@12 | Coverage@200 | Novelty@12 (bits) | Personal share@12 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **itemitem-count-28d (chosen)** | val | **0.01304** | **0.02221** | **0.0347** | **0.1564** | 11.1 % | 23.5 % | 9.66 | 91.0 % |
| itemitem-cosine-28d | val | 0.00589 | 0.01050 | 0.0174 | 0.0914 | 25.5 % | 26.8 % | 11.80 | 91.0 % |
| itemitem-count-84d | val | 0.01003 | 0.01717 | 0.0271 | 0.1308 | 12.3 % | 29.2 % | 9.39 | 91.8 % |
| itemitem-cosine-84d | val | 0.00751 | 0.01315 | 0.0214 | 0.0924 | 35.0 % | 38.4 % | 11.44 | 91.8 % |
| **itemitem-count-28d (chosen)** | test | **0.01298** | **0.02244** | **0.0356** | 0.1654 | 11.1 % | 23.3 % | 9.62 | 90.2 % |

All numbers are exact (± 0): the method has no randomness.

Popularity vs item-item, side by side (the chosen setting of each):

| Model | Split | MAP@12 | NDCG@12 | Recall@12 | Recall@200 | Coverage@12 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| popularity-recent-14d | val | 0.00700 | 0.01317 | 0.0223 | 0.1599 | 0.011 % |
| itemitem-count-28d | val | 0.01304 | 0.02221 | 0.0347 | 0.1564 | 11.1 % |
| popularity-recent-14d | test | 0.00710 | 0.01405 | 0.0250 | 0.1748 | 0.011 % |
| itemitem-count-28d | test | **0.01298** | **0.02244** | **0.0356** | 0.1654 | **11.1 %** |

What this shows:

- **Item-item wins on the final list of 12.** On the test week MAP@12 is 1.83× popularity's
  (0.01298 vs 0.00710) and NDCG@12 is 1.60× (0.02244 vs 0.01405).
- **But not on the 200-candidate list.** Recall@200 is a little lower than recent popularity
  (0.165 vs 0.175). Deep in the list, item-item neighbours of old purchases are weaker than simply
  "what sells now" **(guess)**. So it is a good final-list baseline but no better as a retrieval
  candidate source.
- **Raw counts beat cosine by a lot** (val MAP@12 0.0130 vs 0.0059 at 28 days). Cosine pushes rare
  articles up: it shows far more of the catalogue (25 to 35 % vs 11 %) and higher novelty, but they
  are bought less often. In this data, popular neighbours are the right ones to show.
- **Recent baskets beat older ones** (28 days > 84 days with both similarities), the same "trends
  move fast" story as popularity.
- **It really is personal.** About 91 % of scored customers got at least one item-item article,
  and about 90 % of the top-12 slots came from item-item, not from the popularity fill. The other
  9 % or so are customers with no history at all, or whose recent articles have no neighbours.
- **Validation and test agree again** (MAP@12 0.01304 vs 0.01298).
- **Memory is close to the limit:** 10.0 GB peak on a Colab runtime with about 12 GB. Longer
  histories or bigger baskets would need a smaller setting or a High-RAM runtime.

### Bars for the next models (on the test week)

| What | Baseline to beat | Source of the target |
| --- | --- | --- |
| Final list (ranker), MAP@12 | > 0.01298 (itemitem-count-28d; popularity-recent-14d is 0.00710) | PRD: beat the item-item co-occurrence baseline |
| Retrieval, Recall@200 | ≥ 0.350 (2 × 0.1748) | PRD: Recall@200 ≥ 2× the popularity baseline |

## Retrieval

### Two-tower model (`make train-retriever`)

A customer tower and an article tower each turn their input (an id embedding plus feature-table
columns) into a vector of 64 numbers; the 200 articles whose vectors point most closely the same way
as the customer's are the candidates (exact search here; FAISS comes next).

- **Training pairs:** every distinct (customer, article) bought in each of the last 4 weeks of train
  (961,231 pairs). Each week's features come only from transactions before that week.
- **Loss:** in-batch softmax with 2,048 pairs per batch, log-Q correction for popularity, and the same
  article twice in a batch not counted as a wrong answer.
- **Early stopping** on validation Recall@200 (a tie goes to the later epoch; stop after 3 epochs
  without a new best; at most 15 epochs).
- **Variants:** with customer-id embeddings (234,989 customers, 8.5M parameters) vs without (the
  customer tower uses features only, 1.0M parameters). Each was trained with seeds 0, 1 and 2; the
  better mean validation Recall@200 wins, and only the winner is scored on the test week. The model is
  not retrained on the validation week before test.
- The winner's best-validation seed (seed 2) is registered in MLflow as **`retriever@staging`**.

Results (real H&M data, one run on a Colab T4 GPU: 12 minutes for all 6 models, peak memory 7.9 GB).
Mean ± standard deviation over 3 seeds. Same scored customers as the baselines.

| Model | Split | MAP@12 | NDCG@12 | Recall@12 | Recall@200 | Coverage@12 | Coverage@200 | Novelty@12 (bits) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| two-tower, with customer ids | val | 0.00886 ± 0.00015 | 0.01686 ± 0.00025 | 0.0280 ± 0.0004 | 0.1902 ± 0.0010 | 1.06 % | 4.53 % | 9.16 |
| **two-tower, no customer ids (chosen)** | val | **0.00967 ± 0.00023** | **0.01834 ± 0.00021** | **0.0303 ± 0.0001** | **0.1995 ± 0.0014** | 0.74 % | 3.60 % | 9.06 |
| **two-tower, no customer ids (chosen)** | test | **0.00802 ± 0.00019** | **0.01549 ± 0.00019** | **0.0261 ± 0.0004** | **0.1895 ± 0.0005** | 0.73 % | 3.56 % | 8.92 |

Compared with the baselines on the test week:

| Model | Recall@200 | MAP@12 | Coverage@12 |
| --- | ---: | ---: | ---: |
| popularity-recent-14d | 0.1748 | 0.00710 | 0.011 % |
| itemitem-count-28d | 0.1654 | **0.01298** | **11.1 %** |
| **two-tower, no customer ids** | **0.1895 ± 0.0005** | 0.00802 ± 0.00019 | 0.73 % |

What this shows:

- **It beats popularity on Recall@200**, the number a retriever is judged on: 0.1895 vs 0.1748 on the
  test week (+8.4 %, and every seed is above the bar). It also beats item-item (0.1654).
- **It is far from the PRD target** of Recall@200 ≥ 0.350 (2 × popularity). Closing that gap is the job
  of the tuning experiment (embedding size, temperature, negatives, more weeks).
- **Customer ids hurt.** Without them, validation Recall@200 is 0.1995 vs 0.1902, with 8× fewer
  parameters. With ids, training loss keeps falling while validation stops improving after about 8
  epochs: the id vectors memorise each customer's few training purchases **(guess: overfitting; a
  customer has about 4 training pairs on average, 961,231 pairs / 234,989 customers)**.
- **The chosen variant was still improving at epoch 15** (best epochs 15, 14 and 14), so a higher
  `max_epochs` would probably help a little **(guess, untested)**.
- **Validation is a bit kinder than test** (0.1995 vs 0.1895). Part of that is expected because the
  model is not retrained on the validation week, so the test week is one week further from training
  **(guess)**.
- **It is a retriever, not the final list.** MAP@12 is above popularity but well below item-item;
  ordering the top 12 is the ranker's job. Coverage@12 (0.73 %) is also low: the model still leans on
  recent best sellers.
- **Seeds agree closely** (standard deviation 0.0005 on test Recall@200), so the comparison above is
  not luck of one seed.
- **Vector length, temperature and batch size barely matter** in the ranges 32–128, 0.02–0.1 and
  1024–4096: every setting scored within 0.002 of the base on val Recall@200. The settings stay as
  they are. Details: [`experiments/two-tower.md`](experiments/two-tower.md).

### FAISS index (`make build-index`)

The served retriever needs an index that finds each customer's 200 closest article vectors quickly.
`make build-index` measured exact Flat search against 6 HNSW and 8 IVF settings on the article vectors
of `retriever@staging` version 1 (105,542 articles), searching for all 68,984 test-week buyers. Latency
is one customer at a time on one CPU thread. One run on a Colab CPU runtime, 2 minutes.

| Index | Recall@200 vs Flat | Recall@200 (purchases) | p95 ms | Memory MB |
| --- | ---: | ---: | ---: | ---: |
| **flat (chosen)** | **1.0000** | 0.1891 | 2.67 | **25.8** |
| hnsw m=16, ef_search=400 | 0.9983 | 0.1892 | 0.30 | 40.3 |
| hnsw m=32, ef_search=800 | 0.9999 | 0.1891 | 0.89 | 53.2 |
| ivf nlist=256, nprobe=32 | 0.9993 | 0.1892 | 0.14 | 26.6 |
| ivf nlist=1024, nprobe=8 | 0.7703 | 0.1787 | 0.07 | 26.8 |

(Selected rows; the full 15-row table and the choice are in
[ADR-002](adr/ADR-002-faiss-index-type.md).)

What this shows:

- **Every setting fits the 10 ms p95 budget**, Flat included (2.67 ms). The ADR-002 rule therefore picks
  Flat: perfect recall and the smallest index.
- **Flat gives the same Recall@200 as exact PyTorch search** (0.1891 here vs 0.18912 for seed 2 in
  the training run), which checks that the index returns what the model scores highest.
- **Approximate indexes cost almost no purchase recall** once they find ≥ 0.98 of Flat's top 200, and
  they are 3 to 27× faster. IVF nlist=256, nprobe=32 is the ready fallback if the catalogue grows.
- The milliseconds depend on the machine (Colab CPU here); the serving load test will measure them
  again **(to verify)**.

### Bar for the ranker's candidates

The ranker (#40 onwards) re-orders these 200 candidates, so at best it can find 18.95 % of what test
customers bought (the two-tower test Recall@200).

## Ranking

### LightGBM ranker (`make train-ranker`)

The ranker re-orders each customer's 200 retriever candidates using 18 features per candidate
(the two-tower score and rank, repeat purchases of the same article, customer activity and price
level, article type, colour and price), built by `make ranker-dataset` from `retriever@staging`
version 1. The top 12 after re-ordering is the final list. The first ranker (version 1) used 39
features; the feature ablation showed 21 of them did not help, so they were left out
(`dataset.drop_features` in `configs/ranker.yaml`,
[`experiments/ranker-features.md`](experiments/ranker-features.md)).

- **Learns from** the last train week (2020-09-02 to 09-08): 33,662 customers who bought at least
  one of their candidates, 6,732,400 rows.
- **Early stopping** on LightGBM's NDCG@12 over the validation customers with a bought candidate
  (28,605 customers, 5,721,000 rows): stop after 50 rounds without a new best, keep the best round
  (a tie goes to the later round), at most 1,000 rounds.
- **Variants:** `lambdarank` (learns the order inside each customer's list, ADR-003) and `binary`
  (learns "bought or not" for each candidate on its own). Each was trained with seeds 0, 1 and 2;
  the better mean validation MAP@12 wins, and only the winner is scored on the test week.
- **Reference line "retriever order":** the same 200 candidates in the retriever's own order, no
  ranker. It shows what the ranker itself adds.
- The winner's best-validation seed (binary, seed 0) is registered in MLflow as
  **`ranker@staging`** version 2, tagged with the retriever version it was trained on. Version 1
  (39 features) stays in the registry.

Results (real H&M data, one run on a Colab CPU runtime with 8 cores: 18 minutes for all 6 models,
peak memory 5.9 GB). Mean ± standard deviation over 3 seeds; the retriever order has no randomness.
Same scored customers as every model above (val 72,019, test 68,984).

| Model | Split | MAP@12 | NDCG@12 | Recall@12 | Coverage@12 | Novelty@12 (bits) | Best round |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| retriever order (no ranker) | val | 0.00992 | 0.01857 | 0.0303 | 0.73 % | 9.10 | – |
| lambdarank | val | 0.01894 ± 0.00008 | 0.02911 ± 0.00003 | 0.0390 ± 0.0002 | 2.22 % | 9.75 | 175–249 |
| **binary (chosen)** | val | **0.01995 ± 0.00007** | **0.03120 ± 0.00010** | **0.0430 ± 0.0002** | 2.16 % | 9.23 | 34–68 |
| binary, 39 features (version 1) | val | 0.01928 ± 0.00010 | 0.03006 ± 0.00010 | 0.0413 ± 0.0000 | 2.21 % | 10.09 | 27–67 |
| retriever order (no ranker) | test | 0.00824 | 0.01567 | 0.0261 | 0.72 % | 8.94 | – |
| **binary (chosen)** | test | **0.01778 ± 0.00003** | **0.02743 ± 0.00002** | **0.0378 ± 0.0000** | 2.13 % | 9.03 | 34–68 |
| binary, 39 features (version 1) | test | 0.01703 ± 0.00011 | 0.02631 ± 0.00011 | 0.0363 ± 0.0002 | 2.19 % | 9.83 | 27–67 |

Every model on the test week:

| Model | MAP@12 | NDCG@12 | Recall@12 | Coverage@12 |
| --- | ---: | ---: | ---: | ---: |
| popularity-recent-14d | 0.00710 | 0.01405 | 0.0250 | 0.011 % |
| two-tower, no customer ids (retrieval only) | 0.00802 ± 0.00019 | 0.01549 ± 0.00019 | 0.0261 ± 0.0004 | 0.73 % |
| itemitem-count-28d | 0.01298 | 0.02244 | 0.0356 | **11.1 %** |
| **two-tower + LightGBM ranker (binary, 18 features)** | **0.01778 ± 0.00003** | **0.02743 ± 0.00002** | **0.0378 ± 0.0000** | 2.13 % |

![Ranker feature importance](experiments/figures/ranker/feature_importance.png)

Share of the total gain per feature (how much each feature improved the trees), mean ± standard
deviation over the binary variant's 3 seeds.

What this shows:

- **It beats the item-item bar on MAP@12:** 0.01778 vs 0.01298 on the test week (+37 %), and every
  seed is above it. NDCG@12 is also higher (0.0274 vs 0.0224).
- **The ranker more than doubles the retriever's own order** (test MAP@12 0.00824 → 0.01778) using
  exactly the same 200 candidates, so the gain comes from the ordering, not from better candidates.
- **Fewer features rank better.** With 18 instead of 39 features, test MAP@12 rises from
  0.01703 ± 0.00011 to 0.01778 ± 0.00003 (+4.4 %), with every seed, exactly as the feature
  ablation measured. The features left out were item popularity and item age (the ranker was
  better without them), the category-affinity and price-fit features and three with zero gain
  (no clear effect).
- **`binary` beat `lambdarank`** again on validation MAP@12 (0.01995 vs 0.01894; the gap is about
  13× the seed spread). It also stops much earlier (34–68 rounds vs 175–249). Labels are very
  sparse (about 1.6 bought articles per 200 candidates), which may suit a per-row objective
  better **(guess)**. ADR-003 records this result.
- **Repeat purchases matter a lot.** "Days since this customer last bought this exact article"
  (23 % of the gain) and "units of this article they bought before" (11 %) are two of the top
  three features, and the ablation shows the ranker loses about half its MAP@12 without them.
  The EDA found repeats are only about 5 % of a week's purchases, but they come soon (median gap
  8 days), so "bought this a few days ago" is a strong signal for the few candidates where it
  applies **(guess)**.
- **The retriever's rank counts most** (`tt_rank` 30 % of the gain, `tt_score` 2 %). Both carry the
  same information, so the trees use mostly one of them **(guess)**. The fear from the ranker
  dataset (that the in-sample `tt_score` of the train week would mislead the model) does not show
  up in validation.
- **Validation is a bit kinder than test** (0.01995 vs 0.01778), the same pattern as every model
  above: the test week is one week further from the training data.
- **Coverage is low** (2.1 % of the catalogue in the top 12, item-item shows 11.1 %), and novelty
  fell from 9.83 to 9.03 bits with the smaller feature set: the ranker leans on the retriever,
  which already favours recent best sellers. The bandit layer is meant to widen this.

### Calibration (`make calibrate-ranker`)

The bandit layer needs a real "chance of buying" for each candidate, not only a good order. A
probability is **calibrated** when it can be read literally: among all candidates given about
0.4 %, about 0.4 % are really bought.

- **Fit:** isotonic regression (a step curve that never goes down) from the ranker's raw score to
  "bought or not", on every candidate of every validation buyer (72,019 customers, 14,403,800
  rows, 0.298 % bought). The curve has 262 points. Platt scaling (an S-shaped curve with two
  numbers) is fitted on the same rows as a comparison only.
- **Check:** the test week (68,984 customers, 13,796,800 rows, 0.275 % bought), which neither the
  ranker nor the curve has seen. Each number is given for every candidate and again for each
  customer's top 12 (the shown articles, 827,808 rows).
- **ECE** (expected calibration error): rows sorted by prediction and cut into 20 equal-size bins;
  the average gap between predicted and real rate, weighted by rows. 0 = perfect.
- **Spread:** the calibration has no randomness, so instead of seeds the test customers are drawn
  again with replacement 200 times (a customer's rows stay together); ± is the standard
  deviation over those resamples, brackets the 95 % interval.
- The curve never goes down, so the **order of the candidates and MAP@12 do not change**. Probabilities
  are kept between 0.001 % and 99.999 %.
- The curve is saved as JSON in its own MLflow run and linked from `ranker` version 2 with the tag
  `calibration_uri`; serving loads it with `load_calibration()`, which refuses a curve fitted for
  another ranker version. (Version 1 keeps its own curve.)

Results on the test week for `ranker` version 2 (real H&M data, one run on a Colab CPU runtime
with 8 cores: 111 seconds, peak memory 2.5 GB):

| Rows | Method | ECE | Brier | Log loss | Mean prediction | Real rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| every candidate | before (raw ranker) | 0.00519 ± 0.00002 | 0.002761 | 0.02072 | 0.794 % | 0.275 % |
| every candidate | Platt (comparison) | 0.00022 ± 0.00002 | 0.002729 | 0.01841 | 0.296 % | 0.275 % |
| every candidate | **isotonic (saved)** | **0.00024 ± 0.00002** | **0.002729** | **0.01841** | 0.298 % | 0.275 % |
| top 12 | before (raw ranker) | 0.01201 ± 0.00009 | 0.007903 | 0.04815 | 1.996 % | 0.795 % |
| top 12 | Platt (comparison) | 0.00140 ± 0.00010 | 0.007740 | 0.04320 | 0.889 % | 0.795 % |
| top 12 | **isotonic (saved)** | **0.00148 ± 0.00009** | **0.007741** | **0.04326** | 0.942 % | 0.795 % |

![Reliability diagram of the ranker before and after calibration](experiments/figures/ranker/reliability.png)

One dot per bin: average predicted chance (x) against the share really bought (y), both on a log
scale. Dots on the dashed diagonal are perfectly calibrated; grey bars are 95 % bootstrap intervals.

What this shows:

- **The raw ranker is over-confident by about 2.9×:** on average it predicts 0.794 % when 0.275 %
  is real (top 12: 2.00 % vs 0.80 %), and every "before" dot sits below the diagonal. The likely
  reason is that it learned only from train groups where the customer bought at least one
  candidate, which have more purchases than a normal week **(guess)**.
- **Isotonic calibration removes almost all of it:** test ECE 0.00519 → 0.00024 (21× smaller;
  95 % intervals 0.00515–0.00522 vs 0.00022–0.00028), and 0.01201 → 0.00148 on the top 12. Log loss
  drops by 11 % (0.02072 → 0.01841). Brier barely moves (0.002761 → 0.002729), because with so few
  purchases it is dominated by the bought rows, whose probability stays small either way **(guess)**.
- **Platt is about as good.** On every candidate the two are within each other's intervals
  (0.00022 vs 0.00024), and on the top 12 too (0.00140 vs 0.00148). Isotonic is kept, as planned;
  the difference is too small to matter for the bandit **(guess)**.
- **A little drift between weeks:** isotonic predicts 0.298 % on test where 0.275 % is real (8 %
  high; top 12: 18 % high), because fewer customers' candidates were bought in the test week than in
  the validation week (0.275 % vs 0.298 %). Refitting the curve on newer weeks will matter when the
  model is retrained.
- **What the probability means:** the groups only hold customers who bought something that week,
  so the number is "chance of buying this article, *given* the customer shops this week". That is
  the right scale for comparing articles for one customer (the bandit's job), but it is higher than
  a site-wide conversion rate.

## Bandit layer and off-policy evaluation

### Bandit on top of the ranker (`make bandit-replay`)

The bandit may change the **first 3 slots**, choosing them from the ranker's **top 20**. Its
starting guess is the calibrated probability, and it learns a correction from the two-tower
vectors. Full write-up: [`experiments/bandit-replay.md`](experiments/bandit-replay.md).

- **Rewards (simulated on real data):** a shown article scores 1 if the customer really bought
  it that week. That is known for every candidate, so each policy's **true value** on a week can
  be computed exactly (replay).
- **Choosing settings:** on the validation week only, learning on 75 % of its customers and
  scoring on the other 25 %, with 3 seeds. The chosen settings then learn on the whole
  validation week and are frozen for the test week.
- **Off-policy estimates:** a logged test week (the ranker with 20 % random slots, written to
  the impression log) is the only input to IPS, SNIPS, DM and DR. Intervals are 95 % bootstrap
  intervals over customers. A verdict of "better" or "worse" needs the interval to exclude 0 on
  every seed.

Test week, purchases in the first 3 slots per 1,000 customers, mean ± std over 3 seeds
(`ranker` version 2, `retriever` version 1; Colab CPU, 53 minutes, peak 2.3 GB):

| Policy | True value | Lift vs ranker (true) | DR estimate | DR lift | Verdict: replay / DR |
| --- | ---: | ---: | ---: | ---: | --- |
| ranker only | 44.66 | | 45.05 ± 0.33 | | |
| ε-greedy (ε = 0) | 43.49 ± 0.11 | -1.17 ± 0.11 | 43.61 ± 1.66 | -1.44 ± 1.35 | worse / no significant difference |
| **LinUCB (α = 0.01), registered** | 43.50 ± 0.24 | -1.16 ± 0.24 | 43.46 ± 2.27 | -1.59 ± 1.96 | worse / no significant difference |
| Linear TS (v = 0.01) | 43.34 ± 0.22 | -1.32 ± 0.22 | 43.24 ± 1.94 | -1.81 ± 1.67 | worse / no significant difference |

![Test-week value of each policy: true value and the four estimators, 95 % intervals](experiments/figures/bandit/replay.png)

What this shows:

- **No significant lift: the bandit costs about 2.6 to 3 % of the purchases in the first 3
  slots.** The true difference is below 0 for every policy on every seed. No tuned setting
  beat the ranker on the validation week either. More exploration lost more, and even ε = 0,
  which never explores, lost. So the learned correction itself is the problem, not the
  exploration. It mostly fits noise on top of a ranker that already uses the same two-tower
  signal **(guess)**.
- **The estimators work:** IPS, SNIPS and DR contain the true value in all 12 cases (4 policies
  × 3 seeds), and are within 0.4 per 1,000 of it on average. DM is 12 to 15 % too high, because
  the calibrated probabilities run high on the test week (see Calibration). DR corrects that.
- **Real logs would have said "no evidence of a lift", not "worse":** the DR intervals of the
  lift are about 4 times wider than the true ones, and include 0 on most seeds.
- `bandit-policy@staging` = LinUCB (α = 0.01, version 1), the best on the validation week, so
  serving and the simulated A/B test have a policy to load. These results do not support
  expecting it to beat the ranker on purchases. Its case would rest on what replay cannot
  measure: new articles and changing tastes.

## Simulated A/B

### Ranker only vs ranker + bandit (`make ab-test`)

**SIMULATED: no real traffic.** The shoppers are the 68,984 real test-week buyers, but every
click comes from the click simulator ([`experiments/click-simulator.md`](experiments/click-simulator.md)).
Each shopper is put in **control** (ranker only) or **treatment** (ranker + `bandit-policy@staging`,
which picks the first 3 of 12 slots from the ranker's top 20 and keeps learning from the clicks)
by a coin flip. The test runs 14 simulated days, with a 20 % chance of a visit per day
**(guess)**. Intervals treat the shopper as the unit: delta method for CTR and novelty,
bootstrap over shoppers for coverage. Full write-up:
[`experiments/ab-test.md`](experiments/ab-test.md).

Mean ± std over 3 seeds (`bandit-policy` version 2, `ranker` version 2; Colab CPU, 5 min 41 s,
peak 1.3 GB):

| Metric | Ranker only | Ranker + bandit | Lift | Verdict |
| --- | ---: | ---: | ---: | --- |
| CTR | 2.887 % ± 0.025 | 2.868 % ± 0.016 | −0.66 % ± 0.83 | no significant difference |
| Coverage | 78.90 % ± 1.39 | 78.12 % ± 0.78 | −0.96 % ± 2.76 | no significant difference |
| Novelty (bits) | 8.1351 ± 0.0002 | 8.1376 ± 0.0036 | +0.03 % ± 0.04 | no significant difference |

![Lift with 95 % intervals per seed, and CTR by day for both arms (SIMULATED)](experiments/figures/sim/ab_test.png)

What this shows:

- **No significant difference on any metric.** No interval excludes 0 the same way in all 3
  seeds. This matches the offline replay above.
- **The test could see a 2.4 % CTR lift** (80 % power, 5 % significance). It would need about
  47,000 shoppers per arm for 2 % and 187,000 per arm for 1 %; each arm had about 33,000.
- **The bandit did act:** about 25 % of its slots were not the ranker's own top 3, and it
  learnt from about 1.15 million shown articles per seed. Its swaps were about as good as the
  ranker's picks **(guess)**.
- The sample-ratio check passed on every seed (p = 0.034, 0.392, 0.953).
