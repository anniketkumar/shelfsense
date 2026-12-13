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

The ranker re-orders each customer's 200 retriever candidates using 39 features per candidate
(the two-tower score and rank, repeat purchases of the same article, category match, prices,
recent sales, customer activity ...), built by `make ranker-dataset` from `retriever@staging`
version 1. The top 12 after re-ordering is the final list.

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
  **`ranker@staging`** version 1, tagged with the retriever version it was trained on.

Results (real H&M data, one run on a Colab CPU runtime with 8 cores: 12 minutes for all 6 models,
peak memory 6.3 GB). Mean ± standard deviation over 3 seeds; the retriever order has no randomness.
Same scored customers as every model above (val 72,019, test 68,984).

| Model | Split | MAP@12 | NDCG@12 | Recall@12 | Coverage@12 | Novelty@12 (bits) | Best round |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| retriever order (no ranker) | val | 0.00992 | 0.01857 | 0.0303 | 0.73 % | 9.10 | – |
| lambdarank | val | 0.01879 ± 0.00009 | 0.02889 ± 0.00002 | 0.0386 ± 0.0002 | 2.26 % | 10.14 | 129–199 |
| **binary (chosen)** | val | **0.01928 ± 0.00010** | **0.03006 ± 0.00010** | **0.0413 ± 0.0000** | 2.21 % | 10.09 | 27–67 |
| retriever order (no ranker) | test | 0.00824 | 0.01567 | 0.0261 | 0.72 % | 8.94 | – |
| **binary (chosen)** | test | **0.01703 ± 0.00011** | **0.02631 ± 0.00011** | **0.0363 ± 0.0002** | 2.19 % | 9.83 | 27–67 |

Every model on the test week:

| Model | MAP@12 | NDCG@12 | Recall@12 | Coverage@12 |
| --- | ---: | ---: | ---: | ---: |
| popularity-recent-14d | 0.00710 | 0.01405 | 0.0250 | 0.011 % |
| two-tower, no customer ids (retrieval only) | 0.00802 ± 0.00019 | 0.01549 ± 0.00019 | 0.0261 ± 0.0004 | 0.73 % |
| itemitem-count-28d | 0.01298 | 0.02244 | 0.0356 | **11.1 %** |
| **two-tower + LightGBM ranker (binary)** | **0.01703 ± 0.00011** | **0.02631 ± 0.00011** | **0.0363 ± 0.0002** | 2.19 % |

![Ranker feature importance](experiments/figures/ranker/feature_importance.png)

Share of the total gain per feature (how much each feature improved the trees), mean ± standard
deviation over the binary variant's 3 seeds.

What this shows:

- **It beats the item-item bar on MAP@12:** 0.01703 vs 0.01298 on the test week (+31 %), and every
  seed is above it (0.01694, 0.01715, 0.01700). NDCG@12 is also higher (0.0263 vs 0.0224).
- **The ranker roughly doubles the retriever's own order** (test MAP@12 0.00824 → 0.01703) using
  exactly the same 200 candidates, so the gain comes from the ordering, not from better candidates.
- **`binary` beat `lambdarank`** on validation MAP@12 (0.01928 vs 0.01879; the gap is about 5× the
  seed spread). It also stopped much earlier (27–67 rounds vs 129–199). Labels are very sparse
  (about 1.6 bought articles per 200 candidates), which may suit a per-row objective better
  **(guess)**. ADR-003 is updated with this result.
- **Repeat purchases matter a lot.** "Days since this customer last bought this exact article"
  (22 % of the gain) and "units of this article they bought before" (8 %) are two of the top
  three features. The EDA found repeats are only about 5 % of a week's purchases, but they come
  soon (median gap 8 days), so "bought this a few days ago" is a strong signal for the few
  candidates where it applies **(guess)**.
- **The retriever's rank counts, its raw score barely does** (`tt_rank` 28 %, `tt_score` 1 %).
  Both carry the same information, so the trees use mostly one of them **(guess)**. The fear from
  the ranker dataset (that the in-sample `tt_score` of the train week would mislead the model)
  does not show up in validation.
- **Three features add nothing** (`affinity_group`, `has_history`, `has_sales`: 0.0 %), and many
  others add under 0.5 %. The feature ablation experiment is the place to test removing them.
- **Fewer features rank better.** The feature ablation retrained this model without each feature
  group in turn. Dropping 21 of the 39 features (item popularity and item age, which hurt, plus
  groups with no clear effect) raises test MAP@12 from 0.01703 ± 0.00011 to 0.01778 ± 0.00003,
  with every seed. The repeat-purchase pair is worth about half of the score. Details:
  [`experiments/ranker-features.md`](experiments/ranker-features.md).
- **Validation is a bit kinder than test** (0.01928 vs 0.01703), the same pattern as every model
  above: the test week is one week further from the training data.
- **Coverage is low** (2.2 % of the catalogue in the top 12, item-item shows 11.1 %), because the
  candidates come from a retriever that already leans on recent best sellers. The bandit layer is
  meant to widen this.

### Calibration (`make calibrate-ranker`)

The bandit layer needs a real "chance of buying" for each candidate, not only a good order. A
probability is **calibrated** when it can be read literally: among all candidates given about
0.4 %, about 0.4 % are really bought.

- **Fit:** isotonic regression (a step curve that never goes down) from the ranker's raw score to
  "bought or not", on every candidate of every validation buyer (72,019 customers, 14,403,800
  rows, 0.298 % bought). The curve has 226 points. Platt scaling (an S-shaped curve with two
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
- The curve is saved as JSON in its own MLflow run and linked from `ranker` version 1 with the tag
  `calibration_uri`; serving loads it with `load_calibration()`, which refuses a curve fitted for
  another ranker version.

Results on the test week (real H&M data, one run on a Colab CPU runtime with 8 cores: 92 seconds,
peak memory 2.5 GB):

| Rows | Method | ECE | Brier | Log loss | Mean prediction | Real rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| every candidate | before (raw ranker) | 0.00460 ± 0.00002 | 0.002754 | 0.02037 | 0.735 % | 0.275 % |
| every candidate | Platt (comparison) | 0.00015 ± 0.00001 | 0.002730 | 0.01843 | 0.285 % | 0.275 % |
| every candidate | **isotonic (saved)** | **0.00017 ± 0.00001** | **0.002730** | **0.01842** | 0.286 % | 0.275 % |
| top 12 | before (raw ranker) | 0.00945 ± 0.00009 | 0.007608 | 0.04564 | 1.716 % | 0.771 % |
| top 12 | Platt (comparison) | 0.00113 ± 0.00009 | 0.007516 | 0.04211 | 0.777 % | 0.771 % |
| top 12 | **isotonic (saved)** | **0.00076 ± 0.00008** | **0.007512** | **0.04206** | 0.835 % | 0.771 % |

![Reliability diagram of the ranker before and after calibration](experiments/figures/ranker/reliability.png)

One dot per bin: average predicted chance (x) against the share really bought (y), both on a log
scale. Dots on the dashed diagonal are perfectly calibrated; grey bars are 95 % bootstrap intervals.

What this shows:

- **The raw ranker is over-confident by about 2.7×:** on average it predicts 0.735 % when 0.275 %
  is real (top 12: 1.72 % vs 0.77 %), and every "before" dot sits below the diagonal. The likely
  reason is that it learned only from train groups where the customer bought at least one
  candidate, which have more purchases than a normal week **(guess)**.
- **Isotonic calibration removes almost all of it:** test ECE 0.00460 → 0.00017 (27× smaller;
  95 % intervals 0.00457–0.00464 vs 0.00015–0.00020), and 0.00945 → 0.00076 on the top 12. Log loss
  drops by 10 % (0.02037 → 0.01842). Brier barely moves (0.002754 → 0.002730), because with so few
  purchases it is dominated by the bought rows, whose probability stays small either way **(guess)**.
- **Platt is about as good.** On every candidate the two are within each other's intervals; on the
  top 12 isotonic is a little better with equal-size bins (0.00076 vs 0.00113), but Platt is better
  with the textbook 10 equal-width bins (0.00025 vs 0.00069). Isotonic is kept, as planned; the
  difference is too small to matter for the bandit **(guess)**.
- **A little drift between weeks:** isotonic predicts 0.286 % on test where 0.275 % is real (4 %
  high; top 12: 8 % high), because fewer customers' candidates were bought in the test week than in
  the validation week (0.275 % vs 0.298 %). Refitting the curve on newer weeks will matter when the
  model is retrained.
- **What the probability means:** the groups only hold customers who bought something that week,
  so the number is "chance of buying this article, *given* the customer shops this week". That is
  the right scale for comparing articles for one customer (the bandit's job), but it is higher than
  a site-wide conversion rate.
