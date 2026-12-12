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
