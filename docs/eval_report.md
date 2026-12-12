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

### Bars for the next models (on the test week)

| What | Baseline to beat | Source of the target |
| --- | --- | --- |
| Final list (ranker), MAP@12 | > 0.00710 (popularity-recent-14d) | PRD: beat popularity, then item-item |
| Retrieval, Recall@200 | ≥ 0.350 (2 × 0.1748) | PRD: Recall@200 ≥ 2× the popularity baseline |
