# EDA: what the H&M train data looks like

Exploratory analysis of the H&M transactions **train split**, to decide which baselines and
features are worth building first (issue #13).

- Notebook: [`notebooks/01_eda.ipynb`](../../notebooks/01_eda.ipynb)
- Every number below: [`eda_summary.json`](eda_summary.json)
- Reproduce: `make ingest`, `make split`, then `make eda` (about 100 s and 5.9 GB peak memory on
  a Colab CPU runtime)

Words marked **(guess)** are explanations the charts suggest but do not prove.

## 1. Data and method

| | Train split |
| --- | --- |
| Dates | 2018-09-20 to 2020-09-08 (720 days) |
| Transaction rows | 28,363,195 |
| Units sold (sum of `quantity`) | 31,292,772 |
| Customers who bought / in the customer table | 1,351,314 / 1,371,980 |
| Articles sold / in the catalogue | 102,967 / 105,542 |

- Only the train split is used. Val and test are kept for scoring, so looking at them to make
  design choices would leak. The one exception is section 7, which only counts cold-start
  customers and articles in the val week.
- "Sales" means **units**. Ingest merged identical rows into a `quantity` column.
- A "week" runs Wednesday to Tuesday, the same shape as the val and test weeks.
- Only aggregates are published here, as the H&M licence requires (see `docs/data_licences.md`).

## 2. Popularity long tail

![Units per article and share of units from the top articles](figures/eda/long_tail.png)

| | All train | Last 4 weeks |
| --- | --- | --- |
| Articles sold | 102,967 | 29,278 |
| Median units per article | 65 | 7 |
| Share of units from the top 1 % of articles | 18.6 % | 21.1 % |
| Share of units from the top 10 % | 60.7 % | 66.4 % |
| Share of units from the top 20 % | 79.1 % | 82.5 % |
| Gini coefficient (0 = equal, 1 = one article sells everything) | 0.76 | 0.78 |

- Sales follow the familiar "80/20" shape: the best-selling 20 % of articles get about 80 % of
  units.
- The long tail is long. 22,181 articles sold 10 units or fewer in two years, and 2,575
  catalogue articles never sold in train.
- In the last 4 weeks only 29,278 articles sold anything, and sales were slightly more
  concentrated. The *active* catalogue at any one time is much smaller than the full catalogue.

## 3. Customer activity

![Customers by number of shopping days](figures/eda/customer_activity.png)

- **32.9 %** of customers shopped on only **one day** in two years. The median is 3 shopping days
  (90th percentile: 17) and 9 units.
- Only **17.4 %** of customers bought anything in the last 4 weeks of train.
- So for many customers there is very little personal history, and a good non-personal fallback
  will carry a lot of weight.

## 4. Repeat buying

![Share of each week's purchases bought before](figures/eda/repeat_purchase.png)

![Days between two purchases of the same article](figures/eda/repeat_gap.png)

- **Same-day multiples:** 8.8 % of transaction rows have `quantity > 1`.
- **Coming back for the same article on a later day is rare.** Only 4.2 % of (customer, article)
  pairs were bought on two or more days. 27.6 % of customers did it at least once.
- **Per week:** about **5 %** of a week's (customer, article) purchases were articles the
  customer had bought before (4.95 % over the last 4 train weeks, 4.97 % in the last week).
  The low share in the first weeks is left-censoring: there was little history to repeat yet.
- **Repeats come soon:** the median gap is 8 days. 49 % of repeats happen within 7 days and
  71 % within 28 days. Short gaps could be size swaps or buying a second colour **(guess)**.

## 5. Seasonality

![Units sold per day](figures/eda/daily_sales.png)

![Average units per weekday](figures/eda/weekday_sales.png)

![Share of monthly units by product group](figures/eda/product_group_mix.png)

- **Weekly rhythm:** Saturday is the busiest day and Sunday the quietest, 1.25× apart.
  Wednesday to Saturday are all busy.
- **Yearly rhythm:** the 7-day average peaks in early summer (highest: 90,842 units/day around
  2019-06-25) and is lowest in December (24,494 around 2019-12-09). Both summers show the same
  rise.
- **One-day spikes:** some single days sell 2 to 4 times a normal day (largest: 198,622 units on
  2019-09-28). These are probably sales or campaign days **(guess)**.
- **Product mix moves with the season:** swimwear goes from 1 % of monthly units in winter to
  16 % in early summer, and upper-body garments go from 30 % (summer) to 50 % (autumn). Lower-body
  garments stay at 19 to 24 % all year. The last month (September 2020) only has 8 days.

## 6. How fast "popular" changes

![Share of a week's units covered by a top-100 list](figures/eda/popularity_drift.png)

![Share of a week's units from new articles](figures/eda/new_articles.png)

Measured over the last 52 train weeks, using only data from before each week:

- **Last week's top 100 covers 8.8 %** of the next week's units on average. **The all-history
  top 100 covers only 4.2 %.** Recent popularity is about twice as useful as long-run popularity.
- Even the best top-100 list covers under 12 % of a week. Popularity alone will not get far.
- **Top-12 overlap:** on average only 36 % of a week's 12 best sellers were also in the previous
  week's 12.
- **New articles:** 17 % of a week's units on average come from articles first sold in that week
  or the 3 weeks before. That rose to 29 % in the last train weeks (autumn launch) **(guess)**.
  About 680 new articles start selling each week (median).

## 7. Cold start (counting only)

| | Val week | Test week (from `split.json`) |
| --- | --- | --- |
| Customers with no train history | 7.5 % of 72,019 | 8.6 % of 68,984 |
| Articles sold but never sold in train | 913 | 1,424 |
| Share of val units from those articles | 5.2 % | not measured |

## 8. What this means for the next tasks

These are working conclusions to test in the next milestone, not results.

1. **Popularity baseline: use a short, recent window.** Last week's popularity clearly beats
   all-history popularity. The window length (1, 2 or 4 weeks) is worth tuning on val.
2. **"Buy it again" is a small candidate source.** At most about 5 % of a week's purchases are
   repeats, so it can't carry the model. Because most repeats happen within 4 weeks, it should
   only look back a few weeks. Worth testing as one candidate source next to others, not as the
   main one.
3. **Fallbacks matter.** A third of customers have one shopping day, and 7.5 to 8.6 % of
   val/test customers have no history at all. Every customer needs a sensible non-personal list.
4. **New articles need content features.** About 17 % of each week's sales come from articles
   that are at most 4 weeks old. Product type, colour and section should help the ranker and
   retrieval score them before they have much sales history.
5. **Train on recent data, or weight it.** Popularity and product mix both drift with the
   season, so the most recent weeks are likely the most useful **(guess, to check against
   models trained on the full history)**.
6. **Season and weekday features are cheap to add** (month, week of year, weekday), given the
   clear yearly and weekly rhythm.
