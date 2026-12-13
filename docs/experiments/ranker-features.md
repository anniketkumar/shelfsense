# Ranker feature ablation: which features actually help?

The ranker reads 39 features. If one group of them is taken away and the ranker is trained
again, does it get worse? (issue #27)

- Code: branch `exp/ranker-features` (an experiment branch, never merged):
  `src/shelfsense/ranking/ablation.py`, `configs/ablation_ranker.yaml`, `make ablate-ranker`
- Every number below: [`ranker_ablation.json`](ranker_ablation.json)
- MLflow: experiment `ranking-ablation`, one run per (setting, seed). Nothing was registered, so
  `ranker@staging` is unchanged.
- Run: Colab CPU (8 cores), 80 minutes for 48 models, peak memory 8.4 GB.

Words marked **(guess)** are explanations the numbers suggest but do not prove.

## 1. Short answer

**The ranker gets better with fewer features.** Dropping 21 of the 39 features (the "reduced"
setting) raises MAP@12 on both weeks, with every seed:

| | Features | Val MAP@12 | Test MAP@12 |
| --- | ---: | ---: | ---: |
| Baseline (= `ranker@staging`'s setup) | 39 | 0.01928 ± 0.00010 | 0.01703 ± 0.00011 |
| **Reduced** | **18** | **0.01995 ± 0.00007** | **0.01778 ± 0.00003** |
| Change, paired by seed | −21 | +0.00067 ± 0.00004 (+3.5 %) | +0.00075 ± 0.00011 (+4.4 %) |

Three findings are worth remembering:

1. **"Bought this exact article before" carries the ranker.** Without the two repeat-purchase
   features, val MAP@12 falls from 0.01928 to 0.01018, almost half.
2. **The item popularity and item age features make the ranker worse.** Taking them out
   *raises* val MAP@12 (+0.00046 and +0.00022, both above the noise level).
3. **The 10 category-affinity columns, `aff_match`, both price-fit features and the 3 features
   with zero gain add nothing measurable.**

## 2. What was compared

The model is the `binary` ranker, which won the main training run (`docs/eval_report.md`,
"Ranking"). Everything except the features is exactly as in `make train-ranker`: the same train
groups (6,732,400 rows), the same early stopping on the val groups with a bought candidate
(5,721,000 rows, a tie goes to the later round), the same LightGBM settings and seeds 0, 1 and 2.

Each of the 39 features is in exactly one of 10 groups:

| Group | Features | What they say |
| --- | --- | --- |
| retriever | `tt_score`, `tt_rank` | the two-tower retriever's score and rank for the pair |
| category_match | `aff_match` | share of the customer's past units in this article's product group |
| price_fit | `price_delta`, `price_ratio` | article price vs the customer's usual price |
| repeat_purchase | `user_item_units`, `days_since_user_item_purchase` | has the customer bought this exact article, and how long ago |
| customer_activity | `has_history`, `days_since_last_purchase`, `days_since_first_purchase`, `n_purchase_days`, `n_units`, `n_units_7d`, `n_units_28d`, `online_share` | how much and how recently the customer shops |
| customer_profile | `age_bucket`, `avg_price` | age and usual price level |
| customer_affinity | the 10 `aff_<group>` columns | share of the customer's units in each product group |
| item_attributes | `product_group_name`, `product_type_name`, `colour_group_name`, `affinity_group`, `price_bucket`, `median_price` | what the article is |
| item_popularity | `has_sales`, `units_7d`, `units_28d`, `units_total` | how well the article sells |
| item_age | `days_since_first_sale`, `days_since_last_sale` | how new the article is and how long since it last sold |

On top of the 10 groups there are 4 extra settings. Three drop one feature each: `price_ratio`,
`user_item_units` and `days_since_user_item_purchase`, the cross features added in #24 as
guesses. The fourth drops `affinity_group`, `has_history` and `has_sales` together, the three
features with 0 % of the gain in the main run.

**How a setting is judged.** Each model re-orders every val buyer's 200 candidates (72,019
customers), and the top 12 are scored like every other model. The change is measured **seed by
seed** (setting with seed 0 minus baseline with seed 0, and so on). The same seed means the same
random choices, so the gap shows the effect of the features rather than luck. The noise level is
the baseline's own spread over its seeds (0.00010 val MAP@12). The verdict rule is a project
choice, not a standard:

- mean change below −0.00010: the features **help** (keep them);
- between −0.00010 and +0.00010: **no clear effect**;
- above +0.00010: **removing helps**.

After the 14 single settings, the **reduced** setting drops everything that was not "helps", all
at once. This checks that features useless one at a time are not useful together. Only the
baseline and the reduced setting were scored on the test week, so test played no part in any
choice. "±" is the sample standard deviation over the 3 seeds.

## 3. Results on the val week (2020-09-09 to 09-15)

![Change in val MAP@12 without each feature group](figures/ranker/ablation.png)

| Left out | Dropped | Val MAP@12 | Change vs baseline | Verdict |
| --- | ---: | ---: | ---: | --- |
| repeat_purchase | 2 | 0.01018 ± 0.00012 | −0.00910 ± 0.00006 | helps |
| retriever | 2 | 0.01819 ± 0.00013 | −0.00109 ± 0.00006 | helps |
| `days_since_user_item_purchase` only | 1 | 0.01846 ± 0.00004 | −0.00082 ± 0.00014 | helps |
| item_attributes | 6 | 0.01884 ± 0.00021 | −0.00044 ± 0.00030 | helps |
| `user_item_units` only | 1 | 0.01906 ± 0.00013 | −0.00022 ± 0.00019 | helps |
| customer_activity | 8 | 0.01909 ± 0.00013 | −0.00019 ± 0.00005 | helps |
| customer_profile | 2 | 0.01918 ± 0.00013 | −0.00010 ± 0.00009 | helps (on the edge) |
| `price_ratio` only | 1 | 0.01919 ± 0.00003 | −0.00009 ± 0.00012 | no clear effect |
| customer_affinity | 10 | 0.01922 ± 0.00010 | −0.00006 ± 0.00001 | no clear effect |
| price_fit | 2 | 0.01923 ± 0.00011 | −0.00006 ± 0.00014 | no clear effect |
| category_match | 1 | 0.01924 ± 0.00009 | −0.00004 ± 0.00019 | no clear effect |
| zero-gain three | 3 | 0.01929 ± 0.00008 | +0.00000 ± 0.00010 | no clear effect |
| item_age | 2 | 0.01951 ± 0.00008 | +0.00022 ± 0.00015 | removing helps |
| item_popularity | 4 | 0.01974 ± 0.00009 | +0.00046 ± 0.00013 | removing helps |
| **reduced** | **21** | **0.01995 ± 0.00007** | **+0.00067 ± 0.00004** | **removing helps** |

- The baseline reproduces the main training run exactly (val 0.01928 ± 0.00010, test
  0.01703 ± 0.00011), so the ablation trains the same models as `make train-ranker`.
- The reduced setting keeps: `tt_score`, `tt_rank`, `user_item_units`,
  `days_since_user_item_purchase`, `age_bucket`, `avg_price`, the 7 customer-activity counts
  (all of customer_activity except `has_history`) and the 5 item attributes (all of
  item_attributes except `affinity_group`).

## 4. Test week (2020-09-16 to 09-22): baseline vs reduced

| Setting | MAP@12 | NDCG@12 | Recall@12 | Coverage@12 | Novelty@12 (bits) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline, 39 features | 0.01703 ± 0.00011 | 0.02631 ± 0.00011 | 0.0363 ± 0.0002 | 2.19 % | 9.83 |
| **Reduced, 18 features** | **0.01778 ± 0.00003** | **0.02743 ± 0.00002** | **0.0378 ± 0.0000** | 2.13 % | 9.03 |
| itemitem-count-28d (for reference) | 0.01298 | 0.02244 | 0.0356 | 11.1 % | |

The reduced model wins with every seed (test MAP@12 gaps +0.00082, +0.00061, +0.00080). It also
recommends slightly more popular articles: novelty drops from 9.83 to 9.03 bits, and coverage from
2.19 % to 2.13 %.

## 5. What the results mean

**Repeat purchases.** The two repeat features are worth more than everything else together.
`days_since_user_item_purchase` matters most on its own (−0.00082 without it), but each of the two
covers part of the other: dropping both costs −0.00910, far more than the two single drops added
up. The EDA found that repeats are only about 5 % of a week's purchases, but they come soon after
the first purchase. For the candidates where they apply, they are the strongest signal there is
**(guess)**.

**Retriever.** Without `tt_score` and `tt_rank` the ranker needs 300 to 400 trees instead of 30
to 70 and is still 6 % worse. The retriever's opinion is the best summary of "does this article
suit this customer" that the ranker has.

**Item popularity and item age hurt.** These are the only groups the ranker is better without.
One likely reason: the ranker learns from one week (the last train week) and is judged on the
next. What sold well in one week is a weaker hint for the next week, and the retriever already
knows what is recent and popular. So the trees may be over-fitting week-specific sales numbers
**(guess)**. The lower novelty of the reduced model fits this: without these columns it
recommends popular articles through `tt_rank` instead of through its own sales counts
**(guess)**.

**No clear effect.** The 10 `aff_<group>` columns, `aff_match`, `price_delta` and `price_ratio` do
nothing measurable. The product group of an article is already known from `product_group_name`
and `product_type_name`, and the retriever has seen the customer's history, so these columns
probably repeat information the model already has **(guess)**.

**Gain is not usefulness.** In the main run, `units_28d`, `units_7d` and `days_since_first_sale`
each had 4 to 7 % of the total gain, yet removing them helps. Feature importance shows how often
the trees *use* a feature, not whether the model would be worse without it.

**Limit.** The val week is used twice: for early stopping and for the verdicts. That is why the
reduced setting was also scored on the test week, which was never used for a choice. It wins
there too.

## 6. Decision and follow-ups

- **Done: the 21 features of the reduced setting were removed** (`dataset.drop_features` in
  `configs/ranker.yaml`). `make ranker-dataset`, `make train-ranker` and `make calibrate-ranker`
  were run again: `ranker@staging` is now version 2 with 18 features, test MAP@12
  0.01778 ± 0.00003, the same as the reduced setting here (`docs/eval_report.md`, "Ranking").
  Serving has fewer features to build.
- `customer_profile` only just counts as "helps" (−0.00010 ± 0.00009). It stays for now. It is the
  first candidate if a later ablation needs to go further.
- Possible follow-ups, none planned yet:
  - A second ablation on the reduced set, to check whether any of the 18 can still go.
  - Popularity features that compare a week to its own average (for example `units_7d` divided
    by `units_28d`), which may generalise across weeks better than raw counts **(guess)**.
