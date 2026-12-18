# ADR-003: LightGBM LambdaRank for the ranker

- **Status:** Accepted
- **Date:** 2026-12-11
- **Related:** [ADR-001](ADR-001-two-stage-retrieval-and-ranking.md), [design.md §7](../design.md#7-latency-budget), #24–#27

## Context

The ranker orders ~200 candidates per request. It needs to use mixed tabular features (two-tower score, category match, price delta, item recency, customer age bucket), score 200 rows in about 25 ms **(guess budget)**, train on a laptop or Colab, and be explainable in the eval report.

## Decision

Use **LightGBM** with the **`lambdarank`** objective. Training data is grouped by customer: each group is one customer's candidates, labelled 1 if bought in the target week. LambdaRank learns to put bought items near the top of each group, which matches how we score the system (NDCG@12, MAP@12). Early stopping uses validation NDCG@12. Scores are calibrated afterwards (#26) so the bandit gets click-probability-like inputs.

## Alternatives considered

- **LightGBM with a pointwise (binary) objective:** simpler, but optimises each row on its own instead of the order inside a list. Kept as a comparison in #25 if time allows.
- **XGBoost or CatBoost ranking:** similar gradient-boosted trees with ranking objectives. Likely similar quality **(guess)**; LightGBM is the plan's choice and is usually fast to train on large tabular data **(to verify)**.
- **A neural ranker (e.g. DLRM-style or a transformer):** more flexible, but slower to train and serve, harder to explain, and overkill for this feature set.

## Consequences

- **+** Fast to train and to predict on CPU; fits the 25 ms slice **(guess, measured in #44)**.
- **+** Feature importance and ablations (#27) are easy to show.
- **−** Raw LambdaRank scores are not probabilities, so a calibration step (#26) is required before the bandit uses them.
- **−** Labels from "bought next week" are sparse; many groups have no positive and are dropped.

## Update after training (#25)

Both objectives were trained with 3 seeds each on the same data (`docs/eval_report.md`, "Ranking").
The **binary** objective won on validation MAP@12 (0.01928 ± 0.00010 vs 0.01879 ± 0.00009 for
`lambdarank`) and is the registered `ranker@staging`; on the test week it scores MAP@12
0.01703 ± 0.00011. The rest of this decision stands: LightGBM, grouped candidates, early stopping on
validation NDCG@12, calibration in #26. `lambdarank` stays in `configs/ranker.yaml` as a variant, so
each retraining compares the two again.

## Update after the feature ablation (#27)

The ranker was retrained on 18 instead of 39 features (`docs/experiments/ranker-features.md`).
`binary` won again (validation MAP@12 0.01995 ± 0.00007 vs 0.01894 ± 0.00008 for `lambdarank`) and
is now `ranker@staging` version 2: test MAP@12 0.01778 ± 0.00003. Nothing else in this decision
changes.
