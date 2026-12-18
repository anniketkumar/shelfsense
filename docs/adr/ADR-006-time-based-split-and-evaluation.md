# ADR-006: Time-based split and evaluation protocol

- **Status:** Accepted
- **Date:** 2026-12-11
- **Related:** [design.md §4](../design.md#4-train-validation-and-test-split), #12, #15, #17, #18

## Context

A recommender always predicts the *future* from the *past*. If offline evaluation lets the model see the future, offline scores look great and then collapse in real use. We need one fixed protocol so every model (baselines, retrieval, ranker) is compared fairly.

## Decision

**Split by time, never at random:**

- **Train:** all transactions up to the end of week T-2.
- **Validation:** week T-1, for early stopping and tuning.
- **Test:** the last week, used once per model for the final number.

**Features are computed only from data before each boundary** (popularity, recency, history). #12 adds a test that fails if any val/test row is earlier than its boundary.

**Metrics** (#15): MAP@12 and NDCG@12 for the final list (the PRD's main metrics), Recall@200 for retrieval, plus catalogue coverage and novelty. Every model is compared against the popularity (#17) and item-item (#18) baselines on the same split.

**Seeds:** each trained model is run with at least 3 seeds and reported as mean ± spread. When two checkpoints tie on the validation metric, the later epoch wins.

## Alternatives considered

- **Random split:** leaks the future (a September purchase in train, an August one in test), so offline numbers are inflated.
- **Leave-last-item-out per customer:** common in papers, but different customers' "last items" fall on different dates, so the model still sees global trends from after some test points.
- **Rolling multi-week backtests:** more robust, but costs several training runs per model. Could be added later for the final model only.

## Consequences

- **+** Offline numbers are an honest estimate of next-week performance.
- **+** Every model and baseline is comparable on one split.
- **−** Only one test week, so results depend on that week's season and promotions; the seed spread does not capture this.
- **−** Customers with no purchases in the test week can't be scored and are left out of ranking metrics.
