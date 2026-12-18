# ADR-001: Two-stage retrieval and ranking instead of a single model

- **Status:** Accepted
- **Date:** 2026-12-11
- **Related:** [design.md §2](../design.md#2-architecture), [§7](../design.md#7-latency-budget), #20–#27

## Context

ShelfSense must pick 12 items for a shopper out of the whole H&M catalogue (about 100k articles **(to verify in #10)**) with p95 latency under 100 ms on a laptop (PRD goal G1). A model that looks carefully at every (customer, item) pair with rich features would be accurate but far too slow: it would have to score the whole catalogue on every request.

## Decision

Split the work into two stages:

1. **Retrieval:** a two-tower model turns the customer and every item into vectors in the same space. FAISS finds the ~200 item vectors closest to the customer's vector. This is cheap because item vectors are computed offline.
2. **Ranking:** a LightGBM ranker ([ADR-003](ADR-003-lightgbm-lambdarank-ranker.md)) scores only those ~200 candidates with richer features (customer × item crosses, recency, price) and orders them.

A contextual bandit then re-ranks the top slots for exploration (ADR-004, decided later).

## Alternatives considered

- **One ranker over the whole catalogue:** best possible ordering, but scoring ~100k rows per request is far beyond a 25 ms ranker budget **(guess, measured in #44)**.
- **Retrieval only (two-tower + FAISS, no ranker):** fast, but the two towers can't use features that mix customer and item, such as "same category as their last purchase".
- **Popularity or item-item co-occurrence only:** simple and strong on fashion data, but barely personal. Kept as baselines (#17, #18) that the two-stage system must beat.

## Consequences

- **+** Fits the latency budget: each stage gets a fixed slice (§7).
- **+** Each stage can be trained, evaluated and swapped on its own (Recall@200 for retrieval, NDCG@12 / MAP@12 for ranking).
- **+** This is the standard pattern for large-catalogue recommenders, which makes the project easy to explain.
- **−** Two models and an index to train, version and keep in sync. They are registered together in MLflow so a mismatched pair can't load (§8).
- **−** The ranker can never recover an item that retrieval missed, so retrieval recall caps the final quality.
