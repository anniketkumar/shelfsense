# ADR-002: FAISS HNSW vs IVF for candidate retrieval

- **Status:** Proposed (decided by the FAISS benchmark in #22)
- **Date:** 2026-12-11
- **Related:** [ADR-001](ADR-001-two-stage-retrieval-and-ranking.md), [design.md §7](../design.md#7-latency-budget), #22

## Context

Retrieval ([ADR-001](ADR-001-two-stage-retrieval-and-ranking.md)) must find the ~200 nearest item vectors in 10 ms p95 **(guess budget)**. Checking every vector exactly ("flat" search) is the accurate reference but may be too slow. FAISS offers *approximate* indexes that skip most vectors and trade a little recall for speed. The two main options:

- **HNSW:** a layered graph of neighbours that search walks through. Usually high recall at low latency, but uses more memory and is slower to build **(to verify in #22)**.
- **IVF (IVF-Flat):** groups vectors into clusters and only searches the closest few (`nprobe`). Less memory and fast to build; recall depends on `nprobe` **(to verify in #22)**.

## Decision

**Not decided yet.** #22 builds Flat, HNSW and IVF-Flat on the trained item vectors and measures:

| Index | Recall@200 vs Flat | p95 query latency | Memory | Build time |
|---|---|---|---|---|
| Flat (reference) | 1.00 | to measure | to measure | to measure |
| HNSW | to measure | to measure | to measure | to measure |
| IVF-Flat | to measure | to measure | to measure | to measure |

Rule for choosing: the index with the highest Recall@200 whose p95 latency fits the 10 ms budget. If both fit and recall is within 1 point **(guess threshold)**, pick the one that uses less memory. If Flat itself fits the budget on our catalogue size, consider keeping Flat.

## Alternatives considered

- **Flat (exact) search:** the baseline in the table above, not ruled out.
- **Other libraries (ScaNN, Annoy, a vector database):** not needed at this catalogue size; FAISS is the plan's choice and runs in-process with no extra service.

## Consequences

- **+** The choice will rest on our own measured numbers, not on general claims.
- **−** Until #22, code must not depend on one index type; `retrieval/index.py` builds either one from config.
