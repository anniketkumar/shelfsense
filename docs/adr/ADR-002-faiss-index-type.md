# ADR-002: FAISS index type for candidate retrieval (HNSW vs IVF vs Flat)

- **Status:** Accepted
- **Date:** 2026-12-13 (proposed 2026-12-11)
- **Related:** [ADR-001](ADR-001-two-stage-retrieval-and-ranking.md), [design.md §7](../design.md#7-latency-budget), #22, [eval report](../eval_report.md#faiss-index-make-build-index)

## Context

Retrieval ([ADR-001](ADR-001-two-stage-retrieval-and-ranking.md)) must find the ~200 nearest item vectors in 10 ms p95 **(guess budget)**. Checking every vector exactly ("flat" search) is the accurate reference but may be too slow. FAISS offers *approximate* indexes that skip most vectors and trade a little recall for speed. The two main options:

- **HNSW:** a layered graph of neighbours that search walks through (`m` links per vector, `ef_search` candidates kept while searching).
- **IVF (IVF-Flat):** groups vectors into `nlist` clusters and only searches the `nprobe` closest ones.

## Measurement

`make build-index` (`src/shelfsense/retrieval/index.py`) built every setting below on the article vectors of `retriever@staging` version 1 (105,542 articles, 64 numbers each, inner product) and searched for all 68,984 test-week buyers. Latency is one customer at a time on **one** CPU thread (like one API request), over 2,000 random buyers after a warm-up. Memory is the size of the saved index. One run on a Colab CPU runtime (8 cores, FAISS 1.16.1), 2 minutes in total.

| Index | Recall@200 vs Flat | Recall@200 (purchases) | p50 ms | p95 ms | p99 ms | Memory MB | Build s |
|---|---|---|---|---|---|---|---|
| **flat (chosen)** | **1.0000** | 0.1891 | 2.16 | **2.67** | 3.03 | **25.8** | 0.0 |
| hnsw m=16 ef_search=200 | 0.9861 | 0.1892 | 0.14 | 0.19 | 0.25 | 40.3 | 3.3 |
| hnsw m=16 ef_search=400 | 0.9983 | 0.1892 | 0.25 | 0.30 | 0.35 | 40.3 | 3.3 |
| hnsw m=16 ef_search=800 | 0.9999 | 0.1891 | 0.57 | 0.68 | 0.89 | 40.3 | 3.3 |
| hnsw m=32 ef_search=200 | 0.9889 | 0.1893 | 0.15 | 0.20 | 0.26 | 53.2 | 3.6 |
| hnsw m=32 ef_search=400 | 0.9987 | 0.1891 | 0.27 | 0.36 | 0.46 | 53.2 | 3.6 |
| hnsw m=32 ef_search=800 | 0.9999 | 0.1891 | 0.62 | 0.89 | 1.09 | 53.2 | 3.6 |
| ivf nlist=256 nprobe=8 | 0.9370 | 0.1865 | 0.07 | 0.08 | 0.09 | 26.6 | 0.2 |
| ivf nlist=256 nprobe=16 | 0.9875 | 0.1889 | 0.08 | 0.10 | 0.11 | 26.6 | 0.2 |
| ivf nlist=256 nprobe=32 | 0.9993 | 0.1892 | 0.12 | 0.14 | 0.15 | 26.6 | 0.2 |
| ivf nlist=256 nprobe=64 | 1.0000 | 0.1891 | 0.19 | 0.24 | 0.28 | 26.6 | 0.2 |
| ivf nlist=1024 nprobe=8 | 0.7703 | 0.1787 | 0.05 | 0.07 | 0.09 | 26.8 | 1.3 |
| ivf nlist=1024 nprobe=16 | 0.9313 | 0.1875 | 0.07 | 0.08 | 0.09 | 26.8 | 1.3 |
| ivf nlist=1024 nprobe=32 | 0.9894 | 0.1888 | 0.08 | 0.10 | 0.11 | 26.8 | 1.3 |
| ivf nlist=1024 nprobe=64 | 0.9996 | 0.1891 | 0.11 | 0.14 | 0.16 | 26.8 | 1.3 |

(All HNSW builds used `ef_construction=200`.) "Recall@200 (purchases)" is for information only and was not used to choose.

## Decision

**Use exact Flat search (`IndexFlatIP`)** for now.

Rule (set before the measurement): the setting with the highest Recall@200 vs Flat whose p95 fits the 10 ms budget; settings within 1 point of it **(guess threshold)** count as "as good", and the one using less memory wins, then the lower p95. All 15 settings fit the budget. Flat has perfect recall and the smallest index (25.8 MB), so it wins. Its p95 of 2.67 ms uses about a quarter of the budget.

## Alternatives considered

- **IVF-Flat, nlist=256, nprobe=32:** 0.9993 recall at 0.14 ms p95 (about 19× faster than Flat) for 0.8 MB more. The fallback if Flat gets too slow: it is one config change (`configs/retrieval.yaml`, `index:`) and `make build-index`.
- **HNSW:** similar speed to IVF here but 1.6 to 2× the memory and slower to build, and it needs `ef_search` ≥ 400 to reach 0.998 recall.
- **Other libraries (ScaNN, Annoy, a vector database):** not needed at this catalogue size; FAISS runs in-process with no extra service.

## Consequences

- **+** No recall is lost at the retrieval step: the candidates are exactly what the model scores highest.
- **+** Nothing to tune and no build step that can drift (Flat has no clusters or graph to train).
- **+** The index is saved with the retriever: an MLflow run `faiss-index-retriever-v<N>` holds `index.faiss` + `index.json` (article id of each row, retriever version), and the retriever's model version is tagged `faiss_index_uri`. Loading refuses an index built for a different retriever version.
- **−** Flat's time grows in step with the number of articles. At roughly 4× today's catalogue (~400k articles) it would reach the 10 ms budget **(guess: straight-line estimate from 2.67 ms, not measured)**. Then switch to IVF as above.
- **−** The milliseconds come from Colab's CPU, not from the machine the API will run on **(to re-measure in the serving load test)**. The recall columns do not depend on the machine.
- **−** The approximate indexes barely change recall against real purchases (0.1865 to 0.1893 for every setting with ≥ 0.93 recall vs Flat), so speed, not model quality, is what this choice trades.
