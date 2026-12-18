# Load-test report: `POST /v1/recommend`

**Goal (PRD G1):** p95 < 100 ms at ≥ 50 requests per second on a laptop.

**Status:** met on made-up data of the real size (API in Docker, 4-core machine, §3).
**The real-model run is still to do** (Colab, §2). Until it is done, nothing here is a
measurement of the real models.

Reading the numbers: **p50** is the time half of the requests beat. **p95**: 95 of 100
requests were faster. **p99**: 99 of 100. Times are measured by Locust from sending the
request to receiving the last byte of the answer, so they include the HTTP layer and JSON.

## 1. How the test works

- `make load-test` (`src/shelfsense/perf/loadtest.py`, settings in `configs/loadtest.yaml`)
  runs Locust (`loadtest/locustfile.py`) against an API that is already running.
- Each simulated shopper asks for a home page (12 items) about once a second, at random
  moments (a Poisson arrival process). So 50 shoppers ≈ 50 requests per second.
- 80 % of requests are for known customers (5,000 sampled from Redis), 20 % for new
  visitors. The 20 % is a guess; the click simulator (#45) can refine it.
- 15 s unmeasured warm-up, then per rate a 5 s ramp-up and 60 s measured.
- A rate **passes** when p95 < 100 ms, it reached ≥ 95 % of the rate, at most 1 % of answers
  fell back to the popular list (a guess at "rare"), and there were no errors.
- The API runs as **one process** (one uvicorn worker), as in `docker/Dockerfile.api`.
  The live bandit, the rate limits and the latency log live in that process's memory.

## 2. Real models (Colab)

_To be filled from `load_test.json` after the Colab run.

| Rate (req/s) | Reached | p50 (ms) | p95 (ms) | p99 (ms) | Fallbacks | Errors | Verdict |
|---|---|---|---|---|---|---|---|
| 10 | | | | | | | — |
| 50 | | | | | | | |
| 100 | | | | | | | |

## 3. Made-up data of the real size (API in Docker)

**MADE-UP DATA.** 105,542 articles, 30,000 customers, 2 million transactions. The models
have the real shapes: 64-number two-tower vectors, exact FAISS search over every article,
a 224-tree LightGBM ranker with 18 features, LinUCB on the top 20. API in Docker
(`docker/Dockerfile.api`), Redis and MySQL on the same machine, Locust on the same
machine too (it competes for the same 4 CPU cores). Linux, 4 cores, 15.7 GB.

| Rate (req/s) | Reached | p50 (ms) | p95 (ms) | p99 (ms) | Fallbacks | Errors | Verdict |
|---|---|---|---|---|---|---|---|
| 10 | 10.2 | 16 | 24 | 28 | 0 % | 0 | — (below 50) |
| 50 | 47.9 | 19 | 38 | 53 | 0 % | 0 | **pass** |
| 100 | 94.8 | 43 | 130 | 180 | 4.9 % | 0 | fail |

Time per stage at 50 req/s, from the API's own histograms (p95 is estimated from the
histogram buckets, so it is only as precise as them):

| Stage | Budget p95 (design §7) | Mean (ms) | p95 (ms) |
|---|---|---|---|
| Feature fetch (Redis) | 5 | 1.0 | 2.5 |
| User tower | 10 | 3.7 | 9.0 |
| FAISS top-200 | 10 | 2.6 | 5.7 |
| Ranker on 200 rows | 25 | 8.4 | 14.7 |
| Bandit re-rank | 10 | 1.7 | 5.1 |

Every stage is within its budget at 50 req/s.

**At 100 req/s one process is not enough** on 4 cores shared with Locust: requests queue
up, 4.5 % hit the 80 ms time limit and get the popular list instead (0.4 % more when Redis
was slower than its 20 ms limit). The PRD only asks for 50 req/s. Going further would need
several API processes, which means moving the live bandit and the rate limits out of
process memory (into Redis). That is a design change for later, not part of this task.

No request got 429 at 95 req/s, so the rate limit guess from #42 (100 req/s, bursts of 200,
for the one storefront key) sits right at what one process can serve here.

## 4. What profiling found, and what changed

Measured with `cProfile` (one request at a time) and `py-spy` (the running API under load),
on the made-up data of §3.

| Finding | Change | Effect (one request) |
|---|---|---|
| Turning a customer's features into numbers ran many tiny Polars queries, one per column | One `select` for all columns (`retrieval/encoding.py`) | 8.4 ms → 1.6 ms |
| Building the ranker's number table ran one query + one join per column | One `select`, categories mapped with `replace_strict` (`ranking/train.py`) | 4.8 ms → 1.0 ms |
| Ranker rows were built with three eager joins | One lazy query (`ranking/features.py`) | 3.4 ms → 2.4 ms |
| A request past the time limit kept computing after the fallback was sent, taking CPU from the requests still waiting | The pipeline gets the deadline and stops at the next stage boundary (`serving/pipeline.py`) | fewer late requests under overload |
| The first load tests looked 4x too slow: every simulated shopper fired in the same instant each second | Random (Poisson) pauses in the locustfile | test fix, not an API fix |

The changed functions are also used in training. The numbers they produce are
**identical** to before: checked value by value on the full made-up feature tables and
4.4 million ranker rows, and by the existing training-serving test
(`tests/serving/test_pipeline.py`).

The models themselves were never the slow part: user tower 0.06 ms, FAISS 1.2 ms, LightGBM
0.3 ms per request (one at a time). Batching FAISS queries or ONNX for the user tower (ideas
in the issue) would save almost nothing, so they were not done.

Tried, and not kept: `uvloop` + `httptools` (faster event loop and HTTP parser) and one
thread per library (`OMP_NUM_THREADS=1`, `POLARS_MAX_THREADS=1`). Neither changed the
numbers beyond run-to-run noise.

## 5. How to repeat it

```bash
# API in Docker, with MLflow, MySQL and Redis filled (see docker/docker-compose.yml)
export SHELFSENSE_API_KEY=some-local-key
make mlflow-up db-up db-migrate seed-db redis-up load-redis api-up
uv sync --group loadtest
make load-test                                   # all rates, about 4 minutes
make load-test LOADTEST_ARGS="--rate 50 --run-seconds 20"   # one rate, shorter
```

The report is written to `data/reports/load_test.json` (and Locust's CSV files to
`data/reports/load_test/`).
