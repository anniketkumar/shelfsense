# Load-test report: `POST /v1/recommend`

**Goal (PRD G1):** p95 < 100 ms at ≥ 50 requests per second on a laptop.

**Status:** with the real models, **one API process fails** the goal (p95 120 ms at
50 req/s, §2.1), so the API now runs as several processes (§2.2). **With 4 processes the
goal is met** with the real models: p95 44 ms at 50 req/s (§2.3). At 100 req/s p95 is
91 ms, but 2.8 % of answers fell back to the popular list, more than the 1 % allowed
(a guess), so that rate counts as a fail. On made-up data of the real size it passes (§3).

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
- §3 and §2.1 run the API as **one process** (one uvicorn worker); §2.2 onwards uses several.
  (In §3 and §2.1 the live bandit, the rate limits and the latency log live in that one process.)

## 2. Real models (Colab)

Colab CPU machine: 8 cores, 51 GB. API, Redis, MySQL and Locust all on that machine.
Models from the MLflow registry: retriever@staging, ranker@staging (v2),
bandit-policy@staging (v2, LinUCB alpha 0.01).

### 2.1 One API process: fails

| Rate (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Fallbacks | Errors | Verdict |
|---|---|---|---|---|---|---|
| 10 | | 48 | | 0.17 % | 0 | — (below 50) |
| 50 | 51 | 120 | 140 | 7.7 % | 0 | **fail** |
| 100 | | 260 | | 80.8 % | 2 (no answer) | fail |

Mean time per stage at 10 req/s: features 1.5 ms, user tower 5.0, FAISS 2.1, ranker 13.9,
bandit 1.9 ms (about twice the made-up data in §3; the real ranker is bigger). At 50 req/s
every stage takes about twice as long again: the requests queue for the one process.
Limiting PyTorch, MKL and Polars to one thread each did not help (p95 130 ms at 50 req/s).
So one process saturates at roughly 40 req/s on this machine.

### 2.2 What changed: several API processes

Uvicorn starts `WEB_CONCURRENCY` processes (4 in `docker/Dockerfile.api` and compose,
`API_WORKERS` to change it). The operating system hands each new connection to one of
them. Each process loads its own copy of the models (about 1 GB each, a **guess**).
Things that lived in one process's memory had to change:

* **Live bandit.** Each process learns from its own feedback. Every save (5 s) it adds
  what it learnt since the last save to the shared Redis hash `bandit:{version}` inside a
  Redis transaction (WATCH/MULTI, retried if another process wrote in between), then
  takes the merged total back. LinUCB's state is sums (A, b, counts), so adding the parts
  gives exactly what one process would have learnt; between saves a process does not yet
  see the others' last 5 s.
* **Reward log.** Each process writes its own Parquet part files; a new part claims its
  file name with exclusive create, so two processes never write the same file.
* **Prometheus metrics.** With `PROMETHEUS_MULTIPROC_DIR` set, every process writes its
  numbers to that folder and `/metrics` adds them up, whichever process answers.
* **Rate limits** stay per process: N processes allow up to N times the configured rate.
  Splitting the limit evenly gave 429s, because one client keeps its connection open and
  stays on one process.
* **Admin latency p95 and KPI cache** stay per process: the admin page shows the p95 of
  whichever process answered. Prometheus has the combined numbers.

### 2.3 Four API processes

Same Colab machine, `WEB_CONCURRENCY=4`, 60 s measured per rate:

| Rate (req/s) | Reached | p50 (ms) | p95 (ms) | p99 (ms) | Fallbacks | Errors | Verdict |
|---|---|---|---|---|---|---|---|
| 10 | 10.1 | 25 | 35 | 41 | 0 % | 0 | — (below 50) |
| 50 | 48.0 | 27 | 44 | 59 | 0 % | 0 | **pass** |
| 100 | 96.1 | 38 | 91 | 120 | 2.84 % | 0 | fail (fallbacks over 1 %) |

The 50 req/s target is met with room to spare (p95 44 ms instead of 120 ms with one
process). At 100 req/s, twice the target, the 8 cores are shared by 4 API processes,
Redis, MySQL and Locust; 2.8 % of requests hit the 80 ms time limit and got the popular
list instead. A machine with more cores (or Locust on another machine) would likely do
better, but that is a guess and was not tested.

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
was slower than its 20 ms limit).

The same made-up data with **3 API processes** (uvicorn started directly, not in Docker,
same 4-core machine, 30 s per rate):

| Rate (req/s) | Reached | p50 (ms) | p95 (ms) | p99 (ms) | Fallbacks | Errors | Verdict |
|---|---|---|---|---|---|---|---|
| 10 | 10.0 | 14 | 19 | 22 | 0 % | 0 | — (below 50) |
| 50 | 49.3 | 15 | 25 | 33 | 0 % | 0 | **pass** |
| 100 | 98.4 | 20 | 47 | 72 | 0.13 % | 0 | pass |

The shared bandit state in Redis kept growing during the run (118,524 updates), so the
processes did merge what they learnt.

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
