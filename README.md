# ShelfSense

[![CI](https://github.com/anniketkumar/shelfsense/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/anniketkumar/shelfsense/actions/workflows/ci.yml)

A production-style e-commerce recommender with a contextual-bandit re-ranking layer.

Version 1.0.0: the data pipeline, models, bandit, API, storefront and admin console work
together, and models reach production only through an eval gate.
See [`CHANGELOG.md`](CHANGELOG.md) for what is in each version.

## Live demo

**<https://shelfsense-6j7m.vercel.app>**: the storefront, and the admin console at `/admin` (password:
`shelfsense-demo`; it can only look, not change anything).

- **It is a made-up shop, smaller than the real data.** The H&M licence doesn't allow
  publishing their data or models trained on it, so the demo runs on 1,500 invented
  products and 4,000 invented customers, with small models trained on them the same way.
  Products have no photos. The demo's numbers say nothing about the real results in
  [`docs/eval_report.md`](docs/eval_report.md).
- **Waiting:** the API sleeps when nobody uses it (that keeps it free). The first visit
  after a quiet spell waits a few minutes while it starts (about 5 the first time);
  refresh and the recommendations appear. After that there is no wait.
- **It forgets:** MySQL and Redis run in memory next to the API, so clicks, the admin
  numbers and what the bandit learnt start from zero after each quiet spell.
- Pick a customer in the header to see their "Recommended for you" row change. Each click
  is logged and updates the bandit.
- How it is hosted, for free, and how to set it up: [`docs/deploy.md`](docs/deploy.md).

## Quick start

You need [git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/), `make` and, for the
last step, [Docker](https://docs.docker.com/get-started/get-docker/). Nothing needs the H&M
download: the commands below use the small made-up sample in `tests/fixtures/`.

```bash
git clone https://github.com/anniketkumar/shelfsense.git
cd shelfsense
make install       # Python 3.11, every package from uv.lock, the git hook
make data-sample   # the whole data pipeline on the sample -> data/sample/processed/
make test          # every test, including the models trained on the sample

# The released API image from the GitHub Container Registry
docker run --rm -d --name shelfsense-api -p 8000:8000 ghcr.io/anniketkumar/shelfsense-api:1.0.0
curl http://localhost:8000/health   # {"status":"ok"}
docker stop shelfsense-api
```

On its own the API container has no models, Redis or MySQL, so `/ready` says it is not
ready; `make api-up` starts it next to them. The full pipeline on the real data is the rest of
this README, from [Development](#development) on.

## Development

You need [uv](https://docs.astral.sh/uv/) and `make`. uv downloads Python 3.11 for you.

```bash
make install      # create .venv with the dev tools and set up the pre-commit git hook
make lint         # ruff: style and common mistakes
make typecheck    # mypy: type hints
make test         # pytest with a coverage report
make data         # rebuild all data from the raw H&M CSVs in data/raw/: ingest, validate, split
make ingest       # raw CSVs -> Parquet in data/processed/, then validate
make validate     # check the Parquet files against their data contracts
make split        # train / val / test by time (settings in configs/data.yaml)
make data-sample  # the same as `make data`, on a small made-up sample (no download needed)
make features     # user + item feature tables from data before each split boundary (after `make data`)
```

The `make` data targets call the `shelfsense` command, which `uv sync` installs.
Run `uv run shelfsense --help` to see every command and option, and change folders for one
run with, for example, `make data RAW_DIR=/content/raw PROCESSED_DIR=/content/processed`.

## Experiment tracking (MLflow)

Every training and evaluation run is logged to [MLflow](https://mlflow.org/) through
`shelfsense.tracking.start_run`, which records the params, metrics and artefacts plus the
git commit, any uncommitted changes, the `uv.lock` hash and the hash of the raw H&M CSVs
(`raw_snapshot.json`, written by `make ingest`). You need
[Docker](https://docs.docker.com/get-started/get-docker/) for the server.

```bash
make mlflow-up    # start the MLflow server; open http://localhost:5000
make mlflow-down  # stop it (logged runs are kept in a Docker volume)
```

Scripts log to `$MLFLOW_TRACKING_URI` if it is set, otherwise to `http://localhost:5000`.

## Baselines

```bash
make baseline-popularity  # global + recent-window best sellers, scored on val and test
```

Settings are in `configs/baselines.yaml`; results go to MLflow (experiment `baselines`) and
`data/reports/popularity.json`. The numbers are in [`docs/eval_report.md`](docs/eval_report.md).

## Retrieval model (PyTorch)

`src/shelfsense/retrieval/model.py` holds the two-tower model (settings in
`configs/retrieval.yaml`). `uv sync` installs the small CPU-only build of PyTorch. On a GPU
machine such as Colab, install the CUDA build instead:

```bash
uv sync --frozen --no-group cpu --group gpu
```

## FAISS index

```bash
make build-index  # benchmark Flat / HNSW / IVF on retriever@staging, save the chosen index
```

Settings are in `configs/retrieval.yaml` (`index:`). The chosen index is saved in an MLflow
run and the retriever's model version is tagged with where it is (`faiss_index_uri`), so the
index always matches the model that made its vectors. The table and the choice are in
[ADR-002](docs/adr/ADR-002-faiss-index-type.md).

## Ranker training data

```bash
make ranker-dataset  # retriever@staging candidates + "bought it" labels + features
```

One group per customer and week: the 200 candidates of `retriever@staging`, a label (1 = bought
in the target week) and the user, item and cross features (two-tower score, category match,
price delta, repeat purchase). Train / val / test use the feature snapshots of `make features`,
so nothing from the target week reaches a feature. Output goes to `data/processed/ranker/`,
group sizes and label counts to `data/reports/ranker_dataset.json`. Settings are in
`configs/ranker.yaml`.

## Ranker (LightGBM)

```bash
make train-ranker  # LightGBM lambdarank vs binary, 3 seeds each, register ranker@staging
```

Trains on the train groups with early stopping on validation NDCG@12 (a tie goes to the later
round), picks the variant with the best mean validation MAP@12, scores it once on the test
week next to the retriever's own order, and registers the best seed as `ranker@staging` with
its `ranker_features.json` (feature order and category codes). Scores go to
`data/reports/ranker.json`, the feature importance chart to
`data/reports/ranker_feature_importance.png`. Settings are in `configs/ranker.yaml` (`train:`).

## Model card

[`docs/model_card.md`](docs/model_card.md): what the served models are for, the data, scores
for new and returning customers, limitations and popularity bias. The per-segment scores come
from:

```bash
make segment-eval  # score ranker@production, its retriever order and popularity per segment
```

It trains nothing: it scores the test week once for returning customers (bought before) and
once for new ones, logs one run to the MLflow experiment `model-card`, and writes
`data/reports/segments.json`. `ALIAS=staging` scores the staging ranker instead.

## Bandit policies

```bash
make bandit-regret  # ε-greedy vs LinUCB vs Linear TS in a made-up world, 3 seeds
```

`src/shelfsense/bandit/policies.py` holds the three exploration policies behind one interface:
`select(context, candidates)` fills the first slots and returns each pick's propensity (the
chance the policy had of choosing it), `update(context, item_features, reward)` learns from
feedback. `make bandit-regret` checks them in a made-up world where the best item is known and
writes `data/reports/bandit_regret.json` and `data/reports/bandit_regret.png`. Settings are in
`configs/bandit.yaml` (`regret:`). Results: [`docs/experiments/bandit-policies.md`](docs/experiments/bandit-policies.md).

## Impression log

```bash
make validate-impressions  # check data/logs/impressions (or IMPRESSIONS_DIR=...)
```

Every served slate is logged with what off-policy evaluation needs later: `request_id`, `ts`,
`policy`, `policy_version`, the `context`, all `candidates`, the `chosen` items and, for each
slot, the `propensity` of the chosen item plus the full `slot_probabilities`.
`src/shelfsense/bandit/impressions.py` writes the log as Parquet part files
(`ImpressionLog`), reads it back (`read_impressions`) and checks it against a pandera
contract on both ends: among other things, each slot's probabilities must add up to 1 and the
logged propensity must match the chosen item's probability. `to_slot_rows` turns it into one
row per shown item, the shape of the MySQL `impressions` table.

## Off-policy evaluation

```bash
make ope-synthetic  # IPS vs SNIPS vs DM vs DR in a made-up world with a known answer, 3 seeds
```

Off-policy evaluation (OPE) estimates how a new policy would have done using only the logs of
the old one. `src/shelfsense/ope/estimators.py` has four estimators that all take a
`LoggedData` (shown action, reward, propensity, the new policy's probabilities and, for DM and
DR, a reward model's guesses): `ips`, `snips`, `direct_method` and `doubly_robust`.
`src/shelfsense/ope/ci.py` adds a 95% bootstrap confidence interval to any of them
(`bootstrap_ci`). `make ope-synthetic` checks them in a made-up world where the true value is
known and writes `data/reports/ope_synthetic.json`. Settings are in `configs/ope.yaml`
(`synthetic:`). Results: [`docs/experiments/ope-synthetic.md`](docs/experiments/ope-synthetic.md).

```bash
make obp-reference  # obp's numbers on the Open Bandit Dataset (own Python 3.10 environment)
make ope-obd        # ours on the same data; fails if any number differs from obp's
```

`make obp-reference` and `make ope-obd` check the estimators against the `obp` library on real
logged data, the Open Bandit Dataset (OBD). obp only installs on Python 3.8 to 3.10, so
`scripts/obp_reference/run_obp.py` runs it in a separate throwaway environment (`uv run
--python 3.10`, packages from `scripts/obp_reference/requirements.txt`) and saves its numbers to
`data/reports/obp_reference.json`; `src/shelfsense/ope/obd.py` then runs ours on the same CSV
files and writes `data/reports/ope_obd.json`. Without `OBD_DIR` both use the 10,000-row sample
that ships inside obp; set `OBD_DIR=path/to/open_bandit_dataset` for the full data. Settings
are in `configs/ope.yaml` (`obd:`). Results: [`docs/experiments/ope_obd.md`](docs/experiments/ope_obd.md).

## Bandit on top of the ranker

```bash
make bandit-replay  # tune on val, replay + IPS/SNIPS/DM/DR on test, register bandit-policy@staging
```

`src/shelfsense/bandit/replay.py` lets the bandit choose the first 3 slots from the ranker's
top 20. Its starting guess for each article is the calibrated ranker probability, and it learns
a correction from features made of the customer's and the article's two-tower vectors. Rewards
come from real H&M purchases (a shown article scores 1 if the customer bought it that week),
so the exact value of any policy on a week is known (**replay**). Each policy's settings are
tuned on the val week; on the test week the replay value of every policy is compared with the
ranker alone, and the same values are estimated with IPS, SNIPS, DM and DR from a logged week
(the ranker with 20 % random exploration, written to an impression log). The best policy is
registered as `bandit-policy@staging`. Needs `ranker@staging` (calibrated) and
`retriever@staging` in MLflow; writes `data/reports/bandit_replay.json` and
`data/reports/bandit_replay.png`. Settings are in `configs/bandit.yaml` (`replay:`). Results: [`docs/experiments/bandit-replay.md`](docs/experiments/bandit-replay.md).

## Click simulator (simulated shoppers)

```bash
make sim-check  # train the truth model, build the simulated shoppers, check their clicks (3 seeds)
```

There is no real traffic, so online comparisons use **simulated** shoppers
(`src/shelfsense/sim/click_model.py`). The shoppers, articles and candidate lists are real
(the test week); only the clicks are made up. What a shopper likes comes from a *truth* model
the served system never sees: a second LightGBM model trained on the val week's purchases and
calibrated on the test week. A click needs the shopper to look at the slot (less likely further
down the page: position bias) and to like the article (the truth model's odds, times a factor,
plus personal taste no model can see). `sim-check` scores four simple pages (best possible,
ranker@staging, two-tower order, random) and checks that the click rate is believable, falls
from slot to slot, and orders the pages correctly. Needs `ranker@staging` (calibrated) in
MLflow and the ranker data; saves the world to `PROCESSED_DIR/sim/world.npz` and writes
`data/reports/sim_check.json`. Every parameter, and why, is in `configs/sim.yaml` (`click:`).
Every number it produces is labelled **simulated**. Results:
[`docs/experiments/click-simulator.md`](docs/experiments/click-simulator.md).

```bash
make ab-test  # simulated A/B test: ranker only vs ranker + bandit, 14 days, 3 seeds
```

`make ab-test` splits the simulated shoppers 50/50 into ranker only and ranker +
`bandit-policy@staging`, the way the API builds pages. The bandit keeps learning from the
simulated clicks. It reports CTR, coverage and novelty per arm with 95 % intervals and
p-values, a sample-ratio check and a power analysis (the smallest lift the test can detect).
Needs the world from `make sim-check`, `bandit-policy@staging` and `retriever@staging`; writes
`data/reports/ab_test.json` and `ab_test.png`. Settings are in `configs/sim.yaml` (`ab:`).
Every number is **simulated**. Results: [`docs/experiments/ab-test.md`](docs/experiments/ab-test.md).

```bash
make db-up db-migrate   # MySQL with the tables (once)
make save-experiments   # A/B + OPE results into MySQL's experiments table
make simulate           # or all three steps: sim-check, ab-test, save-experiments
```

`make save-experiments` reads `data/reports/ab_test.json` and the OPE estimates in
`docs/experiments/bandit_replay.json` and writes one `experiments` row per arm (control =
ranker only, treatment = ranker + bandit), which the admin console reads through
`GET /v1/admin/experiments`. Each row's `results` holds the arm's simulated CTR and its
IPS, SNIPS, DM and DR estimates, each the mean over the 3 seeds with a 95 % interval. Every
row is checked against the API's `ExperimentResults` schema first; if one fails, nothing is
written. Running it again replaces the rows.

## API

```bash
export SHELFSENSE_API_KEY=change-me   # the key every /v1 call must send (any secret string)
make serve  # start the API on http://localhost:8000; interactive docs at /docs
```

`src/shelfsense/serving/` is the FastAPI service. Its contract is
[`docs/openapi.yaml`](docs/openapi.yaml): the request and response models in
`serving/schemas.py` are checked against that file by `tests/serving/test_contract.py`, so the
two cannot drift apart. It answers these routes:

- `GET /health` returns `{"status": "ok"}` whenever the process is running.
- `GET /ready` returns 503 while the models load and 200 once they are loaded. If loading
  fails, it still returns 200 with `serving_mode: popularity_only`. Redis and MySQL are reported
  in `checks` but never make the API "not ready".

At startup the API loads, in the background, the models named in `configs/serving.yaml` from the
MLflow registry by alias (`retriever@staging` with its FAISS index, `ranker@staging` with its
calibration, `bandit-policy@staging`), checks they were made with each other's versions, and
sends one made-up request through all of them (the warm-up). Only then does `/ready` say
`models: true`. To serve another version, move the alias in MLflow and restart the API. MLflow
is read from `$MLFLOW_TRACKING_URI` (default `http://localhost:5000`, see `make mlflow-up`).

### API key and limits

Every `/v1/*` route needs the `X-API-Key` header, which must equal the `SHELFSENSE_API_KEY`
environment variable (the admin routes use their own key, below). Only the Next.js server knows
the key; the browser never sees it. `/health` and `/ready` need no key.

```bash
curl -X POST localhost:8000/v1/recommend -H 'Content-Type: application/json' \
  -H "X-API-Key: $SHELFSENSE_API_KEY" -d '{"k": 12, "context": {"ts": "2026-12-11T09:30:00Z", "channel": "web"}}'
```

| Answer | When |
| --- | --- |
| 401 | the key is missing or wrong, or `SHELFSENSE_API_KEY` is not set (the API stays locked) |
| 429 + `Retry-After` | over the rate limit: 100 requests/s per key with bursts of 200 (admin key: 5/s, bursts of 20), or more than 10 wrong keys a minute from one address |
| 413 | a request body over 64 KB |
| 422 | a field over its limit, for example `k` above 50 or more than 50 events |

The numbers are in `security:` of `configs/serving.yaml` (guesses until the load test). The
limits are kept in the API's memory, which fits the single API process. CORS allows only the web
app's origin, `SHELFSENSE_ALLOWED_ORIGINS` (comma-separated, default `http://localhost:3000`),
and never the key header. `serving/security.py` explains how it works.

### Recommendations (`POST /v1/recommend`)

To get real recommendations, the API also needs Redis (customer features) and MySQL (product
cards). The whole local setup, once the data, features and models exist:

```bash
make db-up && make db-migrate && make seed-db   # MySQL: products + customers
make redis-up && make load-redis                # Redis: features, purchase history, popular list
make serve
```

`make load-redis` copies one feature snapshot (`feature_store.snapshot` in
`configs/serving.yaml`, the newest one by default) into Redis at `$SHELFSENSE_REDIS_URL`
(default `redis://127.0.0.1:6379/0`, the Docker container). Redis keeps nothing after a restart,
so run it again after `make redis-up`.

For each request, `serving/pipeline.py` turns the customer's features into a vector, asks FAISS
for the 200 closest articles, scores them with the ranker (built with the same code that built
its training data), calibrates the scores, and lets the bandit pick the first slots. A visitor
with no `customer_id`, or one Redis doesn't know, gets the popular list as candidates instead
(cold start), scored the same way.

If something goes wrong the answer is still a list, the popular one, with
`policy: "fallback:popular"` and every model version `null`: when the models failed to load,
when Redis is down or slower than `recommend.redis_timeout_ms`, when the whole request would
take longer than `recommend.timeout_ms`, or when the pipeline raises. Only right after startup,
before the API has read Redis and MySQL even once, does it answer 503; it keeps retrying in the
background.

The tests in `tests/serving/` use an in-memory stand-in for Redis (fakeredis). One test,
`tests/serving/test_recommend_stack.py`, runs the same steps against a real Redis and MySQL; it
is skipped unless `SHELFSENSE_TEST_REDIS_URL` and `SHELFSENSE_TEST_DATABASE_URL` are set. CI runs
it in the `api-stack` job, after `docker compose up redis mysql`.

### Feedback (`POST /v1/feedback`)

Feedback closes the loop: a reward from 0 to 1 for one item of a served list
(`request_id` + `product_id`) teaches the bandit, so the next lists change.

```bash
curl -X POST localhost:8000/v1/feedback -H 'content-type: application/json' -H "X-API-Key: $SHELFSENSE_API_KEY" \
  -d '{"request_id": "<request_id from /v1/recommend>", "product_id": "0706016001", "reward": 1.0}'
```

It answers 204 (learnt), 404 (no such list, or the item wasn't in it; lists are remembered for
`feedback.impression_ttl_hours`) or 503 (Redis down; send it again). The same item of the same
list is learnt once: a repeated click adds nothing, a click followed by an add-to-cart is learnt
as the add-to-cart. `serving/live_bandit.py` explains the maths.

The bandit learns in the API's memory and is copied to Redis (`bandit:{policy_version}`) every
`feedback.save_seconds` and at shutdown; after a restart the API continues from that copy. A
new policy version starts fresh from MLflow. Every feedback call is also written to the reward
log, Parquet parts in `data/logs/rewards/` (`feedback.reward_log_dir`), with what was actually
learnt. The storefront doesn't call `/v1/feedback`: it sends click / add-to-cart events to
`/v1/events` (below), which turns them into rewards with `feedback.click_reward` (0.2, a guess)
and `feedback.add_to_cart_reward` (1.0) and learns them the same way.

### Storefront events (`POST /v1/events`)

```bash
curl -X POST localhost:8000/v1/events -H 'Content-Type: application/json' -H "X-API-Key: $SHELFSENSE_API_KEY" \
  -d '{"events": [{"request_id": "<request_id from /v1/recommend>", "product_id": "0706016001", "type": "click"}]}'
```

Up to 50 events per call (`click` or `add_to_cart`, optional browser time `ts`). It always
answers 202 straight away; then each event is queued for the MySQL `events` table and learnt by
the bandit like feedback. An event the bandit can't learn (list too old, Redis down) is still
stored, and counted in the API's `event_outcomes`.

### Catalogue (`GET /v1/products`, `GET /v1/customers/demo`)

| Route | What it returns | Answered from |
| --- | --- | --- |
| `GET /v1/products?category=&q=&page=&page_size=` | one page, newest first, with `total` | MySQL |
| `GET /v1/products/trending?k=12` | best sellers, best first (the popular list) | memory (no models needed) |
| `GET /v1/products/{id}` | one product (404 if unknown) | MySQL |
| `GET /v1/products/{id}/similar?k=8` | nearest items in the item tower's space | memory (needs the models) |
| `GET /v1/customers/demo` | the demo customers for the switcher | MySQL |

`q` matches every word typed as the start of a word in the name (`knit swe` finds "Knit
sweater"), using MySQL's FULLTEXT index. MySQL down or slower than `catalogue.timeout_ms`:
these routes answer 503, recommendations carry on. `make db-migrate` adds the
`(category, created_at)` index the category pages read from.

### Impression and event logs (MySQL)

Every list the API serves, the popular fallback included, is written to the MySQL
`impressions` table: one row per shown item with its rank, score, propensity, exploration flag
and `policy_version` (`linucb:v1`, or `fallback:popular`). Storefront events from `/v1/events`
go to `events` the same way. The admin console reads these tables.

No request waits for MySQL. A request only adds its rows to a list in memory; a background task
(`serving/log_writer.py`) writes the waiting rows every `logs.flush_seconds` (or once
`logs.batch_rows` are waiting) in one transaction. If MySQL is down, the rows are kept and
tried again every `logs.retry_seconds`; only above `logs.max_pending_rows` are new rows dropped
(and counted). What is still waiting at shutdown is written then. A `customer_id` that isn't in
`customers` is stored as empty (NULL), and each new `session_id` gets a `sessions` row.

Off-policy evaluation reads Parquet, not the live database:

```bash
make export-logs                                    # all rows -> data/logs/export/
make export-logs EXPORT_ARGS="--since 2026-12-01 --until 2026-12-08"   # one week (UTC)
```

This writes `impressions/` and `events/` (Parquet parts, read in chunks so memory stays flat)
and `export.json` (row counts and the window). `shelfsense.db.export.join_rewards` puts them
back together: each shown item with its reward (the best of its events, 0 if none).


### Admin (`GET /v1/admin/...`)

The admin console's numbers. Every admin route needs the `X-Admin-Key` header, which must
equal the `SHELFSENSE_ADMIN_KEY` environment variable (only the Next.js server knows it). A
missing or wrong key gets 401; if the variable is not set, every admin request gets 401.

```bash
export SHELFSENSE_ADMIN_KEY=change-me   # before `make serve`
curl 'localhost:8000/v1/admin/kpis?window=24h' -H 'X-Admin-Key: change-me'
```

| Route | What it returns | Answered from |
| --- | --- | --- |
| `GET /v1/admin/kpis?window=1h\|24h\|7d\|30d` | CTR by policy, exploration share, catalogue coverage, p95 latency of `/v1/recommend` | MySQL aggregates + memory |
| `GET /v1/admin/experiments` | every row of the `experiments` table, newest first | MySQL |
| `GET /v1/admin/models` | the registered model versions the API loaded, and when each got its alias | memory (read from MLflow at startup) |

A click counts once per shown item (clicking twice is still one click), and add-to-carts are not
clicks. Counting a long window reads every impression in it (about 11 s for 30 days of 3 million
made-up impressions), so each window's answer is kept for `admin.refresh_seconds` and then
refreshed in the background; `generated_at` says when it was counted. Only the very first request
of a window waits for MySQL (up to `admin.timeout_ms`, then 503). The p95 latency is kept in
memory, so it starts again from nothing when the API restarts. `make db-migrate` adds the index
the KPIs read from.

### Monitoring (Prometheus + Grafana)

```bash
make serve API_HOST=0.0.0.0   # or make api-up for the API in Docker
make grafana-up               # Prometheus + Grafana; open http://localhost:3001
```

Prometheus reads the API's `GET /metrics` every 15 s (`serving/metrics.py` lists the numbers).
Grafana loads the **ShelfSense API** dashboard (`docker/grafana/dashboards/shelfsense-api.json`)
at startup, so there is nothing to click or import. It is for on-call (the admin console is for
business users) and shows requests per second, error rate, fallback rate, exploration share, and
p95 latency for the whole request and for each stage (features, user tower, retrieval, ranker,
bandit). The **API** menu at the top picks `make serve` (`shelfsense-api`) or `make api-up`
(`shelfsense-api-docker`). You can look without logging in; to edit, log in as `admin` with
`GRAFANA_ADMIN_PASSWORD` (default `admin`), then export the JSON over that file.
`tests/serving/test_grafana_dashboard.py` checks the dashboard only uses metric names the API
reports.

![The ShelfSense API dashboard in Grafana](docs/figures/grafana-dashboard.png)

_Made-up traffic against the small test models on a laptop-sized container, not real numbers._

**Alerts.** Grafana also loads four alert rules
(`docker/grafana/provisioning/alerting/shelfsense-alerts.yml`) and checks them every minute.
See them under **Alerting > Alert rules**:

| Alert | Fires when |
|---|---|
| Recommend p95 latency over 100 ms | p95 of `POST /v1/recommend` over 100 ms for 5 minutes |
| Error rate over 1% | more than 1% of answers are 5xx, for 5 minutes |
| Fallback rate over 5% | more than 5% of recommendations came from the popular list, for 5 minutes |
| Data drift detected | the last weekly drift report found drift (`shelfsense_drift_detected`) |

Alerts show in Grafana only; sending them to email, Slack or a pager is not set up. No traffic
means no alert. To check the rules really fire, `make alert-drill` pushes made-up numbers that
break all four (under the job `shelfsense-alert-drill`, so they can't be mistaken for real
ones), waits until Grafana shows every alert firing (about 7 minutes), then removes them.

What to do when an alert fires (or something else breaks) is in the on-call runbook,
[`docs/runbook.md`](docs/runbook.md): symptoms, checks, fix and rollback for six incidents.

### Weekly drift report (Evidently)

Models learn from the past, so they slowly get worse when shoppers or the item mix change.
Once a week, compare the last 7 days of traffic with the last 4 weeks of training data:

```bash
make export-logs              # copy the impression log from MySQL to Parquet
make prometheus-up            # Prometheus + its Pushgateway (localhost:9091)
make drift-report             # Evidently reports + the summary pushed to Prometheus
```

Two comparisons, each an [Evidently](https://github.com/evidentlyai/evidently) data drift
report: **requests** (returning / new / anonymous visitor, age bucket, purchase days, average
price, online share) and **items** (product group, colour, price). Evidently picks each
column's test (distance for big samples, a statistical test for small ones). The **drift
share** is the share of columns that moved; at 0.5 or more the comparison counts as drifted
(`configs/drift.yaml`). The reports go to `data/reports/drift/<last day>/` (`requests.html`,
`items.html`, `drift.json`), and the Grafana dashboard shows the drift share and each column's
score (`shelfsense_drift_*` metrics). Before there is real traffic, try it on the real H&M test
week: `make drift-report DRIFT_ARGS="--current-split test"`. The report only says *when* to
look; retraining is a separate step ([Retraining](#retraining)).

## Database (MySQL)

MySQL 8 is the system of record for the online side: the catalogue, customers, sessions, and
the impressions and events the API logs (schema in
[`docs/design.md`](docs/design.md#33-mysql-schema-online-system-of-record)). The tables are
SQLAlchemy models in `src/shelfsense/db/models.py`, created by the
[Alembic](https://alembic.sqlalchemy.org/) migrations in `migrations/`. You need Docker.

```bash
make db-up       # start MySQL on localhost:3306 (rows are kept in a Docker volume)
make db-migrate  # create or update the tables (alembic upgrade head)
make seed-db     # load products + customers from PROCESSED_DIR and pick the demo customers
```

The commands connect to `$SHELFSENSE_DATABASE_URL`, by default
`mysql+pymysql://shelfsense:shelfsense@127.0.0.1:3306/shelfsense` (the Docker container, with a
local-only password). `uv run alembic downgrade -1` undoes the last migration. `make seed-db` can
be run again at any time: it updates rows instead of adding copies. Settings (number of demo
customers, their made-up names, the price scale) are in `configs/db.yaml`.

Upkeep, explained in [`docs/db_maintenance.md`](docs/db_maintenance.md) (with a slow-query review):

```bash
make db-retention                       # move impressions + events older than 90 days to Parquet
make db-backup                          # dump the database to data/backups/ (keeps the newest 7)
make db-restore BACKUP=<file> YES=1     # load a backup back (replaces the tables)
make slow-queries                       # the slowest kinds of query in MySQL's slow-query log
```

The database tests in `tests/db/` need a MySQL server. They are skipped unless
`SHELFSENSE_TEST_DATABASE_URL` is set (a server URL with no database name, for a user that may
create databases); CI runs them in the `mysql-migrations` job against a MySQL service container.

## Web app (Next.js)

The storefront and admin console live in `web/`: Next.js (App Router) with TypeScript,
Tailwind CSS, ESLint, Prettier and Vitest. For now it has only a placeholder home page and
`GET /api/health`; the pages come next. You need [Node.js](https://nodejs.org/) 22 or newer.

```bash
make web-install  # npm ci in web/ (once, and after package-lock.json changes)
make web-dev      # live-reloading app on http://localhost:3000
make web-check    # lint, format check, type check, tests and a production build (same as CI)
make web-up       # the production build in Docker (docker/Dockerfile.web) on port 3000
```

The admin console (`/admin`) asks for one password, the `SHELFSENSE_ADMIN_PASSWORD`
environment variable of the web app. Without it, every `/admin` page sends you to
`/admin/login`; a login lasts 8 hours or until "Log out". If the variable is not set, nobody
can log in. There is only this one password (no user accounts).

```bash
export SHELFSENSE_ADMIN_PASSWORD=change-me   # before `make web-dev` or `make web-up`
```

The models page (`/admin/models`) shows which registered version of each model the API
serves and when it was promoted. To serve another version, see
[Promotion and rollback](#promotion-and-rollback).

Its "View in MLflow" links open `SHELFSENSE_MLFLOW_URL` (default `http://localhost:5000`).

The colours, the font (Poppins) and the box rounding are set once in `web/src/app/globals.css`;
Tailwind turns them into classes such as `bg-navy` and `rounded-box`.

## Promotion and rollback

Training registers every new model version as `@staging`. The API serves `@production`
(`configs/serving.yaml`), so a version only reaches customers when it is promoted, and
promoting to `@production` first passes the **eval gate** (`configs/release.yaml`): the test
score its training run logged in MLflow must beat the model's baseline and must not be lower
than the score of the version being replaced (1 % slack for seed noise).

| Model | Test score checked | Baseline it must beat |
|---|---|---|
| retriever | Recall@200 | 0.1748 (popularity) |
| ranker | MAP@12 | 0.01298 (item-item) |
| bandit-policy | purchases per request in the top 3 slots (replay) | none (ADR-004) |

```bash
make eval-check                       # the gate on every @staging version; moves nothing
make promote MODEL=ranker VERSION=3   # MODEL: retriever, ranker or bandit-policy
make rollback MODEL=ranker            # back to the version that @production replaced
```

Restart the API after either command (`docker compose -f docker/docker-compose.yml restart
api`); it reads the aliases only when it starts. `make rollback` skips the gate, because the
older version already passed it, and it can be run again to go back one more promotion.
For v1.0.0 it was tested once on the real registry: ranker@production went from version 2
back to version 1, then version 2 was promoted again.
The API also refuses to start if the three models it loads were not made for each other
(for example a ranker trained on another retriever version), so promote or roll back the
models that belong together.

## Retraining

`make retrain` retrains every model in one go and only lets the new versions reach customers
if they pass the eval gate:

1. **Rebuild and retrain** on `PROCESSED_DIR`: features, retriever, FAISS index, ranker data,
   ranker, calibration, bandit policy. Each step registers a new `@staging` version, as when
   run on its own. If a step fails, the retrain stops and nothing is promoted.
2. **Check** that the three new versions load together, exactly as the API would load them.
3. **Eval gate** (the same one as `make promote`, see above) on each new version.
4. **Promote all three, or none.** The models are made from each other (the ranker learns
   from the retriever's candidates), so if one fails the gate, none moves and the API keeps
   serving what it has. A failed gate is not an error: the command still exits with 0.
5. **Reload the API** if one is running at `API_URL`: `RELOAD_CMD` restarts it (default
   `docker compose -f docker/docker-compose.yml restart api`), then the retrain waits until
   `/ready` says the models are loaded and checks on `/metrics` that it serves the new
   versions. With no API running, it loads them when it next starts.

The scores, the gate's verdicts and what happened go to `data/reports/retrain.json`.

```bash
make retrain                      # the real data in data/processed (as long as all training steps)
make retrain RELOAD_CMD=          # promote, but don't restart the API
make retrain-sample               # the made-up sample with tiny settings (configs/sample/), ~1 min
```

`make retrain-sample` needs no Docker: it keeps its own MLflow registry in
`data/sample/mlflow.db`. Its gate (`configs/sample/release.yaml`) has no baselines, because the
real ones are H&M scores; a new version only has to score at least as well as the one it
replaces. If a promoted set misbehaves, `make rollback MODEL=<name>` for each of the three
models puts the previous set back.

## Releases

Releases follow [Semantic Versioning](https://semver.org/). Pushing a tag such as `v1.0.0`
starts `.github/workflows/release.yml`, which builds the API and web app images, pushes them
to the GitHub Container Registry as `ghcr.io/anniketkumar/shelfsense-api` and
`ghcr.io/anniketkumar/shelfsense-web` (tags `1.0.0`, `1.0` and `latest`), and creates the
GitHub Release with that version's notes from [`CHANGELOG.md`](CHANGELOG.md).

## Acknowledgements

Claude Code was used to assist with code writing and code review.
