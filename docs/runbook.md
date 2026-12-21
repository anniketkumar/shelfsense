# On-call runbook

When something breaks, follow the steps for that incident instead of guessing. Every incident
has the same four parts:

1. **Symptoms**: what you see (an alert, a Grafana panel, a page that fails).
2. **Checks**: commands that tell you what is really wrong. Run them in order.
3. **Fix**: what to do once you know the cause.
4. **Rollback**: how to go back to the last version that worked, if the fix doesn't help or the
   problem started right after a change.

Automated fixes are out of scope: every step here is run by a person.

## Before you start

All commands are run from the repository root. The stack runs with Docker Compose
(`docker/docker-compose.yml`); every port is bound to `127.0.0.1` only.

| Service | Address | What it does |
|---|---|---|
| API | http://localhost:8000 (`/health`, `/ready`, `/metrics`, `/docs`) | Recommendations, catalogue, events, admin |
| Web app | http://localhost:3000 (`/api/health`) | Storefront and admin console (Next.js) |
| MySQL | localhost:3306 | Catalogue, impressions, events, experiments |
| Redis | localhost:6379 | Served features, purchase history, popular list, live bandit state |
| MLflow | http://localhost:5000 | Model registry (`@production` = what the API serves) |
| Prometheus | http://localhost:9090 | Metrics (scrapes the API every 15 s) |
| Pushgateway | http://localhost:9091 | Weekly drift numbers |
| Grafana | http://localhost:3001 | Dashboard **ShelfSense API** and the 4 alert rules |

The first three checks for any incident:

```bash
docker compose -f docker/docker-compose.yml ps          # which containers run, which are unhealthy
curl -s localhost:8000/ready                            # models / redis / mysql true or false, serving_mode
docker compose -f docker/docker-compose.yml logs --since 15m api | tail -n 50
```

`/ready` is the quickest summary. It answers 200 even when Redis or MySQL is down, because
recommendations still work without them (the popular list is served instead), so always read
the `checks` field, not only the status code:

```json
{"ready": true, "checks": {"models": true, "redis": false, "mysql": true}, "serving_mode": "normal"}
```

The API logs are JSON lines. Every response has an `X-Request-ID` header, and the same id is in
the log lines of that request, so you can find one bad request with
`docker compose -f docker/docker-compose.yml logs api | grep <request id>`.

### Which incident is it?

| What you see | Go to |
|---|---|
| Alert **Recommend p95 latency over 100 ms** | [1. High latency](#1-high-latency) |
| Alert **Fallback rate over 5%**, `/ready` says `"redis": false` | [2. Redis down](#2-redis-down) |
| Alert **Error rate over 1%**, `/ready` says `"mysql": false`, product pages fail | [3. MySQL down or slow queries](#3-mysql-down-or-slow-queries) |
| Clicks or add-to-carts drop right after `make promote` or `make retrain` | [4. Bad model promoted](#4-bad-model-promoted) |
| Alert **Data drift detected** | [5. Drift alert](#5-drift-alert) |
| The storefront or admin console shows an error page, `/api/health` fails | [6. Web app 5xx](#6-web-app-5xx) |

### Useful Prometheus queries

Paste these into Prometheus (http://localhost:9090/graph) or Grafana's Explore page.

```promql
# p95 latency of POST /v1/recommend, last 5 minutes
histogram_quantile(0.95, sum by (le) (rate(shelfsense_http_request_duration_seconds_bucket{route="/v1/recommend"}[5m])))

# p95 of each recommend stage (features, user_tower, retrieval, ranker, bandit)
histogram_quantile(0.95, sum by (le, stage) (rate(shelfsense_recommend_stage_duration_seconds_bucket[5m])))

# share of 5xx answers
sum(rate(shelfsense_http_requests_total{status=~"5.."}[5m])) / sum(rate(shelfsense_http_requests_total[5m]))

# fallbacks per second by reason (models_unavailable, redis_unavailable, timeout, error)
sum by (reason) (rate(shelfsense_recommend_fallbacks_total[5m]))

# which model versions each API process serves
shelfsense_model_version
```

---

## 1. High latency

**Symptoms**

- Alert **Recommend p95 latency over 100 ms** fires (p95 over 0.1 s for 5 minutes).
- Grafana panels **p95 latency, recommend** and **Latency per stage (p95)** go up.
- Often the **Fallback rate** goes up too: a request that takes longer than 80 ms
  (`recommend.timeout_ms` in `configs/serving.yaml`) gets the popular list with reason `timeout`.

**Checks**

1. Find the slow stage with the "p95 of each recommend stage" query above.
   - `features` slow: Redis is slow or far away. Run `docker compose -f docker/docker-compose.yml exec redis redis-cli --latency` (Ctrl+C to stop); more than a few ms is a Redis problem.
   - `retrieval` or `ranker` slow: the API is short of CPU, or a new model is bigger.
   - All stages slow at once: the machine is overloaded.
2. Look at CPU and memory per container: `docker stats --no-stream`.
3. Check the traffic: Grafana panel **Requests per second**. The load test (docs/load_test_report.md)
   passed up to 100 requests per second with 4 API processes on 8 cores; more traffic than that
   is expected to be slow.
4. Check whether a model changed just before the slowdown: `shelfsense_model_version` query
   above, or the admin console's Models page.

**Fix**

- Too much traffic or CPU: give the API more processes or a bigger machine. Set `API_WORKERS`
  (default 4, about one per core) and restart:
  `API_WORKERS=8 docker compose -f docker/docker-compose.yml up -d api`.
- Redis slow: see [2. Redis down](#2-redis-down) (checks part).
- Another program on the same machine uses the CPU (a training run, `make retrain`, a load test):
  stop it or run it at another time.

**Rollback**

- If the slowdown started right after a promotion or retrain, roll the models back as in
  [4. Bad model promoted](#4-bad-model-promoted).
- If it started right after a new API image, go back to the last released image:

  ```bash
  docker pull ghcr.io/anniketkumar/shelfsense-api:1.0.0       # the last version that worked
  docker tag ghcr.io/anniketkumar/shelfsense-api:1.0.0 shelfsense-api:local
  docker compose -f docker/docker-compose.yml up -d --no-build api
  curl -s localhost:8000/ready
  ```

  `--no-build` matters: without it Compose rebuilds `shelfsense-api:local` from the current code
  and the old image is replaced again.

---

## 2. Redis down

**Symptoms**

- Alert **Fallback rate over 5%** fires; Grafana panel **Fallback rate by reason** shows
  `redis_unavailable`.
- `/ready` says `"redis": false`.
- Everyone gets the same popular list (`policy: "fallback:popular"` in recommend answers).
  The API still answers, so the error rate does not go up.

**Checks**

1. Is the container running? `docker compose -f docker/docker-compose.yml ps redis`
2. Does it answer? `docker compose -f docker/docker-compose.yml exec redis redis-cli ping`
   (expect `PONG`).
3. Why did it stop? `docker compose -f docker/docker-compose.yml logs --tail 50 redis`
   (look for "OOM" or "out of memory").
4. Is the data there? `docker compose -f docker/docker-compose.yml exec redis redis-cli dbsize`.
   An empty Redis (0 or 1 keys) does **not** count as a fallback: the API still answers with the
   models, but treats every customer as a new visitor, so lists stop being personal and no alert
   fires. After any Redis restart, check this.

**Fix**

1. Start Redis: `make redis-up`.
2. Load the data again: `make load-redis`. **Redis has no Docker volume in this setup**, so a
   restarted Redis is always empty, and personal lists only come back after this step.
3. Check: `curl -s localhost:8000/ready` says `"redis": true`, `dbsize` shows thousands of keys,
   and the **Fallback rate** panel goes back to near 0 within a few minutes. The API reconnects by
   itself; it does not need a restart.

Good to know: the live bandit state (what the bandit learnt from feedback) is also kept in Redis,
so after a Redis restart the bandit starts again from the registered `bandit-policy@production`
model. Nothing else is lost; impressions and events are in MySQL.

**Rollback**

- If the problem started after `make load-redis` with new data (for example a new
  `PROCESSED_DIR`), load the previous data again: `make load-redis PROCESSED_DIR=<the previous folder>`.
- If a Redis image upgrade caused it, set the `image:` line of the `redis` service in
  `docker/docker-compose.yml` back to the old tag (`redis:8.12-alpine` in v1.0.0), then
  `make redis-up` and `make load-redis`.

---

## 3. MySQL down or slow queries

**Symptoms**

- Alert **Error rate over 1%** fires: the catalogue routes (`/v1/products...`, `/v1/catalogue`)
  and the admin experiments page answer **503** while MySQL is down.
- `/ready` says `"mysql": false`.
- Product pages and the admin console say the API could not be reached.
- Recommendations keep working. Impressions and events wait in memory and are written once
  MySQL is back.

**Checks**

1. Is the container running and healthy? `docker compose -f docker/docker-compose.yml ps mysql`
2. Why did it stop? `docker compose -f docker/docker-compose.yml logs --tail 50 mysql`
   (look for "disk full", "Out of memory", crash recovery messages).
3. Disk space: `docker system df` and `df -h`.
4. If MySQL runs but is slow, see what it is doing:

   ```bash
   docker compose -f docker/docker-compose.yml exec mysql \
     mysql -ushelfsense -p shelfsense -e "SHOW FULL PROCESSLIST;"
   ```

   (the password is `MYSQL_PASSWORD`, default `shelfsense`). Queries in state `Sending data`
   or `Locked` for many seconds are the slow ones. For one slow query, run `EXPLAIN <the query>`;
   `type: ALL` means a full table scan (a missing index). `make slow-queries` lists the
   slowest kinds of query since MySQL started ([`db_maintenance.md`](db_maintenance.md)).
5. Is the API dropping rows? `docker compose -f docker/docker-compose.yml logs api | grep -i dropped`.
   The API keeps up to 500,000 waiting rows (`logs.max_pending_rows`) and only drops new ones past that.

**Fix**

- Down: `make db-up`. The API reconnects by itself and writes the waiting rows.
- Disk full: free space (old Docker images: `docker image prune`), then `make db-up`. If the logs
  are what fills it, `make db-retention` moves rows older than 90 days out to Parquet.
- Slow query: if `EXPLAIN` shows a full scan on a route that has an index in `migrations/versions/`,
  check that all migrations ran: `uv run alembic current` should print the newest revision
  (`0003 (head)` in v1.0.0); if not, `make db-migrate`.
- One stuck query that blocks the others: `KILL <Id>;` with the Id from `SHOW FULL PROCESSLIST`.

**Rollback**

- If the problem started right after a new migration, undo that migration (one step back):

  ```bash
  uv run alembic downgrade -1
  uv run alembic current        # check which revision is applied now
  ```

  Then restart the API (`docker compose -f docker/docker-compose.yml restart api`). Downgrading a
  migration that created a table deletes that table and its rows, so take a copy first:
  `make db-backup` (the whole database; `make db-restore BACKUP=<file> YES=1` puts it back).
- If a MySQL image upgrade caused it, set the `image:` line of the `mysql` service back to
  `mysql:8.4` and run `make db-up`. The data is in the `mysql-data` volume, so it is kept.

---

## 4. Bad model promoted

**Symptoms**

- Right after `make promote` or `make retrain`: clicks or add-to-carts per request drop
  (admin console Overview, CTR chart), or recommendations look wrong (same items for everyone,
  items from the wrong category).
- `/ready` says `"models": false` and `"serving_mode": "popularity_only"`: the new models did not
  load, so every request gets the popular list (reason `models_unavailable`).
- The API logs say `Model loading failed; serving popularity lists only.`, followed by the reason,
  for example "ranker ... was trained on candidates of retriever ..." when the three models were
  not made for each other.

**Checks**

1. Which versions are served? `curl -s localhost:8000/metrics | grep shelfsense_model_version`,
   or the admin console's Models page.
2. Which versions did they replace? In MLflow (http://localhost:5000, Models), the served version
   of each model has the tag `production_previous_version`.
3. Did the retrain pass the gate? Look at `promoted` and the gate results in the last
   `retrain.json` (in `REPORT_DIR`).
4. Compare the test scores of the new and old versions (`make eval-check` shows the gate checks).

**Fix**

There is no quick fix for a bad model: roll back first, then find out what went wrong in the
training data or settings, retrain, and promote again with `make promote` or `make retrain`.

**Rollback**

The three models are made from each other, so roll back **all three** that were promoted
together (a retrain promotes all three), then restart the API, because it reads the aliases only
when it starts:

```bash
make rollback MODEL=retriever
make rollback MODEL=ranker
make rollback MODEL=bandit-policy
docker compose -f docker/docker-compose.yml restart api
curl -s localhost:8000/ready                                  # "models": true, "serving_mode": "normal"
curl -s localhost:8000/metrics | grep shelfsense_model_version   # the old versions
```

If only one model was promoted by hand (`make promote MODEL=ranker ...`), roll back only that one.
`make rollback` skips the eval gate (the old version already passed it), and running it again goes
back one more promotion.

---

## 5. Drift alert

**Symptoms**

- Alert **Data drift detected** fires right after the weekly `make drift-report`.
- Grafana panels **Drift share (last weekly report)** and **Drifted columns** show which
  columns changed: in the `requests` data (who visits: customer type, age, price level...) or in
  the `items` data (which product groups and colours are shown).

Drift alone is not an outage: the API works. It means this week's traffic looks different from
the weeks the models were trained on, so the models may get worse.

**Checks**

1. Open the report: `data/reports/drift/<end date>/requests.html` and `items.html` show each
   column, old vs new. `drift.json` next to them has the numbers.
2. Is it real, or a data problem? A column that is suddenly all empty, or far fewer `rows` than
   usual, points to a logging bug, not to customers changing. Check that impressions are being
   written (see [3. MySQL](#3-mysql-down-or-slow-queries), check 5).
3. Is quality dropping? Look at the CTR chart on the admin Overview page for the same week.
4. Was it a one-off event (a sale, a holiday)? Then it may go away by itself next week.

**Fix**

- Real change in customers or items, and quality is dropping: retrain on recent data:
  `make retrain` (it only promotes the new models if they pass the eval gate, and restarts the API).
- Logging bug: fix the bug, then run `make export-logs` and `make drift-report` again.
- One-off event and quality is fine: note it and wait for next week's report.

**Rollback**

- If the retrain made things worse, roll back the three models as in
  [4. Bad model promoted](#4-bad-model-promoted).
- The alert clears when the next report (`make drift-report`) finds no drift.

---

## 6. Web app 5xx

**Symptoms**

- The storefront or admin console shows the "Something went wrong" error page, or the browser
  gets a 500 or 502.
- `curl -s localhost:3000/api/health` does not answer `{"status":"ok"}`.
- The web app has no Prometheus metrics, so there is no Grafana alert for it: customers or a
  health check notice first.

**Checks**

1. Is the container running? `docker compose -f docker/docker-compose.yml ps web`
   (Docker's own healthcheck asks `/api/health` every 10 s).
2. What does it say? `docker compose -f docker/docker-compose.yml logs --tail 100 web`
   (look for stack traces and "ECONNREFUSED" or "fetch failed").
3. Is it the web app or the API behind it? `curl -s localhost:8000/ready`. If the API is down,
   follow the API incidents above; pages that need the API say it could not be reached instead
   of crashing, and the web app's own `/api/...` routes answer 502.
4. Did the settings change? The web server needs `SHELFSENSE_API_URL` (where the API is),
   `SHELFSENSE_API_KEY` and `SHELFSENSE_ADMIN_KEY` (the same keys the API has), and
   `SHELFSENSE_ADMIN_PASSWORD`. A wrong key makes the API answer 401 to the web server.

**Fix**

- Crashed or stuck: `docker compose -f docker/docker-compose.yml restart web`.
- Wrong setting: correct it under `environment:` of the `web` service in
  `docker/docker-compose.yml` (secrets come from `docker/.env`, never committed) and run
  `docker compose -f docker/docker-compose.yml up -d web`.
- A bug in a page: fix it, then `make web-up` (rebuilds the image).

**Rollback**

Go back to the last released web image:

```bash
docker pull ghcr.io/anniketkumar/shelfsense-web:1.0.0
docker tag ghcr.io/anniketkumar/shelfsense-web:1.0.0 shelfsense-web:local
docker compose -f docker/docker-compose.yml up -d --no-build web
curl -s localhost:3000/api/health
```

---

## After an incident

Write down, in the GitHub issue for the incident: what broke, when, how it was found, what fixed
it, and what would have caught it sooner (a new alert, a test). If a step in this runbook was
wrong or missing, fix this file in the same pull request as the code fix.

## Rollback test log

Each rollback was run once on 2026-12-19, on a test stack: MySQL and Redis in Docker, the API
started with `make serve` settings on the made-up sample data (`make retrain-sample`, run twice so
every model had a version 1 and a version 2).

| Rollback | What was done | Result |
|---|---|---|
| Models (incidents 1, 4, 5) | `make rollback` for retriever, ranker and bandit-policy, then restart the API | `/metrics` showed version 2 for all three before, version 1 after; `/ready` `"models": true` |
| Redis (incident 2) | Stopped Redis, then `make redis-up` and `make load-redis` | While down: `/ready` `"redis": false`, recommend answered `fallback:popular`, `redis_unavailable` counter +1. After: personal lists again, no API restart needed |
| MySQL (incident 3) | Stopped MySQL, then `make db-up`; `alembic downgrade -1`, then `make db-migrate` | While down: product route 503, recommend still 200. After: product route 200, the 6 impression rows served while down were written. Migration went 0003 → 0002 → 0003 |
| Images (incidents 1, 6) | `docker tag <old image> shelfsense-web:local`, `up -d --no-build web` | The container switched to the old image and `/api/health` answered from it. The test machine could not download from GHCR, so a small stand-in image was used instead of `shelfsense-web:1.0.0`; downloading the 1.0.0 images was checked at the v1.0.0 release |
