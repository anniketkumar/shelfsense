# Changelog

All notable changes to ShelfSense are listed here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Public demo
- A public demo on free hosting: the web app on Vercel, and the API with MySQL and Redis
  as one Google Cloud Run service (`docker/demo/cloudrun/`, `docs/deploy.md`); the
  `Demo image` workflow publishes `ghcr.io/<owner>/shelfsense-demo`. `docker/demo/compose.yml`
  runs the same demo on any server with Docker.
- `shelfsense demo-world` / `make demo-world` writes a made-up shop in the H&M file format,
  and `docker/Dockerfile.demo` trains small models on it, so the demo publishes no H&M data.

### Monitoring
- Weekly drift report: `shelfsense drift-report` / `make drift-report` compares the last 7 days
  of requests and shown items with the last 4 training weeks using Evidently, writes HTML
  reports + `drift.json`, and pushes `shelfsense_drift_*` metrics to a new Pushgateway service
  that Prometheus reads. Two new Grafana panels show the drift share and each column's score.
- One-command retraining: `shelfsense retrain` / `make retrain` rebuilds the features, retrains
  every model, promotes the three new versions together only if all pass the eval gate, and
  restarts a running API. `make retrain-sample` runs it on the made-up sample.
- Grafana alert rules, loaded at startup: recommend p95 over 100 ms for 5 minutes, 5xx error
  rate over 1%, fallback rate over 5%, and drift detected by the weekly report.
  `shelfsense alert-drill` / `make alert-drill` fires every rule once with made-up numbers to
  prove they work, then cleans up.

## [1.0.0] - 2026-12-19

The first public release: a storefront and admin console on top of the API, a simulated A/B
test of the bandit, and a release process where models reach production only through an eval
gate. The API serves `@production` models; the API and web app ship as Docker images on GHCR.

### Release and model promotion
- The API serves `@production`; `make promote` to it is gated by each model's test score,
  `make rollback` returns to the previous version and `make eval-check` runs the gate without
  moving anything ([#132](https://github.com/anniketkumar/shelfsense/pull/132)).
- Release workflow: a version tag builds the API and web images, pushes them to GHCR and
  creates the GitHub Release ([#132](https://github.com/anniketkumar/shelfsense/pull/132)).
- README quick start ([#132](https://github.com/anniketkumar/shelfsense/pull/132)).

### Simulation and experiments
- Click simulator with a held-out truth model and sanity checks ([#113](https://github.com/anniketkumar/shelfsense/pull/113)).
- Simulated A/B test of ranker vs ranker + bandit, with confidence intervals and a power
  analysis ([#114](https://github.com/anniketkumar/shelfsense/pull/114)).
- A/B and off-policy results saved to the MySQL experiments table ([#115](https://github.com/anniketkumar/shelfsense/pull/115)).

### Monitoring
- Grafana on-call dashboard, loaded automatically in Docker Compose ([#116](https://github.com/anniketkumar/shelfsense/pull/116)).

### Web app (Next.js)
- App setup with CI and a Compose service ([#118](https://github.com/anniketkumar/shelfsense/pull/118)), a typed API client generated from the
  OpenAPI contract ([#119](https://github.com/anniketkumar/shelfsense/pull/119)) and shared UI components ([#120](https://github.com/anniketkumar/shelfsense/pull/120)).
- Storefront: demo customer switcher ([#121](https://github.com/anniketkumar/shelfsense/pull/121)), home page with recommendations and trending
  items ([#122](https://github.com/anniketkumar/shelfsense/pull/122)), product page with similar items ([#123](https://github.com/anniketkumar/shelfsense/pull/123)), click and add-to-cart
  events sent to the API ([#124](https://github.com/anniketkumar/shelfsense/pull/124)) and a cart page ([#125](https://github.com/anniketkumar/shelfsense/pull/125)).
- Admin console: password login ([#126](https://github.com/anniketkumar/shelfsense/pull/126)), overview with KPI cards ([#127](https://github.com/anniketkumar/shelfsense/pull/127)), catalogue
  ([#128](https://github.com/anniketkumar/shelfsense/pull/128)), experiments with verdicts and error bars ([#129](https://github.com/anniketkumar/shelfsense/pull/129)) and models page
  ([#130](https://github.com/anniketkumar/shelfsense/pull/130)).
- Accessibility fixes, error pages and an accessibility report ([#131](https://github.com/anniketkumar/shelfsense/pull/131)).

### Fixed
- CI waits until every API process in Docker is ready before the first recommend call ([#117](https://github.com/anniketkumar/shelfsense/pull/117)).

## [0.1.0] - 2026-12-18

The first end-to-end version: raw H&M data goes in, and a FastAPI service returns ranked,
bandit re-ranked recommendations and logs every served list with its propensities.

### Data
- Ingest the raw H&M CSVs into typed Parquet ([#75](https://github.com/anniketkumar/shelfsense/pull/75)).
- Data contracts with pandera and a validation step ([#76](https://github.com/anniketkumar/shelfsense/pull/76)).
- Time-based train / validation / test split with a leakage check ([#77](https://github.com/anniketkumar/shelfsense/pull/77)).
- Exploratory data analysis notebook and findings ([#78](https://github.com/anniketkumar/shelfsense/pull/78)).
- `shelfsense` command line tool and `make data` ([#79](https://github.com/anniketkumar/shelfsense/pull/79)).
- Leakage-safe user and item feature tables ([#84](https://github.com/anniketkumar/shelfsense/pull/84)).

### Evaluation and baselines
- Offline ranking metrics ([#80](https://github.com/anniketkumar/shelfsense/pull/80)).
- MLflow tracking server and run-logging helper ([#81](https://github.com/anniketkumar/shelfsense/pull/81)).
- Global and recent-window popularity baselines ([#82](https://github.com/anniketkumar/shelfsense/pull/82)).
- Item-item co-occurrence baseline ([#83](https://github.com/anniketkumar/shelfsense/pull/83)).

### Retrieval
- Two-tower retrieval model ([#85](https://github.com/anniketkumar/shelfsense/pull/85)), trained with a log-Q corrected loss and registered in MLflow ([#86](https://github.com/anniketkumar/shelfsense/pull/86)).
- FAISS index benchmark; the chosen exact index is versioned with the retriever ([#87](https://github.com/anniketkumar/shelfsense/pull/87)).
- Write-up of the vector size, temperature and negatives sweep ([#88](https://github.com/anniketkumar/shelfsense/pull/88)).

### Ranking
- Ranker training groups built from retriever candidates ([#89](https://github.com/anniketkumar/shelfsense/pull/89)).
- LightGBM ranker with early stopping, registered in MLflow ([#90](https://github.com/anniketkumar/shelfsense/pull/90)).
- Isotonic calibration of ranker scores ([#91](https://github.com/anniketkumar/shelfsense/pull/91)).
- Feature ablation write-up ([#92](https://github.com/anniketkumar/shelfsense/pull/92)) and removal of the features it found unhelpful ([#93](https://github.com/anniketkumar/shelfsense/pull/93)).

### Bandit and off-policy evaluation
- Epsilon-greedy, LinUCB and linear Thompson sampling policies ([#94](https://github.com/anniketkumar/shelfsense/pull/94)).
- Every served slate is logged with its propensities ([#95](https://github.com/anniketkumar/shelfsense/pull/95)).
- IPS, SNIPS, direct method and doubly robust estimators with bootstrap intervals ([#96](https://github.com/anniketkumar/shelfsense/pull/96)), checked against obp on the Open Bandit Dataset ([#97](https://github.com/anniketkumar/shelfsense/pull/97)).
- Bandit on top of the ranker, with replay and off-policy estimates ([#98](https://github.com/anniketkumar/shelfsense/pull/98)).

### API and database
- FastAPI app with health and readiness checks ([#100](https://github.com/anniketkumar/shelfsense/pull/100)).
- Registered models loaded and warmed up at startup ([#101](https://github.com/anniketkumar/shelfsense/pull/101)).
- MySQL schema with Alembic migrations and a seed command ([#102](https://github.com/anniketkumar/shelfsense/pull/102)).
- `POST /v1/recommend` with Redis features and fallbacks ([#103](https://github.com/anniketkumar/shelfsense/pull/103)).
- `POST /v1/feedback`, which updates the live bandit ([#104](https://github.com/anniketkumar/shelfsense/pull/104)).
- Served lists written to MySQL in batches, and `export-logs` ([#105](https://github.com/anniketkumar/shelfsense/pull/105)).
- Catalogue routes and the storefront events endpoint ([#106](https://github.com/anniketkumar/shelfsense/pull/106)).
- Admin endpoints backed by SQL aggregates ([#107](https://github.com/anniketkumar/shelfsense/pull/107)).
- API key, rate limits and request size limit ([#108](https://github.com/anniketkumar/shelfsense/pull/108)).
- Prometheus metrics, request ids and JSON logs ([#109](https://github.com/anniketkumar/shelfsense/pull/109)).
- Profiling of the recommend path, a Locust load test and the API in Docker ([#110](https://github.com/anniketkumar/shelfsense/pull/110)).

### Documentation
- Product requirements ([#4](https://github.com/anniketkumar/shelfsense/pull/4)), dataset licence review ([#5](https://github.com/anniketkumar/shelfsense/pull/5)), design doc ([#72](https://github.com/anniketkumar/shelfsense/pull/72)), OpenAPI contract ([#73](https://github.com/anniketkumar/shelfsense/pull/73)) and architecture decision records ([#74](https://github.com/anniketkumar/shelfsense/pull/74), [#99](https://github.com/anniketkumar/shelfsense/pull/99)).

### Tooling
- Issue and pull request templates ([#1](https://github.com/anniketkumar/shelfsense/pull/1)), uv project with ruff, mypy, pytest and pre-commit ([#2](https://github.com/anniketkumar/shelfsense/pull/2)), GitHub Actions CI ([#3](https://github.com/anniketkumar/shelfsense/pull/3)) and the issue backlog script ([#6](https://github.com/anniketkumar/shelfsense/pull/6)).

[Unreleased]: https://github.com/anniketkumar/shelfsense/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/anniketkumar/shelfsense/compare/v0.1.0...v1.0.0
[0.1.0]: https://github.com/anniketkumar/shelfsense/releases/tag/v0.1.0
