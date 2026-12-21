# Shortcuts for common commands. Run `make <target>`, for example `make test`.
.PHONY: install lint format typecheck test serve promote rollback eval-check retrain retrain-sample ingest validate split data data-sample features eda mlflow-up mlflow-down baseline-popularity baseline-itemitem train-retriever build-index ranker-dataset train-ranker calibrate-ranker segment-eval bandit-regret bandit-replay validate-impressions ope-synthetic obp-reference ope-obd db-up db-migrate seed-db redis-up load-redis prometheus-up grafana-up export-logs db-retention db-backup db-restore slow-queries drift-report alert-drill load-test api-up sim-check ab-test save-experiments simulate web-install web-dev web-check web-up web-api-types web-e2e demo-world demo-data

install:  ## Create .venv with all dev tools and set up the git hook
	uv sync
	uv run pre-commit install

lint:  ## Check style and common mistakes (changes nothing)
	uv run ruff check .
	uv run ruff format --check .

format:  ## Auto-fix what ruff can fix and reformat the code
	uv run ruff check --fix .
	uv run ruff format .

typecheck:  ## Check type hints
	uv run mypy

test:  ## Run the tests with a coverage report
	uv run pytest --cov --cov-report=term-missing

# The API on http://localhost:8000 (docs page at /docs). --reload restarts it when code changes.
# --factory: uvicorn calls create_app() to build the app. --log-config: one JSON object per
# log line, with the request_id (configs/logging.yaml).
# On Linux, Prometheus in Docker can only reach the API with `make serve API_HOST=0.0.0.0`
# (Docker Desktop on Windows and Mac reaches 127.0.0.1 itself).
API_HOST ?= 127.0.0.1

serve:  ## Start the API locally with auto-reload; open http://localhost:8000/docs
	uv run uvicorn shelfsense.serving.app:create_app --factory --reload --host $(API_HOST) --port 8000 --log-config configs/logging.yaml

# Point a model's alias at another registered version, e.g. `make promote MODEL=ranker VERSION=3`.
# ALIAS defaults to the alias the API loads (@production, configs/serving.yaml), and moving
# @production first runs the eval gate (configs/release.yaml). Restart the API afterwards.
ALIAS ?=

promote:  ## Promote MODEL (retriever, ranker, bandit-policy) VERSION in the MLflow registry (eval-gated)
	uv run shelfsense promote --model $(MODEL) --version $(VERSION) $(if $(ALIAS),--alias $(ALIAS))

rollback:  ## Point MODEL's served alias back at the version it replaced, e.g. make rollback MODEL=ranker
	uv run shelfsense rollback --model $(MODEL) $(if $(ALIAS),--alias $(ALIAS))

eval-check:  ## Run the eval gate on every @staging model (moves nothing); JSON + a Markdown table
	uv run shelfsense eval-check --report $(REPORT_DIR)/eval_check.json

# Retrain every model in one go (src/shelfsense/serving/retrain.py): features, retriever,
# FAISS index, ranker data, ranker, calibration, bandit policy, then the eval gate. The
# three new versions are promoted together, or none is, and a running API is restarted
# with RELOAD_CMD (RELOAD_CMD= skips that). Runs on PROCESSED_DIR, logs to
# $MLFLOW_TRACKING_URI. Report: REPORT_DIR/retrain.json.
RELOAD_CMD ?= $(COMPOSE) restart api
GATE_CONFIG ?= configs/release.yaml

retrain:  ## Rebuild features, retrain all models, promote them if they pass the eval gate, restart the API
	uv run shelfsense retrain --processed-dir $(PROCESSED_DIR) --data-config $(DATA_CONFIG) \
		--retrieval-config $(RETRIEVAL_CONFIG) --ranker-config $(RANKER_CONFIG) \
		--bandit-config $(BANDIT_CONFIG) --gate-config $(GATE_CONFIG) --report-dir $(REPORT_DIR) \
		--api-url $(API_URL) --reload-cmd "$(RELOAD_CMD)"

# The same on the tiny made-up sample, with tiny settings (configs/sample/), in about a
# minute and without Docker: its own MLflow registry in data/sample/mlflow.db.
SAMPLE_MLFLOW ?= sqlite:///data/sample/mlflow.db

retrain-sample: data-sample  ## `make retrain` end to end on the made-up sample (data/sample/)
	MLFLOW_TRACKING_URI=$(SAMPLE_MLFLOW) $(MAKE) retrain PROCESSED_DIR=data/sample/processed \
		RETRIEVAL_CONFIG=configs/sample/retrieval.yaml RANKER_CONFIG=configs/sample/ranker.yaml \
		BANDIT_CONFIG=configs/sample/bandit.yaml GATE_CONFIG=configs/sample/release.yaml \
		REPORT_DIR=data/sample/reports

# Folders for the data commands. Change them for one run like this:
#   make data RAW_DIR=/content/raw PROCESSED_DIR=/content/processed
RAW_DIR ?= data/raw
PROCESSED_DIR ?= data/processed
DATA_CONFIG ?= configs/data.yaml

ingest:  ## Convert the raw H&M CSVs in RAW_DIR to Parquet in PROCESSED_DIR, then validate
	uv run shelfsense ingest --raw-dir $(RAW_DIR) --out-dir $(PROCESSED_DIR)

validate:  ## Check the Parquet files in PROCESSED_DIR against their schemas
	uv run shelfsense validate --processed-dir $(PROCESSED_DIR)

split:  ## Split PROCESSED_DIR/transactions.parquet into train/val/test by time (DATA_CONFIG)
	uv run shelfsense split --processed-dir $(PROCESSED_DIR) --config $(DATA_CONFIG)

data:  ## Rebuild all data from the raw CSVs: ingest, validate, split
	uv run shelfsense data --raw-dir $(RAW_DIR) --processed-dir $(PROCESSED_DIR) --config $(DATA_CONFIG)

features:  ## Build user + item feature tables (train/val/test snapshots) in PROCESSED_DIR/features/
	uv run shelfsense features --processed-dir $(PROCESSED_DIR) --config $(DATA_CONFIG)

# The made-up sample in tests/fixtures/ (no H&M download needed). Output goes to
# data/sample/ so it never mixes with the real data in data/processed/.
data-sample:  ## Run `make data` on the small made-up sample in tests/fixtures/hm_sample/
	$(MAKE) data RAW_DIR=tests/fixtures/hm_sample PROCESSED_DIR=data/sample/processed

# The public demo's made-up shop (configs/demo.yaml; docs/deploy.md). It is safe to
# publish, unlike the H&M data. Output goes to data/demo/, apart from the real data.
demo-world:  ## Write the public demo's made-up shop (H&M-style CSVs) to data/demo/raw/
	uv run shelfsense demo-world --out-dir data/demo/raw --config configs/demo.yaml

demo-data: demo-world  ## Run `make data` + `make features` on the made-up shop (data/demo/processed/)
	$(MAKE) data features RAW_DIR=data/demo/raw PROCESSED_DIR=data/demo/processed

# `make eda` turns the notebook into a plain Python script and runs that. It does not use a
# Jupyter kernel, because Colab's global IPython settings load Colab-only add-ons that crash
# a kernel started from our own environment. The script copy goes to EDA_EXEC_DIR.
EDA_EXEC_DIR ?= data/eda

eda:  ## Run notebooks/01_eda.ipynb on the train split; charts + eda_summary.json go to docs/experiments/
	uv run --group eda jupyter nbconvert --to python notebooks/01_eda.ipynb --output-dir $(EDA_EXEC_DIR)
	MPLBACKEND=Agg uv run --group eda python $(EDA_EXEC_DIR)/01_eda.py

# The MLflow tracking server from docker/docker-compose.yml (needs Docker).
# Runs are kept in a Docker volume, so they survive `make mlflow-down`.
COMPOSE ?= docker compose -f docker/docker-compose.yml

mlflow-up:  ## Start the MLflow server in the background; UI at http://localhost:5000
	$(COMPOSE) up -d --wait mlflow

mlflow-down:  ## Stop every service: MLflow, MySQL, Redis, Prometheus, API (data is kept)
	$(COMPOSE) down

# MySQL, the online system of record (src/shelfsense/db/, migrations/). The commands use
# $SHELFSENSE_DATABASE_URL; without it, the MySQL container started by `make db-up`.
db-up:  ## Start MySQL in the background (port 3306); rows are kept in a Docker volume
	$(COMPOSE) up -d --wait mysql

db-migrate:  ## Create or update the tables: apply every migration not applied yet
	uv run alembic upgrade head

seed-db:  ## Load the catalogue + customers (and pick demo customers) from PROCESSED_DIR into MySQL
	uv run shelfsense seed-db --processed-dir $(PROCESSED_DIR)

# Database upkeep (src/shelfsense/db/retention.py, backup.py; docs/db_maintenance.md).
# The backup + restore commands run mysqldump / mysql inside the `make db-up` container
# by default. Set DB_CLIENT= (empty) to use the ones installed on your computer.
BACKUP_DIR ?= data/backups
BACKUP_KEEP ?= 7
DB_CLIENT ?= $(COMPOSE) exec -T -e MYSQL_PWD mysql
RETENTION_ARGS ?=

db-retention:  ## Move impressions + events older than retention.keep_days (configs/db.yaml) to Parquet
	uv run shelfsense db-retention $(RETENTION_ARGS)

db-backup:  ## Dump the whole database to BACKUP_DIR/shelfsense-<time>.sql.gz (keeps the newest BACKUP_KEEP)
	uv run shelfsense backup-db --out-dir $(BACKUP_DIR) --keep $(BACKUP_KEEP) $(if $(DB_CLIENT),--client "$(DB_CLIENT)")

db-restore:  ## Load BACKUP=<file> into the database (replaces its tables; needs YES=1)
	uv run shelfsense restore-db "$(BACKUP)" $(if $(YES),--yes) $(if $(DB_CLIENT),--client "$(DB_CLIENT)")

slow-queries:  ## The 10 slowest kinds of query in MySQL's slow-query log (the `make db-up` container)
	$(COMPOSE) exec -T mysql cat /var/lib/mysql/slow.log | uv run shelfsense slow-queries -

# Redis, the API's feature cache. The commands use $SHELFSENSE_REDIS_URL; without it, the
# Redis container started by `make redis-up`. Redis keeps nothing after a restart.
redis-up:  ## Start Redis in the background (port 6379)
	$(COMPOSE) up -d --wait redis

load-redis:  ## Copy the served feature snapshot, purchase history + popular list into Redis
	uv run shelfsense load-redis --processed-dir $(PROCESSED_DIR)

# Prometheus keeps the API's metrics (GET /metrics every 15 s). Start the API with
# `make serve` too; then open http://localhost:9090.
prometheus-up:  ## Start Prometheus (+ its Pushgateway) in the background; UI at http://localhost:9090
	$(COMPOSE) up -d --wait prometheus

# Grafana draws Prometheus's numbers: the "ShelfSense API" dashboard for on-call.
# Starts Prometheus too. Open http://localhost:3001 (no login needed to look).
grafana-up:  ## Start Grafana + Prometheus in the background; dashboard at http://localhost:3001
	$(COMPOSE) up -d --wait grafana

# The API in Docker (docker/Dockerfile.api) on http://localhost:8000, next to MLflow, MySQL
# and Redis. Set SHELFSENSE_API_KEY first. Rebuilds the image when the code changed.
api-up:  ## Build and start the API in Docker (port 8000); needs SHELFSENSE_API_KEY
	$(COMPOSE) up -d --build --wait api

# The web app (web/, Next.js). Needs Node.js 22 or newer; `web-install` once first.
web-install:  ## Install the web app's packages from web/package-lock.json
	cd web && npm ci

web-dev:  ## Run the web app with live reload on http://localhost:3000
	cd web && npm run dev

web-api-types:  ## Regenerate web/src/lib/api/schema.d.ts after changing docs/openapi.yaml
	cd web && npm run api:generate

web-check:  ## Web app: API types up to date, lint, format check, type check, tests, production build (same as CI)
	cd web && npm run api:check && npm run lint && npm run format:check && npm run typecheck && npm test && npm run build

web-e2e:  ## Web app browser tests (Playwright) against a fake API; builds first. Once: cd web && npx playwright install chromium
	cd web && npm run build && npm run e2e

web-up:  ## Build and start the web app in Docker (port 3000)
	$(COMPOSE) up -d --build --wait web

# The API writes every served list (and event) to MySQL; OPE reads a Parquet copy.
# Add EXPORT_ARGS="--since 2026-12-01 --until 2026-12-08" for one time window.
EXPORT_DIR ?= data/logs/export

export-logs:  ## Copy the MySQL impressions + events tables to Parquet in EXPORT_DIR (for OPE)
	uv run shelfsense export-logs --out-dir $(EXPORT_DIR) $(EXPORT_ARGS)

# The weekly drift report (configs/drift.yaml): the last 7 days of the impression log
# (`make export-logs` first) vs the last 4 training weeks, with Evidently. HTML reports +
# drift.json in data/reports/drift/<last day>/, and the summary pushed to Prometheus's
# Pushgateway (`make prometheus-up` starts it). Before there is traffic, try it on the real
# H&M test week: DRIFT_ARGS="--current-split test". No Pushgateway: PUSHGATEWAY=
PUSHGATEWAY ?= http://localhost:9091

drift-report:  ## Evidently drift report: this week's requests + item mix vs training; pushed to Prometheus
	uv run shelfsense drift-report --processed-dir $(PROCESSED_DIR) --logs-dir $(EXPORT_DIR) $(if $(PUSHGATEWAY),--pushgateway $(PUSHGATEWAY)) $(DRIFT_ARGS)

# Prove the Grafana alert rules work (docker/grafana/provisioning/alerting/): push made-up
# numbers that break every rule to the Pushgateway, wait until Grafana shows all 4 alerts
# firing (about 7 minutes), then remove the numbers. Start Grafana first (`make grafana-up`).
alert-drill:  ## Fire every Grafana alert rule once with made-up numbers (about 7 min), then clean up
	uv run shelfsense alert-drill --pushgateway $(or $(PUSHGATEWAY),http://localhost:9091)

# The load test (configs/loadtest.yaml, docs/load_test_report.md). Start the API first
# (`make serve` or `make api-up`) with $SHELFSENSE_API_KEY set, and set it here too.
# One rate, shorter: LOADTEST_ARGS="--rate 50 --run-seconds 20".
API_URL ?= http://localhost:8000

load-test:  ## Locust against the running API at 10/50/100 req/s; p50/p95/p99 in data/reports/load_test.json
	uv run --group loadtest shelfsense load-test --host $(API_URL) $(LOADTEST_ARGS)

# Baselines. Runs are logged to $MLFLOW_TRACKING_URI (default: the server above).
BASELINE_CONFIG ?= configs/baselines.yaml
REPORT_DIR ?= data/reports

baseline-popularity:  ## Score the popularity baselines on val/test and log them to MLflow
	uv run shelfsense popularity --processed-dir $(PROCESSED_DIR) --config $(BASELINE_CONFIG) \
		--data-config $(DATA_CONFIG) --report $(REPORT_DIR)/popularity.json

baseline-itemitem:  ## Score the item-item co-occurrence baseline on val/test and log it to MLflow
	uv run shelfsense itemitem --processed-dir $(PROCESSED_DIR) --config $(BASELINE_CONFIG) \
		--data-config $(DATA_CONFIG) --report $(REPORT_DIR)/itemitem.json

# Retrieval. Runs are logged to $MLFLOW_TRACKING_URI; the best model is registered as
# retriever@staging. Needs `make features` first. Uses the GPU if there is one.
RETRIEVAL_CONFIG ?= configs/retrieval.yaml

train-retriever:  ## Train the two-tower model (all variants x seeds), log to MLflow, register the best
	uv run shelfsense train-retriever --processed-dir $(PROCESSED_DIR) --config $(RETRIEVAL_CONFIG) \
		--data-config $(DATA_CONFIG) --report $(REPORT_DIR)/two_tower.json

build-index:  ## Benchmark FAISS Flat/HNSW/IVF on retriever@staging; save the chosen index with it
	uv run shelfsense build-index --processed-dir $(PROCESSED_DIR) --config $(RETRIEVAL_CONFIG) \
		--report $(REPORT_DIR)/faiss_index.json

# Ranking. Needs `make features` and a registered retriever@staging (with its MLflow store).
RANKER_CONFIG ?= configs/ranker.yaml

ranker-dataset:  ## Ranker groups: retriever candidates + bought-it labels + features, in PROCESSED_DIR/ranker/
	uv run shelfsense ranker-dataset --processed-dir $(PROCESSED_DIR) --config $(RANKER_CONFIG) \
		--report $(REPORT_DIR)/ranker_dataset.json

train-ranker:  ## Train the LightGBM ranker (variants x seeds), log to MLflow, register ranker@staging
	uv run shelfsense train-ranker --processed-dir $(PROCESSED_DIR) --config $(RANKER_CONFIG) \
		--report $(REPORT_DIR)/ranker.json --plot $(REPORT_DIR)/ranker_feature_importance.png

calibrate-ranker:  ## Calibrate ranker@staging's scores (isotonic, fit on val, check on test); save with it
	uv run shelfsense calibrate-ranker --processed-dir $(PROCESSED_DIR) --config $(RANKER_CONFIG) \
		--report $(REPORT_DIR)/ranker_calibration.json --plot $(REPORT_DIR)/ranker_reliability.png

# Scores of the served ranker (and popularity, retriever order) on the test week, split into
# returning and new customers, for docs/model_card.md. Trains nothing. ALIAS=staging to score
# the staging ranker instead.
segment-eval:  ## Score the models on the test week for new vs returning customers; log to MLflow
	uv run shelfsense segment-eval --processed-dir $(PROCESSED_DIR) --alias $(or $(ALIAS),production) \
		--report $(REPORT_DIR)/segments.json

# Bandit policies, checked in a made-up world where the best item is known (no data needed).
BANDIT_CONFIG ?= configs/bandit.yaml

bandit-regret:  ## Compare the bandit policies' regret in a made-up world (3 seeds); JSON + chart
	uv run shelfsense bandit-regret --config $(BANDIT_CONFIG) \
		--report $(REPORT_DIR)/bandit_regret.json --plot $(REPORT_DIR)/bandit_regret.png

bandit-replay:  ## Bandit on ranker@staging: tune on val, replay + IPS/SNIPS/DM/DR on test, register
	uv run shelfsense bandit-replay --processed-dir $(PROCESSED_DIR) --config $(BANDIT_CONFIG) \
		--report $(REPORT_DIR)/bandit_replay.json --plot $(REPORT_DIR)/bandit_replay.png \
		$(REPLAY_ARGS)

# Impression log: every served slate with its propensities (src/shelfsense/bandit/impressions.py).
IMPRESSIONS_DIR ?= data/logs/impressions

validate-impressions:  ## Check an impression log: types, and each slot's probabilities add up to 1
	uv run shelfsense validate-impressions $(IMPRESSIONS_DIR)

# Off-policy evaluation (src/shelfsense/ope/).
OPE_CONFIG ?= configs/ope.yaml

ope-synthetic:  ## Check IPS, SNIPS, DM and DR in a made-up world with a known answer (3 seeds); JSON
	uv run shelfsense ope-synthetic --config $(OPE_CONFIG) --report $(REPORT_DIR)/ope_synthetic.json

# Our estimators against the obp library on the Open Bandit Dataset (src/shelfsense/ope/obd.py).
# obp only installs on Python 3.8-3.10, so obp-reference runs in its own throwaway environment.
# Leave OBD_DIR empty to use the 10,000-row sample that ships inside obp.
OBD_DIR ?=
OBP_ENV = uv run --no-project --python 3.10 --with-requirements scripts/obp_reference/requirements.txt

obp-reference:  ## obp's numbers on the Open Bandit Dataset (Python 3.10 side); JSON
	$(OBP_ENV) python scripts/obp_reference/run_obp.py --config $(OPE_CONFIG) \
		$(if $(OBD_DIR),--obd-dir $(OBD_DIR)) --out $(REPORT_DIR)/obp_reference.json

ope-obd:  ## Our estimators on the same data; fails if they differ from obp's; JSON
	uv run shelfsense ope-obd --reference $(REPORT_DIR)/obp_reference.json \
		$(if $(OBD_DIR),--obd-dir $(OBD_DIR)) --report $(REPORT_DIR)/ope_obd.json

# Click simulator: semi-synthetic shoppers (src/shelfsense/sim/). Results are SIMULATED.
SIM_CONFIG ?= configs/sim.yaml

sim-check:  ## Build the simulated world (truth model + test-week pools) and check its clicks (3 seeds); JSON
	uv run shelfsense sim-check --processed-dir $(PROCESSED_DIR) --config $(SIM_CONFIG) \
		--report $(REPORT_DIR)/sim_check.json $(SIM_ARGS)

ab-test:  ## Simulated A/B test: ranker vs ranker + bandit, N days, 3 seeds; CTR/coverage/novelty + CIs; JSON + chart
	uv run shelfsense ab-test --processed-dir $(PROCESSED_DIR) --config $(SIM_CONFIG) \
		--report $(REPORT_DIR)/ab_test.json --plot $(REPORT_DIR)/ab_test.png $(AB_ARGS)

# The admin console reads experiment results from MySQL ($SHELFSENSE_DATABASE_URL; run
# `make db-migrate` first). Re-running replaces this experiment's rows.
REPLAY_REPORT ?= docs/experiments/bandit_replay.json

save-experiments:  ## Check the A/B + OPE results and write them to MySQL's experiments table
	uv run shelfsense save-experiments --ab-report $(REPORT_DIR)/ab_test.json \
		--replay-report $(REPLAY_REPORT)

simulate: sim-check ab-test save-experiments  ## Simulated world, A/B test, then the results into MySQL
