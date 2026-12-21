# ShelfSense

[![CI](https://github.com/anniketkumar/shelfsense/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/anniketkumar/shelfsense/actions/workflows/ci.yml)

**An end-to-end e-commerce recommender: two-tower retrieval, a LightGBM ranker and a
contextual-bandit layer, served by a FastAPI service to a Next.js storefront, with offline and
off-policy evaluation, monitoring and a gated release process.**

![The storefront: switching demo customer changes the "Recommended for you" row](docs/figures/demo.gif)

**Live demo: <https://shelfsense-6j7m.vercel.app>** (admin console at `/admin`, password
`shelfsense-demo`, read-only).

- **It is a made-up shop, smaller than the real data.** The H&M licence doesn't allow
  publishing their data or models trained on it, so the demo runs on 1,500 invented
  products and 4,000 invented customers, with small models trained on them the same way.
  Products have no photos. The demo says nothing about the real results below.
- **The first visit after a quiet spell is slow:** the API sleeps when nobody uses it (that
  keeps it free) and takes a few minutes to start. Refresh and the recommendations appear.
  It also forgets clicks and what the bandit learnt each time it sleeps.
- Pick a customer in the header to see their "Recommended for you" row change. Each click
  is logged and updates the bandit. Hosting: [`docs/deploy.md`](docs/deploy.md).

Version 1.0.0. What is in each version: [`CHANGELOG.md`](CHANGELOG.md).

## Results

Real H&M data ([Kaggle](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)):
105,542 articles, 1.37 million customers, 28.8 million purchase rows. Every model is scored on
the **last week (2020-09-16 to 22)**, which no model saw while its settings were chosen.
**MAP@12**: how well the top 12 is ordered (the Kaggle metric). **Recall@200**: share of
what each customer bought that is in the 200 candidates the ranker gets. Mean ± standard
deviation over 3 seeds; the baselines have no randomness. Each number links to its report.

| Stage | Model | MAP@12 | Recall@200 |
| --- | --- | ---: | ---: |
| Baseline | Popularity, last 14 days | [0.00710](docs/eval_report.md#popularity-make-baseline-popularity) | [0.1748](docs/eval_report.md#popularity-make-baseline-popularity) |
| Baseline | Item-item co-occurrence | [0.01298](docs/eval_report.md#item-item-co-occurrence-make-baseline-itemitem) | [0.1654](docs/eval_report.md#item-item-co-occurrence-make-baseline-itemitem) |
| Retrieval | Two-tower + FAISS | [0.00802 ± 0.00019](docs/eval_report.md#two-tower-model-make-train-retriever) | **[0.1895 ± 0.0005](docs/eval_report.md#two-tower-model-make-train-retriever)** |
| Ranking | + LightGBM ranker (served) | **[0.01778 ± 0.00003](docs/eval_report.md#lightgbm-ranker-make-train-ranker)** | same candidates |

| Bandit layer (LinUCB on the first 3 slots) | Ranker only | Ranker + bandit | Verdict |
| --- | ---: | ---: | --- |
| Purchases in the first 3 slots per 1,000 customers (replay on the test week) | [44.66](docs/eval_report.md#bandit-on-top-of-the-ranker-make-bandit-replay) | [43.50 ± 0.24](docs/eval_report.md#bandit-on-top-of-the-ranker-make-bandit-replay) | worse ([−2.6 %](docs/eval_report.md#bandit-on-top-of-the-ranker-make-bandit-replay)) |
| Click-through rate, **simulated** A/B test, 14 days | [2.887 % ± 0.025](docs/eval_report.md#ranker-only-vs-ranker--bandit-make-ab-test) | [2.868 % ± 0.016](docs/eval_report.md#ranker-only-vs-ranker--bandit-make-ab-test) | no significant difference |

| Serving and web | Target | Result |
| --- | --- | ---: |
| p95 latency of `POST /v1/recommend`, real models, 4 API processes | < 100 ms at 50 req/s | [44 ms](docs/load_test_report.md#23-four-api-processes) |
| Lighthouse performance, home page (mobile / desktop) | ≥ 85 | [98 / 100](docs/web_quality_report.md#result) |
| Lighthouse accessibility, home page (mobile / desktop) | ≥ 90 | [100 / 100](docs/web_quality_report.md#result) |

What the numbers say:

- **The ranker is the win:** +37 % MAP@12 over the best baseline, and more than double the
  retriever's own order.
- **Retrieval beats popularity but misses its own goal:** Recall@200 0.1895, against a target
  of 0.350 (twice popularity) set in the [PRD](docs/PRD.md).
- **The bandit did not help.** It costs about 2.6 % of purchases in replay, and off-policy
  estimates and the simulated A/B test both say "no significant difference". It is still
  served, for what replay can't measure (new articles, changing tastes):
  [ADR-004](docs/adr/ADR-004-linucb-as-production-bandit-policy.md).
- New customers score much lower than returning ones (MAP@12 0.00754 vs 0.01865):
  [model card](docs/model_card.md).

## Architecture

```mermaid
flowchart TB
    subgraph Offline["Offline (laptop or Colab)"]
        RAW[(H&M CSVs)] --> ING[Ingest, validate,<br/>split by time]
        ING --> FE[Features]
        FE --> TT[Two-tower + FAISS index]
        FE --> RK[LightGBM ranker<br/>+ calibration]
        TT --> RK
        RK --> BD[Bandit policy]
        TT & RK & BD --> REG[(MLflow registry<br/>eval gate)]
    end

    subgraph Web["Web app (Next.js)"]
        STORE[Storefront] --> BFF[Next.js server<br/>holds the API key]
        ADMIN[Admin console] --> BFF
    end

    subgraph Online["API (FastAPI)"]
        PIPE[features → retrieve 200<br/>→ rank → bandit picks top 3]
    end

    BFF -->|API key| PIPE
    REG -->|"@production" at startup| PIPE
    PIPE <--> REDIS[(Redis: features,<br/>bandit state)]
    PIPE <--> DB[(MySQL: products,<br/>impressions, events)]
    DB -->|exported logs| OPE[Off-policy evaluation,<br/>drift report]
    PIPE --> PROM[Prometheus + Grafana<br/>dashboard, alerts]
```

The browser never talks to the API directly: the Next.js server adds the API key and
forwards the call. The API loads the three models from MLflow once at startup, keeps
fast-changing state in Redis, and logs every list it shows, with the bandit's propensities, to
MySQL for off-policy evaluation. More: [design doc, section 2](docs/design.md#2-architecture).

## Quick start

You need [git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/) and `make`. Nothing
needs the H&M download: these use the small made-up sample in `tests/fixtures/`.

```bash
git clone https://github.com/anniketkumar/shelfsense.git && cd shelfsense
make install                # Python 3.11, every package from uv.lock, the git hook
make data-sample test       # the data pipeline on the sample, then every test
```

To run the API, web app, MySQL, Redis and MLflow locally, or the pipeline on the real data,
see the [command reference](docs/usage.md). The released images are
`ghcr.io/anniketkumar/shelfsense-api:1.0.0` and `ghcr.io/anniketkumar/shelfsense-web:1.0.0`.

## How it works

1. **Data.** The raw CSVs become Parquet checked against data contracts (pandera), then are
   split by time: train, a validation week, a test week. Why by time:
   [ADR-006](docs/adr/ADR-006-time-based-split-and-evaluation.md). What the data looks like:
   [EDA](docs/experiments/eda.md).
2. **Retrieval.** A two-tower model (PyTorch) puts customers and articles in the same vector
   space; exact FAISS search picks 200 candidates in about 3 ms.
   [ADR-001](docs/adr/ADR-001-two-stage-retrieval-and-ranking.md),
   [ADR-002](docs/adr/ADR-002-faiss-index-type.md),
   [two-tower experiments](docs/experiments/two-tower.md).
3. **Ranking.** LightGBM orders the 200 with 18 features; its scores are calibrated so they
   read as probabilities. [ADR-003](docs/adr/ADR-003-lightgbm-lambdarank-ranker.md),
   [feature ablation](docs/experiments/ranker-features.md).
4. **Bandit.** LinUCB may swap the first 3 slots for others from the ranker's top 20 and
   learns from clicks. Every shown list is logged with its propensities, so new policies can
   be judged offline with IPS, SNIPS, DM and DR (checked against the `obp` library).
   [ADR-004](docs/adr/ADR-004-linucb-as-production-bandit-policy.md),
   [policies](docs/experiments/bandit-policies.md), [OPE](docs/experiments/ope-synthetic.md),
   [OPE vs obp](docs/experiments/ope_obd.md), [replay](docs/experiments/bandit-replay.md).
5. **Simulated A/B.** There is no real traffic, so a click simulator built from real purchases
   stands in for shoppers. [Simulator](docs/experiments/click-simulator.md),
   [A/B test](docs/experiments/ab-test.md).
6. **Serving.** FastAPI with an API key, rate limits, a popular-list fallback for every
   failure, Prometheus metrics and structured logs. [OpenAPI contract](docs/openapi.yaml),
   [load-test report](docs/load_test_report.md),
   [ADR-005](docs/adr/ADR-005-redis-for-online-state.md),
   [ADR-007](docs/adr/ADR-007-mysql-system-of-record.md).
7. **Web app.** Next.js storefront and admin console (KPIs, experiments, models).
   [ADR-008](docs/adr/ADR-008-nextjs-app-router-ssr.md),
   [ADR-009](docs/adr/ADR-009-frontend-only-talks-to-api.md),
   [quality report](docs/web_quality_report.md).
8. **Operations.** Models reach `@production` only through an eval gate; one command retrains
   everything; a weekly drift report and four alerts watch it; a runbook says what to do.
   [Model card](docs/model_card.md), [runbook](docs/runbook.md),
   [database upkeep](docs/db_maintenance.md), [command reference](docs/usage.md).

Everything in one place: [design doc](docs/design.md), [PRD](docs/PRD.md),
[all ADRs](docs/adr/README.md), [eval report](docs/eval_report.md).

## Repository structure

```text
shelfsense/
├── src/shelfsense/   Python package
│   ├── data/         ingest, contracts, time split, features
│   ├── baselines/    popularity, item-item
│   ├── retrieval/    two-tower model, training, FAISS index
│   ├── ranking/      ranker data, LightGBM, calibration, ablation
│   ├── bandit/       policies, impression log, replay
│   ├── ope/          IPS / SNIPS / DM / DR, bootstrap intervals
│   ├── eval/         offline metrics, segment scores
│   ├── sim/          click simulator, simulated A/B test
│   ├── serving/      FastAPI app, recommend pipeline, eval gate, retrain
│   ├── db/           MySQL models, export, retention, backup
│   ├── monitoring/   drift report
│   ├── demo/         the made-up shop for the public demo
│   └── cli.py        the `shelfsense` command behind `make`
├── web/              Next.js storefront and admin console
├── configs/          every setting, one YAML file per area
├── migrations/       Alembic migrations for MySQL
├── docker/           Dockerfiles, compose stack, Prometheus, Grafana
├── tests/            pytest suite and the made-up sample data
├── loadtest/         Locust load test
├── notebooks/        EDA notebook
├── scripts/          one-off tools (backlog, obp reference)
└── docs/             design doc, ADRs, reports, model card, runbook
```

## What I'd do next

- **Better candidates.** Retrieval reaches 0.19 of the 0.35 Recall@200 goal. Ideas, not yet
  tested: hard negatives in two-tower training, and merging the item-item and popularity
  candidates into the 200.
- **New customers.** They score less than half of returning ones. A cold-start model using
  age, channel and the first few clicks would target the weakest segment.
- **Give the bandit a job it can win.** Replay can't reward exploring new articles, which is
  where a bandit should help. Test it on new arrivals, and on real traffic once there is any.
- **Route alerts** to email or Slack; today they only show in Grafana.
- **A faster demo start:** the API takes minutes to wake up on Cloud Run's free tier.

## Acknowledgements

- **H&M data:** [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)
  on Kaggle. The data is not in this repository: to run on it, accept the competition rules on
  Kaggle yourself and download it.
- **Open Bandit Dataset** by ZOZO, Inc. ([download](https://research.zozo.com/data.html)),
  licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and used unchanged to
  check the off-policy estimators. Paper: Y. Saito, S. Aihara, M. Matsutani, Y. Narita, "Open
  Bandit Dataset and Pipeline: Towards Realistic and Reproducible Off-Policy Evaluation",
  NeurIPS 2021 Datasets and Benchmarks ([arXiv:2008.07146](https://arxiv.org/abs/2008.07146)).
- What may be published from each dataset: [`docs/data_licences.md`](docs/data_licences.md).
- Claude Code was used to assist with code writing and code review.
