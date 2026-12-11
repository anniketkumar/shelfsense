# ShelfSense: Product Requirements Document (PRD)

| | |
|---|---|
| **Status** | Approved |
| **Owner** | Aniket Kumar |
| **Last updated** | 2026-12-11 |
| **Related docs** | `docs/design.md` (to be written), `docs/adr/` (to be written) |

## 1. Problem

Online fashion stores have tens of thousands of products, but a shopper only looks at a handful. If the store shows the same best-sellers to everyone, two things go wrong:

1. **Shoppers** see items that don't fit their taste, so they click and buy less.
2. **New and long-tail items** never get shown, so the store never learns whether anyone wants them (the "rich get richer" problem).

**Problem statement:** given a returning customer and their context (time, device-like features, recent activity), return the **12 items** they are most likely to engage with, while keeping some **exploration** so new or long-tail items get a chance.

ShelfSense is a recommendation service plus a small storefront and admin console that solves this. It is a portfolio project, so all "online" traffic is simulated (see Non-goals).

## 2. Users

| User | Who they are | What they care about |
|---|---|---|
| **Shopper** | A customer browsing the storefront | Relevant items, fast pages, recommendations that react to what they click |
| **Merchandiser** | The person who manages the catalogue and promotions | New items getting exposure, seeing which policy performs best, no log-reading |
| **ML engineer (on-call)** | The person who trains, ships and looks after the models | Testing a new model or policy safely offline, one dashboard for health, one-command rollback |

## 3. Goals

| ID | Goal |
|---|---|
| G1 | An end-to-end recommendation API that returns the top-K items with **p95 latency < 100 ms** at **≥ 50 requests/s** on a laptop (Docker). |
| G2 | Beat a popularity baseline by a clear margin on offline ranking metrics (MAP@12 / NDCG@12). |
| G3 | A bandit (exploration) layer whose value is estimated **offline** with off-policy evaluation (OPE), with confidence intervals. |
| G4 | Fully reproducible: one command rebuilds data → features → models → index → service. |
| G5 | A public demo plus a design doc that a hiring engineer can read in 5 minutes. |
| G6 | A usable storefront and admin console: Lighthouse performance ≥ 85 on the home page, the recommendation row visible in < 1.5 s on a normal connection, and mobile-responsive. |

## 4. Non-goals

These are things ShelfSense deliberately will **not** do in v1. Anything new goes to the post-v1 backlog.

- **No real user traffic.** All "online" results come from a simulator and are labelled as simulated.
- **No deep sequential models** (SASRec, Transformers4Rec) in v1.
- **No Kubernetes.** Docker Compose is enough.
- **No real auth or sign-up.** The storefront uses a "pick a demo customer" switcher; the admin console sits behind one admin password (environment variable).
- **No checkout or payments.** "Add to cart" is only an engagement event.

## 5. User stories

Format: *As a [user], I want [something] so that [benefit].* Each story has acceptance criteria (how we check it is done).

### Shopper

| ID | Story | Acceptance criteria |
|---|---|---|
| US-1 | As a shopper, I get 12 relevant items on the home page in under 100 ms, so browsing feels instant. | `/v1/recommend` returns 12 items; API p95 < 100 ms in the load test. |
| US-2 | As a shopper, I see a "Recommended for you" row on the home page and "Similar items" on each product page, so I find things I like faster. | Both rows render on the storefront; skeleton while loading; fallback list if the API fails. |
| US-3 | As a shopper, my clicks change what I see next, so recommendations feel alive. | A click or add-to-cart in the browser is stored in MySQL and updates the bandit parameters (end-to-end test). |
| US-4 | As a new visitor with no history, I still get sensible recommendations. | The "new visitor" option in the customer switcher returns a non-empty, popularity-based list. |

### Merchandiser

| ID | Story | Acceptance criteria |
|---|---|---|
| US-5 | As a merchandiser, new items get exposure even with no sales history, so the catalogue doesn't stagnate. | Catalogue coverage with exploration is higher than without it (simulated A/B). |
| US-6 | As a merchandiser, I can open an admin console and see CTR by policy, how much traffic is exploration, and which model version is live, without reading logs. | Admin overview shows these KPIs; numbers match the SQL query results on seeded data. |

### ML engineer (on-call)

| ID | Story | Acceptance criteria |
|---|---|---|
| US-7 | As an ML engineer, I can evaluate a new policy offline before deploying it, so I don't test on real customers. | OPE report (IPS / SNIPS / DR) with 95% confidence intervals for a candidate policy vs the logging policy. |
| US-8 | As on-call, I can see latency, error rate and drift on one dashboard and roll back a model in one command. | One Grafana dashboard shows p95 latency, error rate and drift score; a single `make` command restores the previous model. |
| US-9 | As an ML engineer, I can rebuild everything from scratch with one command, so results are reproducible. | One command rebuilds data → features → models → index → service on a clean machine. |

## 6. Non-functional requirements (NFRs)

Functional requirements say **what** the system does. NFRs say **how well** it must do it.

| Area | Requirement |
|---|---|
| **Latency** | Recommendation API p95 < 100 ms (p50 reported too). Storefront recommendation row visible in < 1.5 s. |
| **Throughput** | ≥ 50 requests/s on a laptop in Docker, with error rate < 0.1%. |
| **Reliability** | If a model or Redis fails, the API falls back to a popularity list instead of erroring. |
| **Reproducibility** | Locked dependencies (`uv.lock`), fixed random seeds, one-command rebuild, experiments tracked in MLflow. Results reported over at least 3 seeds as mean ± spread. |
| **Observability** | Prometheus metrics, a Grafana dashboard, structured logs with a `request_id`, and a drift report. |
| **Quality** | CI runs lint (ruff), type checks (mypy) and tests (pytest) on every PR; `develop` and `main` are protected. |
| **Web quality** | Lighthouse performance ≥ 85 and accessibility ≥ 90 on the home page; works at mobile width. |
| **Security** | No secrets in the repo; the admin password comes from an environment variable. |
| **Data & licensing** | Commit code only, never raw data. Publish only what the dataset licences allow. |
| **Cost** | ₹0: open-source tools and free tiers only. |

## 7. Data

| Dataset | Used for | Notes |
|---|---|---|
| **H&M Personalized Fashion Recommendations** (Kaggle) | Retrieval and ranking: customers, articles, transactions | Size and date range to be confirmed when downloaded (the plan says about 2 years of transactions; unverified). Licence and competition rules to be checked before publishing anything derived. |
| **Open Bandit Dataset** (ZOZOTOWN, via the `obp` library) | Checking OPE estimators on real logged bandit data with known propensities | A small sample ships with `obp`; the full data is a separate download (unverified). Licence to be checked. |

**Fallback:** if H&M's terms are a problem, use Amazon Reviews 2023 (one category) or RetailRocket. The design doesn't change.

## 8. Success metrics

Targets marked **TBD** are set after the baselines are measured. Numbers are filled in as milestones finish.

| Layer | Metric | Target | Baseline | Result |
|---|---|---|---|---|
| Retrieval | Recall@200 (did the true next purchase land in the candidates?) | ≥ 2× popularity baseline | TBD | TBD |
| Ranking | MAP@12, NDCG@12 | Higher than the item-item co-occurrence baseline | TBD | TBD |
| Bandit | OPE estimate of policy value vs logging policy (Doubly Robust), with 95% CI | CI shows improvement, or an honest "no significant lift" | TBD | TBD |
| System | p50 / p95 latency, throughput, error rate | p95 < 100 ms at 50 RPS, errors < 0.1% | n/a | TBD |
| Web | Lighthouse performance / accessibility (home page) | ≥ 85 / ≥ 90 | n/a | TBD |
| Business (simulated) | CTR lift in simulated A/B, catalogue coverage, novelty | Reported with CI; coverage higher than with no exploration | TBD | TBD |

## 9. Risks and open questions

| Item | Plan |
|---|---|
| Dataset may be too large for laptop RAM | Use lazy scans and sample to recent weeks and a customer subset; document the sample. |
| Two-tower model may not beat popularity | Add a recency-weighted popularity baseline; report honestly. |
| OPE results may be too noisy | Use SNIPS / DR and weight clipping; "inconclusive" is still a valid result. |
| Dataset licences | Open question: what may be published? Answered in the licence check before any data work. |
| Free-tier hosting limits | Smaller demo catalogue; recorded video as a fallback. |
