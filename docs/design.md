# ShelfSense: Design document

| | |
|---|---|
| **Status** | Approved |
| **Owner** | Aniket Kumar |
| **Last updated** | 2026-12-11 |
| **Related docs** | [`PRD.md`](PRD.md), [`data_licences.md`](data_licences.md), [`openapi.yaml`](openapi.yaml), [architecture decision records](adr/README.md) |

The PRD says **what** ShelfSense must do. This document says **how**: the parts of the system, the data they share, and the rules they follow when something goes wrong. Every later issue should be able to point to a section here. The **why** behind the big choices is in the [architecture decision records](adr/README.md).

Words marked **(guess)** are design choices or numbers that haven't been measured yet. Words marked **(to verify)** are facts about third-party data that still need checking against the source.

## Contents

1. [Context and goals](#1-context-and-goals)
2. [Architecture](#2-architecture)
3. [Data contracts](#3-data-contracts)
4. [Train, validation and test split](#4-train-validation-and-test-split)
5. [API contract summary](#5-api-contract-summary)
6. [Cold start](#6-cold-start)
7. [Latency budget](#7-latency-budget)
8. [Failure modes and fallbacks](#8-failure-modes-and-fallbacks)
9. [Security](#9-security)
10. [Open questions](#10-open-questions)

## 1. Context and goals

ShelfSense recommends **12 items** to a shopper on an online fashion store, and keeps some **exploration** so new and long-tail items still get shown. It is a portfolio project: all "online" traffic is simulated. See the [PRD](PRD.md) for users, user stories and success metrics.

The goals this design must meet (from the PRD):

| ID | Goal | Where the design handles it |
|---|---|---|
| G1 | API p95 < 100 ms at ≥ 50 req/s on a laptop | §7 latency budget, §8 fallbacks |
| G2 | Beat a popularity baseline on MAP@12 / NDCG@12 | §2 retrieval + ranking, §4 split |
| G3 | Bandit value estimated offline with OPE and confidence intervals | §2 bandit + impression log, §3.3 `impressions` |
| G4 | One command rebuilds everything | §2 offline pipeline |
| G5 | Public demo + a design doc readable in 5 minutes | §3.1 two data worlds, this doc |
| G6 | Storefront and admin console (Lighthouse ≥ 85, row visible < 1.5 s) | §2 web app, §5 API |

## 2. Architecture

### 2.1 The big picture

ShelfSense has three halves that run at different times:

- **Offline (batch):** runs on demand on a laptop or Colab. It turns raw data into trained models and an index. Slow is fine here.
- **Online (serving):** the FastAPI service. It answers each request in under 100 ms using what the offline half produced.
- **Web app:** the Next.js storefront and admin console. It only ever talks to the API.

```mermaid
flowchart LR
    subgraph Offline["Offline / batch"]
        RAW[(Raw CSV)] --> ING[Ingest + validate]
        ING --> PQ[(Parquet)]
        PQ --> FE[Feature build]
        FE --> TT[Train two-tower]
        TT --> IDX[Build FAISS index]
        FE --> RK[Train LightGBM ranker]
        TT --> REG[(MLflow registry)]
        RK --> REG
        IDX --> REG
        EXP[Export logs to Parquet] --> OPE[OPE evaluation]
    end

    subgraph Web["Web app (Next.js)"]
        STORE[Storefront]
        ADMIN[Admin console]
        BFF[Next.js server<br/>holds the API key]
        STORE --> BFF
        ADMIN --> BFF
    end

    subgraph Online["Online / serving (FastAPI)"]
        API[API routes]
        PIPE[Recommend pipeline:<br/>features → retrieve → rank → bandit]
        LOGQ[Log queue<br/>batched writes]
        API --> PIPE
        PIPE --> LOGQ
    end

    BFF -->|HTTPS + API key| API
    REG -->|load by alias at startup| PIPE
    PIPE <--> REDIS[(Redis:<br/>features, bandit params,<br/>popular lists)]
    API <--> DB[(MySQL:<br/>products, customers,<br/>impressions, events)]
    LOGQ --> DB
    DB --> EXP
```

**How to read it:** the browser never talks to the API directly. It talks to the Next.js server, which adds the API key and forwards the call (this pattern is often called a "backend for frontend"). The API reads models from MLflow once at startup, keeps fast-changing state in Redis, and stores everything that must last in MySQL.

### 2.2 One recommendation request, step by step

```mermaid
sequenceDiagram
    participant B as Browser
    participant N as Next.js server
    participant A as FastAPI
    participant R as Redis
    participant Q as Log queue
    participant M as MySQL
    B->>N: open home page
    N->>A: POST /v1/recommend (API key)
    A->>R: get user features
    A->>A: user tower → FAISS top-200 → ranker → bandit re-rank
    A->>Q: enqueue 12 impressions (non-blocking)
    A-->>N: 12 items + request_id + propensities
    N-->>B: page with "Recommended for you"
    Q->>M: batched insert (off the request path)
    B->>N: click on item 3 (sendBeacon)
    N->>A: POST /v1/events {request_id, product_id, type}
    A->>M: insert event
    A->>R: update bandit parameters
```

How the bandit learns online (#38, `serving/live_bandit.py`): when a list is served, every shown item the bandit could have chosen is learnt with reward 0 ("no feedback yet"), and the list is remembered in Redis (`imp:{request_id}`). When feedback arrives, only the reward is added (`b += reward · x`), which gives exactly the model that learning the final reward at once would have given. An item of a list is learnt once: a repeat adds only the increase over its best reward so far. The live parameters sit in API memory (one API process) and are copied to Redis every few seconds.

### 2.3 Components and what each one is responsible for

| Component | Code location | Responsibility | Does **not** do |
|---|---|---|---|
| Ingest + validate | `src/shelfsense/data/` | Read raw CSVs, set types, dedupe, write Parquet, fail loudly on bad data (pandera) | Feature engineering |
| Time split | `data/split.py` | Cut train / val / test by date (§4) | Shuffle rows |
| Feature build | `data/features.py`, `ranking/features.py` | User and item features computed only from data before each split boundary | Read future data |
| Evaluation | `eval/metrics.py` | Recall@k, MAP@k, NDCG@k, coverage, novelty | Train anything |
| Retriever | `retrieval/` | Two-tower model: user tower and item tower map to the same vector space; FAISS finds the ~200 nearest items fast | Final ordering |
| Ranker | `ranking/` | LightGBM LambdaRank orders the 200 candidates; calibrated scores become click probabilities | Exploration |
| Bandit | `bandit/` | Re-ranks the top slots (LinUCB / LinTS), returns a **propensity** (the probability it chose each item), learns from feedback | Retrieval |
| OPE | `ope/` | Estimates how a new policy *would* have done from logged impressions (IPS, SNIPS, DM, DR + bootstrap CI) | Serve traffic |
| Simulator | `sim/` | Fake users with a click model, for the simulated A/B test | Pretend to be real traffic (results are labelled simulated) |
| API | `serving/` | HTTP routes, input validation, auth, rate limit, fallbacks, Prometheus metrics | Train models |
| Log writer | `serving/` + `db/` | Queue impressions and events, write them to MySQL in batches | Block the request |
| MySQL | `db/`, `migrations/` | System of record: catalogue, demo customers, sessions, impressions, events, experiments | Hot per-request reads of features |
| Redis | — | Cache: user features, bandit parameters, popular lists. Can be rebuilt from MySQL + offline artefacts | Be the only copy of anything |
| MLflow registry | `docker/` | Versioned models (`retriever`, `ranker`, `bandit-policy`), loaded by alias | Serve predictions |
| Storefront | `web/app/(store)/` | Home page rows, product page "Similar items", cart, event tracking | Talk to MySQL or Redis |
| Admin console | `web/app/admin/` | KPIs, catalogue table, experiments, model versions, behind a password | Change models |
| Monitoring | Prometheus, Grafana, Evidently | Latency, errors, fallbacks, drift | — |

### 2.4 User stories mapped to components

Every PRD user story is owned by at least one named component.

| Story | Summary | Components |
|---|---|---|
| US-1 | 12 relevant items in < 100 ms | API, Retriever, Ranker, Bandit, Redis (§7 budget) |
| US-2 | "Recommended for you" + "Similar items" rows | Storefront, API (`/v1/recommend`, `/v1/products/{id}/similar`), Retriever (item tower neighbours) |
| US-3 | Clicks change what I see next | Storefront event tracking, API (`/v1/events`), Bandit update, MySQL `events` |
| US-4 | New visitor gets sensible items | Cold-start path in API (§6), Redis popular lists |
| US-5 | New items get exposure | Bandit (exploration slots), Simulator (coverage in A/B) |
| US-6 | Admin sees CTR by policy, exploration share, live model | Admin console, API admin routes, MySQL aggregates, MLflow registry |
| US-7 | Evaluate a policy offline first | Impression log (MySQL → Parquet export), OPE |
| US-8 | One dashboard + one-command rollback | Prometheus/Grafana, MLflow aliases, `make` rollback target |
| US-9 | One-command rebuild | Offline pipeline (CLI + Makefile), `uv.lock`, MLflow |

## 3. Data contracts

A **data contract** is a written promise about the shape of a table: which columns exist, their types, and which values are allowed. Code checks the promise automatically, so a bad file stops the pipeline instead of silently producing a bad model.

### 3.1 Two data worlds (private and public)

The [licence review](data_licences.md) found that H&M data, including its product images, can't be redistributed. So ShelfSense keeps two separate worlds that share the **same schemas**:

| | Private world | Public world |
|---|---|---|
| Data | Real H&M CSVs (downloaded locally, gitignored) | Synthetic catalogue and customers generated by our own seeded script |
| Used for | Training, offline metrics, OPE, the eval report | CI tests, the public demo, screenshots |
| Images | None shown | Placeholder images (category / colour swatches) |
| Models | Stay in local MLflow; never pushed to GitHub, GHCR or Hugging Face | Small models trained on synthetic data, safe to ship in the demo image |
| What gets published | Only aggregate metrics and plots | Everything |

Because both worlds use one schema, the same code runs on both. Which world a run uses is a config setting. How the demo connects to real-data results (if at all) is decided in the demo task (#64). **(guess: this split is our reading of the rules; see the licence doc)**

### 3.2 Offline tables (pandera schemas)

These describe the Parquet files that ingest writes. They are checked in code by `src/shelfsense/data/schemas.py` (#11); `make ingest` runs the checks at the end and `make validate` runs them alone. Value ranges were measured on the full H&M data in #10. Only the columns we use are listed; others are dropped at ingest. Every table is also strict: no extra or missing columns, in this order.

**`articles`** (one row per product)

| Column | Type | Checks |
|---|---|---|
| `article_id` | string (10 digits, keeps leading zero) | unique, not null |
| `product_type_name` | category | not null |
| `product_group_name` | category | not null |
| `colour_group_name` | category | not null |
| `section_name` | category | not null |
| `garment_group_name` | category | not null |
| `prod_name` | string | not null (private world only, never published) |

**`customers`** (one row per customer)

| Column | Type | Checks |
|---|---|---|
| `customer_id` | string (64-char lowercase hex hash) | unique, not null |
| `age` | int8, nullable | 16 ≤ age ≤ 100 when present (real data: 16 to 99) |
| `club_member_status` | category, nullable | in {ACTIVE, PRE-CREATE, LEFT CLUB} |
| `fashion_news_frequency` | category, nullable | in {NONE, Regularly, Monthly}. Ingest rewrites the 2 raw rows spelled "None" as "NONE" |

**`transactions`** (one row per item bought)

| Column | Type | Checks |
|---|---|---|
| `t_dat` | date | not null, 2018-09-20 ≤ t_dat ≤ 2020-09-22 |
| `customer_id` | string (same format) | exists in `customers` |
| `article_id` | string (10 digits) | exists in `articles` |
| `price` | float32 | 0 < price ≤ 1. Prices are scaled, not real currency (real data: 0.0000169 to 0.5915); the upper bound of 1 is our choice to catch unscaled prices |
| `sales_channel_id` | int8 | in {1, 2} |
| `quantity` | uint16 | ≥ 1. Added at ingest (#10): identical raw rows are collapsed into one row with a count, so `(t_dat, customer_id, article_id, price, sales_channel_id)` is unique |

Note: the synthetic generator (public world) must produce files that pass these exact schemas.

### 3.3 MySQL schema (online system of record)

MySQL 8 stores everything the online system must remember. Tables are created with SQLAlchemy 2.0 models and Alembic migrations (#36). Redis is only a cache.

| Table | Key columns | Indexes | Why these indexes |
|---|---|---|---|
| `products` | `id` (PK, varchar 32), `name`, `category`, `colour`, `price` (decimal 10,2), `image_url`, `created_at` | PK, `(category, created_at)`, `(created_at)`, FULLTEXT `(name)` | Category filter + "newest first" sort in the catalogue (one index, no sorting); text search on name |
| `customers` | `id` (PK, varchar 64), `display_name`, `age_bucket`, `segment`, `is_demo` | PK, `(is_demo)` | Looked up by id; `(is_demo)` finds the few demo customers among all 1.4 million |
| `sessions` | `id` (PK), `customer_id` (FK, nullable for new visitors), `started_at`, `device` | `(customer_id, started_at)` | "This customer's recent sessions" |
| `impressions` | `id` (PK, bigint auto), `request_id` (uuid), `session_id`, `customer_id`, `product_id` (FK), `rank`, `score`, `propensity`, `is_exploration`, `policy_version`, `ts` | unique `(request_id, rank)`, `(policy_version, ts)`, `(ts, policy_version, is_exploration, product_id, request_id)` | Join events back to the slate; the admin KPIs read a time window from the last index alone (it holds every column they need) |
| `events` | `id` (PK, bigint auto), `request_id`, `product_id` (FK), `type` (enum: `click`, `add_to_cart`), `ts` | `(request_id)`, `(type, ts)` | Match an event to its impression; count clicks per window |
| `experiments` | `id` (PK), `name`, `arm`, `policy_version`, `started_at`, `ended_at`, `results` (JSON, nullable) | PK | A handful of rows; read by the admin console |

Changes from the plan's table, and why:

- `impressions` gets a surrogate `id` and a unique `(request_id, rank)`, because one request writes 12 rows, so `request_id` alone isn't unique.
- `impressions.is_exploration` was added so the admin console can show "exploration share" with a simple `AVG()`.
- `customers.display_name` and `is_demo` were added for the customer switcher (synthetic names only).
- `experiments.results` (JSON) holds A/B and OPE numbers with confidence intervals (#47).
- `events.type` is `click` or `add_to_cart` only. There is no `purchase`, because there is no checkout (PRD non-goals).
- `price` is a decimal and `image_url` points to a placeholder in the public world.

Added while building the migrations (#36):

- `customers` holds every customer, not only demo ones, so an impression can point at any real customer. `display_name` is filled for demo customers only, and the new `(is_demo)` index keeps the demo list fast.
- `impressions.score` and `propensity` are `DOUBLE` (about 16 digits) instead of `FLOAT` (about 7), because OPE divides by the propensity. CHECK constraints keep `propensity` in (0, 1] and `rank` ≥ 1, and `products.price` ≥ 0.
- All times are UTC `DATETIME(6)` (microseconds), so events in the same second keep their order.
- `make seed-db` fills `products` from the articles (category = `product_group_name`, price = median price paid × `price_scale` in `configs/db.yaml`, `created_at` = first sale day) and picks the demo customers: the biggest buyers, each with a different favourite garment group.

```mermaid
erDiagram
    customers ||--o{ sessions : "has"
    customers ||--o{ impressions : "is shown"
    products ||--o{ impressions : "appears in"
    products ||--o{ events : "receives"
    sessions ||--o{ impressions : "groups"
    impressions ||..o{ events : "request_id (logical link)"
    experiments ||..o{ impressions : "policy_version (logical link)"

    products {
        varchar id PK
        varchar name
        varchar category
        varchar colour
        decimal price
        varchar image_url
        datetime created_at
    }
    customers {
        varchar id PK
        varchar display_name
        varchar age_bucket
        varchar segment
        bool is_demo
    }
    sessions {
        varchar id PK
        varchar customer_id FK
        datetime started_at
        varchar device
    }
    impressions {
        bigint id PK
        char request_id
        varchar session_id FK
        varchar customer_id FK
        varchar product_id FK
        int rank
        float score
        float propensity
        bool is_exploration
        varchar policy_version
        datetime ts
    }
    events {
        bigint id PK
        char request_id
        varchar product_id FK
        enum type
        datetime ts
    }
    experiments {
        int id PK
        varchar name
        varchar arm
        varchar policy_version
        datetime started_at
        datetime ended_at
        json results
    }
```

Solid lines are real foreign keys. Dotted lines are **logical links**: the columns match, but there is no foreign key, because `request_id` is not unique on its own in `impressions` and `policy_version` is a label, not a row.

**Getting logs in:** the API never writes to MySQL during a request. It adds each served list's rows to an in-memory queue, and a background task writes the queue every second (or every 1,000 rows) in one transaction (#39, `serving/log_writer.py`). A failed batch is kept and retried; rows are dropped only when 500,000 are waiting. `impressions.policy_version` holds the policy and its version together (`linucb:v1`, `fallback:popular`), so "CTR by policy" is one `GROUP BY`. A `customer_id` not in `customers` is stored as NULL, and each new `session_id` gets a `sessions` row.

**Getting logs back offline:** `make export-logs` (#39) copies `impressions` and `events` to Parquet in chunks, optionally for one time window; `join_rewards` joins them on `(request_id, product_id)`, giving each shown item its reward. OPE reads only the Parquet export, never the live database.

### 3.4 Redis keys (cache only)

| Key pattern | Holds | Rebuilt from |
|---|---|---|
| `feat:meta` | Which feature snapshot is loaded, the user-column order, the row of a brand-new visitor | `make load-redis` |
| `feat:user:{customer_id}` | User feature values + the articles they bought before (units, days since), newest 100 | `make load-redis` (offline feature tables) |
| `feat:items` | The whole item feature table (read once at API startup) | `make load-redis` |
| `pop:global` | Popular item list for cold start and fallbacks (best sellers of the last 14 days) | `make load-redis` |
| `bandit:{policy_version}` | Live bandit parameters (matrices A and b), copied from API memory every 5 s and at shutdown (#38) | The frozen policy in MLflow (learning since then is lost; replaying `events` from MySQL after #39) |
| `imp:{request_id}` | One served list: every shown product, the bandit features of the ones it could have chosen, the best reward each got so far. Expires after 24 h **(guess)** | Not rebuilt: feedback on an expired list gets 404 |

If Redis is wiped, all of it can be rebuilt. Nothing lives only in Redis.

## 4. Train, validation and test split

**Rule:** split by **time**, never at random.

```
|------------------- train -------------------|-- val --|-- test --|
                                          week T-2    week T-1   last week
```

- **Train:** all transactions up to the end of week T-2.
- **Validation:** week T-1 (used for early stopping and tuning).
- **Test:** the last week (touched once per model, for the final number).
- Week lengths are configurable. The H&M data is said to end on 2020-09-22 **(to verify in #10)**.

**Why random splits leak.** A recommender is always asked to predict the **future** from the **past**. With a random split, a purchase from September can land in training while a purchase from August by the same customer lands in test. The model then "predicts" August using knowledge of September, for example that an item became popular later. Offline scores look great and then collapse in real use. The same goes for features: popularity, recency and user history must be computed only from data **before** each split boundary. #12 adds a test that fails if any val/test row is earlier than its boundary.

## 5. API contract summary

This is a summary. The full contract will live in `docs/openapi.yaml` (#8), and the web app's TypeScript types will be generated from it (#50).

| Method and path | Purpose | Who calls it |
|---|---|---|
| `POST /v1/recommend` | Top-K items for a customer. Request: `customer_id` (optional for new visitors), `k` (default 12, max 50), `context` (`ts`, `channel`). Response: `request_id`, `policy`, `model_versions`, `items[]` with `product_id`, `score`, `rank`, `propensity`, `is_exploration` | Storefront home page |
| `POST /v1/events` | Record a `click` or `add_to_cart` with its `request_id`; stores it in MySQL and updates the bandit | Storefront |
| `POST /v1/feedback` | Raw reward for the bandit (`request_id`, `product_id`, `reward`); returns 204 | Simulator, tests |
| `GET /v1/products` | Catalogue browse/search: `category`, `q`, `page` | Storefront, admin |
| `GET /v1/products/trending?k=12` | Best sellers from the popular list (no models, not logged) | Storefront home page |
| `GET /v1/products/{id}` | One product | Product page |
| `GET /v1/products/{id}/similar?k=8` | Nearest items from the item tower | Product page |
| `GET /v1/customers/demo` | Demo customers for the switcher | Storefront header |
| `GET /v1/admin/kpis?window=24h` | CTR by policy, exploration share, coverage, p95 | Admin console |
| `GET /v1/admin/experiments` | A/B and OPE results with CIs | Admin console |
| `GET /v1/admin/models` | Live model versions and when they were promoted | Admin console |
| `GET /health`, `GET /ready`, `GET /metrics` | Liveness, readiness (false until models load), Prometheus | Docker, Prometheus |

Changes from the plan's sketch: the field is `customer_id` (matching MySQL) instead of `user_id`, and `/v1/feedback` takes a numeric `reward` instead of a `purchase` event. The browser only uses `/v1/events`, which calls the same bandit update internally. **(guess: open to change while writing #8)**

## 6. Cold start

"Cold start" means we have no history to learn from: either the **customer** is new or the **item** is new.

**Unknown or new customer**

1. Their candidates are `pop:global`, the recent best-sellers (#37). The ranker scores them for "a customer with no purchases and no age", the same row the feature build gives such a customer. Per-segment lists (`pop:{segment}`) are left out for now: a visitor Redis doesn't know has no segment either.
2. The bandit still re-ranks the top slots, so some exploration happens from the first request.
3. After the first clicks in a session, the bandit's updates start to personalise the list.
4. Customers with very little history (fewer than N purchases, **N is a guess, tuned later**) get a blend of the popularity list and the model's list.

The storefront's "new visitor" option in the switcher uses this path (US-4).

**New item (no sales yet)**

1. **Content features:** the item tower is built so it can embed an item from its attributes (category, colour, price bucket) even without an ID embedding. So a new item still has a vector, can be retrieved by FAISS, and has "similar items".
2. **Bandit boost:** LinUCB and LinTS are naturally more uncertain about items they haven't seen, and that uncertainty raises their chance of being explored. A small number of slots are reserved for exploration so new items are guaranteed some exposure (US-5). How many slots is decided in #32.

## 7. Latency budget

The whole request must take **p95 < 100 ms** (95 out of 100 requests finish within 100 ms). Each stage gets a share, and #44 measures each stage against it.

| Stage | Budget (p95) |
|---|---|
| Feature fetch (Redis) | 5 ms |
| User-tower inference | 10 ms |
| FAISS top-200 search | 10 ms |
| Ranker on 200 rows | 25 ms |
| Bandit re-rank + enqueue logs | 10 ms |
| Overhead (HTTP, validation, serialisation) | 20 ms |
| **Sum of budgets** | **80 ms** |
| Headroom | 20 ms |
| **Total p95 target** | **< 100 ms** |

Notes:

- These numbers are **(guess)** until #44 measures them.
- Adding per-stage p95s gives a cautious estimate, because the slowest moments of each stage rarely happen in the same request.
- Writing to MySQL is **not** in the budget: logs go into an in-memory queue and are written in batches in the background (#39 requires logging to add < 5 ms p95).
- If any stage blows its budget, the request can still finish with a fallback (§8).

## 8. Failure modes and fallbacks

Rule: **the API returns a useful list instead of an error whenever it can.** Every fallback increments a Prometheus counter, and the response's `policy` field says which path served it (for example `fallback:popular`), so fallbacks are visible on the dashboard and are never logged as normal bandit traffic in OPE.

| Failure | What the user sees | What the system does | How we notice |
|---|---|---|---|
| Redis down (or slower than 20 ms **(guess)** for one lookup) | A popularity list | Skip personal features; serve a popular list kept in API memory since startup | Fallback counter, Redis health in `/ready` |
| Model fails to load at startup | A popularity list | Serve popularity only and say so in `/ready` (`serving_mode: popularity_only`). No automatic fallback to older versions: the models depend on each other's versions, so a rollback is a deliberate alias move | Startup log, model version gauge |
| Request too slow (timeout, e.g. 80 ms **(guess)**) | A cached popular list | Cancel the slow stage and return the fallback | Timeout counter |
| FAISS index missing or mismatched with the model | A popularity list | Refuse to load a mismatched pair (versions are registered together) | `/ready`, startup log |
| Redis down during feedback | `POST /v1/feedback` answers 503; nothing is learnt | Caller sends it again later; a list that could not be remembered gets 404 | Warning in the API log, `lost_lists` count |
| MySQL down or slow | Normal recommendations | Logs stay in the queue (bounded); when it's full, the oldest logs are dropped and counted. Catalogue pages return 503 | Dropped-log counter, DB health |
| Bad model promoted | Worse recommendations | Roll back the registry alias with one command (US-8) | Dashboard, drift report |
| API down | Storefront shows a fallback list | The web app renders a static "popular" row so the page still works | Web health check, Playwright |

## 9. Security

- **API key:** every `/v1/*` call needs an `X-API-Key` header. Only the Next.js server holds the key (in an environment variable). The browser calls the Next.js server, which adds the key, so the key never reaches the browser.
- **Admin password:** the admin console sits behind one password from an environment variable (#57). Admin API routes need a separate admin key.
- **Rate limit:** a simple per-key and per-IP limit returns 429 when exceeded (#42). The exact numbers are a **(guess)**, set so the 50 req/s load test passes.
- **Input limits:** `k ≤ 50`, page sizes capped, strings length-limited; invalid input returns 422.
- **CORS:** only the web app's origin is allowed.
- **No PII:** H&M customer IDs are already hashed, and the public demo uses synthetic customers with made-up display names. No names, emails or addresses are stored. Logs carry IDs, never personal data.
- **Secrets:** nothing secret in the repo; `.env` is gitignored and an `.env.example` lists the variable names only.

## 10. Open questions

| Question | Decided in |
|---|---|
| FAISS HNSW vs IVF | [ADR-002](adr/ADR-002-faiss-index-type.md) (Accepted: exact Flat, measured in #22) |
| LinTS vs LinUCB as the production policy | [ADR-004](adr/ADR-004-linucb-as-production-bandit-policy.md) (Accepted: LinUCB) |
| Number of exploration slots | #32 |
| Reward values for `click` vs `add_to_cart` | #38: `add_to_cart` 1.0 (closest to the purchase the ranker predicts), `click` 0.2 **(guess)**; `feedback:` in `configs/serving.yaml` |
| How the public demo relates to real-data models | #64 |
| Exact rate-limit numbers and timeout | #42, #44 |
