# ADR-007: MySQL as system of record, Redis as cache

- **Status:** Accepted
- **Date:** 2026-12-11
- **Related:** [ADR-005](ADR-005-redis-for-online-state.md), [design.md §3.3](../design.md#33-mysql-schema-online-system-of-record), #36, #39, #41, #70

## Context

The online system must keep data that has to last and be queried: the catalogue, demo customers, sessions, every served slate with its propensity (`impressions`, needed for OPE), and click / add-to-cart `events`. The admin console needs SQL aggregates such as CTR by policy over a time window. Losing impressions would break off-policy evaluation.

## Decision

Use **MySQL 8** as the **system of record**, with SQLAlchemy 2.0 models and Alembic migrations (#36). Tables and indexes are in design §3.3. **Redis is only a cache** ([ADR-005](ADR-005-redis-for-online-state.md)); nothing lives only in Redis. Writes of impressions and events are batched off the request path (#39). OPE reads a Parquet export, never the live database.

## Alternatives considered

- **Redis only:** one fewer service, but no joins, no ad-hoc SQL for the admin console, and durability depends on Redis persistence settings. A cache shouldn't be the only copy of the impression log.
- **PostgreSQL:** would work equally well for this schema. MySQL was chosen because SQL-database skills with MySQL are a goal of this portfolio and the schema uses nothing Postgres-specific, so switching later would be cheap.
- **SQLite:** zero setup, but a single file with limited concurrent writes; a poor fit for an API with several workers plus a background log writer.
- **Files (Parquet/JSON logs) only:** fine for offline jobs, but the admin console can't query them live.

## Consequences

- **+** Real schema, indexes, foreign keys and migrations; admin KPIs are plain SQL.
- **+** The impression log is durable, so OPE and the A/B results are reproducible.
- **−** One more service to run, migrate, back up and retain (#70).
- **−** The managed MySQL option for the public demo is still open (#64).
