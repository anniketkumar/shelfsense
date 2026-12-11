# ADR-005: Redis for online state

- **Status:** Accepted
- **Date:** 2026-12-11
- **Related:** [ADR-007](ADR-007-mysql-system-of-record.md), [design.md §3.4](../design.md#34-redis-keys-cache-only), [§8](../design.md#8-failure-modes-and-fallbacks)

## Context

Each recommend request needs some fast-changing state: the customer's feature vector, the bandit's parameters (which change after every click), and popular lists for cold start and fallbacks. Feature fetch has a 5 ms p95 budget **(guess)**. The bandit must see updates from `/v1/events` on the next request, even if the API runs more than one worker process.

## Decision

Keep online state in **Redis**, using the keys in design §3.4 (`feat:user:{customer_id}`, `pop:{segment}`, `pop:global`, `bandit:{policy_version}`). Redis is a **cache only**: everything in it can be rebuilt from MySQL and offline artefacts ([ADR-007](ADR-007-mysql-system-of-record.md)).

## Alternatives considered

- **Python memory inside the API process:** fastest, but each worker would hold its own copy of the bandit parameters, so updates would not be shared, and a restart would lose them.
- **Read everything from MySQL per request:** one less service, but likely too slow for the 5 ms slice under load **(guess, measured in #44)**, and it would put hot reads on the system of record.
- **A feature store (e.g. Feast):** the "real company" answer, but a lot of setup for three key patterns.

## Consequences

- **+** Shared, fast state for all API workers; small reads are typically sub-millisecond on a local network **(to verify in #44)**.
- **+** Losing Redis loses nothing permanent.
- **−** One more service in Docker Compose to run and monitor.
- **−** If Redis is down, personalisation stops and the API serves popular lists kept in memory (§8). This is visible via a fallback counter.
