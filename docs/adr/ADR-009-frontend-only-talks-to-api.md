# ADR-009: Frontend talks only to the API, with types generated from OpenAPI

- **Status:** Accepted
- **Date:** 2026-12-11
- **Related:** [ADR-008](ADR-008-nextjs-app-router-ssr.md), [`openapi.yaml`](../openapi.yaml), [design.md §5](../design.md#5-api-contract-summary), #50

## Context

The web app needs products, recommendations and admin metrics. It could read MySQL and Redis directly, or go through the FastAPI service. The TypeScript code also needs to know the exact shape of every request and response, and those shapes will change while the API is built.

## Decision

1. **The web app talks only to the API.** It never connects to MySQL, Redis or MLflow. The browser talks to the Next.js server, which adds `X-API-Key` (or `X-Admin-Key` for admin routes) and forwards the call.
2. **`docs/openapi.yaml` is the single source of truth** for the API's shape. TypeScript types are generated from it with `openapi-typescript` (#50), and CI fails if the generated file is out of date.

## Alternatives considered

- **Next.js reads the database directly:** fewer hops, but business rules (fallbacks, logging impressions with propensities, auth, rate limits) would be duplicated in two languages, and the bandit would miss events.
- **Hand-written TypeScript types:** quick to start, but silently drift from the API as fields change.
- **GraphQL or tRPC:** good tools, but tRPC needs a TypeScript backend and GraphQL adds a second schema language next to OpenAPI.

## Consequences

- **+** One place enforces auth, validation, logging and fallbacks.
- **+** A breaking API change shows up as a TypeScript compile error, not a runtime bug.
- **−** Every new screen needs an API route first.
- **−** One extra network hop (browser → Next.js → API); small, but it counts toward the 1.5 s row target.
