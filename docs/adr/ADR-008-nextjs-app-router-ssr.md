# ADR-008: Next.js App Router with server-side rendering for the storefront

- **Status:** Accepted
- **Date:** 2026-12-11
- **Related:** [ADR-009](ADR-009-frontend-only-talks-to-api.md), [design.md §2](../design.md#2-architecture), [§9](../design.md#9-security), #49–#62

## Context

The storefront and admin console must show the "Recommended for you" row quickly (visible in under 1.5 s, Lighthouse ≥ 85, PRD goal G6), keep the API key out of the browser (design §9), and give product pages real HTML that search engines can read.

## Decision

Build the web app with **Next.js (App Router) and TypeScript**. Pages that show recommendations or products are **rendered on the server**: the Next.js server calls the API with the key, then sends finished HTML to the browser. The same Next.js server acts as the "backend for frontend" proxy for browser-side calls such as `/v1/events` ([ADR-009](ADR-009-frontend-only-talks-to-api.md)). Client-side interactivity (cart, customer switcher, admin charts) uses client components with TanStack Query.

## Alternatives considered

- **Plain React single-page app (e.g. Vite):** simpler to host, but the browser must download JavaScript before it can even ask for recommendations, so the row appears later; product pages start empty for crawlers; and a separate proxy would still be needed to hide the API key.
- **Next.js Pages Router:** works, but the App Router is the current default for new Next.js projects **(to verify at #49)** and supports server components directly.
- **Server-rendered templates from FastAPI (Jinja):** one less service, but mixes UI with the API and is not the stack this portfolio aims to show.

## Consequences

- **+** Faster first paint for the recommendation row **(guess, checked with Lighthouse in #62)** and crawlable product pages.
- **+** The API key stays on the server by design.
- **−** A Node.js server must run (in Docker Compose and in the demo deploy), not just static files.
- **−** Server vs client components add a learning curve; caching must be turned off for personalised pages so one customer never sees another's row.
