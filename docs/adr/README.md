# Architecture decision records

An **architecture decision record (ADR)** is a short note about one important design choice: what problem we had, what we chose, what else we could have chosen, and what the choice costs us. The [design doc](../design.md) says *how* ShelfSense works; the ADRs say *why* it works that way.

ADRs are never rewritten to change history. If a decision changes, a new ADR replaces the old one and the old one's status becomes "Superseded by ADR-0XX".

**Status values:** *Proposed* (written down, not yet decided), *Accepted* (decided, code follows it), *Superseded* (replaced by a newer ADR).

Words marked **(guess)** haven't been measured yet. Words marked **(to verify)** are third-party claims that still need checking against the source.

| ADR | Decision | Status |
|---|---|---|
| [ADR-001](ADR-001-two-stage-retrieval-and-ranking.md) | Two-stage retrieval + ranking instead of a single model | Accepted |
| [ADR-002](ADR-002-faiss-index-type.md) | FAISS index type for candidate retrieval: exact Flat (measured against HNSW and IVF) | Accepted |
| [ADR-003](ADR-003-lightgbm-lambdarank-ranker.md) | LightGBM LambdaRank for the ranker | Accepted |
| [ADR-004](ADR-004-linucb-as-production-bandit-policy.md) | Production bandit policy: LinUCB (measured against Linear Thompson Sampling) | Accepted |
| [ADR-005](ADR-005-redis-for-online-state.md) | Redis for online state | Accepted |
| [ADR-006](ADR-006-time-based-split-and-evaluation.md) | Time-based split and evaluation protocol | Accepted |
| [ADR-007](ADR-007-mysql-system-of-record.md) | MySQL as system of record, Redis as cache | Accepted |
| [ADR-008](ADR-008-nextjs-app-router-ssr.md) | Next.js App Router with server-side rendering for the storefront | Accepted |
| [ADR-009](ADR-009-frontend-only-talks-to-api.md) | Frontend talks only to the API, with types generated from OpenAPI | Accepted |

## Template

Copy this for a new ADR and name the file `ADR-0XX-short-title.md`.

```markdown
# ADR-0XX: <title>

- **Status:** Proposed | Accepted | Superseded by ADR-0YY
- **Date:** YYYY-MM-DD
- **Related:** <design doc sections, issues>

## Context

What problem are we solving, and what limits us?

## Decision

What we chose, in one or two sentences, then any detail.

## Alternatives considered

Each option we didn't pick, and why not.

## Consequences

- **+** What gets better.
- **−** What it costs us, or what we must now watch.
```
