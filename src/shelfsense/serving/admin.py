"""The admin console's routes. Every one needs the ``X-Admin-Key`` header.

* ``GET /v1/admin/kpis``: click-through rate by policy (in total and per time slot, for
  the admin page's chart), exploration share and catalogue coverage, counted by MySQL
  (``admin_db.py``), plus the p95 latency of ``/v1/recommend`` from memory
  (``latency.py``). 503 only when there is no earlier
  answer and MySQL is down or slow.
* ``GET /v1/admin/experiments``: the ``experiments`` table. 503 when MySQL is down or
  slower than ``admin.timeout_ms``.
* ``GET /v1/admin/models``: the registered model versions the API loaded at startup.
  Never 503 (an empty list while the models are loading or if loading failed).

The admin key
-------------

The key comes from the ``SHELFSENSE_ADMIN_KEY`` environment variable. Only the
Next.js server knows it (the admin console's password, #57, is a separate thing). A
missing or wrong key gets **401** before anything else is looked at. If the variable is
not set at all, every admin request gets 401: the routes stay locked rather than open.
The check and the admin key's rate limit are shared with the API key (``security.py``).

Why the KPIs are kept for a while
---------------------------------

Counting a window means reading every impression in it. On 3 million made-up
impressions, "30d" took about 11 s and "24h" about 0.2 s, so an answer computed per
request could not stay under 300 ms once there is real (simulated) traffic. So, per
window:

1. The first request starts the count and waits for it up to ``admin.timeout_ms``.
   If it is not done by then: 503 (the count goes on; ask again in a moment).
2. Later requests get that answer at once. ``generated_at`` says when it was counted.
3. Once the answer is older than ``admin.refresh_seconds``, the next request still gets
   it at once, and a new count starts in the background. One count per window at a
   time, so a busy admin page never piles up queries.

If MySQL is down, the last answer keeps being sent (with its old ``generated_at``).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from typing import Annotated, Any, Final

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.security import APIKeyHeader

from shelfsense.serving.admin_db import AdminQueries
from shelfsense.serving.health import State
from shelfsense.serving.schemas import (
    CtrPoint,
    Error,
    ExperimentList,
    Kpis,
    ModelInfo,
    ModelList,
    PolicyCtr,
    Window,
)
from shelfsense.serving.security import KEYED, check_key
from shelfsense.serving.state import ServingState

logger = logging.getLogger(__name__)


ADMIN_KEY_ENV: Final = "SHELFSENSE_ADMIN_KEY"
BAD_KEY: Final = "Invalid or missing admin key"
ADMIN_DOWN: Final = "Admin data temporarily unavailable"
KPIS_NOT_READY: Final = "The KPIs are still being counted. Try again in a few seconds."

WINDOWS: Final[dict[str, dt.timedelta]] = {
    "1h": dt.timedelta(hours=1),
    "24h": dt.timedelta(hours=24),
    "7d": dt.timedelta(days=7),
    "30d": dt.timedelta(days=30),
}
# The time slot of each window's CTR chart: 12, 24, 28 and 30 points.
BUCKETS: Final[dict[str, dt.timedelta]] = {
    "1h": dt.timedelta(minutes=5),
    "24h": dt.timedelta(hours=1),
    "7d": dt.timedelta(hours=6),
    "30d": dt.timedelta(days=1),
}

# Reads the header and documents it as the "AdminKey" security scheme in /openapi.json.
# auto_error=False: a missing header comes through as None, so the 401 body below is
# the same for "missing" and "wrong".
_admin_key_header = APIKeyHeader(name="X-Admin-Key", scheme_name="AdminKey", auto_error=False)


async def require_admin_key(
    request: Request, state: State, given: Annotated[str | None, Depends(_admin_key_header)]
) -> None:
    """401 unless ``X-Admin-Key`` is exactly the configured admin key; 429 over the admin
    rate limit (``security.py``)."""
    check_key(state.limits, request, given, state.admin_key, "admin", BAD_KEY)


router = APIRouter(
    tags=["admin"],
    dependencies=[Depends(require_admin_key)],
    responses=KEYED,
)

_UNAVAILABLE: dict[int | str, dict[str, Any]] = {
    status.HTTP_503_SERVICE_UNAVAILABLE: {"model": Error}
}


# ------------------------------------------------------------------ KPI cache


class KpiCache:
    """The newest KPIs of each window, refreshed in the background (see the module doc).

    Args:
        refresh_seconds: an answer older than this starts a new count.
        clock: seconds that only go forward (tests pass a fake clock).
    """

    def __init__(
        self, refresh_seconds: float = 60.0, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.refresh_seconds = refresh_seconds
        self._clock = clock
        self._answers: dict[str, tuple[float, Kpis]] = {}
        self._counting: dict[str, asyncio.Task[Kpis]] = {}

    async def get(
        self, window: str, count: Callable[[], Awaitable[Kpis]], wait_seconds: float
    ) -> Kpis | None:
        """The KPIs of ``window``, or ``None`` if there are none yet and the count did not
        finish within ``wait_seconds``."""
        kept = self._answers.get(window)
        if kept is not None and self._clock() - kept[0] < self.refresh_seconds:
            return kept[1]
        task = self._counting.get(window)
        if task is None:
            task = asyncio.create_task(self._count(window, count))
            self._counting[window] = task
        if kept is not None:
            return kept[1]  # slightly old, but at once; the new count runs meanwhile
        try:
            # shield: giving up waiting must not stop the count itself.
            return await asyncio.wait_for(asyncio.shield(task), timeout=wait_seconds)
        except TimeoutError:
            logger.warning("Counting the %s KPIs took longer than %g s.", window, wait_seconds)
        except Exception:
            pass  # already logged by _count
        return None

    async def _count(self, window: str, count: Callable[[], Awaitable[Kpis]]) -> Kpis:
        try:
            kpis = await count()
        except Exception:
            logger.exception("Could not count the %s KPIs.", window)
            raise
        else:
            self._answers[window] = (self._clock(), kpis)
            return kpis
        finally:
            self._counting.pop(window, None)

    async def close(self) -> None:
        """Stop waiting for counts still running (at shutdown)."""
        for task in list(self._counting.values()):
            task.cancel()
        for task in list(self._counting.values()):
            with suppress(asyncio.CancelledError, Exception):  # cancelled or failed: done
                await task


# ------------------------------------------------------------------ routes


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _admin_db(state: ServingState) -> AdminQueries:
    if state.admin_db is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=ADMIN_DOWN)
    return state.admin_db


async def count_kpis(state: ServingState, db: AdminQueries, window: str) -> Kpis:
    """Count one window's KPIs now (MySQL in a worker thread, p95 from memory)."""
    length = WINDOWS[window]
    until = utc_now()
    bucket = BUCKETS[window]
    counts = await asyncio.to_thread(db.window_counts, until - length, until, bucket)
    return Kpis(
        window=window,  # type: ignore[arg-type]  # one of WINDOWS' keys = the Window values
        generated_at=until,
        ctr_by_policy=[
            PolicyCtr(
                policy=p.policy,
                impressions=p.impressions,
                clicks=p.clicks,
                ctr=p.clicks / p.impressions if p.impressions else None,
            )
            for p in counts.policies
        ],
        exploration_share=counts.exploration_share,
        coverage=counts.coverage,
        latency_p95_ms=state.latency.p95(length.total_seconds()),
        bucket_seconds=int(bucket.total_seconds()),
        ctr_series=[
            CtrPoint(
                start=b.start,
                policy=b.policy,
                impressions=b.impressions,
                clicks=b.clicks,
                ctr=b.clicks / b.impressions if b.impressions else None,
            )
            for b in counts.series
        ],
    )


@router.get(
    "/v1/admin/kpis",
    operation_id="getKpis",
    summary="Key metrics over a time window",
    responses=_UNAVAILABLE,
)
async def kpis(
    state: State,
    window: Annotated[Window, Query(description="How far back to look.")] = "24h",
) -> Kpis:
    """CTR by policy, exploration share and catalogue coverage from MySQL, and the p95
    latency of `/v1/recommend`. Counted at most every `admin.refresh_seconds`;
    `generated_at` says when."""
    db = _admin_db(state)
    found = await state.kpi_cache.get(
        window,
        lambda: count_kpis(state, db, window),
        wait_seconds=state.admin_settings.timeout_ms / 1000,
    )
    if found is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=KPIS_NOT_READY)
    return found


@router.get(
    "/v1/admin/experiments",
    operation_id="listExperiments",
    summary="A/B test and off-policy evaluation results",
    responses=_UNAVAILABLE,
)
async def experiments(state: State) -> ExperimentList:
    """Every row of the `experiments` table (one per arm), newest first."""
    db = _admin_db(state)
    timeout_ms = state.admin_settings.timeout_ms
    try:
        arms = await asyncio.wait_for(asyncio.to_thread(db.experiments), timeout_ms / 1000)
    except TimeoutError:
        logger.warning("The experiments query took longer than %g ms.", timeout_ms)
    except Exception:
        logger.exception("The experiments query failed.")
    else:
        return ExperimentList(experiments=arms)
    raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=ADMIN_DOWN)


@router.get(
    "/v1/admin/models",
    operation_id="listModels",
    summary="Model versions the API is serving",
)
async def models(state: State) -> ModelList:
    """The registered versions the API loaded at startup, and when each got its alias.
    Empty while the models are loading, or if loading failed (see `/ready`)."""
    loaded = state.models
    if loaded is None:
        return ModelList(models=[])
    return ModelList(
        models=[
            ModelInfo(
                name=entry.name,  # type: ignore[arg-type]  # set from the three fixed roles
                version=entry.version,
                alias=entry.alias,
                promoted_at=entry.promoted_at,
            )
            for entry in loaded.registry
        ]
    )
