"""What the API knows about itself while it runs: are the models loaded, what it read
from Redis and MySQL, and how to check them.

One `ServingState` lives on `app.state.serving` for the whole life of the process.
The routes only read it. The startup code (`app.py`) writes it.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from shelfsense.serving.latency import LatencyLog
from shelfsense.serving.metrics import Metrics
from shelfsense.serving.models import (
    AdminSettings,
    CatalogueSettings,
    FeedbackSettings,
    RecommendSettings,
)

if TYPE_CHECKING:
    import redis.asyncio as aioredis

    from shelfsense.serving.admin import KpiCache
    from shelfsense.serving.admin_db import AdminQueries
    from shelfsense.serving.catalogue import Catalogue, CatalogueQueries
    from shelfsense.serving.feature_store import StoreData
    from shelfsense.serving.log_writer import LogWriter
    from shelfsense.serving.models import LoadedModels
    from shelfsense.serving.pipeline import Recommender
    from shelfsense.serving.reward_log import RewardLog
    from shelfsense.serving.security import RateLimits


class ModelStatus(StrEnum):
    """Where model loading is. It only ever moves forward: loading -> loaded or failed."""

    LOADING = "loading"  # still loading the models and the FAISS index: not ready yet
    LOADED = "loaded"  # everything loaded: serve normal recommendations
    FAILED = "failed"  # loading or the warm-up failed: popularity lists only


# A function that answers "is this database reachable?" without blocking the server.
DependencyCheck = Callable[[], Awaitable[bool]]


@dataclass
class ServingState:
    """Shared, process-wide state of the API.

    `redis_check` and `mysql_check` stay `None` until those connections exist. A missing
    check counts as "down", so `/ready` never claims a database it cannot see.

    `models` is set (together with `model_status = LOADED`) once every model is loaded
    and warmed up. If that fails, `load_error` says why and `model_status` is `FAILED`.
    `models_settled` is set once loading has ended either way.

    For `POST /v1/recommend`:

    * `store`: what was read from Redis at startup (snapshot details, item features,
      popular list) and `catalogue`: the product cards read from MySQL. Both stay `None`
      until they could be read; the API keeps trying in the background.
    * `recommender`: the models and the store together, built once both exist.
    * `redis`: the connection used for each request's customer lookup.
    * `fallbacks`: how many requests got the popular list instead, by reason
      (`models_unavailable`, `redis_unavailable`, `timeout`, `error`).

    For `POST /v1/feedback`:

    * `feedback`: its settings; `reward_log`: where every feedback call is written
      (`None` = not written, as in most tests).
    * `feedback_lock`: one feedback at a time reads and updates an item's best reward,
      so two copies of the same click can't both be learnt.
    * `lost_lists`: served lists that could not be remembered in Redis (feedback on
      them will get 404).

    `log_writer` queues every served list and every storefront event and writes them
    to MySQL in batches, off the request path (`None` = not logged, as in most tests).

    For `POST /v1/events`: `event_outcomes` counts what happened to each event's reward
    (`learned`, `nothing_new`, `not_learnable`, `unknown_list`, `redis_unavailable`).

    For the catalogue routes: `catalogue_db` asks MySQL (`None` = no database: those
    routes answer 503), giving up after `catalogue_settings.timeout_ms`.

    For the admin routes: `admin_key` is the key `X-Admin-Key` must match (`None` =
    every admin request gets 401), `admin_db` asks MySQL (`None` = 503), `kpi_cache`
    keeps each window's KPIs for `admin_settings.refresh_seconds`, and `latency` holds
    recent `/v1/recommend` times for the p95.

    For every keyed route: `api_key` is the key `X-API-Key` must match (`None` = every
    keyed request gets 401), and `limits` holds the rate-limit buckets and the request
    size limit (`security.py`).

    For Prometheus (`GET /metrics`): `metrics` holds the request, stage, fallback and
    model version metrics (`metrics.py`).
    """

    model_status: ModelStatus = ModelStatus.LOADING
    models: LoadedModels | None = None
    load_error: str | None = None
    redis_check: DependencyCheck | None = None
    mysql_check: DependencyCheck | None = None
    models_settled: asyncio.Event = field(default_factory=asyncio.Event)
    settings: RecommendSettings = field(default_factory=RecommendSettings)
    redis: aioredis.Redis | None = None
    store: StoreData | None = None
    catalogue: Catalogue | None = None
    recommender: Recommender | None = None
    fallbacks: Counter[str] = field(default_factory=Counter)
    feedback: FeedbackSettings = field(default_factory=FeedbackSettings)
    reward_log: RewardLog | None = None
    feedback_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    lost_lists: int = 0
    log_writer: LogWriter | None = None
    event_outcomes: Counter[str] = field(default_factory=Counter)
    catalogue_db: CatalogueQueries | None = None
    catalogue_settings: CatalogueSettings = field(default_factory=CatalogueSettings)
    admin_key: str | None = None
    admin_db: AdminQueries | None = None
    admin_settings: AdminSettings = field(default_factory=AdminSettings)
    kpi_cache: KpiCache = field(default_factory=lambda: _new_kpi_cache())
    latency: LatencyLog = field(default_factory=LatencyLog)
    api_key: str | None = None
    limits: RateLimits = field(default_factory=lambda: _new_rate_limits())
    metrics: Metrics = field(default_factory=Metrics)


def _new_kpi_cache() -> KpiCache:
    # Imported here: admin.py imports this module, so a top-level import would be a loop.
    from shelfsense.serving.admin import KpiCache

    return KpiCache()


def _new_rate_limits() -> RateLimits:
    # Imported here for the same reason as above (security.py imports health.py, which
    # imports this module).
    from shelfsense.serving.security import RateLimits

    return RateLimits()
