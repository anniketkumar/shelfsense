"""Builds the FastAPI app.

`create_app()` is a "factory": every call returns a new app with its own state, so each
test gets a fresh one. Uvicorn calls it too (`make serve` uses `--factory`).

What happens at startup, all in the background while the server already answers:

1. **Models**: the registered models are loaded and warmed up (`models.py`). `/ready`
   answers 503 until this has finished.
2. **Feature store and catalogue**: the snapshot details, item features and popular list
   are read from Redis (`make load-redis`), and the product cards from MySQL
   (`make seed-db`). If either is unreachable, the API tries again every
   `recommend.retry_seconds` until it works.
3. Once both are done, the models and the data are joined into one `Recommender`. Its
   bandit continues from the copy saved in Redis (`bandit:{policy_version}`) if there
   is one, otherwise from the frozen policy in MLflow.
4. **Saver**: every `feedback.save_seconds`, the live bandit is copied to Redis and the
   reward log is written to disk; once more at shutdown (see `live_bandit.py`).
5. **Log writer**: served lists wait in memory and are written to MySQL in batches
   every `logs.flush_seconds`; what is left is written at shutdown (`log_writer.py`).
6. **Admin key**: read from `SHELFSENSE_ADMIN_KEY` for the `/v1/admin` routes
   (`admin.py`). Not set = those routes answer 401.

Every request passes through `observe.py` first: it gets a `request_id` (on every log
line about it and in the `X-Request-ID` header) and is counted in the Prometheus
metrics served at `/metrics` (`metrics.py`). The log format itself (one JSON object per
line) is set by `configs/logging.yaml` (`make serve`, see `logs.py`).

The API key (`SHELFSENSE_API_KEY`) and the allowed web origins
(`SHELFSENSE_ALLOWED_ORIGINS`) are read when the app is built, not at startup; the rate
limits and the body size limit come from `security:` in the config (`security.py`).

Slow work (loading files, MLflow, MySQL) never runs on the event loop itself, so the
server stays responsive while it runs.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from shelfsense import __version__
from shelfsense.serving import admin, events, feedback, health, products, recommend
from shelfsense.serving.latency import LatencyLog
from shelfsense.serving.log_writer import LogWriter, WriteBatch, mysql_writer
from shelfsense.serving.models import (
    LoadedModels,
    ServingConfig,
    load_and_warm_up,
    load_serving_config,
)
from shelfsense.serving.observe import ObserveRequests
from shelfsense.serving.security import (
    KEYED,
    BodySizeLimit,
    allowed_origins,
    api_key,
    require_api_key,
)
from shelfsense.serving.state import DependencyCheck, ModelStatus, ServingState

if TYPE_CHECKING:
    import redis.asyncio as aioredis

    from shelfsense.serving.admin_db import AdminQueries
    from shelfsense.serving.catalogue import Catalogue, CatalogueQueries

logger = logging.getLogger(__name__)

REDIS_URL_ENV: Final = "SHELFSENSE_REDIS_URL"
DEFAULT_REDIS_URL: Final = "redis://127.0.0.1:6379/0"

# Something that loads (and warms up) every model, or raises. Tests pass a fake one.
ModelLoader = Callable[[], LoadedModels]


def admin_key() -> str | None:
    """``SHELFSENSE_ADMIN_KEY``, or ``None`` (then every admin request gets 401)."""
    key = os.environ.get(admin.ADMIN_KEY_ENV) or None
    if key is None:
        logger.warning("%s is not set: every /v1/admin request will get 401.", admin.ADMIN_KEY_ENV)
    return key


def redis_url() -> str:
    """``SHELFSENSE_REDIS_URL``, or the Redis container of ``docker/docker-compose.yml``."""
    return os.environ.get(REDIS_URL_ENV) or DEFAULT_REDIS_URL


@dataclass
class Services:
    """The outside systems the API talks to. Tests pass their own (fakes, or none).

    Attributes:
        redis: the Redis connection (``None`` = no Redis: every customer lookup fails).
        load_catalogue: reads every product card (blocking; run in a thread).
        mysql_check: answers "is MySQL reachable?" for ``/ready``.
        write_logs: writes a batch of impressions and events (blocking; run in a thread).
            ``None`` = nothing is logged.
        catalogue_db: answers the catalogue routes' questions (``None`` = they answer 503).
        admin_db: answers the admin routes' questions (``None`` = they answer 503).
        close: called once at shutdown to close the connections.
    """

    redis: aioredis.Redis | None = None
    load_catalogue: Callable[[], Catalogue] | None = None
    mysql_check: DependencyCheck | None = None
    write_logs: WriteBatch | None = None
    catalogue_db: CatalogueQueries | None = None
    admin_db: AdminQueries | None = None
    close: Callable[[], Awaitable[None]] | None = None


def connect_redis(url: str, timeout_ms: float) -> aioredis.Redis:
    """A Redis connection that gives up fast.

    By default the Redis client waits up to 5 s and then retries a failed command three
    times. Here a slow or missing Redis must turn into a fallback within the request's
    budget, so every command waits at most ``timeout_ms`` and is never retried.
    """
    import redis.asyncio as aioredis
    from redis.asyncio.retry import Retry
    from redis.backoff import NoBackoff

    seconds = timeout_ms / 1000
    return aioredis.Redis.from_url(
        url,
        socket_timeout=seconds,
        socket_connect_timeout=seconds,
        retry=Retry(NoBackoff(), 0),
    )


def default_services(config: ServingConfig) -> Services:
    """Redis at ``SHELFSENSE_REDIS_URL`` and MySQL at ``SHELFSENSE_DATABASE_URL``."""
    from sqlalchemy import text

    from shelfsense.db.session import make_engine
    from shelfsense.serving.admin_db import AdminDB
    from shelfsense.serving.catalogue import CatalogueDB, load_catalogue

    client = connect_redis(redis_url(), config.recommend.redis_timeout_ms)
    engine = make_engine()

    def select_one() -> bool:
        with engine.connect() as connection:
            return connection.execute(text("SELECT 1")).scalar() == 1

    async def mysql_check() -> bool:
        return await asyncio.to_thread(select_one)

    async def close() -> None:
        await client.aclose()
        engine.dispose()

    return Services(
        redis=client,
        load_catalogue=lambda: load_catalogue(engine),
        mysql_check=mysql_check,
        write_logs=mysql_writer(engine),
        catalogue_db=CatalogueDB(engine),
        admin_db=AdminDB(engine),
        close=close,
    )


async def load_into(state: ServingState, loader: ModelLoader) -> None:
    """Run `loader` in a worker thread and record the result on `state`.

    Success: `models` is set, then `model_status` becomes LOADED (in that order, so a
    request never sees LOADED without models). Any error: FAILED, and the API serves
    popularity lists only. The error is logged, never raised: the API keeps running.
    """
    try:
        models = await asyncio.to_thread(loader)
    except Exception as error:
        logger.exception("Model loading failed; serving popularity lists only.")
        state.load_error = str(error)
        state.model_status = ModelStatus.FAILED
    else:
        state.models = models
        state.model_status = ModelStatus.LOADED
        state.metrics.set_model_versions(models.versions)
    finally:
        state.models_settled.set()


async def read_data(state: ServingState, services: Services, retry_seconds: float) -> None:
    """Read the feature store and the catalogue, retrying until both worked; then build
    the recommender as soon as the models are loaded too."""
    from shelfsense.serving.feature_store import read_store
    from shelfsense.serving.pipeline import Recommender

    reported: set[str] = set()

    def report(problem: str) -> None:
        # Say it once, not every few seconds while a database stays down.
        if problem not in reported:
            reported.add(problem)
            logger.warning("%s Trying again every %g s.", problem, retry_seconds)

    while True:
        if state.store is None and services.redis is not None:
            try:
                state.store = await read_store(services.redis)
                logger.info(
                    "Read the %s feature snapshot from Redis (history up to %s).",
                    state.store.meta.snapshot["name"],
                    state.store.meta.snapshot["as_of"],
                )
            except Exception as error:
                report(f"Could not read the feature store from Redis: {error}.")
        if state.catalogue is None and services.load_catalogue is not None:
            try:
                state.catalogue = await asyncio.to_thread(services.load_catalogue)
            except Exception as error:
                report(f"Could not read the product cards from MySQL: {error}.")
        if state.store is not None and state.catalogue is not None:
            break
        await asyncio.sleep(retry_seconds)

    if state.model_status is ModelStatus.LOADING:
        await state.models_settled.wait()
    if state.model_status is not ModelStatus.LOADED or state.models is None:
        return
    if state.recommender is not None:  # given ready-made (tests)
        return
    try:
        state.recommender = await asyncio.to_thread(
            Recommender,
            state.models,
            state.store,
            state.catalogue,
            state.settings.n_candidates,
        )
    except Exception as error:
        logger.exception("The models and the feature store do not fit together.")
        state.load_error = f"The models and the feature store do not fit together: {error}"
        state.model_status = ModelStatus.FAILED
    else:
        logger.info("Ready to recommend.")
        await restore_bandit(state)


async def restore_bandit(state: ServingState) -> None:
    """Continue the live bandit from its copy in Redis, if there is one."""
    if state.recommender is None or state.redis is None:
        return
    try:
        await state.recommender.bandit.load(state.redis)
    except Exception as error:
        logger.warning(
            "Could not read the saved bandit from Redis (%s); starting from MLflow.", error
        )


async def save_once(state: ServingState) -> None:
    """Copy the live bandit to Redis and write the reward log; log (never raise) errors."""
    if state.recommender is not None and state.redis is not None:
        try:
            await state.recommender.bandit.save(state.redis)
        except Exception as error:
            logger.warning("Could not save the bandit to Redis (%s); will try again.", error)
    if state.reward_log is not None:
        try:
            await asyncio.to_thread(state.reward_log.flush)
        except Exception:
            logger.exception("Could not write the reward log.")


async def keep_saving(state: ServingState, every_seconds: float) -> None:
    """:func:`save_once` every ``every_seconds``, until the API shuts down."""
    while True:
        await asyncio.sleep(every_seconds)
        await save_once(state)


def create_app(
    state: ServingState | None = None,
    loader: ModelLoader | None = None,
    *,
    config: ServingConfig | None = None,
    services: Services | None = None,
) -> FastAPI:
    """Return the API.

    Args:
        state: start from a known state (tests do this). Models are only loaded when
            its `model_status` is LOADING (the default for a new state).
        loader: what loads the models at startup. Default: the registered models named
            in the config, then a warm-up request.
        config: the settings. Default: `configs/serving.yaml`, read at startup.
        services: Redis and MySQL. Default: :func:`default_services`.
    """
    serving = state if state is not None else ServingState()
    if serving.api_key is None:
        serving.api_key = api_key()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = config if config is not None else load_serving_config()
        serving.settings = settings.recommend
        serving.feedback = settings.feedback
        serving.catalogue_settings = settings.catalogue
        if serving.reward_log is None:
            from shelfsense.serving.reward_log import RewardLog

            serving.reward_log = RewardLog(
                settings.feedback.reward_log_dir, settings.feedback.flush_rows
            )
        outside = services if services is not None else default_services(settings)
        serving.redis = outside.redis
        if serving.redis_check is None and outside.redis is not None:
            client = outside.redis

            async def ping() -> bool:
                return bool(await client.ping())

            serving.redis_check = ping
        if serving.mysql_check is None:
            serving.mysql_check = outside.mysql_check
        if serving.catalogue_db is None:
            serving.catalogue_db = outside.catalogue_db
        if serving.admin_db is None:
            serving.admin_db = outside.admin_db
        if serving.admin_key is None:
            serving.admin_key = admin_key()
        serving.admin_settings = settings.admin
        serving.kpi_cache.refresh_seconds = settings.admin.refresh_seconds
        if len(serving.latency) == 0:
            serving.latency = LatencyLog(settings.admin.latency_samples)
        serving.limits.configure(settings.security)

        if serving.models is not None:  # given ready-made (tests)
            serving.metrics.set_model_versions(serving.models.versions)
        tasks = []
        if serving.model_status is ModelStatus.LOADING:
            load = loader if loader is not None else lambda: load_and_warm_up(settings)
            tasks.append(asyncio.create_task(load_into(serving, load)))
        tasks.append(
            asyncio.create_task(read_data(serving, outside, settings.recommend.retry_seconds))
        )
        tasks.append(asyncio.create_task(keep_saving(serving, settings.feedback.save_seconds)))
        if serving.log_writer is None and outside.write_logs is not None:
            serving.log_writer = LogWriter(outside.write_logs, settings.logs)
        writer = serving.log_writer
        writing = asyncio.create_task(writer.run()) if writer is not None else None
        yield
        if writer is not None and writing is not None:
            # Let the write in progress finish, then write everything still waiting.
            writer.stop()
            await writing
            await writer.close()
        for task in tasks:
            if not task.done():
                # Shutting down while still loading: stop waiting for it. (A worker
                # thread finishes on its own; its result is thrown away.)
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        await serving.kpi_cache.close()
        await save_once(serving)  # the last feedback is not lost
        if outside.close is not None:
            await outside.close()

    app = FastAPI(
        title="ShelfSense API",
        version=__version__,
        summary="Recommendations, catalogue and admin metrics for the ShelfSense store.",
        lifespan=lifespan,
    )
    app.state.serving = serving
    # The last one added runs first: every request is given its id and timed, then
    # CORS answers a browser's preflight, then oversized bodies are refused before
    # FastAPI reads them.
    app.add_middleware(BodySizeLimit, settings=lambda: serving.limits.settings)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins(),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],  # never X-API-Key: the browser holds no key
    )
    app.add_middleware(ObserveRequests, metrics=lambda: serving.metrics)
    app.include_router(health.router)
    for router in (recommend.router, feedback.router, events.router, products.router):
        app.include_router(router, dependencies=[Depends(require_api_key)], responses=KEYED)
    app.include_router(admin.router)
    return app
