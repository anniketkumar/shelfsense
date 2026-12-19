"""`POST /v1/recommend`: the top-K articles for a customer, always within the time budget.

The rule from the design doc (section 8): **answer with a useful list instead of an
error whenever possible.** So every way the normal path can fail ends in the popular
list (`policy: "fallback:popular"`, every model version `null`) instead of an error:

=======================================  =====================  ==========================
What went wrong                          Counted as             What the customer sees
=======================================  =====================  ==========================
Models still loading, or failed to load  ``models_unavailable``  popular list
Redis down or slower than                ``redis_unavailable``   popular list
``recommend.redis_timeout_ms``
The whole request would take longer      ``timeout``             popular list
than ``recommend.timeout_ms``
Anything else breaks in the pipeline     ``error``               popular list (error logged)
=======================================  =====================  ==========================

The counts are kept in `ServingState.fallbacks` and in the Prometheus counter
`shelfsense_recommend_fallbacks_total` (`metrics.py`), which also gets how long each
stage of every normal request took (`features` here, the rest in `pipeline.py`), and
`shelfsense_recommend_items_shown_total` how many shown products were exploration picks.

The response's `request_id` is the id the request middleware gave this request
(`observe.py`), so it matches the `X-Request-ID` header and every log line about it.

Only one case gets an error: right after startup, before the API has managed to read
the popular list (Redis) and the product cards (MySQL) even once, it has nothing to show
and answers **503**. It keeps trying in the background and answers normally as soon as
it has read them.

A customer that Redis knows nothing about (or a request without `customer_id`) is not a
failure: it is a new visitor, and gets the cold-start path (see `pipeline.py`).

About the time limit: when it runs out, the answer is sent at once. The worker thread
that was computing the slow list can't be stopped from outside, so it gets the same
deadline and gives up at the end of the stage it is in (`pipeline.py`); its result
would be thrown away anyway. The load test (#44, `docs/load_test_report.md`) measures
how often the limit is reached.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid

from fastapi import APIRouter, BackgroundTasks, HTTPException, status
from redis.exceptions import RedisError

from shelfsense.serving.feature_store import CustomerFeatures, read_customer
from shelfsense.serving.feedback import remember
from shelfsense.serving.health import State
from shelfsense.serving.log_writer import impression_rows, utc_now
from shelfsense.serving.logs import current_request_id
from shelfsense.serving.pipeline import Recommendation, popular_list
from shelfsense.serving.schemas import (
    Error,
    ModelVersions,
    RecommendedItem,
    RecommendRequest,
    RecommendResponse,
)
from shelfsense.serving.state import ServingState

logger = logging.getLogger(__name__)

router = APIRouter(tags=["recommendations"])

NOT_READY = (
    "No recommendations yet: the API has not read the popular list from Redis and the "
    "product cards from MySQL. It keeps trying; check /ready and the API log."
)


class _RedisUnavailableError(Exception):
    """Redis could not be asked (down, too slow, or never connected)."""


async def _customer(state: ServingState, customer_id: str | None) -> CustomerFeatures | None:
    """The customer's features (``None`` = a new visitor).

    Raises:
        _RedisUnavailableError: Redis is down, too slow, or was never connected.
    """
    if customer_id is None:
        return None
    store = state.store
    if state.redis is None or store is None:
        raise _RedisUnavailableError
    try:
        return await asyncio.wait_for(
            read_customer(state.redis, store.meta, customer_id),
            timeout=state.settings.redis_timeout_ms / 1000,
        )
    except (RedisError, TimeoutError, OSError) as error:
        raise _RedisUnavailableError from error


def _fallback(state: ServingState, k: int, reason: str) -> Recommendation:
    state.fallbacks[reason] += 1
    state.metrics.count_fallback(reason)
    logger.warning("Serving the popular list (%s).", reason.replace("_", " "))
    assert state.store is not None and state.catalogue is not None  # checked by the route
    return popular_list(state.store, k, state.catalogue)


@router.post(
    "/v1/recommend",
    operation_id="recommend",
    summary="Get the top-K items for a customer",
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": Error}},
)
async def recommend(
    body: RecommendRequest, state: State, background: BackgroundTasks
) -> RecommendResponse:
    """Runs the full pipeline (features, retrieval, ranking, bandit re-rank). If a stage
    fails or is too slow, it still answers, with the popular list (`fallback:popular`)."""
    start = time.perf_counter()
    store, catalogue = state.store, state.catalogue
    if store is None or catalogue is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=NOT_READY)

    result = await _run(state, body)
    items = [
        RecommendedItem(
            product_id=slot.product_id,
            rank=slot.rank,
            score=slot.score,
            propensity=slot.propensity,
            is_exploration=slot.is_exploration,
            product=catalogue[slot.product_id],
        )
        for slot in result.slots
    ]
    # Every served list, fallbacks too (they explore nothing), like the admin console's
    # exploration share, which counts all shown products in MySQL.
    state.metrics.count_items_shown(sum(item.is_exploration for item in items), len(items))
    took_ms = (time.perf_counter() - start) * 1000
    # For the admin console's p95 latency (latency.py).
    state.latency.add(took_ms)
    logger.debug("Recommended %d items (%s) in %.1f ms.", len(items), result.policy, took_ms)
    # The middleware's id (a new one only if the route runs without it, e.g. in a
    # unit test that calls it directly).
    rid = current_request_id()
    request_id = uuid.UUID(rid) if rid is not None else uuid.uuid4()
    # The list goes to MySQL's `impressions` table in the next batch (log_writer.py).
    # Adding it here only appends to a list in memory: no database call.
    writer = state.log_writer
    if writer is not None:
        writer.add_impressions(
            impression_rows(
                str(request_id),
                result,
                customer_id=body.customer_id,
                session_id=str(body.session_id) if body.session_id else None,
                ts=utc_now(),
            )
        )
    # After the answer is sent: the bandit learns the shown items with reward 0 and the
    # list is remembered in Redis, so feedback on it can be learnt (see feedback.py).
    background.add_task(remember, state, str(request_id), result)
    return RecommendResponse(
        request_id=request_id,
        policy=result.policy,
        model_versions=ModelVersions(**result.versions),
        items=items,
    )


async def _run(state: ServingState, body: RecommendRequest) -> Recommendation:
    deadline = time.perf_counter() + state.settings.timeout_ms / 1000
    recommender = state.recommender
    if recommender is None:
        return _fallback(state, body.k, "models_unavailable")
    started = time.perf_counter()
    try:
        customer = await _customer(state, body.customer_id)
    except _RedisUnavailableError:
        return _fallback(state, body.k, "redis_unavailable")
    except Exception:
        logger.exception("Could not read the customer's features.")
        return _fallback(state, body.k, "error")
    features_seconds = time.perf_counter() - started
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(recommender.recommend, customer, body.k, deadline),
            timeout=max(0.0, deadline - time.perf_counter()),
        )
    except TimeoutError:
        return _fallback(state, body.k, "timeout")
    except Exception:
        logger.exception("The recommendation pipeline failed.")
        return _fallback(state, body.k, "error")
    # Only requests that went all the way through: a fallback's stages would mix
    # "stopped early" times into the normal ones.
    state.metrics.observe_stages({"features": features_seconds, **result.stage_seconds})
    return result
