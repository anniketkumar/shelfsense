"""`POST /v1/feedback`: a reward for one shown item, learnt by the live bandit.

The loop this closes (design doc section 2.2)::

    POST /v1/recommend  ->  list + request_id     the bandit learns every item it could
                                                  have chosen with reward 0, and the
                                                  list is remembered in Redis
    POST /v1/feedback   ->  204                   the bandit adds the reward to that
                            (request_id, product_id, reward)   item; the next lists change

How a feedback call is handled:

1. Look up ``imp:{request_id}`` in Redis (see ``live_bandit.py``). No such list, or the
   product was not in it: **404** (``Impression not found``). Lists are remembered for
   ``feedback.impression_ttl_hours``.
2. Work out what is new: the reward minus the best reward this item of this list has
   had so far (0 if none). A repeated or smaller reward adds nothing, so a click the
   browser sends twice is learnt once, and a click followed by an add-to-cart is learnt
   as the add-to-cart. The new best is written back to Redis.
3. If something is new, the item was one the bandit could have chosen, and the list was
   served by the policy version running now: the bandit adds it (``b += added · x``).
4. Write a row to the reward log (``reward_log.py``), learnt or not.

Redis down or slower than ``recommend.redis_timeout_ms``: **503**, nothing is learnt,
and the caller may send it again later.

The reward is a number from 0 to 1. The storefront does not call this route: it sends
click / add-to-cart events to ``/v1/events`` (``events.py``), which turns them into
rewards with ``feedback.click_reward`` and ``feedback.add_to_cart_reward`` and learns
them the same way, through :func:`learn`.
"""

from __future__ import annotations

import asyncio
import logging

import numpy as np
from fastapi import APIRouter, BackgroundTasks, HTTPException, Response, status
from redis.exceptions import RedisError

from shelfsense.serving.health import State
from shelfsense.serving.live_bandit import (
    POLICY_FIELD,
    REWARD_PREFIX,
    VERSION_FIELD,
    impression_fields,
    impression_key,
    parse_item,
    text,
)
from shelfsense.serving.pipeline import Recommendation
from shelfsense.serving.schemas import Error, FeedbackRequest
from shelfsense.serving.state import ServingState

logger = logging.getLogger(__name__)

router = APIRouter(tags=["recommendations"])

NOT_FOUND = "Impression not found"
REDIS_DOWN = (
    "Feedback can't be recorded right now: Redis, where served lists are remembered, is "
    "not answering. Nothing was learnt; send it again later."
)


async def remember(state: ServingState, request_id: str, result: Recommendation) -> None:
    """After a list is sent: the bandit observes it, and it is remembered in Redis.

    Runs as a background task once the answer has left, so it adds nothing to the
    request's time. If Redis can't store it, feedback on this list will get 404; that
    is counted in ``state.lost_lists`` and logged, and the request itself was fine.
    """
    recommender = state.recommender
    if result.learnable and recommender is not None:
        recommender.bandit.observe(result.learnable)
    if state.redis is None:
        state.lost_lists += 1
        return
    key = impression_key(request_id)
    fields = impression_fields(
        result.policy,
        result.versions.get("bandit_policy"),
        [slot.product_id for slot in result.slots],
        result.learnable,
    )
    try:
        async with state.redis.pipeline(transaction=True) as pipe:
            pipe.hset(key, mapping=fields)  # type: ignore[arg-type]
            pipe.expire(key, int(state.feedback.impression_ttl_hours * 3600))
            await pipe.execute()
    except (RedisError, OSError) as error:
        state.lost_lists += 1
        logger.warning("Could not remember list %s in Redis (%s).", request_id, error)


class ImpressionNotFoundError(Exception):
    """No list with this ``request_id`` is remembered, or the product was not in it."""


class RedisDownError(Exception):
    """Redis did not answer in time: nothing was learnt."""


async def learn(
    state: ServingState, request_id: str, product: str, reward: float
) -> tuple[float, bool]:
    """Steps 1 to 4 above, for one reward. Used by ``/v1/feedback`` and ``/v1/events``.

    Returns:
        ``(added, learned)``: how much the item's best reward went up, and whether the
        bandit learnt it.

    Raises:
        ImpressionNotFoundError: step 1 found nothing.
        RedisDownError: Redis did not answer in time.
    """
    client = state.redis
    if client is None:
        raise RedisDownError
    key, best_field = impression_key(request_id), REWARD_PREFIX + product
    timeout = state.settings.redis_timeout_ms / 1000

    async with state.feedback_lock:
        try:
            item, best, policy, version = await asyncio.wait_for(
                client.hmget(key, [product, best_field, POLICY_FIELD, VERSION_FIELD]),
                timeout=timeout,
            )
            if item is None:
                raise ImpressionNotFoundError
            before = float(best) if best is not None else 0.0
            added = max(0.0, reward - before)
            if added > 0:
                await asyncio.wait_for(
                    client.hset(key, best_field, repr(reward)),
                    timeout=timeout,
                )
        except (RedisError, TimeoutError, OSError) as error:
            logger.warning("Reward not recorded: Redis did not answer (%s).", error)
            raise RedisDownError from error

    served_by = text(policy) or ""
    served_version = text(version) or None
    learned = False
    recommender = state.recommender
    features = parse_item(item)
    if (
        added > 0
        and "x" in features
        and recommender is not None
        and served_version == recommender.bandit.version
    ):
        recommender.bandit.add_reward(np.asarray(features["x"], dtype=np.float64), added)
        learned = True

    log = state.reward_log
    if log is not None:
        log.record(request_id, product, reward, added, learned, served_by, served_version)
    return added, learned


def flush_if_full(state: ServingState, background: BackgroundTasks) -> None:
    """Once enough reward log rows wait, write them early (after the answer is sent)."""
    log = state.reward_log
    if log is not None and log.pending >= state.feedback.flush_rows:
        background.add_task(asyncio.to_thread, log.flush)


@router.post(
    "/v1/feedback",
    operation_id="sendFeedback",
    summary="Send a raw reward to the bandit",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    responses={
        status.HTTP_404_NOT_FOUND: {"model": Error},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": Error},
    },
)
async def feedback(body: FeedbackRequest, state: State, background: BackgroundTasks) -> Response:
    """Used by the simulator and tests, not by the storefront. The storefront uses
    `/v1/events`, which calls the same bandit update internally."""
    try:
        await learn(state, str(body.request_id), body.product_id, body.reward)
    except ImpressionNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=NOT_FOUND) from None
    except RedisDownError:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=REDIS_DOWN) from None
    flush_if_full(state, background)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
