"""`POST /v1/events`: the storefront's clicks and add-to-carts.

The browser shows a recommended row, the shopper clicks a product or adds it to the
cart, and the storefront (its Next.js server) sends that here, a few events at a time::

    {"events": [{"request_id": "...", "product_id": "0706016001", "type": "click"}]}

Each event does two things, both **after** the answer (202) is sent, so the storefront
never waits:

1. **It is stored.** One row in MySQL's ``events`` table, through the same in-memory
   queue and batched writes as the served lists (``log_writer.py``). ``request_id``
   links it to the list it came from (the ``impressions`` rows), which is what the
   admin console's click-through rate and off-policy evaluation join on. Every event is
   stored, even one whose list Redis no longer remembers; only events for a product
   that is not in ``products`` are skipped by the writer (the table can't hold them).
2. **The bandit learns from it.** The event type becomes a reward
   (``feedback.click_reward`` = 0.2, ``feedback.add_to_cart_reward`` = 1.0 in
   ``configs/serving.yaml``) and goes through exactly the same steps as
   ``POST /v1/feedback`` (``feedback.learn``): a click followed by an add-to-cart on the
   same item is learnt as one add-to-cart, and an event sent twice is learnt once.

What happened to each event's reward is counted in ``ServingState.event_outcomes``:

=====================  =====================================================================
``learned``            the bandit learnt it
``nothing_new``        this item of this list already had this reward or a bigger one
``not_learnable``      new, but not something the bandit chose from (a fallback list, an
                       item below the bandit's candidates, or an older policy version)
``unknown_list``       no such list remembered (older than ``feedback.impression_ttl_hours``,
                       or a made-up id), or the product was not in it
``redis_unavailable``  Redis did not answer; the rest of the batch is not tried either
=====================  =====================================================================

None of these is an error for the storefront: it can't do anything about them, so the
answer is always 202 once the body is valid.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging

from fastapi import APIRouter, BackgroundTasks, Response, status

from shelfsense.serving.feedback import ImpressionNotFoundError, RedisDownError, learn
from shelfsense.serving.health import State
from shelfsense.serving.log_writer import event_row, utc_now
from shelfsense.serving.schemas import Event, EventBatch
from shelfsense.serving.state import ServingState

logger = logging.getLogger(__name__)

router = APIRouter(tags=["recommendations"])


def _utc(ts: dt.datetime | None, now: dt.datetime) -> dt.datetime:
    """The browser's time in UTC without a time zone (how MySQL stores it), or ``now``."""
    if ts is None:
        return now
    return ts.astimezone(dt.UTC).replace(tzinfo=None)


def reward_of(state: ServingState, event: Event) -> float:
    """The bandit reward of one event, from the ``feedback:`` settings."""
    if event.type == "add_to_cart":
        return state.feedback.add_to_cart_reward
    return state.feedback.click_reward


async def learn_events(state: ServingState, events: list[Event]) -> None:
    """Teach the bandit every event of one batch, in order (runs after the answer)."""
    outcomes = state.event_outcomes
    for n, event in enumerate(events):
        try:
            added, learned = await learn(
                state, str(event.request_id), event.product_id, reward_of(state, event)
            )
        except ImpressionNotFoundError:
            outcomes["unknown_list"] += 1
            continue
        except RedisDownError:
            # Each try would wait for Redis again; give up on the rest of the batch.
            outcomes["redis_unavailable"] += len(events) - n
            return
        if learned:
            outcomes["learned"] += 1
        elif added == 0:
            outcomes["nothing_new"] += 1
        else:
            outcomes["not_learnable"] += 1
    log = state.reward_log
    if log is not None and log.pending >= state.feedback.flush_rows:
        await asyncio.to_thread(log.flush)


@router.post(
    "/v1/events",
    operation_id="recordEvents",
    summary="Record storefront clicks and add-to-carts",
    status_code=status.HTTP_202_ACCEPTED,
    response_class=Response,
)
async def record_events(body: EventBatch, state: State, background: BackgroundTasks) -> Response:
    """Called by the Next.js server on behalf of the browser. Each event is matched to
    the impression it came from by `request_id` and `product_id`, stored in MySQL (in the
    background) and turned into a bandit reward."""
    now = utc_now()
    writer = state.log_writer
    if writer is not None:
        for event in body.events:
            # Only appends to a list in memory; the log writer sends it to MySQL.
            writer.add_event(
                event_row(str(event.request_id), event.product_id, event.type, _utc(event.ts, now))
            )
    background.add_task(learn_events, state, body.events)
    return Response(status_code=status.HTTP_202_ACCEPTED)
