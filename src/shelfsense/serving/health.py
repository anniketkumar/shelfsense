"""`GET /health` (is the process alive?) and `GET /ready` (can it serve recommendations?).

Docker uses `/health` to restart a stuck container and `/ready` to know when to send
traffic. Neither needs an API key.
"""

from __future__ import annotations

import asyncio
from typing import Annotated, cast

from fastapi import APIRouter, Depends, Request, Response, status

from shelfsense.serving.schemas import Health, Readiness, ReadinessChecks
from shelfsense.serving.state import DependencyCheck, ModelStatus, ServingState

# How long `/ready` waits for Redis or MySQL to answer before calling it down.
# Short, so a slow database can never make the health check itself slow.
CHECK_TIMEOUT_SECONDS = 0.5

router = APIRouter(tags=["operations"])


def get_state(request: Request) -> ServingState:
    """The one `ServingState` that `create_app` put on the app."""
    return cast(ServingState, request.app.state.serving)


State = Annotated[ServingState, Depends(get_state)]


async def _is_up(check: DependencyCheck | None) -> bool:
    """Run one database check. No check, an error or a timeout all count as down."""
    if check is None:
        return False
    try:
        return await asyncio.wait_for(check(), timeout=CHECK_TIMEOUT_SECONDS)
    except Exception:  # any failure means "not reachable"; /ready must never crash
        return False


@router.get("/health", operation_id="health", summary="Liveness check")
async def health() -> Health:
    """Returns 200 whenever the process is running. Used by Docker."""
    return Health()


@router.get(
    "/ready",
    operation_id="ready",
    summary="Readiness check",
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": Readiness}},
)
async def ready(state: State, response: Response) -> Readiness:
    """503 while the models load, then 200.

    If loading failed the API still answers (popularity lists only), so this returns
    200 with `serving_mode` set to `popularity_only`. Redis and MySQL are reported but
    never make the API "not ready", because recommendations still work without them.
    """
    redis_up, mysql_up = await asyncio.gather(_is_up(state.redis_check), _is_up(state.mysql_check))
    is_ready = state.model_status is not ModelStatus.LOADING
    if not is_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return Readiness(
        ready=is_ready,
        checks=ReadinessChecks(
            models=state.model_status is ModelStatus.LOADED,
            redis=redis_up,
            mysql=mysql_up,
        ),
        serving_mode=("popularity_only" if state.model_status is ModelStatus.FAILED else "normal"),
    )
