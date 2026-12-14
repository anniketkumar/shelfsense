"""Builds the FastAPI app.

`create_app()` is a "factory": every call returns a new app with its own state, so each
test gets a fresh one. Uvicorn calls it too (`make serve` uses `--factory`).

Model loading happens in the background while the server is already running: `/health`
answers at once, and `/ready` answers 503 until the models are loaded and warmed up.
Loading never runs on the event loop itself (it reads files and calls MLflow), so the
server stays responsive while it runs.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI

from shelfsense import __version__
from shelfsense.serving import health
from shelfsense.serving.models import LoadedModels, load_and_warm_up
from shelfsense.serving.state import ModelStatus, ServingState

logger = logging.getLogger(__name__)

# Something that loads (and warms up) every model, or raises. Tests pass a fake one.
ModelLoader = Callable[[], LoadedModels]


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


def create_app(state: ServingState | None = None, loader: ModelLoader | None = None) -> FastAPI:
    """Return the API.

    Args:
        state: start from a known state (tests do this). Models are only loaded when
            its `model_status` is LOADING (the default for a new state).
        loader: what loads the models at startup. Default: the registered models named
            in `configs/serving.yaml`, then a warm-up request.
    """
    serving = state if state is not None else ServingState()
    load = loader if loader is not None else load_and_warm_up

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        task = None
        if serving.model_status is ModelStatus.LOADING:
            task = asyncio.create_task(load_into(serving, load))
        yield
        if task is not None and not task.done():
            # Shutting down while still loading: stop waiting for it. (The worker
            # thread finishes on its own; its result is thrown away.)
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app = FastAPI(
        title="ShelfSense API",
        version=__version__,
        summary="Recommendations, catalogue and admin metrics for the ShelfSense store.",
        lifespan=lifespan,
    )
    app.state.serving = serving
    app.include_router(health.router)
    return app
