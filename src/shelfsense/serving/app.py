"""Builds the FastAPI app.

`create_app()` is a "factory": every call returns a new app with its own state, so each
test gets a fresh one. Uvicorn calls it too (`make serve` uses `--factory`).
"""

from __future__ import annotations

from fastapi import FastAPI

from shelfsense import __version__
from shelfsense.serving import health
from shelfsense.serving.state import ServingState


def create_app(state: ServingState | None = None) -> FastAPI:
    """Return the API. Pass `state` to start from a known state (tests do this)."""
    app = FastAPI(
        title="ShelfSense API",
        version=__version__,
        summary="Recommendations, catalogue and admin metrics for the ShelfSense store.",
    )
    app.state.serving = state if state is not None else ServingState()
    app.include_router(health.router)
    return app
