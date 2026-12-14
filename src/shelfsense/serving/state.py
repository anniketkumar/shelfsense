"""What the API knows about itself while it runs: are the models loaded, and how to
check Redis and MySQL.

One `ServingState` lives on `app.state.serving` for the whole life of the process.
The health routes only read it. Whoever loads the models (startup code) writes it.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from shelfsense.serving.models import LoadedModels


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
    """

    model_status: ModelStatus = ModelStatus.LOADING
    models: LoadedModels | None = None
    load_error: str | None = None
    redis_check: DependencyCheck | None = None
    mysql_check: DependencyCheck | None = None
