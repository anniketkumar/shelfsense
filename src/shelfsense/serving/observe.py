"""The request middleware: a ``request_id``, metrics and one access-log line per request.

A **middleware** is code that every request passes through on its way in and every
answer on its way out, whatever the route. This one, for each HTTP request:

1. makes a new ``request_id`` (a random UUID) and puts it where the log formatter finds
   it (``logs.py``), so every line logged while handling the request carries it;
2. sends it back in the ``X-Request-ID`` response header (for ``POST /v1/recommend``
   it is also the ``request_id`` in the body, see ``recommend.py``);
3. when the answer has been sent, counts the request and its time in the Prometheus
   metrics (``metrics.py``), by method, route pattern and status code;
4. writes one access-log line: method, route, path, status code, time.

It sits outside every other middleware, so it also sees requests that are refused before
reaching a route (413 too large, 401 wrong key, 429 too many).

An id sent by the caller (an ``X-Request-ID`` request header) is ignored: the
recommend id is stored in MySQL as the key of the served list, so the API must be sure
it is new.

The time is measured until the last byte of the answer is sent. Work a route leaves
for after the answer (``BackgroundTasks``) is not counted: the caller doesn't wait for it.

``/metrics``, ``/health`` and ``/ready`` get no access-log line (they are still
counted): Prometheus and Docker ask them every few seconds, which would bury the
interesting lines.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from typing import Final

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from shelfsense.serving.logs import request_id
from shelfsense.serving.metrics import UNMATCHED, Metrics

#: The response header that carries the request's id.
REQUEST_ID_HEADER: Final = "X-Request-ID"

#: Routes asked every few seconds by Prometheus and Docker: counted, but not logged.
QUIET_ROUTES: Final = frozenset({"/metrics", "/health", "/ready"})

access_logger = logging.getLogger("shelfsense.access")


class ObserveRequests:
    """ASGI middleware; see the module docstring.

    Args:
        app: the rest of the app.
        metrics: returns the app's :class:`Metrics` (read per request, so tests can
            swap them).
    """

    def __init__(self, app: ASGIApp, metrics: Callable[[], Metrics]) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":  # e.g. the "lifespan" startup/shutdown messages
            await self.app(scope, receive, send)
            return
        rid = str(uuid.uuid4())
        token = request_id.set(rid)
        start = time.perf_counter()
        status = 500  # if the app fails before answering
        sent_at: float | None = None

        async def send_and_watch(message: Message) -> None:
            nonlocal status, sent_at
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message).append(REQUEST_ID_HEADER, rid)
            elif message["type"] == "http.response.body" and not message.get("more_body"):
                sent_at = time.perf_counter()
            await send(message)

        try:
            await self.app(scope, receive, send_and_watch)
        finally:
            seconds = (sent_at if sent_at is not None else time.perf_counter()) - start
            # The router stores the route that matched; none for a 404 or an early refusal.
            route = getattr(scope.get("route"), "path", None) or UNMATCHED
            method = scope["method"]
            self.metrics().observe_request(method, route, status, seconds)
            if route not in QUIET_ROUTES:
                access_logger.info(
                    "%s %s %d %.1f ms",
                    method,
                    scope["path"],
                    status,
                    seconds * 1000,
                    extra={
                        "method": method,
                        "route": route,
                        "path": scope["path"],
                        "status": status,
                        "duration_ms": round(seconds * 1000, 2),
                    },
                )
            request_id.reset(token)
