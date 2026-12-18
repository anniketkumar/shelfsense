"""Who may call the API, how often, and how much they may send.

The API key
-----------

Every ``/v1/*`` route except the admin ones needs the ``X-API-Key`` header. The key
comes from the ``SHELFSENSE_API_KEY`` environment variable, and only the Next.js server
knows it: the browser talks to the Next.js server, which adds the key and forwards the
call. If the variable is not set, every keyed request gets **401**: the API stays
locked rather than open. Keys are compared with :func:`hmac.compare_digest`, which
takes the same time however many characters match, so timing gives nothing away. (The
admin routes use the same checks with their own key, see ``admin.py``.)

The rate limits
---------------

Each limit is a "token bucket". Picture a bucket that holds ``burst`` tokens and is
refilled at ``requests_per_second`` tokens per second. Every request takes one token.
An empty bucket means **429 Too Many Requests**, with a ``Retry-After`` header saying
how many seconds until the next token. So a client may send a short burst, but on
average no more than the refill rate.

* One bucket for the API key and one for the admin key. All storefront traffic comes
  through the Next.js server with the same key, so the API key's bucket is sized for
  the whole demo (2x the 50 req/s target, a guess until the load test, #45).
* One small bucket per client address for **wrong or missing keys**: after
  ``failed_keys_per_minute`` of them, that address gets 429 instead of 401 for a while.
  This slows down anyone guessing keys. A request with the right key never uses this
  bucket, so a guesser can't lock out the Next.js server.

The order is: key check, then rate limit, then input checks. So a bad key is 401 (or
429 when guessing too fast) even if the body is invalid too, and a valid key over its
limit is 429 even if the body is invalid.

The buckets live in this process's memory. With several API processes
(``WEB_CONCURRENCY``) each process keeps its own buckets, so every limit is per process
and the whole API allows up to that many times the configured rate. Splitting the limit
evenly does not work: a client keeps its connection open and stays on one process, so
its traffic is not spread evenly (the load test got 429s at 100 req/s that way). Exact
limits across processes would need the buckets in Redis.

The "client address" is the address of whoever opened the connection. Behind a proxy
that is the proxy, unless Uvicorn is started with ``--proxy-headers`` and told which
proxies to trust.

The request size limit
----------------------

A body bigger than ``max_body_bytes`` gets **413** before FastAPI reads it into memory.
The largest valid request, 50 events, is about 15 KB, so 64 KB leaves plenty of room.

CORS
----

Browsers only let a web page read another site's answers if that site allows the page's
origin (CORS). Only the web app's origin is allowed (``SHELFSENSE_ALLOWED_ORIGINS``,
default ``http://localhost:3000``), and the ``X-API-Key`` header is not on the allowed
list. The storefront never calls the API from the browser anyway, so this is a second
lock on the same door: even the web app's own pages can't send a key from the browser.
"""

from __future__ import annotations

import hmac
import logging
import math
import os
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Annotated, Any, Final

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from shelfsense.serving.health import State
from shelfsense.serving.models import SecuritySettings
from shelfsense.serving.schemas import Error

logger = logging.getLogger(__name__)

API_KEY_ENV: Final = "SHELFSENSE_API_KEY"
ORIGINS_ENV: Final = "SHELFSENSE_ALLOWED_ORIGINS"
DEFAULT_ORIGINS: Final = "http://localhost:3000"

BAD_KEY: Final = "Invalid or missing API key"
TOO_MANY: Final = "Rate limit exceeded"
TOO_LARGE: Final = "Request body too large"

# Answers every keyed route can give, for /openapi.json.
RATE_LIMITED: Final[dict[int | str, dict[str, Any]]] = {
    status.HTTP_429_TOO_MANY_REQUESTS: {
        "model": Error,
        "headers": {
            "Retry-After": {
                "description": "Seconds to wait before retrying.",
                "schema": {"type": "integer", "minimum": 0},
            }
        },
    }
}
KEYED: Final[dict[int | str, dict[str, Any]]] = {
    status.HTTP_401_UNAUTHORIZED: {"model": Error},
    **RATE_LIMITED,
}


def api_key() -> str | None:
    """``SHELFSENSE_API_KEY``, or ``None`` (then every keyed request gets 401)."""
    key = os.environ.get(API_KEY_ENV) or None
    if key is None:
        logger.warning("%s is not set: every keyed /v1 request will get 401.", API_KEY_ENV)
    return key


def allowed_origins() -> list[str]:
    """``SHELFSENSE_ALLOWED_ORIGINS`` (comma-separated), or the local web app."""
    raw = os.environ.get(ORIGINS_ENV) or DEFAULT_ORIGINS
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


# ------------------------------------------------------------------ rate limits


class TokenBuckets:
    """One token bucket per name (see the module doc).

    Args:
        rate: tokens added per second.
        burst: the most tokens a bucket holds (a new bucket starts full).
        max_names: buckets kept at most; the least recently used is forgotten first.
        clock: seconds that only go forward (tests pass a fake clock).
    """

    def __init__(
        self,
        rate: float,
        burst: int,
        max_names: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.rate = rate
        self.burst = burst
        self.max_names = max_names
        self._clock = clock
        # name -> (tokens left, when they were counted)
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def take(self, name: str) -> float:
        """Take one token. Returns 0 if there was one, otherwise the seconds until there
        will be (nothing is taken then)."""
        now = self._clock()
        tokens, then = self._buckets.pop(name, (float(self.burst), now))
        tokens = min(float(self.burst), tokens + (now - then) * self.rate)
        wait = 0.0
        if tokens >= 1:
            tokens -= 1
        else:
            wait = (1 - tokens) / self.rate
        self._buckets[name] = (tokens, now)  # now the most recently used
        while len(self._buckets) > self.max_names:
            self._buckets.popitem(last=False)
        return wait

    def __len__(self) -> int:
        return len(self._buckets)


class RateLimits:
    """The API key's bucket, the admin key's bucket and the failed-key buckets."""

    def __init__(
        self,
        settings: SecuritySettings | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self.configure(settings or SecuritySettings())

    def configure(self, settings: SecuritySettings) -> None:
        """Start over with these settings (the API calls this at startup)."""
        self.settings = settings
        self.keys = {
            "api": TokenBuckets(settings.requests_per_second, settings.burst, 1, self._clock),
            "admin": TokenBuckets(
                settings.admin_requests_per_second, settings.admin_burst, 1, self._clock
            ),
        }
        per_minute = settings.failed_keys_per_minute
        self.failures = TokenBuckets(
            per_minute / 60, per_minute, settings.max_tracked_clients, self._clock
        )


def too_many(wait_seconds: float) -> HTTPException:
    """The 429 answer; ``Retry-After`` is rounded up to whole seconds (at least 1)."""
    retry_after = max(1, math.ceil(wait_seconds))
    return HTTPException(
        status.HTTP_429_TOO_MANY_REQUESTS,
        detail=TOO_MANY,
        headers={"Retry-After": str(retry_after)},
    )


def client_address(request: Request) -> str:
    """Who opened the connection (``"unknown"`` if the server doesn't say)."""
    return request.client.host if request.client is not None else "unknown"


def check_key(
    state_limits: RateLimits,
    request: Request,
    given: str | None,
    expected: str | None,
    kind: str,
    bad_key_detail: str,
) -> None:
    """Let the request through, or raise 401 or 429 (see the module doc for the order).

    Args:
        kind: which key bucket a correct key uses: ``"api"`` or ``"admin"``.
    """
    if (
        expected is not None
        and given is not None
        and hmac.compare_digest(given.encode(), expected.encode())
    ):
        wait = state_limits.keys[kind].take(kind)
        if wait > 0:
            raise too_many(wait)
        return
    wait = state_limits.failures.take(client_address(request))
    if wait > 0:
        raise too_many(wait)
    raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail=bad_key_detail)


# Reads the header and documents it as the "ApiKey" security scheme in /openapi.json.
# auto_error=False: a missing header comes through as None, so the 401 body is the same
# for "missing" and "wrong".
_api_key_header = APIKeyHeader(name="X-API-Key", scheme_name="ApiKey", auto_error=False)


async def require_api_key(
    request: Request, state: State, given: Annotated[str | None, Depends(_api_key_header)]
) -> None:
    """401 unless ``X-API-Key`` is the configured key; 429 over the rate limit."""
    check_key(state.limits, request, given, state.api_key, "api", BAD_KEY)


# ------------------------------------------------------------------ request size


class BodySizeLimit:
    """Answers 413 to a request body bigger than ``max_body_bytes``.

    A body with a ``Content-Length`` header that is too big is refused at once. A body
    sent in chunks without one is read here, up to the limit, and handed on only if it
    fits. Reading it here first matters: FastAPI turns any error while it reads a body
    into a 400, so the 413 must come before FastAPI sees the request.

    Args:
        app: the rest of the API.
        settings: called per request, so the limit read from the config at startup is
            used.
    """

    def __init__(self, app: ASGIApp, settings: Callable[[], SecuritySettings]) -> None:
        self.app = app
        self.settings = settings

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return
        limit = self.settings().max_body_bytes
        headers = dict(scope["headers"])
        length = headers.get(b"content-length")
        if length is not None and length.isdigit() and int(length) > limit:
            await self._refuse(scope, receive, send)
            return
        chunks: list[bytes] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] != "http.request":  # the client went away
                return
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > limit:
                await self._refuse(scope, receive, send)
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        body = b"".join(chunks)
        sent = False

        async def replay() -> Message:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()  # after the body: wait for a disconnect

        await self.app(scope, replay, send)

    @staticmethod
    async def _refuse(scope: Scope, receive: Receive, send: Send) -> None:
        response = JSONResponse(
            {"detail": TOO_LARGE}, status_code=status.HTTP_413_CONTENT_TOO_LARGE
        )
        await response(scope, receive, send)
