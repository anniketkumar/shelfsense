"""Structured logs: one JSON object per line, each tagged with its request's ``request_id``.

A normal log line is text for people (``WARNING Serving the popular list (timeout).``).
A **structured** log line is the same message as JSON, with named fields::

    {"ts": "2026-12-18T13:04:05.123Z", "level": "WARNING",
     "logger": "shelfsense.serving.recommend", "message": "Serving the popular list (timeout).",
     "request_id": "7d9e2c1b-4a3f-4e8d-9b6a-1c2d3e4f5a6b"}

(on one line in the real log). Log tools can then filter by field: "every line of
request 7d9e...", "every WARNING from the recommend route". The ``request_id`` of a
``POST /v1/recommend`` is the same one the response and the MySQL ``impressions`` rows
carry, so one id leads from the customer's list to everything the API logged about it.

How the id gets onto every line without passing it around: the request middleware
(``observe.py``) puts it in a :class:`~contextvars.ContextVar` at the start of each
request. Python copies that "context" into every task and worker thread the request
starts (``asyncio.to_thread`` included), so :class:`JsonFormatter` can read it from
anywhere. Lines logged outside any request (startup, background saves) have no
``request_id``.

``make serve`` turns this on with ``uvicorn --log-config configs/logging.yaml``, which
also sends uvicorn's own messages through the same formatter. Code just keeps using
``logging.getLogger(__name__)``; extra fields can be added with ``extra={...}``.
"""

from __future__ import annotations

import json
import logging
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, Final

#: The id of the request being handled right now (``None`` outside a request).
request_id: ContextVar[str | None] = ContextVar("request_id", default=None)

# Attributes every LogRecord has. Anything else on a record came from `extra={...}`.
# (uvicorn adds `color_message`, the message with terminal colour codes: left out.)
_STANDARD: Final = frozenset(vars(logging.LogRecord("", logging.INFO, "", 0, "", None, None))) | {
    "message",
    "asctime",
    "taskName",
    "color_message",
}


def current_request_id() -> str | None:
    """The id of the request being handled right now, or ``None``."""
    return request_id.get()


class JsonFormatter(logging.Formatter):
    """Writes each log record as one line of JSON.

    Fields: ``ts`` (UTC, milliseconds), ``level``, ``logger``, ``message``, then
    ``request_id`` when inside a request, any ``extra={...}`` fields, and
    ``exception`` (the traceback as text) when an error is logged.
    """

    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }  # fmt: skip
        rid = request_id.get()
        if rid is not None:
            out["request_id"] = rid
        for key, value in vars(record).items():
            if key not in _STANDARD and key not in out:
                out[key] = value
        if record.exc_info:
            out["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            out["stack"] = self.formatStack(record.stack_info)
        # default=str: an odd extra value (a UUID, a Path) becomes text instead of an error.
        return json.dumps(out, default=str, ensure_ascii=False)
