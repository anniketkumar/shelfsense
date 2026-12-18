"""The log writer: every served list and every storefront event goes to MySQL.

Why not write to MySQL inside the request?
------------------------------------------
One recommendation is 12 impression rows (up to 50). Inserting them during the request
would add a database round trip, a few milliseconds on a good day and seconds when MySQL
is busy, to every answer. So the request only **adds the rows to a list in memory**
(microseconds) and returns. A background task takes the waiting rows every
``logs.flush_seconds`` (or sooner, once ``logs.batch_rows`` are waiting) and writes them
all with one ``INSERT`` per table, in one transaction, in a worker thread. This is the
"log queue, batched writes" box of the design doc (section 2.1)::

    POST /v1/recommend ──> add_impressions(rows)        in memory, no waiting
                               │
              every flush_seconds, or batch_rows waiting
                               ▼
                 write(batch)  one transaction:  sessions + impressions + events

What happens when MySQL is down or slow
---------------------------------------
Requests don't notice: they only append to the list. A batch that fails to write is
put back in front of the waiting rows and tried again after ``logs.retry_seconds``, so
nothing is lost while MySQL restarts. Only if more than ``logs.max_pending_rows`` rows
are waiting (MySQL down for a long time) are new rows **dropped**, so the API can't run
out of memory. Dropped rows are counted in ``LogWriter.dropped_rows`` and logged.

At shutdown, whatever is still waiting is written once more (for up to
``logs.shutdown_seconds``), so stopping the API loses nothing either.

The rows
--------
:func:`impression_rows` turns one :class:`Recommendation` into one row per shown item,
with exactly the columns of the MySQL ``impressions`` table. :func:`event_row` builds
one ``events`` row (``POST /v1/events`` calls it, see ``events.py``).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Final

from shelfsense.serving.models import LogSettings
from shelfsense.serving.pipeline import FALLBACK_POLICY, Recommendation

logger = logging.getLogger(__name__)

Row = dict[str, Any]


@dataclass
class LogBatch:
    """Rows waiting to be written together."""

    impressions: list[Row] = field(default_factory=list)
    events: list[Row] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.impressions) + len(self.events)


#: Writes one batch, or raises. Blocking: the writer runs it in a worker thread.
WriteBatch = Callable[[LogBatch], None]


def utc_now() -> dt.datetime:
    """The current time in UTC, without a time zone (how MySQL stores it)."""
    return dt.datetime.now(dt.UTC).replace(tzinfo=None)


def policy_version(result: Recommendation) -> str:
    """What goes in ``impressions.policy_version``: ``linucb:v1``, or ``fallback:popular``.

    The table has no separate policy column, so the name and the registry version go
    together. That keeps "CTR by policy" one ``GROUP BY policy_version``.
    """
    if result.policy == FALLBACK_POLICY:
        return FALLBACK_POLICY
    version = result.versions.get("bandit_policy")
    return f"{result.policy}:v{version}" if version else result.policy


def impression_rows(
    request_id: str,
    result: Recommendation,
    *,
    customer_id: str | None,
    session_id: str | None,
    ts: dt.datetime,
) -> list[Row]:
    """One ``impressions`` row per item of the served list, in list order."""
    version = policy_version(result)
    return [
        {
            "request_id": request_id,
            "session_id": session_id,
            "customer_id": customer_id,
            "product_id": slot.product_id,
            "rank": slot.rank,
            "score": slot.score,
            "propensity": slot.propensity,
            "is_exploration": slot.is_exploration,
            "policy_version": version,
            "ts": ts,
        }
        for slot in result.slots
    ]


def event_row(request_id: str, product_id: str, event_type: str, ts: dt.datetime) -> Row:
    """One ``events`` row: a ``click`` or ``add_to_cart`` on an item of a served list."""
    return {"request_id": request_id, "product_id": product_id, "type": event_type, "ts": ts}


class LogWriter:
    """Collects rows in memory and writes them in batches in the background.

    Call :meth:`add_impressions` / :meth:`add_event` from the routes (they never wait),
    start :meth:`run` once as a background task, and at shutdown call :meth:`stop`, wait
    for that task to end, then ``await`` :meth:`close`.

    Counters (for tests now, Prometheus later, #43): ``written_impressions``,
    ``written_events``, ``failed_writes`` (write attempts that raised) and
    ``dropped_rows`` (rows refused because ``max_pending_rows`` were waiting).
    """

    def __init__(self, write: WriteBatch, settings: LogSettings | None = None) -> None:
        self.write = write
        self.settings = settings or LogSettings()
        self._waiting = LogBatch()
        self._full = asyncio.Event()
        self._stop = asyncio.Event()
        self.written_impressions = 0
        self.written_events = 0
        self.failed_writes = 0
        self.dropped_rows = 0

    # ---------------------------------------------------------------- adding rows

    @property
    def pending(self) -> int:
        """Rows waiting to be written."""
        return len(self._waiting)

    def _room_for(self, n: int) -> bool:
        if self.pending + n <= self.settings.max_pending_rows:
            return True
        if self.dropped_rows == 0:
            logger.error(
                "More than %d log rows are waiting (is MySQL down?): new rows are dropped "
                "until it catches up.",
                self.settings.max_pending_rows,
            )
        self.dropped_rows += n
        return False

    def _added(self) -> None:
        if self.pending >= self.settings.batch_rows:
            self._full.set()

    def add_impressions(self, rows: list[Row]) -> None:
        """Queue the rows of one served list (all or none, so a list is never half-logged)."""
        if rows and self._room_for(len(rows)):
            self._waiting.impressions.extend(rows)
            self._added()

    def add_event(self, row: Row) -> None:
        """Queue one storefront event."""
        if self._room_for(1):
            self._waiting.events.append(row)
            self._added()

    # ---------------------------------------------------------------- writing

    def _take(self) -> LogBatch:
        batch, self._waiting = self._waiting, LogBatch()
        if not self._stop.is_set():
            self._full.clear()
        return batch

    def _put_back(self, batch: LogBatch) -> None:
        # In front of anything that arrived meanwhile, so rows keep their order.
        self._waiting.impressions[:0] = batch.impressions
        self._waiting.events[:0] = batch.events

    async def flush(self) -> bool:
        """Write everything waiting now. Returns False (rows put back) if the write failed."""
        if not self.pending:
            return True
        batch = self._take()
        try:
            await asyncio.to_thread(self.write, batch)
        except Exception as error:
            self.failed_writes += 1
            self._put_back(batch)
            logger.warning(
                "Could not write %d log rows to MySQL (%s); %d waiting, trying again in %g s.",
                len(batch),
                error,
                self.pending,
                self.settings.retry_seconds,
            )
            return False
        self.written_impressions += len(batch.impressions)
        self.written_events += len(batch.events)
        return True

    async def _wait(self, event: asyncio.Event, seconds: float) -> None:
        with suppress(TimeoutError):
            await asyncio.wait_for(event.wait(), timeout=seconds)

    async def run(self) -> None:
        """Write the waiting rows every ``flush_seconds`` (sooner when a batch is full),
        until :meth:`stop`. Start it once, as a background task."""
        while not self._stop.is_set():
            await self._wait(self._full, self.settings.flush_seconds)
            if self._stop.is_set():
                break
            if not await self.flush():
                await self._wait(self._stop, self.settings.retry_seconds)

    def stop(self) -> None:
        """Ask :meth:`run` to end after the write it is doing now (if any)."""
        self._stop.set()
        self._full.set()

    async def close(self) -> None:
        """Write what is left (trying for up to ``shutdown_seconds``). Call it after
        :meth:`run` has ended (see :meth:`stop`)."""
        self._stop.set()
        end = time.monotonic() + self.settings.shutdown_seconds
        while self.pending:
            if await self.flush():
                break
            left = end - time.monotonic()
            if left <= 0:
                logger.error("Shutting down: %d log rows could not be written.", self.pending)
                break
            await asyncio.sleep(min(self.settings.retry_seconds, left))


#: How many ids go into one ``WHERE id IN (...)`` lookup.
_LOOKUP_CHUNK: Final = 1000


def mysql_writer(engine: Any) -> WriteBatch:
    """A :data:`WriteBatch` that inserts into the MySQL tables of ``engine``.

    One transaction per batch, so a failed batch leaves nothing behind and can simply be
    tried again. Before inserting, it makes the rows fit the foreign keys:

    * ``customer_id`` that is not in ``customers`` (a made-up id, or a customer added
      after ``make seed-db``) is stored as NULL, like a new visitor.
    * Each new ``session_id`` gets a ``sessions`` row (its customer, and the time of its
      first list). A session that already exists is left as it is.
    * Rows about a product that is not in ``products`` are skipped (counted in the log).
    """
    from sqlalchemy import insert, select

    from shelfsense.db.models import Customer, Event, Impression, Product, Session

    def existing(connection: Any, column: Any, ids: set[str]) -> set[str]:
        found: set[str] = set()
        wanted = sorted(ids)
        for start in range(0, len(wanted), _LOOKUP_CHUNK):
            chunk = wanted[start : start + _LOOKUP_CHUNK]
            found.update(connection.execute(select(column).where(column.in_(chunk))).scalars())
        return found

    def write(batch: LogBatch) -> None:
        with engine.begin() as connection:
            customers = existing(
                connection,
                Customer.id,
                {r["customer_id"] for r in batch.impressions if r["customer_id"] is not None},
            )
            products = existing(
                connection,
                Product.id,
                {r["product_id"] for r in [*batch.impressions, *batch.events]},
            )
            impressions = [
                {**r, "customer_id": r["customer_id"] if r["customer_id"] in customers else None}
                for r in batch.impressions
                if r["product_id"] in products
            ]
            events = [r for r in batch.events if r["product_id"] in products]
            skipped = len(batch) - len(impressions) - len(events)
            if skipped:
                logger.warning("Skipped %d log rows about products not in MySQL.", skipped)

            sessions: dict[str, Row] = {}
            for r in impressions:
                sid = r["session_id"]
                if sid is not None and sid not in sessions:
                    sessions[sid] = {
                        "id": sid,
                        "customer_id": r["customer_id"],
                        "started_at": r["ts"],
                    }
            new = set(sessions) - existing(connection, Session.id, set(sessions))
            if new:
                connection.execute(insert(Session), [sessions[s] for s in sorted(new)])
            if impressions:
                connection.execute(insert(Impression), impressions)
            if events:
                connection.execute(insert(Event), events)

    return write
