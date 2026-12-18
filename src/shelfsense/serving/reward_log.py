"""The reward log: one row for every ``POST /v1/feedback`` call.

It is the record of what the live bandit was told, kept next to the impression log
(``bandit/impressions.py``) in the same Parquet format. Off-policy evaluation and the
simulated A/B test can join it to the served lists on ``(request_id, product_id)``.
It stays in Parquet: the MySQL ``events`` table holds storefront events (``click``,
``add_to_cart``), and these raw numeric rewards come from the simulator and tests only.

==============  ==================  =====================================================
column          type                meaning
==============  ==================  =====================================================
ts              datetime (UTC)      when the feedback arrived
request_id      string (UUID)       the list it is about
product_id      string              the item it is about
reward          float               the reward sent (0 to 1)
added           float               what the bandit actually added: the increase over the
                                    best reward this item of this list had before, so a
                                    repeated click adds 0
learned         bool                True if the bandit learnt from it (False for items it
                                    could not have chosen, the popular fallback list, an
                                    older policy version, or ``added`` = 0)
policy          string              the policy that served the list (``linucb``, or
                                    ``fallback:popular``)
policy_version  string or null      its registry version
==============  ==================  =====================================================

Rows are kept in memory and written as a new ``part-NNNNN.parquet`` file every
``feedback.save_seconds`` (by the API's background saver), when ``flush_rows`` rows are
waiting, and at shutdown. Writing happens in a worker thread, never during a request.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
import threading
from pathlib import Path
from typing import Any, Final

import polars as pl

logger = logging.getLogger(__name__)

COLUMNS: Final[dict[str, pl.DataType]] = {
    "ts": pl.Datetime("us", "UTC"),
    "request_id": pl.String(),
    "product_id": pl.String(),
    "reward": pl.Float64(),
    "added": pl.Float64(),
    "learned": pl.Boolean(),
    "policy": pl.String(),
    "policy_version": pl.String(),
}

_PART_NAME: Final = re.compile(r"^part-(\d+)\.parquet$")


class RewardLog:
    """Collects feedback rows and writes them to Parquet parts in ``directory``."""

    def __init__(self, directory: Path | str, flush_rows: int = 1000) -> None:
        self.directory = Path(directory)
        self.flush_rows = flush_rows
        self.rows_written = 0
        self._pending: list[dict[str, Any]] = []
        self._lock = threading.Lock()  # guards the rows in memory
        self._write_lock = threading.Lock()  # one writer at a time (part numbers)

    def record(
        self,
        request_id: str,
        product_id: str,
        reward: float,
        added: float,
        learned: bool,
        policy: str,
        policy_version: str | None,
    ) -> None:
        """Keep one row in memory (cheap: safe to call during a request)."""
        row = {
            "ts": dt.datetime.now(dt.UTC),
            "request_id": request_id,
            "product_id": product_id,
            "reward": float(reward),
            "added": float(added),
            "learned": learned,
            "policy": policy,
            "policy_version": policy_version,
        }
        with self._lock:
            self._pending.append(row)

    @property
    def pending(self) -> int:
        return len(self._pending)

    def flush(self) -> Path | None:
        """Write the rows kept so far as one new part file (None if there were none)."""
        with self._write_lock:
            with self._lock:
                rows, self._pending = self._pending, []
            if not rows:
                return None
            df = pl.DataFrame(rows, schema=COLUMNS, orient="row")
            self.directory.mkdir(parents=True, exist_ok=True)
            path = _claim_part(self.directory)
            df.write_parquet(path)
            self.rows_written += df.height
        logger.debug("Wrote %d feedback rows to %s", df.height, path)
        return path


def _claim_part(directory: Path) -> Path:
    """A new part file name that no other API process will also pick.

    With several API processes (``WEB_CONCURRENCY``), two could see the same "next"
    number at once; creating the file with ``x`` (fail if it exists) settles who got it.
    """
    number = _next_part(directory)
    while True:
        path = directory / f"part-{number:05d}.parquet"
        try:
            path.open("xb").close()
        except FileExistsError:
            number += 1
            continue
        return path


def _next_part(directory: Path) -> int:
    numbers = [int(m.group(1)) for p in directory.iterdir() if (m := _PART_NAME.match(p.name))]
    return max(numbers, default=-1) + 1


def read_rewards(directory: Path | str) -> pl.DataFrame:
    """Every row of a reward log folder, oldest part first (empty if there is none)."""
    folder = Path(directory)
    parts = sorted(folder.glob("part-*.parquet")) if folder.is_dir() else []
    if not parts:
        return pl.DataFrame(schema=COLUMNS)
    return pl.concat([pl.read_parquet(p) for p in parts])
