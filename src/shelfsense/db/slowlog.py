"""`make slow-queries`: sum up MySQL's slow-query log, slowest kinds of query first.

The MySQL container of ``make db-up`` writes every query that takes longer than
``--long-query-time`` seconds to ``/var/lib/mysql/slow.log`` (``docker/docker-compose.yml``).
Each entry looks like this::

    # Time: 2026-12-21T09:30:00.123456Z
    # User@Host: shelfsense[shelfsense] @  [172.18.0.1]  Id:    12
    # Query_time: 1.234567  Lock_time: 0.000002 Rows_sent: 4  Rows_examined: 3000000
    SET timestamp=1766309400;
    SELECT ... FROM impressions WHERE ts >= '2026-12-20 09:30:00' ...;

The same query with different values (another time window, another product) is the same
*kind* of query, so the values are replaced with ``N`` (numbers) and ``'S'`` (text)
before grouping, like MySQL's own ``mysqldumpslow`` does. (That Perl script is not in the
``mysql:8.4`` image, so this is a small Python version.)

For each kind it reports how often it ran, the total and the slowest time, and the rows
MySQL looked at per row it returned: a big ``rows_examined`` with a small ``rows_sent``
usually means a missing index.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

_STATS: Final = re.compile(
    r"^# Query_time: (?P<time>[\d.]+)\s+Lock_time: [\d.]+\s+"
    r"Rows_sent: (?P<sent>\d+)\s+Rows_examined: (?P<examined>\d+)"
)
_SKIP: Final = re.compile(r"^(SET timestamp=|use \w+;)", re.IGNORECASE)
_STRING: Final = re.compile(r"'(?:[^'\\]|\\.|'')*'|\"(?:[^\"\\]|\\.)*\"")
_NUMBER: Final = re.compile(r"\b\d+(?:\.\d+)?\b")
_LIST: Final = re.compile(r"\((?:\s*(?:N|'S')\s*,)+\s*(?:N|'S')\s*\)")
# Several rows in one INSERT: "(...), (...), (...)" becomes "(...)".
_ROWS: Final = re.compile(r"\([^()]*\)(?:\s*,\s*\([^()]*\))+")
_SPACE: Final = re.compile(r"\s+")


def normalise(sql: str) -> str:
    """``sql`` with its values replaced, so queries of one kind look the same."""
    shape = _STRING.sub("'S'", sql)
    shape = _NUMBER.sub("N", shape)
    shape = _ROWS.sub("(...)", shape)
    shape = _LIST.sub("(...)", shape)
    return _SPACE.sub(" ", shape).strip().rstrip(";").rstrip()


@dataclass
class QueryKind:
    """All the slow-log entries of one kind of query."""

    query: str
    count: int = 0
    total_seconds: float = 0.0
    max_seconds: float = 0.0
    rows_sent: int = 0
    rows_examined: int = 0

    @property
    def mean_seconds(self) -> float:
        return self.total_seconds / self.count if self.count else 0.0

    def add(self, seconds: float, sent: int, examined: int) -> None:
        self.count += 1
        self.total_seconds += seconds
        self.max_seconds = max(self.max_seconds, seconds)
        self.rows_sent += sent
        self.rows_examined += examined


def parse(lines: Iterable[str]) -> list[QueryKind]:
    """The query kinds in a slow log, slowest in total first."""
    kinds: dict[str, QueryKind] = {}
    stats: tuple[float, int, int] | None = None
    sql: list[str] = []

    def finish() -> None:
        if stats is not None and sql:
            shape = normalise(" ".join(sql))
            kinds.setdefault(shape, QueryKind(shape)).add(*stats)

    for raw in lines:
        line = raw.rstrip("\n")
        if line.startswith("#"):
            if line.startswith("# Time:"):
                finish()
                stats, sql = None, []
            elif match := _STATS.match(line):
                stats = (float(match["time"]), int(match["sent"]), int(match["examined"]))
            continue
        if stats is None or _SKIP.match(line) or not line.strip():
            continue
        sql.append(line.strip())
    finish()
    return sorted(kinds.values(), key=lambda kind: kind.total_seconds, reverse=True)


def report(kinds: list[QueryKind], top: int = 10, width: int = 160) -> str:
    """A plain-text table of the ``top`` kinds."""
    if not kinds:
        return "The slow-query log is empty: no query took longer than long-query-time."
    lines = []
    for rank, kind in enumerate(kinds[:top], start=1):
        examined = kind.rows_examined / max(kind.rows_sent, 1)
        query = kind.query if len(kind.query) <= width else kind.query[: width - 3] + "..."
        lines.append(
            f"{rank}. ran {kind.count}x, total {kind.total_seconds:.2f} s, "
            f"mean {kind.mean_seconds:.3f} s, max {kind.max_seconds:.3f} s, "
            f"{examined:,.0f} rows examined per row sent\n   {query}"
        )
    return "\n".join(lines)
