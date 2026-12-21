"""`make slow-queries`: reading MySQL's slow-query log (no MySQL needed)."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from shelfsense.cli import app as cli_app
from shelfsense.db.slowlog import normalise, parse, report

LOG = """\
/usr/sbin/mysqld, Version: 8.4.13 (MySQL Community Server - GPL). started with:
Tcp port: 3306  Unix socket: /var/run/mysqld/mysqld.sock
Time                 Id Command    Argument
# Time: 2026-12-21T09:30:00.000001Z
# User@Host: shelfsense[shelfsense] @  [172.18.0.1]  Id:    12
# Query_time: 1.500000  Lock_time: 0.000002 Rows_sent: 4  Rows_examined: 3000000
use shelfsense;
SET timestamp=1766309400;
SELECT count(*) FROM impressions
WHERE ts >= '2026-12-20 09:30:00' AND rank = 3;
# Time: 2026-12-21T09:31:00.000001Z
# User@Host: shelfsense[shelfsense] @  [172.18.0.1]  Id:    12
# Query_time: 0.500000  Lock_time: 0.000002 Rows_sent: 4  Rows_examined: 1000000
SET timestamp=1766309460;
SELECT count(*) FROM impressions WHERE ts >= '2026-12-14 09:31:00' AND rank = 1;
# Time: 2026-12-21T09:32:00.000001Z
# User@Host: shelfsense[shelfsense] @  [172.18.0.1]  Id:    13
# Query_time: 0.300000  Lock_time: 0.000002 Rows_sent: 0  Rows_examined: 0
SET timestamp=1766309520;
INSERT INTO events (request_id, product_id, type, ts)
VALUES ('a', '1', 'click', '2026-12-21'),('b', '2', 'click', '2026-12-21');
"""


def test_values_are_replaced() -> None:
    assert normalise("SELECT * FROM t WHERE id = 42 AND name = 'it''s'  ;") == (
        "SELECT * FROM t WHERE id = N AND name = 'S'"
    )
    assert normalise("SELECT 1 FROM t WHERE id IN (1, 2, 3)") == (
        "SELECT N FROM t WHERE id IN (...)"
    )
    assert normalise("INSERT INTO t (a, b) VALUES (1, 'x'), (2, 'y')") == (
        "INSERT INTO t (a, b) VALUES (...)"
    )


def test_queries_of_one_kind_are_grouped_slowest_first() -> None:
    kinds = parse(LOG.splitlines(keepends=True))
    assert [kind.count for kind in kinds] == [2, 1]
    select = kinds[0]
    assert select.query == "SELECT count(*) FROM impressions WHERE ts >= 'S' AND rank = N"
    assert select.total_seconds == 2.0
    assert select.max_seconds == 1.5
    assert select.mean_seconds == 1.0
    assert select.rows_examined == 4_000_000
    assert kinds[1].query.startswith("INSERT INTO events")


def test_report_shows_rows_examined_per_row_sent() -> None:
    text = report(parse(LOG.splitlines()), top=1)
    assert "ran 2x, total 2.00 s" in text
    assert "500,000 rows examined per row sent" in text
    assert "INSERT" not in text
    assert "empty" in report([])


def test_cli_reads_a_file(tmp_path: Path) -> None:
    log = tmp_path / "slow.log"
    log.write_text(LOG)
    result = CliRunner().invoke(cli_app, ["slow-queries", str(log), "--top", "1"])
    assert result.exit_code == 0
    assert "ran 2x" in result.output


def test_cli_reads_the_input() -> None:
    result = CliRunner().invoke(cli_app, ["slow-queries", "-"], input=LOG)
    assert result.exit_code == 0
    assert "INSERT INTO events" in result.output
