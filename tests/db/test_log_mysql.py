"""The log writer's inserts and `make export-logs`, against a real MySQL.

Skipped without ``SHELFSENSE_TEST_DATABASE_URL`` (see ``conftest.py``).
"""

from __future__ import annotations

import datetime as dt
import json
import statistics
import time
import uuid
from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest
from sqlalchemy import Engine, func, insert, select
from sqlalchemy.orm import Session as OrmSession
from typer.testing import CliRunner

from shelfsense.cli import app as cli_app
from shelfsense.db.export import COLUMNS, export_logs, join_rewards, read_export
from shelfsense.db.models import Customer, Event, Impression, Product, Session
from shelfsense.serving.log_writer import LogBatch, event_row, impression_rows, mysql_writer
from shelfsense.serving.pipeline import Recommendation, Slot

T0 = dt.datetime(2026, 12, 18, 9, 0, 0, 123456)
PRODUCTS = [f"p{i}" for i in range(1, 6)]


@pytest.fixture
def db(migrated: Engine) -> Engine:
    """A migrated database with 5 products and 1 customer."""
    with migrated.begin() as connection:
        connection.execute(
            insert(Product),
            [
                {
                    "id": pid,
                    "name": f"Product {pid}",
                    "category": "Garment",
                    "colour": "Black",
                    "price": Decimal("9.99"),
                    "image_url": None,
                    "created_at": T0,
                }
                for pid in PRODUCTS
            ],
        )
        connection.execute(insert(Customer), [{"id": "known", "is_demo": False}])
    return migrated


def _list(n: int = 3) -> Recommendation:
    slots = tuple(Slot(PRODUCTS[i - 1], i, 0.1 * i, 0.25, i == 1) for i in range(1, n + 1))
    return Recommendation("linucb", {"bandit_policy": "1"}, slots)


def _rows(
    request_id: str,
    *,
    customer: str | None = "known",
    session: str | None = None,
    ts: dt.datetime = T0,
    n: int = 3,
) -> list[dict[str, object]]:
    return impression_rows(request_id, _list(n), customer_id=customer, session_id=session, ts=ts)


def _count(engine: Engine, table: type[Impression] | type[Event] | type[Session]) -> int:
    with engine.connect() as connection:
        return int(connection.execute(select(func.count()).select_from(table)).scalar_one())


def test_a_batch_lands_in_the_tables_exactly(db: Engine) -> None:
    write = mysql_writer(db)
    request = str(uuid.uuid4())
    write(
        LogBatch(
            impressions=_rows(request),
            events=[event_row(request, "p1", "click", T0 + dt.timedelta(seconds=3))],
        )
    )
    with OrmSession(db) as orm:
        rows = orm.scalars(select(Impression).order_by(Impression.rank)).all()
        events = orm.scalars(select(Event)).all()
    assert [(r.request_id, r.product_id, r.rank) for r in rows] == [
        (request, "p1", 1),
        (request, "p2", 2),
        (request, "p3", 3),
    ]
    first = rows[0]
    assert first.propensity == 0.25 and first.is_exploration and first.score == pytest.approx(0.1)
    assert first.policy_version == "linucb:v1" and first.customer_id == "known"
    assert first.ts == T0  # microseconds kept
    assert [(e.request_id, e.product_id, e.type.value) for e in events] == [
        (request, "p1", "click")
    ]


def test_unknown_customers_become_null_and_sessions_are_created_once(db: Engine) -> None:
    write = mysql_writer(db)
    session = str(uuid.uuid4())
    write(LogBatch(impressions=_rows("a" * 36, customer="nobody", session=session)))
    later = T0 + dt.timedelta(minutes=5)
    write(LogBatch(impressions=_rows("b" * 36, customer="known", session=session, ts=later)))
    with OrmSession(db) as orm:
        customers = {
            request: customer
            for request, customer in orm.execute(
                select(Impression.request_id, Impression.customer_id)
            )
        }
        sessions = orm.scalars(select(Session)).all()
    assert customers == {"a" * 36: None, "b" * 36: "known"}
    assert [(s.id, s.customer_id, s.started_at) for s in sessions] == [(session, None, T0)]


def test_rows_about_unknown_products_are_skipped(db: Engine) -> None:
    write = mysql_writer(db)
    rows = _rows("c" * 36)
    rows[1] = {**rows[1], "product_id": "not-in-the-catalogue"}
    write(LogBatch(impressions=rows, events=[event_row("c" * 36, "gone", "click", T0)]))
    assert _count(db, Impression) == 2 and _count(db, Event) == 0


def test_a_failed_batch_leaves_nothing_behind(db: Engine) -> None:
    write = mysql_writer(db)
    rows = _rows("d" * 36)
    rows[2] = {**rows[2], "propensity": 0.0}  # breaks the propensity CHECK constraint
    with pytest.raises(Exception, match="propensity"):
        write(LogBatch(impressions=rows, events=[event_row("d" * 36, "p1", "click", T0)]))
    assert _count(db, Impression) == 0 and _count(db, Event) == 0


def test_a_batch_of_1000_rows_is_one_quick_transaction(db: Engine) -> None:
    write = mysql_writer(db)
    seconds = []
    for _ in range(3):
        batch = LogBatch(
            impressions=[
                row for _ in range(250) for row in _rows(str(uuid.uuid4()), session=None, n=4)
            ]
        )
        start = time.perf_counter()
        write(batch)
        seconds.append(time.perf_counter() - start)
    assert _count(db, Impression) == 3000
    # Generous (CI machines vary): the writer has flush_seconds = 1 s per batch.
    assert statistics.median(seconds) < 1.0, seconds


# ------------------------------------------------------------------ export-logs


def _fill(db: Engine) -> list[str]:
    write = mysql_writer(db)
    requests = [str(uuid.uuid4()) for _ in range(5)]
    for day, request in enumerate(requests):
        ts = T0 + dt.timedelta(days=day)
        write(
            LogBatch(
                impressions=_rows(request, ts=ts, customer=None if day % 2 else "known"),
                events=[
                    event_row(request, "p1", "click", ts),
                    event_row(request, "p1", "add_to_cart", ts),
                    event_row(request, "p2", "click", ts),
                ],
            )
        )
    return requests


def test_export_copies_both_tables_in_chunks(db: Engine, tmp_path: Path) -> None:
    requests = _fill(db)
    summary = export_logs(db, tmp_path, chunk_rows=4)
    assert summary["rows"] == {"impressions": 15, "events": 15}
    assert len(list((tmp_path / "impressions").glob("part-*.parquet"))) == 4  # 4+4+4+3
    impressions = read_export(tmp_path, "impressions")
    events = read_export(tmp_path, "events")
    assert dict(impressions.schema) == COLUMNS["impressions"]
    assert dict(events.schema) == COLUMNS["events"]
    assert impressions["id"].is_sorted() and impressions["id"].n_unique() == 15
    assert impressions["request_id"].unique(maintain_order=True).to_list() == requests
    assert impressions["ts"][0] == T0.replace(tzinfo=dt.UTC)
    assert impressions["is_exploration"].sum() == 5
    assert impressions["customer_id"].null_count() == 6
    assert json.loads((tmp_path / "export.json").read_text())["rows"]["events"] == 15


def test_export_a_time_window_replaces_the_previous_export(db: Engine, tmp_path: Path) -> None:
    _fill(db)
    export_logs(db, tmp_path, chunk_rows=2)
    summary = export_logs(
        db,
        tmp_path,
        since=(T0 + dt.timedelta(days=1)).replace(tzinfo=dt.UTC),
        until=T0 + dt.timedelta(days=3),
    )
    assert summary["rows"] == {"impressions": 6, "events": 6}
    assert read_export(tmp_path, "impressions").height == 6  # old parts are gone


def test_an_empty_export_still_has_the_columns(db: Engine, tmp_path: Path) -> None:
    export_logs(db, tmp_path)
    frame = read_export(tmp_path, "events")
    assert frame.height == 0 and dict(frame.schema) == COLUMNS["events"]


def test_rewards_join_back_to_the_shown_items(db: Engine, tmp_path: Path) -> None:
    _fill(db)
    export_logs(db, tmp_path)
    joined = join_rewards(
        read_export(tmp_path, "impressions"),
        read_export(tmp_path, "events"),
        click_reward=0.2,
        add_to_cart_reward=1.0,
    )
    by_product = joined.group_by("product_id").agg(pl.col("reward").unique()).sort("product_id")
    # p1 was clicked and added to the cart (counts as the cart), p2 clicked, p3 nothing.
    assert by_product.rows() == [("p1", [1.0]), ("p2", [0.2]), ("p3", [0.0])]
    assert joined.height == 15


def test_the_export_logs_command(
    db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fill(db)
    monkeypatch.setenv("SHELFSENSE_DATABASE_URL", db.url.render_as_string(hide_password=False))
    result = CliRunner().invoke(
        cli_app,
        ["export-logs", "--out-dir", str(tmp_path), "--since", "2026-12-20"],
    )
    assert result.exit_code == 0, result.output
    assert read_export(tmp_path, "impressions").height == 9  # days 20, 21, 22


def test_the_export_logs_command_explains_a_missing_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHELFSENSE_DATABASE_URL", "mysql+pymysql://x:y@127.0.0.1:1/none")
    result = CliRunner().invoke(cli_app, ["export-logs", "--out-dir", str(tmp_path)])
    assert result.exit_code == 1
