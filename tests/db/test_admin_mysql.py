"""The admin console's SQL (``serving/admin_db.py``) against a real MySQL.

Skipped without ``SHELFSENSE_TEST_DATABASE_URL`` (see ``conftest.py``).

The small seeded database below is built so that every rule of the counting shows up
once: a double click, an add-to-cart (not a click), a click on a product that was not
in the list, a click stamped a little before its impression, traffic outside the window,
and exploration picks. The expected numbers are worked out by hand in the comments.
"""

from __future__ import annotations

import datetime as dt
import time
from decimal import Decimal
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, insert, text
from sqlalchemy.dialects import mysql

from shelfsense.db.models import Event, Experiment, Impression, Product
from shelfsense.serving.admin_db import AdminDB, PolicyCounts
from shelfsense.serving.app import Services, create_app
from shelfsense.serving.models import ServingConfig
from shelfsense.serving.state import ModelStatus, ServingState

NOW = dt.datetime(2026, 12, 18, 12, 0)  # naive UTC, like the table
N_PRODUCTS = 20
KEY = "test-admin-key"


def _pid(i: int) -> str:
    return f"{i:010d}"


def _impressions(
    request: int, policy: str, ts: dt.datetime, items: list[tuple[int, bool]]
) -> list[dict[str, Any]]:
    """One served list: (product number, is_exploration) per slot."""
    return [
        {
            "request_id": f"00000000-0000-4000-8000-{request:012d}",
            "session_id": None,
            "customer_id": None,
            "product_id": _pid(product),
            "rank": rank,
            "score": 0.5,
            "propensity": 0.5,
            "is_exploration": exploring,
            "policy_version": policy,
            "ts": ts,
        }
        for rank, (product, exploring) in enumerate(items, start=1)
    ]  # fmt: skip


def _event(request: int, product: int, kind: str, ts: dt.datetime) -> dict[str, Any]:
    return {
        "request_id": f"00000000-0000-4000-8000-{request:012d}",
        "product_id": _pid(product),
        "type": kind,
        "ts": ts,
    }


def _products(engine: Engine, n: int) -> None:
    with engine.begin() as connection:
        connection.execute(
            insert(Product),
            [
                {
                    "id": _pid(i),
                    "name": f"Product {i}",
                    "category": "Garment Upper body",
                    "colour": "Black",
                    "price": Decimal("9.99"),
                    "image_url": None,
                    "created_at": dt.datetime(2020, 1, 1),
                }
                for i in range(n)
            ],
        )


def _seed(engine: Engine, now: dt.datetime) -> None:
    """The hand-counted traffic. Expected for "the last 24 hours" before ``now``:

    * linucb:v1: lists 1, 2 and 6 = 4 + 2 + 1 = 7 impressions, 2 clicked (product 0 of
      list 1, product 4 of list 2), 2 exploration picks.
    * fallback:popular: list 3 = 2 impressions, no clicks, no exploration.
    * list 4 is 30 hours old: outside, even though it was clicked.
    * distinct products shown: 0, 1, 2, 3, 4, 5, 6, 10 = 8 of 20 = coverage 0.4.
    * exploration share: 2 of 9.
    """
    _products(engine, N_PRODUCTS)
    hour = dt.timedelta(hours=1)
    list_1 = [(0, False), (1, False), (2, True), (3, True)]
    rows = (
        _impressions(1, "linucb:v1", now - 0.5 * hour, list_1)
        + _impressions(2, "linucb:v1", now - 2 * hour, [(0, False), (4, False)])
        + _impressions(3, "fallback:popular", now - 3 * hour, [(5, False), (6, False)])
        + _impressions(4, "linucb:v1", now - 30 * hour, [(7, False), (8, False)])
        # Exactly at the start of the 24 h window: inside (the window includes its start).
        + _impressions(6, "linucb:v1", now - 24 * hour, [(10, False)])
    )  # fmt: skip
    events = [
        _event(1, 0, "click", now - 0.4 * hour),
        _event(1, 0, "click", now - 0.3 * hour),  # the same item again: counts once
        _event(1, 1, "add_to_cart", now - 0.3 * hour),  # not a click
        _event(1, 9, "click", now - 0.3 * hour),  # product 9 was not in list 1
        # Stamped 30 min before its impression (storefront clock behind): still counted.
        _event(2, 4, "click", now - 2.5 * hour),
        _event(4, 7, "click", now - 29 * hour),  # list 4 is outside the window
    ]
    with engine.begin() as connection:
        connection.execute(insert(Impression), rows)
        connection.execute(insert(Event), events)


@pytest.fixture
def seeded(migrated: Engine) -> Engine:
    _seed(migrated, NOW)
    return migrated


def test_window_counts_follow_the_rules(seeded: Engine) -> None:
    counts = AdminDB(seeded).window_counts(NOW - dt.timedelta(hours=24), NOW)
    assert counts.policies == [
        PolicyCounts("fallback:popular", impressions=2, clicks=0, explorations=0),
        PolicyCounts("linucb:v1", impressions=7, clicks=2, explorations=2),
    ]
    assert counts.products_shown == 8 and counts.catalogue_size == N_PRODUCTS
    assert counts.coverage == pytest.approx(0.4)
    assert counts.exploration_share == pytest.approx(2 / 9)


def test_a_shorter_window_sees_less(seeded: Engine) -> None:
    counts = AdminDB(seeded).window_counts(NOW - dt.timedelta(hours=1), NOW)
    # Only list 1: 4 impressions, product 0 clicked, products 2 and 3 explored.
    assert counts.policies == [PolicyCounts("linucb:v1", impressions=4, clicks=1, explorations=2)]
    assert counts.products_shown == 4


def test_the_window_end_is_left_out(seeded: Engine) -> None:
    # A window ending exactly at list 1's time does not include list 1.
    counts = AdminDB(seeded).window_counts(
        NOW - dt.timedelta(hours=1), NOW - dt.timedelta(minutes=30)
    )
    assert counts.policies == []


def test_aware_times_are_compared_as_utc(seeded: Engine) -> None:
    singapore = dt.timezone(dt.timedelta(hours=8))
    until = NOW.replace(tzinfo=dt.UTC).astimezone(singapore)
    counts = AdminDB(seeded).window_counts(until - dt.timedelta(hours=1), until)
    assert counts.impressions == 4


def test_an_empty_database_gives_zeros(migrated: Engine) -> None:
    counts = AdminDB(migrated).window_counts(NOW - dt.timedelta(days=30), NOW)
    assert counts.policies == [] and counts.products_shown == 0 and counts.catalogue_size == 0
    assert counts.exploration_share == 0 and counts.coverage == 0


def test_the_window_is_read_from_the_covering_index(migrated: Engine) -> None:
    """With enough rows for MySQL's planner to care (5,000 impressions over 50 days),
    an hour's window is read from a slice of ``ix_impressions_ts_covering`` only
    ("Using index" = the table itself is never read)."""
    _products(migrated, 200)
    rows = []
    for request in range(1000):
        ts = NOW - dt.timedelta(hours=1.2 * request)
        items = [((request + k) % 200, k == 4) for k in range(5)]
        rows += _impressions(request, f"linucb:v{request % 3}", ts, items)
    with migrated.begin() as connection:
        connection.execute(insert(Impression), rows)
        connection.execute(text("ANALYZE TABLE impressions, events, products"))
    since = NOW - dt.timedelta(hours=1)
    for query in (AdminDB.per_policy_select(since, NOW), AdminDB.products_shown_select(since, NOW)):
        plan = _explain(migrated, query)
        assert plan["key"] == "ix_impressions_ts_covering", plan
        assert plan["type"] == "range" and "Using index" in (plan["Extra"] or ""), plan
    clicks = _explain(migrated, AdminDB.clicks_select(since, NOW), table="impressions")
    assert clicks["key"] != "PRIMARY" and clicks["type"] != "ALL", clicks


def _explain(engine: Engine, query: Any, table: str = "impressions") -> dict[str, Any]:
    sql = str(query.compile(dialect=mysql.dialect(), compile_kwargs={"literal_binds": True}))
    with engine.connect() as connection:
        rows = [dict(r._mapping) for r in connection.execute(text("EXPLAIN " + sql))]
    return next(r for r in rows if r["table"] == table)


# ------------------------------------------------------------------ experiments


def test_experiments_newest_first_and_bad_results_are_null(migrated: Engine) -> None:
    ci = {"ci_low": 0.04, "ci_high": 0.06, "confidence_level": 0.95}
    good = {
        "simulated": True,
        "impressions": 1200,
        "ctr": {"value": 0.05, **ci},
        "ope": [{"estimator": "SNIPS", "value": 0.049, **ci}],
    }
    with migrated.begin() as connection:
        connection.execute(
            insert(Experiment),
            [
                {"name": "ab-1", "arm": "treatment", "policy_version": "linucb:v1",
                 "started_at": dt.datetime(2026, 12, 1), "ended_at": dt.datetime(2026, 12, 8),
                 "results": good},
                {"name": "ab-1", "arm": "control", "policy_version": "fallback:popular",
                 "started_at": dt.datetime(2026, 12, 1), "ended_at": dt.datetime(2026, 12, 8),
                 "results": {"ctr": "not an estimate"}},
                {"name": "ab-2", "arm": "treatment", "policy_version": "linucb:v2",
                 "started_at": dt.datetime(2026, 12, 15), "ended_at": None, "results": None},
            ],
        )  # fmt: skip
    arms = AdminDB(migrated).experiments()
    assert [(a.name, a.arm) for a in arms] == [
        ("ab-2", "treatment"),  # newest first
        ("ab-1", "control"),  # same start: by arm name
        ("ab-1", "treatment"),
    ]
    assert arms[0].ended_at is None and arms[0].results is None
    assert arms[0].started_at == dt.datetime(2026, 12, 15, tzinfo=dt.UTC)
    assert arms[1].results is None  # the bad shape is logged and sent as null
    assert arms[2].results is not None and arms[2].results.ope[0].estimator == "SNIPS"


# ------------------------------------------------------------------ through the API


def test_the_kpis_route_answers_from_mysql_within_300_ms(migrated: Engine) -> None:
    # A minute ahead, so list 6 (exactly 24 h old) is still inside when the request runs.
    now = dt.datetime.now(dt.UTC).replace(tzinfo=None) + dt.timedelta(minutes=1)
    _seed(migrated, now)
    state = ServingState(model_status=ModelStatus.FAILED, admin_key=KEY, admin_db=AdminDB(migrated))
    app = create_app(state, config=ServingConfig(), services=Services())
    with TestClient(app) as client:
        timings = []
        for _ in range(5):
            start = time.perf_counter()
            response = client.get("/v1/admin/kpis", headers={"X-Admin-Key": KEY})
            timings.append(time.perf_counter() - start)
            assert response.status_code == 200
        body = response.json()
        experiments = client.get("/v1/admin/experiments", headers={"X-Admin-Key": KEY})
    assert body["ctr_by_policy"] == [
        {"policy": "fallback:popular", "impressions": 2, "clicks": 0, "ctr": 0.0},
        {"policy": "linucb:v1", "impressions": 7, "clicks": 2, "ctr": pytest.approx(2 / 7)},
    ]
    assert body["coverage"] == pytest.approx(0.4)
    assert body["exploration_share"] == pytest.approx(2 / 9)
    assert max(timings) < 0.3, timings
    assert experiments.status_code == 200 and experiments.json() == {"experiments": []}
