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
from shelfsense.serving.admin_db import AdminDB, BucketCounts, PolicyCounts
from shelfsense.serving.app import Services, create_app
from shelfsense.serving.models import ServingConfig
from shelfsense.serving.state import ModelStatus, ServingState

NOW = dt.datetime(2026, 12, 18, 12, 0)  # naive UTC, like the table
N_PRODUCTS = 20
KEY = "test-admin-key"
HEADERS = {"X-Admin-Key": KEY}
HOUR = dt.timedelta(hours=1)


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


def _admin_client(engine: Engine) -> TestClient:
    state = ServingState(model_status=ModelStatus.FAILED, admin_key=KEY, admin_db=AdminDB(engine))
    return TestClient(create_app(state, config=ServingConfig(), services=Services()))


@pytest.fixture
def seeded(migrated: Engine) -> Engine:
    _seed(migrated, NOW)
    return migrated


def test_window_counts_follow_the_rules(seeded: Engine) -> None:
    counts = AdminDB(seeded).window_counts(NOW - dt.timedelta(hours=24), NOW, HOUR)
    assert counts.policies == [
        PolicyCounts("fallback:popular", impressions=2, clicks=0, explorations=0),
        PolicyCounts("linucb:v1", impressions=7, clicks=2, explorations=2),
    ]
    assert counts.products_shown == 8 and counts.catalogue_size == N_PRODUCTS
    assert counts.coverage == pytest.approx(0.4)
    assert counts.exploration_share == pytest.approx(2 / 9)


def test_the_chart_slots_add_up_to_the_totals(seeded: Engine) -> None:
    """Hourly slots of the last 24 hours, counted from the window's start (NOW - 24 h):
    list 6 is in slot 0, list 3 in slot 21, list 2 in slot 22 (its click too, though
    stamped in slot 21) and list 1 in slot 23."""
    since = NOW - dt.timedelta(hours=24)
    counts = AdminDB(seeded).window_counts(since, NOW, HOUR)

    def at(hour: int) -> dt.datetime:
        return (since + hour * HOUR).replace(tzinfo=dt.UTC)

    assert counts.series == [
        BucketCounts(at(0), "linucb:v1", impressions=1, clicks=0),
        BucketCounts(at(21), "fallback:popular", impressions=2, clicks=0),
        BucketCounts(at(22), "linucb:v1", impressions=2, clicks=1),
        BucketCounts(at(23), "linucb:v1", impressions=4, clicks=1),
    ]
    for policy in counts.policies:
        slots = [b for b in counts.series if b.policy == policy.policy]
        assert sum(b.impressions for b in slots) == policy.impressions
        assert sum(b.clicks for b in slots) == policy.clicks


# The same rules written as one plain SQL query, independent of admin_db.py: the admin
# page must show exactly what this says.
PLAIN_SQL = text(
    """
    SELECT i.policy_version AS policy,
           COUNT(*) AS impressions,
           SUM(EXISTS (SELECT 1 FROM events e
                       WHERE e.type = 'click' AND e.request_id = i.request_id
                         AND e.product_id = i.product_id)) AS clicks,
           SUM(i.is_exploration) AS explorations
    FROM impressions i
    WHERE i.ts >= :since AND i.ts < :until
    GROUP BY i.policy_version
    ORDER BY i.policy_version
    """
)


@pytest.mark.parametrize("window", ["1h", "24h", "7d"])
def test_the_kpis_route_matches_plain_sql(migrated: Engine, window: str) -> None:
    """Acceptance (#58): the numbers the admin page shows (the route's answer) match a
    plain SQL count on seeded data: about 3,000 impressions over 8 days, two policies."""
    _products(migrated, 200)
    now = dt.datetime.now(dt.UTC).replace(tzinfo=None, microsecond=0)
    rows: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    for request in range(600):
        ts = now - dt.timedelta(minutes=19 * request + 1)
        policy = "linucb:v1" if request % 4 else "fallback:popular"
        items = [((request * 7 + k) % 200, request % 4 != 0 and k == 3) for k in range(5)]
        rows += _impressions(request, policy, ts, items)
        if request % 3 == 0:  # some clicks, one of them twice
            events.append(_event(request, items[0][0], "click", ts + dt.timedelta(seconds=5)))
            events.append(_event(request, items[0][0], "click", ts + dt.timedelta(seconds=9)))
        if request % 5 == 0:
            events.append(_event(request, items[1][0], "add_to_cart", ts))
    with migrated.begin() as connection:
        connection.execute(insert(Impression), rows)
        connection.execute(insert(Event), events)

    client = _admin_client(migrated)
    with client:
        response = client.get("/v1/admin/kpis", params={"window": window}, headers=HEADERS)
    assert response.status_code == 200, response.text
    body = response.json()
    until = dt.datetime.fromisoformat(body["generated_at"]).astimezone(dt.UTC).replace(tzinfo=None)
    since = until - {"1h": HOUR, "24h": 24 * HOUR, "7d": 7 * 24 * HOUR}[window]
    with migrated.connect() as connection:
        plain = connection.execute(PLAIN_SQL, {"since": since, "until": until}).all()
        shown = connection.execute(
            text(
                "SELECT COUNT(DISTINCT product_id) FROM impressions"
                " WHERE ts >= :since AND ts < :until"
            ),
            {"since": since, "until": until},
        ).scalar_one()
    assert plain, "the seeded data should have traffic in every window"
    assert [(p["policy"], p["impressions"], p["clicks"]) for p in body["ctr_by_policy"]] == [
        (r.policy, int(r.impressions), int(r.clicks)) for r in plain
    ]
    total = sum(int(r.impressions) for r in plain)
    assert body["exploration_share"] == pytest.approx(
        sum(int(r.explorations) for r in plain) / total
    )
    assert body["coverage"] == pytest.approx(int(shown) / 200)
    for p in body["ctr_by_policy"]:
        slots = [s for s in body["ctr_series"] if s["policy"] == p["policy"]]
        assert sum(s["impressions"] for s in slots) == p["impressions"]
        assert sum(s["clicks"] for s in slots) == p["clicks"]


def test_a_shorter_window_sees_less(seeded: Engine) -> None:
    counts = AdminDB(seeded).window_counts(NOW - dt.timedelta(hours=1), NOW, HOUR)
    # Only list 1: 4 impressions, product 0 clicked, products 2 and 3 explored.
    assert counts.policies == [PolicyCounts("linucb:v1", impressions=4, clicks=1, explorations=2)]
    assert counts.products_shown == 4


def test_the_window_end_is_left_out(seeded: Engine) -> None:
    # A window ending exactly at list 1's time does not include list 1.
    counts = AdminDB(seeded).window_counts(
        NOW - dt.timedelta(hours=1), NOW - dt.timedelta(minutes=30), HOUR
    )
    assert counts.policies == []


def test_aware_times_are_compared_as_utc(seeded: Engine) -> None:
    singapore = dt.timezone(dt.timedelta(hours=8))
    until = NOW.replace(tzinfo=dt.UTC).astimezone(singapore)
    counts = AdminDB(seeded).window_counts(until - dt.timedelta(hours=1), until, HOUR)
    assert counts.impressions == 4


def test_an_empty_database_gives_zeros(migrated: Engine) -> None:
    counts = AdminDB(migrated).window_counts(NOW - dt.timedelta(days=30), NOW, HOUR)
    assert counts.policies == [] and counts.products_shown == 0 and counts.catalogue_size == 0
    assert counts.series == []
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
    queries = (
        AdminDB.per_policy_select(since, NOW, 300),
        AdminDB.products_shown_select(since, NOW),
    )
    for query in queries:
        plan = _explain(migrated, query)
        assert plan["key"] == "ix_impressions_ts_covering", plan
        assert plan["type"] == "range" and "Using index" in (plan["Extra"] or ""), plan
    clicks = _explain(migrated, AdminDB.clicks_select(since, NOW, 300), table="impressions")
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
