"""The Alembic migrations on a real MySQL: up from empty, down to nothing, and back.

Needs ``SHELFSENSE_TEST_DATABASE_URL`` (see conftest.py); skipped without it.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Callable
from typing import Any

import pytest
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import Engine, insert, inspect, text
from sqlalchemy.exc import DBAPIError, IntegrityError

from shelfsense.db.models import Base, Customer, Event, Impression, Product, Session

RunAlembic = Callable[[Engine, str, str], None]

TABLES = {"products", "customers", "sessions", "impressions", "events", "experiments"}
NOW = dt.datetime(2026, 12, 14, 9, 30, 0, 123456)


def _tables(engine: Engine) -> set[str]:
    return set(inspect(engine).get_table_names())


def _indexes(engine: Engine, table: str) -> dict[tuple[str | None, ...], dict[str, Any]]:
    """Index (and unique constraint) column lists of ``table`` -> their details."""
    inspector = inspect(engine)
    found = {tuple(i["column_names"]): dict(i) for i in inspector.get_indexes(table)}
    for unique in inspector.get_unique_constraints(table):
        found[tuple(unique["column_names"])] = {**unique, "unique": True}
    return found


def _seed_one_of_each(engine: Engine) -> None:
    """One row in every table, linked the way the API will link them."""
    request_id = str(uuid.uuid4())
    with engine.begin() as connection:
        connection.execute(
            insert(Product),
            {
                "id": "0706016001",
                "name": "Jade HW Skinny Denim TRS",
                "category": "Garment Lower body",
                "colour": "Dark Blue",
                "price": 19.99,
                "image_url": None,
                "created_at": NOW,
            },
        )
        connection.execute(insert(Customer), {"id": "demo-0001", "is_demo": True})
        connection.execute(
            insert(Session),
            {"id": str(uuid.uuid4()), "customer_id": "demo-0001", "started_at": NOW},
        )
        connection.execute(insert(Impression), _impression(request_id))
        connection.execute(
            insert(Event),
            {"request_id": request_id, "product_id": "0706016001", "type": "click", "ts": NOW},
        )
        connection.execute(
            text(
                "INSERT INTO experiments (name, arm, policy_version, started_at, results) "
                "VALUES ('ab-1', 'linucb', 'v1', :ts, JSON_OBJECT('ctr', 0.1))"
            ),
            {"ts": NOW},
        )


def _impression(request_id: str, **changes: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "request_id": request_id,
        "customer_id": "demo-0001",
        "product_id": "0706016001",
        "rank": 1,
        "score": 0.42,
        "propensity": 0.9,
        "is_exploration": False,
        "policy_version": "bandit-policy/1",
        "ts": NOW,
    }
    return row | changes


def test_upgrade_from_empty_creates_every_table(
    engine: Engine, run_alembic: RunAlembic, head_revision: str
) -> None:
    assert _tables(engine) == set()

    run_alembic(engine, "upgrade", "head")

    assert _tables(engine) == TABLES | {"alembic_version"}
    with engine.connect() as connection:
        assert MigrationContext.configure(connection).get_current_revision() == head_revision


def test_migrated_schema_matches_the_models(migrated: Engine) -> None:
    """What `alembic check` does: the models and the migrations describe the same schema."""
    with migrated.connect() as connection:
        context = MigrationContext.configure(connection, opts={"compare_type": True})
        differences = compare_metadata(context, Base.metadata)
    assert differences == []


def test_indexes_from_the_design_doc_exist(migrated: Engine) -> None:
    products = _indexes(migrated, "products")
    assert ("category", "created_at") in products
    assert ("created_at",) in products
    assert products[("name",)]["dialect_options"]["mysql_prefix"] == "FULLTEXT"

    assert _indexes(migrated, "impressions")[("request_id", "rank")]["unique"]
    assert ("policy_version", "ts") in _indexes(migrated, "impressions")
    covering = ("ts", "policy_version", "is_exploration", "product_id", "request_id")
    assert _indexes(migrated, "impressions")[covering]["name"] == "ix_impressions_ts_covering"
    assert {("request_id",), ("type", "ts")} <= set(_indexes(migrated, "events"))
    assert ("customer_id", "started_at") in _indexes(migrated, "sessions")
    assert ("is_demo",) in _indexes(migrated, "customers")


def test_timestamps_keep_microseconds(migrated: Engine) -> None:
    _seed_one_of_each(migrated)
    with migrated.connect() as connection:
        assert connection.scalar(text("SELECT ts FROM events")) == NOW


def test_downgrade_removes_everything_even_with_rows(
    migrated: Engine, run_alembic: RunAlembic
) -> None:
    _seed_one_of_each(migrated)

    run_alembic(migrated, "downgrade", "base")

    assert _tables(migrated) == {"alembic_version"}
    with migrated.connect() as connection:
        assert MigrationContext.configure(connection).get_current_revision() is None


def test_upgrade_works_again_after_downgrade(migrated: Engine, run_alembic: RunAlembic) -> None:
    run_alembic(migrated, "downgrade", "base")
    run_alembic(migrated, "upgrade", "head")
    assert _tables(migrated) == TABLES | {"alembic_version"}


def test_one_request_cannot_fill_the_same_slot_twice(migrated: Engine) -> None:
    _seed_one_of_each(migrated)
    request_id = str(uuid.uuid4())
    with migrated.begin() as connection:
        connection.execute(insert(Impression), _impression(request_id, rank=1))
    with pytest.raises(IntegrityError), migrated.begin() as connection:
        connection.execute(insert(Impression), _impression(request_id, rank=1))


def test_impression_must_point_at_a_known_product(migrated: Engine) -> None:
    _seed_one_of_each(migrated)
    with pytest.raises(IntegrityError), migrated.begin() as connection:
        connection.execute(insert(Impression), _impression(str(uuid.uuid4()), product_id="nope"))


@pytest.mark.parametrize(
    "changes", [{"propensity": 0.0}, {"propensity": 1.5}, {"rank": 0}], ids=str
)
def test_check_constraints_reject_bad_impressions(
    migrated: Engine, changes: dict[str, Any]
) -> None:
    _seed_one_of_each(migrated)
    with pytest.raises(DBAPIError), migrated.begin() as connection:
        connection.execute(insert(Impression), _impression(str(uuid.uuid4()), **changes))


def test_event_type_is_click_or_add_to_cart_only(migrated: Engine) -> None:
    _seed_one_of_each(migrated)
    with pytest.raises(DBAPIError), migrated.begin() as connection:
        # Raw SQL, because the Python enum would refuse "purchase" before MySQL sees it.
        connection.execute(
            text(
                "INSERT INTO events (request_id, product_id, type, ts) "
                "VALUES (:r, '0706016001', 'purchase', :ts)"
            ),
            {"r": str(uuid.uuid4()), "ts": NOW},
        )
