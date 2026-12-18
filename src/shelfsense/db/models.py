"""The MySQL tables as SQLAlchemy 2.0 classes (design doc section 3.3).

Each class is one table and each attribute one column. ``Mapped[str | None]`` means the
column may be empty (NULL); ``Mapped[str]`` means it may not. The API code uses these
classes to read and write rows without writing SQL by hand.

These classes do **not** create the tables. The migrations in ``migrations/versions/``
do, and ``tests/db/test_migrations.py`` checks that the two describe exactly the same
schema, so they can't drift apart.

How the tables connect::

    customers 1 ── * sessions          a customer's visits (no customer = new visitor)
    customers 1 ── * impressions       what a customer was shown
    products  1 ── * impressions       where a product was shown
    sessions  1 ── * impressions       which visit it was shown in
    products  1 ── * events            clicks and add-to-carts on a product
    impressions ┄┄ events              same request_id (a logical link, no foreign key)

``request_id`` links an event to the slate it came from. It is not a foreign key, because
one request writes up to 50 impression rows, so ``request_id`` alone is not unique there.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from enum import StrEnum
from typing import Any, Final

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Double,
    Enum,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Numeric,
    SmallInteger,
    String,
    UniqueConstraint,
    false,
)
from sqlalchemy.dialects import mysql
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Every constraint and index gets a predictable name (for example "ix_products_category").
# Without this, MySQL invents names, and a later migration couldn't drop them by name.
NAMING_CONVENTION: Final = {
    "pk": "pk_%(table_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
}

# All times are UTC, stored without a time zone. MySQL's plain DATETIME keeps whole
# seconds only; fsp=6 keeps microseconds, so events in the same second stay in order.
Timestamp = DateTime().with_variant(mysql.DATETIME(fsp=6), "mysql")

# Ids: H&M article ids are 10 digits, customer ids 64 hex characters (openapi.yaml allows
# up to 32 and 64). Request and session ids are UUIDs: always 36 characters.
PRODUCT_ID = String(32)
CUSTOMER_ID = String(64)
UUID = String(36)


class Base(DeclarativeBase):
    """Parent of every table class. Holds the shared naming convention."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class EventType(StrEnum):
    """What a shopper did with a recommended product. No ``purchase``: there is no checkout."""

    CLICK = "click"
    ADD_TO_CART = "add_to_cart"


def _enum_values(enum: type[StrEnum]) -> list[str]:
    # Store "click", not the Python name "CLICK".
    return [member.value for member in enum]


class Product(Base):
    """One product in the catalogue. In the private world, one H&M article."""

    __tablename__ = "products"

    id: Mapped[str] = mapped_column(PRODUCT_ID, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    category: Mapped[str] = mapped_column(String(64))
    colour: Mapped[str] = mapped_column(String(64))
    price: Mapped[Decimal] = mapped_column(Numeric(10, 2))
    image_url: Mapped[str | None] = mapped_column(String(500))
    created_at: Mapped[dt.datetime] = mapped_column(Timestamp, index=True)

    __table_args__ = (
        # "This category, newest first" (GET /v1/products?category=...) is read straight
        # from this index, already in order: no sorting. It also serves "this category".
        Index(None, "category", "created_at"),
        # FULLTEXT lets the catalogue search words in the name (MATCH ... AGAINST).
        Index("ix_products_name_fulltext", "name", mysql_prefix="FULLTEXT"),
        CheckConstraint("price >= 0", name="price_not_negative"),
    )


class Customer(Base):
    """One customer. ``is_demo`` marks the few the storefront's switcher offers."""

    __tablename__ = "customers"

    id: Mapped[str] = mapped_column(CUSTOMER_ID, primary_key=True)
    # Made-up names, only for demo customers. Real customers stay anonymous (NULL).
    display_name: Mapped[str | None] = mapped_column(String(64))
    age_bucket: Mapped[str | None] = mapped_column(String(16))
    segment: Mapped[str | None] = mapped_column(String(32))
    # Indexed so "the demo customers" doesn't read all 1.4 million rows.
    is_demo: Mapped[bool] = mapped_column(Boolean, server_default=false(), index=True)


class Session(Base):
    """One storefront visit. ``customer_id`` is empty for a new visitor."""

    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(UUID, primary_key=True)
    customer_id: Mapped[str | None] = mapped_column(ForeignKey("customers.id"))
    started_at: Mapped[dt.datetime] = mapped_column(Timestamp)
    device: Mapped[str | None] = mapped_column(String(16))

    __table_args__ = (Index(None, "customer_id", "started_at"),)


class Impression(Base):
    """One product shown in one slot of one recommendation response.

    ``propensity`` is the probability the policy had of putting this product in this
    slot. Off-policy evaluation divides by it, so it must be above 0. It is stored as a
    DOUBLE (about 16 digits), not a FLOAT (about 7), so small probabilities stay exact.
    """

    __tablename__ = "impressions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(UUID)
    session_id: Mapped[str | None] = mapped_column(ForeignKey("sessions.id"))
    customer_id: Mapped[str | None] = mapped_column(ForeignKey("customers.id"))
    product_id: Mapped[str] = mapped_column(ForeignKey("products.id"))
    rank: Mapped[int] = mapped_column(SmallInteger)
    score: Mapped[float] = mapped_column(Double)
    propensity: Mapped[float] = mapped_column(Double)
    is_exploration: Mapped[bool] = mapped_column(Boolean)
    policy_version: Mapped[str] = mapped_column(String(64))
    ts: Mapped[dt.datetime] = mapped_column(Timestamp)

    __table_args__ = (
        UniqueConstraint("request_id", "rank"),
        Index(None, "policy_version", "ts"),
        # The admin console's KPIs read a time window of impressions (GET
        # /v1/admin/kpis). This index starts with ts and holds every column those
        # queries read, so MySQL reads just the window's slice of it, never the table.
        Index(
            "ix_impressions_ts_covering",
            "ts",
            "policy_version",
            "is_exploration",
            "product_id",
            "request_id",
        ),
        CheckConstraint("`rank` >= 1", name="rank_from_one"),
        CheckConstraint("propensity > 0 AND propensity <= 1", name="propensity_in_range"),
    )


class Event(Base):
    """A click or add-to-cart on a recommended product, linked by ``request_id``."""

    __tablename__ = "events"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(UUID, index=True)
    product_id: Mapped[str] = mapped_column(ForeignKey("products.id"))
    type: Mapped[EventType] = mapped_column(
        Enum(EventType, name="event_type", values_callable=_enum_values)
    )
    ts: Mapped[dt.datetime] = mapped_column(Timestamp)

    __table_args__ = (Index(None, "type", "ts"),)


class Experiment(Base):
    """One arm of an A/B test or OPE comparison, and (once finished) its results."""

    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100))
    arm: Mapped[str] = mapped_column(String(64))
    policy_version: Mapped[str] = mapped_column(String(64))
    started_at: Mapped[dt.datetime] = mapped_column(Timestamp)
    ended_at: Mapped[dt.datetime | None] = mapped_column(Timestamp)
    # Metrics with confidence intervals, written when the experiment ends (#47).
    results: Mapped[dict[str, Any] | None] = mapped_column(JSON)


TABLES: Final = tuple(Base.metadata.sorted_tables)
"""Every table, parents before children (the order to create them in)."""
