"""Create the online tables: products, customers, sessions, impressions, events, experiments.

The schema is the one in docs/design.md section 3.3. ``tests/db/test_migrations.py``
checks that it matches ``shelfsense/db/models.py`` exactly.

Revision ID: 0001
Revises:
Create Date: 2026-12-14
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import mysql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# UTC times with microseconds (see Timestamp in shelfsense/db/models.py).
TIMESTAMP = sa.DateTime().with_variant(mysql.DATETIME(fsp=6), "mysql")


# Every constraint and index name is wrapped in op.f() ("final"): use it exactly as
# written, instead of running it through the naming convention a second time.


def upgrade() -> None:
    # Tables that others point to come first: products and customers.
    op.create_table(
        "products",
        sa.Column("id", sa.String(32), nullable=False),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("category", sa.String(64), nullable=False),
        sa.Column("colour", sa.String(64), nullable=False),
        sa.Column("price", sa.Numeric(10, 2), nullable=False),
        sa.Column("image_url", sa.String(500), nullable=True),
        sa.Column("created_at", TIMESTAMP, nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_products")),
        sa.CheckConstraint("price >= 0", name=op.f("ck_products_price_not_negative")),
    )
    op.create_index(op.f("ix_products_category"), "products", ["category"])
    op.create_index(op.f("ix_products_created_at"), "products", ["created_at"])
    op.create_index(
        op.f("ix_products_name_fulltext"), "products", ["name"], mysql_prefix="FULLTEXT"
    )

    op.create_table(
        "customers",
        sa.Column("id", sa.String(64), nullable=False),
        sa.Column("display_name", sa.String(64), nullable=True),
        sa.Column("age_bucket", sa.String(16), nullable=True),
        sa.Column("segment", sa.String(32), nullable=True),
        sa.Column("is_demo", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_customers")),
    )
    op.create_index(op.f("ix_customers_is_demo"), "customers", ["is_demo"])

    op.create_table(
        "sessions",
        sa.Column("id", sa.String(36), nullable=False),
        sa.Column("customer_id", sa.String(64), nullable=True),
        sa.Column("started_at", TIMESTAMP, nullable=False),
        sa.Column("device", sa.String(16), nullable=True),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_sessions")),
        sa.ForeignKeyConstraint(
            ["customer_id"], ["customers.id"], name=op.f("fk_sessions_customer_id_customers")
        ),
    )
    op.create_index(
        op.f("ix_sessions_customer_id_started_at"), "sessions", ["customer_id", "started_at"]
    )

    op.create_table(
        "impressions",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("request_id", sa.String(36), nullable=False),
        sa.Column("session_id", sa.String(36), nullable=True),
        sa.Column("customer_id", sa.String(64), nullable=True),
        sa.Column("product_id", sa.String(32), nullable=False),
        sa.Column("rank", sa.SmallInteger(), nullable=False),
        sa.Column("score", sa.Double(), nullable=False),
        sa.Column("propensity", sa.Double(), nullable=False),
        sa.Column("is_exploration", sa.Boolean(), nullable=False),
        sa.Column("policy_version", sa.String(64), nullable=False),
        sa.Column("ts", TIMESTAMP, nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_impressions")),
        sa.UniqueConstraint("request_id", "rank", name=op.f("uq_impressions_request_id_rank")),
        sa.ForeignKeyConstraint(
            ["session_id"], ["sessions.id"], name=op.f("fk_impressions_session_id_sessions")
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"], ["customers.id"], name=op.f("fk_impressions_customer_id_customers")
        ),
        sa.ForeignKeyConstraint(
            ["product_id"], ["products.id"], name=op.f("fk_impressions_product_id_products")
        ),
        # `rank` needs backticks: it is a reserved word in MySQL 8.
        sa.CheckConstraint("`rank` >= 1", name=op.f("ck_impressions_rank_from_one")),
        sa.CheckConstraint(
            "propensity > 0 AND propensity <= 1", name=op.f("ck_impressions_propensity_in_range")
        ),
    )
    op.create_index(
        op.f("ix_impressions_policy_version_ts"), "impressions", ["policy_version", "ts"]
    )

    op.create_table(
        "events",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("request_id", sa.String(36), nullable=False),
        sa.Column("product_id", sa.String(32), nullable=False),
        sa.Column("type", sa.Enum("click", "add_to_cart", name="event_type"), nullable=False),
        sa.Column("ts", TIMESTAMP, nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_events")),
        sa.ForeignKeyConstraint(
            ["product_id"], ["products.id"], name=op.f("fk_events_product_id_products")
        ),
    )
    op.create_index(op.f("ix_events_request_id"), "events", ["request_id"])
    op.create_index(op.f("ix_events_type_ts"), "events", ["type", "ts"])

    op.create_table(
        "experiments",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("name", sa.String(100), nullable=False),
        sa.Column("arm", sa.String(64), nullable=False),
        sa.Column("policy_version", sa.String(64), nullable=False),
        sa.Column("started_at", TIMESTAMP, nullable=False),
        sa.Column("ended_at", TIMESTAMP, nullable=True),
        sa.Column("results", sa.JSON(), nullable=True),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_experiments")),
    )


def downgrade() -> None:
    # Children before parents, so no foreign key points at a dropped table.
    # Dropping a table also drops its indexes.
    for table in ("experiments", "events", "impressions", "sessions", "customers", "products"):
        op.drop_table(table)
