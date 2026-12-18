"""Index impressions by time, holding every column the admin KPIs read.

``GET /v1/admin/kpis`` counts the impressions of a time window ("the last 24 hours")
by policy, with their exploration picks, distinct products and clicks. The only index
that had ``ts`` was ``(policy_version, ts)``, which can't find a time window on its own,
so MySQL read every impression, even for a one-hour window (about 21 s on 3 million
made-up rows).

This index starts with ``ts`` and also holds ``policy_version``, ``is_exploration``,
``product_id`` and ``request_id``: every column those queries need. MySQL then reads
only the window's slice of the index and never touches the table (a "covering" index).
The name is given by hand, because the automatic one would be longer than MySQL's
64-character limit.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-18
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index(
        "ix_impressions_ts_covering",
        "impressions",
        ["ts", "policy_version", "is_exploration", "product_id", "request_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_impressions_ts_covering", table_name="impressions")
