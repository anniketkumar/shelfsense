"""Index products by (category, created_at) instead of category alone.

``GET /v1/products?category=...`` lists a category newest first. With an index on
``category`` alone, MySQL finds the category's rows but then has to sort them all by
date before it can return page 1. With ``(category, created_at)`` the rows are already
stored in that order, so MySQL reads just one page. The new index also answers
"this category" on its own, so the old one-column index is dropped.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-18
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index(op.f("ix_products_category_created_at"), "products", ["category", "created_at"])
    op.drop_index(op.f("ix_products_category"), table_name="products")


def downgrade() -> None:
    op.create_index(op.f("ix_products_category"), "products", ["category"])
    op.drop_index(op.f("ix_products_category_created_at"), table_name="products")
