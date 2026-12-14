"""``make seed-db``: building the rows (no database needed) and writing them (MySQL).

The first half runs everywhere. The second half needs ``SHELFSENSE_TEST_DATABASE_URL``
(see conftest.py) and is skipped without it.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from sqlalchemy import Engine, func, insert, select, text

from shelfsense.db import DatabaseError
from shelfsense.db.models import Customer, Impression, Product
from shelfsense.db.seed import (
    SeedConfig,
    build_customers,
    build_products,
    check_migrated,
    load_config,
    pick_demo_customers,
    seed_database,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC_INI = REPO_ROOT / "alembic.ini"
CONFIG = SeedConfig(
    demo_customers=3,
    demo_names=("Mira", "Jonas", "Aiko"),
    price_scale=100.0,
    batch_size=7,  # small, so the sample is written in several batches
)


def _write_tiny(folder: Path) -> Path:
    """Three articles (one never sold) and three customers, as ingest writes them."""
    pl.DataFrame(
        {
            "article_id": ["0000000001", "0000000002", "0000000003"],
            "prod_name": ["Tee", "Tee 2", "Never sold"],
            "product_group_name": ["Garment Upper body"] * 3,
            "colour_group_name": ["Black", "White", "Red"],
            "garment_group_name": ["Jersey Basic", "Knitwear", "Knitwear"],
        }
    ).write_parquet(folder / "articles.parquet")
    pl.DataFrame(
        {"customer_id": ["c1", "c2", "c3"], "age": pl.Series([24, None, 70], dtype=pl.Int8)}
    ).write_parquet(folder / "customers.parquet")
    pl.DataFrame(
        {
            "t_dat": [dt.date(2020, 9, d) for d in (1, 2, 3, 5, 9)],
            "customer_id": ["c1", "c1", "c2", "c2", "c3"],
            "article_id": ["0000000001", "0000000001", "0000000002", "0000000002", "0000000001"],
            "price": [0.10, 0.20, 0.30, 0.30, 0.15],
            "quantity": pl.Series([1, 1, 5, 1, 1], dtype=pl.UInt16),
        }
    ).write_parquet(folder / "transactions.parquet")
    return folder


# ------------------------------------------------------------------ config


def test_repo_config_loads() -> None:
    config = load_config(REPO_ROOT / "configs" / "db.yaml")
    assert config.demo_customers == 8
    assert len(config.demo_names) >= config.demo_customers


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"demo_customers": -1}, "0 or more"),
        ({"demo_names": ["Only one"]}, "has 1 names"),
        ({"price_scale": 0}, "above 0"),
        ({"batch_size": 0}, "1 or more"),
        ({"surprise": 1}, "exactly the keys"),
    ],
)
def test_bad_config_is_refused(changes: dict[str, Any], message: str) -> None:
    section = dataclasses.asdict(CONFIG) | changes
    with pytest.raises(DatabaseError, match=message):
        SeedConfig.from_mapping(section)


# ------------------------------------------------------------------ rows (no database)


def test_products_take_median_price_and_first_sale_day(tmp_path: Path) -> None:
    products = build_products(_write_tiny(tmp_path), CONFIG)

    assert products.columns == [
        "id",
        "name",
        "category",
        "colour",
        "price",
        "image_url",
        "created_at",
    ]
    rows = {row["id"]: row for row in products.iter_rows(named=True)}
    # Article 1 sold at 0.10, 0.20, 0.15 -> median 0.15 -> x100 = 15.00.
    assert rows["0000000001"]["price"] == pytest.approx(15.0)
    assert rows["0000000001"]["created_at"] == dt.datetime(2020, 9, 1)
    assert rows["0000000001"]["image_url"] is None


def test_never_sold_article_gets_category_median_and_last_day(tmp_path: Path) -> None:
    products = build_products(_write_tiny(tmp_path), CONFIG)
    never_sold = products.filter(pl.col("id") == "0000000003").row(0, named=True)
    # Category medians of article prices: 0.15 and 0.30 -> 0.225 -> x100 = 22.5.
    assert never_sold["price"] == pytest.approx(22.5)
    assert never_sold["created_at"] == dt.datetime(2020, 9, 9)


def test_demo_customers_are_big_buyers_with_different_tastes(tmp_path: Path) -> None:
    demo = pick_demo_customers(_write_tiny(tmp_path), CONFIG)
    # c2 bought 6 units (Knitwear), c1 2 (Jersey Basic), c3 1 (Jersey Basic, taken ->
    # only used to fill up the third place).
    assert demo["customer_id"].to_list() == ["c2", "c1", "c3"]
    assert demo["display_name"].to_list() == [
        "Mira (loves Knitwear)",
        "Jonas (loves Jersey Basic)",
        "Aiko (loves Jersey Basic)",
    ]


def test_no_demo_customers_when_set_to_zero(tmp_path: Path) -> None:
    config = dataclasses.replace(CONFIG, demo_customers=0)
    assert pick_demo_customers(_write_tiny(tmp_path), config).height == 0


def test_customers_get_age_bucket_and_demo_flag(tmp_path: Path) -> None:
    folder = _write_tiny(tmp_path)
    demo = pick_demo_customers(folder, dataclasses.replace(CONFIG, demo_customers=1))
    customers = build_customers(folder, demo)

    assert customers.to_dicts() == [
        {
            "id": "c1",
            "display_name": None,
            "age_bucket": "16-24",
            "segment": None,
            "is_demo": False,
        },
        {
            "id": "c2",
            "display_name": "Mira (loves Knitwear)",
            "age_bucket": None,  # unknown age is stored as empty, not "unknown"
            "segment": None,
            "is_demo": True,
        },
        {"id": "c3", "display_name": None, "age_bucket": "65+", "segment": None, "is_demo": False},
    ]


def test_missing_parquet_says_run_make_data(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make data"):
        build_products(tmp_path, CONFIG)


# ------------------------------------------------------------------ MySQL


def _count(engine: Engine, model: Any, *where: Any) -> int:
    with engine.connect() as connection:
        return connection.scalar(select(func.count()).select_from(model).where(*where)) or 0


def test_seed_refuses_an_unmigrated_database(engine: Engine, sample_processed: Path) -> None:
    with pytest.raises(DatabaseError, match="make db-migrate"):
        seed_database(engine, sample_processed, CONFIG, ALEMBIC_INI)


def test_check_migrated_returns_the_head(migrated: Engine, head_revision: str) -> None:
    assert check_migrated(migrated, ALEMBIC_INI) == head_revision


def test_seed_loads_the_whole_sample(migrated: Engine, sample_processed: Path) -> None:
    summary = seed_database(migrated, sample_processed, CONFIG, ALEMBIC_INI)

    articles = pl.read_parquet(sample_processed / "articles.parquet")
    customers = pl.read_parquet(sample_processed / "customers.parquet")
    assert summary.products == articles.height == _count(migrated, Product)
    assert summary.customers == customers.height == _count(migrated, Customer)
    assert _count(migrated, Customer, Customer.is_demo) == CONFIG.demo_customers
    assert len(summary.demo_customers) == CONFIG.demo_customers
    with migrated.connect() as connection:
        prices = connection.execute(select(Product.price)).scalars().all()
    assert all(price > 0 for price in prices)


def test_seeding_twice_updates_instead_of_duplicating(
    migrated: Engine, sample_processed: Path
) -> None:
    seed_database(migrated, sample_processed, CONFIG, ALEMBIC_INI)
    # A logged impression points at a product: seeding again must not break it.
    first_product = _first(migrated, Product.id)
    with migrated.begin() as connection:
        connection.execute(
            insert(Impression),
            {
                "request_id": "00000000-0000-0000-0000-000000000001",
                "product_id": first_product,
                "rank": 1,
                "score": 0.5,
                "propensity": 1.0,
                "is_exploration": False,
                "policy_version": "v1",
                "ts": dt.datetime(2026, 12, 14),
            },
        )

    fewer_demos = dataclasses.replace(CONFIG, demo_customers=1, price_scale=200.0)
    summary = seed_database(migrated, sample_processed, fewer_demos, ALEMBIC_INI)

    assert summary.products == _count(migrated, Product)
    assert _count(migrated, Impression) == 1
    # Old demo customers are switched off; updated columns really change.
    assert _count(migrated, Customer, Customer.is_demo) == 1
    with migrated.connect() as connection:
        price = connection.scalar(select(Product.price).where(Product.id == first_product))
        demo_names = connection.execute(
            text("SELECT COUNT(*) FROM customers WHERE display_name IS NOT NULL")
        ).scalar()
    assert price is not None
    assert demo_names == 1
    expected = (
        pl.read_parquet(sample_processed / "transactions.parquet")
        .filter(pl.col("article_id") == first_product)["price"]
        .median()
    )
    assert float(price) == pytest.approx(round(float(expected) * 200.0, 2))  # type: ignore[arg-type]


def _first(engine: Engine, column: Any) -> Any:
    with engine.connect() as connection:
        return connection.scalar(select(column).order_by(column).limit(1))
