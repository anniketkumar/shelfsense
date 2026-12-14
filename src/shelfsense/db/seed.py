"""Fill MySQL's ``products`` and ``customers`` tables from the Parquet files (``make seed-db``).

Input: ``articles.parquet``, ``customers.parquet`` and ``transactions.parquet`` from
``make data`` (the real H&M files, or the made-up sample). Nothing else is needed.

**products** (one row per article)::

    id          article_id
    name        prod_name
    category    product_group_name ("Garment Upper body", "Shoes" ...)
    colour      colour_group_name
    price       median price paid x price_scale, 2 decimals (configs/db.yaml)
    image_url   empty: H&M images may not be shown (docs/data_licences.md)
    created_at  the day the article was first sold

    Articles that were never sold get the median price of their category, and the last
    day of the data as created_at (they are the newest).

**customers** (one row per customer, so impressions can point at any real customer)::

    id          customer_id
    age_bucket  "16-24", "25-34" ... the same bands as the feature tables; empty if unknown
    segment     empty for now (the cold-start work defines segments)
    is_demo     1 for the few demo customers, 0 for everyone else
    display_name  a made-up name for demo customers only, like "Mira (loves Knitwear)"

**Demo customers**: the customers who bought the most units, skipping anyone whose
favourite garment group is already taken, so the demo shows different tastes. If there
are fewer groups than demo customers (the small sample), the next biggest buyers fill up.

Running it again is safe: rows are written with ``INSERT ... ON DUPLICATE KEY UPDATE``
("upsert"), so existing rows are updated, nothing is deleted, and impressions that point
at a product keep working. A customer who was a demo customer before and is not picked
now gets ``is_demo = 0`` again.

The database must be migrated first (``make db-migrate``); the seed checks that.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import polars as pl
import yaml
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, Table, func, select
from sqlalchemy.dialects.mysql import insert

from shelfsense.data.features import UNKNOWN_AGE, age_bucket
from shelfsense.db import DEFAULT_CONFIG, DatabaseError
from shelfsense.db.models import Customer, Product

logger = logging.getLogger(__name__)

DEFAULT_ALEMBIC_INI: Final = Path("alembic.ini")
PRICE_DECIMALS: Final = 2


# ------------------------------------------------------------------ config


@dataclass(frozen=True)
class SeedConfig:
    """The ``seed:`` section of ``configs/db.yaml``."""

    demo_customers: int
    demo_names: tuple[str, ...]
    price_scale: float
    batch_size: int

    @classmethod
    def from_mapping(cls, section: Mapping[str, Any]) -> SeedConfig:
        expected = {"demo_customers", "demo_names", "price_scale", "batch_size"}
        if set(section) != expected:
            raise DatabaseError(
                f"seed: needs exactly the keys {sorted(expected)}, got {sorted(section)}"
            )
        config = cls(
            demo_customers=int(section["demo_customers"]),
            demo_names=tuple(str(name) for name in section["demo_names"]),
            price_scale=float(section["price_scale"]),
            batch_size=int(section["batch_size"]),
        )
        if config.demo_customers < 0:
            raise DatabaseError("seed.demo_customers must be 0 or more")
        if len(config.demo_names) < config.demo_customers:
            raise DatabaseError(
                f"seed.demo_names has {len(config.demo_names)} names, "
                f"but demo_customers is {config.demo_customers}"
            )
        if config.price_scale <= 0:
            raise DatabaseError("seed.price_scale must be above 0")
        if config.batch_size < 1:
            raise DatabaseError("seed.batch_size must be 1 or more")
        return config


def load_config(path: Path = DEFAULT_CONFIG) -> SeedConfig:
    """Read the ``seed:`` section of a YAML config file."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run from the repository root.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = document.get("seed")
    if not isinstance(section, dict):
        raise DatabaseError(f"{path} has no 'seed:' section")
    return SeedConfig.from_mapping(section)


# ------------------------------------------------------------------ build the rows


def _read(processed_dir: Path, name: str) -> pl.LazyFrame:
    path = processed_dir / f"{name}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `make data` first.")
    return pl.scan_parquet(path)


def build_products(processed_dir: Path, config: SeedConfig) -> pl.DataFrame:
    """One row per article, in the shape of the ``products`` table, sorted by id."""
    articles = _read(processed_dir, "articles")
    transactions = _read(processed_dir, "transactions")

    sales = transactions.group_by("article_id").agg(
        pl.col("price").median().alias("median_price"),
        pl.col("t_dat").min().alias("first_sold"),
    )
    last_day = transactions.select(pl.col("t_dat").max()).collect().item()
    if last_day is None:
        raise DatabaseError("transactions.parquet is empty")

    products = (
        articles.select(
            pl.col("article_id").alias("id"),
            pl.col("prod_name").alias("name"),
            pl.col("product_group_name").cast(pl.String).alias("category"),
            pl.col("colour_group_name").cast(pl.String).alias("colour"),
        )
        .join(sales, left_on="id", right_on="article_id", how="left")
        .with_columns(
            # Never sold: the median of the category's article prices, else of all of them.
            pl.col("median_price")
            .fill_null(pl.col("median_price").median().over("category"))
            .fill_null(pl.col("median_price").median())
            .alias("median_price"),
        )
        .collect()
    )
    if products.height and products["median_price"].null_count():
        raise DatabaseError("No article has a sale, so no price can be set")

    return products.select(
        "id",
        "name",
        "category",
        "colour",
        (pl.col("median_price") * config.price_scale).round(PRICE_DECIMALS).alias("price"),
        pl.lit(None, dtype=pl.String).alias("image_url"),
        pl.col("first_sold").fill_null(last_day).cast(pl.Datetime("us")).alias("created_at"),
    ).sort("id")


def pick_demo_customers(processed_dir: Path, config: SeedConfig) -> pl.DataFrame:
    """The demo customers: ``customer_id``, ``favourite_group`` and ``display_name``.

    Biggest buyers first (ties by id); a customer whose favourite garment group is
    already taken is skipped. The favourite group is the one they bought most units of.
    If there are fewer groups than demo customers, the rest are the next biggest buyers.
    Fewer customers than ``demo_customers`` means everyone is a demo customer.
    """
    if config.demo_customers == 0:
        return pl.DataFrame(
            schema={
                "customer_id": pl.String,
                "favourite_group": pl.String,
                "display_name": pl.String,
            }
        )
    transactions = _read(processed_dir, "transactions")
    articles = _read(processed_dir, "articles").select(
        "article_id", pl.col("garment_group_name").cast(pl.String).alias("group")
    )
    # Only the biggest buyers can be picked, so the favourite group is computed for them
    # alone instead of for all 1.4 million customers.
    shortlist_size = max(config.demo_customers * 50, 500)
    shortlist = (
        transactions.group_by("customer_id")
        .agg(pl.col("quantity").sum().alias("units"))
        .sort(["units", "customer_id"], descending=[True, False])
        .head(shortlist_size)
    )
    favourites = (
        transactions.join(shortlist.select("customer_id"), on="customer_id", how="semi")
        .join(articles, on="article_id", how="left")
        .group_by("customer_id", "group")
        .agg(pl.col("quantity").sum().alias("group_units"))
        .sort(["group_units", "group"], descending=[True, False])
        .group_by("customer_id", maintain_order=True)
        .first()
        .select("customer_id", pl.col("group").alias("favourite_group"))
    )
    candidates = (
        shortlist.join(favourites, on="customer_id", how="left")
        .sort(["units", "customer_id"], descending=[True, False])
        .collect()
    )

    rows = list(candidates.select("customer_id", "favourite_group").iter_rows())
    picked: list[tuple[str, str]] = []
    taken: set[str] = set()
    for customer_id, group in rows:
        if group not in taken and len(picked) < config.demo_customers:
            picked.append((customer_id, group))
            taken.add(group)
    # Fewer favourite groups than demo customers (small data): fill up with the next
    # biggest buyers, even if their favourite group repeats.
    chosen = {customer_id for customer_id, _ in picked}
    for customer_id, group in rows:
        if len(picked) == config.demo_customers:
            break
        if customer_id not in chosen:
            picked.append((customer_id, group))
            chosen.add(customer_id)
    return pl.DataFrame(
        {
            "customer_id": [customer_id for customer_id, _ in picked],
            "favourite_group": [group for _, group in picked],
            "display_name": [
                f"{name} (loves {group})"[:64]
                for name, (_, group) in zip(config.demo_names, picked, strict=False)
            ],
        },
        schema={"customer_id": pl.String, "favourite_group": pl.String, "display_name": pl.String},
    )


def build_customers(processed_dir: Path, demo: pl.DataFrame) -> pl.DataFrame:
    """One row per customer, in the shape of the ``customers`` table, sorted by id."""
    customers = _read(processed_dir, "customers").select("customer_id", "age")
    return (
        customers.join(
            demo.lazy().select("customer_id", "display_name"), on="customer_id", how="left"
        )
        .select(
            pl.col("customer_id").alias("id"),
            "display_name",
            age_bucket().cast(pl.String).replace(UNKNOWN_AGE, None).alias("age_bucket"),
            pl.lit(None, dtype=pl.String).alias("segment"),
            pl.col("display_name").is_not_null().alias("is_demo"),
        )
        .sort("id")
        .collect()
    )


# ------------------------------------------------------------------ write


def check_migrated(engine: Engine, alembic_ini: Path = DEFAULT_ALEMBIC_INI) -> str:
    """Return the database's migration revision; fail unless it is the newest one."""
    if not alembic_ini.is_file():
        raise FileNotFoundError(f"{alembic_ini} not found. Run from the repository root.")
    head = ScriptDirectory.from_config(Config(str(alembic_ini))).get_current_head()
    with engine.connect() as connection:
        current = MigrationContext.configure(connection).get_current_revision()
    if current is None or current != head:
        raise DatabaseError(
            f"The database is at migration {current or 'none'}, not the newest ({head}). "
            "Run `make db-migrate` first."
        )
    return current


def _batches(frame: pl.DataFrame, size: int) -> Iterator[list[dict[str, Any]]]:
    for batch in frame.iter_slices(size):
        yield batch.to_dicts()


def upsert(engine: Engine, table: Table, frame: pl.DataFrame, batch_size: int) -> None:
    """Insert ``frame``'s rows into ``table``; rows whose id exists are updated instead.

    All batches run in one transaction: either every row is written, or (on an error)
    none is.
    """
    columns: Sequence[str] = [c for c in frame.columns if c != "id"]
    statement = insert(table)
    statement = statement.on_duplicate_key_update(
        {column: statement.inserted[column] for column in columns}
    )
    with engine.begin() as connection:
        for rows in _batches(frame, batch_size):
            connection.execute(statement, rows)


@dataclass(frozen=True)
class SeedSummary:
    """What ``seed_database`` wrote, for the log and for tests."""

    products: int
    customers: int
    demo_customers: tuple[str, ...]  # display names
    seconds: float


def seed_database(
    engine: Engine,
    processed_dir: Path,
    config: SeedConfig,
    alembic_ini: Path = DEFAULT_ALEMBIC_INI,
) -> SeedSummary:
    """Fill ``products`` and ``customers`` from ``processed_dir`` (see the module docs)."""
    start = time.perf_counter()
    check_migrated(engine, alembic_ini)

    products = build_products(processed_dir, config)
    demo = pick_demo_customers(processed_dir, config)
    customers = build_customers(processed_dir, demo)
    logger.info("Writing %d products and %d customers ...", products.height, customers.height)

    upsert(engine, Product.__table__, products, config.batch_size)  # type: ignore[arg-type]
    upsert(engine, Customer.__table__, customers, config.batch_size)  # type: ignore[arg-type]

    with engine.connect() as connection:
        n_products = connection.scalar(select(func.count()).select_from(Product)) or 0
        n_customers = connection.scalar(select(func.count()).select_from(Customer)) or 0
    summary = SeedSummary(
        products=n_products,
        customers=n_customers,
        demo_customers=tuple(demo["display_name"].to_list()),
        seconds=time.perf_counter() - start,
    )
    logger.info(
        "Seeded in %.1f s: %d products, %d customers in the database.",
        summary.seconds,
        summary.products,
        summary.customers,
    )
    for name in summary.demo_customers:
        logger.info("  demo customer: %s", name)
    return summary
