"""Shared fixtures for the data-contract tests: small tables that pass every check."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from pathlib import Path

import polars as pl
import pytest

CUST_A = "a" * 64
CUST_B = "0123456789abcdef" * 4
ART_1 = "0108775015"
ART_2 = "0108775044"

Tables = dict[str, pl.DataFrame]


def good_tables() -> Tables:
    """Three tiny tables in exactly the shape ingest writes. All checks pass."""
    articles = pl.DataFrame(
        {
            "article_id": [ART_1, ART_2],
            "product_type_name": ["Vest top", "Vest top"],
            "product_group_name": ["Garment Upper body"] * 2,
            "colour_group_name": ["Black", "White"],
            "section_name": ["Womens Everyday Basics"] * 2,
            "garment_group_name": ["Jersey Basic"] * 2,
            "prod_name": ["Strap top", "Strap top"],
        }
    ).with_columns(pl.exclude("article_id", "prod_name").cast(pl.Categorical))
    customers = pl.DataFrame(
        {
            "customer_id": [CUST_A, CUST_B],
            "age": pl.Series([None, 24], dtype=pl.Int8),
            "club_member_status": ["ACTIVE", None],
            "fashion_news_frequency": ["NONE", "Regularly"],
        }
    ).with_columns(pl.col("club_member_status", "fashion_news_frequency").cast(pl.Categorical))
    transactions = pl.DataFrame(
        {
            "t_dat": [dt.date(2018, 9, 20), dt.date(2018, 9, 20), dt.date(2020, 9, 22)],
            "customer_id": [CUST_A, CUST_A, CUST_B],
            "article_id": [ART_1, ART_2, ART_2],
            "price": pl.Series([0.0508, 0.0339, 0.0508], dtype=pl.Float32),
            "sales_channel_id": pl.Series([2, 1, 2], dtype=pl.Int8),
            "quantity": pl.Series([3, 1, 1], dtype=pl.UInt16),
        }
    )
    return {"articles": articles, "customers": customers, "transactions": transactions}


def write_tables(folder: Path, tables: Tables) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.write_parquet(folder / f"{name}.parquet")
    return folder


@pytest.fixture
def tables() -> Tables:
    return good_tables()


@pytest.fixture
def write(tmp_path: Path) -> Callable[[Tables], Path]:
    """Write tables to a fresh folder and return the folder."""
    return lambda tables: write_tables(tmp_path / "processed", tables)
