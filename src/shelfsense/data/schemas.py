"""Data contracts for the Parquet files that ingest writes, checked with pandera.

A data contract is a written promise about a table: which columns exist, their
types, and which values are allowed (see ``docs/design.md`` §3.2). This module
turns that promise into code. If a file breaks the promise, validation stops
with an error that lists every problem, so a bad file can never silently reach
the split, features or training steps.

There are two kinds of checks:

1. **One table at a time** (pandera schemas below): column names and types,
   nulls, allowed values, ranges, id formats and unique keys.
2. **Between tables** (``check_foreign_keys``): every ``customer_id`` and
   ``article_id`` in ``transactions`` must exist in ``customers`` and
   ``articles``. pandera only looks at one table, so this is plain polars.

The bounds come from the real H&M files (measured on the full data in #10) and
are kept a little loose where noted, so the synthetic public data (design §3.1)
can pass the same schemas.

Run it with ``make validate`` or ``python -m shelfsense.data.schemas``.
``make ingest`` also runs it at the end.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandera.polars as pa
import polars as pl
from pandera.errors import SchemaError, SchemaErrors

logger = logging.getLogger(__name__)

DEFAULT_PROCESSED_DIR = Path("data/processed")

# ------------------------------------------------------------------ allowed values

# 10 digits, leading zero kept (ingest pads it back if a CSV tool dropped it).
ARTICLE_ID_PATTERN: Final = r"^\d{10}$"
# H&M customer ids are 64-character lowercase hex hashes.
CUSTOMER_ID_PATTERN: Final = r"^[0-9a-f]{64}$"

# Real data: 16 to 99. 100 leaves room for the synthetic generator.
AGE_MIN: Final = 16
AGE_MAX: Final = 100

CLUB_MEMBER_STATUSES: Final = ("ACTIVE", "PRE-CREATE", "LEFT CLUB")
# Real data also has 2 rows spelled "None"; ingest turns them into "NONE".
FASHION_NEWS_FREQUENCIES: Final = ("NONE", "Regularly", "Monthly")

# First and last day in the H&M transactions file.
FIRST_DAY: Final = dt.date(2018, 9, 20)
LAST_DAY: Final = dt.date(2020, 9, 22)

# Prices are scaled by H&M (real data: 0.0000169 to 0.5915), not real money.
# Anything above 1 suggests unscaled prices got mixed in. The bound is our choice.
PRICE_MAX: Final = 1.0

SALES_CHANNELS: Final = (1, 2)

# Columns that together identify one transaction row (ingest made them unique).
TRANSACTION_KEY: Final = ("t_dat", "customer_id", "article_id", "price", "sales_channel_id")

# How many example bad values to show per failed check.
MAX_EXAMPLES: Final = 5

# ------------------------------------------------------------------ schemas


def _category(*checks: pa.Check, nullable: bool = False) -> pa.Column:
    return pa.Column(pl.Categorical, checks=list(checks), nullable=nullable)


ARTICLES_SCHEMA: Final = pa.DataFrameSchema(
    name="articles",
    columns={
        "article_id": pa.Column(pl.String, pa.Check.str_matches(ARTICLE_ID_PATTERN), unique=True),
        "product_type_name": _category(),
        "product_group_name": _category(),
        "colour_group_name": _category(),
        "section_name": _category(),
        "garment_group_name": _category(),
        "prod_name": pa.Column(pl.String),
    },
    strict=True,  # No extra columns allowed.
    ordered=True,  # Columns in exactly this order.
)

CUSTOMERS_SCHEMA: Final = pa.DataFrameSchema(
    name="customers",
    columns={
        "customer_id": pa.Column(pl.String, pa.Check.str_matches(CUSTOMER_ID_PATTERN), unique=True),
        "age": pa.Column(pl.Int8, pa.Check.in_range(AGE_MIN, AGE_MAX), nullable=True),
        "club_member_status": _category(pa.Check.isin(CLUB_MEMBER_STATUSES), nullable=True),
        "fashion_news_frequency": _category(pa.Check.isin(FASHION_NEWS_FREQUENCIES), nullable=True),
    },
    strict=True,
    ordered=True,
)

TRANSACTIONS_SCHEMA: Final = pa.DataFrameSchema(
    name="transactions",
    columns={
        "t_dat": pa.Column(pl.Date, pa.Check.in_range(FIRST_DAY, LAST_DAY)),
        "customer_id": pa.Column(pl.String, pa.Check.str_matches(CUSTOMER_ID_PATTERN)),
        "article_id": pa.Column(pl.String, pa.Check.str_matches(ARTICLE_ID_PATTERN)),
        # include_min=False means "greater than 0", not "0 or more".
        "price": pa.Column(pl.Float32, pa.Check.in_range(0.0, PRICE_MAX, include_min=False)),
        "sales_channel_id": pa.Column(pl.Int8, pa.Check.isin(SALES_CHANNELS)),
        "quantity": pa.Column(pl.UInt16, pa.Check.ge(1)),
    },
    unique=list(TRANSACTION_KEY),
    strict=True,
    ordered=True,
)

SCHEMAS: Final[dict[str, pa.DataFrameSchema]] = {
    "articles": ARTICLES_SCHEMA,
    "customers": CUSTOMERS_SCHEMA,
    "transactions": TRANSACTIONS_SCHEMA,
}

# ------------------------------------------------------------------ results


@dataclass(frozen=True)
class Problem:
    """One failed check, e.g. 3 rows of ``customers.age`` outside 16-100."""

    table: str
    column: str  # "-" when the check is about whole rows (e.g. duplicate keys).
    check: str
    rows: int
    examples: tuple[str, ...]

    def __str__(self) -> str:
        shown = ", ".join(self.examples)
        return (
            f"{self.table}.{self.column}: {self.check} failed for {self.rows} row(s), e.g. {shown}"
        )


class DataValidationError(ValueError):
    """Raised when a table breaks its data contract. ``problems`` lists every failure."""

    def __init__(self, problems: Sequence[Problem]) -> None:
        self.problems = tuple(problems)
        lines = "\n".join(f"  - {p}" for p in self.problems)
        super().__init__(f"Data validation failed with {len(self.problems)} problem(s):\n{lines}")


# ------------------------------------------------------------------ checking


def _problems_from(table: str, error: SchemaErrors | SchemaError) -> list[Problem]:
    """Turn pandera's long failure table into one short line per failed check."""
    cases = error.failure_cases
    if not isinstance(cases, pl.DataFrame) or cases.is_empty():
        return [Problem(table, "-", str(error).splitlines()[0], 0, ())]
    cases = cases.with_columns(
        pl.col("column").fill_null("-"),
        pl.col("failure_case").cast(pl.String).fill_null("null"),
    )
    problems = []
    for (column, check), group in cases.group_by("column", "check", maintain_order=True):
        examples = group["failure_case"].unique(maintain_order=True).head(MAX_EXAMPLES)
        problems.append(Problem(table, str(column), str(check), group.height, tuple(examples)))
    return problems


def check_table(name: str, df: pl.DataFrame) -> list[Problem]:
    """Check one table against its schema. Returns problems (empty list = all good)."""
    try:
        # lazy=True: collect every failure instead of stopping at the first one.
        SCHEMAS[name].validate(df, lazy=True)
    except (SchemaErrors, SchemaError) as error:
        return _problems_from(name, error)
    return []


def _check_transactions_by_month(path: Path) -> list[Problem]:
    """Check transactions one calendar month at a time to keep memory low.

    The unique key starts with ``t_dat``, so two rows with the same key are always
    in the same month: checking each month for duplicates covers the whole file.
    """
    lf = pl.scan_parquet(path)
    # First check columns and types on zero rows: the month split below needs a date column.
    found = check_table("transactions", lf.head(0).collect())
    if found:
        return found

    month = pl.col("t_dat").dt.month_start()
    months = lf.select(month.unique().drop_nulls().sort()).collect().to_series().to_list()
    for start in months:
        found += check_table("transactions", lf.filter(month == start).collect())
    # Rows with no date belong to no month, so check them on their own.
    found += check_table("transactions", lf.filter(pl.col("t_dat").is_null()).collect())
    return _merge(found)


def _merge(problems: list[Problem]) -> list[Problem]:
    """Add up the same check failing in several months into one problem."""
    merged: dict[tuple[str, str, str], Problem] = {}
    for p in problems:
        key = (p.table, p.column, p.check)
        if key in merged:
            old = merged[key]
            examples = tuple(dict.fromkeys(old.examples + p.examples))[:MAX_EXAMPLES]
            merged[key] = Problem(p.table, p.column, p.check, old.rows + p.rows, examples)
        else:
            merged[key] = p
    return list(merged.values())


def check_foreign_keys(processed_dir: Path) -> list[Problem]:
    """Every transaction must point at a known customer and a known article."""
    transactions = pl.scan_parquet(processed_dir / "transactions.parquet")
    problems = []
    for table, column in (("customers", "customer_id"), ("articles", "article_id")):
        known = pl.scan_parquet(processed_dir / f"{table}.parquet").select(column)
        orphans = transactions.select(column).join(known, on=column, how="anti")
        counted = orphans.group_by(column).len().collect(engine="streaming")
        if counted.height:
            problems.append(
                Problem(
                    table="transactions",
                    column=column,
                    check=f"exists in {table}",
                    rows=int(counted["len"].sum()),
                    examples=tuple(counted.sort(column)[column].head(MAX_EXAMPLES)),
                )
            )
    return problems


def validate_all(
    processed_dir: Path = DEFAULT_PROCESSED_DIR, tables: Sequence[str] | None = None
) -> None:
    """Check the chosen Parquet files (all three by default). Raises on any problem.

    Every table is checked before raising, so one run shows every problem.
    The between-table checks need all three files, so they only run when all three
    tables are chosen and each one passed its own checks.
    """
    names = list(SCHEMAS) if tables is None else list(tables)
    unknown = set(names) - set(SCHEMAS)
    if unknown:
        raise ValueError(f"Unknown table(s): {sorted(unknown)}")

    problems: list[Problem] = []
    for name in names:
        path = processed_dir / f"{name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Run `make ingest` first.")
        if name == "transactions":
            found = _check_transactions_by_month(path)
        else:
            found = check_table(name, pl.read_parquet(path))
        logger.info("%s: %s", name, "OK" if not found else f"{len(found)} problem(s)")
        problems += found

    if set(SCHEMAS) <= set(names) and not problems:
        found = check_foreign_keys(processed_dir)
        logger.info("foreign keys: %s", "OK" if not found else f"{len(found)} problem(s)")
        problems += found

    if problems:
        raise DataValidationError(problems)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the Parquet files against their schemas.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument(
        "--tables", nargs="+", choices=list(SCHEMAS), help="Only check these (default: all)."
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        validate_all(args.processed_dir, args.tables)
    except DataValidationError as error:
        logger.error("%s", error)
        return 1
    logger.info("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
