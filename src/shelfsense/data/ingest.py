"""Turn the raw H&M CSV files into typed, deduplicated Parquet files.

Every later step (schemas, split, features, training) reads the Parquet files this
module writes, never the CSVs. Parquet keeps the column types, is compressed, and
loads many times faster than CSV.

What happens to each table:

1. Read only the columns we use (see ``docs/design.md`` §3.2), with explicit types.
2. Make the types small: ``article_id`` keeps its leading zero as a 10-character
   string, text columns with few distinct values become categories, and numbers
   use the smallest type that fits (for example ``int8`` for age).
3. Remove duplicates:
   - ``articles`` and ``customers``: exact duplicate rows are dropped. If two
     different rows share the same id, ingest stops with an error.
   - ``transactions``: identical rows are a customer buying more than one of the
     same item on the same day at the same price. They are collapsed into one row
     with a ``quantity`` column, so no purchase is lost.
4. Sort by the key columns so the output is identical on every run.
5. Write to a temporary file, then rename it, so a crash never leaves half a file.

Run it with ``make ingest`` or ``python -m shelfsense.data.ingest``. From the command
line, ingest then checks the files against their data contracts
(``shelfsense.data.schemas``) and exits with an error if any check fails.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import polars as pl

from shelfsense.data.schemas import DataValidationError, validate_all

logger = logging.getLogger(__name__)

DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_OUT_DIR = Path("data/processed")

# Fixed settings so the Parquet files are byte-for-byte identical on every run.
ROW_GROUP_SIZE: Final = 1_000_000
COMPRESSION: Final = "zstd"

ARTICLE_ID_LENGTH = 10


def _article_id(col: str = "article_id") -> pl.Expr:
    """Article ids are 10-digit strings. Pad with zeros in case a leading zero was lost."""
    return pl.col(col).str.strip_chars().str.zfill(ARTICLE_ID_LENGTH)


def _clean_articles(lf: pl.LazyFrame) -> pl.LazyFrame:
    categorical = [
        "product_type_name",
        "product_group_name",
        "colour_group_name",
        "section_name",
        "garment_group_name",
    ]
    return lf.with_columns(
        _article_id(),
        *(pl.col(c).cast(pl.Categorical) for c in categorical),
    )


def _clean_customers(lf: pl.LazyFrame) -> pl.LazyFrame:
    return lf.with_columns(
        pl.col("age").cast(pl.Int8, strict=True),
        pl.col("club_member_status").cast(pl.Categorical),
        # The raw file spells "NONE" as "None" in a couple of rows. Use one spelling.
        pl.col("fashion_news_frequency").replace({"None": "NONE"}).cast(pl.Categorical),
    )


def _clean_transactions(lf: pl.LazyFrame) -> pl.LazyFrame:
    return lf.with_columns(
        pl.col("t_dat").str.to_date("%Y-%m-%d"),
        _article_id(),
        pl.col("price").cast(pl.Float32),
        pl.col("sales_channel_id").cast(pl.Int8, strict=True),
    )


def _drop_exact_duplicates(lf: pl.LazyFrame) -> pl.LazyFrame:
    return lf.unique()


def _count_quantity(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Identical rows = several units of one item in one purchase. Keep them as a count."""
    return lf.group_by(TRANSACTION_KEY).agg(pl.len().cast(pl.UInt16).alias("quantity"))


TRANSACTION_KEY = ("t_dat", "customer_id", "article_id", "price", "sales_channel_id")


@dataclass(frozen=True)
class TableSpec:
    """How to ingest one raw CSV file."""

    name: str
    csv_name: str
    # Columns to read and the type to read them as. Every other column is dropped.
    read_schema: dict[str, pl.DataType]
    # Sets types and normalises values (one row in, one row out).
    clean: Callable[[pl.LazyFrame], pl.LazyFrame]
    # Removes duplicate rows.
    dedupe: Callable[[pl.LazyFrame], pl.LazyFrame]
    # Columns that identify a row. Also the sort order of the output.
    key: tuple[str, ...]
    # If True, ingest stops when two different rows share a key.
    unique_key: bool
    # Big tables are deduplicated one calendar month of this date column at a
    # time, which keeps memory low. Only works if ``key`` starts with this column.
    month_column: str | None = None


TABLES: tuple[TableSpec, ...] = (
    TableSpec(
        name="articles",
        csv_name="articles.csv",
        read_schema={
            "article_id": pl.String(),
            "product_type_name": pl.String(),
            "product_group_name": pl.String(),
            "colour_group_name": pl.String(),
            "section_name": pl.String(),
            "garment_group_name": pl.String(),
            "prod_name": pl.String(),
        },
        clean=_clean_articles,
        dedupe=_drop_exact_duplicates,
        key=("article_id",),
        unique_key=True,
    ),
    TableSpec(
        name="customers",
        csv_name="customers.csv",
        read_schema={
            "customer_id": pl.String(),
            "age": pl.Float64(),  # Read as float: the CSV may write ages as "49.0".
            "club_member_status": pl.String(),
            "fashion_news_frequency": pl.String(),
        },
        clean=_clean_customers,
        dedupe=_drop_exact_duplicates,
        key=("customer_id",),
        unique_key=True,
    ),
    TableSpec(
        name="transactions",
        csv_name="transactions_train.csv",
        read_schema={
            "t_dat": pl.String(),
            "customer_id": pl.String(),
            "article_id": pl.String(),
            "price": pl.Float64(),
            "sales_channel_id": pl.Int64(),
        },
        clean=_clean_transactions,
        dedupe=_count_quantity,
        # After counting quantity, these five columns together are unique.
        key=TRANSACTION_KEY,
        unique_key=False,
        month_column="t_dat",
    ),
)


def peak_memory_mb() -> float:
    """Highest memory this process has used so far, in megabytes."""
    if sys.platform == "win32":
        import psutil

        return float(psutil.Process().memory_info().peak_wset) / 1024**2
    import resource  # Not available on Windows, so imported here.

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS reports bytes.
    return peak / 1024**2 if sys.platform == "darwin" else peak / 1024


@dataclass(frozen=True)
class IngestResult:
    """What happened to one table. Also logged."""

    table: str
    rows_in: int
    rows_out: int
    seconds: float
    peak_memory_mb: float
    path: Path


def _read_csv(spec: TableSpec, raw_dir: Path) -> pl.LazyFrame:
    path = raw_dir / spec.csv_name
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Download the H&M CSVs from Kaggle into {raw_dir}/ first."
        )
    header = pl.read_csv(path, n_rows=0).columns
    missing = [c for c in spec.read_schema if c not in header]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return pl.scan_csv(path, schema_overrides=spec.read_schema).select(list(spec.read_schema))


def _count_rows(lf: pl.LazyFrame) -> int:
    return int(lf.select(pl.len()).collect().item())


def _check_unique_key(spec: TableSpec, df: pl.DataFrame) -> None:
    dupes = df.select(pl.struct(list(spec.key)).is_duplicated().sum()).item()
    if dupes:
        raise ValueError(
            f"{spec.name}: {dupes} rows share a {'/'.join(spec.key)} with a different row. "
            "Fix the raw file or decide which row to keep."
        )


def _write_in_one_go(spec: TableSpec, raw: pl.LazyFrame, dest: Path) -> tuple[int, int]:
    """Small tables: load, dedupe, sort and write in memory. Returns (rows in, rows out)."""
    rows_in = _count_rows(raw)
    df = spec.dedupe(spec.clean(raw)).sort(list(spec.key)).collect(engine="streaming")
    if spec.unique_key:
        _check_unique_key(spec, df)
    df.write_parquet(dest, compression=COMPRESSION, row_group_size=ROW_GROUP_SIZE)
    return rows_in, df.height


def _write_by_month(
    spec: TableSpec, raw: pl.LazyFrame, dest: Path, work_dir: Path
) -> tuple[int, int]:
    """Big tables: dedupe and sort one month at a time, then join the months in order.

    Steps:
    1. Stream the CSV into a typed "stage" Parquet file (never fully in memory).
    2. For each month: load only that month, dedupe, sort, write a part file.
    3. Stream the part files, in month order, into the final file.

    Because ``key`` starts with the date, the joined file is fully sorted.
    """
    assert spec.month_column is not None
    month = pl.col(spec.month_column).dt.month_start()
    stage_path = work_dir / "stage.parquet"
    spec.clean(raw).sink_parquet(stage_path)
    stage = pl.scan_parquet(stage_path)
    rows_in = _count_rows(stage)

    months = stage.select(month.unique().sort()).collect().to_series().to_list()
    parts: list[Path] = []
    rows_out = 0
    for i, start in enumerate(months):
        part = spec.dedupe(stage.filter(month == start)).sort(list(spec.key)).collect()
        if spec.unique_key:
            _check_unique_key(spec, part)
        parts.append(work_dir / f"part-{i:04d}.parquet")
        part.write_parquet(parts[-1])
        rows_out += part.height
        logger.debug("%s: month %s, %d rows", spec.name, start, part.height)

    if parts:
        pl.scan_parquet(parts).sink_parquet(
            dest, compression=COMPRESSION, row_group_size=ROW_GROUP_SIZE
        )
    else:  # Empty CSV: still write a file with the right columns.
        spec.dedupe(stage).collect().write_parquet(dest, compression=COMPRESSION)
    return rows_in, rows_out


def ingest_table(spec: TableSpec, raw_dir: Path, out_dir: Path) -> IngestResult:
    """Ingest one table and write ``<out_dir>/<name>.parquet``."""
    start = time.perf_counter()
    raw = _read_csv(spec, raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{spec.name}.parquet"
    tmp_path = out_path.with_suffix(".parquet.tmp")

    # Scratch files go in a hidden folder next to the output, removed afterwards.
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=f".{spec.name}-work-") as work:
        if spec.month_column is None:
            rows_in, rows_out = _write_in_one_go(spec, raw, tmp_path)
        else:
            rows_in, rows_out = _write_by_month(spec, raw, tmp_path, Path(work))
    os.replace(tmp_path, out_path)  # Atomic: readers see the old file or the new one.

    result = IngestResult(
        table=spec.name,
        rows_in=rows_in,
        rows_out=rows_out,
        seconds=time.perf_counter() - start,
        peak_memory_mb=peak_memory_mb(),
        path=out_path,
    )
    logger.info(
        "%s: %d rows in, %d rows out, %.1f s, peak memory so far %.0f MB -> %s",
        result.table,
        result.rows_in,
        result.rows_out,
        result.seconds,
        result.peak_memory_mb,
        result.path,
    )
    return result


def ingest_all(
    raw_dir: Path = DEFAULT_RAW_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    tables: Sequence[str] | None = None,
) -> list[IngestResult]:
    """Ingest the chosen tables (all three by default)."""
    specs = [s for s in TABLES if tables is None or s.name in tables]
    unknown = set(tables or []) - {s.name for s in TABLES}
    if unknown:
        raise ValueError(f"Unknown table(s): {sorted(unknown)}")

    start = time.perf_counter()
    results = [ingest_table(spec, raw_dir, out_dir) for spec in specs]
    logger.info(
        "Done: %d table(s) in %.1f s, peak memory %.0f MB",
        len(results),
        time.perf_counter() - start,
        peak_memory_mb(),
    )
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert the raw H&M CSVs to typed Parquet.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--tables",
        nargs="+",
        choices=[s.name for s in TABLES],
        help="Only ingest these tables (default: all).",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Don't check the written files against their schemas (not recommended).",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ingest_all(args.raw_dir, args.out_dir, args.tables)
    if args.skip_validation:
        return 0
    try:
        validate_all(args.out_dir, args.tables)
    except DataValidationError as error:
        logger.error("%s", error)
        return 1
    logger.info("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
