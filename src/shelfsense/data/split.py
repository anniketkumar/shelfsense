"""Split the transactions into train, validation and test sets **by time**.

Why by time? A recommender is always asked to predict the *future* from the *past*.
A random split would put some September purchases in train and some August ones in
test, so the model would "predict" August while already knowing September. Offline
scores then look better than they will ever be in real use (see ADR-006).

How the weeks are cut (default ``configs/data.yaml``, real H&M dates)::

    |---------------- train ----------------|--- val ---|--- test ---|
    2018-09-20                    2020-09-08  09-09..09-15  09-16..09-22

1. Find the last day: ``end_date`` from the config, or the last day in the data.
2. Count whole weeks backwards from that day: first ``test_weeks``, then
   ``val_weeks``. Everything earlier is train (or only the last ``train_weeks``
   weeks of it, if set).
3. Write ``train.parquet``, ``val.parquet`` and ``test.parquet`` plus
   ``split.json`` (the boundary dates and row counts) to ``<processed>/split/``.
4. Read the files back and check that no row is on the wrong side of a boundary
   (``check_no_leakage``). If one is, the run fails.

Run it with ``make split`` or ``shelfsense split`` (see ``shelfsense/cli.py``).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

import polars as pl
import yaml

from shelfsense.data.ingest import peak_memory_mb

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Final = Path("configs/data.yaml")
DEFAULT_PROCESSED_DIR: Final = Path("data/processed")
SPLIT_FOLDER: Final = "split"
SPLIT_NAMES: Final = ("train", "val", "test")
DATE_COLUMN: Final = "t_dat"

# Same Parquet settings as ingest, so files are identical on every run.
ROW_GROUP_SIZE: Final = 1_000_000
COMPRESSION: Final = "zstd"


class SplitError(ValueError):
    """The config is invalid or a split file breaks the time order."""


# ------------------------------------------------------------------ config


@dataclass(frozen=True)
class SplitConfig:
    """The ``split:`` section of ``configs/data.yaml``."""

    days_per_week: int = 7
    val_weeks: int = 1
    test_weeks: int = 1
    end_date: dt.date | None = None
    train_weeks: int | None = None

    def __post_init__(self) -> None:
        for name in ("days_per_week", "val_weeks", "test_weeks"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise SplitError(
                    f"split.{name} must be a whole number of at least 1, got {value!r}"
                )
        if self.train_weeks is not None and (
            not isinstance(self.train_weeks, int)
            or isinstance(self.train_weeks, bool)
            or self.train_weeks < 1
        ):
            raise SplitError(
                f"split.train_weeks must be null or a whole number of at least 1, "
                f"got {self.train_weeks!r}"
            )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> SplitConfig:
        known = {"days_per_week", "val_weeks", "test_weeks", "end_date", "train_weeks"}
        unknown = set(raw) - known
        if unknown:
            # Catches typos such as "test_week", which would otherwise be ignored.
            raise SplitError(f"Unknown key(s) in split config: {sorted(unknown)}")
        values = dict(raw)
        end = values.get("end_date")
        if isinstance(end, str):
            try:
                values["end_date"] = dt.date.fromisoformat(end)
            except ValueError as error:
                raise SplitError(f"split.end_date must be YYYY-MM-DD, got {end!r}") from error
        elif end is not None and not isinstance(end, dt.date):
            raise SplitError(f"split.end_date must be YYYY-MM-DD or null, got {end!r}")
        return cls(**values)


def load_config(path: Path = DEFAULT_CONFIG) -> SplitConfig:
    """Read the ``split:`` section of a YAML config file."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run from the repository root.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = document.get("split")
    if not isinstance(section, dict):
        raise SplitError(f"{path} has no 'split:' section")
    return SplitConfig.from_mapping(section)


# ------------------------------------------------------------------ boundaries


@dataclass(frozen=True)
class SplitBoundaries:
    """First and last day (both included) of each split."""

    train_start: dt.date | None  # None = from the first day in the data
    train_end: dt.date
    val_start: dt.date
    val_end: dt.date
    test_start: dt.date
    test_end: dt.date

    def window(self, name: str) -> tuple[dt.date | None, dt.date]:
        windows = {
            "train": (self.train_start, self.train_end),
            "val": (self.val_start, self.val_end),
            "test": (self.test_start, self.test_end),
        }
        return windows[name]


def compute_boundaries(config: SplitConfig, last_day_in_data: dt.date) -> SplitBoundaries:
    """Count whole weeks backwards from the end date. Pure date maths, no data needed."""
    week = dt.timedelta(days=config.days_per_week)
    one_day = dt.timedelta(days=1)
    test_end = config.end_date or last_day_in_data
    test_start = test_end - config.test_weeks * week + one_day
    val_end = test_start - one_day
    val_start = val_end - config.val_weeks * week + one_day
    train_end = val_start - one_day
    train_start = (
        None if config.train_weeks is None else train_end - config.train_weeks * week + one_day
    )
    return SplitBoundaries(train_start, train_end, val_start, val_end, test_start, test_end)


def read_boundaries(split_dir: Path) -> SplitBoundaries:
    """The split dates saved by ``make split`` in ``split.json``."""
    path = split_dir / "split.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `make data` (or `make split`) first.")
    raw = json.loads(path.read_text(encoding="utf-8"))["boundaries"]

    def day(key: str) -> dt.date:
        return dt.date.fromisoformat(raw[key])

    start = raw["train_start"]
    return SplitBoundaries(
        train_start=None if start is None else dt.date.fromisoformat(start),
        train_end=day("train_end"),
        val_start=day("val_start"),
        val_end=day("val_end"),
        test_start=day("test_start"),
        test_end=day("test_end"),
    )


def _in_window(start: dt.date | None, end: dt.date) -> pl.Expr:
    day = pl.col(DATE_COLUMN)
    return day <= end if start is None else day.is_between(start, end, closed="both")


# ------------------------------------------------------------------ leakage check


def check_no_leakage(split_dir: Path, boundaries: SplitBoundaries) -> None:
    """Fail if any row in a split file falls outside that split's dates.

    This is the guarantee the rest of the project relies on: every train row is
    before the validation week, and every validation row is before the test week.
    """
    problems = []
    for name in SPLIT_NAMES:
        start, end = boundaries.window(name)
        first, last, rows = (
            pl.scan_parquet(split_dir / f"{name}.parquet")
            .select(
                pl.col(DATE_COLUMN).min().alias("first"),
                pl.col(DATE_COLUMN).max().alias("last"),
                pl.len().alias("rows"),
            )
            .collect()
            .row(0)
        )
        if rows == 0:
            problems.append(f"{name} is empty")
            continue
        if start is not None and first < start:
            problems.append(f"{name} has a row on {first}, before its start {start}")
        if last > end:
            problems.append(f"{name} has a row on {last}, after its end {end}")
    if problems:
        raise SplitError("Time split is broken: " + "; ".join(problems))


# ------------------------------------------------------------------ main step


@dataclass(frozen=True)
class SplitSummary:
    """What the split produced. Saved as ``split.json`` and logged."""

    boundaries: SplitBoundaries
    rows: dict[str, int]
    customers: dict[str, int]
    # Test customers who also bought something in train. Only these can be
    # personalised; the rest are "cold" and get the popularity fallback.
    test_customers_seen_in_train: int
    # Articles sold in test that never sold in train (cold items).
    test_articles_not_in_train: int
    rows_before_train_start: int
    config: SplitConfig

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str) + "\n"


def _write(lf: pl.LazyFrame, dest: Path) -> None:
    tmp = dest.with_suffix(".parquet.tmp")
    lf.sink_parquet(tmp, compression=COMPRESSION, row_group_size=ROW_GROUP_SIZE)
    os.replace(tmp, dest)  # Atomic: a crash never leaves half a file.


def _distinct(path: Path, column: str) -> pl.LazyFrame:
    return pl.scan_parquet(path).select(pl.col(column).unique())


def split_transactions(
    processed_dir: Path = DEFAULT_PROCESSED_DIR, config: SplitConfig | None = None
) -> SplitSummary:
    """Write the three split files and ``split.json`` to ``<processed_dir>/split/``."""
    config = config or SplitConfig()
    source = processed_dir / "transactions.parquet"
    if not source.is_file():
        raise FileNotFoundError(f"{source} not found. Run `make ingest` first.")
    transactions = pl.scan_parquet(source)
    first_day, last_day = (
        transactions.select(
            pl.col(DATE_COLUMN).min().alias("first"), pl.col(DATE_COLUMN).max().alias("last")
        )
        .collect()
        .row(0)
    )
    if first_day is None:
        raise SplitError(f"{source} has no rows")
    if config.end_date is not None and config.end_date > last_day:
        raise SplitError(
            f"split.end_date {config.end_date} is after the last day in the data ({last_day})"
        )
    boundaries = compute_boundaries(config, last_day)
    if boundaries.train_end < first_day:
        raise SplitError(
            f"No days left for train: val starts {boundaries.val_start}, "
            f"but the data starts {first_day}. Use fewer val/test weeks."
        )

    out_dir = processed_dir / SPLIT_FOLDER
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: out_dir / f"{name}.parquet" for name in SPLIT_NAMES}
    for name in SPLIT_NAMES:
        # The source is sorted by date, and filter keeps that order.
        _write(transactions.filter(_in_window(*boundaries.window(name))), paths[name])

    check_no_leakage(out_dir, boundaries)

    def count(path: Path, column: str | None = None) -> int:
        lf = pl.scan_parquet(path)
        query = lf.select(pl.len()) if column is None else lf.select(pl.col(column).n_unique())
        return int(query.collect().item())

    rows = {name: count(paths[name]) for name in SPLIT_NAMES}
    summary = SplitSummary(
        boundaries=boundaries,
        rows=rows,
        customers={name: count(paths[name], "customer_id") for name in SPLIT_NAMES},
        test_customers_seen_in_train=_distinct(paths["test"], "customer_id")
        .join(_distinct(paths["train"], "customer_id"), on="customer_id", how="semi")
        .select(pl.len())
        .collect()
        .item(),
        test_articles_not_in_train=_distinct(paths["test"], "article_id")
        .join(_distinct(paths["train"], "article_id"), on="article_id", how="anti")
        .select(pl.len())
        .collect()
        .item(),
        rows_before_train_start=count(source) - sum(rows.values()),
        config=config,
    )
    tmp = out_dir / "split.json.tmp"
    tmp.write_text(summary.to_json(), encoding="utf-8")
    os.replace(tmp, out_dir / "split.json")
    return summary


def log_summary(summary: SplitSummary, seconds: float) -> None:
    """Write the split's dates and counts to the log (used by the command line)."""
    b = summary.boundaries
    logger.info("train: %s .. %s", b.train_start or "first day", b.train_end)
    logger.info("val:   %s .. %s", b.val_start, b.val_end)
    logger.info("test:  %s .. %s", b.test_start, b.test_end)
    for name in SPLIT_NAMES:
        logger.info(
            "%-5s %12s rows, %10s customers",
            name,
            f"{summary.rows[name]:,}",
            f"{summary.customers[name]:,}",
        )
    logger.info(
        "test customers who also bought in train: %s of %s",
        f"{summary.test_customers_seen_in_train:,}",
        f"{summary.customers['test']:,}",
    )
    logger.info("articles sold in test but never in train: %s", summary.test_articles_not_in_train)
    if summary.rows_before_train_start:
        logger.info(
            "rows dropped (older than train_weeks): %s", f"{summary.rows_before_train_start:,}"
        )
    logger.info(
        "Leakage check passed. Done in %.1f s, peak memory %.0f MB.", seconds, peak_memory_mb()
    )
