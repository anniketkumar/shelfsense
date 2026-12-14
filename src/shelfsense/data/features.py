"""User and item feature tables, built **only from data before a cut-off day**.

A feature is a number or label that describes a customer or an article, for example
"how many days since this customer last bought something" or "which colour is this
article". The two-tower model (#31) and the ranker (#40) learn from these.

Why the cut-off matters (ADR-006, design §6). When the model predicts the val week,
it must only know what happened *before* the val week. If a feature such as "units
sold" also counted val-week sales, the model would be peeking at the answer and its
offline score would be too good to be true. So every table here is a **snapshot**:
features computed from transactions on or before one ``as_of`` day, used to predict
the week that starts the next day (the *target week*).

The three snapshots, with the real H&M dates::

    snapshot  history used (as_of)       target week (what the features predict)
    train     ... 2020-09-01             2020-09-02 .. 09-08  (last train week, for training)
    val       ... 2020-09-08 (train end) 2020-09-09 .. 09-15  (val week)
    test      ... 2020-09-15 (val end)   2020-09-16 .. 09-22  (test week)

What is in each table:

* ``user_features.parquet``: one row per customer in ``customers.parquet`` (also those
  who never bought anything, so serving can look up anyone).

  * recency: ``days_since_last_purchase``, ``days_since_first_purchase``
  * frequency: ``n_purchase_days``, ``n_units``, ``n_units_7d``, ``n_units_28d``
  * spending: ``avg_price``, ``online_share`` (share of units bought online)
  * ``age_bucket`` (fixed age bands, ``unknown`` when age is missing)
  * category affinity: ``aff_<group>`` = share of the customer's units in each of the
    biggest product groups (``aff_other`` for the rest). Adds up to 1 for buyers.

* ``item_features.parquet``: one row per article in ``articles.parquet``.

  * category and colour: ``product_group_name``, ``product_type_name``,
    ``colour_group_name``, plus ``affinity_group`` (which ``aff_`` column it counts in)
  * price: ``median_price`` and ``price_bucket`` (0 = cheapest tenth ... 9 = dearest)
  * popularity: ``units_7d``, ``units_28d``, ``units_total``,
    ``days_since_first_sale``, ``days_since_last_sale``

"Days since" is counted to the first day of the target week, so it is always at
least 1. A value of 0 or less would mean a sale on or after the target week, which
is a leak, so the schemas below reject it: they are a second leakage guard on top
of the ``as_of`` filter.

Run it with ``make features`` or ``shelfsense features``. Output goes to
``<processed>/features/<snapshot>/`` together with ``features.json`` (dates, counts,
group list and price-bucket edges).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

import pandera.polars as pa
import polars as pl
import yaml
from pandera.errors import SchemaError, SchemaErrors

from shelfsense.data.schemas import (
    AGE_MAX,
    ARTICLE_ID_PATTERN,
    CUSTOMER_ID_PATTERN,
    DataValidationError,
    problems_from,
)
from shelfsense.data.split import (
    DATE_COLUMN,
    DEFAULT_CONFIG,
    DEFAULT_PROCESSED_DIR,
    SPLIT_FOLDER,
    SPLIT_NAMES,
    SplitBoundaries,
    SplitError,
    read_boundaries,
)

logger = logging.getLogger(__name__)

FEATURES_FOLDER: Final = "features"
SNAPSHOT_NAMES: Final = ("train", "val", "test")
OTHER_GROUP: Final = "other"
AFFINITY_PREFIX: Final = "aff_"
UNKNOWN_AGE: Final = "unknown"

# Age bands: (label, first age, last age). The last band is open-ended.
AGE_BUCKETS: Final = (
    ("16-24", 16, 24),
    ("25-34", 25, 34),
    ("35-44", 35, 44),
    ("45-54", 45, 54),
    ("55-64", 55, 64),
    ("65+", 65, AGE_MAX),
)
AGE_LABELS: Final = (*(label for label, _, _ in AGE_BUCKETS), UNKNOWN_AGE)

ONLINE_CHANNEL: Final = 2  # H&M: 1 = shop, 2 = online.

ROW_GROUP_SIZE: Final = 1_000_000
COMPRESSION: Final = "zstd"
# Floating-point sums of shares can be off by a tiny amount.
SHARE_TOLERANCE: Final = 1e-4


class FeatureError(ValueError):
    """The feature config is invalid or a snapshot cannot be built."""


# ------------------------------------------------------------------ config


@dataclass(frozen=True)
class FeatureConfig:
    """The ``features:`` section of ``configs/data.yaml``."""

    # Windows (in days) for the "recent" counts. Fixed to two, so column names are stable.
    recent_days: tuple[int, int] = (7, 28)
    # Number of price buckets (10 = deciles).
    price_buckets: int = 10
    # How many of the biggest product groups get their own ``aff_`` column.
    affinity_groups: int = 9
    snapshots: tuple[str, ...] = SNAPSHOT_NAMES

    def __post_init__(self) -> None:
        def whole(name: str, value: object, minimum: int) -> None:
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise FeatureError(
                    f"features.{name} must be a whole number of at least {minimum}, got {value!r}"
                )

        if len(self.recent_days) != 2:
            raise FeatureError(f"features.recent_days must list 2 windows, got {self.recent_days}")
        for days in self.recent_days:
            whole("recent_days", days, 1)
        whole("price_buckets", self.price_buckets, 2)
        whole("affinity_groups", self.affinity_groups, 1)
        unknown = set(self.snapshots) - set(SNAPSHOT_NAMES)
        if unknown or not self.snapshots:
            raise FeatureError(
                f"features.snapshots must be some of {list(SNAPSHOT_NAMES)}, "
                f"got {list(self.snapshots)}"
            )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> FeatureConfig:
        known = {"recent_days", "price_buckets", "affinity_groups", "snapshots"}
        unknown = set(raw) - known
        if unknown:
            raise FeatureError(f"Unknown key(s) in features config: {sorted(unknown)}")
        values = dict(raw)
        for key in ("recent_days", "snapshots"):
            if key in values:
                if not isinstance(values[key], list):
                    raise FeatureError(f"features.{key} must be a list, got {values[key]!r}")
                values[key] = tuple(values[key])
        return cls(**values)


def load_config(path: Path = DEFAULT_CONFIG) -> FeatureConfig:
    """Read the ``features:`` section of a YAML config file."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run from the repository root.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = document.get("features")
    if not isinstance(section, dict):
        raise FeatureError(f"{path} has no 'features:' section")
    return FeatureConfig.from_mapping(section)


# ------------------------------------------------------------------ snapshot dates


@dataclass(frozen=True)
class Snapshot:
    """One feature snapshot: history up to ``as_of``, predicting the target week."""

    name: str
    as_of: dt.date
    target_start: dt.date
    target_end: dt.date


def snapshot_dates(boundaries: SplitBoundaries, days_per_week: int) -> dict[str, Snapshot]:
    """The as-of day and target week of each snapshot. Pure date maths."""
    one_day = dt.timedelta(days=1)
    train_target_start = boundaries.train_end - dt.timedelta(days=days_per_week) + one_day
    return {
        "train": Snapshot(
            "train", train_target_start - one_day, train_target_start, boundaries.train_end
        ),
        "val": Snapshot("val", boundaries.train_end, boundaries.val_start, boundaries.val_end),
        "test": Snapshot("test", boundaries.val_end, boundaries.test_start, boundaries.test_end),
    }


# ------------------------------------------------------------------ helpers


def affinity_column(group: str) -> str:
    """``"Socks & Tights"`` -> ``"aff_socks_tights"``."""
    slug = re.sub(r"[^0-9a-z]+", "_", group.lower()).strip("_")
    return AFFINITY_PREFIX + (slug or "blank")


def choose_affinity_groups(articles: pl.DataFrame, n_groups: int) -> list[str]:
    """The ``n_groups`` product groups with the most articles in the catalogue.

    Counted from the catalogue (``articles.parquet``), not from sales, so the list is
    the same for every snapshot and never depends on future sales. Ties go to the name
    that sorts first.
    """
    counts = (
        articles.group_by(pl.col("product_group_name").cast(pl.String))
        .len()
        .sort(["len", "product_group_name"], descending=[True, False])
    )
    groups = counts["product_group_name"].head(n_groups).to_list()
    columns = [affinity_column(g) for g in [*groups, OTHER_GROUP]]
    if len(set(columns)) != len(columns):
        raise FeatureError(f"Two product groups give the same column name: {columns}")
    return [str(g) for g in groups]


def age_bucket() -> pl.Expr:
    """Age band label ("25-34" ...), or "unknown" when the age is missing."""
    age = pl.col("age")
    expr: Any = pl.when(age.is_null()).then(pl.lit(UNKNOWN_AGE))
    for label, low, high in AGE_BUCKETS[:-1]:
        expr = expr.when(age.is_between(low, high)).then(pl.lit(label))
    bucket: pl.Expr = expr.otherwise(pl.lit(AGE_BUCKETS[-1][0]))
    return bucket.cast(pl.Enum(AGE_LABELS))


def history(split_dir: Path, as_of: dt.date) -> pl.LazyFrame:
    """Every transaction on or before ``as_of``, from the split files.

    This filter is the main leakage guard: nothing after ``as_of`` can reach a feature.
    """
    paths = [split_dir / f"{name}.parquet" for name in SPLIT_NAMES]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Run `make data` (or `make split`) first.")
    return pl.concat([pl.scan_parquet(p) for p in paths]).filter(pl.col(DATE_COLUMN) <= as_of)


def _days_to(target_start: dt.date, column: str) -> pl.Expr:
    return (pl.lit(target_start) - pl.col(column)).dt.total_days().cast(pl.Int32)


def _units_if(condition: pl.Expr) -> pl.Expr:
    """Per row: the quantity if ``condition`` is true, else 0."""
    units = pl.col("quantity").cast(pl.UInt32)
    return pl.when(condition).then(units).otherwise(pl.lit(0, dtype=pl.UInt32))


def _units_since(start: dt.date) -> pl.Expr:
    """Per group: units sold on or after ``start``."""
    return _units_if(pl.col(DATE_COLUMN) >= start).sum().cast(pl.UInt32)


def _share_of_units(column: str) -> pl.Expr:
    """``column / n_units`` as Float32 (null for customers without purchases)."""
    return (pl.col(column) / pl.col("n_units")).cast(pl.Float32)


# ------------------------------------------------------------------ builders


def build_user_features(
    hist: pl.LazyFrame,
    customers: pl.DataFrame,
    articles: pl.DataFrame,
    snapshot: Snapshot,
    config: FeatureConfig,
    groups: Sequence[str],
) -> pl.DataFrame:
    """One row per customer, from transactions in ``hist`` (already cut at ``as_of``)."""
    short, long = config.recent_days
    start_short = snapshot.target_start - dt.timedelta(days=short)
    start_long = snapshot.target_start - dt.timedelta(days=long)
    group_of = articles.select(
        "article_id",
        pl.col("product_group_name").cast(pl.String).alias("group"),
    ).lazy()
    aff_columns = [affinity_column(g) for g in [*groups, OTHER_GROUP]]
    in_other = ~pl.col("group").is_in(list(groups))
    # Step 1: turn each transaction into numbers that only need adding up, for example
    # "units bought online" = quantity if online, else 0. Simple sums, minimums and
    # maximums stream through memory in small pieces.
    per_row = hist.join(group_of, on="article_id", how="left").select(
        "customer_id",
        DATE_COLUMN,
        _units_if(pl.lit(True)).alias("n_units"),
        _units_if(pl.col(DATE_COLUMN) >= start_short).alias(f"n_units_{short}d"),
        _units_if(pl.col(DATE_COLUMN) >= start_long).alias(f"n_units_{long}d"),
        (pl.col("price").cast(pl.Float64) * pl.col("quantity")).alias("spend"),
        _units_if(pl.col("sales_channel_id") == ONLINE_CHANNEL).alias("online_units"),
        *(
            _units_if(pl.col("group") == g).alias(c)
            for g, c in zip(groups, aff_columns[:-1], strict=True)
        ),
        _units_if(in_other).alias(aff_columns[-1]),
    )
    sums = ["n_units", f"n_units_{short}d", f"n_units_{long}d", "spend", "online_units"]
    totals = (
        per_row.group_by("customer_id")
        .agg(
            pl.col(DATE_COLUMN).max().alias("last_day"),
            pl.col(DATE_COLUMN).min().alias("first_day"),
            *(pl.col(c).sum() for c in [*sums, *aff_columns]),
        )
        .collect(engine="streaming")
    )
    # Step 2: count distinct shopping days. Done in its own pass because counting
    # distinct values needs much more memory than sums; one pass for both peaked at
    # about 7.5 GB on full-size fake data, two passes at about 4.5 GB.
    days = (
        hist.group_by("customer_id")
        .agg(pl.col(DATE_COLUMN).n_unique().cast(pl.UInt32).alias("n_purchase_days"))
        .collect(engine="streaming")
    )
    per_customer = totals.join(days, on="customer_id", how="left")
    counts = ["n_purchase_days", "n_units", f"n_units_{short}d", f"n_units_{long}d"]
    return (
        customers.select("customer_id", "age")
        .join(per_customer, on="customer_id", how="left")
        .select(
            "customer_id",
            age_bucket().alias("age_bucket"),
            (pl.col("n_units").is_not_null()).alias("has_history"),
            _days_to(snapshot.target_start, "last_day").alias("days_since_last_purchase"),
            _days_to(snapshot.target_start, "first_day").alias("days_since_first_purchase"),
            *(pl.col(c).fill_null(0) for c in counts),
            _share_of_units("spend").alias("avg_price"),
            _share_of_units("online_units").alias("online_share"),
            *(_share_of_units(c).fill_null(0.0).alias(c) for c in aff_columns),
        )
        .sort("customer_id")
    )


def build_item_features(
    hist: pl.LazyFrame,
    articles: pl.DataFrame,
    snapshot: Snapshot,
    config: FeatureConfig,
    groups: Sequence[str],
) -> tuple[pl.DataFrame, list[float]]:
    """One row per article, plus the price-bucket edges (computed from ``hist`` only)."""
    short, long = config.recent_days
    start_short = snapshot.target_start - dt.timedelta(days=short)
    start_long = snapshot.target_start - dt.timedelta(days=long)
    per_article = (
        hist.select(DATE_COLUMN, "article_id", "price", "quantity")
        .group_by("article_id")
        .agg(
            pl.col("price").median().cast(pl.Float32).alias("median_price"),
            _units_since(start_short).alias(f"units_{short}d"),
            _units_since(start_long).alias(f"units_{long}d"),
            pl.col("quantity").cast(pl.UInt32).sum().alias("units_total"),
            pl.col(DATE_COLUMN).min().alias("first_day"),
            pl.col(DATE_COLUMN).max().alias("last_day"),
        )
        .collect(engine="streaming")
    )
    edges = price_edges(per_article["median_price"], config.price_buckets)
    group = pl.col("product_group_name").cast(pl.String)
    items = (
        articles.select(
            "article_id", "product_group_name", "product_type_name", "colour_group_name"
        )
        .join(per_article, on="article_id", how="left")
        .select(
            "article_id",
            "product_group_name",
            "product_type_name",
            "colour_group_name",
            pl.when(group.is_in(list(groups)))
            .then(group)
            .otherwise(pl.lit(OTHER_GROUP))
            .alias("affinity_group"),
            pl.col("units_total").is_not_null().alias("has_sales"),
            "median_price",
            price_bucket(pl.col("median_price"), edges).alias("price_bucket"),
            *(pl.col(c).fill_null(0) for c in (f"units_{short}d", f"units_{long}d", "units_total")),
            _days_to(snapshot.target_start, "first_day").alias("days_since_first_sale"),
            _days_to(snapshot.target_start, "last_day").alias("days_since_last_sale"),
        )
        .sort("article_id")
    )
    return items, edges


def price_edges(prices: pl.Series, n_buckets: int) -> list[float]:
    """The ``n_buckets - 1`` cut points that split article prices into equal-sized groups."""
    known = prices.drop_nulls()
    if known.is_empty():
        return []
    return [
        float(known.quantile(i / n_buckets, interpolation="linear") or 0.0)
        for i in range(1, n_buckets)
    ]


def price_bucket(price: pl.Expr, edges: Sequence[float]) -> pl.Expr:
    """Bucket number = how many cut points the price is above (0 = cheapest)."""
    count = pl.lit(0, dtype=pl.Int8)
    for edge in edges:
        count = count + (price > edge).cast(pl.Int8)
    return pl.when(price.is_null()).then(None).otherwise(count).cast(pl.Int8)


# ------------------------------------------------------------------ schemas


def _count(nullable: bool = False) -> pa.Column:
    return pa.Column(pl.UInt32, nullable=nullable)


def _days() -> pa.Column:
    # >= 1: a sale on or after the target week would give 0 or less (a leak).
    return pa.Column(pl.Int32, pa.Check.ge(1), nullable=True)


def _share() -> pa.Column:
    return pa.Column(pl.Float32, pa.Check.in_range(0.0, 1.0), nullable=False)


def user_schema(config: FeatureConfig, groups: Sequence[str]) -> pa.DataFrameSchema:
    """The data contract for ``user_features.parquet``."""
    short, long = config.recent_days
    aff_columns = [affinity_column(g) for g in [*groups, OTHER_GROUP]]
    shares_add_up = pa.Check(
        lambda data: data.lazyframe.select(
            (
                ~pl.col("has_history")
                | ((pl.sum_horizontal(aff_columns) - 1.0).abs() <= SHARE_TOLERANCE)
            ).alias("ok")
        ),
        name="affinity shares add up to 1 for buyers",
    )
    cold_is_empty = pa.Check(
        lambda data: data.lazyframe.select(
            (pl.col("has_history") | (pl.col("n_units") == 0)).alias("ok")
        ),
        name="customers without history have no units",
    )
    return pa.DataFrameSchema(
        name="user_features",
        columns={
            "customer_id": pa.Column(
                pl.String, pa.Check.str_matches(CUSTOMER_ID_PATTERN), unique=True
            ),
            "age_bucket": pa.Column(pl.Enum(AGE_LABELS)),
            "has_history": pa.Column(pl.Boolean),
            "days_since_last_purchase": _days(),
            "days_since_first_purchase": _days(),
            "n_purchase_days": _count(),
            "n_units": _count(),
            f"n_units_{short}d": _count(),
            f"n_units_{long}d": _count(),
            "avg_price": pa.Column(pl.Float32, pa.Check.gt(0.0), nullable=True),
            "online_share": pa.Column(pl.Float32, pa.Check.in_range(0.0, 1.0), nullable=True),
            **{c: _share() for c in aff_columns},
        },
        checks=[shares_add_up, cold_is_empty],
        strict=True,
        ordered=True,
    )


def item_schema(config: FeatureConfig) -> pa.DataFrameSchema:
    """The data contract for ``item_features.parquet``."""
    short, long = config.recent_days
    buckets = config.price_buckets
    return pa.DataFrameSchema(
        name="item_features",
        columns={
            "article_id": pa.Column(
                pl.String, pa.Check.str_matches(ARTICLE_ID_PATTERN), unique=True
            ),
            "product_group_name": pa.Column(pl.Categorical),
            "product_type_name": pa.Column(pl.Categorical),
            "colour_group_name": pa.Column(pl.Categorical),
            "affinity_group": pa.Column(pl.String),
            "has_sales": pa.Column(pl.Boolean),
            "median_price": pa.Column(pl.Float32, pa.Check.gt(0.0), nullable=True),
            "price_bucket": pa.Column(pl.Int8, pa.Check.in_range(0, buckets - 1), nullable=True),
            f"units_{short}d": _count(),
            f"units_{long}d": _count(),
            "units_total": _count(),
            "days_since_first_sale": _days(),
            "days_since_last_sale": _days(),
        },
        strict=True,
        ordered=True,
    )


def check_features(name: str, df: pl.DataFrame, schema: pa.DataFrameSchema) -> None:
    """Validate a collected table (pandera only checks values on a DataFrame)."""
    try:
        schema.validate(df, lazy=True)
    except (SchemaErrors, SchemaError) as error:
        raise DataValidationError(problems_from(name, error)) from error


# ------------------------------------------------------------------ main step


@dataclass(frozen=True)
class SnapshotSummary:
    """What one snapshot produced. Saved as ``features.json``."""

    snapshot: Snapshot
    users: int
    users_with_history: int
    items: int
    items_with_sales: int
    history_rows: int
    affinity_groups: list[str]
    price_edges: list[float]
    config: FeatureConfig

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str) + "\n"


def _write(df: pl.DataFrame, dest: Path) -> None:
    tmp = dest.with_suffix(".parquet.tmp")
    df.write_parquet(tmp, compression=COMPRESSION, row_group_size=ROW_GROUP_SIZE)
    os.replace(tmp, dest)  # Atomic: a crash never leaves half a file.


def build_snapshot(
    processed_dir: Path,
    snapshot: Snapshot,
    config: FeatureConfig,
    articles: pl.DataFrame,
    customers: pl.DataFrame,
) -> SnapshotSummary:
    """Build, check and write one snapshot's two tables and ``features.json``."""
    hist = history(processed_dir / SPLIT_FOLDER, snapshot.as_of)
    rows = int(hist.select(pl.len()).collect().item())
    if rows == 0:
        raise FeatureError(
            f"Snapshot {snapshot.name}: no transactions on or before {snapshot.as_of}"
        )
    groups = choose_affinity_groups(articles, config.affinity_groups)

    users = build_user_features(hist, customers, articles, snapshot, config, groups)
    check_features("user_features", users, user_schema(config, groups))
    items, edges = build_item_features(hist, articles, snapshot, config, groups)
    check_features("item_features", items, item_schema(config))

    out_dir = processed_dir / FEATURES_FOLDER / snapshot.name
    out_dir.mkdir(parents=True, exist_ok=True)
    _write(users, out_dir / "user_features.parquet")
    _write(items, out_dir / "item_features.parquet")
    summary = SnapshotSummary(
        snapshot=snapshot,
        users=users.height,
        users_with_history=int(users["has_history"].sum()),
        items=items.height,
        items_with_sales=int(items["has_sales"].sum()),
        history_rows=rows,
        affinity_groups=groups,
        price_edges=edges,
        config=config,
    )
    tmp = out_dir / "features.json.tmp"
    tmp.write_text(summary.to_json(), encoding="utf-8")
    os.replace(tmp, out_dir / "features.json")
    return summary


def _days_per_week(split_dir: Path) -> int:
    """The week length the split used (saved in ``split.json``)."""
    raw = json.loads((split_dir / "split.json").read_text(encoding="utf-8"))
    return int(raw["config"]["days_per_week"])


def build_features(
    processed_dir: Path = DEFAULT_PROCESSED_DIR, config: FeatureConfig | None = None
) -> list[SnapshotSummary]:
    """Build every snapshot in ``config.snapshots``. Needs ``make data`` first."""
    config = config or FeatureConfig()
    split_dir = processed_dir / SPLIT_FOLDER
    boundaries = read_boundaries(split_dir)  # Fails clearly if split.json is missing.
    days_per_week = _days_per_week(split_dir)
    dates = snapshot_dates(boundaries, days_per_week)
    if boundaries.train_start is not None and dates["train"].as_of < boundaries.train_start:
        raise SplitError("Train is shorter than one week, so there is no history for 'train'.")
    for name in ("articles", "customers"):
        if not (processed_dir / f"{name}.parquet").is_file():
            raise FileNotFoundError(f"{processed_dir / name}.parquet not found. Run `make data`.")
    articles = pl.read_parquet(processed_dir / "articles.parquet")
    customers = pl.read_parquet(processed_dir / "customers.parquet", columns=["customer_id", "age"])
    return [
        build_snapshot(processed_dir, dates[name], config, articles, customers)
        for name in SNAPSHOT_NAMES
        if name in config.snapshots
    ]


def log_summary(summary: SnapshotSummary) -> None:
    """Write one snapshot's dates and counts to the log (used by the command line)."""
    s = summary.snapshot
    logger.info(
        "%-5s history up to %s -> target week %s .. %s (%s rows)",
        s.name,
        s.as_of,
        s.target_start,
        s.target_end,
        f"{summary.history_rows:,}",
    )
    logger.info(
        "      users %s (%s with history), items %s (%s with sales)",
        f"{summary.users:,}",
        f"{summary.users_with_history:,}",
        f"{summary.items:,}",
        f"{summary.items_with_sales:,}",
    )
