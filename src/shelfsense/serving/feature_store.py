"""The features the API reads at request time, kept in Redis (design doc section 3.4).

The models were trained on feature tables built offline (``make features``). To score a
customer, the API needs the **same** numbers for that customer, fast. Reading Parquet
files on every request would be far too slow, so ``make load-redis`` copies one feature
snapshot into Redis once, and the API reads one small key per request.

Keys written by :func:`load_feature_store`::

    feat:meta              which snapshot this is (dates, affinity groups), the order and
                           kind of the user columns, and the row of a brand-new visitor
    feat:items             the whole item feature table (one Arrow file, read once at startup)
    pop:global             the popular list: best sellers of the last N days, best first
    feat:user:<customer>   one customer: their user-feature row and the articles they
                           bought before (units and days since), newest first

Redis is only a cache: everything here can be rebuilt from the Parquet files by running
``make load-redis`` again. Nothing lives only in Redis.

A user value is JSON, kept small because there is one per customer (1.4 million)::

    [[<user feature values, in feat:meta's column order>],
     [[<article_id>, <units bought>, <days since last bought>], ...]]
"""

from __future__ import annotations

import datetime as dt
import io
import json
import logging
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import polars as pl

from shelfsense.data.split import DATE_COLUMN
from shelfsense.serving.models import FeatureStoreSettings

if TYPE_CHECKING:
    import redis
    import redis.asyncio as aioredis

    from shelfsense.data.features import Snapshot

logger = logging.getLogger(__name__)

# Bumped whenever the layout of the keys changes, so an old API never misreads them.
STORE_FORMAT: Final = 1

META_KEY: Final = "feat:meta"
ITEMS_KEY: Final = "feat:items"
POPULAR_KEY: Final = "pop:global"
USER_PREFIX: Final = "feat:user:"

USER_ID: Final = "customer_id"
ITEM_ID: Final = "article_id"
# The id the API gives a visitor it knows nothing about (never a real H&M id: those are
# 64 hexadecimal characters).
NEW_VISITOR_ID: Final = "__new_visitor__"

# How a user column is stored in JSON and rebuilt into a table.
_KINDS: Final[dict[str, pl.DataType]] = {
    "str": pl.String(),
    "bool": pl.Boolean(),
    "int": pl.Int64(),
    "float": pl.Float64(),
}


class FeatureStoreError(RuntimeError):
    """The feature store is missing, from another format, or does not fit the models."""


def user_key(customer_id: str) -> str:
    return f"{USER_PREFIX}{customer_id}"


def _kind(dtype: pl.DataType) -> str:
    if dtype == pl.Boolean:
        return "bool"
    if dtype.is_integer():
        return "int"
    if dtype.is_float():
        return "float"
    return "str"  # String, Categorical and Enum (the models read them as text)


# ------------------------------------------------------------------ what the API holds


@dataclass(frozen=True)
class StoreMeta:
    """``feat:meta``: everything needed to read the other keys.

    Attributes:
        snapshot: name and dates of the feature snapshot (``as_of`` = last day of
            history; "days since" values count to ``target_start``).
        groups: the snapshot's affinity groups (``aff_<group>`` columns).
        user_columns: (name, kind) of every user feature, in the order values are stored.
        new_visitor: the user-feature values of a customer with no purchases and no age:
            the same row ``make features`` gives such a customer.
        customers: how many customers were written.
        loaded_at: when ``make load-redis`` ran (UTC, ISO 8601).
    """

    snapshot: dict[str, str]
    groups: tuple[str, ...]
    user_columns: tuple[tuple[str, str], ...]
    new_visitor: tuple[Any, ...]
    customers: int
    loaded_at: str
    format: int = STORE_FORMAT

    @property
    def target_start(self) -> dt.date:
        return dt.date.fromisoformat(self.snapshot["target_start"])

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: bytes | str) -> StoreMeta:
        data = json.loads(raw)
        if data.get("format") != STORE_FORMAT:
            raise FeatureStoreError(
                f"Redis holds feature-store format {data.get('format')}, this API reads "
                f"format {STORE_FORMAT}. Run `make load-redis` again."
            )
        return cls(
            snapshot={str(k): str(v) for k, v in data["snapshot"].items()},
            groups=tuple(str(g) for g in data["groups"]),
            user_columns=tuple((str(n), str(k)) for n, k in data["user_columns"]),
            new_visitor=tuple(data["new_visitor"]),
            customers=int(data["customers"]),
            loaded_at=str(data["loaded_at"]),
        )

    def user_row(self, customer_id: str, values: Sequence[Any]) -> pl.DataFrame:
        """A one-row user table (``customer_id`` + every user feature) from stored values."""
        if len(values) != len(self.user_columns):
            raise FeatureStoreError(
                f"A stored customer has {len(values)} feature values, feat:meta lists "
                f"{len(self.user_columns)} columns. Run `make load-redis` again."
            )
        columns: dict[str, pl.Series] = {USER_ID: pl.Series(USER_ID, [customer_id], pl.String)}
        for (name, kind), value in zip(self.user_columns, values, strict=True):
            columns[name] = pl.Series(name, [value], dtype=_KINDS[kind])
        return pl.DataFrame(columns)


@dataclass(frozen=True)
class StoreData:
    """What the API reads from Redis once at startup (and keeps in memory)."""

    meta: StoreMeta
    items: pl.DataFrame  # item feature table, one row per article
    popular: pl.DataFrame  # article_id, units; best seller first


@dataclass(frozen=True)
class CustomerFeatures:
    """One customer, as the ranking code expects it.

    Attributes:
        customer_id: the id (``NEW_VISITOR_ID`` for a visitor without features).
        user: one row: ``customer_id`` and every user feature.
        history: ``customer_id``, ``article_id``, ``user_item_units``,
            ``user_item_last_day`` (the shape of
            :func:`shelfsense.ranking.features.user_item_history`).
        known: False when nothing was stored for this customer (cold start).
    """

    customer_id: str
    user: pl.DataFrame
    history: pl.DataFrame
    known: bool


def _history_frame(
    customer_id: str, rows: Sequence[Sequence[Any]], target_start: dt.date
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            USER_ID: pl.Series([customer_id] * len(rows), dtype=pl.String),
            ITEM_ID: pl.Series([str(r[0]) for r in rows], dtype=pl.String),
            "user_item_units": pl.Series([int(r[1]) for r in rows], dtype=pl.UInt32),
            "user_item_last_day": pl.Series(
                [target_start - dt.timedelta(days=int(r[2])) for r in rows], dtype=pl.Date
            ),
        }
    )


def decode_customer(meta: StoreMeta, customer_id: str, raw: bytes | str) -> CustomerFeatures:
    """Turn one ``feat:user:<id>`` value back into tables."""
    values, history = json.loads(raw)
    return CustomerFeatures(
        customer_id=customer_id,
        user=meta.user_row(customer_id, values),
        history=_history_frame(customer_id, history, meta.target_start),
        known=True,
    )


def new_visitor(meta: StoreMeta) -> CustomerFeatures:
    """A visitor the store knows nothing about: no purchases, no age (cold start)."""
    return CustomerFeatures(
        customer_id=NEW_VISITOR_ID,
        user=meta.user_row(NEW_VISITOR_ID, meta.new_visitor),
        history=_history_frame(NEW_VISITOR_ID, [], meta.target_start),
        known=False,
    )


def _read_items(raw: bytes | str) -> pl.DataFrame:
    if isinstance(raw, str):  # only if the client was told to decode replies to text
        raise FeatureStoreError("Connect to Redis without decode_responses to read feat:items")
    return pl.read_ipc(io.BytesIO(raw))


def _read_popular(raw: bytes | str) -> pl.DataFrame:
    pairs = json.loads(raw)
    return pl.DataFrame(
        {
            ITEM_ID: pl.Series([str(a) for a, _ in pairs], dtype=pl.String),
            "units": pl.Series([int(u) for _, u in pairs], dtype=pl.Int64),
        }
    )


async def read_store(client: aioredis.Redis) -> StoreData:
    """Read ``feat:meta``, ``feat:items`` and ``pop:global`` (at API startup).

    Raises:
        FeatureStoreError: a key is missing (Redis is empty: run ``make load-redis``) or
            was written in another format.
        redis.RedisError, OSError: Redis is unreachable.
    """
    meta_raw, items_raw, popular_raw = await client.mget([META_KEY, ITEMS_KEY, POPULAR_KEY])
    keys = (META_KEY, ITEMS_KEY, POPULAR_KEY)
    values = (meta_raw, items_raw, popular_raw)
    missing = [key for key, value in zip(keys, values, strict=True) if value is None]
    if missing or meta_raw is None or items_raw is None or popular_raw is None:
        raise FeatureStoreError(f"Redis has no {', '.join(missing)}. Run `make load-redis`.")
    return StoreData(
        StoreMeta.from_json(meta_raw), _read_items(items_raw), _read_popular(popular_raw)
    )


async def read_customer(
    client: aioredis.Redis, meta: StoreMeta, customer_id: str
) -> CustomerFeatures | None:
    """One customer's features, or ``None`` if Redis has nothing for them."""
    raw = await client.get(user_key(customer_id))
    if raw is None:
        return None
    return decode_customer(meta, customer_id, raw)


# ------------------------------------------------------------------ writing (make load-redis)


@dataclass(frozen=True)
class LoadSummary:
    """What :func:`load_feature_store` wrote (counts only, never ids)."""

    snapshot: str
    features_up_to: str
    customers: int
    customers_with_history: int
    history_pairs: int
    history_pairs_dropped: int
    items: int
    popular_items: int
    redis_memory_mb: float | None
    seconds: float


def history_lists(hist: pl.LazyFrame, target_start: dt.date, max_items: int) -> pl.DataFrame:
    """Per customer: their newest ``max_items`` (article, units, days since) triples.

    Units and "days since" mean exactly what ``user_item_units`` and
    ``days_since_user_item_purchase`` mean in the ranker data
    (:mod:`shelfsense.ranking.features`). Ties on the last day go to the article id.

    Returns ``customer_id``, ``pairs`` (how many the customer had) and ``history`` (a list
    of ``{article_id, units, days}``).
    """
    pairs = (
        hist.group_by(USER_ID, ITEM_ID)
        .agg(
            pl.col("quantity").cast(pl.UInt32).sum().alias("units"),
            pl.col(DATE_COLUMN).max().alias("last_day"),
        )
        .with_columns(days=(pl.lit(target_start) - pl.col("last_day")).dt.total_days())
        .sort([USER_ID, "last_day", ITEM_ID], descending=[False, True, False])
    )
    return (
        pairs.group_by(USER_ID, maintain_order=True)
        .agg(
            pl.len().alias("pairs"),
            pl.struct(pl.col(ITEM_ID).cast(pl.String), "units", "days")
            .head(max_items)
            .alias("history"),
        )
        .collect(engine="streaming")
    )


def new_visitor_values(
    articles: pl.DataFrame,
    customers_schema: Mapping[str, pl.DataType],
    hist_schema: Mapping[str, pl.DataType],
    snapshot: Snapshot,
    config: Any,
    groups: Sequence[str],
    columns: Sequence[str],
) -> list[Any]:
    """The user-feature row ``make features`` would give a customer with no purchases
    and no age, built with the very same code."""
    from shelfsense.data.features import build_user_features

    one = pl.DataFrame(
        {name: pl.Series(name, [None], dtype=dtype) for name, dtype in customers_schema.items()}
    ).with_columns(pl.lit(NEW_VISITOR_ID).cast(customers_schema[USER_ID]).alias(USER_ID))
    empty = pl.LazyFrame(schema=dict(hist_schema))
    row = build_user_features(empty, one, articles, snapshot, config, groups)
    return list(row.select(columns).row(0))


def _encode_rows(users: pl.DataFrame, columns: Sequence[str]) -> Iterator[tuple[str, str]]:
    """``(key, value)`` for every customer (``users`` already holds ``history``)."""
    for record in users.select(USER_ID, *columns, "history").iter_rows():
        customer_id, *values, history = record
        triples = [[h[ITEM_ID], h["units"], h["days"]] for h in history or []]
        yield user_key(customer_id), json.dumps([values, triples], separators=(",", ":"))


def _used_memory(client: redis.Redis) -> Any:
    """Bytes Redis uses now, or ``None`` if it can't say (the test stand-in can't)."""
    from redis.exceptions import ResponseError

    try:
        return client.info("memory").get("used_memory")
    except ResponseError:
        return None


def load_feature_store(
    processed_dir: Path, client: redis.Redis, settings: FeatureStoreSettings
) -> LoadSummary:
    """Copy one feature snapshot, the customers' purchase history and the popular list
    into Redis (``make load-redis``).

    The snapshot is checked against the feature schemas first. ``feat:meta`` is written
    last, so an API that starts in the middle of a load sees the old snapshot or none.
    """
    from shelfsense.baselines.popularity import top_items
    from shelfsense.data import features as feat
    from shelfsense.data.split import SPLIT_FOLDER
    from shelfsense.ranking.dataset import read_snapshot

    start = time.perf_counter()
    tables = read_snapshot(processed_dir, settings.snapshot)
    snapshot = tables.snapshot
    meta_file = processed_dir / feat.FEATURES_FOLDER / settings.snapshot / "features.json"
    config = feat.FeatureConfig.from_mapping(
        json.loads(meta_file.read_text(encoding="utf-8"))["config"]
    )
    hist = feat.history(processed_dir / SPLIT_FOLDER, snapshot.as_of)
    articles = pl.read_parquet(processed_dir / "articles.parquet")
    customers_schema = pl.read_parquet_schema(processed_dir / "customers.parquet")

    columns = [c for c in tables.users.columns if c != USER_ID]
    kinds = tuple((c, _kind(tables.users.schema[c])) for c in columns)
    visitor = new_visitor_values(
        articles, customers_schema, hist.collect_schema(), snapshot, config, tables.groups, columns
    )
    history = history_lists(hist, snapshot.target_start, settings.max_history_items)
    users = tables.users.join(history, on=USER_ID, how="left")
    popular = top_items(hist, settings.popular_items, snapshot.as_of, settings.popular_window_days)

    written = 0
    batch = client.pipeline(transaction=False)
    for key, value in _encode_rows(users, columns):
        batch.set(key, value)
        written += 1
        if written % settings.batch_size == 0:
            batch.execute()
            batch = client.pipeline(transaction=False)
    batch.execute()

    items = io.BytesIO()
    tables.items.write_ipc(items, compression="zstd")
    meta = StoreMeta(
        snapshot={
            "name": snapshot.name,
            "as_of": snapshot.as_of.isoformat(),
            "target_start": snapshot.target_start.isoformat(),
            "target_end": snapshot.target_end.isoformat(),
        },
        groups=tuple(tables.groups),
        user_columns=kinds,
        new_visitor=tuple(visitor),
        customers=written,
        loaded_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    )
    pairs_total = int(history["pairs"].sum() or 0)
    kept = int(history["history"].list.len().sum() or 0)
    client.set(ITEMS_KEY, items.getvalue())
    client.set(
        POPULAR_KEY,
        json.dumps([[a, int(u)] for a, u in popular.select(ITEM_ID, "units").iter_rows()]),
    )
    client.set(META_KEY, meta.to_json())
    memory = _used_memory(client)
    summary = LoadSummary(
        snapshot=snapshot.name,
        features_up_to=snapshot.as_of.isoformat(),
        customers=written,
        customers_with_history=history.height,
        history_pairs=kept,
        history_pairs_dropped=pairs_total - kept,
        items=tables.items.height,
        popular_items=popular.height,
        redis_memory_mb=round(int(memory) / 2**20, 1) if memory is not None else None,
        seconds=round(time.perf_counter() - start, 1),
    )
    logger.info(
        "Redis now holds the %s snapshot (history up to %s): %s customers (%s with "
        "purchases, %s history pairs kept, %s older ones left out), %s articles, a "
        "popular list of %d. Redis uses %s MB. Took %.1f s.",
        summary.snapshot,
        summary.features_up_to,
        f"{summary.customers:,}",
        f"{summary.customers_with_history:,}",
        f"{summary.history_pairs:,}",
        f"{summary.history_pairs_dropped:,}",
        f"{summary.items:,}",
        summary.popular_items,
        summary.redis_memory_mb,
        summary.seconds,
    )
    return summary
