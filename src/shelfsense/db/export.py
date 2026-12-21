"""`make export-logs`: copy the MySQL impression and event logs to Parquet for OPE.

The API writes every served list to the ``impressions`` table and every storefront
event to ``events`` (``serving/log_writer.py``). The admin console queries those tables
directly. Off-policy evaluation (``ope/``) instead reads big Parquet files with Polars,
which is much faster than pulling millions of rows over a MySQL connection each time. This
job makes that copy::

    <out_dir>/
        impressions/part-00000.parquet ...   one row per shown item (the MySQL columns)
        events/part-00000.parquet ...        one row per click / add-to-cart
        export.json                          what was exported, and when

Rows are read in chunks of ``chunk_rows`` in ``id`` order (``WHERE id > last ORDER BY
id LIMIT n``: an index lookup, so the 100th chunk is as fast as the first) and each chunk
becomes one part file, so memory stays flat however big the tables get. ``--since`` and
``--until`` limit the export to a time window (by ``ts``, UTC). Each run replaces the
previous export in ``out_dir``.

:func:`join_rewards` puts the two back together the way OPE needs them: each shown item
with its reward (0, ``click_reward`` or ``add_to_cart_reward``, the best of its events).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import polars as pl
from sqlalchemy import Engine, select

from shelfsense.db.models import Event, Impression

logger = logging.getLogger(__name__)

DEFAULT_EXPORT_DIR: Final = Path("data/logs/export")
DEFAULT_CHUNK_ROWS: Final = 200_000
SUMMARY_FILE: Final = "export.json"
PART_GLOB: Final = "part-*.parquet"

UTC_TS: Final = pl.Datetime("us", "UTC")

#: Columns and types of each exported table, in file order (the MySQL columns).
COLUMNS: Final[dict[str, dict[str, pl.DataType]]] = {
    "impressions": {
        "id": pl.Int64(),
        "request_id": pl.String(),
        "ts": UTC_TS,
        "policy_version": pl.String(),
        "customer_id": pl.String(),
        "session_id": pl.String(),
        "rank": pl.Int16(),
        "product_id": pl.String(),
        "score": pl.Float64(),
        "propensity": pl.Float64(),
        "is_exploration": pl.Boolean(),
    },
    "events": {
        "id": pl.Int64(),
        "request_id": pl.String(),
        "ts": UTC_TS,
        "product_id": pl.String(),
        "type": pl.String(),
    },
}

_TABLES: Final[dict[str, type[Impression] | type[Event]]] = {
    "impressions": Impression,
    "events": Event,
}


def rows_to_frame(name: str, rows: Sequence[Sequence[Any]]) -> pl.DataFrame:
    """Rows of ``impressions`` or ``events`` (in :data:`COLUMNS` order) as a DataFrame."""
    columns = COLUMNS[name]
    # MySQL gives booleans as 0/1 and times without a time zone (they are UTC).
    return (
        pl.DataFrame(
            [tuple(row) for row in rows],
            schema=list(columns),
            orient="row",
            infer_schema_length=None,
        )
        .with_columns(pl.col("ts").cast(pl.Datetime("us")).dt.replace_time_zone("UTC"))
        .cast(columns)  # type: ignore[arg-type]
    )


def naive_utc(value: dt.datetime | None) -> dt.datetime | None:
    """``value`` in UTC without a time zone, the way MySQL stores ``ts``."""
    if value is None or value.tzinfo is None:
        return value
    return value.astimezone(dt.UTC).replace(tzinfo=None)


def _export_table(
    engine: Engine,
    name: str,
    out_dir: Path,
    since: dt.datetime | None,
    until: dt.datetime | None,
    chunk_rows: int,
) -> int:
    table = _TABLES[name]
    columns = COLUMNS[name]
    target = out_dir / name
    target.mkdir(parents=True, exist_ok=True)
    for old in target.glob(PART_GLOB):
        old.unlink()

    query = select(*(getattr(table, column) for column in columns)).order_by(table.id)
    if since is not None:
        query = query.where(table.ts >= since)
    if until is not None:
        query = query.where(table.ts < until)

    last_id, part, total = 0, 0, 0
    while True:
        with engine.connect() as connection:
            rows = connection.execute(query.where(table.id > last_id).limit(chunk_rows)).all()
        if not rows:
            break
        frame = rows_to_frame(name, rows)
        frame.write_parquet(target / f"part-{part:05d}.parquet")
        part += 1
        total += frame.height
        last_id = int(rows[-1][0])
        logger.info("%s: %d rows exported so far.", name, total)
    if part == 0:
        # An empty table still gets one (empty) file with the right columns.
        pl.DataFrame(schema=columns).write_parquet(target / "part-00000.parquet")
    return total


def export_logs(
    engine: Engine,
    out_dir: Path | str = DEFAULT_EXPORT_DIR,
    *,
    since: dt.datetime | None = None,
    until: dt.datetime | None = None,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> dict[str, Any]:
    """Copy ``impressions`` and ``events`` (``since <= ts < until``) to Parquet.

    Returns the summary that is also written to ``out_dir/export.json``.
    """
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be at least 1")
    out = Path(out_dir)
    since, until = naive_utc(since), naive_utc(until)
    rows = {name: _export_table(engine, name, out, since, until, chunk_rows) for name in _TABLES}
    summary = {
        "exported_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "since": since.isoformat() if since else None,
        "until": until.isoformat() if until else None,
        "rows": rows,
    }
    (out / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Exported %d impressions and %d events to %s.",
        rows["impressions"],
        rows["events"],
        out,
    )
    return summary


def read_export(out_dir: Path | str, name: str) -> pl.DataFrame:
    """One exported table (``impressions`` or ``events``) as a DataFrame."""
    if name not in COLUMNS:
        raise ValueError(f"Unknown table {name!r}: use one of {sorted(COLUMNS)}")
    folder = Path(out_dir) / name
    if not any(folder.glob(PART_GLOB)):
        raise FileNotFoundError(f"No exported {name} in {folder}. Run `make export-logs` first.")
    return pl.read_parquet(folder / PART_GLOB, schema=COLUMNS[name])


def join_rewards(
    impressions: pl.DataFrame,
    events: pl.DataFrame,
    *,
    click_reward: float,
    add_to_cart_reward: float,
) -> pl.DataFrame:
    """Each shown item with its ``reward``: the best of its events, 0 if it had none.

    An event belongs to the impression with the same ``request_id`` and ``product_id``
    (design doc section 3.3). A click followed by an add-to-cart counts once, as the
    add-to-cart, just like the live bandit learns it.
    """
    rewards = (
        events.with_columns(
            reward=pl.when(pl.col("type") == "add_to_cart")
            .then(pl.lit(add_to_cart_reward))
            .otherwise(pl.lit(click_reward))
        )
        .group_by("request_id", "product_id")
        .agg(pl.col("reward").max())
    )
    return impressions.join(
        rewards, on=["request_id", "product_id"], how="left", maintain_order="left"
    ).with_columns(pl.col("reward").fill_null(0.0))
