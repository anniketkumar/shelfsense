"""`make db-retention`: move old impressions and events out of MySQL into Parquet files.

The API adds one ``impressions`` row for every product it shows and one ``events`` row
for every click or add-to-cart. Nothing ever removed them, so the two tables (and their
indexes, backups and the admin console's queries) would grow forever. This job keeps the
last ``keep_days`` days in MySQL and moves everything older to an archive::

    <archive_dir>/
        impressions/part-<first id>-<last id>.parquet ...   the moved rows, same columns
        events/part-<first id>-<last id>.parquet ...        as `make export-logs` writes
        retention.json                                      what the last run did

How one table is handled, one chunk of ``chunk_rows`` rows at a time:

1. Read the oldest rows with ``ts`` before the cutoff, in ``id`` order.
2. Write them to a Parquet file (first to a temporary name, then renamed, so a half-written
   file never looks finished).
3. Delete exactly those rows (``id`` between the chunk's first and last id, ``ts`` before
   the cutoff), in one transaction, and check that the number deleted matches.

So a row is only deleted after it is safely on disk. If the job stops between steps 2 and
3, the next run reads the same rows again and writes the same file name again, so nothing
is lost and nothing is counted twice. Small chunks keep each delete short, so the API can
keep writing new rows while the job runs.

The archive has the same columns as `make export-logs`. :func:`read_archive` reads it back,
for example to run OPE on months that are no longer in MySQL.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import polars as pl
import yaml
from sqlalchemy import Engine, delete, func, select

from shelfsense.db import DEFAULT_CONFIG, DatabaseError
from shelfsense.db.export import COLUMNS, naive_utc, rows_to_frame
from shelfsense.db.models import Event, Impression

logger = logging.getLogger(__name__)

SUMMARY_FILE: Final = "retention.json"
PART_GLOB: Final = "part-*.parquet"
# Zero-padded so the files sort in id order.
ID_DIGITS: Final = 12

_TABLES: Final[dict[str, type[Impression] | type[Event]]] = {
    "impressions": Impression,
    "events": Event,
}


@dataclass(frozen=True)
class RetentionConfig:
    """The ``retention:`` section of ``configs/db.yaml``."""

    keep_days: int
    archive_dir: Path
    chunk_rows: int

    @classmethod
    def from_mapping(cls, section: Mapping[str, Any]) -> RetentionConfig:
        expected = {"keep_days", "archive_dir", "chunk_rows"}
        if set(section) != expected:
            raise DatabaseError(
                f"retention: needs exactly the keys {sorted(expected)}, got {sorted(section)}"
            )
        config = cls(
            keep_days=int(section["keep_days"]),
            archive_dir=Path(section["archive_dir"]),
            chunk_rows=int(section["chunk_rows"]),
        )
        if config.keep_days < 1:
            raise DatabaseError("retention.keep_days must be 1 or more")
        if config.chunk_rows < 1:
            raise DatabaseError("retention.chunk_rows must be 1 or more")
        return config


def load_config(path: Path = DEFAULT_CONFIG) -> RetentionConfig:
    """Read the ``retention:`` section of a YAML config file."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run from the repository root.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = document.get("retention")
    if not isinstance(section, dict):
        raise DatabaseError(f"{path} has no 'retention:' section")
    return RetentionConfig.from_mapping(section)


def cutoff_for(keep_days: int, now: dt.datetime | None = None) -> dt.datetime:
    """The oldest ``ts`` that stays in MySQL: ``now`` minus ``keep_days`` (UTC, no zone)."""
    current = naive_utc(now) if now is not None else dt.datetime.now(dt.UTC).replace(tzinfo=None)
    assert current is not None
    return current - dt.timedelta(days=keep_days)


def count_old_rows(engine: Engine, cutoff: dt.datetime) -> dict[str, int]:
    """How many rows of each table are older than ``cutoff`` (what a run would move)."""
    with engine.connect() as connection:
        return {
            name: int(
                connection.execute(
                    select(func.count()).select_from(table).where(table.ts < cutoff)
                ).scalar_one()
            )
            for name, table in _TABLES.items()
        }


def _part_name(first_id: int, last_id: int) -> str:
    return f"part-{first_id:0{ID_DIGITS}d}-{last_id:0{ID_DIGITS}d}.parquet"


def _archive_table(
    engine: Engine, name: str, archive_dir: Path, cutoff: dt.datetime, chunk_rows: int
) -> int:
    table = _TABLES[name]
    target = archive_dir / name
    target.mkdir(parents=True, exist_ok=True)
    query = (
        select(*(getattr(table, column) for column in COLUMNS[name]))
        .where(table.ts < cutoff)
        .order_by(table.id)
        .limit(chunk_rows)
    )

    moved = 0
    while True:
        # Always the oldest rows still there: the ones before were deleted.
        with engine.connect() as connection:
            rows = connection.execute(query).all()
        if not rows:
            break
        first_id, last_id = int(rows[0][0]), int(rows[-1][0])

        path = target / _part_name(first_id, last_id)
        partial = path.with_suffix(".partial")
        rows_to_frame(name, rows).write_parquet(partial)
        partial.replace(path)

        with engine.begin() as connection:
            deleted = connection.execute(
                delete(table).where(table.id.between(first_id, last_id), table.ts < cutoff)
            ).rowcount
            if deleted != len(rows):
                # Raising inside `begin()` rolls the delete back; the file stays.
                raise DatabaseError(
                    f"{name}: archived {len(rows)} rows (ids {first_id}..{last_id}) but the "
                    f"delete matched {deleted}. Nothing was deleted; run it again."
                )
        moved += len(rows)
        logger.info("%s: %d rows archived and deleted so far.", name, moved)
    return moved


def archive_old_logs(
    engine: Engine,
    config: RetentionConfig,
    *,
    now: dt.datetime | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Move ``impressions`` and ``events`` rows older than ``keep_days`` to Parquet.

    With ``dry_run`` nothing is written or deleted: the summary only says how many rows
    would move. Otherwise the summary is also written to ``archive_dir/retention.json``.
    """
    cutoff = cutoff_for(config.keep_days, now)
    if dry_run:
        rows = count_old_rows(engine, cutoff)
    else:
        rows = {
            name: _archive_table(engine, name, config.archive_dir, cutoff, config.chunk_rows)
            for name in _TABLES
        }
    summary = {
        "ran_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "dry_run": dry_run,
        "keep_days": config.keep_days,
        "cutoff": cutoff.isoformat(),
        "archive_dir": str(config.archive_dir),
        "rows": rows,
    }
    if not dry_run:
        out = config.archive_dir / SUMMARY_FILE
        out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "%s %d impressions and %d events older than %s (UTC)%s.",
        "Would move" if dry_run else "Moved",
        rows["impressions"],
        rows["events"],
        cutoff.isoformat(sep=" "),
        "" if dry_run else f" to {config.archive_dir}",
    )
    return summary


def read_archive(archive_dir: Path | str, name: str) -> pl.DataFrame:
    """Every archived row of one table (``impressions`` or ``events``), in ``id`` order."""
    if name not in COLUMNS:
        raise ValueError(f"Unknown table {name!r}: use one of {sorted(COLUMNS)}")
    folder = Path(archive_dir) / name
    if not any(folder.glob(PART_GLOB)):
        return pl.DataFrame(schema=COLUMNS[name])
    # `unique` drops the copies a re-run after a crash could leave (same rows, same ids).
    return (
        pl.read_parquet(folder / PART_GLOB, schema=COLUMNS[name])
        .unique("id", keep="first")
        .sort("id")
    )
