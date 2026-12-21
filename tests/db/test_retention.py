"""`make db-retention`: config checks (no MySQL needed) and the job itself on a seeded MySQL.

The MySQL tests are skipped without ``SHELFSENSE_TEST_DATABASE_URL`` (see ``conftest.py``).
"""

from __future__ import annotations

import datetime as dt
import json
import uuid
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import sqlalchemy
from sqlalchemy import Engine, func, insert, select
from typer.testing import CliRunner

from shelfsense.cli import app as cli_app
from shelfsense.db import DatabaseError
from shelfsense.db.export import COLUMNS, export_logs, read_export
from shelfsense.db.models import Event, Impression, Product
from shelfsense.db.retention import (
    RetentionConfig,
    archive_old_logs,
    count_old_rows,
    cutoff_for,
    load_config,
    read_archive,
)
from shelfsense.db.seed import SeedConfig, seed_database

REPO_ROOT = Path(__file__).resolve().parents[2]
# The log is made relative to the real time, so the CLI (which uses the real time) agrees.
NOW = dt.datetime.now(dt.UTC).replace(tzinfo=None, microsecond=0)
KEEP_DAYS = 30
SEED = SeedConfig(demo_customers=2, demo_names=("A", "B"), price_scale=590, batch_size=500)


# ------------------------------------------------------------------ config (no MySQL)


def test_repo_config_loads() -> None:
    config = load_config(REPO_ROOT / "configs" / "db.yaml")
    assert config.keep_days >= 30  # the admin console shows up to 30 days
    assert config.chunk_rows >= 1


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"keep_days": 0}, "keep_days"),
        ({"chunk_rows": 0}, "chunk_rows"),
        ({"extra": 1}, "exactly the keys"),
    ],
)
def test_bad_config_is_refused(changes: dict[str, Any], message: str) -> None:
    section = {"keep_days": 90, "archive_dir": "x", "chunk_rows": 10, **changes}
    with pytest.raises(DatabaseError, match=message):
        RetentionConfig.from_mapping(section)


def test_cutoff_is_keep_days_before_now_in_utc() -> None:
    singapore = dt.timezone(dt.timedelta(hours=8))
    now = dt.datetime(2026, 12, 21, 20, 0, tzinfo=singapore)  # 12:00 UTC
    assert cutoff_for(30, now) == dt.datetime(2026, 11, 21, 12, 0)


def test_read_archive_of_nothing_is_empty(tmp_path: Path) -> None:
    frame = read_archive(tmp_path, "events")
    assert frame.height == 0
    assert frame.schema == pl.Schema(COLUMNS["events"])


# ------------------------------------------------------------------ the job, on MySQL


@pytest.fixture
def seeded(migrated: Engine, sample_processed: Path) -> Engine:
    """The made-up sample's catalogue + customers (`make seed-db`), and a log with
    one list per day for 60 days: 3 impressions and 2 events each."""
    seed_database(migrated, sample_processed, SEED, REPO_ROOT / "alembic.ini")
    with migrated.connect() as connection:
        products = connection.execute(select(Product.id).limit(3)).scalars().all()
    impressions, events = [], []
    for day in range(60):
        ts = NOW - dt.timedelta(days=day, hours=1)
        request = str(uuid.uuid4())
        for rank, product in enumerate(products, start=1):
            impressions.append(
                {
                    "request_id": request,
                    "product_id": product,
                    "rank": rank,
                    "score": 0.5,
                    "propensity": 0.9,
                    "is_exploration": rank == 3,
                    "policy_version": "linucb:v1",
                    "ts": ts,
                }
            )
        events += [
            {"request_id": request, "product_id": products[0], "type": "click", "ts": ts},
            {"request_id": request, "product_id": products[0], "type": "add_to_cart", "ts": ts},
        ]
    # Newest first, so ids and times run in opposite directions (the job must not care).
    with migrated.begin() as connection:
        connection.execute(insert(Impression), impressions)
        connection.execute(insert(Event), events)
    return migrated


def _config(tmp_path: Path, chunk_rows: int = 7) -> RetentionConfig:
    return RetentionConfig(
        keep_days=KEEP_DAYS, archive_dir=tmp_path / "archive", chunk_rows=chunk_rows
    )


def _count(engine: Engine, table: type[Impression] | type[Event]) -> int:
    with engine.connect() as connection:
        return int(connection.execute(select(func.count()).select_from(table)).scalar_one())


def _old_rows(tmp_path: Path, engine: Engine, name: str) -> pl.DataFrame:
    """What the archive must hold: the rows before the cutoff, as `export-logs` sees them."""
    export_logs(engine, tmp_path / "before", until=cutoff_for(KEEP_DAYS, NOW))
    return read_export(tmp_path / "before", name).sort("id")


def test_old_rows_move_to_parquet_and_new_rows_stay(seeded: Engine, tmp_path: Path) -> None:
    expected = {name: _old_rows(tmp_path, seeded, name) for name in COLUMNS}
    # Days 0..29 stay (their ts is after the cutoff), days 30..59 move.
    assert expected["impressions"].height == 30 * 3
    assert expected["events"].height == 30 * 2

    summary = archive_old_logs(seeded, _config(tmp_path), now=NOW)

    assert summary["rows"] == {"impressions": 90, "events": 60}
    assert _count(seeded, Impression) == 90
    assert _count(seeded, Event) == 60
    assert count_old_rows(seeded, cutoff_for(KEEP_DAYS, NOW)) == {"impressions": 0, "events": 0}
    for name in COLUMNS:
        assert read_archive(tmp_path / "archive", name).equals(expected[name])
    saved = json.loads((tmp_path / "archive" / "retention.json").read_text())
    assert saved["rows"] == summary["rows"]
    assert saved["cutoff"] == (NOW - dt.timedelta(days=KEEP_DAYS)).isoformat()
    # 90 impressions in chunks of 7 -> 13 files, named by their id range.
    assert len(list((tmp_path / "archive" / "impressions").glob("part-*.parquet"))) == 13


def test_running_again_moves_nothing(seeded: Engine, tmp_path: Path) -> None:
    archive_old_logs(seeded, _config(tmp_path), now=NOW)
    again = archive_old_logs(seeded, _config(tmp_path), now=NOW)
    assert again["rows"] == {"impressions": 0, "events": 0}
    assert read_archive(tmp_path / "archive", "impressions").height == 90


def test_dry_run_only_counts(seeded: Engine, tmp_path: Path) -> None:
    summary = archive_old_logs(seeded, _config(tmp_path), now=NOW, dry_run=True)
    assert summary["rows"] == {"impressions": 90, "events": 60}
    assert _count(seeded, Impression) == 180
    assert not (tmp_path / "archive").exists()


def test_a_crash_before_the_delete_loses_and_doubles_nothing(
    seeded: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shelfsense.db.retention as retention

    calls = {"n": 0}
    real_delete = sqlalchemy.delete

    def failing_delete(table: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 3:  # the third chunk's file is written, then the job "crashes"
            raise RuntimeError("power cut")
        return real_delete(table)

    monkeypatch.setattr(retention, "delete", failing_delete)
    with pytest.raises(RuntimeError, match="power cut"):
        archive_old_logs(seeded, _config(tmp_path), now=NOW)
    monkeypatch.setattr(retention, "delete", real_delete)
    assert _count(seeded, Impression) == 180 - 2 * 7  # only two chunks were deleted

    # A re-run with another chunk size writes the third chunk's rows again, in other files.
    archive_old_logs(seeded, _config(tmp_path, chunk_rows=10), now=NOW)
    archived = read_archive(tmp_path / "archive", "impressions")
    assert archived.height == 90
    assert archived["id"].is_unique().all()
    assert _count(seeded, Impression) == 90


def test_cli_archives_with_keep_days_from_the_command_line(
    seeded: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "db.yaml"
    config.write_text(
        f"retention:\n  keep_days: 1000\n  archive_dir: {tmp_path / 'archive'}\n  chunk_rows: 50\n"
    )
    monkeypatch.setenv("SHELFSENSE_DATABASE_URL", seeded.url.render_as_string(hide_password=False))

    dry = CliRunner().invoke(cli_app, ["db-retention", "--config", str(config), "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert _count(seeded, Impression) == 180  # keep_days 1000: nothing is that old

    result = CliRunner().invoke(
        cli_app, ["db-retention", "--config", str(config), "--keep-days", str(KEEP_DAYS)]
    )
    assert result.exit_code == 0, result.output
    assert _count(seeded, Impression) == 90
    assert read_archive(tmp_path / "archive", "events").height == 60
