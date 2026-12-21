"""`make db-backup` / `make db-restore`: a backup of a seeded MySQL restores to the same tables.

The round trip needs a MySQL server (``SHELFSENSE_TEST_DATABASE_URL``, see ``conftest.py``)
and the ``mysqldump`` + ``mysql`` programs. In CI (``SHELFSENSE_REQUIRE_MYSQL``) missing
programs fail the test instead of skipping it.
"""

from __future__ import annotations

import datetime as dt
import gzip
import os
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine, create_engine, insert, make_url, select, text
from typer.testing import CliRunner

from shelfsense.cli import app as cli_app
from shelfsense.db import DatabaseError
from shelfsense.db.backup import (
    Connection,
    backup_database,
    backup_name,
    list_backups,
    restore_database,
    table_fingerprint,
)
from shelfsense.db.models import Impression, Product
from shelfsense.db.seed import SeedConfig, seed_database

REPO_ROOT = Path(__file__).resolve().parents[2]
SEED = SeedConfig(demo_customers=2, demo_names=("A", "B"), price_scale=590, batch_size=500)
T0 = dt.datetime(2026, 12, 21, 9, 30, 0)

# ------------------------------------------------------------------ no MySQL needed


def test_connection_from_url() -> None:
    db = Connection.from_url("mysql+pymysql://app:s3cret@db.local:3307/shop")
    assert db == Connection("db.local", 3307, "app", "s3cret", "shop")
    # The password goes in the environment, never on the command line.
    assert all("s3cret" not in arg for arg in db.args(local=True))
    assert db.env()["MYSQL_PWD"] == "s3cret"
    # Inside the MySQL container the URL's host and port mean nothing.
    assert db.args(local=False) == ["--user=app"]


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("sqlite:///x.db", "MySQL"),
        ("mysql+pymysql://root:root@127.0.0.1:3306", "no database name"),
    ],
)
def test_bad_urls_are_refused(url: str, message: str) -> None:
    with pytest.raises(DatabaseError, match=message):
        Connection.from_url(url)


def test_backup_names_sort_by_time(tmp_path: Path) -> None:
    older = backup_name(dt.datetime(2026, 1, 2, 3, 4, 5, tzinfo=dt.UTC))
    newer = backup_name(dt.datetime(2026, 12, 2, 3, 4, 5, tzinfo=dt.UTC))
    assert older == "shelfsense-20260102T030405Z.sql.gz"
    for name in (newer, older, "notes.txt", older + ".partial"):
        (tmp_path / name).write_bytes(b"")
    assert [p.name for p in list_backups(tmp_path)] == [older, newer]


def test_a_missing_program_says_how_to_get_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(DatabaseError, match="DB_CLIENT"):
        backup_database("mysql+pymysql://u:p@127.0.0.1:1/db", tmp_path)


def test_restore_needs_yes(tmp_path: Path) -> None:
    result = CliRunner().invoke(cli_app, ["restore-db", str(tmp_path / "x.sql.gz")])
    assert result.exit_code == 1


# ------------------------------------------------------------------ the round trip


@pytest.fixture
def tools() -> None:
    missing = [name for name in ("mysqldump", "mysql") if shutil.which(name) is None]
    if missing:
        if os.environ.get("SHELFSENSE_REQUIRE_MYSQL"):
            pytest.fail(f"SHELFSENSE_REQUIRE_MYSQL is set, but {missing} are not installed")
        pytest.skip(f"{missing} not installed")


@pytest.fixture
def seeded(migrated: Engine, sample_processed: Path) -> Engine:
    """`make seed-db` on the made-up sample, plus a few logged impressions."""
    seed_database(migrated, sample_processed, SEED, REPO_ROOT / "alembic.ini")
    with migrated.connect() as connection:
        product = connection.execute(select(Product.id).limit(1)).scalar_one()
    with migrated.begin() as connection:
        connection.execute(
            insert(Impression),
            [
                {
                    "request_id": str(uuid.uuid4()),
                    "product_id": product,
                    "rank": 1,
                    "score": 0.25 * i,
                    "propensity": 1.0,
                    "is_exploration": i % 2 == 0,
                    "policy_version": "linucb:v1",
                    "ts": T0 + dt.timedelta(minutes=i),
                }
                for i in range(20)
            ],
        )
    return migrated


@pytest.fixture
def empty_database(server_url: str) -> Iterator[Engine]:
    """A second, empty database to restore into (dropped afterwards)."""
    name = f"shelfsense_restore_{uuid.uuid4().hex[:12]}"
    admin = create_engine(server_url)
    with admin.begin() as connection:
        connection.execute(text(f"CREATE DATABASE `{name}`"))
    engine = create_engine(make_url(server_url).set(database=name))
    try:
        yield engine
    finally:
        engine.dispose()
        with admin.begin() as connection:
            connection.execute(text(f"DROP DATABASE IF EXISTS `{name}`"))
        admin.dispose()


def _url(engine: Engine) -> str:
    return engine.url.render_as_string(hide_password=False)


@pytest.mark.usefixtures("tools")
def test_backup_restores_to_identical_tables(
    seeded: Engine, empty_database: Engine, tmp_path: Path
) -> None:
    path = backup_database(_url(seeded), tmp_path, now=dt.datetime(2026, 12, 21, tzinfo=dt.UTC))
    assert path.name == "shelfsense-20261221T000000Z.sql.gz"
    with gzip.open(path, "rt", encoding="utf-8") as dump:
        assert "-- Dump completed" in dump.read()

    restore_database(_url(empty_database), path)

    before, after = table_fingerprint(seeded), table_fingerprint(empty_database)
    assert after == before
    assert before["impressions"][0] == 20
    assert "alembic_version" in after  # the restored database knows its migrations


@pytest.mark.usefixtures("tools")
def test_restore_replaces_changed_rows(
    seeded: Engine, empty_database: Engine, tmp_path: Path
) -> None:
    path = backup_database(_url(seeded), tmp_path)
    before = table_fingerprint(seeded)
    with seeded.begin() as connection:
        connection.execute(text("DELETE FROM impressions"))
    assert table_fingerprint(seeded) != before

    restore_database(_url(seeded), path)
    assert table_fingerprint(seeded) == before


@pytest.mark.usefixtures("tools")
def test_only_the_newest_backups_are_kept(seeded: Engine, tmp_path: Path) -> None:
    for day in (1, 2, 3):
        backup_database(
            _url(seeded), tmp_path, keep=2, now=dt.datetime(2026, 12, day, tzinfo=dt.UTC)
        )
    names = [p.name for p in list_backups(tmp_path)]
    assert names == ["shelfsense-20261202T000000Z.sql.gz", "shelfsense-20261203T000000Z.sql.gz"]


@pytest.mark.usefixtures("tools")
def test_a_failed_dump_leaves_no_backup(server_url: str, tmp_path: Path) -> None:
    url = make_url(server_url).set(database="no_such_database_here")
    with pytest.raises(DatabaseError, match="mysqldump failed"):
        backup_database(url.render_as_string(hide_password=False), tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.usefixtures("tools")
def test_cli_backup_then_restore(
    seeded: Engine, empty_database: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHELFSENSE_DATABASE_URL", _url(seeded))
    made = CliRunner().invoke(cli_app, ["backup-db", "--out-dir", str(tmp_path)])
    assert made.exit_code == 0, made.output
    (backup,) = list_backups(tmp_path)

    monkeypatch.setenv("SHELFSENSE_DATABASE_URL", _url(empty_database))
    restored = CliRunner().invoke(cli_app, ["restore-db", str(backup), "--yes"])
    assert restored.exit_code == 0, restored.output
    assert table_fingerprint(empty_database) == table_fingerprint(seeded)
