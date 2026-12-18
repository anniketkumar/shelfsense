"""Fixtures for the database tests.

Most tests here need a real MySQL server. They run when ``SHELFSENSE_TEST_DATABASE_URL``
points at one, with a user that may create databases, for example::

    SHELFSENSE_TEST_DATABASE_URL=mysql+pymysql://root:root@127.0.0.1:3306

(no database name at the end). CI sets it in the ``mysql-migrations`` job, next to a MySQL service
container. Without it, those tests are skipped. Each test gets its own new, empty
database, which is dropped afterwards, so tests never see each other's rows.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, create_engine, make_url, text

from shelfsense.data.ingest import ingest_all

TEST_URL_ENV = "SHELFSENSE_TEST_DATABASE_URL"
# Set in CI's mysql job, so a missing URL fails the job instead of quietly skipping.
REQUIRE_ENV = "SHELFSENSE_REQUIRE_MYSQL"
REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC_INI = REPO_ROOT / "alembic.ini"
SAMPLE_RAW = REPO_ROOT / "tests" / "fixtures" / "hm_sample"


@pytest.fixture(scope="session")
def server_url() -> str:
    url = os.environ.get(TEST_URL_ENV)
    if not url:
        if os.environ.get(REQUIRE_ENV):
            pytest.fail(f"{REQUIRE_ENV} is set, but {TEST_URL_ENV} is not")
        pytest.skip(f"{TEST_URL_ENV} is not set: no MySQL server to test against")
    return url


@pytest.fixture
def engine(server_url: str) -> Iterator[Engine]:
    """An engine for a brand-new, empty database; the database is dropped afterwards."""
    name = f"shelfsense_test_{uuid.uuid4().hex[:12]}"
    admin = create_engine(server_url)
    with admin.begin() as connection:
        connection.execute(text(f"CREATE DATABASE `{name}`"))
    test_engine = create_engine(make_url(server_url).set(database=name))
    try:
        yield test_engine
    finally:
        test_engine.dispose()
        with admin.begin() as connection:
            connection.execute(text(f"DROP DATABASE IF EXISTS `{name}`"))
        admin.dispose()


RunAlembic = Callable[[Engine, str, str], None]


def _run_alembic(engine: Engine, action: str, revision: str) -> None:
    config = Config(str(ALEMBIC_INI))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        getattr(command, action)(config, revision)


@pytest.fixture
def run_alembic() -> RunAlembic:
    """``run_alembic(engine, "upgrade" or "downgrade", revision)``, like the alembic command."""
    return _run_alembic


@pytest.fixture
def head_revision() -> str | None:
    """The newest migration's revision id."""
    return ScriptDirectory.from_config(Config(str(ALEMBIC_INI))).get_current_head()


@pytest.fixture
def migrated(engine: Engine) -> Engine:
    """``engine`` after ``alembic upgrade head``."""
    _run_alembic(engine, "upgrade", "head")
    return engine


@pytest.fixture(scope="session")
def sample_processed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The made-up H&M sample, ingested to Parquet (what `make data-sample` writes)."""
    out = tmp_path_factory.mktemp("processed")
    ingest_all(SAMPLE_RAW, out)
    return out
