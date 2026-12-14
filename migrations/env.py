"""How Alembic connects to the database when it runs a migration.

Alembic runs this file for every command (``alembic upgrade head``, ``alembic downgrade
-1``, ``alembic check`` ...). It finds the database like the rest of ShelfSense does:
``$SHELFSENSE_DATABASE_URL``, or the local Docker MySQL (see ``shelfsense/db/session.py``).

Tests pass an open connection instead (``config.attributes["connection"]``), so they can
migrate a throwaway database without touching the environment.
"""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import Connection

from shelfsense.db.models import Base
from shelfsense.db.session import make_engine

config = context.config

# Logging settings from alembic.ini. Skipped when a test passes its own connection, so
# migrating inside pytest doesn't replace pytest's log handlers.
if config.config_file_name is not None and "connection" not in config.attributes:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# What `alembic check` and `alembic revision --autogenerate` compare the database with.
target_metadata = Base.metadata


def _migrate(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        # Also report a changed column type (for example String(64) -> String(100)).
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run the migrations on a live database connection."""
    connection = config.attributes.get("connection")
    if connection is not None:
        _migrate(connection)
        return
    engine = make_engine(config.get_main_option("sqlalchemy.url") or None)
    try:
        with engine.connect() as new_connection:
            _migrate(new_connection)
    finally:
        engine.dispose()


if context.is_offline_mode():
    # `alembic upgrade head --sql` would print SQL instead of running it. We always
    # migrate a real database, so this mode is not set up.
    raise SystemExit("Offline (--sql) mode is not supported. Run against a database.")
run_migrations_online()
