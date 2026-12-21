"""MySQL, the online system of record (ADR-007): table models, connections and seeding.

    models.py   one SQLAlchemy class per table (design doc section 3.3)
    session.py  where the database is (``SHELFSENSE_DATABASE_URL``) and how to connect
    seed.py     load the catalogue and the customers from the Parquet files (``make seed-db``)
    export.py   copy the impression + event logs to Parquet for OPE (``make export-logs``)
    retention.py  move logs older than N days out of MySQL into Parquet (``make db-retention``)
    backup.py   dump the database to a file and load it back (``make db-backup``/``db-restore``)

The tables themselves are created by the Alembic migrations in ``migrations/``
(``make db-migrate``), never by ``create_all()``. That way every change to the schema is
a numbered, reversible step that runs the same way on every database.

This file stays tiny on purpose: the CLI imports it on every command.
"""

from pathlib import Path
from typing import Final

DEFAULT_CONFIG: Final = Path("configs/db.yaml")


class DatabaseError(RuntimeError):
    """The database is unreachable or not migrated, or a seed, backup or retention step failed."""
