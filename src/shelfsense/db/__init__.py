"""MySQL, the online system of record (ADR-007): table models, connections and seeding.

    models.py   one SQLAlchemy class per table (design doc section 3.3)
    session.py  where the database is (``SHELFSENSE_DATABASE_URL``) and how to connect
    seed.py     load the catalogue and the customers from the Parquet files (``make seed-db``)

The tables themselves are created by the Alembic migrations in ``migrations/``
(``make db-migrate``), never by ``create_all()``. That way every change to the schema is
a numbered, reversible step that runs the same way on every database.

This file stays tiny on purpose: the CLI imports it on every command.
"""

from pathlib import Path
from typing import Final

DEFAULT_CONFIG: Final = Path("configs/db.yaml")


class DatabaseError(RuntimeError):
    """The database is unreachable, not migrated, or the seed input is unusable."""
