"""Where the database is, and how to open a connection to it.

The address comes from the environment variable ``SHELFSENSE_DATABASE_URL``, in
SQLAlchemy's URL format::

    mysql+pymysql://<user>:<password>@<host>:<port>/<database>

``mysql+pymysql`` means "MySQL, spoken through the PyMySQL driver" (a pure-Python driver,
so nothing needs compiling on Windows, macOS or Linux).

If the variable is not set, the URL of the MySQL container in
``docker/docker-compose.yml`` is used. Its password is a local-only default: never use it
for a database that other computers can reach.
"""

from __future__ import annotations

import os
from typing import Final

from sqlalchemy import Engine, create_engine

DATABASE_URL_ENV: Final = "SHELFSENSE_DATABASE_URL"
DEFAULT_DATABASE_URL: Final = "mysql+pymysql://shelfsense:shelfsense@127.0.0.1:3306/shelfsense"


def database_url() -> str:
    """The database URL from ``SHELFSENSE_DATABASE_URL``, or the local Docker default."""
    return os.environ.get(DATABASE_URL_ENV) or DEFAULT_DATABASE_URL


def make_engine(url: str | None = None) -> Engine:
    """An engine (SQLAlchemy's connection pool) for ``url`` or :func:`database_url`.

    ``pool_pre_ping`` tests a pooled connection before reusing it, so a MySQL restart
    doesn't break the next query. ``pool_recycle`` replaces connections after an hour,
    before MySQL's own idle timeout (8 hours by default) closes them.
    """
    return create_engine(url or database_url(), pool_pre_ping=True, pool_recycle=3600)
