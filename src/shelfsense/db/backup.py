"""`make db-backup` and `make db-restore`: copy the whole MySQL database to a file and back.

A backup is MySQL's own ``mysqldump`` output: a long list of SQL statements
(``CREATE TABLE ...``, ``INSERT ...``) that rebuild every table, including
``alembic_version``, so a restored database knows which migrations it has. It is
gzip-compressed and named by the time it was taken::

    <out_dir>/shelfsense-20261221T093000Z.sql.gz

Only the newest ``keep`` backups are kept; older ones are deleted after a new one is
complete.

Where ``mysqldump`` and ``mysql`` come from: by default the ones installed on this
computer. ``client`` runs them somewhere else instead, usually inside the MySQL container
of ``make db-up`` (so nothing extra needs installing)::

    docker compose -f docker/docker-compose.yml exec -T -e MYSQL_PWD mysql

The password is never put on the command line (other users of the computer could see it
in the process list): it is handed over in the ``MYSQL_PWD`` environment variable, and
``-e MYSQL_PWD`` passes that variable into the container. With a ``client`` command the
tools talk to the server inside that container, whatever port the URL names.

How a dump stays consistent while the API keeps writing: ``--single-transaction`` reads
every table as it was at one moment, without locking them (all tables are InnoDB).

A dump is checked before it counts as a backup: ``mysqldump`` must exit with 0 and the
file must end with the ``-- Dump completed`` line it writes last. It is written to a
``.partial`` file first and only renamed once both checks pass.
"""

from __future__ import annotations

import datetime as dt
import gzip
import logging
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Final

from sqlalchemy import URL, Engine, make_url, text

from shelfsense.db import DatabaseError

logger = logging.getLogger(__name__)

DEFAULT_BACKUP_DIR: Final = Path("data/backups")
DEFAULT_KEEP: Final = 7
PREFIX: Final = "shelfsense-"
SUFFIX: Final = ".sql.gz"
DONE_MARKER: Final = b"-- Dump completed"
_STAMP = "%Y%m%dT%H%M%SZ"
_NAME = re.compile(rf"^{PREFIX}\d{{8}}T\d{{6}}Z{re.escape(SUFFIX)}$")
_COPY_BYTES: Final = 1 << 20

#: mysqldump options, and why:
DUMP_OPTIONS: Final = (
    "--single-transaction",  # one consistent snapshot, no table locks (InnoDB)
    "--quick",  # stream rows one by one instead of loading a whole table into memory
    "--no-tablespaces",  # tablespace info needs the PROCESS privilege; not needed here
    "--set-gtid-purged=OFF",  # no replication info in the file (replication is out of scope)
    "--default-character-set=utf8mb4",
    "--hex-blob",  # any binary column as hex, so the file stays plain text
)


@dataclass(frozen=True)
class Connection:
    """The parts of a SQLAlchemy URL the MySQL command-line tools need."""

    host: str
    port: int
    user: str
    password: str
    database: str

    @classmethod
    def from_url(cls, url: str | URL) -> Connection:
        parsed = make_url(url)
        if parsed.get_backend_name() != "mysql":
            raise DatabaseError(f"Backups need a MySQL database, got {parsed.drivername!r}")
        if not parsed.database:
            raise DatabaseError("The database URL has no database name at the end")
        return cls(
            host=parsed.host or "127.0.0.1",
            port=parsed.port or 3306,
            user=parsed.username or "root",
            password=parsed.password or "",
            database=parsed.database,
        )

    def args(self, *, local: bool) -> list[str]:
        """Login options. ``local=False``: the tools run inside the MySQL container (a
        ``client`` command), so they use that container's own server and skip host + port
        (the URL's port is the one on this computer, which can differ from the container's).
        """
        if not local:
            return [f"--user={self.user}"]
        # --protocol=TCP: "localhost" would otherwise mean a socket file, not the port.
        return [
            f"--host={self.host}",
            f"--port={self.port}",
            f"--user={self.user}",
            "--protocol=TCP",
        ]

    def env(self) -> dict[str, str]:
        return {**os.environ, "MYSQL_PWD": self.password}


def _command(client: str | None, program: str, args: Sequence[str]) -> list[str]:
    prefix = shlex.split(client) if client else []
    if not prefix and shutil.which(program) is None:
        raise DatabaseError(
            f"`{program}` was not found. Install the MySQL client tools, or run it inside the "
            "MySQL container: make db-backup DB_CLIENT='docker compose -f "
            "docker/docker-compose.yml exec -T -e MYSQL_PWD mysql'"
        )
    return [*prefix, program, *args]


def backup_name(now: dt.datetime | None = None) -> str:
    """``shelfsense-<UTC time>.sql.gz``; names sort oldest to newest."""
    moment = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
    return f"{PREFIX}{moment.strftime(_STAMP)}{SUFFIX}"


def list_backups(out_dir: Path | str) -> list[Path]:
    """The backups in ``out_dir``, oldest first."""
    folder = Path(out_dir)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if _NAME.match(p.name))


def _read(messages: IO[bytes]) -> str:
    messages.seek(0)
    return messages.read().decode(errors="replace").strip()


def _ends_with_marker(path: Path) -> bool:
    with gzip.open(path, "rb") as stream:
        tail = b""
        while chunk := stream.read(_COPY_BYTES):
            tail = (tail + chunk)[-4096:]
    return DONE_MARKER in tail


def backup_database(
    url: str | URL,
    out_dir: Path | str = DEFAULT_BACKUP_DIR,
    *,
    keep: int = DEFAULT_KEEP,
    client: str | None = None,
    now: dt.datetime | None = None,
) -> Path:
    """Dump the database at ``url`` to ``out_dir`` and keep the newest ``keep`` backups.

    Returns the new backup's path.
    """
    if keep < 1:
        raise DatabaseError("keep must be 1 or more")
    db = Connection.from_url(url)
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / backup_name(now)
    partial = path.with_name(path.name + ".partial")
    command = _command(
        client, "mysqldump", [*db.args(local=not client), *DUMP_OPTIONS, db.database]
    )

    logger.info("Dumping %s on %s:%d to %s ...", db.database, db.host, db.port, path)
    # Messages go to a temporary file, not a pipe: a full pipe would make mysqldump wait.
    with gzip.open(partial, "wb") as out, tempfile.TemporaryFile() as messages:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=messages, env=db.env())
        assert process.stdout is not None
        shutil.copyfileobj(process.stdout, out, _COPY_BYTES)
        code = process.wait()
        errors = _read(messages)
    if code != 0 or not _ends_with_marker(partial):
        partial.unlink(missing_ok=True)
        raise DatabaseError(
            f"mysqldump failed (exit code {code}); no backup was written. {errors}".strip()
        )
    partial.replace(path)
    size_mb = path.stat().st_size / 1e6
    logger.info("Backup written: %s (%.1f MB).", path, size_mb)

    for old in list_backups(folder)[:-keep]:
        old.unlink()
        logger.info("Deleted old backup %s (keeping the newest %d).", old.name, keep)
    return path


def restore_database(url: str | URL, backup: Path | str, *, client: str | None = None) -> None:
    """Load ``backup`` into the database at ``url``, replacing the tables it contains.

    The database must exist (``make db-up`` creates it). Every table in the backup is
    dropped and rebuilt; a table that is not in the backup is left alone.
    """
    path = Path(backup)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. List the backups in {path.parent}.")
    db = Connection.from_url(url)
    command = _command(
        client,
        "mysql",
        [*db.args(local=not client), "--default-character-set=utf8mb4", db.database],
    )

    logger.info("Restoring %s into %s on %s:%d ...", path, db.database, db.host, db.port)
    with gzip.open(path, "rb") as dump, tempfile.TemporaryFile() as messages:
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=messages, env=db.env()
        )
        assert process.stdin is not None
        try:
            shutil.copyfileobj(dump, process.stdin, _COPY_BYTES)
        except BrokenPipeError:
            pass  # mysql stopped early; its exit code and message say why
        finally:
            process.stdin.close()
        code = process.wait()
        errors = _read(messages)
    if code != 0:
        raise DatabaseError(f"mysql failed (exit code {code}) while restoring {path}. {errors}")
    logger.info("Restored %s into %s.", path.name, db.database)


def table_fingerprint(engine: Engine) -> dict[str, tuple[int, int]]:
    """``{table: (row count, CHECKSUM TABLE)}`` for every table, to compare two databases."""
    with engine.connect() as connection:
        names = [row[0] for row in connection.execute(text("SHOW TABLES"))]
        result = {}
        for name in sorted(names):
            count = connection.execute(text(f"SELECT COUNT(*) FROM `{name}`")).scalar_one()
            checksum = connection.execute(text(f"CHECKSUM TABLE `{name}`")).one()[1]
            result[name] = (int(count), int(checksum or 0))
    return result
