"""Fingerprint the raw H&M CSVs, so every result can be traced back to its exact data.

A *hash* (here SHA-256) turns a file into a 64-character code. Change one byte of the
file and the code changes completely, so two equal codes mean two identical files.

``shelfsense ingest`` hashes each raw CSV it reads and writes the codes next to the
Parquet files, in ``<processed_dir>/raw_snapshot.json``::

    {
      "files": {
        "articles.csv": {"bytes": 36127865, "sha256": "…"},
        …
      },
      "snapshot_sha256": "…"
    }

``snapshot_sha256`` is one code for all the files together. MLflow records it on every
run (``shelfsense.tracking``), so two runs with the same code were trained on the same
raw data. The file is written at ingest time, not at training time, because training
reads the Parquet files: the code then describes the CSVs that *made* those files,
even if the CSVs have changed or been deleted since.

The file has no timestamps, so running ingest twice on the same CSVs writes the same
file byte for byte.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

SNAPSHOT_FILE: Final = "raw_snapshot.json"
_CHUNK_BYTES: Final = 8 * 1024 * 1024  # Read 8 MB at a time, so a 3 GB file never sits in memory.


class SnapshotError(Exception):
    """The snapshot file is missing or broken."""


@dataclass(frozen=True)
class RawSnapshot:
    """The fingerprint of the raw CSVs behind one processed folder."""

    files: Mapping[str, Mapping[str, int | str]]
    snapshot_sha256: str


def sha256_file(path: Path) -> str:
    """SHA-256 of one file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def combined_sha256(files: Mapping[str, Mapping[str, int | str]]) -> str:
    """One code for many files: the SHA-256 of their sorted names and codes.

    Sorting means the order the files were hashed in doesn't matter. The file names are
    part of it, so swapping the contents of two files changes the code.
    """
    lines = "".join(f"{name}\t{files[name]['sha256']}\n" for name in sorted(files))
    return hashlib.sha256(lines.encode()).hexdigest()


def write_raw_snapshot(raw_dir: Path, out_dir: Path, csv_names: Iterable[str]) -> RawSnapshot:
    """Hash ``csv_names`` in ``raw_dir`` and save the result in ``out_dir``.

    If the snapshot file already exists (for example when only one table is
    re-ingested), the other files' entries are kept and only these are replaced.
    """
    path = out_dir / SNAPSHOT_FILE
    files: dict[str, Mapping[str, int | str]] = (
        dict(read_raw_snapshot(out_dir).files) if path.is_file() else {}
    )
    for name in csv_names:
        csv = raw_dir / name
        files[name] = {"bytes": csv.stat().st_size, "sha256": sha256_file(csv)}

    snapshot = RawSnapshot(files=files, snapshot_sha256=combined_sha256(files))
    payload = {
        "files": {name: dict(files[name]) for name in sorted(files)},
        "snapshot_sha256": snapshot.snapshot_sha256,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)  # Atomic, like the Parquet files.
    return snapshot


def read_raw_snapshot(processed_dir: Path) -> RawSnapshot:
    """Load ``<processed_dir>/raw_snapshot.json`` and check it is not corrupted."""
    path = processed_dir / SNAPSHOT_FILE
    if not path.is_file():
        raise SnapshotError(
            f"{path} not found. It is written by `make ingest` / `make data`. Re-run one of "
            "them so the raw-data hash can be recorded."
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        files = payload["files"]
        stored = payload["snapshot_sha256"]
        expected = combined_sha256(files)
    except (ValueError, KeyError, TypeError) as error:
        raise SnapshotError(f"{path} is not a valid snapshot file: {error}") from error
    if stored != expected:
        raise SnapshotError(f"{path} was edited by hand: its snapshot_sha256 doesn't match.")
    return RawSnapshot(files=files, snapshot_sha256=stored)
