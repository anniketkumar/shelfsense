"""Tests for the raw-data fingerprint written by ingest (shelfsense.data.snapshot)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from shelfsense.data.snapshot import (
    SNAPSHOT_FILE,
    SnapshotError,
    combined_sha256,
    read_raw_snapshot,
    sha256_file,
    write_raw_snapshot,
)


def make_raw(raw: Path) -> Path:
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "a.csv").write_text("id\n1\n")
    (raw / "b.csv").write_text("id\n2\n")
    return raw


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "x.bin"
    path.write_bytes(b"shelfsense" * 1000)
    assert sha256_file(path) == hashlib.sha256(b"shelfsense" * 1000).hexdigest()


def test_write_then_read_round_trip(tmp_path: Path) -> None:
    raw = make_raw(tmp_path / "raw")
    written = write_raw_snapshot(raw, tmp_path / "out", ["a.csv", "b.csv"])
    loaded = read_raw_snapshot(tmp_path / "out")
    assert loaded == written
    assert loaded.files["a.csv"] == {"bytes": 5, "sha256": sha256_file(raw / "a.csv")}
    assert len(loaded.snapshot_sha256) == 64


def test_same_files_give_byte_identical_snapshot(tmp_path: Path) -> None:
    raw = make_raw(tmp_path / "raw")
    write_raw_snapshot(raw, tmp_path / "one", ["a.csv", "b.csv"])
    write_raw_snapshot(raw, tmp_path / "two", ["b.csv", "a.csv"])  # order doesn't matter
    assert (tmp_path / "one" / SNAPSHOT_FILE).read_bytes() == (
        tmp_path / "two" / SNAPSHOT_FILE
    ).read_bytes()


def test_changing_one_byte_changes_the_snapshot(tmp_path: Path) -> None:
    raw = make_raw(tmp_path / "raw")
    before = write_raw_snapshot(raw, tmp_path / "out", ["a.csv", "b.csv"])
    (raw / "a.csv").write_text("id\n3\n")
    after = write_raw_snapshot(raw, tmp_path / "out", ["a.csv", "b.csv"])
    assert before.snapshot_sha256 != after.snapshot_sha256


def test_swapping_file_contents_changes_the_snapshot() -> None:
    files = {"a.csv": {"sha256": "1"}, "b.csv": {"sha256": "2"}}
    swapped = {"a.csv": {"sha256": "2"}, "b.csv": {"sha256": "1"}}
    assert combined_sha256(files) != combined_sha256(swapped)


def test_reingesting_one_table_keeps_the_others(tmp_path: Path) -> None:
    raw = make_raw(tmp_path / "raw")
    full = write_raw_snapshot(raw, tmp_path / "out", ["a.csv", "b.csv"])
    partial = write_raw_snapshot(raw, tmp_path / "out", ["a.csv"])
    assert partial == full


def test_missing_snapshot_says_how_to_fix(tmp_path: Path) -> None:
    with pytest.raises(SnapshotError, match="make ingest"):
        read_raw_snapshot(tmp_path)


def test_hand_edited_snapshot_is_rejected(tmp_path: Path) -> None:
    raw = make_raw(tmp_path / "raw")
    write_raw_snapshot(raw, tmp_path, ["a.csv"])
    path = tmp_path / SNAPSHOT_FILE
    payload = json.loads(path.read_text())
    payload["files"]["a.csv"]["sha256"] = "0" * 64
    path.write_text(json.dumps(payload))
    with pytest.raises(SnapshotError, match="edited by hand"):
        read_raw_snapshot(tmp_path)


def test_broken_snapshot_is_rejected(tmp_path: Path) -> None:
    (tmp_path / SNAPSHOT_FILE).write_text("{not json")
    with pytest.raises(SnapshotError, match="not a valid"):
        read_raw_snapshot(tmp_path)
