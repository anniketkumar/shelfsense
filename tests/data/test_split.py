"""Tests for src/shelfsense/data/split.py.

The most important test is ``test_no_val_or_test_row_precedes_its_boundary``: it
proves that the model can never train on (or tune with) a purchase from the future.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from shelfsense.cli import app
from shelfsense.data import split
from shelfsense.data.split import SplitConfig, SplitError

REPO_ROOT = Path(__file__).resolve().parents[2]
FIRST = dt.date(2020, 7, 1)
LAST = dt.date(2020, 9, 22)  # Same last day as the real H&M file (a Tuesday).


def make_transactions(first: dt.date = FIRST, last: dt.date = LAST) -> pl.DataFrame:
    """Two purchases per day, by two customers, in the shape ingest writes."""
    days = pl.date_range(first, last, eager=True)
    n = len(days)
    return pl.DataFrame(
        {
            "t_dat": pl.concat([days, days]).sort(),
            "customer_id": ["a" * 64, "b" * 64] * n,
            "article_id": [f"{i:010d}" for i in range(2 * n)],
            "price": pl.Series([0.05] * (2 * n), dtype=pl.Float32),
            "sales_channel_id": pl.Series([2, 1] * n, dtype=pl.Int8),
            "quantity": pl.Series([1] * (2 * n), dtype=pl.UInt16),
        }
    )


@pytest.fixture
def processed(tmp_path: Path) -> Path:
    folder = tmp_path / "processed"
    folder.mkdir()
    make_transactions().write_parquet(folder / "transactions.parquet")
    return folder


def read(processed: Path, name: str) -> pl.DataFrame:
    return pl.read_parquet(processed / "split" / f"{name}.parquet")


# ------------------------------------------------------------------ boundaries


def test_boundaries_for_the_real_hm_dates() -> None:
    b = split.compute_boundaries(SplitConfig(), LAST)
    assert (b.test_start, b.test_end) == (dt.date(2020, 9, 16), dt.date(2020, 9, 22))
    assert (b.val_start, b.val_end) == (dt.date(2020, 9, 9), dt.date(2020, 9, 15))
    assert (b.train_start, b.train_end) == (None, dt.date(2020, 9, 8))


def test_boundaries_follow_the_config() -> None:
    config = SplitConfig(days_per_week=3, val_weeks=2, test_weeks=1, train_weeks=1)
    b = split.compute_boundaries(config, dt.date(2020, 1, 31))
    assert (b.test_start, b.test_end) == (dt.date(2020, 1, 29), dt.date(2020, 1, 31))
    assert (b.val_start, b.val_end) == (dt.date(2020, 1, 23), dt.date(2020, 1, 28))
    assert (b.train_start, b.train_end) == (dt.date(2020, 1, 20), dt.date(2020, 1, 22))


# ------------------------------------------------------------------ the guarantee


@pytest.mark.parametrize(
    "config",
    [
        SplitConfig(),
        SplitConfig(days_per_week=1),
        SplitConfig(val_weeks=2, test_weeks=3),
        SplitConfig(days_per_week=5, train_weeks=4),
        SplitConfig(end_date=dt.date(2020, 8, 31)),
    ],
    ids=["default", "daily", "multi-week", "train-window", "end-date"],
)
def test_no_val_or_test_row_precedes_its_boundary(processed: Path, config: SplitConfig) -> None:
    summary = split.split_transactions(processed, config)
    b = summary.boundaries
    train, val, test = (read(processed, n)["t_dat"] for n in split.SPLIT_NAMES)

    # Nothing in val or test is earlier than its boundary...
    assert val.min() >= b.val_start  # type: ignore[operator]
    assert test.min() >= b.test_start  # type: ignore[operator]
    # ...and every split is strictly in time order: train < val < test.
    assert train.max() < val.min()  # type: ignore[operator]
    assert val.max() < test.min()  # type: ignore[operator]
    assert test.max() <= b.test_end  # type: ignore[operator]
    # Each window holds exactly the expected number of days.
    assert val.n_unique() == config.days_per_week * config.val_weeks
    assert test.n_unique() == config.days_per_week * config.test_weeks


def test_every_row_lands_in_exactly_one_split(processed: Path) -> None:
    split.split_transactions(processed, SplitConfig())
    source = pl.read_parquet(processed / "transactions.parquet")
    combined = pl.concat([read(processed, n) for n in split.SPLIT_NAMES])
    assert combined.equals(source)  # Same rows, same order, same columns and types.


def test_leakage_check_catches_a_row_from_the_wrong_week(processed: Path) -> None:
    summary = split.split_transactions(processed, SplitConfig())
    val_path = processed / "split" / "val.parquet"
    early_row = read(processed, "train").tail(1)
    pl.concat([early_row, read(processed, "val")]).write_parquet(val_path)

    with pytest.raises(SplitError, match="val has a row on 2020-09-08, before its start"):
        split.check_no_leakage(processed / "split", summary.boundaries)


def test_leakage_check_catches_a_late_train_row(processed: Path) -> None:
    summary = split.split_transactions(processed, SplitConfig())
    train_path = processed / "split" / "train.parquet"
    pl.concat([read(processed, "train"), read(processed, "test")]).write_parquet(train_path)

    with pytest.raises(SplitError, match="train has a row on 2020-09-22, after its end"):
        split.check_no_leakage(processed / "split", summary.boundaries)


def test_leakage_check_catches_an_empty_split(processed: Path) -> None:
    summary = split.split_transactions(processed, SplitConfig())
    read(processed, "test").clear().write_parquet(processed / "split" / "test.parquet")

    with pytest.raises(SplitError, match="test is empty"):
        split.check_no_leakage(processed / "split", summary.boundaries)


# ------------------------------------------------------------------ outputs


def test_summary_counts_and_json(processed: Path) -> None:
    summary = split.split_transactions(processed, SplitConfig(train_weeks=2))
    assert summary.rows == {"train": 28, "val": 14, "test": 14}
    assert summary.customers == {"train": 2, "val": 2, "test": 2}
    assert summary.test_customers_seen_in_train == 2
    assert summary.test_articles_not_in_train == 14  # Every test article is new here.
    total = make_transactions().height
    assert summary.rows_before_train_start == total - 56

    saved = json.loads((processed / "split" / "split.json").read_text())
    assert saved["boundaries"]["val_start"] == "2020-09-09"
    assert saved["boundaries"]["train_start"] == "2020-08-26"
    assert saved["rows"] == summary.rows
    assert saved["config"]["train_weeks"] == 2


def test_reruns_write_identical_files(processed: Path) -> None:
    def fingerprints() -> dict[str, str]:
        return {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((processed / "split").iterdir())
        }

    split.split_transactions(processed, SplitConfig())
    first = fingerprints()
    split.split_transactions(processed, SplitConfig())
    assert fingerprints() == first
    assert sorted(first) == ["split.json", "test.parquet", "train.parquet", "val.parquet"]


# ------------------------------------------------------------------ errors


def test_missing_transactions_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make ingest"):
        split.split_transactions(tmp_path)


def test_empty_transactions_file(tmp_path: Path) -> None:
    make_transactions().clear().write_parquet(tmp_path / "transactions.parquet")
    with pytest.raises(SplitError, match="no rows"):
        split.split_transactions(tmp_path)


def test_end_date_after_the_data(processed: Path) -> None:
    with pytest.raises(SplitError, match="after the last day"):
        split.split_transactions(processed, SplitConfig(end_date=dt.date(2020, 9, 23)))


def test_not_enough_days_for_train(processed: Path) -> None:
    with pytest.raises(SplitError, match="No days left for train"):
        split.split_transactions(processed, SplitConfig(val_weeks=6, test_weeks=6))


# ------------------------------------------------------------------ config


def test_repo_config_loads_with_the_adr_defaults() -> None:
    assert split.load_config(REPO_ROOT / "configs" / "data.yaml") == SplitConfig()


def test_config_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "data.yaml"
    path.write_text("split:\n  days_per_week: 3\n  end_date: 2020-08-31\n  train_weeks: 10\n")
    assert split.load_config(path) == SplitConfig(
        days_per_week=3, end_date=dt.date(2020, 8, 31), train_weeks=10
    )
    path.write_text("split:\n  end_date: '2020-08-31'\n")
    assert split.load_config(path).end_date == dt.date(2020, 8, 31)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("other: 1\n", "no 'split:' section"),
        ("", "no 'split:' section"),
        ("split:\n  test_week: 1\n", "Unknown key"),
        ("split:\n  val_weeks: 0\n", "val_weeks must be"),
        ("split:\n  days_per_week: '7'\n", "days_per_week must be"),
        ("split:\n  test_weeks: true\n", "test_weeks must be"),
        ("split:\n  train_weeks: 0\n", "train_weeks must be"),
        ("split:\n  end_date: 22-09-2020\n", "YYYY-MM-DD"),
        ("split:\n  end_date: 20200922\n", "YYYY-MM-DD"),
    ],
)
def test_bad_config_is_rejected(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "data.yaml"
    path.write_text(text)
    with pytest.raises(SplitError, match=message):
        split.load_config(path)


def test_missing_config_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="repository root"):
        split.load_config(tmp_path / "nope.yaml")


# ------------------------------------------------------------------ command line


def test_command_line_run(processed: Path, tmp_path: Path) -> None:
    config = tmp_path / "data.yaml"
    config.write_text("split:\n  val_weeks: 2\n")
    args = ["split", "--processed-dir", str(processed), "--config", str(config)]
    code = CliRunner().invoke(app, args).exit_code
    assert code == 0
    saved = json.loads((processed / "split" / "split.json").read_text())
    assert saved["boundaries"]["val_start"] == "2020-09-02"


def test_command_line_reports_a_bad_split(processed: Path, tmp_path: Path) -> None:
    config = tmp_path / "data.yaml"
    config.write_text("split:\n  end_date: 2021-01-01\n")
    args = ["split", "--processed-dir", str(processed), "--config", str(config)]
    code = CliRunner().invoke(app, args).exit_code
    assert code == 1
