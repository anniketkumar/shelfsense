"""End-to-end tests: ``shelfsense data`` on the made-up sample in ``tests/fixtures/``.

These run the same code as ``make data``, from raw CSVs to the train/val/test files,
so CI checks the whole data pipeline on every pull request.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import shutil
from pathlib import Path
from types import ModuleType

import polars as pl
import pytest
from typer.testing import CliRunner, Result

from shelfsense.cli import app

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SAMPLE = FIXTURES / "hm_sample"
CONFIG = Path(__file__).resolve().parents[2] / "configs" / "data.yaml"


def _load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("make_hm_sample", FIXTURES / "make_hm_sample.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_data(raw: Path, processed: Path, config: Path = CONFIG) -> Result:
    args = ["data", "--raw-dir", str(raw), "--processed-dir", str(processed)]
    return CliRunner().invoke(app, [*args, "--config", str(config)])


@pytest.fixture(scope="module")
def processed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Run the whole pipeline once on the sample and share the output."""
    out = tmp_path_factory.mktemp("sample") / "processed"
    result = run_data(SAMPLE, out)
    assert result.exit_code == 0, result.output
    return out


# ------------------------------------------------------------------ the sample itself


def test_committed_sample_matches_its_generator(tmp_path: Path) -> None:
    """If this fails, re-run `uv run python tests/fixtures/make_hm_sample.py` and commit."""
    for fresh in _load_generator().write_sample(tmp_path):
        assert fresh.read_bytes() == (SAMPLE / fresh.name).read_bytes(), fresh.name


def test_sample_is_small() -> None:
    lines = (SAMPLE / "transactions_train.csv").read_text().splitlines()
    assert len(lines) - 1 == 1_000


# ------------------------------------------------------------------ happy path


def test_data_writes_every_file(processed: Path) -> None:
    for name in ("articles", "customers", "transactions"):
        assert (processed / f"{name}.parquet").is_file()
    for name in ("train", "val", "test"):
        assert (processed / "split" / f"{name}.parquet").is_file()
    assert (processed / "split" / "split.json").is_file()


def test_every_transaction_lands_in_exactly_one_split(processed: Path) -> None:
    total = pl.read_parquet(processed / "transactions.parquet").height
    parts = [
        pl.read_parquet(processed / "split" / f"{n}.parquet") for n in ("train", "val", "test")
    ]
    assert all(part.height > 0 for part in parts)
    assert sum(part.height for part in parts) == total


def test_ingest_fixed_the_awkward_rows(processed: Path) -> None:
    articles = pl.read_parquet(processed / "articles.parquet")
    customers = pl.read_parquet(processed / "customers.parquet")
    transactions = pl.read_parquet(processed / "transactions.parquet")
    assert articles["article_id"].str.len_chars().eq(10).all()  # leading zeros back
    assert customers.height == 120  # the duplicate row is gone
    assert "None" not in customers["fashion_news_frequency"].cast(pl.String).to_list()
    assert transactions.filter(pl.col("quantity") > 1).height > 0  # identical rows counted


def test_split_summary_uses_the_config_dates(processed: Path) -> None:
    summary = json.loads((processed / "split" / "split.json").read_text())
    assert summary["boundaries"]["test_start"] == "2020-09-16"
    assert summary["boundaries"]["val_start"] == "2020-09-09"
    assert summary["test_articles_not_in_train"] == 1  # the sample's one new article


def test_rerun_gives_identical_files(processed: Path, tmp_path: Path) -> None:
    again = tmp_path / "processed"
    assert run_data(SAMPLE, again).exit_code == 0
    for path in sorted(processed.rglob("*.parquet")):
        assert path.read_bytes() == (again / path.relative_to(processed)).read_bytes(), path


# ------------------------------------------------------------------ failures


def test_bad_raw_data_stops_before_split(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    raw = tmp_path / "raw"
    shutil.copytree(SAMPLE, raw)
    bad = pl.read_csv(raw / "transactions_train.csv", infer_schema=False)
    bad = bad.with_columns(
        pl.when(pl.int_range(pl.len()) == 0).then(pl.lit("5.0")).otherwise("price").alias("price")
    )
    bad.write_csv(raw / "transactions_train.csv")
    out = tmp_path / "processed"
    with caplog.at_level(logging.ERROR):
        assert run_data(raw, out).exit_code == 1
    assert "transactions.price" in caplog.text
    assert not (out / "split").exists()


def test_bad_config_fails_before_any_work(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    config = tmp_path / "data.yaml"
    config.write_text("split:\n  test_week: 1\n")  # typo: should be test_weeks
    out = tmp_path / "processed"
    with caplog.at_level(logging.ERROR):
        assert run_data(SAMPLE, out, config).exit_code == 1
    assert "test_week" in caplog.text
    assert not out.exists()


def test_missing_raw_folder_gives_a_short_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR):
        result = run_data(tmp_path / "nope", tmp_path / "processed")
    assert result.exit_code == 1
    assert "articles.csv" in caplog.text


def test_help_lists_the_commands() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("ingest", "validate", "split", "data"):
        assert command in result.output
