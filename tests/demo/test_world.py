"""The public demo's made-up shop (src/shelfsense/demo/world.py, `make demo-world`)."""

from __future__ import annotations

import dataclasses
import datetime as dt
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from shelfsense.cli import app as cli_app
from shelfsense.data.ingest import ingest_all
from shelfsense.data.schemas import validate_all
from shelfsense.demo.world import (
    ARTICLE_COLUMNS,
    CUSTOMER_COLUMNS,
    TRANSACTION_COLUMNS,
    WorldConfig,
    load_config,
    write_world,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def small() -> WorldConfig:
    """The real demo settings, with fewer articles and customers so the tests are fast."""
    return dataclasses.replace(
        load_config(REPO_ROOT / "configs" / "demo.yaml"), articles=200, customers=300
    )


@pytest.fixture(scope="module")
def world(small: WorldConfig, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("demo") / "raw"
    write_world(out, small)
    return out


def test_files_have_the_hm_headers(world: Path) -> None:
    for name, columns in (
        ("articles.csv", ARTICLE_COLUMNS),
        ("customers.csv", CUSTOMER_COLUMNS),
        ("transactions_train.csv", TRANSACTION_COLUMNS),
    ):
        assert pl.read_csv(world / name, n_rows=1, infer_schema=False).columns == list(columns)


def test_same_config_writes_the_same_files(world: Path, small: WorldConfig, tmp_path: Path) -> None:
    write_world(tmp_path, small)
    for name in ("articles.csv", "customers.csv", "transactions_train.csv"):
        assert (tmp_path / name).read_bytes() == (world / name).read_bytes()


def test_ingest_and_validation_accept_it(world: Path, tmp_path: Path) -> None:
    ingest_all(world, tmp_path)
    validate_all(tmp_path)  # raises DataValidationError if any contract fails


def test_history_ends_on_the_configured_day(world: Path, small: WorldConfig) -> None:
    csv = world / "transactions_train.csv"
    days = pl.read_csv(csv, columns=["t_dat"], infer_schema=False)["t_dat"]
    first = small.last_day - dt.timedelta(days=small.weeks * 7 - 1)
    assert str(days.max()) <= small.last_day.isoformat()
    assert str(days.min()) >= first.isoformat()
    # Every one of the last 2 weeks has purchases, so val and test aren't empty.
    for week in range(2):
        start = small.last_day - dt.timedelta(days=7 * week + 6)
        end = small.last_day - dt.timedelta(days=7 * week)
        assert days.is_between(start.isoformat(), end.isoformat()).any()


def test_customers_stick_to_their_section(world: Path) -> None:
    """Most of a customer's purchases are from one section, so taste is learnable."""
    articles = pl.read_csv(world / "articles.csv", columns=["article_id", "section_name"],
                           schema_overrides={"article_id": pl.String})  # fmt: skip
    tx = pl.read_csv(world / "transactions_train.csv", columns=["customer_id", "article_id"],
                     schema_overrides={"article_id": pl.String})  # fmt: skip
    share = (
        tx.join(articles, on="article_id")
        .group_by("customer_id", "section_name")
        .len()
        .group_by("customer_id")
        .agg((pl.col("len").max() / pl.col("len").sum()).alias("top_share"))
    )
    assert share["top_share"].mean() > 0.7  # type: ignore[operator]


def test_names_and_prices_look_like_a_shop(world: Path) -> None:
    articles = pl.read_csv(world / "articles.csv", schema_overrides={"article_id": pl.String})
    assert articles["article_id"].str.len_chars().eq(10).all()
    assert articles["prod_name"].n_unique() > len(articles) // 2
    assert articles["detail_desc"].str.contains("made-up").all()
    prices = pl.read_csv(world / "transactions_train.csv", columns=["price"])["price"] * 590
    assert prices.min() > 4  # type: ignore[operator]
    assert prices.max() < 131  # type: ignore[operator]


def test_config_rejects_unknown_and_missing_keys() -> None:
    section: dict[str, object] = {f.name: 1 for f in dataclasses.fields(WorldConfig)}
    section["last_day"] = "2020-09-22"
    with pytest.raises(ValueError, match="unknown"):
        WorldConfig.from_mapping({**section, "colours": 3})
    del section["seed"]
    with pytest.raises(ValueError, match="missing"):
        WorldConfig.from_mapping(section)


def test_cli_writes_the_files(tmp_path: Path) -> None:
    config = tmp_path / "demo.yaml"
    text = (REPO_ROOT / "configs" / "demo.yaml").read_text(encoding="utf-8")
    config.write_text(
        text.replace("articles: 1500", "articles: 60").replace("customers: 4000", "customers: 80"),
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        cli_app, ["demo-world", "--out-dir", str(tmp_path / "raw"), "--config", str(config)]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "raw" / "transactions_train.csv").exists()
