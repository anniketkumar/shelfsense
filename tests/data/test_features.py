"""Tests for the user and item feature tables (shelfsense.data.features).

Most tests use a tiny hand-made world, small enough to work out every feature on paper.
The leakage tests check the main promise: changing anything on or after a snapshot's
target week never changes that snapshot's features.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from shelfsense.cli import app
from shelfsense.data import features as feat
from shelfsense.data.schemas import DataValidationError
from shelfsense.data.split import SPLIT_FOLDER, SplitConfig, split_transactions

REPO_ROOT = Path(__file__).resolve().parents[2]
D = dt.date

CUST_A = "a" * 64  # Buys in train, val and test.
CUST_B = "b" * 64  # First buys in the val week: no history for the val snapshot.
CUST_C = "c" * 64  # Never buys anything, age unknown.
ART_1 = "0000000001"  # Garment Upper body
ART_2 = "0000000002"  # Shoes
ART_3 = "0000000003"  # Garment Upper body, never sold
ART_4 = "0000000004"  # Socks & Tights, never sold

# With affinity_groups=1, "Garment Upper body" (2 articles) gets its own column and
# Shoes + Socks & Tights share aff_other. Two price buckets keep the maths easy.
CONFIG = feat.FeatureConfig(recent_days=(7, 28), price_buckets=2, affinity_groups=1)


def articles() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "article_id": [ART_1, ART_2, ART_3, ART_4],
            "product_type_name": ["Sweater", "Boots", "Sweater", "Socks"],
            "product_group_name": [
                "Garment Upper body",
                "Shoes",
                "Garment Upper body",
                "Socks & Tights",
            ],
            "colour_group_name": ["Black", "White", "Black", "Grey"],
            "section_name": ["Womens"] * 4,
            "garment_group_name": ["Knitwear", "Shoes", "Knitwear", "Socks"],
            "prod_name": ["a", "b", "c", "d"],
        }
    ).with_columns(pl.exclude("article_id", "prod_name").cast(pl.Categorical))


def customers() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "customer_id": [CUST_A, CUST_B, CUST_C],
            "age": pl.Series([70, 24, None], dtype=pl.Int8),
        }
    )


def transactions(rows: list[tuple[dt.date, str, str, float, int, int]]) -> pl.DataFrame:
    """(day, customer, article, price, sales channel, quantity) rows."""
    days, custs, arts, prices, channels, quantities = zip(*rows, strict=True)
    return pl.DataFrame(
        {
            "t_dat": list(days),
            "customer_id": list(custs),
            "article_id": list(arts),
            "price": pl.Series(list(prices), dtype=pl.Float32),
            "sales_channel_id": pl.Series(list(channels), dtype=pl.Int8),
            "quantity": pl.Series(list(quantities), dtype=pl.UInt16),
        }
    ).sort("t_dat")


# Split dates: train <= 09-08, val 09-09..09-15, test 09-16..09-22.
# Snapshots:   train as_of 09-01, val as_of 09-08, test as_of 09-15.
ROWS = [
    (D(2020, 8, 1), CUST_A, ART_1, 0.02, 2, 2),
    (D(2020, 8, 30), CUST_A, ART_2, 0.04, 1, 1),
    (D(2020, 9, 5), CUST_A, ART_1, 0.03, 2, 1),  # last train week
    (D(2020, 9, 10), CUST_A, ART_2, 0.05, 2, 1),  # val week
    (D(2020, 9, 12), CUST_B, ART_2, 0.05, 1, 1),  # val week
    (D(2020, 9, 20), CUST_A, ART_1, 0.03, 2, 1),  # test week
    (D(2020, 9, 22), CUST_B, ART_1, 0.03, 2, 1),  # test week (last day)
]


def make_world(folder: Path, rows: list[tuple[dt.date, str, str, float, int, int]]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    articles().write_parquet(folder / "articles.parquet")
    customers().write_parquet(folder / "customers.parquet")
    transactions(rows).write_parquet(folder / "transactions.parquet")
    split_transactions(folder, SplitConfig())
    return folder


@pytest.fixture
def world(tmp_path: Path) -> Path:
    return make_world(tmp_path / "processed", ROWS)


def read(folder: Path, snapshot: str, table: str) -> pl.DataFrame:
    return pl.read_parquet(folder / "features" / snapshot / f"{table}_features.parquet")


def row(df: pl.DataFrame, key: str, value: str) -> dict[str, object]:
    return df.filter(pl.col(key) == value).to_dicts()[0]


# ------------------------------------------------------------------ dates and helpers


def test_snapshot_dates_end_the_day_before_each_target_week(world: Path) -> None:
    summaries = feat.build_features(world, CONFIG)
    got = {s.snapshot.name: s.snapshot for s in summaries}
    assert got["train"] == feat.Snapshot("train", D(2020, 9, 1), D(2020, 9, 2), D(2020, 9, 8))
    assert got["val"] == feat.Snapshot("val", D(2020, 9, 8), D(2020, 9, 9), D(2020, 9, 15))
    assert got["test"] == feat.Snapshot("test", D(2020, 9, 15), D(2020, 9, 16), D(2020, 9, 22))


def test_affinity_column_names() -> None:
    assert feat.affinity_column("Socks & Tights") == "aff_socks_tights"
    assert feat.affinity_column("Garment Upper body") == "aff_garment_upper_body"
    assert feat.affinity_column("Underwear/nightwear") == "aff_underwear_nightwear"


def test_affinity_groups_come_from_the_catalogue_with_ties_by_name() -> None:
    # Upper body has 2 articles; Shoes and Socks & Tights tie on 1, so Shoes (A-Z) wins.
    assert feat.choose_affinity_groups(articles(), 1) == ["Garment Upper body"]
    assert feat.choose_affinity_groups(articles(), 2) == ["Garment Upper body", "Shoes"]


def test_price_buckets_split_at_the_edges() -> None:
    edges = feat.price_edges(pl.Series([1.0, 2.0, 3.0, 4.0, None]), 2)
    assert edges == [2.5]
    prices = pl.DataFrame({"p": [1.0, 2.5, 2.6, None]})
    got = prices.select(feat.price_bucket(pl.col("p"), edges).alias("b"))["b"].to_list()
    assert got == [0, 0, 1, None]  # Exactly on an edge stays in the lower bucket.


def test_no_known_prices_gives_no_edges() -> None:
    assert feat.price_edges(pl.Series([None, None], dtype=pl.Float32), 10) == []


# ------------------------------------------------------------------ values worked out by hand


def test_user_features_for_the_val_snapshot(world: Path) -> None:
    feat.build_features(world, CONFIG)
    users = read(world, "val", "user")
    a = row(users, "customer_id", CUST_A)
    # History up to 09-08: 08-01 (2 units, 0.02, online), 08-30 (1, 0.04, shop),
    # 09-05 (1, 0.03, online). Target week starts 09-09.
    assert a["age_bucket"] == "65+"
    assert a["has_history"] is True
    assert a["days_since_last_purchase"] == 4  # 09-09 minus 09-05
    assert a["days_since_first_purchase"] == 39  # 09-09 minus 08-01
    assert a["n_purchase_days"] == 3
    assert a["n_units"] == 4
    assert a["n_units_7d"] == 1  # since 09-02
    assert a["n_units_28d"] == 2  # since 08-12
    assert a["avg_price"] == pytest.approx((2 * 0.02 + 0.04 + 0.03) / 4, rel=1e-5)
    assert a["online_share"] == pytest.approx(0.75)
    assert a["aff_garment_upper_body"] == pytest.approx(0.75)
    assert a["aff_other"] == pytest.approx(0.25)

    b = row(users, "customer_id", CUST_B)  # First purchase is in the val week itself.
    assert b["age_bucket"] == "16-24"
    assert b["has_history"] is False
    assert b["days_since_last_purchase"] is None
    assert b["n_units"] == 0
    assert b["avg_price"] is None
    assert b["aff_garment_upper_body"] == 0.0

    c = row(users, "customer_id", CUST_C)
    assert c["age_bucket"] == "unknown"
    assert users.height == 3  # Every customer, buyer or not.


def test_item_features_for_the_val_snapshot(world: Path) -> None:
    summaries = feat.build_features(world, CONFIG)
    items = read(world, "val", "item")
    one = row(items, "article_id", ART_1)
    assert one["has_sales"] is True
    assert one["affinity_group"] == "Garment Upper body"
    assert one["median_price"] == pytest.approx(0.025)  # median of rows 0.02 and 0.03
    assert one["units_total"] == 3
    assert one["units_7d"] == 1
    assert one["units_28d"] == 1
    assert one["days_since_first_sale"] == 39
    assert one["days_since_last_sale"] == 4
    assert one["price_bucket"] == 0

    two = row(items, "article_id", ART_2)
    assert two["median_price"] == pytest.approx(0.04)
    assert two["price_bucket"] == 1
    assert two["units_total"] == 1

    four = row(items, "article_id", ART_4)  # Never sold before the val week.
    assert four["has_sales"] is False
    assert four["affinity_group"] == "other"
    assert four["median_price"] is None
    assert four["price_bucket"] is None
    assert four["units_total"] == 0
    assert items.height == 4

    val = next(s for s in summaries if s.snapshot.name == "val")
    assert val.price_edges == [pytest.approx(0.0325)]
    assert val.history_rows == 3
    assert (val.users, val.users_with_history, val.items, val.items_with_sales) == (3, 1, 4, 2)


def test_features_json_is_written(world: Path) -> None:
    feat.build_features(world, CONFIG)
    saved = json.loads((world / "features" / "test" / "features.json").read_text())
    assert saved["snapshot"]["as_of"] == "2020-09-15"
    assert saved["affinity_groups"] == ["Garment Upper body"]
    assert saved["history_rows"] == 5


def test_only_the_chosen_snapshots_are_built(world: Path) -> None:
    config = feat.FeatureConfig(price_buckets=2, affinity_groups=1, snapshots=("val",))
    assert [s.snapshot.name for s in feat.build_features(world, config)] == ["val"]
    assert not (world / "features" / "test").exists()


# ------------------------------------------------------------------ leakage


def _file_bytes(folder: Path, snapshot: str) -> dict[str, bytes]:
    out = folder / "features" / snapshot
    return {p.name: p.read_bytes() for p in sorted(out.iterdir())}


def test_changing_the_future_never_changes_a_snapshot(tmp_path: Path) -> None:
    """Leakage test: rows on or after a snapshot's target week can't affect it."""
    before = make_world(tmp_path / "before", ROWS)
    feat.build_features(before, CONFIG)

    # Add wild rows in the val and test weeks: huge quantities, a new price, the
    # never-sold article and customer C, who never bought anything before.
    future = [
        (D(2020, 9, 9), CUST_C, ART_4, 0.9, 1, 500),
        (D(2020, 9, 15), CUST_A, ART_3, 0.8, 1, 300),
        (D(2020, 9, 22), CUST_C, ART_1, 0.7, 2, 900),
    ]
    after = make_world(tmp_path / "after", ROWS + future)
    feat.build_features(after, CONFIG)

    # train and val snapshots end before every new row: byte-for-byte the same files.
    for snapshot in ("train", "val"):
        assert _file_bytes(before, snapshot) == _file_bytes(after, snapshot)
    # The test snapshot sees the 09-09 and 09-15 rows (they are before the test week),
    # so it must change. This proves the new rows really were read.
    assert _file_bytes(before, "test") != _file_bytes(after, "test")


def test_history_stops_at_as_of(world: Path) -> None:
    hist = feat.history(world / SPLIT_FOLDER, D(2020, 9, 8)).collect()
    assert hist["t_dat"].max() == D(2020, 9, 5)  # last row on or before 09-08
    assert hist.height == 3


def test_schema_rejects_features_built_with_future_data(world: Path) -> None:
    """Second guard: if future rows did get in, "days since" would be 0 or less."""
    snapshot = feat.Snapshot("val", D(2020, 9, 8), D(2020, 9, 9), D(2020, 9, 15))
    leaky = feat.history(world / SPLIT_FOLDER, D(2020, 9, 22))  # Wrong cut-off on purpose.
    groups = feat.choose_affinity_groups(articles(), CONFIG.affinity_groups)
    users = feat.build_user_features(leaky, customers(), articles(), snapshot, CONFIG, groups)
    with pytest.raises(DataValidationError, match="days_since_last_purchase"):
        feat.check_features("user_features", users, feat.user_schema(CONFIG, groups))
    items, _ = feat.build_item_features(leaky, articles(), snapshot, CONFIG, groups)
    with pytest.raises(DataValidationError, match="days_since_last_sale"):
        feat.check_features("item_features", items, feat.item_schema(CONFIG))


# ------------------------------------------------------------------ schema checks


def _val_users(world: Path) -> tuple[pl.DataFrame, list[str]]:
    feat.build_features(world, CONFIG)
    return read(world, "val", "user"), ["Garment Upper body"]


def test_schema_rejects_shares_that_do_not_add_up(world: Path) -> None:
    users, groups = _val_users(world)
    broken = users.with_columns(
        pl.when(pl.col("has_history")).then(0.1).otherwise(0.0).cast(pl.Float32).alias("aff_other")
    )
    with pytest.raises(DataValidationError, match="add up to 1"):
        feat.check_features("user_features", broken, feat.user_schema(CONFIG, groups))


def test_schema_rejects_units_without_history(world: Path) -> None:
    users, groups = _val_users(world)
    broken = users.with_columns(pl.lit(5, dtype=pl.UInt32).alias("n_units"))
    with pytest.raises(DataValidationError, match="without history"):
        feat.check_features("user_features", broken, feat.user_schema(CONFIG, groups))


def test_schema_rejects_extra_columns(world: Path) -> None:
    users, groups = _val_users(world)
    with pytest.raises(DataValidationError):
        feat.check_features(
            "user_features",
            users.with_columns(pl.lit(1).alias("surprise")),
            feat.user_schema(CONFIG, groups),
        )


# ------------------------------------------------------------------ config


def test_config_file_in_the_repo_loads() -> None:
    config = feat.load_config(REPO_ROOT / "configs" / "data.yaml")
    assert config == feat.FeatureConfig()


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"recent_dayz": [7, 28]}, "Unknown key"),
        ({"recent_days": [7]}, "2 windows"),
        ({"recent_days": 7}, "must be a list"),
        ({"recent_days": [0, 28]}, "at least 1"),
        ({"price_buckets": 1}, "at least 2"),
        ({"affinity_groups": True}, "whole number"),
        ({"snapshots": ["tset"]}, "snapshots"),
        ({"snapshots": []}, "snapshots"),
    ],
)
def test_bad_config_is_rejected(raw: dict[str, object], message: str) -> None:
    with pytest.raises(feat.FeatureError, match=message):
        feat.FeatureConfig.from_mapping(raw)


def test_config_without_features_section(tmp_path: Path) -> None:
    path = tmp_path / "data.yaml"
    path.write_text("split:\n  val_weeks: 1\n")
    with pytest.raises(feat.FeatureError, match="no 'features:'"):
        feat.load_config(path)
    with pytest.raises(FileNotFoundError):
        feat.load_config(tmp_path / "missing.yaml")


def test_train_shorter_than_a_week_is_rejected(tmp_path: Path) -> None:
    folder = tmp_path / "processed"
    folder.mkdir()
    articles().write_parquet(folder / "articles.parquet")
    customers().write_parquet(folder / "customers.parquet")
    transactions(ROWS).write_parquet(folder / "transactions.parquet")
    split_transactions(folder, SplitConfig(train_weeks=1))
    # train is only 09-02..09-08, so the train snapshot (history up to 09-01) is empty.
    with pytest.raises(ValueError, match="shorter than one week"):
        feat.build_features(folder, CONFIG)


# ------------------------------------------------------------------ command line


def test_cli_builds_features_on_the_sample(tmp_path: Path) -> None:
    runner = CliRunner()
    processed = tmp_path / "processed"
    raw = REPO_ROOT / "tests" / "fixtures" / "hm_sample"
    result = runner.invoke(app, ["data", "--raw-dir", str(raw), "--processed-dir", str(processed)])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, ["features", "--processed-dir", str(processed)])
    assert result.exit_code == 0, result.output
    for snapshot in feat.SNAPSHOT_NAMES:
        for name in ("user_features.parquet", "item_features.parquet", "features.json"):
            assert (processed / "features" / snapshot / name).is_file()


def test_cli_without_split_fails_cleanly(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["features", "--processed-dir", str(tmp_path)])
    assert result.exit_code == 1
