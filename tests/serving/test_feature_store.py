"""`make load-redis` and what the API reads back (serving/feature_store.py).

Redis is replaced by fakeredis (an in-memory Redis written in Python), so these tests
need no server. ``test_recommend_stack.py`` repeats the important parts on a real one.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import fakeredis
import polars as pl
import pytest
from typer.testing import CliRunner

from shelfsense.cli import app as cli_app
from shelfsense.data import features as feat
from shelfsense.ranking.dataset import read_snapshot
from shelfsense.ranking.features import user_item_history
from shelfsense.serving import feature_store as fs
from shelfsense.serving.models import FeatureStoreSettings, ModelLoadError, load_serving_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def _read(server: fakeredis.FakeServer) -> fs.StoreData:
    return asyncio.run(fs.read_store(fakeredis.FakeAsyncRedis(server=server)))


def _customer(server: fakeredis.FakeServer, meta: fs.StoreMeta, cid: str) -> fs.CustomerFeatures:
    found = asyncio.run(fs.read_customer(fakeredis.FakeAsyncRedis(server=server), meta, cid))
    assert found is not None
    return found


def test_every_customer_comes_back_with_the_same_features(
    processed_dir: Path, redis_server: fakeredis.FakeServer, store: fs.StoreData
) -> None:
    tables = read_snapshot(processed_dir, "test")
    meta = store.meta
    assert meta.snapshot["name"] == "test" and meta.customers == tables.users.height
    assert meta.groups == tuple(tables.groups)
    assert store.items.equals(tables.items)  # the whole item table, types included
    for cid in tables.users["customer_id"].to_list():
        back = _customer(redis_server, meta, cid)
        assert back.known and back.user.height == 1
        want = tables.users.filter(pl.col("customer_id") == cid)
        for name in want.columns:
            got, expected = back.user[name].item(), want[name].item()
            if isinstance(expected, float):
                assert got == pytest.approx(expected, rel=1e-6), name
            else:
                assert str(got) == str(expected), name


def test_purchase_history_matches_what_the_ranker_data_used(
    processed_dir: Path, redis_server: fakeredis.FakeServer, store: fs.StoreData
) -> None:
    tables = read_snapshot(processed_dir, "test")
    hist = feat.history(processed_dir / "split", tables.snapshot.as_of)
    buyers = tables.users.filter(pl.col("has_history"))["customer_id"].to_list()
    want = user_item_history(hist, buyers)
    got = pl.concat(
        [_customer(redis_server, store.meta, cid).history for cid in buyers], how="vertical"
    )
    key = ["customer_id", "article_id"]
    assert got.sort(key).equals(want.sort(key).select(got.columns))


def test_customers_without_a_key_are_none_and_new_visitors_look_like_never_buyers(
    processed_dir: Path, redis_server: fakeredis.FakeServer, store: fs.StoreData
) -> None:
    client = fakeredis.FakeAsyncRedis(server=redis_server)
    assert asyncio.run(fs.read_customer(client, store.meta, "nobody")) is None
    visitor = fs.new_visitor(store.meta)
    assert not visitor.known and visitor.history.height == 0
    row = visitor.user.row(0, named=True)
    assert row["has_history"] is False and row["age_bucket"] == feat.UNKNOWN_AGE
    assert row["n_units"] == 0 and row["days_since_last_purchase"] is None
    # A real customer who never bought anything has the same row (apart from age).
    users = read_snapshot(processed_dir, "test").users
    never = users.filter(~pl.col("has_history")).row(0, named=True)
    for name, value in row.items():
        if name not in ("customer_id", "age_bucket"):
            assert value == never[name], name


def test_only_the_newest_purchases_are_kept(processed_dir: Path) -> None:
    server = fakeredis.FakeServer()
    summary = fs.load_feature_store(
        processed_dir,
        fakeredis.FakeRedis(server=server),
        FeatureStoreSettings(max_history_items=1, popular_items=5, batch_size=7),
    )
    assert summary.history_pairs == summary.customers_with_history
    assert summary.history_pairs_dropped > 0
    data = _read(server)
    assert data.popular.height == 5
    assert data.popular["units"].is_sorted(descending=True)
    tables = read_snapshot(processed_dir, "test")
    hist = feat.history(processed_dir / "split", tables.snapshot.as_of)
    full = user_item_history(hist, tables.users["customer_id"].to_list())
    for cid in full["customer_id"].unique().head(20).to_list():
        kept = _customer(server, data.meta, cid).history
        assert kept.height == 1
        newest = full.filter(pl.col("customer_id") == cid)["user_item_last_day"].max()
        assert kept["user_item_last_day"].item() == newest


def test_an_empty_or_old_store_is_refused() -> None:
    server = fakeredis.FakeServer()
    with pytest.raises(fs.FeatureStoreError, match="make load-redis"):
        _read(server)
    client = fakeredis.FakeRedis(server=server)
    client.set(fs.ITEMS_KEY, b"x")
    client.set(fs.POPULAR_KEY, "[]")
    client.set(fs.META_KEY, json.dumps({"format": 0}))
    with pytest.raises(fs.FeatureStoreError, match="format 0"):
        _read(server)


def test_a_stored_row_of_the_wrong_length_is_refused(store: fs.StoreData) -> None:
    with pytest.raises(fs.FeatureStoreError, match="feature values"):
        fs.decode_customer(store.meta, "x", json.dumps([[1, 2], []]))


def test_the_repository_config_has_the_new_sections() -> None:
    config = load_serving_config(REPO_ROOT / "configs" / "serving.yaml")
    assert config.recommend.n_candidates == 200
    assert config.feature_store.snapshot == "test"
    assert config.feature_store.popular_window_days == 14


@pytest.mark.parametrize(
    ("section", "message"),
    [
        ("recommend:\n  timeout: 80\n", "unknown recommend setting"),
        ("recommend:\n  timeout_ms: 0\n", "above 0"),
        ("feature_store:\n  popular_items: 0\n", "at least 1"),
        ("recommend: [1]\n", "must be a mapping"),
    ],
)
def test_bad_settings_are_refused(tmp_path: Path, section: str, message: str) -> None:
    path = tmp_path / "serving.yaml"
    models = "".join(f"  {m}: {{name: {m}, alias: a}}\n" for m in ("retriever", "ranker"))
    path.write_text(f"models:\n{models}  bandit_policy: {{name: b, alias: a}}\n{section}")
    with pytest.raises(ModelLoadError, match=message):
        load_serving_config(path)


def test_the_cli_says_clearly_when_redis_is_not_running(
    processed_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHELFSENSE_REDIS_URL", "redis://127.0.0.1:1/0")  # nothing listens
    monkeypatch.chdir(REPO_ROOT)
    result = CliRunner().invoke(cli_app, ["load-redis", "--processed-dir", str(processed_dir)])
    assert result.exit_code == 1
