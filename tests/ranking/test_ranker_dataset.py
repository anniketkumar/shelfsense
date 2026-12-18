"""Tests for the ranker training data (shelfsense.ranking.dataset).

They run on the made-up sample in tests/fixtures/ (60 articles) with a tiny untrained
retriever, so the candidates are random-ish: only the mechanics are checked. Groups use
10 candidates instead of 200, otherwise every customer would get the whole catalogue.

The most important test is ``test_no_target_leakage``: it changes what every customer
bought in the target week (and after it) and checks that only the labels change.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import polars as pl
import pytest
import torch
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from shelfsense.cli import app
from shelfsense.data import features as feat
from shelfsense.data.split import SPLIT_FOLDER, SPLIT_NAMES
from shelfsense.ranking import RankingError
from shelfsense.ranking import dataset as rd
from shelfsense.retrieval import train as tr
from shelfsense.retrieval.encoding import FeatureEncoder
from shelfsense.retrieval.model import ModelConfig, TwoTowerModel

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = REPO_ROOT / "tests" / "fixtures" / "hm_sample"
K = 10
# The 39 features of the real H&M ranker data (before any were dropped), in their order.
REAL_FEATURES = [
    "tt_score", "tt_rank", "aff_match", "price_delta", "price_ratio", "user_item_units",
    "days_since_user_item_purchase", "age_bucket", "has_history", "days_since_last_purchase",
    "days_since_first_purchase", "n_purchase_days", "n_units", "n_units_7d", "n_units_28d",
    "avg_price", "online_share", "aff_garment_upper_body", "aff_garment_lower_body",
    "aff_garment_full_body", "aff_accessories", "aff_underwear", "aff_shoes", "aff_swimwear",
    "aff_socks_tights", "aff_nightwear", "aff_other", "product_group_name",
    "product_type_name", "colour_group_name", "affinity_group", "has_sales", "median_price",
    "price_bucket", "units_7d", "units_28d", "units_total", "days_since_first_sale",
    "days_since_last_sale",
]  # fmt: skip
CONFIG = rd.DatasetConfig(n_candidates=K, customers_per_chunk=7, batch_size=16, device="cpu")
CPU = torch.device("cpu")

Retriever = tuple[TwoTowerModel, FeatureEncoder]


@pytest.fixture(scope="module")
def processed(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """The sample run through `shelfsense data` and `shelfsense features`."""
    folder = tmp_path_factory.mktemp("sample") / "processed"
    config = str(REPO_ROOT / "configs/data.yaml")
    runner = CliRunner()
    for args in (
        ["data", "--raw-dir", str(SAMPLE), "--processed-dir", str(folder)],
        ["features", "--processed-dir", str(folder)],
    ):
        result = runner.invoke(app, [*args, "--config", config])
        assert result.exit_code == 0, result.output
    yield folder


@pytest.fixture(scope="module")
def retriever(processed: Path) -> Retriever:
    """A tiny two-tower model with fixed random weights (no training needed here)."""
    settings = tr.TrainConfig(train_weeks=2, seeds=(0,), device="cpu")
    encoder = tr.build_train_data(processed, feat.FeatureConfig(), settings).encoder
    torch.manual_seed(0)
    model = TwoTowerModel(
        encoder.users.spec,
        encoder.items.spec,
        ModelConfig(output_dim=8, id_embedding_dim=4, categorical_embedding_dim=4),
    )
    return model, encoder


def build(
    processed: Path, retriever: Retriever, name: str, config: rd.DatasetConfig = CONFIG
) -> tuple[rd.SplitSummary, pl.DataFrame]:
    summary, _ = rd.build_split(processed, name, *retriever, config, CPU)
    rows = pl.read_parquet(processed / rd.RANKER_FOLDER / name / "*.parquet")
    return summary, rows


# ------------------------------------------------------------------ config


def test_repo_config_loads() -> None:
    config = rd.load_config(REPO_ROOT / "configs/ranker.yaml")
    assert config.n_candidates == 200
    assert config.splits == ("train", "val", "test")
    assert config.drop_train_groups_without_purchase is True
    assert (config.retriever_name, config.retriever_alias) == ("retriever", "staging")
    # The 18 features the feature ablation kept (docs/experiments/ranker-features.md).
    dropped = rd.columns_to_drop(REAL_FEATURES, config.drop_features)
    assert [f for f in REAL_FEATURES if f not in dropped] == [
        "tt_score", "tt_rank", "user_item_units", "days_since_user_item_purchase",
        "age_bucket", "days_since_last_purchase", "days_since_first_purchase",
        "n_purchase_days", "n_units", "n_units_7d", "n_units_28d", "avg_price",
        "online_share", "product_group_name", "product_type_name", "colour_group_name",
        "median_price", "price_bucket",
    ]  # fmt: skip


def test_drop_features_names_and_patterns() -> None:
    assert rd.columns_to_drop(["label", "aff_a", "aff_b", "x"], ["aff_*"]) == ["aff_a", "aff_b"]
    with pytest.raises(RankingError, match="matches no feature"):
        rd.columns_to_drop(REAL_FEATURES, ["nope"])
    with pytest.raises(RankingError, match="can't drop"):
        rd.columns_to_drop(REAL_FEATURES, ["tt_*"])


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("dataset:\n  colour: red\n", "Unknown key"),
        ("dataset:\n  n_candidates: 0\n", "n_candidates"),
        ("dataset:\n  splits: [train, holdout]\n", "splits"),
        ("dataset:\n  splits: train\n", "must be a list"),
        ("dataset:\n  device: tpu\n", "device"),
        ("dataset:\n  drop_train_groups_without_purchase: 1\n", "true or false"),
        ("dataset:\n  drop_features: has_sales\n", "must be a list"),
        ("dataset:\n  drop_features: [tt_rank]\n", "can't drop"),
        ("dataset:\n  drop_features: [1]\n", "feature names"),
        ("other: {}\n", "no 'dataset:' section"),
    ],
)
def test_bad_config_is_rejected(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "ranker.yaml"
    path.write_text(text)
    with pytest.raises(RankingError, match=message):
        rd.load_config(path)


# ------------------------------------------------------------------ groups and labels


def test_groups_are_sorted_blocks_of_k_candidates(processed: Path, retriever: Retriever) -> None:
    summary, rows = build(processed, retriever, "val")
    assert rows.columns[:3] == ["customer_id", "article_id", "label"]
    assert rows.height == summary.rows == summary.groups * K
    assert rows["customer_id"].is_sorted()
    # Inside each group: ranks 1..K, best two-tower score first, no article twice.
    groups = rows.group_by("customer_id", maintain_order=True).agg(
        "tt_rank", "tt_score", pl.col("article_id").n_unique().alias("n")
    )
    for ranks, scores, n in groups.select("tt_rank", "tt_score", "n").iter_rows():
        assert ranks == list(range(1, K + 1))
        assert scores == sorted(scores, reverse=True)
        assert n == K
    assert summary.group_size == {"min": K, "mean": K, "max": K}


def test_labels_are_exactly_the_target_week_purchases(
    processed: Path, retriever: Retriever
) -> None:
    summary, rows = build(processed, retriever, "val")
    week = pl.read_parquet(processed / SPLIT_FOLDER / "val.parquet")
    bought = week.select("customer_id", "article_id").unique()
    expected = rows.join(
        bought.with_columns(pl.lit(1, pl.UInt8).alias("bought")),
        on=["customer_id", "article_id"],
        how="left",
        maintain_order="left",
    )["bought"].fill_null(0)
    assert rows["label"].to_list() == expected.to_list()
    assert summary.positives == int(rows["label"].sum())
    assert summary.purchases == bought.height
    # Val keeps every buyer of the week, also those without a bought candidate.
    assert summary.groups == summary.buyers == week["customer_id"].n_unique()
    assert summary.groups_dropped_without_purchase == 0


def test_train_keeps_only_groups_with_a_purchase(processed: Path, retriever: Retriever) -> None:
    summary, rows = build(processed, retriever, "train")
    per_group = rows.group_by("customer_id").agg(pl.col("label").sum())
    assert (per_group["label"] > 0).all()
    assert summary.groups + summary.groups_dropped_without_purchase == summary.buyers
    assert summary.groups_dropped_without_purchase > 0  # tiny untrained model misses a lot

    keep_all = dataclasses.replace(CONFIG, drop_train_groups_without_purchase=False)
    summary_all, _ = build(processed, retriever, "train", keep_all)
    assert summary_all.groups == summary_all.buyers
    assert summary_all.positives == summary.positives
    assert summary_all.candidate_recall == summary.candidate_recall


def _change_future_purchases(processed: Path, start: dt.date) -> None:
    """Every purchase on or after ``start`` gets another article (same customer, day)."""
    articles = sorted(pl.read_parquet(processed / "articles.parquet")["article_id"].to_list())
    other = {a: articles[(i + 7) % len(articles)] for i, a in enumerate(articles)}
    for name in SPLIT_NAMES:
        path = processed / SPLIT_FOLDER / f"{name}.parquet"
        df = pl.read_parquet(path)
        changed = df.with_columns(
            pl.when(pl.col("t_dat") >= start)
            .then(pl.col("article_id").replace_strict(other))
            .otherwise(pl.col("article_id"))
            .alias("article_id")
        )
        changed.write_parquet(path)


@pytest.mark.parametrize("name", ["train", "val", "test"])
def test_no_target_leakage(
    processed: Path, retriever: Retriever, tmp_path: Path, name: str
) -> None:
    """Change the answers (what was bought in and after the target week): rebuild the
    features and the groups. Only the labels may change; every feature stays the same."""
    _, original = build(processed, retriever, name)
    copy = tmp_path / "processed"
    shutil.copytree(processed, copy)
    shutil.rmtree(copy / rd.RANKER_FOLDER)
    target_start = rd.read_snapshot(copy, name).snapshot.target_start
    _change_future_purchases(copy, target_start)
    feat.build_features(copy, feat.FeatureConfig(snapshots=(name,)))
    keep_all = dataclasses.replace(CONFIG, drop_train_groups_without_purchase=False)
    _, changed = build(copy, retriever, name, keep_all)
    if name == "train":  # compare like with like: keep every train group in both
        _, original = build(processed, retriever, name, keep_all)

    features = [c for c in original.columns if c != "label"]
    assert changed.select(features).equals(original.select(features))
    assert not changed["label"].equals(original["label"])  # the answers did change


def test_leaked_days_are_refused() -> None:
    rows = pl.DataFrame({"days_since_user_item_purchase": [3, None, 0]})
    with pytest.raises(RankingError, match="leak"):
        rd._check_no_leak(rows, "val")


def test_missing_features_give_a_clear_error(
    processed: Path, retriever: Retriever, tmp_path: Path
) -> None:
    copy = tmp_path / "processed"
    shutil.copytree(processed, copy)
    (copy / "features" / "test" / "user_features.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="make features"):
        rd.build_split(copy, "test", *retriever, CONFIG, CPU)


def test_dropped_features_are_not_written(processed: Path, retriever: Retriever) -> None:
    config = dataclasses.replace(CONFIG, drop_features=("aff_*", "has_sales"))
    report = rd.build_dataset(processed, *retriever, config, {"version": "7"})
    assert "has_sales" not in report.features
    assert not any(f.startswith("aff_") for f in report.features)
    assert "affinity_group" in report.features  # not named, so kept
    rows = pl.read_parquet(processed / rd.RANKER_FOLDER / "val" / "part-00000.parquet")
    assert not ({"has_sales", "aff_match"} & set(rows.columns))
    rd.build_dataset(processed, *retriever, CONFIG, {"version": "7"})  # back to every feature


def test_build_dataset_report(processed: Path, retriever: Retriever) -> None:
    report = rd.build_dataset(processed, *retriever, CONFIG, {"version": "7"})
    assert [s.split for s in report.splits] == ["train", "val", "test"]
    assert report.features[:2] == ["tt_score", "tt_rank"]
    assert "label" not in report.features and "customer_id" not in report.features
    assert {"age_bucket", "product_group_name", "affinity_group"} <= set(
        report.categorical_features
    )
    for split in report.splits:
        assert 0.0 <= split.candidate_recall <= 1.0
        assert split.rows == split.groups * K
    text = (processed / rd.RANKER_FOLDER / rd.SUMMARY_FILE).read_text()
    assert json.loads(text)["retriever"] == {"version": "7"}
    # Counts only: no customer or article ids in the summary.
    ids = pl.read_parquet(processed / SPLIT_FOLDER / "test.parquet")["customer_id"]
    assert not any(c in text for c in ids.to_list())


# ------------------------------------------------------------------ the whole command


def test_cli_uses_the_registered_retriever(
    processed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = tmp_path / "processed"
    shutil.copytree(processed, copy)
    shutil.rmtree(copy / rd.RANKER_FOLDER, ignore_errors=True)  # built by earlier tests
    retrieval = tmp_path / "retrieval.yaml"
    retrieval.write_text(
        "model:\n  output_dim: 8\n  id_embedding_dim: 4\n  categorical_embedding_dim: 4\n"
        "  hidden_dims: [16]\n"
        "experiment: retrieval\n"
        "train:\n  train_weeks: 2\n  batch_size: 32\n  max_epochs: 1\n  seeds: [0]\n"
        "  device: cpu\n  variants:\n    no-customer-ids: {user_ids: false}\n"
        "register:\n  model_name: retriever\n  alias: staging\n"
    )
    ranker = tmp_path / "ranker.yaml"
    ranker.write_text("dataset:\n  n_candidates: 10\n  device: cpu\n  splits: [val, test]\n")
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    MlflowClient(uri).create_experiment("retrieval", artifact_location=(tmp_path / "a").as_uri())
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(REPO_ROOT)
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "train-retriever",
            "--processed-dir",
            str(copy),
            "--config",
            str(retrieval),
            "--report",
            str(tmp_path / "two_tower.json"),
        ],
    )
    assert result.exit_code == 0, result.output

    report = tmp_path / "ranker_dataset.json"
    result = runner.invoke(
        app,
        [
            "ranker-dataset",
            "--processed-dir",
            str(copy),
            "--config",
            str(ranker),
            "--report",
            str(report),
        ],
    )
    assert result.exit_code == 0, result.output
    saved = json.loads(report.read_text())
    assert saved["retriever"] == {"model_name": "retriever", "alias": "staging", "version": "1"}
    assert [s["split"] for s in saved["splits"]] == ["val", "test"]
    assert (copy / rd.RANKER_FOLDER / "val" / "part-00000.parquet").is_file()
    assert not (copy / rd.RANKER_FOLDER / "train").exists()


def test_cli_fails_clearly_without_a_retriever(
    processed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uri = f"sqlite:///{(tmp_path / 'empty.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(REPO_ROOT)
    result = CliRunner().invoke(app, ["ranker-dataset", "--processed-dir", str(processed)])
    assert result.exit_code != 0
