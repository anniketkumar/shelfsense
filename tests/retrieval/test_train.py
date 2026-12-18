"""Tests for training the two-tower model (shelfsense.retrieval.train).

The training tests run on the made-up sample in tests/fixtures/ (60 articles, so every
model finds every bought article in its top 200: the scores mean nothing, only the
mechanics are checked). The last test runs the real command with a throwaway SQLite
MLflow store and loads the registered model back.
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
from shelfsense.retrieval import RetrievalError
from shelfsense.retrieval import train as tr
from shelfsense.retrieval.model import ModelConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = REPO_ROOT / "tests" / "fixtures" / "hm_sample"
D = dt.date

SMALL_MODEL = ModelConfig(output_dim=8, id_embedding_dim=4, categorical_embedding_dim=4)
SMALL = tr.TrainConfig(
    train_weeks=2,
    batch_size=32,
    max_epochs=2,
    patience=1,
    seeds=(0, 1),
    variants=(tr.Variant("ids"), tr.Variant("no-ids", user_ids=False)),
    device="cpu",
)


@pytest.fixture(scope="module")
def processed(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """The sample run through `shelfsense data` and `shelfsense features`."""
    folder = tmp_path_factory.mktemp("sample") / "processed"
    config = str(REPO_ROOT / "configs/data.yaml")
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["data", "--raw-dir", str(SAMPLE), "--processed-dir", str(folder), "--config", config],
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, ["features", "--processed-dir", str(folder), "--config", config])
    assert result.exit_code == 0, result.output
    yield folder


# ------------------------------------------------------------------ config


def test_repo_config_loads() -> None:
    model_config, config = tr.load_train_config(REPO_ROOT / "configs/retrieval.yaml")
    assert model_config.output_dim == 64
    assert [v.name for v in config.variants] == ["with-customer-ids", "no-customer-ids"]
    assert config.variants[1] == tr.Variant("no-customer-ids", user_ids=False)
    assert len(config.seeds) >= 3  # project rule: at least 3 seeds
    assert (config.experiment, config.model_name, config.alias) == (
        "retrieval",
        "retriever",
        "staging",
    )
    assert config.select_metric == "recall@200"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"ks": (12,)}, "include n_candidates"),
        ({"seeds": (1, 1)}, "seeds"),
        ({"variants": (tr.Variant("a"), tr.Variant("a"))}, "distinct names"),
        ({"device": "tpu"}, "device"),
        ({"batch_size": 1}, "batch_size"),
        ({"learning_rate": 0.0}, "learning_rate"),
    ],
)
def test_bad_settings_are_rejected(change: dict[str, object], message: str) -> None:
    with pytest.raises(RetrievalError, match=message):
        dataclasses.replace(SMALL, **change)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("train", "message"),
    [
        ("  epochs: 3\n", "Unknown train setting"),
        ("  variants:\n    a: {user_ids: maybe}\n", "true or false"),
        ("  variants:\n    a: {colour: true}\n", "settings must be among"),
    ],
)
def test_bad_yaml_is_rejected(tmp_path: Path, train: str, message: str) -> None:
    model = (REPO_ROOT / "configs/retrieval.yaml").read_text().split("\nexperiment:")[0]
    path = tmp_path / "retrieval.yaml"
    path.write_text(f"{model}\ntrain:\n{train}")
    with pytest.raises(RetrievalError, match=message):
        tr.load_train_config(path)


# ------------------------------------------------------------------ pure helpers


def test_training_weeks_count_back_from_the_end_of_train() -> None:
    weeks = tr.training_snapshots(D(2020, 9, 8), 7, 3, first_day=D(2018, 9, 20))
    assert [(w.as_of, w.target_start, w.target_end) for w in weeks] == [
        (D(2020, 9, 1), D(2020, 9, 2), D(2020, 9, 8)),
        (D(2020, 8, 25), D(2020, 8, 26), D(2020, 9, 1)),
        (D(2020, 8, 18), D(2020, 8, 19), D(2020, 8, 25)),
    ]
    # A week that starts on the first day of the data has no history: left out.
    assert len(tr.training_snapshots(D(2020, 9, 8), 7, 3, first_day=D(2020, 8, 19))) == 2


def test_mean_spread() -> None:
    assert tr.mean_spread([0.1, 0.2, 0.3]) == pytest.approx((0.2, 0.1))
    assert tr.mean_spread([0.5]) == (0.5, 0.0)


def result(variant: str, seed: int, recall: float) -> tr.SeedResult:
    return tr.SeedResult(variant, seed, 1, 1, [], {"recall@200": recall}, 0, 0.0)


def test_pick_variant_uses_the_mean_and_ties_go_to_the_first_listed() -> None:
    runs = [result("a", 0, 0.30), result("a", 1, 0.10), result("b", 0, 0.25), result("b", 1, 0.2)]
    assert tr.pick_variant(runs, "recall@200", ["a", "b"]) == "b"  # 0.225 > 0.20
    tied = [result("a", 0, 0.2), result("b", 0, 0.2)]
    assert tr.pick_variant(tied, "recall@200", ["b", "a"]) == "b"


def test_pick_seed_ties_go_to_the_smaller_seed() -> None:
    runs = [result("a", 2, 0.3), result("a", 1, 0.3), result("a", 0, 0.1)]
    assert tr.pick_seed(runs, "recall@200").seed == 1


# ------------------------------------------------------------------ data


def test_training_pairs_and_tensors(processed: Path) -> None:
    data = tr.build_train_data(processed, feat.FeatureConfig(), SMALL)
    assert [w["name"] for w in data.weeks] == ["train-w1", "train-w2"]
    assert data.n_pairs == sum(w["pairs"] for w in data.weeks)
    assert data.items.batch_size == data.log_q.shape[0] == data.item_keys.shape[0] == data.n_pairs
    # Every training customer / article has an id of its own (never the unknown 0).
    assert int(data.users.ids.min()) >= 1 and int(data.items.ids.min()) >= 1
    # log q is the log of each article's share of the pairs: the shares add up to 1.
    shares = {int(k): float(q) for k, q in zip(data.item_keys, data.log_q.exp(), strict=True)}
    assert sum(shares.values()) == pytest.approx(1.0, rel=1e-4)


def test_training_data_never_uses_val_or_test(processed: Path, tmp_path: Path) -> None:
    """Change every val and test purchase: the training tensors must not move."""
    before = tr.build_train_data(processed, feat.FeatureConfig(), SMALL)
    copy = tmp_path / "processed"
    shutil.copytree(processed, copy)
    for name in ("val", "test"):
        path = copy / "split" / f"{name}.parquet"
        week = pl.read_parquet(path)
        week.with_columns(
            pl.col("article_id").reverse(), (pl.col("quantity") * 3).alias("quantity")
        ).write_parquet(path)
    after = tr.build_train_data(copy, feat.FeatureConfig(), SMALL)
    assert after.weeks == before.weeks
    for a, b in [
        (after.users.ids, before.users.ids),
        (after.users.dense, before.users.dense),
        (after.items.categorical, before.items.categorical),
        (after.items.dense, before.items.dense),
        (after.log_q, before.log_q),
    ]:
        assert torch.equal(a, b)


def test_missing_features_give_a_clear_error(processed: Path, tmp_path: Path) -> None:
    copy = tmp_path / "processed"
    shutil.copytree(processed, copy)
    shutil.rmtree(copy / "features" / "val")
    data = tr.build_train_data(copy, feat.FeatureConfig(), SMALL)
    with pytest.raises(FileNotFoundError, match="make features"):
        tr.build_eval_set(copy, "val", data.encoder, ["train"])


# ------------------------------------------------------------------ training


def test_early_stopping_and_ties_go_to_the_later_epoch(
    processed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scores = iter([0.1, 0.2, 0.2, 0.1, 0.1, 0.1, 0.9])
    monkeypatch.setattr(tr, "quick_recall", lambda *args: next(scores))
    config = dataclasses.replace(SMALL, max_epochs=10, patience=3)
    data = tr.build_train_data(processed, feat.FeatureConfig(), config)
    val = tr.build_eval_set(processed, "val", data.encoder, ["train"])
    _, run = tr.train_one(
        SMALL_MODEL, config, config.variants[0], 0, data, val, torch.device("cpu")
    )
    assert run.best_epoch == 3  # epochs 2 and 3 tie at 0.2: the later one wins
    assert run.epochs_run == 6  # 3 epochs without a new best after epoch 3
    assert [h["epoch"] for h in run.history] == [1, 2, 3, 4, 5, 6]


def test_same_seed_same_model(processed: Path) -> None:
    data = tr.build_train_data(processed, feat.FeatureConfig(), SMALL)
    val = tr.build_eval_set(processed, "val", data.encoder, ["train"])
    runs = [
        tr.train_one(SMALL_MODEL, SMALL, SMALL.variants[0], 7, data, val, torch.device("cpu"))[1]
        for _ in range(2)
    ]
    assert runs[0].history == runs[1].history
    assert runs[0].val == runs[1].val
    assert all(torch.equal(runs[0].state[k], runs[1].state[k]) for k in runs[0].state)


def test_no_ids_variant_has_no_customer_embedding(processed: Path) -> None:
    data = tr.build_train_data(processed, feat.FeatureConfig(), SMALL)
    val = tr.build_eval_set(processed, "val", data.encoder, ["train"])
    model, _ = tr.train_one(
        SMALL_MODEL, SMALL, SMALL.variants[1], 0, data, val, torch.device("cpu")
    )
    assert model.user_tower.id_embedding is None
    assert model.item_tower.id_embedding is not None


def test_run_training_scores_test_only_for_the_chosen_variant(processed: Path) -> None:
    report, models, _ = tr.run_training(processed, SMALL_MODEL, SMALL, feat.FeatureConfig())
    assert len(report.runs) == 4  # 2 variants x 2 seeds
    for run in report.runs:
        assert (run.test is not None) == (run.variant == report.chosen_variant)
        assert run.val["n_customers"] > 0
    assert set(models) == {0, 1}
    assert set(report.summary[report.chosen_variant]) == {"val", "test"}
    mean, spread = report.summary[report.chosen_variant]["val"]["recall@200"]
    assert 0.0 <= mean <= 1.0 and spread >= 0.0
    # The JSON report holds scores, never customer or article ids.
    text = report.to_json()
    assert "customer_id" not in text and '"state"' not in text
    assert json.loads(text)["chosen_variant"] == report.chosen_variant


# ------------------------------------------------------------------ CLI + MLflow


def test_cli_logs_runs_and_registers_the_retriever(
    processed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "retrieval.yaml"
    config.write_text(
        "model:\n  output_dim: 8\n  id_embedding_dim: 4\n  categorical_embedding_dim: 4\n"
        "  hidden_dims: [16]\n"
        "experiment: retrieval\n"
        "train:\n  train_weeks: 2\n  batch_size: 32\n  max_epochs: 2\n  seeds: [0, 1, 2]\n"
        "  device: cpu\n"
        "  variants:\n    with-customer-ids: {}\n    no-customer-ids: {user_ids: false}\n"
        "register:\n  model_name: retriever\n  alias: staging\n"
    )
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    client = MlflowClient(uri)
    client.create_experiment("retrieval", artifact_location=(tmp_path / "art").as_uri())
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(REPO_ROOT)
    report = tmp_path / "two_tower.json"

    result = CliRunner().invoke(
        app,
        [
            "train-retriever",
            "--processed-dir",
            str(processed),
            "--config",
            str(config),
            "--report",
            str(report),
        ],
    )
    assert result.exit_code == 0, result.output
    saved = json.loads(report.read_text())
    assert saved["registered_version"] == "1"

    experiment = client.get_experiment_by_name("retrieval")
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id], max_results=20)
    assert len(runs) == 6  # 2 variants x 3 seeds
    for run in runs:
        chosen = run.data.tags["chosen_on_val"] == "true"
        assert "val/recall_at_200" in run.data.metrics and "train_loss" in run.data.metrics
        assert ("test/recall_at_200" in run.data.metrics) == chosen
        assert run.data.params["model"] == "two-tower"
        assert run.data.tags["data.raw_snapshot_sha256"]
    # One value per epoch for the training curve.
    history = client.get_metric_history(runs[0].info.run_id, "train_loss")
    assert [m.step for m in history] == list(range(1, len(history) + 1))

    version = client.get_model_version_by_alias("retriever", "staging")
    assert str(version.version) == "1"
    assert version.tags["variant"] == saved["chosen_variant"]

    model, encoder = tr.load_registered(uri)
    data = tr.build_train_data(processed, feat.FeatureConfig(), SMALL)
    users = encoder.users.encode(
        pl.read_parquet(processed / "features" / "val" / "user_features.parquet")
    )
    vectors = model.user_vectors(users)
    assert vectors.shape == (users.batch_size, 8)
    assert torch.allclose(vectors.norm(dim=1), torch.ones(users.batch_size), atol=1e-5)
    assert encoder.items.id_vocab == data.encoder.items.id_vocab


def test_cli_fails_early_without_raw_snapshot(
    processed: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    copy = tmp_path / "processed"
    shutil.copytree(processed, copy)
    (copy / "raw_snapshot.json").unlink()
    result = CliRunner().invoke(app, ["train-retriever", "--processed-dir", str(copy)])
    assert result.exit_code == 1
    assert "raw_snapshot.json" in caplog.text
    assert "Training on" not in caplog.text
