"""Tests for training the ranker (shelfsense.ranking.train).

They run on the made-up sample in tests/fixtures/ (60 articles) with ranker data built
from a tiny untrained retriever and 10 candidates per customer. The scores mean nothing
here; the tests check the mechanics: features become the right numbers, early stopping
keeps the later round on a tie, only the chosen variant is scored on test, and the
registered model loads back and predicts the same.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest
import torch
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from shelfsense.cli import app
from shelfsense.data import features as feat
from shelfsense.ranking import RankingError
from shelfsense.ranking import dataset as rd
from shelfsense.ranking import train as rt
from shelfsense.retrieval import train as tr
from shelfsense.retrieval.model import ModelConfig, TwoTowerModel

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = REPO_ROOT / "tests" / "fixtures" / "hm_sample"
# Tiny trees so a few rounds run in well under a second on the sample.
TINY: dict[str, Any] = {
    "learning_rate": 0.1,
    "num_leaves": 4,
    "min_data_in_leaf": 2,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 1,
}
SETTINGS = rt.TrainConfig(
    variants=(rt.Variant("lambdarank"), rt.Variant("binary", "binary")),
    seeds=(0, 1),
    max_rounds=8,
    patience=3,
    params=TINY,
)


@pytest.fixture(scope="module")
def processed(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """The sample run through `data`, `features` and the ranker dataset (10 candidates)."""
    folder = tmp_path_factory.mktemp("sample") / "processed"
    config = str(REPO_ROOT / "configs/data.yaml")
    runner = CliRunner()
    for args in (
        ["data", "--raw-dir", str(SAMPLE), "--processed-dir", str(folder)],
        ["features", "--processed-dir", str(folder)],
    ):
        result = runner.invoke(app, [*args, "--config", config])
        assert result.exit_code == 0, result.output
    settings = tr.TrainConfig(train_weeks=2, seeds=(0,), device="cpu")
    encoder = tr.build_train_data(folder, feat.FeatureConfig(), settings).encoder
    torch.manual_seed(0)
    model = TwoTowerModel(
        encoder.users.spec,
        encoder.items.spec,
        ModelConfig(output_dim=8, id_embedding_dim=4, categorical_embedding_dim=4),
    )
    dataset = rd.DatasetConfig(n_candidates=10, customers_per_chunk=7, device="cpu")
    rd.build_dataset(folder, model, encoder, dataset, {"model_name": "retriever", "version": "1"})
    yield folder


# ------------------------------------------------------------------ config


def test_repo_config_loads() -> None:
    config = rt.load_train_config(REPO_ROOT / "configs/ranker.yaml")
    assert [v.objective for v in config.variants] == ["lambdarank", "binary"]
    assert config.seeds == (0, 1, 2)  # at least 3 seeds (project rule)
    assert config.eval_at == 12
    assert config.select_metric == "map@12"
    assert (config.model_name, config.alias) == ("ranker", "staging")
    assert config.params["learning_rate"] > 0


@pytest.mark.parametrize(
    ("train", "message"),
    [
        ("  seeds: []\n", "seeds"),
        ("  seeds: [1, 1]\n", "seeds"),
        ("  max_rounds: 0\n", "max_rounds"),
        ("  variants:\n    - {name: a, objective: regression}\n", "objective"),
        ("  variants:\n    - {name: a}\n    - {name: a}\n", "unique"),
        ("  variants:\n    - {name: a, depth: 3}\n", "variants"),
        ("  select_metric: map@200\n", "select_metric"),
        ("  params: {objective: binary}\n", "set by the code"),
        ("  params: [1]\n", "params"),
        ("  colour: red\n", "Unknown"),
    ],
)
def test_bad_config_is_rejected(tmp_path: Path, train: str, message: str) -> None:
    path = tmp_path / "ranker.yaml"
    path.write_text("train:\n" + train)
    with pytest.raises(RankingError, match=message):
        rt.load_train_config(path)


def test_missing_train_section_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "ranker.yaml"
    path.write_text("dataset:\n  n_candidates: 10\n")
    with pytest.raises(RankingError, match="train"):
        rt.load_train_config(path)


# ------------------------------------------------------------------ features -> numbers


def frame(colours: list[str | None], ages: list[str | None]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "price": [1.0, None, 3.0][: len(colours)],
            "has_history": [True, False, None][: len(colours)],
            "colour": pl.Series(colours, dtype=pl.Categorical),
            "age_bucket": pl.Series(ages, dtype=pl.Enum(["16-24", "25-34", "35+"])),
        }
    )


def test_feature_spec_codes_categories_from_train_only() -> None:
    columns = ["price", "has_history", "colour", "age_bucket"]
    spec = rt.FeatureSpec.fit(frame(["red", "blue", "red"], ["35+", None, "16-24"]), columns)
    assert spec.categories["colour"] == ("blue", "red")  # sorted, seen in train
    assert spec.categories["age_bucket"] == ("16-24", "25-34", "35+")  # the Enum's own list
    assert spec.categorical == ["colour", "age_bucket"]
    x = spec.matrix(frame(["red", "green", None], ["25-34", "35+", None]))
    assert x.dtype == np.float32
    expected = [[1, 1, 1, 1], [np.nan, 0, np.nan, 2], [3, np.nan, np.nan, np.nan]]
    # "green" was never seen in train, so it is missing, like an empty value.
    np.testing.assert_array_equal(x, np.array(expected, dtype=np.float32))


def test_feature_spec_matrix_is_the_same_in_slices(monkeypatch: pytest.MonkeyPatch) -> None:
    columns = ["price", "has_history", "colour", "age_bucket"]
    spec = rt.FeatureSpec.fit(frame(["red", "blue", "red"], ["35+", None, "16-24"]), columns)
    table = frame(["red", "green", None], ["25-34", "35+", None])
    whole = spec.matrix(table)
    monkeypatch.setattr(rt, "MATRIX_CHUNK_ROWS", 2)  # 3 rows = 2 slices
    np.testing.assert_array_equal(spec.matrix(table), whole)
    assert spec.matrix(table.head(0)).shape == (0, 4)


def test_feature_spec_round_trip(tmp_path: Path) -> None:
    spec = rt.FeatureSpec.fit(frame(["red", "blue", "red"], ["35+", None, "16-24"]), ["colour"])
    assert rt.FeatureSpec.load(spec.save(tmp_path)) == spec


def test_feature_spec_needs_every_column() -> None:
    with pytest.raises(RankingError, match="no column"):
        rt.FeatureSpec.fit(frame(["red"], ["35+"]), ["size"])
    spec = rt.FeatureSpec(("size",), {})
    with pytest.raises(RankingError, match="size"):
        spec.matrix(frame(["red"], ["35+"]))


def test_group_sizes_and_groups_with_purchase() -> None:
    rows = pl.DataFrame({"customer_id": list("aabbbc"), "label": [0, 0, 0, 1, 0, 1]})
    np.testing.assert_array_equal(rt.group_sizes(rows["customer_id"]), [2, 3, 1])
    kept = rt.only_groups_with_purchase(rows)
    assert kept["customer_id"].to_list() == list("bbbc")
    with pytest.raises(RankingError, match="not grouped"):
        rt.group_sizes(pl.Series(list("aba")))


# ------------------------------------------------------------------ training


def env(iteration: int, value: float) -> Any:
    return SimpleNamespace(
        iteration=iteration, evaluation_result_list=[("val", "ndcg@12", value, True)]
    )


def test_early_stopping_ties_go_to_the_later_round() -> None:
    stopper = rt._EarlyStopping(patience=2, metric="ndcg@12")
    for i, value in enumerate([0.1, 0.3, 0.2, 0.3]):
        stopper(env(i, value))
    assert stopper.best_round == 4  # 0.3 again in round 4: the later round wins
    stopper(env(4, 0.1))
    with pytest.raises(lgb.callback.EarlyStopException) as stop:
        stopper(env(5, 0.2))  # two rounds without a new best
    assert stop.value.best_iteration == 3  # LightGBM counts from 0
    assert stopper.history == [0.1, 0.3, 0.2, 0.3, 0.1, 0.2]


def test_early_stopping_needs_the_metric() -> None:
    stopper = rt._EarlyStopping(patience=2, metric="ndcg@12")
    with pytest.raises(RankingError, match="ndcg@12"):
        stopper(SimpleNamespace(iteration=0, evaluation_result_list=[]))  # type: ignore[arg-type]


def test_top_lists_order_by_score_then_retriever_rank() -> None:
    rows = pl.DataFrame(
        {
            "customer_id": ["a", "a", "a", "b", "b"],
            "article_id": ["x", "y", "z", "x", "y"],
            "tt_rank": [1, 2, 3, 1, 2],
        }
    )
    lists = rt.top_lists(rows, np.array([0.1, 0.5, 0.5, 0.2, 0.1]), k=2)
    assert lists == {"a": ["y", "z"], "b": ["x", "y"]}  # y and z tie: y had the better rank


def result(variant: str, seed: int, score: float) -> rt.SeedResult:
    return rt.SeedResult(variant, seed, 1, 1, [0.0], 0.0, val={"map@12": score})


def test_pick_variant_uses_the_mean_and_ties_go_to_the_first_listed() -> None:
    runs = [result("a", 0, 0.2), result("a", 1, 0.0), result("b", 0, 0.1), result("b", 1, 0.1)]
    assert rt.pick_variant(runs, "map@12", ["a", "b"]) == "a"
    assert rt.pick_variant(runs, "map@12", ["b", "a"]) == "b"
    runs[0].val["map@12"] = 0.3
    assert rt.pick_variant(runs, "map@12", ["b", "a"]) == "a"


def test_pick_seed_ties_go_to_the_smaller_seed() -> None:
    runs = [result("a", 2, 0.2), result("a", 1, 0.2), result("a", 0, 0.1)]
    assert rt.pick_seed(runs, "map@12").seed == 1


def test_run_training_scores_test_only_for_the_chosen_variant(processed: Path) -> None:
    report, boosters, spec = rt.run_training(processed, SETTINGS)
    assert sorted(boosters) == [0, 1]
    assert {(r.variant, r.seed) for r in report.runs} == {
        (v, s) for v in ("lambdarank", "binary") for s in (0, 1)
    }
    for run in report.runs:
        assert 1 <= run.best_round <= run.rounds_run <= SETTINGS.max_rounds
        assert len(run.history) == run.rounds_run
        assert run.val["n_customers"] > 0
        assert (run.test is not None) == (run.variant == report.chosen_variant)
        assert sum(run.importance.values()) == pytest.approx(1.0) or not any(
            run.importance.values()
        )
    assert set(report.summary[report.chosen_variant]) == {"val", "test"}
    assert set(report.retriever_order) == {"val", "test"}
    # Every val/test buyer is scored, like every other model in docs/eval_report.md.
    val_buyers = pl.read_parquet(processed / "split" / "val.parquet")["customer_id"].n_unique()
    assert report.retriever_order["val"]["n_customers"] == val_buyers
    assert report.features == list(spec.features)
    assert report.dataset["retriever"]["version"] == "1"
    assert list(report.importance) == sorted(
        report.importance, key=lambda f: (-report.importance[f][0], f)
    )
    json.loads(report.to_json())  # saves as JSON


def test_same_seed_same_model(processed: Path) -> None:
    one = rt.TrainConfig(seeds=(0,), max_rounds=5, patience=5, params=TINY)
    first, _, _ = rt.run_training(processed, one)
    second, _, _ = rt.run_training(processed, one)
    assert first.runs[0].history == second.runs[0].history
    assert first.runs[0].val == pytest.approx(second.runs[0].val)


def test_a_perfect_scorer_beats_the_retriever_order(processed: Path) -> None:
    """Sanity check of the scoring path: ranking bought articles first can only help."""
    spec = rt.FeatureSpec(("label",), {})
    lists = rt.rerank_split(processed, "val", spec, {"perfect": lambda x: x[:, 0]}, k=12)
    scores = rt.score_lists(lists, rt.eval_week(processed, "val"), (12,))
    assert scores["perfect"]["map@12"] >= scores[rt.RETRIEVER_ORDER]["map@12"]
    assert scores["perfect"]["recall@12"] >= scores[rt.RETRIEVER_ORDER]["recall@12"]


def test_missing_ranker_data_gives_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="ranker-dataset"):
        rt.run_training(tmp_path, SETTINGS)


def test_feature_importance_chart(processed: Path, tmp_path: Path) -> None:
    report, _, _ = rt.run_training(processed, rt.TrainConfig(seeds=(0,), max_rounds=3, params=TINY))
    path = rt.plot_importance(report, tmp_path / "chart.png")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# ------------------------------------------------------------------ the whole command


def test_cli_logs_runs_and_registers_the_ranker(
    processed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = tmp_path / "processed"
    shutil.copytree(processed, copy)
    config = tmp_path / "ranker.yaml"
    config.write_text(
        "train:\n"
        "  variants:\n    - {name: lambdarank, objective: lambdarank}\n"
        "    - {name: binary, objective: binary}\n"
        "  seeds: [0, 1]\n  max_rounds: 6\n  patience: 3\n"
        f"  params: {json.dumps(TINY)}\n"
        "  experiment: ranking\n"
        "register:\n  model_name: ranker\n  alias: staging\n"
    )
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    client = MlflowClient(uri)
    client.create_experiment("ranking", artifact_location=(tmp_path / "a").as_uri())
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(REPO_ROOT)
    report, plot = tmp_path / "ranker.json", tmp_path / "importance.png"
    result = CliRunner().invoke(
        app,
        [
            "train-ranker",
            "--processed-dir",
            str(copy),
            "--config",
            str(config),
            "--report",
            str(report),
            "--plot",
            str(plot),
        ],
    )
    assert result.exit_code == 0, result.output
    saved = json.loads(report.read_text())
    assert saved["registered_version"] == "1"
    assert plot.is_file()
    experiment = client.get_experiment_by_name("ranking")
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 4
    chosen = [r for r in runs if r.data.tags["chosen_on_val"] == "true"]
    assert len(chosen) == 2
    assert all("test/map_at_12" in r.data.metrics for r in chosen)
    by_name = {r.info.run_name: r for r in runs}
    for run in saved["runs"]:
        logged = by_name[f"ranker-{run['variant']}-seed{run['seed']}"]
        curve = client.get_metric_history(logged.info.run_id, "lgb_val_ndcg_at_12")
        assert [m.step for m in curve] == list(range(1, run["rounds_run"] + 1))

    version = client.get_model_version_by_alias("ranker", "staging")
    assert version.tags["retriever_version"] == "1"
    assert version.tags["variant"] == saved["chosen_variant"]
    assert version.tags["seed"] == str(saved["registered_seed"])

    booster, spec = rt.load_registered(uri)
    assert list(spec.features) == saved["features"]
    rows = pl.read_parquet(copy / rd.RANKER_FOLDER / "test" / "part-00000.parquet")
    scores = np.asarray(booster.predict(spec.matrix(rows)))
    assert np.isfinite(scores).all()
    assert scores.shape == (rows.height,)


def test_cli_fails_clearly_without_ranker_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    (tmp_path / "raw_snapshot.json").write_text("{}")
    result = CliRunner().invoke(app, ["train-ranker", "--processed-dir", str(tmp_path)])
    assert result.exit_code == 1
