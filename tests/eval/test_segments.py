"""Tests for scoring the models per customer segment (shelfsense.eval.segments).

* Small hand-made numbers, where the right answer is known: who is new, AP per customer,
  a bootstrap of identical values.
* The whole run on the made-up sample in tests/fixtures/ (ranker data from a tiny
  untrained retriever, 10 candidates). The scores mean nothing there; the test checks
  that every buyer lands in exactly one segment, that the segments add up to "all", and
  that the MLflow run holds the numbers.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
import torch
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from shelfsense.cli import app
from shelfsense.data import features as feat
from shelfsense.eval import segments as sg
from shelfsense.ranking import dataset as rd
from shelfsense.retrieval import train as tr
from shelfsense.retrieval.model import ModelConfig, TwoTowerModel

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = REPO_ROOT / "tests" / "fixtures" / "hm_sample"


# ------------------------------------------------------------------ hand-made numbers


def test_customer_segments_uses_has_history() -> None:
    users = pl.DataFrame({"customer_id": ["a", "b"], "has_history": [True, False]})
    assert sg.customer_segments(users) == {"a": sg.RETURNING, "b": sg.NEW}


def test_customer_segments_needs_the_column() -> None:
    with pytest.raises(sg.SegmentError, match="has_history"):
        sg.customer_segments(pl.DataFrame({"customer_id": ["a"]}))


def test_split_relevant_puts_each_buyer_in_one_segment() -> None:
    parts = sg.split_relevant({"a": {"x"}, "b": {"y"}}, {"a": sg.RETURNING, "b": sg.NEW})
    assert parts == {sg.RETURNING: {"a": {"x"}}, sg.NEW: {"b": {"y"}}}


def test_split_relevant_refuses_a_buyer_without_features() -> None:
    with pytest.raises(sg.SegmentError, match="no row in the test user features"):
        sg.split_relevant({"a": {"x"}}, {})


def test_per_customer_matches_the_mean_metrics() -> None:
    recs = {"a": ["x", "y"], "b": ["z"]}
    relevant = {"a": {"y"}, "b": {"z", "w"}, "c": set()}
    values = sg.per_customer(recs, relevant, 12)
    # a: hit at rank 2 -> precision 1/2, one relevant -> AP 0.5. b: hit at rank 1 of 2.
    assert values["map@12"].tolist() == [0.5, 0.5]
    assert values["recall@12"].tolist() == [1.0, 0.5]


def test_bootstrap_of_identical_values_has_no_spread() -> None:
    spread = sg.bootstrap_mean(np.full(50, 0.25), times=20, seed=0)
    assert spread == {"value": 0.25, "std": 0.0, "low": 0.25, "high": 0.25}


def test_bootstrap_is_repeatable_and_brackets_the_mean() -> None:
    values = np.random.default_rng(1).random(200)
    first = sg.bootstrap_mean(values, times=100, seed=3)
    assert first == sg.bootstrap_mean(values, times=100, seed=3)
    assert first["low"] < first["value"] < first["high"]
    assert first["std"] > 0


def test_retriever_mismatch_is_refused() -> None:
    ranker = {"model_name": "ranker", "version": "2", "retriever_version": "1"}
    with pytest.raises(sg.SegmentError, match="make ranker-dataset"):
        sg.check_retriever(ranker, {"retriever": {"version": "3"}})
    sg.check_retriever(ranker, {"retriever": {"version": "1"}})


# ------------------------------------------------------------------ the whole run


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


def reverse_retriever_order(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """A stand-in ranker: the retriever's worst candidate first."""
    return np.asarray(x[:, 0], dtype=np.float64)


FAKE_SPEC = SimpleNamespace(
    matrix=lambda frame: frame.select("tt_rank").cast(pl.Float32).to_numpy()
)
RANKER = {"model_name": "ranker", "alias": "production", "version": "1", "retriever_version": "1"}


def test_run_segments_on_the_sample(processed: Path) -> None:
    report = sg.run_segments(
        processed, reverse_retriever_order, FAKE_SPEC, RANKER, bootstrap_times=20
    )
    assert set(report.scores) == {"popularity-recent-14d", "retriever-order", sg.RANKER}
    total = report.scores[sg.RANKER]["all"]["n_customers"]
    assert report.customers[sg.RETURNING] + report.customers[sg.NEW] == total > 0
    for model, by_segment in report.scores.items():
        parts = [by_segment[name] for name in sg.SEGMENTS]
        # The overall MAP@12 is the buyer-weighted mean of the two segments.
        weighted = sum(p["map@12"] * p["n_customers"] for p in parts) / total
        assert by_segment["all"]["map@12"] == pytest.approx(weighted), model
        for name in (*sg.SEGMENTS, "all"):
            spread = report.spread[model][name]["map@12"]
            assert spread["value"] == pytest.approx(by_segment[name]["map@12"])


def test_log_to_mlflow_and_report(
    processed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    client = MlflowClient(uri)
    client.create_experiment(sg.EXPERIMENT, artifact_location=(tmp_path / "a").as_uri())
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(REPO_ROOT)
    report = sg.run_segments(
        processed, reverse_retriever_order, FAKE_SPEC, RANKER, bootstrap_times=5
    )
    run_id = sg.log_to_mlflow(report, processed)
    metrics = client.get_run(run_id).data.metrics
    tags = client.get_run(run_id).data.tags
    assert tags["ranker_version"] == "1"
    assert metrics[f"customers/{sg.NEW}"] == report.customers[sg.NEW]
    assert metrics["test/returning/ranker/map_at_12"] == pytest.approx(
        report.scores[sg.RANKER][sg.RETURNING]["map@12"]
    )
    assert "test/new/ranker/map_at_12_std" in metrics
    path = tmp_path / "segments.json"
    sg.write_report(report, path)
    assert path.is_file()
