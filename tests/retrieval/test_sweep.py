"""Tests for the two-tower sweep (shelfsense.retrieval.sweep, experiment branch only).

Like test_train.py, the training tests use the made-up sample in tests/fixtures/: the
scores mean nothing there, only the mechanics are checked.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from shelfsense.cli import app
from shelfsense.data import features as feat
from shelfsense.retrieval import RetrievalError
from shelfsense.retrieval import sweep as sw
from shelfsense.retrieval import train as tr
from shelfsense.retrieval.model import ModelConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = REPO_ROOT / "tests" / "fixtures" / "hm_sample"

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
    folder = tmp_path_factory.mktemp("sample") / "processed"
    config = str(REPO_ROOT / "configs/data.yaml")
    runner = CliRunner()
    for command in (
        ["data", "--raw-dir", str(SAMPLE), "--processed-dir", str(folder), "--config", config],
        ["features", "--processed-dir", str(folder), "--config", config],
    ):
        result = runner.invoke(app, command)
        assert result.exit_code == 0, result.output
    yield folder


def test_repo_sweep_config_loads_and_gives_seven_settings() -> None:
    sweep = sw.load_sweep_config()
    model, train = tr.load_train_config()
    settings = sw.make_settings(sweep, model, train)
    assert len(settings) == 7  # base + 2 other values for each of 3 knobs
    assert settings[0].changes == {}
    assert all(len(s.changes) == 1 for s in settings[1:])
    assert {s.train.experiment for s in settings} == {"retrieval-sweep"}


def test_settings_change_the_right_section() -> None:
    sweep = sw.SweepConfig(axes={"output_dim": (32, 64), "batch_size": (16, 32)})
    settings = sw.make_settings(sweep, SMALL_MODEL, SMALL)
    by_name = {s.name: s for s in settings}
    assert list(by_name) == ["dim8-b32", "dim32-b32", "dim64-b32", "dim8-b16"]
    assert by_name["dim32-b32"].model.output_dim == 32
    assert by_name["dim8-b16"].train.batch_size == 16
    assert by_name["dim8-b16"].model.output_dim == 8


def test_grid_tries_every_combination_base_first() -> None:
    sweep = sw.SweepConfig(axes={"output_dim": (8, 16), "batch_size": (16, 32)}, grid=True)
    settings = sw.make_settings(sweep, SMALL_MODEL, SMALL)
    assert len(settings) == 4
    assert settings[0].name == "dim8-b32" and settings[0].changes == {}


@pytest.mark.parametrize(
    ("axes", "message"),
    [
        ({}, "at least one knob"),
        ({"hidden_dims": (1,)}, "unknown knob"),
        ({"output_dim": (32, 32)}, "distinct"),
    ],
)
def test_bad_sweep_configs_are_rejected(axes: dict[str, tuple[float, ...]], message: str) -> None:
    with pytest.raises(RetrievalError, match=message):
        sw.SweepConfig(axes=axes)


def test_bad_values_are_rejected_when_settings_are_made() -> None:
    sweep = sw.SweepConfig(axes={"temperature": (0.0,)})
    with pytest.raises(RetrievalError, match="temperature"):
        sw.make_settings(sweep, SMALL_MODEL, SMALL)


def result(name: str, recall: float) -> sw.SettingResult:
    return sw.SettingResult(name, {}, {}, 32, 1, {}, {"val": {"recall@200": [recall, 0.0]}})


def test_winner_uses_the_mean_and_ties_go_to_the_base() -> None:
    assert sw.pick_winner([result("base", 0.2), result("a", 0.3)]) == "a"
    assert sw.pick_winner([result("base", 0.3), result("a", 0.3)]) == "base"


def test_run_sweep_tests_only_the_winner_and_the_base(processed: Path) -> None:
    sweep = sw.SweepConfig(axes={"output_dim": (4, 8, 16)}, variant="no-ids", latency_queries=20)
    report = sw.run_sweep(processed, sweep, SMALL_MODEL, SMALL, feat.FeatureConfig())
    assert [s.name for s in report.settings] == ["dim8", "dim4", "dim16"]
    assert report.base == "dim8"
    for setting in report.settings:
        assert len(setting.runs) == 2  # one per seed
        tested = setting.name in (report.winner, report.base)
        assert ("test" in setting.summary) == tested
        assert all((run.test is not None) == tested for run in setting.runs)
        assert setting.index_cost["flat_p95_ms"] > 0
        assert setting.summary["cost"]["epochs_run"][0] >= 1
    # Longer vectors = more weights and a bigger index.
    sizes = {s.name: (s.n_parameters, s.index_cost["flat_index_mb"]) for s in report.settings}
    assert sizes["dim4"] < sizes["dim8"] < sizes["dim16"]
    text = report.to_json()
    assert "customer_id" not in text and '"state"' not in text
    assert "| dim8" in sw.markdown_table(report)


def test_unknown_variant_is_rejected(processed: Path) -> None:
    sweep = sw.SweepConfig(axes={"output_dim": (4,)}, variant="nope")
    with pytest.raises(RetrievalError, match="not in train variants"):
        sw.run_sweep(processed, sweep, SMALL_MODEL, SMALL, feat.FeatureConfig())


def test_cli_logs_every_run_and_registers_nothing(
    processed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "retrieval.yaml"
    config.write_text(
        "model:\n  output_dim: 8\n  id_embedding_dim: 4\n  categorical_embedding_dim: 4\n"
        "  hidden_dims: [16]\n"
        "train:\n  train_weeks: 2\n  batch_size: 32\n  max_epochs: 2\n  seeds: [0, 1, 2]\n"
        "  device: cpu\n  variants:\n    no-customer-ids: {user_ids: false}\n"
    )
    sweep_config = tmp_path / "sweep.yaml"
    sweep_config.write_text("axes:\n  temperature: [0.05, 0.1]\nlatency_queries: 10\n")
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    client = MlflowClient(uri)
    client.create_experiment("retrieval-sweep", artifact_location=(tmp_path / "art").as_uri())
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(REPO_ROOT)
    report = tmp_path / "sweep.json"

    out = CliRunner().invoke(
        app,
        [
            "sweep-retriever",
            "--processed-dir",
            str(processed),
            "--sweep-config",
            str(sweep_config),
            "--config",
            str(config),
            "--report",
            str(report),
        ],
    )
    assert out.exit_code == 0, out.output
    saved = json.loads(report.read_text())
    assert [s["name"] for s in saved["settings"]] == ["t0.05", "t0.1"]

    experiment = client.get_experiment_by_name("retrieval-sweep")
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id], max_results=20)
    assert len(runs) == 6  # 2 settings x 3 seeds
    for run in runs:
        winner = run.data.tags["sweep_winner"] == "true"
        base = run.data.tags["sweep_base"] == "true"
        assert ("test/recall_at_200" in run.data.metrics) == (winner or base)
        assert "val/recall_at_200" in run.data.metrics
    assert client.search_registered_models() == []
