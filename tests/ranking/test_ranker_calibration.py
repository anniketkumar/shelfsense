"""Tests for calibrating the ranker (shelfsense.ranking.calibrate).

Two kinds of test:

* Small hand-made numbers, where the right answer is known: an ECE worked out on paper,
  a ranker that is over-confident by a known amount, ties in the top 12.
* The whole command on the made-up sample in tests/fixtures/ (a tiny ranker trained on
  ranker data from an untrained retriever). The scores mean nothing there; the test
  checks the mechanics: the curve is saved with the ranker's version, loads back,
  predicts the same, and refuses a ranker version it was not fitted for.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import torch
from mlflow.tracking import MlflowClient
from sklearn.isotonic import IsotonicRegression
from typer.testing import CliRunner

from shelfsense.cli import app
from shelfsense.data import features as feat
from shelfsense.ranking import RankingError
from shelfsense.ranking import calibrate as rc
from shelfsense.ranking import dataset as rd
from shelfsense.retrieval import train as tr
from shelfsense.retrieval.model import ModelConfig, TwoTowerModel

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = REPO_ROOT / "tests" / "fixtures" / "hm_sample"
TINY: dict[str, Any] = {
    "learning_rate": 0.1,
    "num_leaves": 4,
    "min_data_in_leaf": 2,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 1,
}

# ------------------------------------------------------------------ config


def test_repo_config_loads() -> None:
    config = rc.load_calibration_config(REPO_ROOT / "configs/ranker.yaml")
    assert (config.fit_split, config.eval_split) == ("val", "test")
    assert config.top_k == 12
    assert config.bootstrap >= 100
    assert (config.model_name, config.alias) == ("ranker", "staging")


@pytest.mark.parametrize(
    ("section", "message"),
    [
        ("  fit_split: test\n", "different weeks"),
        ("  eval_split: train\n", "must be one of"),
        ("  bins: 0\n", "bins"),
        ("  top_k: 1.5\n", "top_k"),
        ("  bootstrap: -1\n", "bootstrap"),
        ("  min_probability: 0.5\n", "min_probability"),
        ("  colour: red\n", "Unknown"),
    ],
)
def test_bad_config_is_rejected(tmp_path: Path, section: str, message: str) -> None:
    path = tmp_path / "ranker.yaml"
    path.write_text("calibrate:\n" + section)
    with pytest.raises(RankingError, match=message):
        rc.load_calibration_config(path)


def test_missing_section_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "ranker.yaml"
    path.write_text("train:\n  seeds: [0]\n")
    with pytest.raises(RankingError, match="calibrate"):
        rc.load_calibration_config(path)


# ------------------------------------------------------------------ the curves


def _over_confident(n: int, seed: int) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Scores whose sigmoid is far too high: the real chance is sigmoid(score - 3)."""
    rng = np.random.default_rng(seed)
    scores = rng.normal(-2.0, 1.5, n)
    labels = (rng.random(n) < rc.sigmoid(scores - 3.0)).astype(np.float64)
    return scores, labels


def test_isotonic_matches_scikit_learn_and_never_decreases() -> None:
    scores, labels = _over_confident(5000, 0)
    curve = rc.IsotonicCurve.fit(scores, labels)
    reference = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(scores, labels)
    grid = np.linspace(scores.min() - 1, scores.max() + 1, 997)
    np.testing.assert_allclose(curve.predict(grid), reference.predict(grid), atol=1e-12)
    assert np.all(np.diff(curve.predict(grid)) >= 0)
    # Outside the fitted range the end values are kept (no extrapolation past 0 or 1).
    assert curve.predict(np.array([-100.0]))[0] == curve.y[0]
    assert curve.predict(np.array([100.0]))[0] == curve.y[-1]


def test_calibration_fixes_an_over_confident_ranker() -> None:
    fit_scores, fit_labels = _over_confident(200_000, 1)
    check_scores, check_labels = _over_confident(200_000, 2)
    curve = rc.IsotonicCurve.fit(fit_scores, fit_labels)
    platt = rc.PlattCurve.fit(fit_scores, fit_labels)
    customer = np.arange(len(check_scores)) // 100  # 2,000 "customers" of 100 rows
    week = rc.ScoredWeek(
        customer, check_scores, check_labels, np.ones(len(check_scores), dtype=bool)
    )
    config = rc.CalibrationConfig(bootstrap=0)
    before, _ = rc.measure(week, rc.sigmoid(check_scores), None, config, [])
    after, bins = rc.measure(week, curve.predict(check_scores), None, config, [])
    assert before["ece"]["value"] > 0.05
    assert after["ece"]["value"] < 0.005
    assert after["brier"]["value"] < before["brier"]["value"]
    assert after["log_loss"]["value"] < before["log_loss"]["value"]
    assert abs(after["mean_prediction"]["value"] - after["real_rate"]["value"]) < 0.002
    assert len(bins) == config.bins
    # Platt finds the shift that was built in: chance = sigmoid(1 * score - 3).
    assert platt.a == pytest.approx(1.0, abs=0.1)
    assert platt.b == pytest.approx(-3.0, abs=0.2)


def test_curve_must_not_decrease() -> None:
    with pytest.raises(RankingError, match="must not decrease"):
        rc.IsotonicCurve((0.0, 1.0), (0.5, 0.2))
    with pytest.raises(RankingError, match="between 0 and 1"):
        rc.IsotonicCurve((0.0, 1.0), (0.5, 1.2))


def test_calibration_json_round_trip() -> None:
    calibration = rc.Calibration(
        rc.IsotonicCurve((-1.0, 0.0, 2.0), (0.0, 0.01, 1.0)), "ranker", "4", "val", 10, 0.1, 1e-4
    )
    again = rc.Calibration.from_json(calibration.to_json())
    assert again == calibration
    scores = np.array([-5.0, -0.5, 1.0, 9.0])
    # Never exactly 0 or 1: kept between min_probability and 1 - min_probability.
    np.testing.assert_allclose(again.predict(scores), [1e-4, 0.005, 0.505, 1 - 1e-4])
    with pytest.raises(RankingError, match="isotonic"):
        rc.Calibration.from_json(calibration.to_json().replace("raw_score", "probability"))


def test_order_of_candidates_does_not_change() -> None:
    """Never-decreasing curve: sorting by (probability, raw score) = sorting by raw score."""
    scores, labels = _over_confident(20_000, 3)
    curve = rc.IsotonicCurve.fit(scores, labels)
    p = curve.predict(scores)
    by_raw = np.argsort(-scores, kind="stable")
    by_probability = np.lexsort((-scores, -p))
    np.testing.assert_array_equal(by_raw, by_probability)


# ------------------------------------------------------------------ measuring


def test_ece_brier_and_log_loss_worked_out_by_hand() -> None:
    #   bin 1: predictions 0.1, 0.1, bought 0 and 1 -> real rate 0.5, gap 0.4
    #   bin 2: predictions 0.9, 0.9, bought 1 and 1 -> real rate 1.0, gap 0.1
    #   ECE = 2/4 * 0.4 + 2/4 * 0.1 = 0.25
    #   Brier = (0.01 + 0.81 + 0.01 + 0.01) / 4 = 0.21
    p = np.array([0.1, 0.1, 0.9, 0.9])
    y = np.array([0.0, 1.0, 1.0, 1.0])
    week = rc.ScoredWeek(np.array([0, 0, 1, 1]), np.zeros(4), y, np.ones(4, dtype=bool))
    config = rc.CalibrationConfig(bins=2, equal_width_bins=10, bootstrap=0)
    scores, bins = rc.measure(week, p, None, config, [])
    assert scores["ece"]["value"] == pytest.approx(0.25)
    assert scores["ece_equal_width"]["value"] == pytest.approx(0.25)
    assert scores["brier"]["value"] == pytest.approx(0.21)
    log_loss = -(np.log(0.9) + np.log(0.1) + 2 * np.log(0.9)) / 4
    assert scores["log_loss"]["value"] == pytest.approx(log_loss)
    assert scores["mean_prediction"]["value"] == pytest.approx(0.5)
    assert scores["real_rate"]["value"] == pytest.approx(0.75)
    assert [b.rows for b in bins] == [2, 2]
    assert [b.mean_prediction for b in bins] == pytest.approx([0.1, 0.9])
    assert [b.real_rate for b in bins] == [0.5, 1.0]
    assert scores["ece"]["std"] == 0.0


def test_bins() -> None:
    p = np.random.default_rng(0).random(1000) ** 4
    assert np.bincount(rc.equal_count_bins(p, 20)).tolist() == [50] * 20
    assert rc.equal_width_bins(np.array([0.0, 0.05, 0.1, 0.99, 1.0]), 10).tolist() == [
        0,
        0,
        1,
        9,
        9,
    ]


def test_top_mask_keeps_each_customers_best_rows_and_breaks_ties_by_retriever_order() -> None:
    customer = np.array([0, 0, 0, 0, 1, 1, 1])
    score = np.array([0.1, 0.9, 0.5, 0.5, 0.3, 0.2, 0.1])
    tt_rank = np.array([1, 2, 4, 3, 1, 2, 3])
    mask = rc.top_mask(customer, score, tt_rank, 2)
    # Customer 0: 0.9 first, then the tie 0.5/0.5 goes to the better retriever rank (3).
    assert mask.tolist() == [False, True, False, True, True, True, False]


def test_measure_on_top_rows_keeps_every_customer() -> None:
    week = rc.ScoredWeek(
        np.array([0, 0, 1, 1]),
        np.zeros(4),
        np.array([0.0, 1.0, 0.0, 0.0]),
        np.array([True, False, False, False]),  # customer 1 has no shown row
    )
    config = rc.CalibrationConfig(bins=1, bootstrap=5)
    scores, _ = rc.measure(week, np.full(4, 0.2), week.top, config, rc.resample_weights(2, 5, 0))
    assert scores["real_rate"]["value"] == 0.0
    assert scores["ece"]["value"] == pytest.approx(0.2)


def test_bootstrap_is_repeatable_and_resamples_whole_customers() -> None:
    first = rc.resample_weights(50, 3, seed=7)
    again = rc.resample_weights(50, 3, seed=7)
    for one, two in zip(first, again, strict=True):
        np.testing.assert_array_equal(one, two)
        assert one.sum() == 50
    scores, labels = _over_confident(5000, 4)
    week = rc.ScoredWeek(np.arange(5000) // 100, scores, labels, np.ones(5000, dtype=bool))
    config = rc.CalibrationConfig(bootstrap=30)
    result, _ = rc.measure(week, rc.sigmoid(scores), None, config, first * 10)
    ece = result["ece"]
    assert ece["std"] > 0
    assert ece["low"] <= ece["high"]


# ------------------------------------------------------------------ the whole command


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


def _invoke(*args: str) -> Any:
    return CliRunner().invoke(app, list(args))


def test_cli_calibrates_and_saves_with_the_ranker(
    processed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = tmp_path / "processed"
    shutil.copytree(processed, copy)
    config = tmp_path / "ranker.yaml"
    config.write_text(
        "train:\n"
        "  variants:\n    - {name: binary, objective: binary}\n"
        "  seeds: [0]\n  max_rounds: 5\n  patience: 3\n"
        f"  params: {json.dumps(TINY)}\n"
        "calibrate:\n  bins: 4\n  bootstrap: 20\n"
        "register:\n  model_name: ranker\n  alias: staging\n"
    )
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    client = MlflowClient(uri)
    client.create_experiment("ranking", artifact_location=(tmp_path / "a").as_uri())
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(REPO_ROOT)
    common = ["--processed-dir", str(copy), "--config", str(config)]

    # Before a ranker exists: one clear error, no crash.
    result = _invoke("calibrate-ranker", *common, "--report", str(tmp_path / "x.json"))
    assert result.exit_code == 1

    result = _invoke(
        "train-ranker",
        *common,
        "--report",
        str(tmp_path / "ranker.json"),
        "--plot",
        str(tmp_path / "importance.png"),
    )
    assert result.exit_code == 0, result.output
    report, plot = tmp_path / "calibration.json", tmp_path / "reliability.png"
    result = _invoke("calibrate-ranker", *common, "--report", str(report), "--plot", str(plot))
    assert result.exit_code == 0, result.output

    saved = json.loads(report.read_text())
    assert saved["ranker"]["version"] == "1"
    assert saved["fit"]["split"] == "val"
    for split in ("val", "test"):
        for subset in ("all", "top_12"):
            for method in rc.METHODS:
                ece = saved["scores"][split][subset][method]["ece"]
                assert 0.0 <= ece["low"] <= ece["high"] <= 1.0
                assert 0.0 <= ece["value"] <= 1.0
    assert saved["rows"]["test"]["top"] <= 12 * saved["rows"]["test"]["customers"]
    # Numbers only: no customer or article id ends up in the report.
    customer = pl.read_parquet(copy / "split" / "test.parquet")["customer_id"][0]
    assert str(customer) not in report.read_text()
    assert plot.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    version = client.get_model_version_by_alias("ranker", "staging")
    assert version.tags[rc.CALIBRATION_TAG] == saved["calibration_uri"]
    assert "test_ece_isotonic" in version.tags
    calibration = rc.load_calibration(uri)
    assert calibration.ranker_version == "1"
    booster, spec, _ = rc.load_ranker(uri)
    week = rc.score_split(copy, "test", booster, spec, 12)
    p = calibration.predict(week.score)
    assert np.all((p >= 0) & (p <= 1))
    fitted = rc.IsotonicCurve(tuple(calibration.curve.x), tuple(calibration.curve.y))
    np.testing.assert_array_equal(fitted.predict(week.score), p)

    # A curve fitted for version 1 must not be used with another version.
    other = rc.Calibration(calibration.curve, "ranker", "2", "val", 1, 0.1)
    folder = tmp_path / "other" / rc.ARTIFACT_FOLDER
    folder.mkdir(parents=True)
    (folder / rc.CALIBRATION_FILE).write_text(other.to_json())
    client.set_model_version_tag(
        "ranker", "1", rc.CALIBRATION_TAG, str(folder / rc.CALIBRATION_FILE)
    )
    with pytest.raises(RankingError, match="version 2"):
        rc.load_calibration(uri)


def test_ranker_without_calibration_fails_clearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    client = MlflowClient(uri)
    client.create_registered_model("ranker")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    with pytest.raises(RankingError, match="staging"):
        rc.load_calibration(uri)
