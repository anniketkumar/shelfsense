"""Tests for the click simulator (shelfsense.sim.click_model).

* Hand-checked pieces: the slot examination chances, the "likes it" chance, and the
  click chance = examination x liking.
* Honest dice: simulated click rates match the click chances; same seed, same clicks.
* A made-up world where the served ranker partly agrees with the truth: the sanity
  checks pass, and they fail when the click rate is pushed out of range.
* The whole command on the made-up H&M sample: retriever, ranker, calibration, then
  ``sim-check`` trains the truth model, saves the world and writes the report.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from shelfsense.cli import app
from shelfsense.sim import SimError
from shelfsense.sim import click_model as cm

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = REPO_ROOT / "tests" / "fixtures" / "hm_sample"


def fake_world(n: int = 3000, width: int = 20, seed: int = 0, agree: float = 1.0) -> cm.SimWorld:
    """Made-up shoppers. The served ranker sees the truth's log-odds times ``agree``
    plus noise, so with ``agree`` > 0 it is better than random but not perfect."""
    rng = np.random.default_rng(seed)
    truth_logit = rng.normal(-4.5, 1.0, (n, width))
    served_score = agree * truth_logit + rng.normal(0.0, 1.0, (n, width))
    order = np.argsort(-served_score, axis=1)
    truth = cm.sigmoid(np.take_along_axis(truth_logit, order, axis=1))
    served = cm.sigmoid(np.take_along_axis(served_score, order, axis=1))
    candidates = np.stack([rng.choice(500, width, replace=False) for _ in range(n)])
    return cm.SimWorld(
        np.array([f"c{i}" for i in range(n)]),
        np.array([f"a{i}" for i in range(500)]),
        candidates.astype(np.int64),
        served,
        truth,
        np.stack([rng.permutation(width) + 1 for _ in range(n)]).astype(np.int64),
        (rng.random((n, width)) < truth).astype(np.float64),
        {"ranker_version": "7"},
    )


def small_config(**overrides: Any) -> cm.ClickConfig:
    values: dict[str, Any] = {"pool_size": 20, "slots": 12, "seeds": (0, 1, 2)}
    values.update(overrides)
    return cm.ClickConfig(**values)


# ------------------------------------------------------------------ settings


def test_repo_config_loads() -> None:
    config = cm.load_click_config(REPO_ROOT / "configs" / "sim.yaml")
    assert config.slots == 12 and len(config.seeds) >= 3
    assert config.slots <= config.pool_size


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"slots": 0}, "slots"),
        ({"slots": 60, "pool_size": 50}, "pool_size"),
        ({"position_eta": -1.0}, "position_eta"),
        ({"click_odds": 0.0}, "click_odds"),
        ({"taste_std": -0.1}, "taste_std"),
        ({"seeds": (1, 1)}, "seeds"),
        ({"ctr_min": 0.2, "ctr_max": 0.1}, "ctr_min"),
        ({"max_z": 0.0}, "max_z"),
    ],
)
def test_bad_settings_are_rejected(values: dict[str, Any], message: str) -> None:
    with pytest.raises(SimError, match=message):
        cm.ClickConfig(**values)


def test_unknown_or_missing_section_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "sim.yaml"
    path.write_text("click:\n  slotz: 3\n")
    with pytest.raises(SimError, match="slotz"):
        cm.load_click_config(path)
    path.write_text("other: {}\n")
    with pytest.raises(SimError, match="click:"):
        cm.load_click_config(path)


# ------------------------------------------------------------------ hand-checked pieces


def test_examination_by_hand() -> None:
    assert cm.examination(4, 1.0) == pytest.approx([1.0, 1 / 2, 1 / 3, 1 / 4])
    assert cm.examination(3, 2.0) == pytest.approx([1.0, 1 / 4, 1 / 9])
    assert cm.examination(3, 0.0) == pytest.approx([1.0, 1.0, 1.0])


def test_liking_multiplies_the_odds_without_taste() -> None:
    world = fake_world(n=50)
    model = cm.ClickModel(world, small_config(click_odds=10.0, taste_std=0.0), seed=0)
    p = world.truth
    assert model.attraction == pytest.approx(10 * p / (1 - p + 10 * p))
    # Odds of 1 and no taste: liking = buying.
    same = cm.ClickModel(world, small_config(click_odds=1.0, taste_std=0.0), seed=0)
    assert same.attraction == pytest.approx(p)


def test_click_chance_is_examination_times_liking() -> None:
    world = fake_world(n=40)
    model = cm.ClickModel(world, small_config(position_eta=1.0), seed=3)
    rows = np.array([0, 5, 7], dtype=np.int64)
    slates = np.array([[3, 1, 0], [0, 1, 2], [19, 18, 17]], dtype=np.int64)
    p = model.click_probability(rows, slates)
    for r, row in enumerate(rows):
        for k, pos in enumerate(slates[r]):
            assert p[r, k] == pytest.approx(model.attraction[row, pos] / (k + 1))
    with pytest.raises(SimError, match="at most"):
        model.click_probability(rows[:1], np.arange(13, dtype=np.int64)[None, :])


def test_hidden_taste_is_fixed_per_seed() -> None:
    world = fake_world(n=200)
    config = small_config(taste_std=0.5)
    a, b = cm.ClickModel(world, config, 1), cm.ClickModel(world, config, 1)
    c = cm.ClickModel(world, config, 2)
    assert np.array_equal(a.attraction, b.attraction)
    assert not np.array_equal(a.attraction, c.attraction)
    # The taste is noise around the "odds x truth" value, with the configured spread.
    noise = cm.logit(a.attraction) - cm.logit(world.truth) - math.log(config.click_odds)
    assert abs(noise.mean()) < 0.02 and noise.std() == pytest.approx(0.5, abs=0.02)


def test_dice_match_the_click_chances() -> None:
    world = fake_world(n=4000)
    model = cm.ClickModel(world, small_config(), seed=0)
    rows = np.arange(world.n_shoppers, dtype=np.int64)
    slates = np.tile(np.arange(12, dtype=np.int64), (world.n_shoppers, 1))
    p = model.click_probability(rows, slates)
    clicks = model.clicks(rows, slates, np.random.default_rng(9))
    assert set(np.unique(clicks)) <= {0.0, 1.0}
    se = math.sqrt(float((p * (1 - p)).sum())) / p.size
    assert abs(clicks.mean() - p.mean()) < 4 * se
    again = model.clicks(rows, slates, np.random.default_rng(9))
    assert np.array_equal(clicks, again)


# ------------------------------------------------------------------ the world


def test_world_checks_and_round_trip(tmp_path: Path) -> None:
    world = fake_world(n=30)
    loaded = cm.SimWorld.load(world.save(tmp_path / "world.npz"))
    for name in ("customer_ids", "article_ids", "candidates", "served", "truth", "label"):
        assert np.array_equal(getattr(loaded, name), getattr(world, name))
    assert loaded.info == {"ranker_version": "7"}
    with pytest.raises(SimError, match="sorted"):
        cm.SimWorld(
            world.customer_ids, world.article_ids, world.candidates, world.served[:, ::-1],
            world.truth, world.retriever_rank, world.label,
        )  # fmt: skip
    with pytest.raises(SimError, match="strictly"):
        cm.SimWorld(
            world.customer_ids, world.article_ids, world.candidates, world.served,
            np.zeros_like(world.truth), world.retriever_rank, world.label,
        )  # fmt: skip


def test_policies_show_what_they_should() -> None:
    world = fake_world(n=100)
    model = cm.ClickModel(world, small_config(), seed=0)
    rng = np.random.default_rng(0)
    ranker = cm.policy_slates("ranker", model, rng)
    assert np.array_equal(ranker[0], np.arange(12))
    retriever = cm.policy_slates("retriever", model, rng)
    assert (np.take_along_axis(world.retriever_rank, retriever, axis=1)[:, 0] == 1).all()
    oracle = cm.policy_slates("oracle", model, rng)
    liked = np.take_along_axis(model.attraction, oracle, axis=1)
    assert (np.diff(liked, axis=1) <= 0).all()
    random = cm.policy_slates("random", model, rng)
    assert all(len(set(row)) == 12 for row in random.tolist())
    with pytest.raises(SimError, match="Unknown policy"):
        cm.policy_slates("best", model, rng)


# ------------------------------------------------------------------ sanity check


def test_sanity_checks_pass_on_a_sensible_world() -> None:
    report = cm.check_world(fake_world(), small_config())
    assert report.passed, report.checks
    assert report.label.startswith("SIMULATED")
    s = report.summary
    assert s["oracle"]["expected_ctr"]["mean"] > s["ranker"]["expected_ctr"]["mean"]
    assert s["ranker"]["expected_ctr"]["mean"] > s["random"]["expected_ctr"]["mean"]
    assert len(s["ranker"]["expected_ctr"]["values"]) == 3
    json.loads(report.to_json())


def test_sanity_checks_fail_when_clicks_are_implausible() -> None:
    report = cm.check_world(fake_world(), small_config(click_odds=0.01))
    assert not report.passed
    assert report.checks["ranker_ctr_in_range"] is False
    # A served ranker that ignores the truth is no better than random.
    blind = cm.check_world(fake_world(agree=0.0), small_config(seeds=(0,)))
    assert blind.summary["ranker"]["expected_ctr"]["mean"] == pytest.approx(
        blind.summary["random"]["expected_ctr"]["mean"], rel=0.1
    )


# ------------------------------------------------------------------ the whole command


def _invoke(*args: str) -> Any:
    return CliRunner().invoke(app, list(args))


def test_cli_runs_on_the_sample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    processed = tmp_path / "processed"
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    client = MlflowClient(uri)
    for experiment in ("retrieval", "ranking"):
        client.create_experiment(experiment, artifact_location=(tmp_path / experiment).as_uri())
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(REPO_ROOT)
    data = str(REPO_ROOT / "configs/data.yaml")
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
    ranker.write_text(
        "dataset:\n  n_candidates: 10\n  device: cpu\n  customers_per_chunk: 7\n"
        "train:\n  variants:\n    - {name: binary, objective: binary}\n"
        "  seeds: [0]\n  max_rounds: 5\n  patience: 3\n"
        "  params: {learning_rate: 0.1, num_leaves: 4, min_data_in_leaf: 2,"
        " deterministic: true, force_row_wise: true, num_threads: 1}\n"
        "calibrate:\n  bins: 4\n  bootstrap: 20\n"
        "register:\n  model_name: ranker\n  alias: staging\n"
    )
    sim = tmp_path / "sim.yaml"
    sim.write_text("click:\n  pool_size: 8\n  slots: 4\n  seeds: [0, 1]\n")
    steps = [
        ["data", "--raw-dir", str(SAMPLE), "--config", data],
        ["features", "--config", data],
        ["train-retriever", "--config", str(retrieval), "--report", str(tmp_path / "tt.json")],
        ["ranker-dataset", "--config", str(ranker), "--report", str(tmp_path / "rd.json")],
        ["train-ranker", "--config", str(ranker), "--report", str(tmp_path / "rk.json"),
         "--plot", str(tmp_path / "rk.png")],
        ["calibrate-ranker", "--config", str(ranker), "--report", str(tmp_path / "cal.json"),
         "--plot", str(tmp_path / "cal.png")],
    ]  # fmt: skip
    for step in steps:
        result = _invoke(step[0], "--processed-dir", str(processed), *step[1:])
        assert result.exit_code == 0, (step[0], result.output)

    report = tmp_path / "sim.json"
    common = ["--processed-dir", str(processed), "--config", str(sim), "--ranker-config",
              str(ranker), "--report", str(report)]  # fmt: skip
    result = _invoke("sim-check", *common)
    # The tiny sample's ranker may not beat random, so only the report itself is checked.
    assert result.exit_code in (0, 1), result.output
    saved = json.loads(report.read_text())
    assert saved["label"].startswith("SIMULATED")
    assert saved["world"]["ranker_version"] == "1"
    assert saved["world"]["pool_size"] == 8
    assert saved["checks"]["simulated_matches_expected"] is True
    world = cm.SimWorld.load(processed / cm.SIM_FOLDER / cm.WORLD_FILE)
    assert world.pool_size == 8 and world.n_shoppers == saved["world"]["shoppers"]

    result = _invoke("sim-check", *common, "--reuse-world")
    assert "Reused" in result.output
