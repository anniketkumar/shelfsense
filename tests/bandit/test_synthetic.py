"""Tests for the made-up linear world and the regret report (shelfsense.bandit.synthetic)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from shelfsense.bandit import BanditError
from shelfsense.bandit.policies import BanditPolicy, make_policy
from shelfsense.bandit.synthetic import (
    LinearWorld,
    RegretConfig,
    growth_exponent,
    load_regret_config,
    run_policy,
    run_regret_experiment,
)
from shelfsense.cli import app

REPO_ROOT = Path(__file__).resolve().parents[2]


class Oracle(BanditPolicy):
    """Cheats: knows the world's true weights, so it never loses anything."""

    name = "oracle"

    def __init__(self, world: LinearWorld, slate_size: int) -> None:
        super().__init__(world.dim, slate_size=slate_size)
        self.model.theta = world.theta

    def update(
        self, context: np.ndarray, item_features: np.ndarray, reward: float, prior: float = 0.0
    ) -> None:
        """Never learns (it already knows)."""

    def _choose(self, x: np.ndarray, mean: np.ndarray, prior: np.ndarray) -> tuple[np.ndarray, int]:
        probs = np.zeros(len(mean))
        probs[int(np.argmax(mean))] = 1.0
        return probs, int(np.argmax(mean))


def test_world_is_the_same_for_the_same_seed() -> None:
    a, b, c = LinearWorld(seed=4), LinearWorld(seed=4), LinearWorld(seed=5)
    np.testing.assert_array_equal(a.theta, b.theta)
    assert not np.allclose(a.theta, c.theta)
    assert a.dim == 25
    with pytest.raises(BanditError):
        LinearWorld(n_candidates=0)
    with pytest.raises(BanditError):
        LinearWorld(noise_std=-1.0)


@pytest.mark.parametrize("slate_size", [1, 3])
def test_a_policy_that_knows_the_answer_has_no_regret(slate_size: int) -> None:
    world = LinearWorld(seed=1)
    regret = run_policy(Oracle(world, slate_size), world, rounds=50, seed=1)
    np.testing.assert_allclose(regret, 0.0, atol=1e-12)


def test_regret_never_goes_down_and_policies_face_the_same_requests() -> None:
    world = LinearWorld(seed=2)
    first = run_policy(make_policy("linucb", world.dim, slate_size=2, seed=0), world, 100, seed=7)
    again = run_policy(make_policy("linucb", world.dim, slate_size=2, seed=0), world, 100, seed=7)
    np.testing.assert_array_equal(first, again)
    assert np.all(np.diff(first) >= -1e-12)
    with pytest.raises(BanditError):
        run_policy(make_policy("linucb", world.dim), world, 0, seed=0)


def test_growth_exponent_of_known_shapes() -> None:
    t = np.arange(1, 1_001, dtype=np.float64)
    assert growth_exponent(3.0 * t) == pytest.approx(1.0)
    assert growth_exponent(np.sqrt(t)) == pytest.approx(0.5)
    assert np.isnan(growth_exponent(np.zeros(100)))


def test_config_in_the_repository_loads(tmp_path: Path) -> None:
    config = load_regret_config(REPO_ROOT / "configs" / "bandit.yaml")
    assert len(config.seeds) >= 3
    assert set(config.policies) == {"epsilon_greedy", "linucb", "linear_ts"}

    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"regret": {"roundz": 10}}))
    with pytest.raises(BanditError, match="Unknown regret setting"):
        load_regret_config(bad)
    with pytest.raises(BanditError, match="Unknown polic"):
        RegretConfig(policies={"random": {}})
    with pytest.raises(BanditError, match="seeds"):
        RegretConfig(seeds=(1, 1))
    with pytest.raises(FileNotFoundError):
        load_regret_config(tmp_path / "missing.yaml")


def test_experiment_reports_mean_and_spread_over_seeds() -> None:
    config = RegretConfig(rounds=60, seeds=(0, 1, 2), checkpoints=3)
    report = run_regret_experiment(config)
    assert report["checkpoints"] == [20, 40, 60]
    for result in report["policies"].values():
        per_seed = [s["final_regret"] for s in result["per_seed"].values()]
        assert result["final_regret"]["mean"] == pytest.approx(np.mean(per_seed))
        assert result["final_regret"]["std"] == pytest.approx(np.std(per_seed))
        assert result["curve_mean"][-1] == pytest.approx(np.mean(per_seed))


def test_cli_writes_the_report_and_the_chart(tmp_path: Path) -> None:
    config = tmp_path / "bandit.yaml"
    config.write_text(yaml.safe_dump({"regret": {"rounds": 40, "seeds": [0, 1, 2]}}))
    report, plot = tmp_path / "out" / "regret.json", tmp_path / "out" / "regret.png"
    result = CliRunner().invoke(
        app,
        ["bandit-regret", "--config", str(config), "--report", str(report), "--plot", str(plot)],
    )
    assert result.exit_code == 0, result.output
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert set(saved["policies"]) == {"epsilon_greedy", "linucb", "linear_ts"}
    assert not any(k.startswith("_") for r in saved["policies"].values() for k in r)
    assert plot.stat().st_size > 10_000

    config.write_text(yaml.safe_dump({"regret": {"rounds": 5}}))
    failed = CliRunner().invoke(app, ["bandit-regret", "--config", str(config)])
    assert failed.exit_code == 1
