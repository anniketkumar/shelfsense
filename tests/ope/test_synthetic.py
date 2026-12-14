"""Tests for the made-up OPE world and its report (shelfsense.ope.synthetic)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from shelfsense.cli import app
from shelfsense.ope import OPEError
from shelfsense.ope.synthetic import (
    ClickWorld,
    SyntheticConfig,
    fit_reward_model,
    load_synthetic_config,
    run_seed,
    run_synthetic_experiment,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Smaller than configs/ope.yaml so the tests stay quick; same world settings.
QUICK = SyntheticConfig(n_logs=60, truth_contexts=50_000, ci_logs=0)


def test_policies_are_distributions() -> None:
    world = ClickWorld(seed=0)
    x = world.contexts(100, np.random.default_rng(0))
    for dist in (world.logging_policy(x), world.target_policy(x)):
        assert dist.shape == (100, world.n_actions)
        assert np.allclose(dist.sum(axis=1), 1)
        assert (dist > 0).all()


def test_target_beats_logging() -> None:
    world = ClickWorld(seed=0)
    rng = np.random.default_rng(0)
    assert world.true_value("target", 20_000, rng) > world.true_value("logging", 20_000, rng)


def test_log_propensities_match_the_logging_policy() -> None:
    world = ClickWorld(seed=0)
    x, action, clicks, pscore = world.draw_log(500, np.random.default_rng(3))
    assert pscore == pytest.approx(world.logging_policy(x)[np.arange(500), action])
    assert set(np.unique(clicks)) <= {0.0, 1.0}


def test_same_seed_same_world() -> None:
    assert np.array_equal(ClickWorld(seed=4).items, ClickWorld(seed=4).items)
    assert not np.array_equal(ClickWorld(seed=4).items, ClickWorld(seed=5).items)


@pytest.mark.parametrize("kind", ["per_action", "additive"])
def test_reward_models_give_click_chances(kind: str) -> None:
    world = ClickWorld(seed=0)
    x, action, clicks, _ = world.draw_log(1000, np.random.default_rng(0))
    guess = fit_reward_model(kind, x, action, clicks, world.n_actions)
    assert guess.shape == (1000, world.n_actions)
    assert guess.min() >= 0
    assert guess.max() <= 1


def test_unknown_reward_model() -> None:
    with pytest.raises(OPEError, match="Unknown reward model"):
        fit_reward_model("magic", np.zeros((2, 1)), np.array([0, 1]), np.zeros(2), 2)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dr_has_the_lowest_error(seed: int) -> None:
    """The issue's acceptance test: with a decent reward model, DR is closest to the truth."""
    result = run_seed(QUICK, seed, "per_action")["estimators"]
    rmse = {name: r["rmse"] for name, r in result.items()}
    assert min(rmse, key=rmse.__getitem__) == "dr", rmse


def test_poor_model_sinks_dm_but_not_dr() -> None:
    result = run_seed(QUICK, 0, "additive")["estimators"]
    assert abs(result["dm"]["bias"]) > 0.1
    assert abs(result["dr"]["bias"]) < 0.01


def test_repo_config_loads() -> None:
    config = load_synthetic_config(REPO_ROOT / "configs" / "ope.yaml")
    assert len(config.seeds) >= 3
    assert config.reward_models == ("per_action", "additive")


def test_unknown_setting_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "ope.yaml"
    path.write_text(yaml.safe_dump({"synthetic": {"n_logz": 3}}), encoding="utf-8")
    with pytest.raises(OPEError, match="Unknown synthetic setting"):
        load_synthetic_config(path)


@pytest.mark.parametrize(
    "values",
    [{"seeds": []}, {"seeds": [1, 1]}, {"reward_models": ["magic"]}, {"ci_logs": 500}],
)
def test_bad_config_is_refused(values: dict[str, object]) -> None:
    with pytest.raises(OPEError):
        SyntheticConfig(**values)  # type: ignore[arg-type]


def test_report_has_mean_and_spread() -> None:
    config = SyntheticConfig(
        seeds=(0, 1, 2), n_logs=4, n_rounds=300, truth_contexts=5000, ci_logs=2, n_boot=100
    )
    report = run_synthetic_experiment(config)
    for model in ("per_action", "additive"):
        summary = report["reward_models"][model]["summary"]
        assert set(summary) == {"ips", "snips", "dm", "dr"}
        assert set(summary["dr"]["rmse"]) == {"mean", "std", "min", "max"}
        assert 0 <= summary["dr"]["ci_coverage"]["mean"] <= 1
        assert set(report["reward_models"][model]["per_seed"]) == {"0", "1", "2"}


def test_cli_writes_the_report(tmp_path: Path) -> None:
    config = tmp_path / "ope.yaml"
    settings = {
        "synthetic": {
            "seeds": [0, 1, 2],
            "n_logs": 3,
            "n_rounds": 200,
            "truth_contexts": 2000,
            "ci_logs": 1,
            "n_boot": 100,
        }
    }
    config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    report = tmp_path / "out" / "ope.json"
    result = CliRunner().invoke(
        app, ["ope-synthetic", "--config", str(config), "--report", str(report)]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(report.read_text(encoding="utf-8"))["config"]["n_logs"] == 3


def test_cli_reports_a_bad_config(tmp_path: Path) -> None:
    config = tmp_path / "ope.yaml"
    config.write_text("synthetic:\n  seeds: []\n", encoding="utf-8")
    result = CliRunner().invoke(app, ["ope-synthetic", "--config", str(config)])
    assert result.exit_code == 1
