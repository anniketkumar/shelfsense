"""Tests for the simulated A/B test (shelfsense.sim.ab_test).

* Statistics checked against what they should give: the delta method on simple data,
  an A/A test that rejects about 5 % of the time, the power formula, the SRM check and
  the coverage bootstrap.
* The treatment page is built like the API builds it.
* A made-up world whose clicks depend on a taste the ranker misses: the bandit learns it
  from the clicks, so the treatment arm gets the higher click rate.
* The whole command on the made-up H&M sample.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from shelfsense.cli import app
from shelfsense.sim import SimError
from shelfsense.sim import ab_test as ab
from shelfsense.sim import click_model as cm

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = REPO_ROOT / "tests" / "fixtures" / "hm_sample"
DIM = 4


def taste_world(
    n: int = 3000, width: int = 30, seed: int = 0, taste: float = 1.5
) -> tuple[cm.SimWorld, ab.ABInputs]:
    """Made-up shoppers whose true liking depends on u·v, which the ranker ignores.

    The served (ranker) probability is unrelated to the taste, so the ranker's order is
    no better than random for it, and only a bandit that learns from clicks can do better.
    """
    rng = np.random.default_rng(seed)
    m = 400
    users = rng.standard_normal((n, DIM))
    items = rng.standard_normal((m, DIM))
    candidates = np.stack([rng.choice(m, width, replace=False) for _ in range(n)])
    served = np.sort(cm.sigmoid(rng.normal(-4.0, 0.3, (n, width))), axis=1)[:, ::-1]
    match = np.einsum("nd,nwd->nw", users, items[candidates]) / math.sqrt(DIM)
    truth = cm.sigmoid(-4.0 + taste * match)
    world = cm.SimWorld(
        np.array([f"c{i}" for i in range(n)]),
        np.array([f"a{i}" for i in range(m)]),
        candidates.astype(np.int64),
        np.ascontiguousarray(served),
        truth,
        np.tile(np.arange(1, width + 1), (n, 1)).astype(np.int64),
        np.zeros((n, width)),
        {"ranker_version": "7"},
    )
    novelty = rng.uniform(5.0, 15.0, m)
    return world, ab.ABInputs(users, items, novelty, {"retriever_version": "3"})


def policy_state(world: cm.SimWorld, alpha: float = 0.01) -> dict[str, Any]:
    """A fresh LinUCB with the same layout as bandit-policy@staging (nothing learnt yet)."""
    dim = DIM + 2
    mean = np.zeros(DIM + 1)
    std = np.ones(DIM + 1)
    mean[0], std[0] = float(world.served.mean()), float(world.served.std())
    return {
        "policy": "linucb",
        "settings": {"alpha": alpha},
        "seed": 0,
        "slate_size": 3,
        "n_candidates": 20,
        "l2": 1.0,
        "n_updates": 0,
        "a": np.eye(dim).tolist(),
        "b": np.zeros(dim).tolist(),
        "features": {"mean": mean.tolist(), "std": std.tolist()},
        "ranker_version": "7",
        "retriever_version": "3",
    }


def small_ab(**overrides: Any) -> ab.ABConfig:
    values: dict[str, Any] = {"days": 7, "visit_rate": 0.3, "bootstrap": 50}
    values.update(overrides)
    return ab.ABConfig(**values)


CLICK = cm.ClickConfig(pool_size=30, slots=12, click_odds=10.0, taste_std=0.3)


# ------------------------------------------------------------------ settings


def test_repo_config_loads_and_learns_like_the_api() -> None:
    config = ab.load_ab_config(REPO_ROOT / "configs" / "sim.yaml")
    assert len(config.seeds) >= 3 and config.treatment_share == 0.5
    serving = yaml.safe_load((REPO_ROOT / "configs" / "serving.yaml").read_text())
    assert config.click_reward == serving["feedback"]["click_reward"]


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"days": 0}, "days"),
        ({"visit_rate": 1.0}, "visit_rate"),
        ({"treatment_share": 0.0}, "treatment_share"),
        ({"seeds": (1, 1)}, "seeds"),
        ({"level": 1.0}, "level"),
        ({"lifts_to_detect": ()}, "lifts_to_detect"),
        ({"max_shoppers": 1}, "max_shoppers"),
    ],
)
def test_bad_settings_are_rejected(values: dict[str, Any], message: str) -> None:
    with pytest.raises(SimError, match=message):
        ab.ABConfig(**values)


def test_missing_section_or_unknown_setting(tmp_path: Path) -> None:
    path = tmp_path / "sim.yaml"
    path.write_text("click: {}\n")
    with pytest.raises(SimError, match="'ab:'"):
        ab.load_ab_config(path)
    path.write_text("ab: {dayz: 3}\n")
    with pytest.raises(SimError, match="dayz"):
        ab.load_ab_config(path)


# ------------------------------------------------------------------ statistics


def test_delta_method_with_one_impression_per_shopper_is_the_binomial_formula() -> None:
    rng = np.random.default_rng(0)
    clicks = (rng.random(20_000) < 0.03).astype(float)
    stat = ab.ratio_stat(clicks, np.ones_like(clicks))
    p = clicks.mean()
    assert stat.value == pytest.approx(p)
    assert stat.variance == pytest.approx(p * (1 - p) / len(clicks), rel=1e-3)


def test_delta_method_matches_a_bootstrap_on_clustered_clicks() -> None:
    rng = np.random.default_rng(1)
    n = 4000
    pages = rng.integers(1, 6, n) * 12.0
    taste = rng.beta(1, 30, n)  # some shoppers click far more: clicks are clustered
    clicks = rng.binomial(pages.astype(int), taste).astype(float)
    stat = ab.ratio_stat(clicks, pages)
    draws = []
    for _ in range(400):
        idx = rng.integers(0, n, n)
        draws.append(clicks[idx].sum() / pages[idx].sum())
    assert stat.standard_error == pytest.approx(float(np.std(draws)), rel=0.15)
    # Treating every impression as independent would be far too sure of itself.
    naive = math.sqrt(stat.value * (1 - stat.value) / pages.sum())
    assert naive < 0.8 * stat.standard_error


def test_an_aa_test_rejects_about_five_percent_of_the_time() -> None:
    rng = np.random.default_rng(2)
    rejected = 0
    runs = 400
    for _ in range(runs):
        arms = []
        for _ in range(2):
            pages = rng.integers(1, 4, 2000) * 12.0
            clicks = rng.binomial(pages.astype(int), rng.beta(1, 40, 2000)).astype(float)
            arms.append(ab.ratio_stat(clicks, pages))
        result = ab.compare(arms[0], arms[1], 0.95)
        rejected += result["p_value"] < 0.05
        assert result["excludes_zero"] == (result["p_value"] < 0.05)
    assert 0.02 <= rejected / runs <= 0.09


def test_power_analysis_is_consistent() -> None:
    rng = np.random.default_rng(3)
    pages = rng.integers(1, 4, 5000) * 12.0
    clicks = rng.binomial(pages.astype(int), 0.03).astype(float)
    control = ab.ratio_stat(clicks, pages)
    config = ab.ABConfig(lifts_to_detect=(0.05,))
    needed = ab.power_analysis(control, 5000, config)["users_per_arm_needed"]["0.05"]
    # With exactly that many shoppers, the smallest detectable lift is 5 %.
    at_needed = ab.power_analysis(control, needed, config)
    assert at_needed["mde_relative"] == pytest.approx(0.05, rel=1e-3)
    # Four times the shoppers halves the detectable lift.
    four = ab.power_analysis(control, 4 * needed, config)
    assert four["mde_relative"] == pytest.approx(0.025, rel=1e-3)


def test_sample_ratio_check() -> None:
    assert ab.srm_check(5000, 5000, 0.5)["passed"]
    assert ab.srm_check(5050, 4950, 0.5)["passed"]
    bad = ab.srm_check(5300, 4700, 0.5)
    assert not bad["passed"] and bad["p_value"] < 1e-6


def test_coverage_bootstrap_sees_the_wider_arm() -> None:
    rng = np.random.default_rng(4)
    users = np.repeat(np.arange(2000), 5)
    narrow = (users, rng.integers(0, 100, users.size))
    wide = (users, rng.integers(0, 300, users.size))
    out = ab.coverage_bootstrap([narrow, wide], 1000, 100, 0.95, seed=0)
    assert out["control"] == pytest.approx(0.1, abs=0.01)
    assert out["treatment"] == pytest.approx(0.3, abs=0.01)
    assert out["excludes_zero"] and out["difference_lower"] > 0
    assert out["lift_lower"] <= out["lift"] <= out["lift_upper"]
    same = ab.coverage_bootstrap([narrow, narrow], 1000, 100, 0.95, seed=0)
    assert not same["excludes_zero"]


def test_novelty_uses_the_last_days_of_train_only() -> None:
    day = dt.date(2020, 9, 8)
    rows = [
        ("c1", "pop", day), ("c2", "pop", day), ("c3", "pop", day), ("c3", "rare", day),
        ("c4", "old", day - dt.timedelta(days=20)),
    ]  # fmt: skip
    train = pl.DataFrame(rows, schema=["customer_id", "article_id", "t_dat"], orient="row")
    novelty, info = ab.article_novelty(train.lazy(), ["pop", "rare", "old", "never"], days=7)
    assert novelty[0] < novelty[1] < novelty[2]
    assert novelty[2] == novelty[3]  # bought only before the window = never bought in it
    assert novelty[0] == pytest.approx(-math.log2(4 / 4))
    assert info["buyers"] == "3" and info["popularity_to"] == "2020-09-08"


# ------------------------------------------------------------------ the simulation


def test_treatment_page_is_built_like_the_api() -> None:
    from shelfsense.bandit.replay import policy_from_state

    world, inputs = taste_world(n=50)
    policy = policy_from_state(policy_state(world, alpha=5.0), seed=0)
    ids = tuple(str(j) for j in range(20))
    for row in range(50):
        page, features, prior = ab.treatment_page(policy, world, inputs, row, 20, 12, ids)
        assert len(page) == 12 == len(set(page))
        assert all(j < 20 for j in page[:3])
        rest = page[3:]
        assert rest == sorted(rest)  # the ranker's order after the bandit's slots
        assert features.shape == (20, DIM + 1)
        np.testing.assert_allclose(prior, world.served[row, :20])


def test_inputs_must_fit_the_world(tmp_path: Path) -> None:
    world, inputs = taste_world(n=40)
    path = inputs.save(tmp_path / "inputs.npz")
    again = ab.ABInputs.load(path)
    again.check(world)
    np.testing.assert_allclose(again.novelty, inputs.novelty)
    small, _ = taste_world(n=30)
    with pytest.raises(SimError, match="shopper"):
        inputs.check(small)


@pytest.fixture(scope="module")
def taste_report() -> ab.ABReport:
    world, inputs = taste_world()
    return ab.run_ab_test(world, inputs, policy_state(world), CLICK, small_ab(), {"version": "9"})


def test_the_bandit_learns_the_taste_the_ranker_misses(taste_report: ab.ABReport) -> None:
    report = taste_report
    assert report.label.startswith("SIMULATED")
    assert len(report.per_seed) == 3 and report.srm_passed
    assert report.summary["ctr"]["lift"]["mean"] > 0.05
    assert report.verdicts["ctr"] == "better"
    for seed in report.per_seed.values():
        arms = seed["arms"]
        total = arms["control"]["shoppers"] + arms["treatment"]["shoppers"]
        assert 0.45 < arms["treatment"]["shoppers"] / total < 0.55
        assert seed["bandit"]["bandit_updates"] > 0
        assert seed["power"]["mde_relative"] > 0
        # Each arm's own CTR interval fits the difference interval: se_diff² = se_c² + se_t².
        half = {a: (arms[a]["ctr_upper"] - arms[a]["ctr_lower"]) / 2 for a in ab.ARMS}
        for arm in ab.ARMS:
            assert arms[arm]["ctr_lower"] < arms[arm]["ctr"] < arms[arm]["ctr_upper"]
        ctr = seed["comparisons"]["ctr"]
        diff_half = (ctr["difference_upper"] - ctr["difference_lower"]) / 2
        assert math.isclose(diff_half, math.hypot(*half.values()), rel_tol=1e-9)


def test_control_ctr_matches_the_click_model(taste_report: ab.ABReport) -> None:
    world, _ = taste_world()
    for name, seed in taste_report.per_seed.items():
        model = cm.ClickModel(world, CLICK, int(name))
        rows = np.arange(world.n_shoppers)
        expected = model.click_probability(rows, np.tile(np.arange(12), (len(rows), 1))).mean()
        control = seed["arms"]["control"]
        se = math.sqrt(expected * (1 - expected) / control["impressions"])
        # Shoppers differ, so allow more than pure binomial noise.
        assert abs(control["ctr"] - expected) < 8 * se


def test_runs_are_repeatable_and_the_report_is_clean(tmp_path: Path) -> None:
    world, inputs = taste_world(n=600)
    config = small_ab(days=3, seeds=(5,))
    first = ab.run_ab_test(world, inputs, policy_state(world), CLICK, config)
    second = ab.run_ab_test(world, inputs, policy_state(world), CLICK, config)
    assert first.per_seed["5"]["comparisons"] == second.per_seed["5"]["comparisons"]
    path = ab.write_report(first, tmp_path / "ab.json")
    text = path.read_text()
    assert "c0" not in text  # no customer ids
    assert json.loads(text)["label"].startswith("SIMULATED")
    png = ab.plot_ab(first, tmp_path / "ab.png")
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_a_policy_from_another_ranker_is_refused() -> None:
    world, inputs = taste_world(n=50)
    state = policy_state(world) | {"ranker_version": "8"}
    with pytest.raises(SimError, match="ranker version 8"):
        ab.run_ab_test(world, inputs, state, CLICK, small_ab())


def test_max_shoppers_runs_a_smaller_test() -> None:
    world, inputs = taste_world(n=500)
    report = ab.run_ab_test(world, inputs, policy_state(world), CLICK,
                            small_ab(days=2, seeds=(0,), max_shoppers=100))  # fmt: skip
    assert report.world["shoppers"] == 100


# ------------------------------------------------------------------ the whole command


def _invoke(*args: str) -> Any:
    return CliRunner().invoke(app, list(args))


def test_cli_runs_on_the_sample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    processed = tmp_path / "processed"
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    client = MlflowClient(uri)
    for experiment in ("retrieval", "ranking", "bandit"):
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
    bandit = tmp_path / "bandit.yaml"
    bandit.write_text(
        "replay:\n  n_candidates: 5\n  slate_size: 2\n  seeds: [0]\n  device: cpu\n"
        "  bootstrap: 100\n  inclusion_draws: 10\n  propensity_samples: 10\n"
        "  grid:\n    epsilon_greedy: [{epsilon: 0.0}]\n    linucb: [{alpha: 0.1}]\n"
        "    linear_ts: [{v: 0.1}]\n"
    )
    sim = tmp_path / "sim.yaml"
    sim.write_text(
        "click:\n  pool_size: 8\n  slots: 4\n  seeds: [0]\n"
        "ab:\n  days: 3\n  visit_rate: 0.5\n  seeds: [0, 1, 2]\n  bootstrap: 20\n"
        "  device: cpu\n"
    )
    steps = [
        ["data", "--raw-dir", str(SAMPLE), "--config", data],
        ["features", "--config", data],
        ["train-retriever", "--config", str(retrieval), "--report", str(tmp_path / "tt.json")],
        ["ranker-dataset", "--config", str(ranker), "--report", str(tmp_path / "rd.json")],
        ["train-ranker", "--config", str(ranker), "--report", str(tmp_path / "rk.json"),
         "--plot", str(tmp_path / "rk.png")],
        ["calibrate-ranker", "--config", str(ranker), "--report", str(tmp_path / "cal.json"),
         "--plot", str(tmp_path / "cal.png")],
        ["bandit-replay", "--config", str(bandit), "--report", str(tmp_path / "br.json"),
         "--plot", str(tmp_path / "br.png"), "--log-dir", str(tmp_path / "logs")],
    ]  # fmt: skip
    for step in steps:
        result = _invoke(step[0], "--processed-dir", str(processed), *step[1:])
        assert result.exit_code == 0, (step[0], result.output)
    sim_report = str(tmp_path / "sim.json")
    result = _invoke("sim-check", "--processed-dir", str(processed), "--config", str(sim),
                     "--ranker-config", str(ranker), "--report", sim_report)  # fmt: skip
    assert result.exit_code in (0, 1), result.output

    report, plot = tmp_path / "ab.json", tmp_path / "ab.png"
    common = ["--processed-dir", str(processed), "--config", str(sim), "--report", str(report),
              "--plot", str(plot)]  # fmt: skip
    result = _invoke("ab-test", *common)
    assert result.exit_code == 0, result.output
    saved = json.loads(report.read_text())
    assert saved["label"].startswith("SIMULATED")
    assert saved["policy"]["version"] == "1" and saved["policy"]["slate_size"] == 2
    assert saved["world"]["inputs_retriever_version"] == "1"
    assert set(saved["verdicts"]) == {"ctr", "coverage", "novelty"}
    assert plot.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (processed / cm.SIM_FOLDER / ab.INPUTS_FILE).is_file()

    result = _invoke("ab-test", *common, "--reuse-inputs")
    assert result.exit_code == 0, result.output
    assert "Reused" in result.output
