"""Tests for the bandit on top of the ranker (shelfsense.bandit.replay).

* Hand-checked pieces: the exact ε-greedy "is it shown" probabilities, the features,
  the per-request estimator pieces against shelfsense.ope.estimators.
* Honest probabilities: what :func:`replay.inclusion` says a frozen policy shows matches
  how often ``select`` really shows it.
* Unbiasedness: averaged over many logged weeks, IPS and DR land on the true value.
* A made-up week where a hidden taste is planted: the bandit learns it and beats the
  ranker, and the replay says so.
* The whole command on the made-up H&M sample: retriever, ranker, calibration, then
  ``bandit-replay`` registers ``bandit-policy@staging`` and it loads back.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from shelfsense.bandit import BanditError
from shelfsense.bandit import replay as rp
from shelfsense.bandit.impressions import read_impressions
from shelfsense.bandit.policies import Candidates, EpsilonGreedy, make_policy
from shelfsense.cli import app
from shelfsense.ope import estimators as est

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = REPO_ROOT / "tests" / "fixtures" / "hm_sample"


def fake_week(
    n: int = 600,
    *,
    split: str = "val",
    seed: int = 0,
    n_articles: int = 200,
    dim: int = 8,
    width: int = 10,
    taste: float = 0.0,
) -> rp.BanditWeek:
    """Made-up requests. ``taste`` > 0 plants a buying signal the ranker does not see:
    customers buy articles whose vector agrees with theirs on dimension 0."""
    rng = np.random.default_rng(seed)
    users = rng.standard_normal((n, dim))
    items = rng.standard_normal((n_articles, dim))
    cand = np.stack([rng.choice(n_articles, width, replace=False) for _ in range(n)])
    prob = -np.sort(-rng.uniform(0.01, 0.2, (n, width)), axis=1)
    hidden = np.clip(prob + taste * users[:, None, 0] * items[cand][:, :, 0], 0.0, 1.0)
    label = (rng.random((n, width)) < hidden).astype(np.float64)
    return rp.BanditWeek(
        split,
        np.array([f"c{i}" for i in range(n)]),
        np.array([f"a{i}" for i in range(n_articles)]),
        cand.astype(np.int64),
        prob,
        label,
        users,
        items,
    )


def small_config(**overrides: Any) -> rp.ReplayConfig:
    values: dict[str, Any] = {
        "n_candidates": 10,
        "slate_size": 3,
        "seeds": (0, 1, 2),
        "grid": {
            "epsilon_greedy": ({"epsilon": 0.0}, {"epsilon": 0.1}),
            "linucb": ({"alpha": 0.1},),
            "linear_ts": ({"v": 0.1},),
        },
        "propensity_samples": 20,
        "inclusion_draws": 100,
        "bootstrap": 200,
        "feature_stats_requests": 500,
    }
    values.update(overrides)
    return rp.ReplayConfig(**values)


# ------------------------------------------------------------------ settings


def test_repo_config_loads() -> None:
    config = rp.load_replay_config(REPO_ROOT / "configs" / "bandit.yaml")
    assert config.learn_split == "val" and config.eval_split == "test"
    assert config.slate_size < config.n_candidates
    assert set(config.grid) == {"epsilon_greedy", "linucb", "linear_ts"}
    assert len(config.seeds) >= 3
    assert config.logging_epsilon > 0


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"learn_split": "test"}, "different weeks"),
        ({"slate_size": 20}, "slate_size"),
        ({"logging_epsilon": 0.0}, "logging_epsilon"),
        ({"tune_share": 1.0}, "tune_share"),
        ({"grid": {"nope": ({"x": 1.0},)}}, "Unknown policy"),
        ({"seeds": ()}, "seed"),
        ({"bootstrap": 10}, "bootstrap"),
    ],
)
def test_bad_settings_are_rejected(values: dict[str, Any], message: str) -> None:
    with pytest.raises(BanditError, match=message):
        rp.ReplayConfig(**values)


def test_unknown_or_missing_section_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bandit.yaml"
    path.write_text("regret: {}\n")
    with pytest.raises(BanditError, match="replay"):
        rp.load_replay_config(path)
    path.write_text("replay:\n  typo: 1\n")
    with pytest.raises(BanditError, match="typo"):
        rp.load_replay_config(path)


# ------------------------------------------------------------------ the week


def test_week_checks_and_round_trip(tmp_path: Path) -> None:
    week = fake_week(50)
    loaded = rp.BanditWeek.load(week.save(tmp_path / "val.npz"))
    for name in ("customer_ids", "article_ids", "candidates", "prob", "label"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(week, name))
    assert loaded.split == "val"
    part = week.take(np.array([3, 1]))
    assert part.n_requests == 2 and part.customer_ids.tolist() == ["c3", "c1"]
    with pytest.raises(BanditError, match="sorted"):
        rp.BanditWeek(
            "val", week.customer_ids, week.article_ids, week.candidates,
            week.prob[:, ::-1], week.label, week.user_vectors, week.item_vectors,
        )  # fmt: skip


def test_top_candidates_by_prob_breaks_ties_by_retriever_rank() -> None:
    frame = pl.DataFrame(
        {
            "customer_id": ["b", "b", "b", "a", "a", "a"],
            "article_id": ["x", "y", "z", "x", "y", "z"],
            "tt_rank": [1, 2, 3, 1, 2, 3],
            "prob": [0.1, 0.3, 0.3, 0.5, 0.2, 0.1],
        }
    )
    top = rp.top_candidates_by_prob(frame, 2)
    assert top.rows() == [
        ("a", "x", 1, 0.5),
        ("a", "y", 2, 0.2),
        ("b", "y", 2, 0.3),
        ("b", "z", 3, 0.3),
    ]
    with pytest.raises(BanditError, match="fewer than 4"):
        rp.top_candidates_by_prob(frame, 4)


# ------------------------------------------------------------------ features + prior


def test_features_one_by_one_and_in_batch_agree() -> None:
    week = fake_week(30)
    features = rp.ProductFeatures.fit(week, np.arange(30))
    assert features.dim == week.user_vectors.shape[1] + 2
    batch = features.batch(
        week.user_vectors[:4], week.prob[:4], week.item_vectors[week.candidates[:4]]
    )
    for row in range(4):
        context, candidates = rp.request(week, row)
        np.testing.assert_allclose(features(context, candidates.features), batch[row])
    # Standardised over the fitted rows: mean 0, spread 1 (constant column left as 1).
    flat = features.batch(week.user_vectors, week.prob, week.item_vectors[week.candidates])
    flat = flat.reshape(-1, features.dim)
    np.testing.assert_allclose(flat[:, 0], 1.0)
    np.testing.assert_allclose(flat[:, 1:].mean(axis=0), 0.0, atol=1e-9)
    np.testing.assert_allclose(flat[:, 1:].std(axis=0), 1.0, atol=1e-9)


def test_with_a_prior_an_untrained_policy_ranks_like_the_ranker() -> None:
    week = fake_week(5)
    features = rp.ProductFeatures.fit(week, np.arange(5))
    policy = make_policy("epsilon_greedy", features.dim, epsilon=0.0, featurizer=features,
                         slate_size=3, seed=0)  # fmt: skip
    context, candidates = rp.request(week, 0)
    assert policy.select(context, candidates).indices == (0, 1, 2)
    # A reward equal to the prior teaches nothing: θ stays 0.
    policy.update(context, candidates.features[4], reward=0.3, prior=0.3)
    np.testing.assert_allclose(policy.model.theta, 0.0)
    with pytest.raises(BanditError, match="prior"):
        Candidates(("a", "b"), np.zeros((2, 1)), prior=np.array([0.1]))


# ------------------------------------------------------------------ what a policy shows


def test_epsilon_inclusion_by_hand() -> None:
    np.testing.assert_allclose(rp.epsilon_inclusion(5, 2, 0.0), [1, 1, 0, 0, 0])
    np.testing.assert_allclose(rp.epsilon_inclusion(5, 2, 1.0), [0.4] * 5)
    # 3 items, 1 slot, ε = 0.3: best gets 0.7 + 0.1, the others 0.1 each.
    np.testing.assert_allclose(rp.epsilon_inclusion(3, 1, 0.3), [0.8, 0.1, 0.1])
    p = rp.epsilon_inclusion(10, 3, 0.2)
    assert p.sum() == pytest.approx(3.0) and np.all(np.diff(p) <= 1e-12)


def test_logging_simulation_matches_its_probabilities() -> None:
    week = fake_week(20_000, n_articles=50)
    logged = rp.simulate_logging(week, 3, 0.2, seed=0)
    seen = np.zeros(week.n_candidates)
    np.add.at(seen, logged.chosen.ravel(), 1.0)
    np.testing.assert_allclose(seen / week.n_requests, rp.epsilon_inclusion(10, 3, 0.2), atol=0.01)
    assert all(len(set(row)) == 3 for row in logged.chosen.tolist())


@pytest.mark.parametrize(
    ("name", "settings"),
    [("epsilon_greedy", {"epsilon": 0.2}), ("linucb", {"alpha": 0.5}), ("linear_ts", {"v": 0.3})],
)
def test_inclusion_matches_how_often_select_shows_each_article(
    name: str, settings: dict[str, float]
) -> None:
    week = fake_week(300, taste=0.1)
    config = small_config(propensity_samples=10)
    features = rp.ProductFeatures.fit(week, np.arange(300))
    policy = rp.build_policy(name, settings, features, config, seed=0)
    rp.learn(policy, week, np.arange(300))
    probe = week.take(np.arange(3))
    incl = rp.inclusion(policy, features, probe, k=3, draws=4000, batch_requests=2, seed=0)
    np.testing.assert_allclose(incl.sum(axis=1), 3.0)
    for row in range(3):
        context, candidates = rp.request(probe, row)
        counts = np.zeros(probe.n_candidates)
        repeats = 1500
        for _ in range(repeats):
            counts[list(policy.select(context, candidates).indices)] += 1
        np.testing.assert_allclose(counts / repeats, incl[row], atol=0.05)


def test_ranker_only_shows_the_first_slots() -> None:
    week = fake_week(10)
    features = rp.ProductFeatures.fit(week, np.arange(10))
    incl = rp.inclusion(None, features, week, k=3, draws=1, batch_requests=4, seed=0)
    np.testing.assert_array_equal(incl[:, :3], 1.0)
    np.testing.assert_array_equal(incl[:, 3:], 0.0)
    np.testing.assert_allclose(rp.true_value(incl, week.label), week.label[:, :3].sum(axis=1))


# ------------------------------------------------------------------ off-policy pieces


def test_request_terms_equal_the_ope_estimators_on_slot_rows() -> None:
    week = fake_week(400, taste=0.1)
    logged = rp.simulate_logging(week, 3, 0.3, seed=1)
    rng = np.random.default_rng(0)
    target = rng.dirichlet(np.ones(week.n_candidates), size=week.n_requests) * 3
    terms = rp.request_terms(target, logged, week.prob)
    rows = rp.ope_rows(target, logged, week.prob)
    assert len(rows) == 3 * week.n_requests
    assert terms.estimate("ips") == pytest.approx(3 * est.ips(rows))
    assert terms.estimate("snips") == pytest.approx(3 * est.snips(rows))
    assert terms.estimate("dm") == pytest.approx(3 * est.direct_method(rows))
    assert terms.estimate("dr") == pytest.approx(3 * est.doubly_robust(rows))


def test_ips_and_dr_are_unbiased_over_many_logged_weeks() -> None:
    week = fake_week(500, taste=0.2)
    target = np.zeros((week.n_requests, week.n_candidates))
    target[:, [9, 5, 2]] = 1.0  # far from what the logging policy prefers
    truth = rp.true_value(target, week.label).mean()
    ips, dr = [], []
    for seed in range(300):
        terms = rp.request_terms(target, rp.simulate_logging(week, 3, 0.3, seed), week.prob)
        ips.append(terms.estimate("ips"))
        dr.append(terms.estimate("dr"))
    for values in (ips, dr):
        standard_error = np.std(values) / np.sqrt(len(values))
        assert abs(np.mean(values) - truth) < 4 * standard_error


def test_bootstrap_resamples_whole_requests() -> None:
    weights = rp.bootstrap_weights(50, 10, seed=0)
    assert all(w.sum() == 50 and np.all(w == np.round(w)) for w in weights)
    again = rp.bootstrap_weights(50, 10, seed=0)
    assert all(np.array_equal(a, b) for a, b in zip(weights, again, strict=True))


# ------------------------------------------------------------------ the experiment


@pytest.fixture(scope="module")
def planted(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[rp.ReplayReport, rp.FinalPolicy, Path]:
    """A made-up val + test week with a taste the ranker misses, run end to end."""
    learn = fake_week(3000, split="val", seed=1, taste=0.15)
    test = fake_week(3000, split="test", seed=2, taste=0.15)
    log_dir = tmp_path_factory.mktemp("replay") / "logs"
    report, final = rp.run_replay(learn, test, small_config(), {"version": "7"}, {"version": "3"},
                                  log_dir)  # fmt: skip
    return report, final, log_dir


def test_bandit_learns_a_taste_the_ranker_misses(planted: Any) -> None:
    report, final, _ = planted
    policies = report.test["policies"]
    ranker = policies[rp.RANKER_ONLY]["true_value"]["mean"]
    for name in ("linucb", "linear_ts"):
        assert policies[name]["true_value"]["mean"] > ranker
        assert all(policies[name]["true_lift_vs_ranker"]["excludes_zero"])
        assert report.verdicts[name].startswith("replay: better")
    assert final.name == report.registered_policy
    assert set(report.tuning["epsilon_greedy"]["settings"][0]) == {
        "settings", "held_out_value", "lift_vs_ranker", "explored_share_while_learning",
        "learn_seconds",
    }  # fmt: skip


def test_estimates_cover_the_true_value(planted: Any) -> None:
    report, _, _ = planted
    for entry in report.test["policies"].values():
        for seed, truth in enumerate(entry["true_value"]["seeds"]):
            dr = entry["estimates"]["dr"]["intervals"][seed]
            # Seed-level DR interval should usually contain the replay truth; allow a
            # small miss since a 95 % interval misses 1 time in 20.
            width = dr["upper"] - dr["lower"]
            assert dr["lower"] - 0.25 * width <= truth <= dr["upper"] + 0.25 * width


def test_logged_slates_pass_the_impression_contract(planted: Any) -> None:
    report, _, log_dir = planted
    df = read_impressions(log_dir)
    assert df.height == report.weeks["eval"]["requests"]
    assert set(df["policy"].unique()) == {rp.LOGGING_POLICY}
    assert df["policy_version"][0] == "ranker-v7"
    assert df["chosen"].list.len().unique().to_list() == [3]


def test_report_is_json_with_numbers_only(planted: Any, tmp_path: Path) -> None:
    report, _, _ = planted
    path = rp.write_report(report, tmp_path / "r.json")
    saved = json.loads(path.read_text())
    assert saved["registered_policy"] in saved["test"]["policies"]
    assert "c0" not in path.read_text()  # no customer ids
    png = rp.plot_replay(report, tmp_path / "r.png")
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_saved_state_rebuilds_the_same_policy(planted: Any) -> None:
    report, final, _ = planted
    state = json.loads(json.dumps(rp.policy_state(final, small_config(), report.ranker,
                                                  report.retriever)))  # fmt: skip
    rebuilt = rp.policy_from_state(state, seed=0)
    np.testing.assert_allclose(rebuilt.model.theta, final.policy.model.theta, atol=1e-9)
    assert type(rebuilt) is type(final.policy)
    assert state["ranker_version"] == "7" and state["retriever_version"] == "3"
    if isinstance(final.policy, EpsilonGreedy):
        assert isinstance(rebuilt, EpsilonGreedy)
        assert rebuilt.epsilon == final.policy.epsilon


# ------------------------------------------------------------------ the whole command


def _invoke(*args: str) -> Any:
    return CliRunner().invoke(app, list(args))


def test_cli_runs_on_the_sample_and_registers_the_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
        "replay:\n  n_candidates: 5\n  slate_size: 2\n  seeds: [0, 1]\n  device: cpu\n"
        "  bootstrap: 100\n  inclusion_draws: 20\n  propensity_samples: 10\n"
        "  grid:\n    epsilon_greedy: [{epsilon: 0.0}]\n    linucb: [{alpha: 0.1}]\n"
        "    linear_ts: [{v: 0.1}]\n"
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
    ]  # fmt: skip
    for step in steps:
        result = _invoke(step[0], "--processed-dir", str(processed), *step[1:])
        assert result.exit_code == 0, (step[0], result.output)

    report, plot, logs = tmp_path / "replay.json", tmp_path / "replay.png", tmp_path / "logs"
    common = ["--processed-dir", str(processed), "--config", str(bandit), "--report",
              str(report), "--plot", str(plot), "--log-dir", str(logs)]  # fmt: skip
    result = _invoke("bandit-replay", *common)
    assert result.exit_code == 0, result.output
    saved = json.loads(report.read_text())
    assert saved["registered_version"] == "1"
    assert saved["ranker"]["version"] == "1" and saved["retriever"]["version"] == "1"
    assert saved["weeks"]["eval"]["split"] == "test"
    assert (processed / rp.BANDIT_FOLDER / "test.npz").is_file()
    assert plot.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert read_impressions(logs).height == saved["weeks"]["eval"]["requests"]

    version = client.get_model_version_by_alias("bandit-policy", "staging")
    assert version.tags["policy"] == saved["registered_policy"]
    assert version.tags["ranker_version"] == "1"
    policy, state = rp.load_policy(uri)
    assert state["slate_size"] == 2 and policy.slate_size == 2
    # The registered MLflow model gives the same reward guess as the rebuilt policy.
    import mlflow.pyfunc
    import pandas as pd

    dim = len(state["features"]["mean"]) - 1
    rng = np.random.default_rng(0)
    context, item = rng.standard_normal(dim), np.concatenate([[0.05], rng.standard_normal(dim)])
    loaded = mlflow.pyfunc.load_model("models:/bandit-policy@staging")
    guess = loaded.predict(pd.DataFrame({"context": [context.tolist()], "item": [item.tolist()],
                                         "prior": [0.05]}))  # fmt: skip
    expected = 0.05 + policy.model.mean(policy.features(context, item[None, :]))[0]
    assert float(guess[0]) == pytest.approx(expected)

    # A second run can reuse the saved weeks.
    result = _invoke("bandit-replay", *common, "--reuse-weeks")
    assert result.exit_code == 0, result.output
    assert "Reused" in result.output
    assert str(client.get_model_version_by_alias("bandit-policy", "staging").version) == "2"
