"""Tests for the bandit policies (shelfsense.bandit.policies).

Three kinds of test:

* Small hand-made inputs where the right answer is known: the outer features, the ridge
  model, the exact ε-greedy propensity, ties.
* "Honest propensities": every slot's probabilities add up to 1, and when a policy is
  asked many times without learning, each item is picked about as often as its
  propensity says.
* Learning in the made-up linear world (shelfsense.bandit.synthetic), with 3 seeds:
  LinUCB and LinTS regret grows sub-linearly and ends below ε-greedy's.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from shelfsense.bandit import BanditError
from shelfsense.bandit.policies import (
    POLICIES,
    BanditPolicy,
    Candidates,
    EpsilonGreedy,
    LinearThompsonSampling,
    LinUCB,
    RidgeRegression,
    make_policy,
    outer_dim,
    outer_features,
)
from shelfsense.bandit.synthetic import LinearWorld, growth_exponent, run_policy

SEEDS = (0, 1, 2)
SETTINGS: dict[str, dict[str, Any]] = {
    "epsilon_greedy": {"epsilon": 0.1},
    "linucb": {"alpha": 1.0},
    "linear_ts": {"v": 0.5, "propensity_samples": 200},
}


def _candidates(n: int = 6, item_dim: int = 2, seed: int = 0) -> Candidates:
    rng = np.random.default_rng(seed)
    return Candidates(tuple(f"a{i}" for i in range(n)), rng.standard_normal((n, item_dim)))


def _policy(name: str, **overrides: Any) -> BanditPolicy:
    settings = {**SETTINGS[name], "slate_size": 3, "seed": 0, **overrides}
    return make_policy(name, outer_dim(2, 2), **settings)


def _trained(name: str, rounds: int = 200, **overrides: Any) -> BanditPolicy:
    """A policy that has had some feedback, so its guesses are no longer all 0."""
    world = LinearWorld(context_dim=2, item_dim=2, n_candidates=6, seed=0)
    policy = _policy(name, **overrides)
    run_policy(policy, world, rounds, seed=0)
    return policy


# ------------------------------------------------------------------ building blocks


def test_outer_features_holds_constant_each_feature_and_every_product() -> None:
    x = outer_features(np.array([2.0, 3.0]), np.array([[5.0], [7.0]]))
    # rows: [1, item] x [1, c1, c2] -> 1, c1, c2, item, item*c1, item*c2
    np.testing.assert_allclose(x, [[1, 2, 3, 5, 10, 15], [1, 2, 3, 7, 14, 21]])
    assert x.shape[1] == outer_dim(2, 1)


def test_candidates_reject_bad_input() -> None:
    with pytest.raises(BanditError, match="unique"):
        Candidates(("a", "a"), np.zeros((2, 1)))
    with pytest.raises(BanditError, match="one row per item"):
        Candidates(("a", "b"), np.zeros((3, 1)))
    with pytest.raises(BanditError, match="at least one"):
        Candidates((), np.zeros((0, 1)))
    with pytest.raises(BanditError, match="NaN"):
        Candidates(("a",), np.array([[np.nan]]))
    # A plain list of numbers becomes one feature per item.
    assert Candidates(("a", "b"), np.array([1.0, 2.0])).features.shape == (2, 1)


def test_ridge_update_matches_solving_from_scratch() -> None:
    rng = np.random.default_rng(1)
    model = RidgeRegression(dim=4, l2=2.0)
    xs = rng.standard_normal((50, 4))
    rewards = rng.standard_normal(50)
    for x, r in zip(xs, rewards, strict=True):
        model.update(x, float(r))
    a = 2.0 * np.eye(4) + xs.T @ xs
    np.testing.assert_allclose(model.a_inv, np.linalg.inv(a), atol=1e-10)
    np.testing.assert_allclose(model.theta, np.linalg.solve(a, xs.T @ rewards), atol=1e-10)
    # Rows like the training data are less uncertain than a brand-new direction.
    assert model.width(xs[:1])[0] < model.width(np.array([[0.0, 0, 0, 100]]))[0]


def test_ridge_recovers_the_true_weights_without_noise() -> None:
    rng = np.random.default_rng(2)
    true = np.array([0.5, -1.0, 2.0])
    model = RidgeRegression(dim=3, l2=1e-6)
    for x in rng.standard_normal((2_500, 3)):  # passes the refresh of A⁻¹ at 1,000 and 2,000
        model.update(x, float(x @ true))
    np.testing.assert_allclose(model.theta, true, atol=1e-6)


def test_ridge_rejects_bad_updates() -> None:
    model = RidgeRegression(dim=2)
    with pytest.raises(BanditError, match="length 2"):
        model.update(np.zeros(3), 1.0)
    with pytest.raises(BanditError, match="finite"):
        model.update(np.zeros(2), float("nan"))
    with pytest.raises(BanditError):
        RidgeRegression(dim=0)
    with pytest.raises(BanditError):
        RidgeRegression(dim=2, l2=0.0)


def test_a_late_reward_gives_the_same_model_as_learning_it_at_once() -> None:
    """Learn with reward 0, then add the reward: same A, b and θ as one update."""
    rng = np.random.default_rng(3)
    xs, rewards = rng.standard_normal((30, 4)), rng.random(30)
    at_once, late = RidgeRegression(dim=4), RidgeRegression(dim=4)
    for x, r in zip(xs, rewards, strict=True):
        at_once.update(x, float(r))
        late.update(x, 0.0)
    for x, r in zip(xs, rewards, strict=True):
        late.add_reward(x, float(r))
    np.testing.assert_allclose(late.a, at_once.a)
    np.testing.assert_allclose(late.b, at_once.b, atol=1e-12)
    np.testing.assert_allclose(late.theta, at_once.theta, atol=1e-10)
    with pytest.raises(BanditError, match="length 4"):
        late.add_reward(np.zeros(3), 1.0)
    with pytest.raises(BanditError, match="finite"):
        late.add_reward(np.zeros(4), float("inf"))


def test_ridge_state_can_be_saved_and_loaded() -> None:
    rng = np.random.default_rng(4)
    model = RidgeRegression(dim=3)
    for x in rng.standard_normal((20, 3)):
        model.update(x, float(x.sum()))
    copy = RidgeRegression(dim=3)
    copy.load(model.a, model.b, model.n_updates)
    np.testing.assert_allclose(copy.theta, model.theta, atol=1e-12)
    np.testing.assert_allclose(copy.a_inv, model.a_inv, atol=1e-12)
    assert copy.n_updates == 20
    with pytest.raises(BanditError, match="needs"):
        copy.load(np.eye(2), np.zeros(2), 0)
    with pytest.raises(BanditError, match="NaN"):
        copy.load(np.full((3, 3), np.nan), np.zeros(3), 0)


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("epsilon_greedy", {"epsilon": 1.5}),
        ("linucb", {"alpha": -1.0}),
        ("linear_ts", {"v": -0.1}),
        ("linear_ts", {"propensity_samples": 0}),
        ("linucb", {"slate_size": 0}),
    ],
)
def test_bad_settings_are_refused(name: str, bad: dict[str, Any]) -> None:
    with pytest.raises(BanditError):
        _policy(name, **bad)


def test_unknown_policy_and_wrong_feature_size_are_refused() -> None:
    with pytest.raises(BanditError, match="Unknown policy"):
        make_policy("random", 3)
    policy = make_policy("linucb", dim=5)
    with pytest.raises(BanditError, match="built for 5 features"):
        policy.select(np.zeros(2), _candidates())


def test_registry_names_match_the_classes() -> None:
    expected = {
        "epsilon_greedy": EpsilonGreedy,
        "linucb": LinUCB,
        "linear_ts": LinearThompsonSampling,
    }
    assert expected == POLICIES


# ------------------------------------------------------------------ the slate


@pytest.mark.parametrize("name", sorted(SETTINGS))
def test_select_fills_the_slots_with_different_items(name: str) -> None:
    policy = _trained(name)
    candidates = _candidates()
    slate = policy.select(np.array([0.3, -0.2]), candidates)
    assert len(slate) == 3
    assert len(set(slate.items)) == 3
    assert slate.items == tuple(candidates.item_ids[j] for j in slate.indices)
    assert slate.slot_probabilities.shape == (3, len(candidates))
    assert np.all((slate.propensities > 0) & (slate.propensities <= 1))
    assert slate.expected_rewards.shape == (3,)


@pytest.mark.parametrize("name", sorted(SETTINGS))
def test_each_slot_is_a_probability_distribution_over_the_items_left(name: str) -> None:
    slate = _trained(name).select(np.array([1.0, 0.5]), _candidates(seed=3))
    probs = slate.slot_probabilities
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    assert np.all(probs >= 0)
    for slot, j in enumerate(slate.indices):
        # An item placed in an earlier slot can't be picked again.
        assert np.all(probs[slot + 1 :, j] == 0)
        assert probs[slot, j] == slate.propensities[slot]


def test_fewer_candidates_than_slots_fills_only_what_exists() -> None:
    slate = _policy("linucb", slate_size=12).select(np.zeros(2), _candidates(n=4))
    assert len(slate) == 4
    assert sorted(slate.indices) == [0, 1, 2, 3]


def test_epsilon_greedy_propensity_is_the_exact_formula() -> None:
    eps, n = 0.2, 6
    policy = _trained("epsilon_greedy", epsilon=eps)
    slate = policy.select(np.array([0.1, 0.9]), _candidates(n=n))
    for slot in range(len(slate)):
        left = n - slot
        greedy = 1 - eps + eps / left
        expected = eps / left if slate.explored[slot] else greedy
        assert slate.propensities[slot] == pytest.approx(expected)


def test_linucb_is_deterministic_and_splits_exact_ties() -> None:
    policy = _trained("linucb")
    slate = policy.select(np.array([0.1, 0.9]), _candidates())
    np.testing.assert_allclose(slate.propensities, 1.0)
    # Two identical items tie exactly: each gets half of the first slot.
    twins = Candidates(("x", "y"), np.array([[1.0, 2.0], [1.0, 2.0]]))
    first = policy.select(np.array([0.1, 0.9]), twins).slot_probabilities[0]
    np.testing.assert_allclose(first, [0.5, 0.5])


@pytest.mark.parametrize(
    ("name", "overrides", "tolerance"),
    [
        ("epsilon_greedy", {"epsilon": 0.5}, 0.03),
        ("linear_ts", {"v": 1.0, "propensity_samples": 400}, 0.05),
    ],
)
def test_propensities_match_how_often_items_are_really_picked(
    name: str, overrides: dict[str, Any], tolerance: float
) -> None:
    """Ask 2,000 times without learning: first-slot pick shares ≈ the stated chances."""
    policy = _trained(name, rounds=30, **overrides)
    context, candidates = np.array([0.4, -0.7]), _candidates(seed=5)
    picks = np.zeros(len(candidates))
    stated = np.zeros(len(candidates))
    asks = 2_000
    for _ in range(asks):
        slate = policy.select(context, candidates)
        picks[slate.indices[0]] += 1
        stated += slate.slot_probabilities[0]
    np.testing.assert_allclose(picks / asks, stated / asks, atol=tolerance)
    # The policy really is random here (otherwise the check would be trivial).
    assert (picks > 0).sum() >= 2


def test_explored_flags_follow_the_settings() -> None:
    context, candidates = np.array([0.2, 0.3]), _candidates()
    # No randomness and no bonus: always the best guess.
    assert not _trained("epsilon_greedy", epsilon=0.0).select(context, candidates).explored.any()
    assert not _trained("linucb", alpha=0.0).select(context, candidates).explored.any()
    # Always random: most slots are not the best guess (5 of 6, 4 of 5 ... on average).
    policy = _trained("epsilon_greedy", epsilon=1.0)
    share = np.mean([policy.select(context, candidates).explored.mean() for _ in range(300)])
    assert 0.65 < share < 0.85


@pytest.mark.parametrize("name", sorted(SETTINGS))
def test_same_seed_same_choices(name: str) -> None:
    def run() -> tuple[str, ...]:
        policy = _trained(name, rounds=50)
        return policy.select(np.array([0.3, 0.3]), _candidates()).items

    assert run() == run()


@pytest.mark.parametrize("name", sorted(SETTINGS))
def test_positive_feedback_raises_an_items_chance(name: str) -> None:
    """Clicks on one item, nothing on the others: it ends up first (nearly) every time."""
    context = np.array([0.5, 0.5])
    candidates = _candidates(n=5, seed=7)
    policy = _policy(name, slate_size=1)
    # An item the untrained policy would not put first.
    favourite = (policy.select(context, candidates).indices[0] + 1) % len(candidates)
    before = policy.select(context, candidates).slot_probabilities[0, favourite]
    for _ in range(100):
        for j in range(len(candidates)):
            policy.update(context, candidates.features[j], 1.0 if j == favourite else 0.0)
    after = policy.select(context, candidates).slot_probabilities[0, favourite]
    assert after > before
    assert after > 0.9


def test_update_slate_needs_one_reward_per_slot() -> None:
    policy = _policy("linucb")
    candidates = _candidates()
    slate = policy.select(np.zeros(2), candidates)
    with pytest.raises(BanditError, match="3 slots but 2 rewards"):
        policy.update_slate(np.zeros(2), candidates, slate, [1.0, 0.0])
    policy.update_slate(np.zeros(2), candidates, slate, [1.0, 0.0, 0.0])
    assert policy.model.n_updates == 3


# ------------------------------------------------------------------ learning (regret)


@pytest.fixture(scope="module")
def regret() -> dict[str, list[np.ndarray]]:
    """Cumulative regret curves: every policy, the same 3 made-up worlds, 1,500 rounds."""
    curves: dict[str, list[np.ndarray]] = {}
    for name, settings in SETTINGS.items():
        curves[name] = []
        for seed in SEEDS:
            world = LinearWorld(seed=seed)
            policy = make_policy(name, world.dim, slate_size=1, seed=seed, **settings)
            curves[name].append(run_policy(policy, world, 1_500, seed))
    return curves


@pytest.mark.parametrize("name", ["linucb", "linear_ts"])
def test_linucb_and_lints_regret_grows_sub_linearly(
    regret: dict[str, list[np.ndarray]], name: str
) -> None:
    for curve in regret[name]:
        # Regret added in the second half is much smaller than in the first half ...
        half = len(curve) // 2
        assert curve[-1] - curve[half - 1] < 0.5 * curve[half - 1]
        # ... and grows like t^slope with slope far below 1 (a straight line).
        assert growth_exponent(curve) < 0.5


def test_epsilon_greedy_regret_keeps_growing_almost_linearly(
    regret: dict[str, list[np.ndarray]],
) -> None:
    for curve in regret["epsilon_greedy"]:
        # It keeps exploring at the same rate, so the second half adds about as much
        # regret as the first half (a little less: the first half includes learning).
        half = len(curve) // 2
        assert curve[-1] - curve[half - 1] > 0.6 * curve[half - 1]


@pytest.mark.parametrize("name", ["linucb", "linear_ts"])
def test_linucb_and_lints_beat_epsilon_greedy_in_every_world(
    regret: dict[str, list[np.ndarray]], name: str
) -> None:
    for smart, greedy in zip(regret[name], regret["epsilon_greedy"], strict=True):
        assert smart[-1] < 0.5 * greedy[-1]
