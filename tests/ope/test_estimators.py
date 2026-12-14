"""Tests for the off-policy estimators (shelfsense.ope.estimators)."""

from __future__ import annotations

import numpy as np
import pytest

from shelfsense.ope import OPEError
from shelfsense.ope.estimators import (
    ESTIMATORS,
    LoggedData,
    direct_method,
    doubly_robust,
    estimate_all,
    importance_weights,
    ips,
    snips,
)
from shelfsense.ope.synthetic import ClickWorld


def tiny() -> LoggedData:
    """Three rounds, two actions, small enough to check by hand."""
    return LoggedData(
        action=np.array([0, 1, 0]),
        reward=np.array([1.0, 0.0, 1.0]),
        pscore=np.array([0.5, 0.25, 0.8]),
        action_dist=np.array([[1.0, 0.0], [0.5, 0.5], [0.4, 0.6]]),
        estimated_rewards=np.array([[0.6, 0.2], [0.3, 0.5], [0.9, 0.1]]),
    )


def test_weights_by_hand() -> None:
    # w = target prob of the shown action / propensity
    assert importance_weights(tiny()) == pytest.approx([2.0, 2.0, 0.5])


def test_ips_by_hand() -> None:
    assert ips(tiny()) == pytest.approx((2 * 1 + 2 * 0 + 0.5 * 1) / 3)


def test_snips_by_hand() -> None:
    assert snips(tiny()) == pytest.approx((2 * 1 + 0.5 * 1) / (2 + 2 + 0.5))


def test_dm_by_hand() -> None:
    model = [1.0 * 0.6, 0.5 * 0.3 + 0.5 * 0.5, 0.4 * 0.9 + 0.6 * 0.1]
    assert direct_method(tiny()) == pytest.approx(np.mean(model))


def test_dr_by_hand() -> None:
    model = np.array([0.6, 0.4, 0.42])
    fix = np.array([2 * (1 - 0.6), 2 * (0 - 0.5), 0.5 * (1 - 0.9)])
    assert doubly_robust(tiny()) == pytest.approx(np.mean(model + fix))


def test_clip_caps_the_weights() -> None:
    assert importance_weights(tiny(), clip=1.0) == pytest.approx([1.0, 1.0, 0.5])
    assert ips(tiny(), clip=1.0) == pytest.approx((1 + 0 + 0.5) / 3)
    with pytest.raises(OPEError, match="clip"):
        ips(tiny(), clip=0)


def test_same_policy_means_plain_average() -> None:
    """If the target is the logging policy, every weight is 1 and IPS = SNIPS = mean reward."""
    rng = np.random.default_rng(0)
    dist = rng.dirichlet(np.ones(4), size=500)
    action = np.array([rng.choice(4, p=p) for p in dist])
    reward = rng.integers(0, 2, 500).astype(float)
    data = LoggedData(action, reward, dist[np.arange(500), action], dist)
    assert ips(data) == pytest.approx(reward.mean())
    assert snips(data) == pytest.approx(reward.mean())


def test_snips_with_no_weight_is_zero() -> None:
    data = LoggedData(np.array([0]), np.array([1.0]), np.array([1.0]), np.array([[0.0, 1.0]]))
    assert snips(data) == 0.0


def test_take_keeps_rows_in_step() -> None:
    picked = tiny().take(np.array([2, 2, 0]))
    assert picked.action.tolist() == [0, 0, 0]
    assert picked.pscore.tolist() == [0.8, 0.8, 0.5]
    assert picked.estimated_rewards is not None
    assert picked.estimated_rewards[0].tolist() == [0.9, 0.1]


def test_estimate_all_names() -> None:
    assert set(estimate_all(tiny())) == set(ESTIMATORS) == {"ips", "snips", "dm", "dr"}
    assert estimate_all(tiny(), ("ips",)) == {"ips": ips(tiny())}
    with pytest.raises(OPEError, match="Unknown estimator"):
        estimate_all(tiny(), ("magic",))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"pscore": np.array([0.5, 0.0, 0.8])}, "pscore must be in"),
        ({"pscore": np.array([0.5, 1.2, 0.8])}, "pscore must be in"),
        ({"action": np.array([0, 2, 0])}, "action indices"),
        ({"action": np.array([0.0, 1.0, 0.0])}, "integer"),
        ({"reward": np.array([1.0, np.nan, 0.0])}, "NaN"),
        ({"reward": np.array([1.0, 0.0])}, "same length"),
        ({"action_dist": np.array([[1.0, 0.0], [0.5, 0.4], [0.4, 0.6]])}, "add up to 1"),
        ({"action_dist": np.array([[1.1, -0.1], [0.5, 0.5], [0.4, 0.6]])}, "negative"),
        ({"action_dist": np.ones((3,))}, "shape"),
        ({"estimated_rewards": np.ones((3, 3))}, "estimated_rewards must have shape"),
    ],
)
def test_bad_logs_are_refused(change: dict[str, np.ndarray], message: str) -> None:
    base = tiny()
    values = {
        "action": base.action,
        "reward": base.reward,
        "pscore": base.pscore,
        "action_dist": base.action_dist,
        "estimated_rewards": base.estimated_rewards,
        **change,
    }
    with pytest.raises(OPEError, match=message):
        LoggedData(**values)  # type: ignore[arg-type]


def test_dm_and_dr_need_a_model() -> None:
    data = LoggedData(np.array([0]), np.array([1.0]), np.array([1.0]), np.array([[1.0, 0.0]]))
    with pytest.raises(OPEError, match="estimated_rewards"):
        direct_method(data)
    with pytest.raises(OPEError, match="estimated_rewards"):
        doubly_robust(data)


# --- Unbiasedness and "double" robustness, averaged over many logs of a made-up world ---

WORLD = ClickWorld(seed=0)
TRUTH = WORLD.true_value("target", 200_000, np.random.default_rng(1))


def average_over_logs(make_data: str, n_logs: int = 150, n_rounds: int = 2000) -> dict[str, float]:
    """Mean estimate over many logs, for a given way of filling in the model/propensities."""
    rng = np.random.default_rng(2)
    sums = dict.fromkeys(("ips", "dm", "dr"), 0.0)
    for _ in range(n_logs):
        x, action, clicks, pscore = WORLD.draw_log(n_rounds, rng)
        model = WORLD.click_chance(x)
        if make_data == "bad_model":
            model = np.full_like(model, 0.5)
        if make_data == "bad_propensity":
            pscore = np.full_like(pscore, 1 / WORLD.n_actions)
        data = LoggedData(action, clicks, pscore, WORLD.target_policy(x), model)
        sums["ips"] += ips(data)
        sums["dm"] += direct_method(data)
        sums["dr"] += doubly_robust(data)
    return {k: v / n_logs for k, v in sums.items()}


def test_ips_is_unbiased() -> None:
    assert average_over_logs("bad_model")["ips"] == pytest.approx(TRUTH, abs=0.01)


def test_dr_survives_a_wrong_model() -> None:
    """Right propensities, model says 0.5 for everything: DM is far off, DR is not."""
    means = average_over_logs("bad_model")
    assert abs(means["dm"] - TRUTH) > 0.1
    assert means["dr"] == pytest.approx(TRUTH, abs=0.01)


def test_dr_survives_wrong_propensities() -> None:
    """Right model, propensities replaced by 1/n_actions: IPS is far off, DR is not."""
    means = average_over_logs("bad_propensity")
    assert abs(means["ips"] - TRUTH) > 0.1
    assert means["dr"] == pytest.approx(TRUTH, abs=0.01)
