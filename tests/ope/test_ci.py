"""Tests for the bootstrap confidence intervals (shelfsense.ope.ci)."""

from __future__ import annotations

import numpy as np
import pytest

from shelfsense.ope import OPEError
from shelfsense.ope.ci import Interval, bootstrap_ci
from shelfsense.ope.estimators import LoggedData, ips, snips
from shelfsense.ope.synthetic import ClickWorld, make_logged_data


def coin_log(n: int = 400, seed: int = 0) -> LoggedData:
    """Uniform logging over two actions; the target always plays action 0."""
    rng = np.random.default_rng(seed)
    action = rng.integers(0, 2, n)
    reward = rng.integers(0, 2, n).astype(float)
    dist = np.tile([1.0, 0.0], (n, 1))
    return LoggedData(action, reward, np.full(n, 0.5), dist)


def test_interval_shape() -> None:
    interval = bootstrap_ci(coin_log(), ips, n_boot=300)
    assert isinstance(interval, Interval)
    assert interval.lower <= interval.value <= interval.upper
    assert interval.n_boot == 300
    assert interval.level == 0.95
    assert interval.std > 0
    assert interval.contains(interval.value)
    assert not interval.contains(interval.upper + 1)


def test_same_seed_same_interval() -> None:
    a = bootstrap_ci(coin_log(), snips, n_boot=200, seed=7)
    b = bootstrap_ci(coin_log(), snips, n_boot=200, seed=7)
    assert a == b


def test_wider_level_wider_interval() -> None:
    narrow = bootstrap_ci(coin_log(), ips, n_boot=500, level=0.8)
    wide = bootstrap_ci(coin_log(), ips, n_boot=500, level=0.99)
    assert wide.upper - wide.lower > narrow.upper - narrow.lower


def test_constant_rewards_have_no_spread() -> None:
    data = coin_log()
    flat = LoggedData(data.action, np.ones(len(data)), data.pscore, np.full((len(data), 2), 0.5))
    interval = bootstrap_ci(flat, snips, n_boot=100)
    assert interval.lower == interval.upper == pytest.approx(1.0)


@pytest.mark.parametrize(("n_boot", "level"), [(50, 0.95), (200, 1.0), (200, 0.0)])
def test_bad_settings_are_refused(n_boot: int, level: float) -> None:
    with pytest.raises(OPEError):
        bootstrap_ci(coin_log(), ips, n_boot=n_boot, level=level)


def test_coverage_is_near_the_level() -> None:
    """Over 60 logs of a made-up world, the 95% interval should hold the truth ~95% of the time."""
    world = ClickWorld(seed=1)
    truth = world.true_value("target", 100_000, np.random.default_rng(1))
    rng = np.random.default_rng(5)
    hits = 0
    for i in range(60):
        data = make_logged_data(world, 2000, "per_action", rng)
        hits += bootstrap_ci(data, snips, n_boot=200, seed=i).contains(truth)
    assert 0.85 <= hits / 60 <= 1.0
