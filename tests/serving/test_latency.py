"""The in-memory request times behind the admin console's p95 latency."""

from __future__ import annotations

import pytest

from shelfsense.serving.latency import LatencyLog


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_p95_is_a_time_a_real_request_took() -> None:
    log = LatencyLog(clock=FakeClock())
    for ms in [5.0, 1.0, 3.0, 2.0, 4.0]:
        log.add(ms)
    # 95% of 5 requests = 4.75, rounded up to the 5th fastest: the slowest one.
    assert log.p95(60) == 5.0
    for ms in range(6, 21):  # 20 requests: the 19th fastest
        log.add(float(ms))
    assert log.p95(60) == 19.0


def test_only_the_window_counts() -> None:
    clock = FakeClock()
    log = LatencyLog(clock=clock)
    log.add(900.0)  # slow, but an hour ago
    clock.now += 3600
    log.add(10.0)
    assert log.p95(60) == 10.0
    assert log.p95(7200) == 900.0


def test_no_requests_is_none() -> None:
    assert LatencyLog().p95(60) is None


def test_only_the_newest_samples_are_kept() -> None:
    log = LatencyLog(max_samples=3, clock=FakeClock())
    for ms in [100.0, 1.0, 2.0, 3.0]:
        log.add(ms)
    assert len(log) == 3 and log.p95(60) == 3.0  # the 100 ms one was forgotten


def test_max_samples_must_be_positive() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        LatencyLog(max_samples=0)
