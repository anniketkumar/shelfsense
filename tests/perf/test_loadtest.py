"""The load-test tooling (src/shelfsense/perf/loadtest.py), without running Locust.

Locust itself runs in CI's ``api-docker`` job (`make load-test` against the API in
Docker). Here: reading Locust's CSV files, reading the API's /metrics, the p95 estimate
from histogram buckets, and the pass/fail rule.
"""

from __future__ import annotations

import math
import urllib.request
from pathlib import Path

import pytest

from shelfsense.perf import PerfError
from shelfsense.perf import loadtest as lt
from shelfsense.serving.metrics import Metrics

REPO_ROOT = Path(__file__).resolve().parents[2]

STATS_HEADER = (
    "Type,Name,Request Count,Failure Count,Median Response Time,Average Response Time,"
    "Min Response Time,Max Response Time,Average Content Size,Requests/s,Failures/s,"
    "50%,66%,75%,80%,90%,95%,98%,99%,99.9%,99.99%,100%"
)


def write_stats(path: Path, rows: list[tuple[str, int, int, float, int, int, int, int]]) -> Path:
    """rows: (name, requests, failures, req/s, p50, p95, p99, max)."""
    lines = [STATS_HEADER]
    for name, n, fails, rps, p50, p95, p99, top in rows:
        kind = "" if name == lt.ALL else "POST"
        lines.append(
            f"{kind},{name},{n},{fails},{p50},{p50},1,{top},900,{rps},0,"
            f"{p50},{p50},{p50},{p50},{p95},{p95},{p99},{p99},{top},{top},{top}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_repo_config_loads() -> None:
    config = lt.load_config(REPO_ROOT / "configs" / "loadtest.yaml")
    assert config.rates == (10, 50, 100)
    assert config.target_rate == 50
    assert config.p95_target_ms == 100


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"rates": []}, "rates"),
        ({"rates": [0]}, "rates"),
        ({"new_visitor_share": 2}, "new_visitor_share"),
        ({"customers": 0}, "customers"),
        ({"run_seconds": 0}, "run_seconds"),
        ({"speed": 1}, "Unknown"),
    ],
)
def test_bad_settings_are_rejected(raw: dict[str, object], message: str) -> None:
    with pytest.raises(PerfError, match=message):
        lt.LoadTestConfig.from_mapping(raw)


def test_rates_are_sorted() -> None:
    assert lt.LoadTestConfig.from_mapping({"rates": [100, 10, 50]}).rates == (10, 50, 100)


def test_read_locust_stats(tmp_path: Path) -> None:
    path = write_stats(
        tmp_path / "s.csv",
        [
            (lt.KNOWN, 80, 2, 8.0, 17, 25, 31, 40),
            (lt.NEW_VISITOR, 20, 0, 2.0, 11, 16, 19, 22),
            (lt.ALL, 100, 2, 10.0, 16, 24, 30, 40),
        ],
    )
    rows = lt.read_locust_stats(path)
    assert rows[lt.ALL] == lt.LatencyRow(100, 2, 10.0, 16, 24, 30, 40)
    assert rows[lt.KNOWN].p95_ms == 25


def test_stats_without_requests_are_an_error(tmp_path: Path) -> None:
    path = write_stats(tmp_path / "s.csv", [(lt.ALL, 0, 0, 0.0, 0, 0, 0, 0)])
    with pytest.raises(PerfError, match="no requests"):
        lt.read_locust_stats(path)


def test_read_locust_failures(tmp_path: Path) -> None:
    path = tmp_path / "f.csv"
    path.write_text(
        "Method,Name,Error,Occurrences\n"
        f"POST,{lt.KNOWN},CatchResponseError('fallback:popular'),7\n"
        f"POST,{lt.NEW_VISITOR},CatchResponseError('fallback:popular'),1\n"
        f"POST,{lt.KNOWN},CatchResponseError('HTTP 429'),3\n",
        encoding="utf-8",
    )
    assert lt.read_locust_failures(path) == {"fallback:popular": 8, "HTTP 429": 3}
    assert lt.read_locust_failures(tmp_path / "missing.csv") == {}


def test_bucket_quantile_matches_prometheus() -> None:
    # 100 observations: 50 under 10 ms, 40 between 10 and 20 ms, 10 between 20 and 50 ms.
    buckets = {0.01: 50.0, 0.02: 90.0, 0.05: 100.0, math.inf: 100.0}
    # The 95th falls in the 20-50 ms bucket, halfway through its 10 observations.
    assert lt.bucket_quantile(buckets, 0.95) == pytest.approx(0.035)
    assert lt.bucket_quantile(buckets, 0.5) == pytest.approx(0.01)
    assert lt.bucket_quantile({0.01: 0.0, math.inf: 0.0}, 0.95) is None
    assert lt.bucket_quantile({}, 0.95) is None
    # Beyond the last finite bound, all we know is "more than 50 ms".
    assert lt.bucket_quantile({0.05: 1.0, math.inf: 10.0}, 0.95) == 0.05


def test_metrics_are_read_from_the_api_and_differenced() -> None:
    metrics = Metrics()
    before = lt.parse_metrics(metrics.render().decode())
    for _ in range(19):
        metrics.observe_stages({"features": 0.001, "ranker": 0.004})
    metrics.observe_stages({"features": 0.001, "ranker": 0.3})
    metrics.count_fallback("timeout")
    after = lt.parse_metrics(metrics.render().decode())

    assert lt.fallback_counts(before, after) == {
        "models_unavailable": 0,
        "redis_unavailable": 0,
        "timeout": 1,
        "error": 0,
    }
    stages = lt.stage_rows(before, after)
    assert stages["ranker"].requests == 20
    assert stages["ranker"].mean_ms == pytest.approx((19 * 4 + 300) / 20)
    # 19 of 20 at 4 ms: the p95 is inside the 2.5-5 ms bucket.
    assert stages["ranker"].p95_ms is not None
    assert 2.5 <= stages["ranker"].p95_ms <= 5.0
    assert stages["bandit"] == lt.StageRow(requests=0, mean_ms=None, p95_ms=None)


def _rate(rate: int, rps: float, p95: int, fallbacks: int = 0,
          failures: dict[str, int] | None = None) -> lt.RateResult:  # fmt: skip
    config = lt.LoadTestConfig()
    stats = {lt.ALL: lt.LatencyRow(1000, fallbacks, rps, 20, p95, p95 + 10, p95 + 20)}
    # The API's counter also saw the ramp-up (more fallbacks than Locust measured).
    before, after = lt.Scrape(), lt.Scrape(fallbacks={"timeout": float(3 * fallbacks)})
    seen = dict(failures or {})
    if fallbacks:
        seen[lt.FALLBACK_FAILURE] = fallbacks
    return lt.summarise_rate(rate, stats, seen, before, after, config)


def test_the_verdict() -> None:
    assert _rate(10, 9.0, 500).passed is None  # below 50/s: reported, not judged
    assert _rate(50, 49.0, 60).passed is True
    assert _rate(50, 49.0, 100).passed is False  # p95 must be under 100 ms
    assert _rate(50, 40.0, 60).passed is False  # didn't reach 95 % of the rate
    assert _rate(50, 49.0, 60, fallbacks=11).passed is False  # 1.1 % fallbacks
    assert _rate(50, 49.0, 60, fallbacks=10).passed is True  # 1.0 % is allowed
    shares = _rate(50, 49.0, 60, fallbacks=10)
    assert shares.fallback_share == 0.01  # Locust's count over Locust's requests
    assert shares.fallbacks["timeout"] == 30  # the API's count, ramp-up included
    errors = _rate(50, 49.0, 60, failures={"HTTP 429": 1})
    assert errors.errors == 1
    assert errors.passed is False
    assert lt.overall_verdict([_rate(10, 9.0, 500), _rate(50, 49.0, 60)]) is True
    assert lt.overall_verdict([_rate(50, 49.0, 60), _rate(100, 99.0, 150)]) is False
    assert lt.overall_verdict([_rate(10, 9.0, 500)]) is None


def test_locust_command() -> None:
    command = lt.locust_command(Path("loadtest/locustfile.py"), "http://api:8000", 50, 5, 60,
                                Path("out/rate_50"))  # fmt: skip
    assert command[1:3] == ["-m", "locust"]
    assert command[command.index("--users") + 1] == "50"
    assert command[command.index("--spawn-rate") + 1] == "10.0"  # all 50 within 5 s
    assert command[command.index("--run-time") + 1] == "65s"  # ramp-up + measured
    assert "--reset-stats" in command
    assert command[-2:] == ["--csv", "out/rate_50"]
    warm_up = lt.locust_command(Path("l.py"), "http://x", 10, 0, 15, None)
    assert "--csv" not in warm_up
    assert warm_up[warm_up.index("--spawn-rate") + 1] == "10.0"


def test_the_locustfile_exists_and_names_its_rows() -> None:
    text = (REPO_ROOT / "loadtest" / "locustfile.py").read_text(encoding="utf-8")
    # The report reads these row names and this failure text from Locust's CSV.
    assert lt.KNOWN in text
    assert lt.NEW_VISITOR in text
    assert f'"{lt.FALLBACK_FAILURE}"' in text


class _Answer:
    def __init__(self, body: str) -> None:
        self.body = body.encode()

    def __enter__(self) -> _Answer:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body


@pytest.mark.parametrize(
    ("mode", "ok"), [("normal", True), ("popularity_only", False), ("loading", False)]
)
def test_the_load_test_needs_the_models(
    monkeypatch: pytest.MonkeyPatch, mode: str, ok: bool
) -> None:
    body = f'{{"ready": true, "checks": {{"models": {str(ok).lower()}}}, "serving_mode": "{mode}"}}'
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: _Answer(body))
    if ok:
        lt.check_ready("http://api:8000")
    else:
        with pytest.raises(PerfError, match="models are not loaded"):
            lt.check_ready("http://api:8000")
