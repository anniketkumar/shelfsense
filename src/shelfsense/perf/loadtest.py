"""`make load-test`: how fast is `POST /v1/recommend` under load?

What :func:`run_load_test` does, against an API that is already running:

1. **Customers.** Picks ``customers`` customer ids from Redis (the ``feat:user:<id>``
   keys that ``make load-redis`` wrote) and writes them to a text file for Locust. The
   ids stay on this machine: the report only has counts.
2. **Warm-up.** One short run at the lowest rate, not measured.
3. **One run per rate** (10, 50, 100 requests per second). Locust
   (``loadtest/locustfile.py``) adds the shoppers over ``ramp_seconds``, resets its
   numbers, then measures for ``run_seconds``. Before and after each run the API's own
   numbers are read from ``GET /metrics`` (Prometheus format, ``serving/metrics.py``).
4. **Report.** Per rate: the requests per second reached, p50/p95/p99 as Locust saw them
   (from sending the request to the last byte of the answer), how many answers fell back
   to the popular list and why, how many got an error, and an estimate of each pipeline
   stage's p95 from the API's histograms. Written as JSON; ``docs/load_test_report.md``
   explains the numbers.

The **verdict**: the PRD's goal G1 is met when every rate at or above ``target_rate``
(50/s) has a p95 under ``p95_target_ms`` (100 ms), reached at least 95 % of its rate, and
had at most ``max_fallback_share`` fallbacks and no errors.

Locust rounds response times above 100 ms to 2 significant digits (e.g. 150 ms); below
that it keeps whole milliseconds, which is plenty for a 100 ms target.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import logging
import math
import os
import platform
import random
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

import yaml

from shelfsense.perf import PerfError

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Final = Path("configs/loadtest.yaml")
DEFAULT_LOCUSTFILE: Final = Path("loadtest/locustfile.py")
DEFAULT_REPORT: Final = Path("data/reports/load_test.json")

#: The Locust row names (``loadtest/locustfile.py``) and the row with every request.
KNOWN: Final = "/v1/recommend (known customer)"
NEW_VISITOR: Final = "/v1/recommend (new visitor)"
ALL: Final = "Aggregated"
#: Locust failure text for an answer that came from the popular list.
FALLBACK_FAILURE: Final = "fallback:popular"

STAGES: Final = ("features", "user_tower", "retrieval", "ranker", "bandit")
FALLBACK_REASONS: Final = ("models_unavailable", "redis_unavailable", "timeout", "error")


@dataclass(frozen=True)
class LoadTestConfig:
    """The ``loadtest:`` section of ``configs/loadtest.yaml`` (see the comments there)."""

    rates: tuple[int, ...] = (10, 50, 100)
    run_seconds: int = 60
    ramp_seconds: int = 5
    warm_up_seconds: int = 15
    new_visitor_share: float = 0.2
    customers: int = 5000
    p95_target_ms: float = 100.0
    target_rate: int = 50
    max_fallback_share: float = 0.01

    def __post_init__(self) -> None:
        if not self.rates or any(r < 1 for r in self.rates):
            raise PerfError("loadtest.rates must be a list of rates of at least 1")
        if self.run_seconds < 1 or self.ramp_seconds < 0 or self.warm_up_seconds < 0:
            raise PerfError("loadtest run_seconds must be >= 1, ramp/warm-up >= 0")
        if not 0.0 <= self.new_visitor_share <= 1.0:
            raise PerfError("loadtest.new_visitor_share must be between 0 and 1")
        if self.customers < 1:
            raise PerfError("loadtest.customers must be at least 1")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> LoadTestConfig:
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(raw) - known)
        if unknown:
            raise PerfError(f"Unknown loadtest setting(s): {unknown}")
        values = dict(raw)
        if "rates" in values:
            values["rates"] = tuple(sorted(int(r) for r in values["rates"]))
        try:
            return cls(**values)
        except TypeError as error:
            raise PerfError(f"Bad loadtest setting: {error}") from error


def load_config(path: Path = DEFAULT_CONFIG) -> LoadTestConfig:
    """Read the ``loadtest:`` section of ``path``."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run from the repository root.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = document.get("loadtest")
    if not isinstance(section, dict):
        raise PerfError(f"{path} has no 'loadtest:' section")
    return LoadTestConfig.from_mapping(section)


# ------------------------------------------------------------------ Locust's numbers


@dataclass(frozen=True)
class LatencyRow:
    """One Locust row: requests, failures and response times in milliseconds."""

    requests: int
    failures: int
    requests_per_second: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float


def read_locust_stats(stats_csv: Path) -> dict[str, LatencyRow]:
    """The rows of Locust's ``<prefix>_stats.csv``, by name (``Aggregated`` = all)."""
    rows: dict[str, LatencyRow] = {}
    with stats_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["Request Count"]) == 0:
                continue
            rows[row["Name"]] = LatencyRow(
                requests=int(row["Request Count"]),
                failures=int(row["Failure Count"]),
                requests_per_second=float(row["Requests/s"]),
                p50_ms=float(row["50%"]),
                p95_ms=float(row["95%"]),
                p99_ms=float(row["99%"]),
                max_ms=float(row["Max Response Time"]),
            )
    if ALL not in rows:
        raise PerfError(f"{stats_csv} has no requests: did the API answer at all?")
    return rows


def read_locust_failures(failures_csv: Path) -> dict[str, int]:
    """Failures by kind (``fallback:popular``, ``HTTP 429`` ...), all rows together."""
    counts: dict[str, int] = {}
    if not failures_csv.is_file():
        return counts
    with failures_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            # Locust writes e.g. "CatchResponseError('HTTP 429')".
            text = row["Error"]
            kind = text.split("'")[1] if text.count("'") >= 2 else text
            counts[kind] = counts.get(kind, 0) + int(row["Occurrences"])
    return counts


# ------------------------------------------------------------------ the API's numbers


@dataclass
class Scrape:
    """The few metrics the report needs, from one ``GET /metrics``.

    ``stage_buckets[stage]`` = cumulative counts per bucket upper bound (seconds), like
    Prometheus's ``_bucket{le=...}`` series; ``+inf`` included.
    """

    fallbacks: dict[str, float] = field(default_factory=dict)
    stage_buckets: dict[str, dict[float, float]] = field(default_factory=dict)
    stage_sum: dict[str, float] = field(default_factory=dict)
    stage_count: dict[str, float] = field(default_factory=dict)


def parse_metrics(text: str) -> Scrape:
    """Pick the fallback counter and the stage histogram out of Prometheus text."""
    from prometheus_client.parser import text_string_to_metric_families

    scrape = Scrape()
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name == "shelfsense_recommend_fallbacks_total":
                scrape.fallbacks[sample.labels["reason"]] = sample.value
            elif sample.name.startswith("shelfsense_recommend_stage_duration_seconds"):
                stage = sample.labels.get("stage", "")
                if sample.name.endswith("_bucket"):
                    bound = float(sample.labels["le"])
                    scrape.stage_buckets.setdefault(stage, {})[bound] = sample.value
                elif sample.name.endswith("_sum"):
                    scrape.stage_sum[stage] = sample.value
                elif sample.name.endswith("_count"):
                    scrape.stage_count[stage] = sample.value
    return scrape


def fetch_metrics(host: str, timeout: float = 10.0) -> Scrape:
    """``GET {host}/metrics``."""
    url = f"{host.rstrip('/')}/metrics"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return parse_metrics(response.read().decode("utf-8"))
    except OSError as error:
        raise PerfError(f"Could not read {url}: {error}. Is the API running?") from error


def check_ready(host: str, timeout: float = 10.0) -> None:
    """Stop unless ``GET {host}/ready`` says the API serves with its models.

    In ``popularity_only`` mode (models failed to load) every answer is the popular
    list, which takes a few milliseconds: measuring that would say nothing about the
    pipeline.
    """
    url = f"{host.rstrip('/')}/ready"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise PerfError(f"{url} answered {error.code}: the API is not ready yet") from error
    except OSError as error:
        raise PerfError(f"Could not read {url}: {error}. Is the API running?") from error
    mode = body.get("serving_mode")
    if mode != "normal":
        raise PerfError(
            f"The API is in serving_mode {mode!r} (checks: {body.get('checks')}), not "
            "'normal': its models are not loaded, so every answer would be the popular "
            "list. Look at the API log for why."
        )


def bucket_quantile(buckets: Mapping[float, float], q: float) -> float | None:
    """Estimate a quantile from cumulative bucket counts, like Prometheus's
    ``histogram_quantile``: find the bucket the ``q``-th observation falls in and assume
    the observations are spread evenly inside it. ``None`` = no observations.

    Only as precise as the buckets (for example "somewhere between 5 and 7.5 ms").
    """
    bounds = sorted(buckets)
    if not bounds:
        return None
    total = buckets[bounds[-1]]
    if total <= 0:
        return None
    rank = q * total
    lower, below = 0.0, 0.0
    for bound in bounds:
        count = buckets[bound]
        if count >= rank:
            if math.isinf(bound):
                return lower  # past the last finite bucket: its bound is all we know
            if count == below:
                return bound
            return lower + (bound - lower) * (rank - below) / (count - below)
        lower, below = bound, count
    return lower


@dataclass(frozen=True)
class StageRow:
    """One pipeline stage during a run (milliseconds; p95 estimated from buckets)."""

    requests: int
    mean_ms: float | None
    p95_ms: float | None


def stage_rows(before: Scrape, after: Scrape) -> dict[str, StageRow]:
    """Each stage's numbers for the requests between two scrapes."""
    rows: dict[str, StageRow] = {}
    for stage in STAGES:
        count = after.stage_count.get(stage, 0.0) - before.stage_count.get(stage, 0.0)
        total = after.stage_sum.get(stage, 0.0) - before.stage_sum.get(stage, 0.0)
        old = before.stage_buckets.get(stage, {})
        delta = {b: n - old.get(b, 0.0) for b, n in after.stage_buckets.get(stage, {}).items()}
        p95 = bucket_quantile(delta, 0.95)
        rows[stage] = StageRow(
            requests=int(count),
            mean_ms=round(total / count * 1000, 3) if count > 0 else None,
            p95_ms=round(p95 * 1000, 3) if p95 is not None else None,
        )
    return rows


def fallback_counts(before: Scrape, after: Scrape) -> dict[str, int]:
    """Fallbacks by reason between two scrapes."""
    return {
        reason: int(after.fallbacks.get(reason, 0.0) - before.fallbacks.get(reason, 0.0))
        for reason in FALLBACK_REASONS
    }


# ------------------------------------------------------------------ one rate


@dataclass(frozen=True)
class RateResult:
    """Everything measured at one rate."""

    target_rate: int
    requests_per_second: float
    latency: dict[str, LatencyRow]  # Locust rows: known, new visitor, all
    fallbacks: dict[str, int]  # by reason, from the API (ramp-up included)
    fallback_share: float
    errors: int  # answers that were not 200 (429, 503, 5xx ...)
    failure_kinds: dict[str, int]  # Locust's failures by kind
    stages: dict[str, StageRow]
    passed: bool | None  # None = below target_rate (not judged)


def judge(result_rate: int, rps: float, p95: float, share: float, errors: int,
          config: LoadTestConfig) -> bool | None:  # fmt: skip
    """The G1 verdict for one rate (``None`` below ``target_rate``)."""
    if result_rate < config.target_rate:
        return None
    return (
        p95 < config.p95_target_ms
        and rps >= 0.95 * result_rate
        and share <= config.max_fallback_share
        and errors == 0
    )


def summarise_rate(
    rate: int,
    stats: Mapping[str, LatencyRow],
    failures: Mapping[str, int],
    before: Scrape,
    after: Scrape,
    config: LoadTestConfig,
) -> RateResult:
    """Combine Locust's and the API's numbers for one rate."""
    every = stats[ALL]
    fallbacks = fallback_counts(before, after)
    # The share comes from Locust's own count, over the same measured requests as the
    # times. The API's counts by reason also include the ramp-up (they say *why*).
    share = failures.get(FALLBACK_FAILURE, 0) / every.requests if every.requests else 0.0
    errors = sum(n for kind, n in failures.items() if kind != FALLBACK_FAILURE)
    return RateResult(
        target_rate=rate,
        requests_per_second=round(every.requests_per_second, 2),
        latency=dict(stats),
        fallbacks=fallbacks,
        fallback_share=round(share, 5),
        errors=errors,
        failure_kinds=dict(failures),
        stages=stage_rows(before, after),
        passed=judge(rate, every.requests_per_second, every.p95_ms, share, errors, config),
    )


# ------------------------------------------------------------------ running


def sample_customers(redis_url: str, n: int, seed: int = 0) -> list[str]:
    """Up to ``n`` customer ids that Redis has features for (``feat:user:<id>``).

    Redis hands keys back in hash order, which has nothing to do with who the customer
    is, so the first keys found are a fair sample; they are shuffled with ``seed``.
    """
    import redis

    from shelfsense.serving.feature_store import USER_PREFIX

    client = redis.Redis.from_url(redis_url)
    try:
        ids: list[str] = []
        for key in client.scan_iter(match=f"{USER_PREFIX}*", count=10_000):
            ids.append(bytes(key).decode("utf-8").removeprefix(USER_PREFIX))
            if len(ids) >= n:
                break
    except (redis.RedisError, OSError) as error:
        raise PerfError(
            f"Could not read customer ids from Redis at {redis_url}: {error}"
        ) from error
    finally:
        client.close()
    random.Random(seed).shuffle(ids)
    return ids


def locust_command(
    locustfile: Path, host: str, users: int, ramp_seconds: int, run_seconds: int,
    csv_prefix: Path | None,
) -> list[str]:  # fmt: skip
    """The headless Locust command for one run (``sys.executable -m locust ...``)."""
    command = [
        sys.executable, "-m", "locust",
        "-f", str(locustfile),
        "--host", host,
        "--headless",
        "--users", str(users),
        # Shoppers added per second: all of them within ramp_seconds.
        "--spawn-rate", str(max(1.0, users / max(ramp_seconds, 1))),
        "--run-time", f"{ramp_seconds + run_seconds}s",
        # Start counting once every shopper is there.
        "--reset-stats",
        "--only-summary",
        "--loglevel", "WARNING",
    ]  # fmt: skip
    if csv_prefix is not None:
        command += ["--csv", str(csv_prefix)]
    return command


def _run_locust(command: Sequence[str], env: Mapping[str, str]) -> None:
    logger.debug("Running %s", " ".join(command))
    result = subprocess.run(command, env=dict(env), capture_output=True, text=True, check=False)
    # Locust exits with 1 when any request "failed" (fallbacks count as failures in the
    # locustfile), which is a result here, not a crash. Anything else is a crash.
    if result.returncode not in (0, 1):
        tail = (result.stderr or result.stdout)[-2000:]
        raise PerfError(f"Locust exited with code {result.returncode}:\n{tail}")


@dataclass(frozen=True)
class LoadTestReport:
    """What ``make load-test`` writes (JSON)."""

    created_at: str
    host: str
    machine: dict[str, Any]
    settings: dict[str, Any]
    customers_sampled: int
    rates: list[RateResult]
    meets_target: bool | None

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"


def machine_info() -> dict[str, Any]:
    """Where the test ran (the numbers depend on it). No user or host names."""
    import psutil

    return {
        "platform": platform.platform(terse=True),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "memory_gb": round(psutil.virtual_memory().total / 2**30, 1),
    }


def overall_verdict(rates: Iterable[RateResult]) -> bool | None:
    """True when every judged rate passed; None when no rate was judged."""
    judged = [r.passed for r in rates if r.passed is not None]
    return all(judged) if judged else None


def run_load_test(
    config: LoadTestConfig,
    host: str,
    redis_url: str,
    work_dir: Path,
    report_path: Path,
    locustfile: Path = DEFAULT_LOCUSTFILE,
    require_models: bool = True,
) -> LoadTestReport:
    """Warm up, run every rate, and write the report (see the module docstring)."""
    if not locustfile.is_file():
        raise FileNotFoundError(f"{locustfile} not found. Run from the repository root.")
    work_dir.mkdir(parents=True, exist_ok=True)
    customers = sample_customers(redis_url, config.customers)
    if not customers:
        logger.warning("Redis has no customers: every request will be a new visitor.")
    customers_file = work_dir / "customers.txt"
    customers_file.write_text("\n".join(customers) + "\n", encoding="utf-8")
    env = {
        **os.environ,
        "LOADTEST_CUSTOMERS": str(customers_file) if customers else "",
        "LOADTEST_NEW_VISITOR_SHARE": str(config.new_visitor_share),
    }
    if not env.get("SHELFSENSE_API_KEY"):
        raise PerfError("Set SHELFSENSE_API_KEY to the key the API was started with.")
    if require_models:
        check_ready(host)  # fail early if the API is not there or has no models
    else:
        fetch_metrics(host)  # only check that it answers (CI: no trained models)

    lowest = config.rates[0]
    if config.warm_up_seconds > 0:
        logger.info("Warming up: %d/s for %d s (not measured) ...", lowest, config.warm_up_seconds)
        _run_locust(
            locust_command(locustfile, host, lowest, config.ramp_seconds,
                           config.warm_up_seconds, None),
            env,
        )  # fmt: skip

    results: list[RateResult] = []
    for rate in config.rates:
        logger.info(
            "Rate %d/s: %d s ramp-up, then %d s measured ...",
            rate, config.ramp_seconds, config.run_seconds,
        )  # fmt: skip
        prefix = work_dir / f"rate_{rate}"
        before = fetch_metrics(host)
        _run_locust(
            locust_command(locustfile, host, rate, config.ramp_seconds, config.run_seconds,
                           prefix),
            env,
        )  # fmt: skip
        after = fetch_metrics(host)
        # The API's counters also include the ramp-up; Locust's numbers don't.
        result = summarise_rate(
            rate,
            read_locust_stats(Path(f"{prefix}_stats.csv")),
            read_locust_failures(Path(f"{prefix}_failures.csv")),
            before,
            after,
            config,
        )
        every = result.latency[ALL]
        logger.info(
            "  %6.1f req/s  p50 %4.0f  p95 %4.0f  p99 %4.0f ms  fallbacks %.2f %%  errors %d%s",
            result.requests_per_second, every.p50_ms, every.p95_ms, every.p99_ms,
            100 * result.fallback_share, result.errors,
            "" if result.passed is None else ("  PASS" if result.passed else "  FAIL"),
        )  # fmt: skip
        results.append(result)

    report = LoadTestReport(
        created_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        host=host,
        machine=machine_info(),
        settings=asdict(config),
        customers_sampled=len(customers),
        rates=results,
        meets_target=overall_verdict(results),
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.to_json(), encoding="utf-8")
    logger.info("Report: %s", report_path)
    return report
