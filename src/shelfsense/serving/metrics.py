"""Prometheus metrics: numbers about the running API that Prometheus reads every 15 s.

Prometheus is a separate program (in ``docker/docker-compose.yml``) that asks
``GET /metrics`` for the current numbers every few seconds and keeps their history, so
on-call can see how latency, errors and fallbacks changed over hours or days, even
across API restarts. The API only keeps the current totals; Prometheus does the rest.

What the API reports (all names start with ``shelfsense_``):

=============================================  ==========================================
Metric                                         What it says
=============================================  ==========================================
``http_requests_total``                        Requests answered, by method, route and
                                               status code (200, 401, 429, 503, ...).
``http_request_duration_seconds``              How long each request took, by method and
                                               route (a histogram, see below).
``recommend_stage_duration_seconds``           How long each stage of one recommendation
                                               took: ``features`` (Redis), ``user_tower``,
                                               ``retrieval`` (FAISS), ``ranker`` (with the
                                               calibration) and ``bandit``.
``recommend_fallbacks_total``                  Recommendations served from the popular
                                               list instead, by reason (``timeout``,
                                               ``redis_unavailable``, ...).
``recommend_items_shown_total``                Products put in a recommended list, by
                                               ``exploration`` (``true`` = the bandit
                                               picked it to explore). Exploration share =
                                               the ``true`` rate / the total rate.
``model_version``                              1 for each model version the API loaded,
                                               e.g. ``{model="ranker", version="2"}``.
=============================================  ==========================================

A **histogram** does not keep every time. It counts how many requests were at most
1 ms, at most 2.5 ms, ... (the "buckets"), and Prometheus estimates the p95 from those
counts, e.g. ``histogram_quantile(0.95, rate(..._bucket[5m]))``. The buckets below are
dense around the design doc's budgets (5 to 25 ms per stage, 100 ms per request).

``route`` is the route's pattern (``/v1/products/{id}``), never the real path,
so the number of label values stays small; a path no route matches is ``unmatched``.

Every app gets its own :class:`Metrics` (its own "registry"), because tests build many
apps in one process and Prometheus refuses two metrics with the same name in one
registry. One API process is one app, so in practice there is exactly one.

The Grafana dashboard (``docker/grafana/dashboards/shelfsense-api.json``) draws these
numbers for on-call; ``tests/serving/test_grafana_dashboard.py`` checks it only uses
names from this file.

The admin console's p95 (``latency.py``) still comes from the API's own memory: it must
work without Prometheus running.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Final

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from prometheus_client.exposition import CONTENT_TYPE_LATEST

#: The ``Content-Type`` Prometheus expects from ``/metrics``.
CONTENT_TYPE: Final = CONTENT_TYPE_LATEST

#: The stages of one recommendation, in order (see ``pipeline.py``).
STAGES: Final = ("features", "user_tower", "retrieval", "ranker", "bandit")

#: Why a request got the popular list (see ``recommend.py``).
FALLBACK_REASONS: Final = ("models_unavailable", "redis_unavailable", "timeout", "error")

#: The folder for every process's numbers (prometheus-client reads it at import).
MULTIPROC_ENV: Final = "PROMETHEUS_MULTIPROC_DIR"

#: The ``route`` label of a request no route matched (a 404, or refused before routing).
UNMATCHED: Final = "unmatched"

# Seconds. One stage should take 5 to 25 ms (design doc section 7).
_STAGE_BUCKETS: Final = (
    0.0005, 0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05,
    0.075, 0.1, 0.25, 0.5, 1.0,
)  # fmt: skip
# Seconds. A whole request should take under 100 ms at p95; the recommend time limit
# is 80 ms, the catalogue's 2 s.
_REQUEST_BUCKETS: Final = (
    0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1.0, 2.5, 5.0,
)  # fmt: skip


class Metrics:
    """Every metric the API reports, in one registry of its own."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "shelfsense_http_requests",
            "HTTP requests answered, by method, route pattern and status code.",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.request_seconds = Histogram(
            "shelfsense_http_request_duration_seconds",
            "Time from receiving a request to sending the end of its answer.",
            ["method", "route"],
            buckets=_REQUEST_BUCKETS,
            registry=self.registry,
        )
        self.stage_seconds = Histogram(
            "shelfsense_recommend_stage_duration_seconds",
            "Time spent in each stage of POST /v1/recommend.",
            ["stage"],
            buckets=_STAGE_BUCKETS,
            registry=self.registry,
        )
        self.fallbacks = Counter(
            "shelfsense_recommend_fallbacks",
            "Recommendations served from the popular list instead of the models, by reason.",
            ["reason"],
            registry=self.registry,
        )
        self.items_shown = Counter(
            "shelfsense_recommend_items_shown",
            "Products put in a recommended list, by whether the bandit picked them to explore.",
            ["exploration"],
            registry=self.registry,
        )
        self.model_version = Gauge(
            "shelfsense_model_version",
            "1 for each registered model version the API loaded.",
            ["model", "version"],
            registry=self.registry,
            # With several processes: 1 if any process has it loaded (they all do).
            multiprocess_mode="max",
        )
        # Start every stage and reason at 0, so they exist before the first request:
        # an alert like "fallbacks went up" needs a starting value to compare with.
        for stage in STAGES:
            self.stage_seconds.labels(stage)
        for reason in FALLBACK_REASONS:
            self.fallbacks.labels(reason)
        for exploration in ("true", "false"):
            self.items_shown.labels(exploration)

    def observe_request(self, method: str, route: str, status: int, seconds: float) -> None:
        """Count one answered request and its time."""
        self.requests.labels(method, route, str(status)).inc()
        self.request_seconds.labels(method, route).observe(seconds)

    def observe_stages(self, seconds: Mapping[str, float]) -> None:
        """Record the time of each stage one recommendation went through."""
        for stage, took in seconds.items():
            self.stage_seconds.labels(stage).observe(took)

    def count_fallback(self, reason: str) -> None:
        self.fallbacks.labels(reason).inc()

    def count_items_shown(self, explorations: int, total: int) -> None:
        """Count one served list: ``total`` products, ``explorations`` of them explored."""
        self.items_shown.labels("true").inc(explorations)
        self.items_shown.labels("false").inc(total - explorations)

    def set_model_versions(self, versions: Mapping[str, str]) -> None:
        """Report the loaded versions (model name -> version), replacing older ones."""
        self.model_version.clear()
        for model, version in versions.items():
            self.model_version.labels(model, version).set(1)

    def render(self) -> bytes:
        """Every metric in the Prometheus text format (the body of ``/metrics``); all
        processes' numbers added up when ``PROMETHEUS_MULTIPROC_DIR`` is set."""
        if os.environ.get(MULTIPROC_ENV):
            from prometheus_client import multiprocess

            combined = CollectorRegistry()
            multiprocess.MultiProcessCollector(combined)  # type: ignore[no-untyped-call]
            return generate_latest(combined)
        return generate_latest(self.registry)
