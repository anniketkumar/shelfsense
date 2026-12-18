"""Prometheus (from docker/docker-compose.yml) really reads the running API's /metrics.

Skipped unless SHELFSENSE_PROMETHEUS_URL is set. Start the API and Prometheus first,
for example (on Linux the API must listen on 0.0.0.0 so the container can reach it)::

    make serve API_HOST=0.0.0.0            (in a second terminal)
    make prometheus-up
    SHELFSENSE_PROMETHEUS_URL=http://localhost:9090 uv run pytest tests/integration

CI does this in the ``api-stack`` job, and again for the API in Docker in the
``api-docker`` job (``SHELFSENSE_PROMETHEUS_JOB=shelfsense-api-docker``).
"""

from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from typing import Any

import pytest

PROMETHEUS = os.environ.get("SHELFSENSE_PROMETHEUS_URL")
# The scrape job to check (docker/prometheus/prometheus.yml): the API on this computer
# (`make serve`) or the API in Docker (`make api-up`).
JOB = os.environ.get("SHELFSENSE_PROMETHEUS_JOB", "shelfsense-api")
# Prometheus scrapes every 15 s; allow a few rounds for the first one.
WAIT_SECONDS = 90

pytestmark = pytest.mark.skipif(not PROMETHEUS, reason="SHELFSENSE_PROMETHEUS_URL not set")


def _query(expression: str) -> list[dict[str, Any]]:
    url = f"{PROMETHEUS}/api/v1/query?" + urllib.parse.urlencode({"query": expression})
    with urllib.request.urlopen(url, timeout=5) as response:
        body = json.load(response)
    assert body["status"] == "success", body
    return list(body["data"]["result"])


def _wait_for(expression: str) -> list[dict[str, Any]]:
    deadline = time.monotonic() + WAIT_SECONDS
    while True:
        result = _query(expression)
        if result or time.monotonic() > deadline:
            return result
        time.sleep(2)


def test_prometheus_scrapes_the_api() -> None:
    up = _wait_for(f'up{{job="{JOB}"}} == 1')
    assert up, "Prometheus could not reach the API's /metrics (see Status > Target health)"
    # The API's own numbers arrived, not just "the address answered".
    stages = _wait_for(f'shelfsense_recommend_stage_duration_seconds_count{{job="{JOB}"}}')
    assert {series["metric"]["stage"] for series in stages} >= {"features", "ranker"}
