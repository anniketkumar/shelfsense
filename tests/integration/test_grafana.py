"""Grafana (from docker/docker-compose.yml) loaded the dashboard, reaches Prometheus,
and every chart's query runs without an error.

Skipped unless SHELFSENSE_GRAFANA_URL is set. Start the API and Grafana first::

    make serve API_HOST=0.0.0.0            (in a second terminal)
    make grafana-up
    SHELFSENSE_GRAFANA_URL=http://localhost:3001 uv run pytest tests/integration

CI does this in the ``api-stack`` job.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from typing import Any

import pytest

GRAFANA = os.environ.get("SHELFSENSE_GRAFANA_URL")
# The scrape job the charts show (docker/prometheus/prometheus.yml).
JOB = os.environ.get("SHELFSENSE_PROMETHEUS_JOB", "shelfsense-api")
UID = "shelfsense-api"

pytestmark = pytest.mark.skipif(not GRAFANA, reason="SHELFSENSE_GRAFANA_URL not set")


def _call(path: str, body: dict[str, Any] | None = None) -> Any:
    request = urllib.request.Request(
        f"{GRAFANA}{path}",
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def test_grafana_loaded_the_dashboard() -> None:
    # Anonymous viewers may read it: no login needed to look.
    dashboard = _call(f"/api/dashboards/uid/{UID}")["dashboard"]
    assert dashboard["title"] == "ShelfSense API"
    assert len(dashboard["panels"]) >= 5


def test_every_chart_query_runs() -> None:
    panels = _call(f"/api/dashboards/uid/{UID}")["dashboard"]["panels"]
    queries = [
        {
            "refId": f"{panel['id']}{target['refId']}",
            "datasource": target["datasource"],
            "expr": target["expr"].replace("$job", JOB).replace("$__rate_interval", "1m"),
            "instant": True,
        }
        for panel in panels
        for target in panel["targets"]
    ]
    end = int(time.time() * 1000)
    window = {"from": str(end - 600_000), "to": str(end)}
    answer = _call("/api/ds/query", {**window, "queries": queries})
    for ref, result in answer["results"].items():
        # Prometheus answered (a query with no data yet is fine: no traffic in CI).
        assert result.get("status", 200) == 200 and "error" not in result, (ref, result)
