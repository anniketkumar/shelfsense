"""The drift report's numbers really reach Prometheus through the Pushgateway.

Skipped unless SHELFSENSE_PUSHGATEWAY_URL and SHELFSENSE_PROMETHEUS_URL are set. Start
both first (`make prometheus-up` starts the Pushgateway too), then::

    SHELFSENSE_PUSHGATEWAY_URL=http://localhost:9091 \\
    SHELFSENSE_PROMETHEUS_URL=http://localhost:9090 uv run pytest tests/integration

CI does this in the ``api-stack`` job.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time
import urllib.parse
import urllib.request
from typing import Any

import pytest

from shelfsense.monitoring import drift

PUSHGATEWAY = os.environ.get("SHELFSENSE_PUSHGATEWAY_URL")
PROMETHEUS = os.environ.get("SHELFSENSE_PROMETHEUS_URL")
JOB = "shelfsense-drift"
# Prometheus reads the Pushgateway every 15 s; allow a few rounds.
WAIT_SECONDS = 90

pytestmark = pytest.mark.skipif(
    not (PUSHGATEWAY and PROMETHEUS),
    reason="SHELFSENSE_PUSHGATEWAY_URL and SHELFSENSE_PROMETHEUS_URL not set",
)


def _query(expression: str) -> list[dict[str, Any]]:
    url = f"{PROMETHEUS}/api/v1/query?" + urllib.parse.urlencode({"query": expression})
    with urllib.request.urlopen(url, timeout=5) as response:
        body = json.load(response)
    assert body["status"] == "success", body
    return list(body["data"]["result"])


def _summary(share: float) -> drift.DriftSummary:
    column = drift.ColumnDrift("customer_type", "cat", "Jensen-Shannon distance", 0.1, 0.2, True)
    dataset = drift.DatasetDrift("requests", 1000, 200, share, 1, True, [column], "requests.html")
    day = dt.date(2026, 12, 20)
    return drift.DriftSummary(
        day - dt.timedelta(days=6), day, "logs", day, day, [dataset], drift.DriftConfig(), ""
    )


def test_pushed_drift_share_shows_up_in_prometheus() -> None:
    assert PUSHGATEWAY is not None
    # An unusual value, so an older push can't pass the test.
    share = round(time.time() % 1000 / 1000, 3)
    drift.push_metrics(_summary(share), PUSHGATEWAY, JOB)
    expression = f'shelfsense_drift_share{{job="{JOB}", dataset="requests"}} == {share}'
    deadline = time.monotonic() + WAIT_SECONDS
    while not (result := _query(expression)) and time.monotonic() < deadline:
        time.sleep(2)
    assert result, f"Prometheus never showed {expression} (Status > Target health: pushgateway)"
