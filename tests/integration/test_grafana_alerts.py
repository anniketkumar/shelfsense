"""Grafana (from docker/docker-compose.yml) loaded the alert rules, their queries run,
and the drift rule really fires on made-up numbers from the alert drill.

Skipped unless SHELFSENSE_GRAFANA_URL and SHELFSENSE_PUSHGATEWAY_URL are set. Start
Grafana first::

    make grafana-up
    SHELFSENSE_GRAFANA_URL=http://localhost:3001 \\
    SHELFSENSE_PUSHGATEWAY_URL=http://localhost:9091 uv run pytest tests/integration

CI does this in the ``api-stack`` job. The full drill (all 4 rules, about 7 minutes because
three rules wait 5 minutes) is ``make alert-drill``; here only the drift rule, which fires
at its next check (Grafana checks every minute).
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from typing import Any

import pytest
from prometheus_client import delete_from_gateway

from shelfsense.monitoring.alert_drill import (
    DRILL_JOB,
    RULE_UIDS,
    DrillTraffic,
    drill_alert_states,
    loaded_rule_uids,
)

GRAFANA = os.environ.get("SHELFSENSE_GRAFANA_URL")
PUSHGATEWAY = os.environ.get("SHELFSENSE_PUSHGATEWAY_URL")

pytestmark = pytest.mark.skipif(
    not (GRAFANA and PUSHGATEWAY),
    reason="SHELFSENSE_GRAFANA_URL and SHELFSENSE_PUSHGATEWAY_URL not set",
)


def _get(path: str) -> Any:
    with urllib.request.urlopen(f"{GRAFANA}{path}", timeout=10) as response:
        return json.load(response)


def test_grafana_loaded_every_rule() -> None:
    assert GRAFANA
    assert loaded_rule_uids(GRAFANA) >= set(RULE_UIDS)


def test_every_rule_runs_without_an_error() -> None:
    # Wait for the first check after Grafana started (every minute).
    deadline = time.monotonic() + 90
    while True:
        rules = [
            rule
            for group in _get("/api/prometheus/grafana/api/v1/rules")["data"]["groups"]
            for rule in group["rules"]
            if rule.get("uid") in RULE_UIDS
        ]
        if all(not rule["lastEvaluation"].startswith("0001") for rule in rules):
            break
        assert time.monotonic() < deadline, "Grafana has not checked the rules yet"
        time.sleep(5)
    for rule in rules:
        assert rule["health"] == "ok", (rule["uid"], rule.get("lastError"))


def test_drift_rule_fires_on_purpose() -> None:
    assert GRAFANA and PUSHGATEWAY
    traffic = DrillTraffic()
    traffic.step()
    try:
        traffic.push(PUSHGATEWAY)
        # Prometheus scrapes every 15 s, Grafana checks every 60 s.
        deadline = time.monotonic() + 150
        while drill_alert_states(GRAFANA)["shelfsense-drift"] != "firing":
            assert time.monotonic() < deadline, "the drift alert did not fire"
            time.sleep(5)
    finally:
        delete_from_gateway(PUSHGATEWAY, job=DRILL_JOB)
