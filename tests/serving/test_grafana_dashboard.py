"""The Grafana dashboard (docker/grafana/): it loads in compose and only uses metric
names the API really reports, so a renamed metric can't leave an empty chart."""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from prometheus_client.parser import text_string_to_metric_families

from shelfsense.monitoring.drift import (
    ColumnDrift,
    DatasetDrift,
    DriftConfig,
    DriftSummary,
    drift_registry,
)
from shelfsense.serving.metrics import Metrics

REPO_ROOT = Path(__file__).resolve().parents[2]
GRAFANA = REPO_ROOT / "docker" / "grafana"
DASHBOARD = GRAFANA / "dashboards" / "shelfsense-api.json"

# PromQL words that look like names but are functions or keywords.
_PROMQL_WORDS = {
    "sum", "rate", "histogram_quantile", "group_left",
}  # fmt: skip


def _dashboard() -> dict[str, Any]:
    return dict(json.loads(DASHBOARD.read_text(encoding="utf-8")))


def _yaml(path: Path) -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")))


def _queries() -> list[str]:
    return [target["expr"] for panel in _dashboard()["panels"] for target in panel["targets"]]


def _drift_summary() -> DriftSummary:
    column = ColumnDrift("customer_type", "cat", "Jensen-Shannon distance", 0.1, 0.3, True)
    dataset = DatasetDrift("requests", 1000, 200, 1.0, 1, True, [column], "requests.html")
    day = dt.date(2026, 12, 20)
    return DriftSummary(day, day, "logs", day, day, [dataset], DriftConfig(), "")


def _reported_names() -> set[str]:
    """Every series name the API's /metrics has (with _total, _bucket, ... endings), and
    every name the drift report pushes."""
    from prometheus_client import generate_latest

    metrics = Metrics()
    # A labelled metric has no series until something is counted with its labels.
    metrics.observe_request("GET", "/health", 200, 0.001)
    text = metrics.render().decode() + generate_latest(drift_registry(_drift_summary())).decode()
    return {
        sample.name for family in text_string_to_metric_families(text) for sample in family.samples
    }


def test_every_query_uses_only_metrics_the_api_reports() -> None:
    reported = _reported_names()
    for expr in _queries():
        # Label values ("..."), label names inside {...} and in by (...) / ignoring (...)
        # are not metric names.
        bare = re.sub(r'"[^"]*"|\{[^}]*\}|\b(?:by|ignoring) ?\([^)]*\)', "", expr)
        names = set(re.findall(r"[a-z_]+", bare))
        names -= _PROMQL_WORDS
        names = {name for name in names if not name.startswith("__")}
        assert names, expr
        assert names <= reported, f"{names - reported} not reported by the API: {expr}"


def test_the_dashboard_shows_what_on_call_needs() -> None:
    """The issue's list: latency per stage, RPS, error rate, fallback rate, exploration
    share."""
    queries = "\n".join(_queries())
    assert "shelfsense_recommend_stage_duration_seconds_bucket" in queries
    assert "by (le, stage)" in queries
    assert 'status=~"5.."' in queries
    assert "shelfsense_recommend_fallbacks_total" in queries
    assert 'exploration="true"' in queries
    titles = {panel["title"] for panel in _dashboard()["panels"]}
    assert {
        "Requests per second",
        "Error rate (5xx)",
        "Fallback rate",
        "Exploration share",
        "Latency per stage (p95)",
        "Drift share (last weekly report)",
    } <= titles


def test_panels_use_the_provisioned_prometheus_and_the_job_choice() -> None:
    source = _yaml(GRAFANA / "provisioning" / "datasources" / "prometheus.yml")
    (prometheus,) = source["datasources"]
    assert prometheus["url"] == "http://prometheus:9090"
    dashboard = _dashboard()
    assert dashboard["uid"] == "shelfsense-api"
    (job,) = dashboard["templating"]["list"]
    assert job["name"] == "job"
    for panel in dashboard["panels"]:
        assert panel["datasource"]["uid"] == prometheus["uid"], panel["title"]
        for target in panel["targets"]:
            # Pick one API (make serve or make api-up): never both added together. The
            # drift numbers come from the weekly job, not from an API.
            expected = (
                'job="shelfsense-drift"' if "drift" in panel["title"].lower() else 'job="$job"'
            )
            assert expected in target["expr"], panel["title"]


def test_panels_do_not_overlap() -> None:
    taken: set[tuple[int, int]] = set()
    for panel in _dashboard()["panels"]:
        grid = panel["gridPos"]
        assert grid["x"] + grid["w"] <= 24, panel["title"]
        cells = {
            (x, y)
            for x in range(grid["x"], grid["x"] + grid["w"])
            for y in range(grid["y"], grid["y"] + grid["h"])
        }
        assert not cells & taken, panel["title"]
        taken |= cells


def test_grafana_in_compose_loads_the_dashboard() -> None:
    compose = _yaml(REPO_ROOT / "docker" / "docker-compose.yml")
    grafana = compose["services"]["grafana"]
    assert "./grafana/provisioning:/etc/grafana/provisioning:ro" in grafana["volumes"]
    assert "./grafana/dashboards:/var/lib/grafana/dashboards:ro" in grafana["volumes"]
    assert grafana["depends_on"] == {"prometheus": {"condition": "service_healthy"}}
    # Only this computer can open it; 3000 is left for the web app.
    assert grafana["ports"] == ["127.0.0.1:${GRAFANA_PORT:-3001}:3000"]
    providers = _yaml(GRAFANA / "provisioning" / "dashboards" / "shelfsense.yml")["providers"]
    assert [provider["options"]["path"] for provider in providers] == [
        "/var/lib/grafana/dashboards"
    ]
    home = grafana["environment"]["GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH"]
    assert home == "/var/lib/grafana/dashboards/" + DASHBOARD.name


@pytest.mark.parametrize("path", sorted(GRAFANA.rglob("*.yml")), ids=lambda p: p.name)
def test_provisioning_files_are_valid_yaml(path: Path) -> None:
    assert _yaml(path)["apiVersion"] == 1
