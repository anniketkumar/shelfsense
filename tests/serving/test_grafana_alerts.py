"""The Grafana alert rules (docker/grafana/provisioning/alerting/) and the alert drill
(src/shelfsense/monitoring/alert_drill.py) that makes each rule fire once on purpose.

No Grafana needed here: tests/integration/test_grafana_alerts.py checks the running one.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from prometheus_client.parser import text_string_to_metric_families

from shelfsense.monitoring import alert_drill
from shelfsense.monitoring.alert_drill import (
    DRILL_JOB,
    RULE_UIDS,
    AlertDrillError,
    DrillTraffic,
    drill_alert_states,
    run_drill,
)

from .test_grafana_dashboard import _PROMQL_WORDS, _reported_names

REPO_ROOT = Path(__file__).resolve().parents[2]
RULES_FILE = REPO_ROOT / "docker/grafana/provisioning/alerting/shelfsense-alerts.yml"


def _rules() -> dict[str, dict[str, Any]]:
    content = yaml.safe_load(RULES_FILE.read_text(encoding="utf-8"))
    (group,) = content["groups"]
    return {rule["uid"]: rule for rule in group["rules"]}


def _query(rule: dict[str, Any]) -> str:
    (query,) = [step for step in rule["data"] if step["datasourceUid"] == "prometheus"]
    return str(query["model"]["expr"])


def _threshold(rule: dict[str, Any]) -> tuple[str, float]:
    (step,) = [d for d in rule["data"] if d["refId"] == rule["condition"]]
    assert step["model"]["type"] == "threshold"
    (condition,) = step["model"]["conditions"]
    return condition["evaluator"]["type"], condition["evaluator"]["params"][0]


# ------------------------------------------------------------------ the rules


def test_the_rules_are_the_issues_four() -> None:
    rules = _rules()
    assert tuple(rules) == RULE_UIDS
    # p95 > 100 ms for 5 min, error rate > 1%, fallback rate > 5%, drift above threshold.
    assert _threshold(rules["shelfsense-recommend-p95"]) == ("gt", 0.1)
    assert _threshold(rules["shelfsense-error-rate"]) == ("gt", 0.01)
    assert _threshold(rules["shelfsense-fallback-rate"]) == ("gt", 0.05)
    assert _threshold(rules["shelfsense-drift"]) == ("gt", 0)
    assert rules["shelfsense-recommend-p95"]["for"] == "5m"
    assert "histogram_quantile(0.95" in _query(rules["shelfsense-recommend-p95"])
    assert 'status=~"5.."' in _query(rules["shelfsense-error-rate"])
    # "drift detected" = the drift share reached configs/drift.yaml's threshold.
    assert "shelfsense_drift_detected" in _query(rules["shelfsense-drift"])


@pytest.mark.parametrize("uid", RULE_UIDS)
def test_every_rule_uses_only_metrics_that_exist(uid: str) -> None:
    expr = _query(_rules()[uid])
    # Also drop range windows like [5m].
    bare = re.sub(r'"[^"]*"|\{[^}]*\}|\[\w+\]|\b(?:by|ignoring) ?\([^)]*\)', "", expr)
    names = {n for n in re.findall(r"[a-z_]+", bare) if not n.startswith("__")}
    names -= _PROMQL_WORDS | {"max"}
    assert names, expr
    assert names <= _reported_names(), f"{names - _reported_names()} not reported: {expr}"


@pytest.mark.parametrize("uid", RULE_UIDS)
def test_every_rule_alerts_per_job_and_stays_quiet_without_traffic(uid: str) -> None:
    rule = _rules()[uid]
    # One alert per API (make serve vs make api-up), and drill alerts keep their own job.
    assert "by (job" in _query(rule)
    assert rule["noDataState"] == "OK"
    assert rule["execErrState"] == "Error"
    assert rule["annotations"]["summary"]


def test_grafana_in_compose_loads_the_rules() -> None:
    compose = yaml.safe_load((REPO_ROOT / "docker" / "docker-compose.yml").read_text())
    volumes = compose["services"]["grafana"]["volumes"]
    # The whole provisioning folder, alerting/ included.
    assert "./grafana/provisioning:/etc/grafana/provisioning:ro" in volumes


# ------------------------------------------------------------------ the drill


def _samples(traffic: DrillTraffic) -> dict[tuple[str, frozenset[tuple[str, str]]], float]:
    from prometheus_client import generate_latest

    text = generate_latest(traffic.metrics.registry).decode()
    return {
        (s.name, frozenset(s.labels.items())): s.value
        for family in text_string_to_metric_families(text)
        for s in family.samples
    }


def test_drill_numbers_break_every_rule() -> None:
    traffic = DrillTraffic()
    traffic.step()
    traffic.step()
    samples = _samples(traffic)

    def total(name: str, **labels: str) -> float:
        want = set(labels.items())
        return sum(v for (n, lab), v in samples.items() if n == name and want <= lab)

    requests = total("shelfsense_http_requests_total")
    errors = total("shelfsense_http_requests_total", status="500")
    ok = total("shelfsense_http_requests_total", route="/v1/recommend", status="200")
    assert errors / requests > 0.01
    assert total("shelfsense_recommend_fallbacks_total") / ok > 0.05
    # No request finished within 100 ms, so the p95 is over it.
    assert total("shelfsense_http_request_duration_seconds_bucket", le="0.1") == 0
    assert total("shelfsense_http_request_duration_seconds_count") == 200
    assert total("shelfsense_drift_detected") == 1
    assert traffic.pushes == 2


def _rule_list(alerts_by_uid: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    rules = [{"uid": uid, "alerts": alerts_by_uid.get(uid, [])} for uid in RULE_UIDS]
    return {"data": {"groups": [{"rules": rules}]}}


def test_drill_states_only_count_drill_alerts(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = _rule_list(
        {
            "shelfsense-recommend-p95": [{"labels": {"job": DRILL_JOB}, "state": "Alerting"}],
            "shelfsense-error-rate": [{"labels": {"job": DRILL_JOB}, "state": "Pending"}],
            # A real alert on the real API is not the drill's.
            "shelfsense-drift": [{"labels": {"job": "shelfsense-drift"}, "state": "Alerting"}],
        }
    )
    monkeypatch.setattr(alert_drill, "_get_json", lambda url: answer)
    assert drill_alert_states("http://grafana") == {
        "shelfsense-recommend-p95": "firing",
        "shelfsense-error-rate": "pending",
        "shelfsense-fallback-rate": "normal",
        "shelfsense-drift": "normal",
    }


class _FakeStack:
    """Stands in for the Pushgateway and Grafana: rule i fires after i + 1 pushes."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, fire: bool = True) -> None:
        self.pushes = 0
        self.deleted: list[str] = []
        self.fire = fire
        self.now = 0.0
        monkeypatch.setattr(DrillTraffic, "push", lambda traffic, url: self._push())
        monkeypatch.setattr(alert_drill, "_get_json", lambda url: self._rules())
        monkeypatch.setattr(
            alert_drill, "delete_from_gateway", lambda url, job: self.deleted.append(job)
        )

    def _push(self) -> None:
        self.pushes += 1

    def _rules(self) -> dict[str, Any]:
        firing = {
            uid: [{"labels": {"job": DRILL_JOB}, "state": "Alerting"}]
            for i, uid in enumerate(RULE_UIDS)
            if self.fire and self.pushes > i
        }
        return _rule_list(firing)

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_drill_waits_until_every_rule_fired_then_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stack = _FakeStack(monkeypatch)
    fired = run_drill("http://pg", "http://grafana", sleep=stack.sleep, clock=lambda: stack.now)
    assert fired == {uid: 15.0 * i for i, uid in enumerate(RULE_UIDS)}
    assert stack.pushes == 4
    assert stack.deleted == [DRILL_JOB]


def test_drill_gives_up_and_still_cleans_up(monkeypatch: pytest.MonkeyPatch) -> None:
    stack = _FakeStack(monkeypatch, fire=False)
    with pytest.raises(AlertDrillError, match="did not fire"):
        run_drill(
            "http://pg", "http://grafana", timeout_s=60, sleep=stack.sleep, clock=lambda: stack.now
        )
    assert stack.deleted == [DRILL_JOB]


def test_drill_stops_at_once_if_grafana_lacks_a_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = {"data": {"groups": [{"rules": [{"uid": "shelfsense-drift"}]}]}}
    monkeypatch.setattr(alert_drill, "_get_json", lambda url: answer)
    with pytest.raises(AlertDrillError, match="not loaded"):
        run_drill("http://pg", "http://grafana")
