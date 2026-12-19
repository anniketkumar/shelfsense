"""Alert drill: make every Grafana alert rule fire once, on purpose, to prove it works.

The rules live in ``docker/grafana/provisioning/alerting/shelfsense-alerts.yml``. A rule
that never fired might be wrong in a way nobody notices (a typo in a metric name gives
"no data", which looks just like "all fine"). The drill feeds Prometheus made-up numbers
that break every rule, waits until Grafana shows each rule as Firing, then removes the
numbers again::

    make grafana-up
    make alert-drill          (about 7 minutes: the slowest rules wait 5 minutes)

How the made-up numbers get in: the drill pushes them to the Pushgateway (the same mailbox
the drift report uses) under its own job name, ``shelfsense-alert-drill``. Prometheus
scrapes them like the real API's numbers, with the same metric names, so the rules can't
tell the difference. Each alert carries ``job="shelfsense-alert-drill"``, so nobody mistakes
a drill for the real thing. Every 15 s the drill pretends 100 more requests came in:

- every request takes 0.3 s                     -> p95 over 100 ms
- 10 of the 100 answers are 500 errors          -> error rate 10% (limit 1%)
- 20 of the 90 good answers were fallbacks      -> fallback rate 22% (limit 5%)
- and the drift report says "drift detected"    -> drift alert
"""

from __future__ import annotations

import json
import logging
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Final

from prometheus_client import Gauge, delete_from_gateway, push_to_gateway

from shelfsense.serving.metrics import Metrics

logger = logging.getLogger(__name__)

#: The job name on every made-up number (and so on every drill alert).
DRILL_JOB: Final = "shelfsense-alert-drill"

#: The rule uids in docker/grafana/provisioning/alerting/shelfsense-alerts.yml.
RULE_UIDS: Final = (
    "shelfsense-recommend-p95",
    "shelfsense-error-rate",
    "shelfsense-fallback-rate",
    "shelfsense-drift",
)

#: Made-up requests per push, and how many of them fail / fall back.
REQUESTS_PER_PUSH: Final = 100
ERRORS_PER_PUSH: Final = 10
FALLBACKS_PER_PUSH: Final = 20
#: Seconds every made-up request takes (the p95 limit is 0.1 s).
REQUEST_SECONDS: Final = 0.3

_ROUTE: Final = "/v1/recommend"


class AlertDrillError(Exception):
    """The drill could not finish (a service is down, or a rule never fired)."""


@dataclass
class DrillTraffic:
    """Made-up API numbers that break every rule, growing a little at every push.

    Uses the API's own metric definitions (``Metrics``), so the names and labels match
    exactly what the rules query.
    """

    metrics: Metrics = field(default_factory=Metrics)
    pushes: int = 0

    def __post_init__(self) -> None:
        # Same name and help text as the drift report's gauge (monitoring/drift.py): the
        # Pushgateway refuses one name with two different descriptions.
        self._drift = Gauge(
            "shelfsense_drift_detected",
            "1 if the drift share reached the threshold",
            ("dataset",),
            registry=self.metrics.registry,
        )

    def step(self) -> None:
        """Pretend another ``REQUESTS_PER_PUSH`` recommend requests came in."""
        ok = REQUESTS_PER_PUSH - ERRORS_PER_PUSH
        m = self.metrics
        m.requests.labels("POST", _ROUTE, "200").inc(ok)
        m.requests.labels("POST", _ROUTE, "500").inc(ERRORS_PER_PUSH)
        m.fallbacks.labels("redis_unavailable").inc(FALLBACKS_PER_PUSH)
        for _ in range(REQUESTS_PER_PUSH):
            m.request_seconds.labels("POST", _ROUTE).observe(REQUEST_SECONDS)
        self._drift.labels("drill").set(1)
        self.pushes += 1

    def push(self, pushgateway: str) -> None:
        # PUT: replaces the drill's last push (counters only ever grow, like a real API).
        push_to_gateway(pushgateway, job=DRILL_JOB, registry=self.metrics.registry)


def _get_json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.load(response)


def drill_alert_states(grafana: str) -> dict[str, str]:
    """Each rule's state for the drill's numbers only: firing, pending or normal.

    Reads Grafana's rule list (anonymous viewers may read it) and keeps the alerts that
    carry ``job="shelfsense-alert-drill"``, so real alerts don't count.
    """
    answer = _get_json(f"{grafana}/api/prometheus/grafana/api/v1/rules")
    states = dict.fromkeys(RULE_UIDS, "normal")
    for group in answer["data"]["groups"]:
        for rule in group["rules"]:
            uid = rule.get("uid")
            if uid not in states:
                continue
            for alert in rule.get("alerts") or []:
                if alert.get("labels", {}).get("job") != DRILL_JOB:
                    continue
                state = str(alert.get("state", "")).lower()
                if state in ("alerting", "firing"):
                    states[uid] = "firing"
                elif state == "pending" and states[uid] != "firing":
                    states[uid] = "pending"
    return states


def loaded_rule_uids(grafana: str) -> set[str]:
    """The uids of every alert rule Grafana has loaded."""
    answer = _get_json(f"{grafana}/api/prometheus/grafana/api/v1/rules")
    return {str(rule.get("uid")) for group in answer["data"]["groups"] for rule in group["rules"]}


def run_drill(
    pushgateway: str,
    grafana: str,
    *,
    timeout_s: float = 600.0,
    push_every_s: float = 15.0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, float]:
    """Push made-up numbers until every rule fires; return seconds until each one fired.

    Always removes the made-up numbers at the end (also on failure or Ctrl+C), so the
    alerts go back to Normal within a few minutes.
    """
    missing = set(RULE_UIDS) - loaded_rule_uids(grafana)
    if missing:
        raise AlertDrillError(f"Grafana has not loaded these alert rules: {sorted(missing)}")

    traffic = DrillTraffic()
    fired: dict[str, float] = {}
    start = clock()
    last: dict[str, str] = {}
    try:
        while True:
            traffic.step()
            traffic.push(pushgateway)
            states = drill_alert_states(grafana)
            elapsed = clock() - start
            for uid, state in states.items():
                if state == "firing" and uid not in fired:
                    fired[uid] = elapsed
                if state != last.get(uid):
                    logger.info("%5.0f s  %-26s %s", elapsed, uid, state)
            last = states
            if len(fired) == len(RULE_UIDS):
                return fired
            if elapsed > timeout_s:
                waiting = sorted(set(RULE_UIDS) - set(fired))
                raise AlertDrillError(
                    f"These rules did not fire within {timeout_s:.0f} s: {waiting}"
                )
            sleep(push_every_s)
    finally:
        try:
            delete_from_gateway(pushgateway, job=DRILL_JOB)
            logger.info("Made-up numbers removed; the drill alerts go back to Normal soon.")
        except OSError as error:
            logger.error(
                "Could not remove the made-up numbers (%s). Delete the job %s at %s by hand.",
                error,
                DRILL_JOB,
                pushgateway,
            )
