"""The admin routes with a stand-in database: the key check, the KPI numbers and how
they are kept and refreshed, experiments and model versions.

The SQL itself is tested on a real MySQL in ``tests/db/test_admin_mysql.py``.
"""

from __future__ import annotations

import datetime as dt
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from shelfsense.serving import admin as admin_routes
from shelfsense.serving.admin import KpiCache
from shelfsense.serving.admin_db import BucketCounts, PolicyCounts, WindowCounts
from shelfsense.serving.app import Services, create_app
from shelfsense.serving.latency import LatencyLog
from shelfsense.serving.models import AdminSettings, LoadedModels, RegistryEntry, ServingConfig
from shelfsense.serving.schemas import (
    Estimate,
    ExperimentArm,
    ExperimentResults,
    OpeEstimate,
)
from shelfsense.serving.state import ModelStatus, ServingState

SPEC_PATH = Path(__file__).resolve().parents[2] / "docs" / "openapi.yaml"
KEY = "test-admin-key"
HEADERS = {"X-Admin-Key": KEY}
SLOT_1 = dt.datetime(2026, 12, 18, 0, 0, tzinfo=dt.UTC)
SLOT_2 = dt.datetime(2026, 12, 18, 6, 0, tzinfo=dt.UTC)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class FakeAdminDB:
    """Answers like AdminDB, from fixed numbers, and counts how often it was asked."""

    def __init__(self, counts: WindowCounts | None = None) -> None:
        self.counts = counts or WindowCounts(
            policies=[
                PolicyCounts("fallback:popular", impressions=0, clicks=0, explorations=0),
                PolicyCounts("linucb:v1", impressions=200, clicks=10, explorations=30),
            ],
            products_shown=50,
            catalogue_size=200,
            series=[
                BucketCounts(SLOT_1, "linucb:v1", impressions=120, clicks=6),
                BucketCounts(SLOT_2, "linucb:v1", impressions=80, clicks=4),
            ],
        )
        self.windows: list[dt.timedelta] = []
        self.buckets: list[dt.timedelta] = []
        self.arms: list[ExperimentArm] = []
        self.fail = False
        self.gate: threading.Event | None = None  # set = let a waiting count finish

    def window_counts(
        self, since: dt.datetime, until: dt.datetime, bucket: dt.timedelta
    ) -> WindowCounts:
        if self.gate is not None:
            assert self.gate.wait(10)
        if self.fail:
            raise ConnectionError("MySQL is down")
        self.windows.append(until - since)
        self.buckets.append(bucket)
        return self.counts

    def experiments(self) -> list[ExperimentArm]:
        if self.gate is not None:
            assert self.gate.wait(10)
        if self.fail:
            raise ConnectionError("MySQL is down")
        return self.arms


@pytest.fixture
def db() -> FakeAdminDB:
    return FakeAdminDB()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def state(db: FakeAdminDB, clock: FakeClock) -> ServingState:
    return ServingState(
        admin_key=KEY,
        admin_db=db,
        admin_settings=AdminSettings(refresh_seconds=60, timeout_ms=500),
        kpi_cache=KpiCache(refresh_seconds=60, clock=clock),
        latency=LatencyLog(clock=clock),
    )


def _no_models() -> LoadedModels:
    raise RuntimeError("no models in these tests")


@pytest.fixture
def client(state: ServingState) -> Iterator[TestClient]:
    """A started API (``with``): its event loop keeps running between requests, so a
    count started by one request can finish in the background while the test goes on."""
    app = create_app(
        state,
        _no_models,
        config=ServingConfig(admin=state.admin_settings),
        services=Services(),
    )
    with TestClient(app) as started:
        yield started


def _validator(name: str) -> Draft202012Validator:
    """Checks a body against ``components.schemas.<name>`` of docs/openapi.yaml."""
    spec = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    registry: Registry[Any] = Registry().with_resource(
        "urn:spec", Resource.from_contents(spec, default_specification=DRAFT202012)
    )
    return Draft202012Validator({"$ref": f"urn:spec#/components/schemas/{name}"}, registry=registry)


# ------------------------------------------------------------------ the admin key

ROUTES = ["/v1/admin/kpis", "/v1/admin/experiments", "/v1/admin/models"]


@pytest.mark.parametrize("path", ROUTES)
@pytest.mark.parametrize("headers", [{}, {"X-Admin-Key": "wrong"}, {"X-API-Key": KEY}])
def test_a_missing_or_wrong_key_is_401(
    state: ServingState, db: FakeAdminDB, path: str, headers: dict[str, str], client: TestClient
) -> None:
    response = client.get(path, headers=headers)
    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid or missing admin key"}
    assert db.windows == []  # nothing was asked


@pytest.mark.parametrize("path", ROUTES)
def test_no_configured_key_locks_the_routes(
    state: ServingState, path: str, client: TestClient
) -> None:
    state.admin_key = None
    assert client.get(path, headers=HEADERS).status_code == 401


def test_the_key_is_checked_before_the_parameters(state: ServingState, client: TestClient) -> None:
    # Without the key, even a bad window gets 401, not 422: nothing leaks to strangers.
    assert client.get("/v1/admin/kpis?window=2h").status_code == 401
    assert client.get("/v1/admin/kpis?window=2h", headers=HEADERS).status_code == 422


def test_the_key_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(admin_routes.ADMIN_KEY_ENV, "from-env")
    state = ServingState(model_status=ModelStatus.FAILED)
    with TestClient(create_app(state, config=ServingConfig(), services=Services())) as client:
        assert state.admin_key == "from-env"
        assert (
            client.get("/v1/admin/models", headers={"X-Admin-Key": "from-env"}).status_code == 200
        )


def test_the_routes_are_documented_with_the_admin_key() -> None:
    spec = TestClient(create_app()).get("/openapi.json").json()
    assert spec["components"]["securitySchemes"]["AdminKey"] == {
        "type": "apiKey",
        "in": "header",
        "name": "X-Admin-Key",
    }
    for path in ROUTES:
        assert spec["paths"][path]["get"]["security"] == [{"AdminKey": []}]


# ------------------------------------------------------------------ KPIs


def test_kpis_add_up(state: ServingState, db: FakeAdminDB, client: TestClient) -> None:
    for ms in range(1, 101):  # 1..100 ms: the p95 is 95 ms
        state.latency.add(float(ms))
    response = client.get("/v1/admin/kpis", params={"window": "7d"}, headers=HEADERS)
    assert response.status_code == 200
    body = response.json()
    _validator("Kpis").validate(body)
    assert body["window"] == "7d"
    assert db.windows == [dt.timedelta(days=7)]
    assert body["ctr_by_policy"] == [
        {"policy": "fallback:popular", "impressions": 0, "clicks": 0, "ctr": None},
        {"policy": "linucb:v1", "impressions": 200, "clicks": 10, "ctr": 0.05},
    ]
    assert body["exploration_share"] == pytest.approx(30 / 200)
    assert body["coverage"] == pytest.approx(50 / 200)
    assert body["latency_p95_ms"] == 95.0
    assert db.buckets == [dt.timedelta(hours=6)] and body["bucket_seconds"] == 6 * 3600
    assert body["ctr_series"] == [
        {
            "start": "2026-12-18T00:00:00Z",
            "policy": "linucb:v1",
            "impressions": 120,
            "clicks": 6,
            "ctr": 0.05,
        },
        {
            "start": "2026-12-18T06:00:00Z",
            "policy": "linucb:v1",
            "impressions": 80,
            "clicks": 4,
            "ctr": 0.05,
        },
    ]
    generated = dt.datetime.fromisoformat(body["generated_at"])
    assert abs(dt.datetime.now(dt.UTC) - generated) < dt.timedelta(minutes=1)


def test_the_default_window_is_24h(
    state: ServingState, db: FakeAdminDB, client: TestClient
) -> None:
    body = client.get("/v1/admin/kpis", headers=HEADERS).json()
    assert body["window"] == "24h" and db.windows == [dt.timedelta(hours=24)]


def test_no_traffic_gives_zeros_and_no_latency(
    state: ServingState, db: FakeAdminDB, client: TestClient
) -> None:
    db.counts = WindowCounts(policies=[], products_shown=0, catalogue_size=0)
    body = client.get("/v1/admin/kpis", headers=HEADERS).json()
    _validator("Kpis").validate(body)
    assert body["ctr_by_policy"] == []
    assert body["exploration_share"] == 0 and body["coverage"] == 0
    assert body["latency_p95_ms"] is None
    assert body["ctr_series"] == []


def test_kpis_are_kept_then_refreshed_in_the_background(
    state: ServingState, db: FakeAdminDB, clock: FakeClock, client: TestClient
) -> None:
    first = client.get("/v1/admin/kpis", headers=HEADERS).json()
    clock.now += 59  # still fresh: the same answer, no new query
    assert client.get("/v1/admin/kpis", headers=HEADERS).json() == first
    assert len(db.windows) == 1
    # Each window is kept separately.
    client.get("/v1/admin/kpis", params={"window": "1h"}, headers=HEADERS)
    assert len(db.windows) == 2

    clock.now += 2  # now 61 s old
    db.counts = WindowCounts(
        policies=[PolicyCounts("linucb:v1", impressions=10, clicks=5, explorations=0)],
        products_shown=1,
        catalogue_size=10,
    )
    # The old answer comes back at once, and a new count starts.
    assert client.get("/v1/admin/kpis", headers=HEADERS).json() == first
    _eventually(lambda: len(db.windows) == 3)
    newer = _eventually_get(client, lambda b: b != first)
    assert newer["ctr_by_policy"] == [
        {"policy": "linucb:v1", "impressions": 10, "clicks": 5, "ctr": 0.5}
    ]


def test_a_slow_first_count_is_503_then_ready(
    state: ServingState, db: FakeAdminDB, client: TestClient
) -> None:
    db.gate = threading.Event()  # the count can't finish yet
    response = client.get("/v1/admin/kpis", headers=HEADERS)
    assert response.status_code == 503
    assert "still being counted" in response.json()["detail"]
    db.gate.set()  # the count that kept running finishes
    _eventually_get(client, lambda body: body["window"] == "24h")
    assert len(db.windows) == 1  # the second request did not start a second count


def test_mysql_down_is_503_until_there_is_an_answer(
    state: ServingState, db: FakeAdminDB, clock: FakeClock, client: TestClient
) -> None:
    db.fail = True
    response = client.get("/v1/admin/kpis", headers=HEADERS)
    assert response.status_code == 503
    db.fail = False
    good = client.get("/v1/admin/kpis", headers=HEADERS).json()
    # Later MySQL goes down again: the last answer keeps being sent.
    db.fail = True
    clock.now += 120
    for _ in range(3):
        response = client.get("/v1/admin/kpis", headers=HEADERS)
        assert response.status_code == 200 and response.json() == good


def test_no_database_is_503(state: ServingState, client: TestClient) -> None:
    state.admin_db = None
    for path in ("/v1/admin/kpis", "/v1/admin/experiments"):
        response = client.get(path, headers=HEADERS)
        assert response.status_code == 503, path


def test_a_kpi_answer_is_fast_once_counted(
    state: ServingState, db: FakeAdminDB, client: TestClient
) -> None:
    """Acceptance: answers in < 300 ms. Here MySQL takes 1 s per count; only the very
    first request of a window has to wait for it."""
    import time

    slow = db.window_counts

    def one_second(since: dt.datetime, until: dt.datetime, bucket: dt.timedelta) -> WindowCounts:
        time.sleep(1.0)
        return slow(since, until, bucket)

    db.window_counts = one_second  # type: ignore[method-assign]
    state.admin_settings = AdminSettings(timeout_ms=5000)
    assert client.get("/v1/admin/kpis", headers=HEADERS).status_code == 200
    for _ in range(5):
        start = time.perf_counter()
        assert client.get("/v1/admin/kpis", headers=HEADERS).status_code == 200
        assert time.perf_counter() - start < 0.3


# ------------------------------------------------------------------ experiments


def _arm(**overrides: Any) -> ExperimentArm:
    fields: dict[str, Any] = {
        "id": 1,
        "name": "linucb-vs-popular",
        "arm": "treatment",
        "policy_version": "linucb:v1",
        "started_at": dt.datetime(2026, 12, 1, tzinfo=dt.UTC),
        "ended_at": None,
        "results": None,
    }
    return ExperimentArm(**(fields | overrides))


def test_experiments_are_listed(state: ServingState, db: FakeAdminDB, client: TestClient) -> None:
    ci = {"ci_low": 0.04, "ci_high": 0.06, "confidence_level": 0.95}
    db.arms = [
        _arm(
            ended_at=dt.datetime(2026, 12, 8, tzinfo=dt.UTC),
            results=ExperimentResults(
                simulated=True,
                impressions=1200,
                ctr=Estimate(value=0.05, **ci),
                ope=[OpeEstimate(estimator="DR", value=0.051, **ci)],
            ),
        ),
        _arm(id=2, arm="control", policy_version="fallback:popular"),
    ]
    response = client.get("/v1/admin/experiments", headers=HEADERS)
    assert response.status_code == 200
    body = response.json()
    _validator("ExperimentList").validate(body)
    assert [a["arm"] for a in body["experiments"]] == ["treatment", "control"]
    assert body["experiments"][0]["results"]["ope"][0]["estimator"] == "DR"
    assert body["experiments"][1]["results"] is None


def test_no_experiments_is_an_empty_list(state: ServingState, client: TestClient) -> None:
    body = client.get("/v1/admin/experiments", headers=HEADERS).json()
    assert body == {"experiments": []}


def test_experiments_503_when_mysql_is_down_or_slow(
    state: ServingState, db: FakeAdminDB, client: TestClient
) -> None:
    db.fail = True
    assert client.get("/v1/admin/experiments", headers=HEADERS).status_code == 503
    db.fail = False
    db.gate = threading.Event()
    state.admin_settings = AdminSettings(timeout_ms=50)
    assert client.get("/v1/admin/experiments", headers=HEADERS).status_code == 503
    db.gate.set()


# ------------------------------------------------------------------ models


def test_models_lists_what_was_loaded(state: ServingState, client: TestClient) -> None:
    when = dt.datetime(2026, 12, 13, 8, 0, tzinfo=dt.UTC)
    state.model_status = ModelStatus.LOADED
    state.models = cast(
        LoadedModels,
        _Loaded(
            registry=(
                RegistryEntry("retriever", "1", "staging", when),
                RegistryEntry("ranker", "2", "staging", when),
                RegistryEntry("bandit-policy", "1", "staging", when),
            )
        ),
    )
    response = client.get("/v1/admin/models", headers=HEADERS)
    assert response.status_code == 200
    body = response.json()
    _validator("ModelList").validate(body)
    assert [(m["name"], m["version"], m["alias"]) for m in body["models"]] == [
        ("retriever", "1", "staging"),
        ("ranker", "2", "staging"),
        ("bandit-policy", "1", "staging"),
    ]
    assert dt.datetime.fromisoformat(body["models"][0]["promoted_at"]) == when


@pytest.mark.parametrize("status", [ModelStatus.LOADING, ModelStatus.FAILED])
def test_models_is_empty_without_loaded_models(
    state: ServingState, status: ModelStatus, client: TestClient
) -> None:
    state.model_status = status
    body = client.get("/v1/admin/models", headers=HEADERS).json()
    assert body == {"models": []}


class _Loaded:
    """Stands in for LoadedModels where only ``registry`` is read."""

    def __init__(self, registry: tuple[RegistryEntry, ...]) -> None:
        self.registry = registry


# ------------------------------------------------------------------ helpers


def _eventually(condition: Any, seconds: float = 10) -> None:
    import time

    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def _eventually_get(client: TestClient, ok: Any, seconds: float = 10) -> Any:
    import time

    deadline = time.monotonic() + seconds
    while True:
        response = client.get("/v1/admin/kpis", headers=HEADERS)
        if response.status_code == 200 and ok(response.json()):
            return response.json()
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)
