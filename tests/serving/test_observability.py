"""Prometheus metrics (`GET /metrics`), the request id and the JSON log lines."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import logging.config
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import fakeredis
import pytest
import yaml
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from shelfsense.serving import feature_store as fs
from shelfsense.serving.app import create_app, load_into
from shelfsense.serving.catalogue import Catalogue
from shelfsense.serving.logs import JsonFormatter, request_id
from shelfsense.serving.metrics import FALLBACK_REASONS, STAGES
from shelfsense.serving.models import LoadedModels, RecommendSettings
from shelfsense.serving.observe import REQUEST_ID_HEADER
from shelfsense.serving.pipeline import Recommender
from shelfsense.serving.state import ModelStatus, ServingState

from .conftest import API_HEADERS

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTEXT = {"ts": "2026-12-11T09:30:00Z", "channel": "web"}
SETTINGS = RecommendSettings(n_candidates=10, timeout_ms=5000, redis_timeout_ms=1000)


@pytest.fixture
def server(redis_server: fakeredis.FakeServer) -> fakeredis.FakeServer:
    """A Redis of this test's own (copied from the shared one): a served list writes to
    Redis, and the shared one must stay as other test files expect it."""
    own = fakeredis.FakeServer()
    source, target = fakeredis.FakeRedis(server=redis_server), fakeredis.FakeRedis(server=own)
    for key in source.scan_iter():
        target.set(key, source.get(key))  # type: ignore[arg-type]
    return own


@pytest.fixture
def state(
    server: fakeredis.FakeServer,
    models: LoadedModels,
    store: fs.StoreData,
    catalogue: Catalogue,
    recommender: Recommender,
) -> ServingState:
    """An API that finished starting."""
    return ServingState(
        model_status=ModelStatus.LOADED,
        models=models,
        settings=SETTINGS,
        redis=fakeredis.FakeAsyncRedis(server=server),
        store=store,
        catalogue=catalogue,
        recommender=recommender,
    )


def _client(state: ServingState) -> TestClient:
    # No `with`: the startup code doesn't run, so the state is used exactly as given.
    return TestClient(create_app(state), headers=API_HEADERS)


def _samples(client: TestClient) -> dict[tuple[str, tuple[tuple[str, str], ...]], float]:
    """Every sample of ``/metrics``: (name, sorted labels) -> value."""
    response = client.get("/metrics")
    assert response.status_code == 200
    out = {}
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            out[(sample.name, tuple(sorted(sample.labels.items())))] = sample.value
    return out


def _buyer(server: fakeredis.FakeServer) -> str:
    key = next(fakeredis.FakeRedis(server=server).scan_iter(f"{fs.USER_PREFIX}*"))
    return str(key.decode().removeprefix(fs.USER_PREFIX))


@pytest.fixture
def json_log() -> Iterator[io.StringIO]:
    """Everything the API logs while the test runs, as JSON lines."""
    out = io.StringIO()
    handler = logging.StreamHandler(out)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger("shelfsense")
    old_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    yield out
    root.removeHandler(handler)
    root.setLevel(old_level)


def _lines(out: io.StringIO) -> list[dict[str, Any]]:
    return [json.loads(line) for line in out.getvalue().splitlines()]


# ------------------------------------------------------------------ /metrics


def test_metrics_need_no_key_and_use_the_prometheus_format() -> None:
    client = TestClient(create_app())  # no X-API-Key
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain; version=")
    names = {family.name for family in text_string_to_metric_families(response.text)}
    assert {
        "shelfsense_http_requests",
        "shelfsense_http_request_duration_seconds",
        "shelfsense_recommend_stage_duration_seconds",
        "shelfsense_recommend_fallbacks",
        "shelfsense_recommend_items_shown",
        "shelfsense_model_version",
    } <= names


def test_every_stage_and_fallback_reason_starts_at_zero() -> None:
    samples = _samples(TestClient(create_app()))
    for reason in FALLBACK_REASONS:
        assert samples[("shelfsense_recommend_fallbacks_total", (("reason", reason),))] == 0
    for stage in STAGES:
        key = ("shelfsense_recommend_stage_duration_seconds_count", (("stage", stage),))
        assert samples[key] == 0


def test_requests_are_counted_by_route_pattern_and_status() -> None:
    client = TestClient(create_app())
    client.get("/health")
    client.post("/v1/recommend", json={})  # no key: 401
    client.get("/v1/products/0108775015")  # no key: 401, counted under its pattern
    client.get("/no/such/page")  # 404: no route matched
    samples = _samples(client)

    def count(method: str, route: str, status: int) -> float:
        labels = (("method", method), ("route", route), ("status", str(status)))
        return samples.get(("shelfsense_http_requests_total", labels), 0.0)

    assert count("GET", "/health", 200) == 1
    assert count("POST", "/v1/recommend", 401) == 1
    assert count("GET", "/v1/products/{id}", 401) == 1
    assert count("GET", "unmatched", 404) == 1
    # Never the real product id: one series per route, not per product.
    assert not any("0108775015" in str(labels) for _, labels in samples)
    hist = ("shelfsense_http_request_duration_seconds_count",
            (("method", "GET"), ("route", "/health")))  # fmt: skip
    assert samples[hist] == 1


def test_a_too_large_body_is_counted_too() -> None:
    client = TestClient(create_app(), headers=API_HEADERS)
    response = client.post("/v1/events", content=b"x" * 70_000,
                           headers={"Content-Type": "application/json"})  # fmt: skip
    assert response.status_code == 413
    samples = _samples(client)
    # Refused before routing, so no route pattern is known.
    labels = (("method", "POST"), ("route", "unmatched"), ("status", "413"))
    assert samples[("shelfsense_http_requests_total", labels)] == 1


def test_a_normal_recommendation_times_every_stage(
    state: ServingState, server: fakeredis.FakeServer
) -> None:
    client = _client(state)
    response = client.post(
        "/v1/recommend", json={"customer_id": _buyer(server), "k": 5, "context": CONTEXT}
    )
    assert response.status_code == 200
    samples = _samples(client)
    for stage in STAGES:
        key = ("shelfsense_recommend_stage_duration_seconds_count", (("stage", stage),))
        assert samples[key] == 1, stage
        total = ("shelfsense_recommend_stage_duration_seconds_sum", (("stage", stage),))
        assert samples[total] >= 0
    assert all(
        value == 0
        for (name, _), value in samples.items()
        if name == "shelfsense_recommend_fallbacks_total"
    )


def test_a_fallback_is_counted_and_not_timed_as_stages(state: ServingState) -> None:
    state.model_status, state.recommender = ModelStatus.FAILED, None
    client = _client(state)
    assert client.post("/v1/recommend", json={"k": 5, "context": CONTEXT}).status_code == 200
    samples = _samples(client)
    key = ("shelfsense_recommend_fallbacks_total", (("reason", "models_unavailable"),))
    assert samples[key] == 1
    assert state.fallbacks["models_unavailable"] == 1  # the old counter still works
    for stage in STAGES:
        count = ("shelfsense_recommend_stage_duration_seconds_count", (("stage", stage),))
        assert samples[count] == 0


def test_loaded_model_versions_are_reported(models: LoadedModels) -> None:
    state = ServingState()
    asyncio.run(load_into(state, lambda: models))
    samples = _samples(TestClient(create_app(state)))
    reported = {
        dict(labels)["model"]: dict(labels)["version"]
        for (name, labels), value in samples.items()
        if name == "shelfsense_model_version" and value == 1
    }
    assert reported == models.versions


def test_no_model_version_while_loading_fails() -> None:
    state = ServingState()

    def broken() -> LoadedModels:
        raise RuntimeError("no registry")

    asyncio.run(load_into(state, broken))
    samples = _samples(TestClient(create_app(state)))
    assert not [name for name, _ in samples if name == "shelfsense_model_version"]


# ------------------------------------------------------------------ request id + logs


def test_every_answer_has_a_new_request_id() -> None:
    client = TestClient(create_app())
    first = client.get("/health").headers[REQUEST_ID_HEADER]
    second = client.get("/health").headers[REQUEST_ID_HEADER]
    assert uuid.UUID(first) and uuid.UUID(second) and first != second


def test_an_id_sent_by_the_caller_is_not_used() -> None:
    client = TestClient(create_app())
    sent = str(uuid.uuid4())
    response = client.get("/health", headers={REQUEST_ID_HEADER: sent})
    assert response.headers[REQUEST_ID_HEADER] != sent


def test_the_recommend_id_matches_the_header_and_the_log_lines(
    state: ServingState, json_log: io.StringIO
) -> None:
    state.model_status, state.recommender = ModelStatus.FAILED, None  # logs a warning
    response = _client(state).post("/v1/recommend", json={"k": 3, "context": CONTEXT})
    body_id = response.json()["request_id"]
    assert response.headers[REQUEST_ID_HEADER] == body_id

    lines = _lines(json_log)
    warning = next(line for line in lines if line["level"] == "WARNING")
    assert warning["message"] == "Serving the popular list (models unavailable)."
    assert warning["logger"] == "shelfsense.serving.recommend"
    assert warning["request_id"] == body_id
    access = next(line for line in lines if line["logger"] == "shelfsense.access")
    assert access["request_id"] == body_id
    assert access["route"] == "/v1/recommend" and access["status"] == 200
    assert access["method"] == "POST" and access["duration_ms"] >= 0


def test_health_and_metrics_are_not_in_the_access_log(json_log: io.StringIO) -> None:
    client = TestClient(create_app())
    for path in ("/health", "/ready", "/metrics"):
        client.get(path)
    client.get("/no/such/page")
    access = [line for line in _lines(json_log) if line["logger"] == "shelfsense.access"]
    assert [line["path"] for line in access] == ["/no/such/page"]


def test_the_json_formatter_writes_fields_extras_and_errors() -> None:
    logger = logging.getLogger("test.json")
    formatter = JsonFormatter()
    try:
        raise ValueError("boom")
    except ValueError:
        record = logger.makeRecord(
            "test.json", logging.ERROR, __file__, 1, "Failed for %s", ("abc",),
            sys.exc_info(), extra={"customer_id": "abc", "where": Path("x")},
        )  # fmt: skip
    token = request_id.set("req-1")
    try:
        line = json.loads(formatter.format(record))
    finally:
        request_id.reset(token)
    assert line["level"] == "ERROR" and line["logger"] == "test.json"
    assert line["message"] == "Failed for abc"
    assert line["request_id"] == "req-1"
    assert line["customer_id"] == "abc" and line["where"] == "x"
    assert "ValueError: boom" in line["exception"]
    assert line["ts"].endswith("Z")
    # Outside a request there is no request_id field at all.
    outside = json.loads(formatter.format(logger.makeRecord("t", logging.INFO, "", 1, "hi", (),
                                                            None)))  # fmt: skip
    assert "request_id" not in outside and "exception" not in outside


# ------------------------------------------------------------------ config files


def test_the_logging_config_uses_the_json_formatter() -> None:
    config = yaml.safe_load((REPO_ROOT / "configs" / "logging.yaml").read_text(encoding="utf-8"))
    logging.config.dictConfig(config)
    try:
        handler = logging.getLogger().handlers[0]
        assert isinstance(handler.formatter, JsonFormatter)
        assert logging.getLogger("uvicorn.access").propagate is False
    finally:
        logging.config.dictConfig({"version": 1, "disable_existing_loggers": False})
        logging.getLogger().handlers.clear()


def test_prometheus_in_compose_scrapes_the_api() -> None:
    compose = yaml.safe_load(
        (REPO_ROOT / "docker" / "docker-compose.yml").read_text(encoding="utf-8")
    )
    service = compose["services"]["prometheus"]
    assert "./prometheus/prometheus.yml:/etc/prometheus/prometheus.yml:ro" in service["volumes"]
    assert "host.docker.internal:host-gateway" in service["extra_hosts"]
    config = yaml.safe_load(
        (REPO_ROOT / "docker" / "prometheus" / "prometheus.yml").read_text(encoding="utf-8")
    )
    jobs = {job["job_name"]: job for job in config["scrape_configs"]}
    # The API on this computer (`make serve`) and the API in Docker (`make api-up`).
    targets = {"shelfsense-api": "host.docker.internal:8000", "shelfsense-api-docker": "api:8000"}
    assert set(jobs) == {*targets, "pushgateway"}
    for name, target in targets.items():
        assert jobs[name]["metrics_path"] == "/metrics"
        assert jobs[name]["static_configs"][0]["targets"] == [target]
    # The drift report's numbers, with the job name the report gave them.
    assert jobs["pushgateway"]["static_configs"][0]["targets"] == ["pushgateway:9091"]
    assert jobs["pushgateway"]["honor_labels"] is True
    assert compose["services"]["pushgateway"]["image"].startswith("prom/pushgateway:")
    assert "pushgateway" in service["depends_on"]


def test_the_api_service_in_compose() -> None:
    compose = yaml.safe_load(
        (REPO_ROOT / "docker" / "docker-compose.yml").read_text(encoding="utf-8")
    )
    api = compose["services"]["api"]
    assert api["build"] == {"context": "..", "dockerfile": "docker/Dockerfile.api"}
    assert (REPO_ROOT / "docker" / "Dockerfile.api").is_file()
    env = api["environment"]
    # It reaches the other services by their compose names, not localhost.
    assert env["MLFLOW_TRACKING_URI"] == "http://mlflow:5000"
    assert env["SHELFSENSE_REDIS_URL"] == "redis://redis:6379/0"
    assert "@mysql:3306/" in env["SHELFSENSE_DATABASE_URL"]
    assert set(api["depends_on"]) == {"mlflow", "mysql", "redis"}
    assert api["ports"] == ["127.0.0.1:${API_PORT:-8000}:8000"]


def test_shown_items_are_counted_by_exploration(
    state: ServingState, server: fakeredis.FakeServer
) -> None:
    client = _client(state)
    response = client.post(
        "/v1/recommend", json={"customer_id": _buyer(server), "k": 5, "context": CONTEXT}
    )
    explored = sum(item["is_exploration"] for item in response.json()["items"])
    samples = _samples(client)
    name = "shelfsense_recommend_items_shown_total"
    assert samples[(name, (("exploration", "true"),))] == explored
    assert samples[(name, (("exploration", "false"),))] == 5 - explored


def test_a_fallback_list_counts_as_shown_without_exploration(state: ServingState) -> None:
    state.model_status, state.recommender = ModelStatus.FAILED, None
    client = _client(state)
    assert client.post("/v1/recommend", json={"k": 4, "context": CONTEXT}).status_code == 200
    samples = _samples(client)
    name = "shelfsense_recommend_items_shown_total"
    assert samples[(name, (("exploration", "true"),))] == 0
    assert samples[(name, (("exploration", "false"),))] == 4
