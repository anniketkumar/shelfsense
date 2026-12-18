"""`GET /health` and `GET /ready`: status codes, and bodies checked against the
schemas in `docs/openapi.yaml` (a real JSON Schema check, not just our own models)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from shelfsense.serving import health
from shelfsense.serving.app import create_app
from shelfsense.serving.state import DependencyCheck, ModelStatus, ServingState

SPEC_PATH = Path(__file__).resolve().parents[2] / "docs" / "openapi.yaml"
SPEC_URI = "urn:shelfsense:openapi"


@pytest.fixture(scope="module")
def spec() -> dict[str, Any]:
    with SPEC_PATH.open(encoding="utf-8") as f:
        loaded: dict[str, Any] = yaml.safe_load(f)
    return loaded


def _assert_matches_contract(spec: dict[str, Any], path: str, code: int, body: Any) -> None:
    """The status code is documented for this route, and the body fits its schema."""
    responses = spec["paths"][path]["get"]["responses"]
    assert str(code) in responses, f"{path} returned {code}, which the file does not list"
    schema_ref = responses[str(code)]["content"]["application/json"]["schema"]["$ref"]
    registry: Registry[Any] = Registry().with_resource(
        SPEC_URI, Resource.from_contents(spec, default_specification=DRAFT202012)
    )
    validator = Draft202012Validator({"$ref": SPEC_URI + schema_ref}, registry=registry)
    validator.validate(body)  # raises with the exact problem if the body breaks the schema


def _client(state: ServingState) -> TestClient:
    return TestClient(create_app(state))


async def _up() -> bool:
    return True


async def _down() -> bool:
    return False


async def _broken() -> bool:
    raise ConnectionError("no route to host")


async def _slow() -> bool:
    await asyncio.sleep(5)
    return True


# ------------------------------------------------------------------ /health
def test_health_is_ok_even_while_models_load(spec: dict[str, Any]) -> None:
    response = _client(ServingState(model_status=ModelStatus.LOADING)).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    _assert_matches_contract(spec, "/health", response.status_code, response.json())


def test_health_and_ready_need_no_key() -> None:
    client = _client(ServingState(model_status=ModelStatus.LOADED))
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200


# ------------------------------------------------------------------ /ready
@pytest.mark.parametrize(
    ("model_status", "code", "ready", "models", "mode"),
    [
        (ModelStatus.LOADING, 503, False, False, "normal"),
        (ModelStatus.LOADED, 200, True, True, "normal"),
        (ModelStatus.FAILED, 200, True, False, "popularity_only"),
    ],
)
def test_ready_follows_model_loading(
    spec: dict[str, Any],
    model_status: ModelStatus,
    code: int,
    ready: bool,
    models: bool,
    mode: str,
) -> None:
    response = _client(ServingState(model_status=model_status)).get("/ready")
    body = response.json()
    assert response.status_code == code
    assert body["ready"] is ready
    assert body["checks"]["models"] is models
    assert body["serving_mode"] == mode
    _assert_matches_contract(spec, "/ready", response.status_code, body)


def test_a_new_app_is_not_ready() -> None:
    # Nothing loads models yet, so a freshly started API must say "not ready".
    assert TestClient(create_app()).get("/ready").status_code == 503


def test_ready_reports_databases_without_depending_on_them(spec: dict[str, Any]) -> None:
    state = ServingState(model_status=ModelStatus.LOADED, redis_check=_up, mysql_check=_down)
    response = _client(state).get("/ready")
    assert response.status_code == 200
    assert response.json()["checks"] == {"models": True, "redis": True, "mysql": False}
    _assert_matches_contract(spec, "/ready", 200, response.json())


@pytest.mark.parametrize("check", [None, _down, _broken, _slow])
def test_missing_failing_or_slow_checks_count_as_down(
    monkeypatch: pytest.MonkeyPatch, check: DependencyCheck | None
) -> None:
    monkeypatch.setattr(health, "CHECK_TIMEOUT_SECONDS", 0.05)
    state = ServingState(model_status=ModelStatus.LOADED, redis_check=check, mysql_check=check)
    response = _client(state).get("/ready")
    assert response.status_code == 200
    assert response.json()["checks"]["redis"] is False
    assert response.json()["checks"]["mysql"] is False


def test_each_app_has_its_own_state() -> None:
    first, second = create_app(), create_app()
    first.state.serving.model_status = ModelStatus.LOADED
    assert TestClient(first).get("/ready").status_code == 200
    assert TestClient(second).get("/ready").status_code == 503
