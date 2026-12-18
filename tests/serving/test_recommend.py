"""`POST /v1/recommend`: normal answers, every fallback, and startup.

Redis is fakeredis (an in-memory Redis written in Python). Its ``connected`` switch makes
it behave like a Redis that went down: every command fails with a connection error.
"""

from __future__ import annotations

import asyncio
import io
import threading
import time
from pathlib import Path
from typing import Any

import fakeredis
import pytest
import yaml
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from shelfsense.serving import feature_store as fs
from shelfsense.serving import recommend as route
from shelfsense.serving.app import Services, create_app
from shelfsense.serving.catalogue import Catalogue
from shelfsense.serving.models import LoadedModels, RecommendSettings, ServingConfig
from shelfsense.serving.pipeline import FALLBACK_POLICY, Recommender
from shelfsense.serving.state import ModelStatus, ServingState

from .conftest import API_HEADERS

SPEC_PATH = Path(__file__).resolve().parents[2] / "docs" / "openapi.yaml"
CONTEXT = {"ts": "2026-12-11T09:30:00Z", "channel": "web"}
# Generous: these tests are about the behaviour, not the speed of the test machine.
SETTINGS = RecommendSettings(n_candidates=10, timeout_ms=5000, redis_timeout_ms=1000)


def _validator(code: int) -> Draft202012Validator:
    spec = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    response = spec["paths"]["/v1/recommend"]["post"]["responses"][str(code)]
    ref = response["content"]["application/json"]["schema"]["$ref"]
    registry: Registry[Any] = Registry().with_resource(
        "urn:spec", Resource.from_contents(spec, default_specification=DRAFT202012)
    )
    return Draft202012Validator({"$ref": "urn:spec" + ref}, registry=registry)


@pytest.fixture
def server(redis_server: fakeredis.FakeServer) -> fakeredis.FakeServer:
    """A Redis of this test's own (copied from the shared one), so it can be broken."""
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
    """An API that finished starting: models, store, catalogue and recommender all there."""
    return ServingState(
        model_status=ModelStatus.LOADED,
        models=models,
        settings=SETTINGS,
        redis=fakeredis.FakeAsyncRedis(server=server),
        store=store,
        catalogue=catalogue,
        recommender=recommender,
    )


def _post(state: ServingState, **body: Any) -> Any:
    # No `with`: the startup code doesn't run, so the state is used exactly as given.
    client = TestClient(create_app(state), headers=API_HEADERS)
    return client.post("/v1/recommend", json={"context": CONTEXT, **body})


def _buyer(store: fs.StoreData, server: fakeredis.FakeServer) -> str:
    client = fakeredis.FakeRedis(server=server)
    key = next(k for k in client.scan_iter(f"{fs.USER_PREFIX}*"))
    return str(key.decode().removeprefix(fs.USER_PREFIX))


# ------------------------------------------------------------------ the normal path


def test_a_known_customer_gets_a_personal_list(
    state: ServingState, server: fakeredis.FakeServer, store: fs.StoreData
) -> None:
    response = _post(state, customer_id=_buyer(store, server), k=5)
    assert response.status_code == 200
    body = response.json()
    _validator(200).validate(body)
    assert body["policy"] == state.recommender.policy_name  # type: ignore[union-attr]
    assert body["model_versions"] == {"retriever": "1", "ranker": "1", "bandit_policy": "1"}
    assert [item["rank"] for item in body["items"]] == [1, 2, 3, 4, 5]
    for item in body["items"]:
        assert item["product"]["id"] == item["product_id"]
    assert not state.fallbacks
    assert len(state.latency) == 1  # its time is kept for the admin p95


@pytest.mark.parametrize("body", [{}, {"customer_id": "never-seen-before"}])
def test_new_visitors_get_the_cold_start_list(state: ServingState, body: dict[str, str]) -> None:
    response = _post(state, k=4, **body)
    assert response.status_code == 200
    data = response.json()
    _validator(200).validate(data)
    assert data["policy"] != FALLBACK_POLICY and len(data["items"]) == 4
    assert not state.fallbacks


@pytest.mark.parametrize(
    "body",
    [{"k": 0}, {"k": 51}, {"k": 3, "colour": "red"}, {"customer_id": "has spaces"}],
)
def test_bad_requests_are_422(state: ServingState, body: dict[str, Any]) -> None:
    assert _post(state, **body).status_code == 422


# ------------------------------------------------------------------ fallbacks


def _assert_fallback(response: Any, state: ServingState, reason: str, k: int = 5) -> None:
    assert response.status_code == 200
    body = response.json()
    _validator(200).validate(body)
    assert body["policy"] == FALLBACK_POLICY
    assert body["model_versions"] == {"retriever": None, "ranker": None, "bandit_policy": None}
    assert len(body["items"]) == k
    assert all(i["propensity"] == 1.0 and not i["is_exploration"] for i in body["items"])
    assert dict(state.fallbacks) == {reason: 1}


def test_redis_down_gives_the_popular_list(
    state: ServingState, server: fakeredis.FakeServer, store: fs.StoreData
) -> None:
    customer = _buyer(store, server)
    server.connected = False
    _assert_fallback(_post(state, customer_id=customer, k=5), state, "redis_unavailable")
    popular = store.popular["article_id"].head(5).to_list()
    assert [i["product_id"] for i in _post(state, customer_id=customer, k=5).json()["items"]] == (
        popular
    )


def test_a_new_visitor_does_not_need_redis(
    state: ServingState, server: fakeredis.FakeServer
) -> None:
    server.connected = False
    assert _post(state, k=5).json()["policy"] != FALLBACK_POLICY


def test_slow_redis_gives_the_popular_list(
    state: ServingState, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def slow(*args: Any) -> None:
        await asyncio.sleep(1)

    monkeypatch.setattr(route, "read_customer", slow)
    state.settings = RecommendSettings(n_candidates=10, timeout_ms=5000, redis_timeout_ms=20)
    _assert_fallback(_post(state, customer_id="someone", k=5), state, "redis_unavailable")


@pytest.mark.parametrize("status", [ModelStatus.LOADING, ModelStatus.FAILED])
def test_no_models_gives_the_popular_list(state: ServingState, status: ModelStatus) -> None:
    state.model_status, state.recommender = status, None
    _assert_fallback(_post(state, k=5), state, "models_unavailable")
    assert len(state.latency) == 1  # fallback answers count towards the p95 too


def test_a_slow_pipeline_gives_the_popular_list(
    state: ServingState, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert state.recommender is not None
    release = threading.Event()

    def stuck(*args: Any) -> None:
        release.wait(timeout=5)

    monkeypatch.setattr(state.recommender, "recommend", stuck)
    settings = RecommendSettings(n_candidates=10, timeout_ms=50, redis_timeout_ms=1000)
    # Inside `with`, the server's event loop stays up between requests, as in real life.
    # (Without it, the test client would wait for the stuck thread before returning.)
    app = create_app(state, config=ServingConfig(recommend=settings), services=Services())
    with TestClient(app, headers=API_HEADERS) as client:
        start = time.perf_counter()
        response = client.post("/v1/recommend", json={"context": CONTEXT, "k": 5})
        took = time.perf_counter() - start
        release.set()
    assert took < 2  # answered at the time limit, not after 5 s
    _assert_fallback(response, state, "timeout")


def test_a_broken_pipeline_gives_the_popular_list(
    state: ServingState, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert state.recommender is not None

    def broken(*args: Any) -> None:
        raise ValueError("boom")

    monkeypatch.setattr(state.recommender, "recommend", broken)
    _assert_fallback(_post(state, k=5), state, "error")


@pytest.mark.parametrize("missing", ["store", "catalogue"])
def test_503_until_there_is_something_to_show(state: ServingState, missing: str) -> None:
    setattr(state, missing, None)
    response = _post(state, k=5)
    assert response.status_code == 503
    _validator(503).validate(response.json())


# ------------------------------------------------------------------ startup


def _wait(condition: Any, seconds: float = 20) -> None:
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)


def test_startup_keeps_trying_until_redis_and_mysql_answer(
    server: fakeredis.FakeServer, models: LoadedModels, catalogue: Catalogue
) -> None:
    server.connected = False
    mysql_up = threading.Event()

    def load_catalogue() -> Catalogue:
        if not mysql_up.is_set():
            raise ConnectionError("MySQL is down")
        return catalogue

    state = ServingState()
    config = ServingConfig(recommend=RecommendSettings(n_candidates=10, retry_seconds=0.05))
    services = Services(
        redis=fakeredis.FakeAsyncRedis(server=server), load_catalogue=load_catalogue
    )
    with TestClient(
        create_app(state, lambda: models, config=config, services=services), headers=API_HEADERS
    ) as client:
        _wait(lambda: state.model_status is ModelStatus.LOADED)
        assert client.post("/v1/recommend", json={"context": CONTEXT}).status_code == 503
        assert client.get("/ready").json()["checks"]["redis"] is False
        server.connected = True
        mysql_up.set()
        _wait(lambda: state.recommender is not None)
        assert client.get("/ready").json()["checks"]["redis"] is True
        response = client.post("/v1/recommend", json={"context": CONTEXT, "k": 3})
    assert response.status_code == 200
    assert response.json()["policy"] != FALLBACK_POLICY


def test_a_store_that_does_not_fit_the_models_means_popularity_only(
    server: fakeredis.FakeServer, models: LoadedModels, catalogue: Catalogue
) -> None:
    client = fakeredis.FakeRedis(server=server)
    store = asyncio.run(fs.read_store(fakeredis.FakeAsyncRedis(server=server)))
    smaller = io.BytesIO()
    store.items.head(3).write_ipc(smaller)
    client.set(fs.ITEMS_KEY, smaller.getvalue())
    state = ServingState()
    config = ServingConfig(recommend=RecommendSettings(n_candidates=10, retry_seconds=0.05))
    services = Services(
        redis=fakeredis.FakeAsyncRedis(server=server), load_catalogue=lambda: catalogue
    )
    with TestClient(
        create_app(state, lambda: models, config=config, services=services), headers=API_HEADERS
    ) as http:
        _wait(lambda: state.model_status is ModelStatus.FAILED)
        assert http.get("/ready").json()["serving_mode"] == "popularity_only"
        response = http.post("/v1/recommend", json={"context": CONTEXT, "k": 3})
    assert state.load_error is not None and "do not fit" in state.load_error
    assert response.json()["policy"] == FALLBACK_POLICY
