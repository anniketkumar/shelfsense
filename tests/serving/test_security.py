"""The API key, the rate limits, the request size limit, input limits and CORS
(``serving/security.py``).

These tests use no models and no databases: the key and the limits are checked before
a route does any work, so routes that would answer 503 (nothing loaded) are fine for
checking "the request got past the key".
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from shelfsense.serving.app import Services, create_app
from shelfsense.serving.models import (
    ModelLoadError,
    SecuritySettings,
    ServingConfig,
    load_serving_config,
)
from shelfsense.serving.security import BAD_KEY, TOO_LARGE, TOO_MANY, RateLimits, TokenBuckets
from shelfsense.serving.state import ServingState

from .conftest import API_HEADERS, TEST_API_KEY

KEY = TEST_API_KEY  # what conftest.py puts in SHELFSENSE_API_KEY
HEADERS = API_HEADERS
ADMIN_KEY = "test-admin-key"
CONTEXT = {"ts": "2026-12-11T09:30:00Z", "channel": "web"}
REQUEST_ID = "7d9e2c1b-4a3f-4e8d-9b6a-1c2d3e4f5a6b"
EVENT = {"request_id": REQUEST_ID, "product_id": "0706016001", "type": "click"}
CONFIG = Path(__file__).resolve().parents[2] / "configs" / "serving.yaml"

# Every route that needs X-API-Key, with a body that is valid for it.
KEYED_ROUTES: list[tuple[str, str, dict[str, Any] | None]] = [
    ("POST", "/v1/recommend", {"context": CONTEXT}),
    ("POST", "/v1/events", {"events": [EVENT]}),
    ("POST", "/v1/feedback", {"request_id": REQUEST_ID, "product_id": "a1", "reward": 1}),
    ("GET", "/v1/products", None),
    ("GET", "/v1/products/0706016001", None),
    ("GET", "/v1/products/0706016001/similar", None),
    ("GET", "/v1/products/trending", None),
    ("GET", "/v1/customers/demo", None),
]


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def _state(clock: FakeClock, **limits: Any) -> ServingState:
    return ServingState(
        api_key=KEY,
        admin_key=ADMIN_KEY,
        limits=RateLimits(SecuritySettings(**limits), clock=clock),
    )


def _client(state: ServingState) -> TestClient:
    # No `with`: no startup, so the state (and its limits) are used exactly as given.
    return TestClient(create_app(state))


def _send(
    client: TestClient,
    method: str,
    path: str,
    body: dict[str, Any] | None,
    headers: dict[str, str] | None = None,
) -> Any:
    return client.request(method, path, json=body, headers=headers)


# ------------------------------------------------------------------ 401: the key


@pytest.mark.parametrize(("method", "path", "body"), KEYED_ROUTES)
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-Admin-Key": ADMIN_KEY}])
def test_a_missing_or_wrong_key_is_401(
    clock: FakeClock,
    method: str,
    path: str,
    body: dict[str, Any] | None,
    headers: dict[str, str],
) -> None:
    response = _send(_client(_state(clock)), method, path, body, headers)
    assert response.status_code == 401
    assert response.json() == {"detail": BAD_KEY}


@pytest.mark.parametrize(("method", "path", "body"), KEYED_ROUTES)
def test_the_right_key_gets_past_the_check(
    clock: FakeClock, method: str, path: str, body: dict[str, Any] | None
) -> None:
    # Nothing is loaded, so most routes answer 503 (or 202 / 404): anything but 401.
    response = _send(_client(_state(clock)), method, path, body, HEADERS)
    assert response.status_code not in (401, 429), response.text


def test_the_key_is_checked_before_the_body(clock: FakeClock) -> None:
    """A bad key with a bad body is 401, not 422: nothing is said about the body to
    someone without the key."""
    client = _client(_state(clock))
    response = client.post("/v1/recommend", json={"k": 999}, headers={"X-API-Key": "wrong"})
    assert response.status_code == 401


def test_without_a_configured_key_every_request_is_401(
    monkeypatch: pytest.MonkeyPatch, clock: FakeClock
) -> None:
    """``SHELFSENSE_API_KEY`` not set: the API stays locked, it does not open up."""
    monkeypatch.delenv("SHELFSENSE_API_KEY")
    state = ServingState(limits=RateLimits(clock=clock))
    client = _client(state)
    assert state.api_key is None
    for header in ({}, {"X-API-Key": ""}, {"X-API-Key": "None"}):
        assert client.get("/v1/customers/demo", headers=header).status_code == 401


def test_the_key_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHELFSENSE_API_KEY", "from-env")
    state = ServingState()
    client = _client(state)
    assert state.api_key == "from-env"
    assert client.get("/v1/customers/demo", headers={"X-API-Key": "from-env"}).status_code == 503
    assert client.get("/v1/customers/demo", headers=HEADERS).status_code == 401


def test_health_and_ready_need_no_key(clock: FakeClock) -> None:
    client = _client(_state(clock))
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 503  # still loading, but not 401


def test_the_admin_key_does_not_open_the_api_and_back(clock: FakeClock) -> None:
    client = _client(_state(clock))
    assert client.get("/v1/customers/demo", headers={"X-API-Key": ADMIN_KEY}).status_code == 401
    assert client.get("/v1/admin/models", headers=HEADERS).status_code == 401
    assert client.get("/v1/admin/models", headers={"X-Admin-Key": ADMIN_KEY}).status_code == 200


def test_the_routes_are_documented_with_the_api_key() -> None:
    spec = TestClient(create_app()).get("/openapi.json").json()
    assert spec["components"]["securitySchemes"]["ApiKey"] == {
        "type": "apiKey",
        "in": "header",
        "name": "X-API-Key",
    }
    for method, path, _ in KEYED_ROUTES:
        path = path.replace("0706016001", "{id}")
        operation = spec["paths"][path][method.lower()]
        assert operation["security"] == [{"ApiKey": []}], path
        assert {"401", "429"} <= set(operation["responses"]), path
    assert "security" not in spec["paths"]["/health"]["get"]


# ------------------------------------------------------------------ 422: input limits


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("POST", "/v1/recommend", {"context": CONTEXT, "k": 51}),
        ("POST", "/v1/recommend", {"context": CONTEXT, "k": 0}),
        ("POST", "/v1/recommend", {"context": CONTEXT, "customer_id": "c" * 65}),
        ("POST", "/v1/recommend", {"context": CONTEXT, "customer_id": "not allowed!"}),
        ("POST", "/v1/recommend", {"context": CONTEXT, "surprise": 1}),
        ("POST", "/v1/events", {"events": [EVENT] * 51}),
        ("POST", "/v1/events", {"events": []}),
        ("POST", "/v1/feedback", {"request_id": REQUEST_ID, "product_id": "a1", "reward": 2}),
        ("GET", "/v1/products?page_size=101", None),
        ("GET", "/v1/products?page=0", None),
        ("GET", "/v1/products?q=" + "a" * 101, None),
        ("GET", "/v1/products?category=" + "a" * 65, None),
        ("GET", "/v1/products/0706016001/similar?k=51", None),
        ("GET", "/v1/products/trending?k=51", None),
        ("GET", f"/v1/products/{'1' * 33}", None),
    ],
)
def test_input_over_the_limits_is_422(
    clock: FakeClock, method: str, path: str, body: dict[str, Any] | None
) -> None:
    response = _send(_client(_state(clock)), method, path, body, HEADERS)
    assert response.status_code == 422, response.text


# ------------------------------------------------------------------ 429: rate limits


def test_over_the_rate_limit_is_429_with_retry_after(clock: FakeClock) -> None:
    client = _client(_state(clock, requests_per_second=2, burst=3))
    for _ in range(3):  # the burst
        assert client.get("/v1/customers/demo", headers=HEADERS).status_code == 503
    response = client.get("/v1/customers/demo", headers=HEADERS)
    assert response.status_code == 429
    assert response.json() == {"detail": TOO_MANY}
    assert response.headers["Retry-After"] == "1"  # 0.5 s rounded up

    clock.now += 0.5  # one token back (2 per second)
    assert client.get("/v1/customers/demo", headers=HEADERS).status_code == 503
    assert client.get("/v1/customers/demo", headers=HEADERS).status_code == 429


def test_retry_after_counts_whole_seconds(clock: FakeClock) -> None:
    client = _client(_state(clock, requests_per_second=0.25, burst=1))
    assert client.get("/v1/customers/demo", headers=HEADERS).status_code == 503
    clock.now += 1  # a quarter of a token back: 3 s to go
    assert client.get("/v1/customers/demo", headers=HEADERS).headers["Retry-After"] == "3"


def test_every_keyed_route_shares_the_one_bucket(clock: FakeClock) -> None:
    client = _client(_state(clock, burst=len(KEYED_ROUTES)))
    for method, path, body in KEYED_ROUTES:
        assert _send(client, method, path, body, HEADERS).status_code != 429
    for method, path, body in KEYED_ROUTES:
        assert _send(client, method, path, body, HEADERS).status_code == 429, path


def test_the_rate_limit_comes_before_the_body(clock: FakeClock) -> None:
    client = _client(_state(clock, burst=1))
    assert client.get("/v1/customers/demo", headers=HEADERS).status_code == 503
    response = client.post("/v1/recommend", json={"k": 999}, headers=HEADERS)
    assert response.status_code == 429


def test_health_and_ready_are_not_rate_limited(clock: FakeClock) -> None:
    client = _client(_state(clock, burst=1))
    for _ in range(5):
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503


def test_the_admin_key_has_its_own_bucket(clock: FakeClock) -> None:
    client = _client(_state(clock, burst=1, admin_burst=2))
    admin = {"X-Admin-Key": ADMIN_KEY}
    assert client.get("/v1/customers/demo", headers=HEADERS).status_code == 503
    assert client.get("/v1/customers/demo", headers=HEADERS).status_code == 429
    # The API key is out of tokens; the admin key still has its own.
    assert client.get("/v1/admin/models", headers=admin).status_code == 200
    assert client.get("/v1/admin/models", headers=admin).status_code == 200
    response = client.get("/v1/admin/models", headers=admin)
    assert response.status_code == 429
    assert "Retry-After" in response.headers


def test_guessing_keys_is_slowed_down_but_never_locks_out_the_right_key(
    clock: FakeClock,
) -> None:
    client = _client(_state(clock, failed_keys_per_minute=3))
    wrong = {"X-API-Key": "guess"}
    for _ in range(3):
        assert client.get("/v1/customers/demo", headers=wrong).status_code == 401
    response = client.get("/v1/customers/demo", headers=wrong)
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "20"  # 3 a minute = one every 20 s
    # Wrong admin keys count against the same address too.
    assert client.get("/v1/admin/models", headers={"X-Admin-Key": "guess"}).status_code == 429
    # The right key, from the same address, still works.
    assert client.get("/v1/customers/demo", headers=HEADERS).status_code == 503
    clock.now += 20
    assert client.get("/v1/customers/demo", headers=wrong).status_code == 401


def test_the_settings_are_applied_at_startup() -> None:
    settings = SecuritySettings(requests_per_second=7, burst=9, max_body_bytes=1234)
    state = ServingState(api_key=KEY)
    app = create_app(
        state, _no_models, config=ServingConfig(security=settings), services=Services()
    )
    with TestClient(app):
        assert state.limits.settings == settings
        assert state.limits.keys["api"].rate == 7
        assert state.limits.keys["api"].burst == 9


def _no_models() -> Any:
    raise RuntimeError("no models in these tests")


# ------------------------------------------------------------------ the token buckets


def test_a_bucket_starts_full_and_refills_up_to_its_size(clock: FakeClock) -> None:
    buckets = TokenBuckets(rate=1, burst=2, clock=clock)
    assert [buckets.take("a"), buckets.take("a")] == [0, 0]
    assert buckets.take("a") == pytest.approx(1.0)
    clock.now += 100  # a long pause refills only up to the bucket size
    assert [buckets.take("a"), buckets.take("a")] == [0, 0]
    assert buckets.take("a") > 0


def test_buckets_are_separate_per_name(clock: FakeClock) -> None:
    buckets = TokenBuckets(rate=1, burst=1, clock=clock)
    assert buckets.take("1.2.3.4") == 0
    assert buckets.take("1.2.3.4") > 0
    assert buckets.take("5.6.7.8") == 0


def test_the_least_recently_used_bucket_is_forgotten_first(clock: FakeClock) -> None:
    """Memory stays bounded however many addresses send wrong keys."""
    buckets = TokenBuckets(rate=1, burst=1, max_names=2, clock=clock)
    assert buckets.take("a") == 0
    assert buckets.take("b") == 0
    assert buckets.take("a") > 0  # "a" is empty, and now the most recently used
    buckets.take("c")  # a third name: forgets "b"
    assert len(buckets) == 2
    assert buckets.take("b") == 0  # a fresh, full bucket; this forgets "a"
    assert buckets.take("a") == 0  # forgotten, so full again


# ------------------------------------------------------------------ 413: body size


@pytest.fixture
def small_body_client(clock: FakeClock) -> Iterator[TestClient]:
    yield _client(_state(clock, max_body_bytes=1000))


def test_a_body_over_the_size_limit_is_413(small_body_client: TestClient) -> None:
    body = {"events": [EVENT] * 20}  # about 1.9 KB
    response = small_body_client.post("/v1/events", json=body, headers=HEADERS)
    assert response.status_code == 413
    assert response.json() == {"detail": TOO_LARGE}


def test_a_chunked_body_over_the_size_limit_is_413(small_body_client: TestClient) -> None:
    """No Content-Length header: the body is counted as it arrives."""

    def chunks() -> Iterator[bytes]:
        for _ in range(30):
            yield b" " * 100

    response = small_body_client.post(
        "/v1/events", content=chunks(), headers={**HEADERS, "Content-Type": "application/json"}
    )
    assert response.status_code == 413


def test_a_body_under_the_size_limit_reaches_the_route(small_body_client: TestClient) -> None:
    response = small_body_client.post("/v1/events", json={"events": [EVENT]}, headers=HEADERS)
    assert response.status_code == 202

    def chunks() -> Iterator[bytes]:
        yield b'{"events": ['
        yield (
            b'{"request_id": "' + REQUEST_ID.encode() + b'", "product_id": "a1", "type": "click"}'
        )
        yield b"]}"

    response = small_body_client.post(
        "/v1/events", content=chunks(), headers={**HEADERS, "Content-Type": "application/json"}
    )
    assert response.status_code == 202


def test_the_default_size_limit_fits_the_biggest_valid_request(clock: FakeClock) -> None:
    """50 events with the longest allowed ids still fit in the default 64 KB."""
    event = {"request_id": REQUEST_ID, "product_id": "p" * 32, "type": "add_to_cart"}
    event["ts"] = "2026-12-11T09:30:04.123456+08:00"
    response = _client(_state(clock)).post(
        "/v1/events", json={"events": [event] * 50}, headers=HEADERS
    )
    assert response.status_code == 202


# ------------------------------------------------------------------ CORS


def _preflight(client: TestClient, origin: str, headers: str = "content-type") -> Any:
    return client.options(
        "/v1/recommend",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": headers,
        },
    )


def test_cors_allows_only_the_web_app(clock: FakeClock) -> None:
    client = _client(_state(clock))
    allowed = _preflight(client, "http://localhost:3000")
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:3000"

    other = _preflight(client, "https://evil.example")
    assert other.status_code == 400
    assert "access-control-allow-origin" not in other.headers


def test_cors_never_lets_a_browser_send_the_key(clock: FakeClock) -> None:
    response = _preflight(_client(_state(clock)), "http://localhost:3000", "x-api-key")
    assert response.status_code == 400


def test_the_allowed_origins_come_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, clock: FakeClock
) -> None:
    monkeypatch.setenv("SHELFSENSE_ALLOWED_ORIGINS", "https://shop.example, https://b.example")
    client = _client(_state(clock))
    assert _preflight(client, "https://shop.example").status_code == 200
    assert _preflight(client, "https://b.example").status_code == 200
    assert _preflight(client, "http://localhost:3000").status_code == 400


# ------------------------------------------------------------------ the config


def test_the_config_file_has_the_security_settings() -> None:
    settings = load_serving_config(CONFIG).security
    assert settings == SecuritySettings()  # the file and the code defaults agree


@pytest.mark.parametrize(
    "bad",
    [
        {"requests_per_second": 0},
        {"burst": 0},
        {"burst": 1.5},
        {"admin_requests_per_second": -1},
        {"failed_keys_per_minute": True},
        {"max_body_bytes": "64k"},
    ],
)
def test_bad_security_settings_are_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(ModelLoadError, match="security"):
        SecuritySettings(**bad)
