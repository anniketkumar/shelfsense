"""Checks on the API contract in docs/openapi.yaml.

These tests stop the contract from silently losing an endpoint or an error response,
and make CI fail if the file stops being valid OpenAPI.
"""

from pathlib import Path
from typing import Any

import pytest
import yaml
from openapi_spec_validator import validate

SPEC_PATH = Path(__file__).resolve().parents[2] / "docs" / "openapi.yaml"

# Every endpoint the design doc (section 5) promises.
EXPECTED_OPERATIONS = {
    ("post", "/v1/recommend"),
    ("post", "/v1/events"),
    ("post", "/v1/feedback"),
    ("get", "/v1/products"),
    ("get", "/v1/products/trending"),
    ("get", "/v1/products/{id}"),
    ("get", "/v1/products/{id}/similar"),
    ("get", "/v1/customers/demo"),
    ("get", "/v1/admin/kpis"),
    ("get", "/v1/admin/experiments"),
    ("get", "/v1/admin/models"),
    ("get", "/health"),
    ("get", "/ready"),
    ("get", "/metrics"),
}
HTTP_METHODS = {"get", "post", "put", "patch", "delete"}


@pytest.fixture(scope="module")
def spec() -> dict[str, Any]:
    with SPEC_PATH.open(encoding="utf-8") as f:
        loaded: dict[str, Any] = yaml.safe_load(f)
    return loaded


def _operations(spec: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (method, path): op
        for path, item in spec["paths"].items()
        for method, op in item.items()
        if method in HTTP_METHODS
    }


def test_spec_is_valid_openapi_3_1(spec: dict[str, Any]) -> None:
    assert spec["openapi"].startswith("3.1")
    validate(spec)  # raises if the file breaks the OpenAPI 3.1 rules


def test_every_design_doc_endpoint_is_present(spec: dict[str, Any]) -> None:
    assert set(_operations(spec)) == EXPECTED_OPERATIONS


def test_every_operation_has_a_success_response(spec: dict[str, Any]) -> None:
    for key, op in _operations(spec).items():
        successes = [code for code in op["responses"] if code.startswith("2")]
        assert successes, f"{key} has no 2xx response"


def test_post_endpoints_have_a_request_body(spec: dict[str, Any]) -> None:
    for (method, path), op in _operations(spec).items():
        if method == "post":
            assert op["requestBody"]["required"] is True, path


@pytest.mark.parametrize("code", ["401", "422", "429"])
def test_v1_endpoints_describe_common_errors(spec: dict[str, Any], code: str) -> None:
    for (method, path), op in _operations(spec).items():
        if not path.startswith("/v1/"):
            continue
        has_input = "requestBody" in op or "parameters" in op
        if code == "422" and not has_input:
            continue  # nothing the caller sends can be invalid
        assert code in op["responses"], f"{method.upper()} {path} is missing {code}"


def test_lookups_by_id_describe_404(spec: dict[str, Any]) -> None:
    ops = _operations(spec)
    for key in [("get", "/v1/products/{id}"), ("get", "/v1/products/{id}/similar")]:
        assert "404" in ops[key]["responses"], key


def test_auth_schemes(spec: dict[str, Any]) -> None:
    schemes = spec["components"]["securitySchemes"]
    assert (schemes["ApiKey"]["in"], schemes["ApiKey"]["name"]) == ("header", "X-API-Key")
    assert (schemes["AdminKey"]["in"], schemes["AdminKey"]["name"]) == ("header", "X-Admin-Key")
    assert spec["security"] == [{"ApiKey": []}]

    for (_, path), op in _operations(spec).items():
        if path.startswith("/v1/admin/"):
            assert op["security"] == [{"AdminKey": []}], path
        elif not path.startswith("/v1/"):
            assert op["security"] == [], path  # health checks need no key


def test_recommended_items_carry_bandit_fields(spec: dict[str, Any]) -> None:
    schemas = spec["components"]["schemas"]
    assert "customer_id" in schemas["RecommendRequest"]["properties"]
    assert "user_id" not in schemas["RecommendRequest"]["properties"]
    assert {"request_id", "policy", "model_versions", "items"} <= set(
        schemas["RecommendResponse"]["required"]
    )
    assert {"propensity", "is_exploration"} <= set(schemas["RecommendedItem"]["required"])


def test_event_types_are_click_and_add_to_cart_only(spec: dict[str, Any]) -> None:
    event_type = spec["components"]["schemas"]["Event"]["properties"]["type"]
    assert event_type["enum"] == ["click", "add_to_cart"]
