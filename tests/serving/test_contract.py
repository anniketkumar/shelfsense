"""Contract tests: the Pydantic models and the routes must match `docs/openapi.yaml`.

How the comparison works. Pydantic can describe each model as a JSON Schema, and every
schema in an OpenAPI 3.1 file is a JSON Schema too. The two are written differently
(Pydantic says `anyOf: [{type: string}, {type: null}]` where the file says
`type: [string, "null"]`, it inlines `allOf`, it adds titles), so `_normalise` rewrites
both into one plain shape first: for every field its type, whether it may be null, and
its limits (enum, min/max, lengths, pattern, format). Then they must be equal.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import BaseModel, TypeAdapter, ValidationError

from shelfsense.serving import schemas
from shelfsense.serving.app import create_app

SPEC_PATH = Path(__file__).resolve().parents[2] / "docs" / "openapi.yaml"

# Schemas the API receives are checked as Pydantic reads them ("validation"); schemas it
# sends, as Pydantic writes them ("serialization", where every field is always present).
REQUEST_SCHEMAS = {"RecommendRequest", "RequestContext", "EventBatch", "Event", "FeedbackRequest"}
# Built by FastAPI itself, not by our code.
FASTAPI_OWNED = {"ValidationError"}

# Field limits that are compared. Descriptions, titles, examples and defaults are not.
KEPT_KEYWORDS = (
    "enum",
    "const",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "pattern",
    "format",
    "minItems",
    "maxItems",
)

Mode = Literal["validation", "serialization"]


@pytest.fixture(scope="module")
def spec() -> dict[str, Any]:
    with SPEC_PATH.open(encoding="utf-8") as f:
        loaded: dict[str, Any] = yaml.safe_load(f)
    return loaded


def _resolve(node: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    """Follow `$ref` (`#/components/schemas/X` in the file, `#/$defs/X` from Pydantic)."""
    while "$ref" in node:
        target: Any = root
        for part in node["$ref"].removeprefix("#/").split("/"):
            target = target[part]
        node = target
    return node


def _normalise(node: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    node = _resolve(node, root)
    nullable = False

    # `anyOf` / `oneOf` with a null branch means "this, or null".
    for key in ("anyOf", "oneOf"):
        if key in node:
            branches = [_resolve(b, root) for b in node[key]]
            others = [b for b in branches if b.get("type") != "null"]
            assert len(others) == 1, f"unsupported {key}: {node}"
            nullable = len(others) < len(branches)
            node = {**{k: v for k, v in node.items() if k != key}, **others[0]}

    # `allOf` (used by Product and OpeEstimate) = all the parts' fields together.
    if "allOf" in node:
        merged: dict[str, Any] = {"type": "object", "properties": {}, "required": []}
        for part in node["allOf"]:
            part = _resolve(part, root)
            merged["properties"].update(part.get("properties", {}))
            merged["required"] += part.get("required", [])
        node = merged

    node_type = node.get("type")
    if isinstance(node_type, list):  # OpenAPI 3.1 style: type: [string, "null"]
        nullable = nullable or "null" in node_type
        (node_type,) = [t for t in node_type if t != "null"]

    out: dict[str, Any] = {"type": node_type, "nullable": nullable}
    if node_type == "object":
        out["closed"] = node.get("additionalProperties") is False
        out["required"] = sorted(node.get("required", []))
        out["properties"] = {
            name: _normalise(prop, root) for name, prop in node.get("properties", {}).items()
        }
    elif node_type == "array":
        out["items"] = _normalise(node["items"], root)
    out.update({k: node[k] for k in KEPT_KEYWORDS if k in node})
    if out.get("format") == "uri":
        out.pop("minLength", None)  # Pydantic's URL type adds this; an empty URL isn't a URL
    return out


def _drop_optional_null(spec_side: dict[str, Any], code_side: dict[str, Any]) -> None:
    """Accepted difference: an optional request field typed `X | None = None` also takes
    an explicit `null`, which means the same as leaving it out. Only allowed where the
    field is not required, so a field the file requires can never silently become null."""
    if spec_side.get("type") != "object":
        return
    required = set(spec_side["required"])
    for name, prop in spec_side["properties"].items():
        code_prop = code_side["properties"].get(name)
        if code_prop is None:
            continue
        if name not in required and not prop["nullable"]:
            code_prop["nullable"] = False
        _drop_optional_null(prop, code_prop)
        if prop.get("type") == "array" and code_prop.get("type") == "array":
            _drop_optional_null(prop["items"], code_prop["items"])


def _spec_schema(spec: dict[str, Any], name: str) -> dict[str, Any]:
    return _normalise(spec["components"]["schemas"][name], spec)


def _model_schema(model: type[BaseModel], mode: Mode) -> dict[str, Any]:
    raw = model.model_json_schema(mode=mode)
    return _normalise(raw, raw)


# The names are read from the file when the tests are collected, so each schema is its
# own test case. The three id types are plain type aliases, checked separately.
with SPEC_PATH.open(encoding="utf-8") as _f:
    _CONTRACT_NAMES = [
        n for n in yaml.safe_load(_f)["components"]["schemas"] if n not in FASTAPI_OWNED
    ]
ID_TYPES = ["ProductId", "CustomerId", "RequestId"]
MODEL_NAMES = [n for n in _CONTRACT_NAMES if n not in ID_TYPES]


def test_every_contract_schema_has_a_model() -> None:
    missing = [n for n in _CONTRACT_NAMES if not hasattr(schemas, n)]
    assert not missing, f"no Pydantic model in serving/schemas.py for: {missing}"


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_matches_contract(spec: dict[str, Any], name: str) -> None:
    model = getattr(schemas, name)
    mode: Mode = "validation" if name in REQUEST_SCHEMAS else "serialization"
    expected = _spec_schema(spec, name)
    actual = _model_schema(model, mode)
    if mode == "validation":
        _drop_optional_null(expected, actual)
    assert actual == expected


@pytest.mark.parametrize("name", ID_TYPES)
def test_id_types_match_contract(spec: dict[str, Any], name: str) -> None:
    raw = TypeAdapter(getattr(schemas, name)).json_schema()
    assert _normalise(raw, raw) == _spec_schema(spec, name)


def test_request_defaults_match_contract(spec: dict[str, Any]) -> None:
    file_k = spec["components"]["schemas"]["RecommendRequest"]["properties"]["k"]["default"]
    assert schemas.RecommendRequest.model_fields["k"].default == file_k


# ------------------------------------------------------------------ examples in the file
def _request_examples(spec: dict[str, Any], path: str) -> list[Any]:
    content = spec["paths"][path]["post"]["requestBody"]["content"]["application/json"]
    if "examples" in content:
        return [e["value"] for e in content["examples"].values()]
    return [content["example"]]


@pytest.mark.parametrize(
    ("path", "model"),
    [
        ("/v1/recommend", schemas.RecommendRequest),
        ("/v1/events", schemas.EventBatch),
        ("/v1/feedback", schemas.FeedbackRequest),
    ],
)
def test_examples_in_the_file_are_accepted(
    spec: dict[str, Any], path: str, model: type[BaseModel]
) -> None:
    for example in _request_examples(spec, path):
        model.model_validate(example)


@pytest.mark.parametrize(
    "bad",
    [
        {"context": {"ts": "2026-12-11T09:30:00Z", "channel": "web"}, "k": 0},
        {"context": {"ts": "2026-12-11T09:30:00Z", "channel": "web"}, "k": 51},
        {"context": {"ts": "2026-12-11T09:30:00Z", "channel": "web"}, "user_id": "x"},
        {"context": {"ts": "2026-12-11T09:30:00", "channel": "web"}},  # no time zone
        {"context": {"ts": "2026-12-11T09:30:00Z", "channel": "tv"}},
        {"context": {"ts": "2026-12-11T09:30:00Z", "channel": "web"}, "customer_id": "a b"},
        {"k": 12},  # context is required
    ],
)
def test_bad_recommend_requests_are_rejected(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        schemas.RecommendRequest.model_validate(bad)


def test_response_models_always_send_every_field() -> None:
    # A nullable field the file requires must appear as null, not disappear.
    body = schemas.ModelVersions(retriever="3", ranker=None, bandit_policy=None).model_dump(
        mode="json"
    )
    assert body == {"retriever": "3", "ranker": None, "bandit_policy": None}
    arm = schemas.ExperimentArm(
        id=1,
        name="linucb-vs-popular",
        arm="treatment",
        policy_version="1",
        started_at=datetime(2026, 12, 1, tzinfo=UTC),
        ended_at=None,
        results=None,
    ).model_dump(mode="json")
    assert arm["ended_at"] is None
    assert arm["results"] is None


# ------------------------------------------------------------------ routes
def test_every_route_is_in_the_contract(spec: dict[str, Any]) -> None:
    """The app may not have every route yet, but every route it has must be in the file,
    with the same operation id and only status codes the file documents."""
    generated = TestClient(create_app()).get("/openapi.json").json()
    for path, item in generated["paths"].items():
        assert path in spec["paths"], f"{path} is not in docs/openapi.yaml"
        for method, op in item.items():
            documented = spec["paths"][path].get(method)
            assert documented is not None, f"{method.upper()} {path} is not in the file"
            assert op["operationId"] == documented["operationId"]
            assert set(op["responses"]) <= set(documented["responses"]), (method, path)


def _parameters(op: dict[str, Any], root: dict[str, Any]) -> dict[tuple[str, str], Any]:
    """Each parameter of one operation: (where, name) -> required, default, limits."""
    out = {}
    for raw in op.get("parameters", []):
        param = _resolve(raw, root)
        schema = _normalise(param["schema"], root)
        # An optional query parameter typed `X | None` also takes "nothing", which is
        # what leaving it out means; the file doesn't spell that out.
        if not param.get("required", False):
            schema["nullable"] = False
        default = _resolve(param["schema"], root).get("default")
        out[(param["in"], param["name"])] = (param.get("required", False), default, schema)
    return out


def _success_schema(op: dict[str, Any]) -> str | None:
    """The name of the schema a route's 2xx answer uses (``None`` = no body)."""
    for code, response in op["responses"].items():
        if code.startswith("2"):
            content = response.get("content", {}).get("application/json")
            if content is None or "$ref" not in content.get("schema", {}):
                return None
            ref: str = content["schema"]["$ref"]
            return ref.rsplit("/", 1)[-1]
    return None


def test_route_parameters_and_answers_match_the_contract(spec: dict[str, Any]) -> None:
    """Each route takes exactly the parameters the file lists, with the same limits and
    defaults, and answers with the schema the file names."""
    generated = TestClient(create_app()).get("/openapi.json").json()
    for path, item in generated["paths"].items():
        for method, op in item.items():
            documented = spec["paths"][path][method]
            where = f"{method.upper()} {path}"
            assert _parameters(op, generated) == _parameters(documented, spec), where
            assert _success_schema(op) == _success_schema(documented), where


def test_the_comparison_notices_a_drift(spec: dict[str, Any]) -> None:
    """Guard for the guard: if the file's limit on `k` changed, the models would differ."""
    changed = yaml.safe_load(yaml.safe_dump(spec))
    changed["components"]["schemas"]["RecommendRequest"]["properties"]["k"]["maximum"] = 40
    actual = _model_schema(schemas.RecommendRequest, "validation")
    expected = _spec_schema(changed, "RecommendRequest")
    _drop_optional_null(expected, actual)
    assert actual != expected
