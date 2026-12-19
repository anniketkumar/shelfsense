"""Request and response bodies of the API, as Pydantic models.

Each class here has the same name as a schema under `components.schemas` in
`docs/openapi.yaml`, with the same fields, required fields and limits.
`tests/serving/test_contract.py` compares the two, so if one changes without the other,
CI fails. Change the OpenAPI file first, then this file.

Two kinds of model:
- Request models (`_Request` base) reject unknown fields, like `additionalProperties: false`.
- Response models (`_Response` base) always send every field, even ones with a default.

FastAPI's own 422 body (`ValidationError` in the contract) is built by FastAPI itself,
so it has no class here.
"""

from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from pydantic import AnyUrl, AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

# ------------------------------------------------------------------ ids
ProductId = Annotated[
    str, StringConstraints(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9_-]+$")
]
CustomerId = Annotated[
    str, StringConstraints(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
]
RequestId = UUID

Probability = Annotated[float, Field(ge=0, le=1)]
Count = Annotated[int, Field(ge=0)]
Window = Literal["1h", "24h", "7d", "30d"]


class _Request(BaseModel):
    """Base for bodies the API receives: unknown fields are an error (422)."""

    model_config = ConfigDict(extra="forbid")


class _Response(BaseModel):
    """Base for bodies the API sends: every field is always in the JSON."""

    model_config = ConfigDict(json_schema_serialization_defaults_required=True)


# ------------------------------------------------------------------ recommend
class RequestContext(_Request):
    ts: AwareDatetime = Field(description="When the page was requested.")
    channel: Literal["web", "mobile_web"]


class RecommendRequest(_Request):
    customer_id: CustomerId | None = Field(default=None, description="Leave out for a new visitor.")
    session_id: UUID | None = None
    k: int = Field(default=12, ge=1, le=50, description="How many items to return.")
    context: RequestContext


class ModelVersions(_Response):
    retriever: str | None
    ranker: str | None
    bandit_policy: str | None


class ProductSummary(_Response):
    id: ProductId
    name: Annotated[str, Field(max_length=200)]
    category: Annotated[str, Field(max_length=64)]
    price: Annotated[float, Field(ge=0)]
    image_url: AnyUrl | None


class RecommendedItem(_Response):
    product_id: ProductId
    rank: Annotated[int, Field(ge=1)]
    score: float
    propensity: Probability
    is_exploration: bool
    product: ProductSummary


class RecommendResponse(_Response):
    request_id: RequestId
    policy: str
    model_versions: ModelVersions
    items: Annotated[list[RecommendedItem], Field(max_length=50)]


# ------------------------------------------------------------------ events and feedback
class Event(_Request):
    request_id: RequestId
    product_id: ProductId
    type: Literal["click", "add_to_cart"]
    ts: AwareDatetime | None = None


class EventBatch(_Request):
    events: Annotated[list[Event], Field(min_length=1, max_length=50)]


class FeedbackRequest(_Request):
    request_id: RequestId
    product_id: ProductId
    reward: Probability


# ------------------------------------------------------------------ catalogue
class Product(ProductSummary):
    colour: Annotated[str, Field(max_length=64)]
    created_at: AwareDatetime


class ProductPage(_Response):
    items: list[Product]
    page: Annotated[int, Field(ge=1)]
    page_size: Annotated[int, Field(ge=1)]
    total: Count


class SimilarItem(_Response):
    score: float
    product: ProductSummary


class SimilarResponse(_Response):
    product_id: ProductId
    items: list[SimilarItem]


class TrendingItem(_Response):
    units: Annotated[int, Field(ge=0)]
    product: ProductSummary


class TrendingResponse(_Response):
    items: list[TrendingItem]


class DemoCustomer(_Response):
    id: CustomerId
    display_name: Annotated[str, Field(max_length=64)]
    segment: Annotated[str, Field(max_length=32)] | None
    age_bucket: Annotated[str, Field(max_length=16)] | None


class DemoCustomerList(_Response):
    customers: list[DemoCustomer]


# ------------------------------------------------------------------ admin
class PolicyCtr(_Response):
    policy: str
    impressions: Count
    clicks: Count
    ctr: Probability | None


class CtrPoint(_Response):
    start: AwareDatetime
    policy: str
    impressions: Count
    clicks: Count
    ctr: Probability | None


class Kpis(_Response):
    window: Window
    generated_at: AwareDatetime
    ctr_by_policy: list[PolicyCtr]
    exploration_share: Probability
    coverage: Probability
    latency_p95_ms: Annotated[float, Field(ge=0)] | None
    bucket_seconds: Annotated[int, Field(ge=1)]
    ctr_series: list[CtrPoint]


class Estimate(_Response):
    value: float
    ci_low: float
    ci_high: float
    confidence_level: Annotated[float, Field(gt=0, lt=1)]


class OpeEstimate(Estimate):
    estimator: Literal["IPS", "SNIPS", "DM", "DR"]


class ExperimentResults(_Response):
    simulated: bool
    impressions: Count
    ctr: Estimate
    ope: list[OpeEstimate]


class ExperimentArm(_Response):
    id: int
    name: str
    arm: str
    policy_version: str
    started_at: AwareDatetime
    ended_at: AwareDatetime | None
    results: ExperimentResults | None


class ExperimentList(_Response):
    experiments: list[ExperimentArm]


class ModelInfo(_Response):
    name: Literal["retriever", "ranker", "bandit-policy"]
    version: str
    alias: str
    promoted_at: AwareDatetime


class ModelList(_Response):
    models: list[ModelInfo]


# ------------------------------------------------------------------ operations
class Health(_Response):
    status: Literal["ok"] = "ok"


class ReadinessChecks(_Response):
    models: bool = Field(description="Models and the FAISS index are loaded.")
    redis: bool
    mysql: bool


class Readiness(_Response):
    ready: bool
    checks: ReadinessChecks
    serving_mode: Literal["normal", "popularity_only"]


# ------------------------------------------------------------------ errors
class Error(_Response):
    detail: str = Field(description="A short, human-readable message.")
