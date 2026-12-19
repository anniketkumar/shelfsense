"""The catalogue routes: products, trending, similar items and demo customers.

The MySQL queries themselves are tested against a real MySQL in
``tests/db/test_catalogue_mysql.py``. Here the database is a stand-in
(:class:`FakeCatalogue`), so these tests check what the routes do with its answers:
parameters, pages, 404, and 503 when the database fails or is too slow.
"""

from __future__ import annotations

import datetime as dt
import threading
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from shelfsense.serving.app import create_app
from shelfsense.serving.catalogue import (
    Catalogue,
    ProductQuery,
    ProductResults,
    search_terms,
)
from shelfsense.serving.feature_store import StoreData
from shelfsense.serving.models import CatalogueSettings, LoadedModels
from shelfsense.serving.pipeline import Recommender
from shelfsense.serving.schemas import DemoCustomer, Product
from shelfsense.serving.state import ModelStatus, ServingState

from .conftest import API_HEADERS, N_CANDIDATES

CREATED = dt.datetime(2020, 9, 1, tzinfo=dt.UTC)


def _product(pid: str, category: str = "Garment Upper body") -> Product:
    return Product(
        id=pid,
        name=f"Product {pid}",
        category=category,
        price=19.99,
        image_url=None,
        colour="Black",
        created_at=CREATED,
    )


class FakeCatalogue:
    """Answers like :class:`~shelfsense.serving.catalogue.CatalogueDB`, from a list."""

    def __init__(self, products: list[Product], customers: list[DemoCustomer]) -> None:
        self.products = products
        self.customers = customers
        self.queries: list[ProductQuery] = []
        self.fail: Exception | None = None
        self.hold: threading.Event | None = None

    def _check(self) -> None:
        if self.hold is not None:
            self.hold.wait(5)
        if self.fail is not None:
            raise self.fail

    def list_products(self, query: ProductQuery) -> ProductResults:
        self._check()
        self.queries.append(query)
        found = [p for p in self.products if query.category in (None, p.category)]
        start = (query.page - 1) * query.page_size
        return ProductResults(items=found[start : start + query.page_size], total=len(found))

    def get_product(self, product_id: str) -> Product | None:
        self._check()
        return next((p for p in self.products if p.id == product_id), None)

    def demo_customers(self) -> list[DemoCustomer]:
        self._check()
        return self.customers


@pytest.fixture
def db() -> FakeCatalogue:
    products = [
        _product(f"p{i}", "Shoes" if i % 3 == 0 else "Garment Upper body") for i in range(10)
    ]
    customers = [
        DemoCustomer(id="c1", display_name="Mira (loves Knitwear)", segment=None, age_bucket=None),
        DemoCustomer(id="c2", display_name="Tom (loves Shoes)", segment="a", age_bucket="25-34"),
    ]
    return FakeCatalogue(products, customers)


@pytest.fixture
def state(db: FakeCatalogue) -> ServingState:
    return ServingState(catalogue_db=db)


@pytest.fixture
def client(state: ServingState) -> TestClient:
    return TestClient(create_app(state), headers=API_HEADERS)


# ------------------------------------------------------------------ GET /v1/products


def test_list_products_passes_the_filters_and_echoes_the_page(
    client: TestClient, db: FakeCatalogue
) -> None:
    response = client.get(
        "/v1/products",
        params={"category": "Garment Upper body", "q": "knit", "page": 2, "page_size": 3},
    )
    assert response.status_code == 200
    body = response.json()
    assert db.queries == [ProductQuery("Garment Upper body", "knit", 2, 3)]
    assert body["page"] == 2 and body["page_size"] == 3 and body["total"] == 6
    assert [p["id"] for p in body["items"]] == ["p5", "p7", "p8"]
    assert body["items"][0] == {
        "id": "p5",
        "name": "Product p5",
        "category": "Garment Upper body",
        "price": 19.99,
        "image_url": None,
        "colour": "Black",
        "created_at": "2020-09-01T00:00:00Z",
    }


def test_list_products_defaults(client: TestClient, db: FakeCatalogue) -> None:
    body = client.get("/v1/products").json()
    assert db.queries == [ProductQuery(None, None, 1, 24)]
    assert body["page"] == 1 and body["page_size"] == 24 and body["total"] == 10


def test_a_page_past_the_end_is_empty(client: TestClient) -> None:
    body = client.get("/v1/products", params={"page": 99}).json()
    assert body["items"] == [] and body["total"] == 10


@pytest.mark.parametrize(
    "params",
    [
        {"page": 0},
        {"page_size": 0},
        {"page_size": 101},
        {"q": ""},
        {"q": "x" * 101},
        {"category": "x" * 65},
        {"page": "two"},
    ],
)
def test_bad_parameters_are_422(client: TestClient, params: dict[str, Any]) -> None:
    assert client.get("/v1/products", params=params).status_code == 422


# ------------------------------------------------------------------ GET /v1/products/{id}


def test_get_product(client: TestClient) -> None:
    response = client.get("/v1/products/p3")
    assert response.status_code == 200
    assert response.json()["category"] == "Shoes"


def test_unknown_product_is_404(client: TestClient) -> None:
    response = client.get("/v1/products/nope")
    assert response.status_code == 404
    assert response.json() == {"detail": "Product not found"}


@pytest.mark.parametrize("bad", ["p%201", "x" * 33, "p.1"])
def test_bad_product_ids_are_422(client: TestClient, bad: str) -> None:
    assert client.get(f"/v1/products/{bad}").status_code == 422


# ------------------------------------------------------------------ GET /v1/customers/demo


def test_demo_customers(client: TestClient) -> None:
    response = client.get("/v1/customers/demo")
    assert response.status_code == 200
    assert response.json() == {
        "customers": [
            {
                "id": "c1",
                "display_name": "Mira (loves Knitwear)",
                "segment": None,
                "age_bucket": None,
            },
            {
                "id": "c2",
                "display_name": "Tom (loves Shoes)",
                "segment": "a",
                "age_bucket": "25-34",
            },
        ]
    }


# ------------------------------------------------------------------ MySQL down or slow

ROUTES = ["/v1/products", "/v1/products/p1", "/v1/customers/demo"]


@pytest.mark.parametrize("path", ROUTES)
def test_a_failing_database_is_503(client: TestClient, db: FakeCatalogue, path: str) -> None:
    db.fail = ConnectionError("MySQL is down")
    response = client.get(path)
    assert response.status_code == 503
    assert response.json() == {"detail": "Catalogue temporarily unavailable"}


@pytest.mark.parametrize("path", ROUTES)
def test_a_slow_database_is_503(state: ServingState, db: FakeCatalogue, path: str) -> None:
    state.catalogue_settings = CatalogueSettings(timeout_ms=50)
    db.hold = threading.Event()
    # The stuck query is let go after 0.3 s, long after the route gave up on it.
    release = threading.Timer(0.3, db.hold.set)
    release.start()
    try:
        response = TestClient(create_app(state), headers=API_HEADERS).get(path)
    finally:
        release.join()
    assert response.status_code == 503
    assert response.json() == {"detail": "Catalogue temporarily unavailable"}


@pytest.mark.parametrize("path", ROUTES)
def test_no_database_is_503(path: str) -> None:
    client = TestClient(create_app(ServingState()), headers=API_HEADERS)
    assert client.get(path).status_code == 503


# ------------------------------------------------------------------ search text


@pytest.mark.parametrize(
    ("typed", "terms"),
    [
        ("knit", "+knit*"),
        ("Knit Swe", "+knit* +swe*"),
        ("the jeans", "+jeans*"),  # stopword dropped
        ('-jeans "top" (2pk)', "+jeans* +top* +2pk*"),  # search operators dropped
        ("café", "+café*"),
        ("the", None),
        ("--", None),
        ("a_b", "+a_b*"),
    ],
)
def test_search_terms(typed: str, terms: str | None) -> None:
    assert search_terms(typed) == terms


# ------------------------------------------------------------------ similar items


@pytest.fixture
def ready(
    models: LoadedModels, store: StoreData, catalogue: Catalogue
) -> tuple[ServingState, Recommender]:
    recommender = Recommender(models, store, catalogue, N_CANDIDATES)
    state = ServingState(
        model_status=ModelStatus.LOADED,
        models=models,
        store=store,
        catalogue=catalogue,
        recommender=recommender,
    )
    return state, recommender


def test_similar_items_are_the_nearest_vectors(
    ready: tuple[ServingState, Recommender],
) -> None:
    state, recommender = ready
    client = TestClient(create_app(state), headers=API_HEADERS)
    product = recommender.models.article_ids[0]

    response = client.get(f"/v1/products/{product}/similar", params={"k": 5})

    assert response.status_code == 200
    body = response.json()
    assert body["product_id"] == product
    ids = [item["product"]["id"] for item in body["items"]]
    scores = [item["score"] for item in body["items"]]
    assert len(ids) == 5 and product not in ids
    assert scores == sorted(scores, reverse=True)
    # The scores are inner products of the item tower's vectors, and no other article
    # in the catalogue is closer than the last one returned.
    vectors, row = recommender.item_vectors, recommender.row_of
    expected = [float(vectors[row[a]] @ vectors[row[product]]) for a in ids]
    assert scores == pytest.approx(expected, rel=1e-5)
    others = [
        float(vectors[i] @ vectors[row[product]])
        for a, i in row.items()
        if a not in ids and a != product and recommender.in_catalogue[i]
    ]
    assert max(others) <= scores[-1] + 1e-6
    assert body["items"][0]["product"] == state.catalogue[ids[0]].model_dump(mode="json")  # type: ignore[index]


def test_similar_items_default_to_8(ready: tuple[ServingState, Recommender]) -> None:
    state, recommender = ready
    product = recommender.models.article_ids[1]
    body = (
        TestClient(create_app(state), headers=API_HEADERS)
        .get(f"/v1/products/{product}/similar")
        .json()
    )
    assert len(body["items"]) == 8


def test_articles_the_catalogue_cant_show_are_left_out(
    ready: tuple[ServingState, Recommender],
) -> None:
    state, recommender = ready
    product = recommender.models.article_ids[0]
    client = TestClient(create_app(state), headers=API_HEADERS)
    first = client.get(f"/v1/products/{product}/similar", params={"k": 3}).json()["items"]
    hidden = first[0]["product"]["id"]
    recommender.in_catalogue = recommender.in_catalogue.copy()
    recommender.in_catalogue[recommender.row_of[hidden]] = False

    again = client.get(f"/v1/products/{product}/similar", params={"k": 3}).json()["items"]

    assert hidden not in [item["product"]["id"] for item in again]
    assert again[0]["product"]["id"] == first[1]["product"]["id"]


def test_a_product_without_a_vector_has_no_similar_items(
    ready: tuple[ServingState, Recommender],
) -> None:
    state, recommender = ready
    # As if this product were added to the catalogue after the index was built.
    unindexed = recommender.models.article_ids[0]
    recommender.row_of = {a: i for a, i in recommender.row_of.items() if a != unindexed}
    response = TestClient(create_app(state), headers=API_HEADERS).get(
        f"/v1/products/{unindexed}/similar"
    )
    assert response.status_code == 200
    assert response.json() == {"product_id": unindexed, "items": []}


def test_similar_for_an_unknown_product_is_404(ready: tuple[ServingState, Recommender]) -> None:
    state, _ = ready
    response = TestClient(create_app(state), headers=API_HEADERS).get("/v1/products/nope/similar")
    assert response.status_code == 404


def test_similar_without_models_is_503(ready: tuple[ServingState, Recommender]) -> None:
    state, recommender = ready
    state.recommender = None
    product = recommender.models.article_ids[0]
    response = TestClient(create_app(state), headers=API_HEADERS).get(
        f"/v1/products/{product}/similar"
    )
    assert response.status_code == 503
    assert "models" in response.json()["detail"]


def test_k_is_capped_by_the_catalogue(ready: tuple[ServingState, Recommender]) -> None:
    state, recommender = ready
    recommender.in_catalogue = np.zeros_like(recommender.in_catalogue)
    recommender.in_catalogue[:3] = True
    product = recommender.models.article_ids[0]
    body = (
        TestClient(create_app(state), headers=API_HEADERS)
        .get(f"/v1/products/{product}/similar")
        .json()
    )
    assert len(body["items"]) == 2  # 3 showable articles, minus the product itself


# ----------------------------------------------------------------------------- trending


def _best_sellers(store: StoreData, catalogue: Catalogue) -> list[tuple[str, int]]:
    return [
        (str(a), int(u))
        for a, u in store.popular.select("article_id", "units").iter_rows()
        if str(a) in catalogue
    ]


def test_trending_is_the_popular_list_in_order(store: StoreData, catalogue: Catalogue) -> None:
    state = ServingState(store=store, catalogue=catalogue)
    response = TestClient(create_app(state), headers=API_HEADERS).get(
        "/v1/products/trending", params={"k": 5}
    )
    assert response.status_code == 200
    items = response.json()["items"]
    expected = _best_sellers(store, catalogue)[:5]
    assert [(i["product"]["id"], i["units"]) for i in items] == expected
    assert items[0]["product"] == catalogue[expected[0][0]].model_dump(mode="json")


def test_trending_defaults_to_12_and_needs_no_models(
    store: StoreData, catalogue: Catalogue
) -> None:
    # No models loaded: trending still works, it only needs the popular list.
    state = ServingState(store=store, catalogue=catalogue, model_status=ModelStatus.FAILED)
    body = TestClient(create_app(state), headers=API_HEADERS).get("/v1/products/trending").json()
    assert len(body["items"]) == min(12, len(_best_sellers(store, catalogue)))


def test_trending_leaves_out_products_the_catalogue_cant_show(
    store: StoreData, catalogue: Catalogue
) -> None:
    best = _best_sellers(store, catalogue)
    smaller = {pid: card for pid, card in catalogue.items() if pid != best[0][0]}
    state = ServingState(store=store, catalogue=smaller)
    items = (
        TestClient(create_app(state), headers=API_HEADERS)
        .get("/v1/products/trending", params={"k": 3})
        .json()["items"]
    )
    assert [i["product"]["id"] for i in items] == [pid for pid, _ in best[1:4]]


@pytest.mark.parametrize("missing", ["store", "catalogue"])
def test_trending_before_the_data_is_read_is_503(
    store: StoreData, catalogue: Catalogue, missing: str
) -> None:
    state = ServingState(store=store, catalogue=catalogue)
    setattr(state, missing, None)
    response = TestClient(create_app(state), headers=API_HEADERS).get("/v1/products/trending")
    assert response.status_code == 503
    assert "not ready" in response.json()["detail"]
