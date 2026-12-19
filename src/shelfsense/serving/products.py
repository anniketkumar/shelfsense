"""The catalogue routes the storefront browses with.

=================================  ==============================  =====================
Route                              Answered from                   503 when
=================================  ==============================  =====================
``GET /v1/products``               MySQL, one page per request     MySQL down or slow
``GET /v1/products/trending``      the popular list in memory      not read yet
``GET /v1/products/{id}``          MySQL, by primary key           MySQL down or slow
``GET /v1/products/{id}/similar``  the item vectors in memory      models not loaded
``GET /v1/customers/demo``         MySQL (``is_demo`` customers)   MySQL down or slow
=================================  ==============================  =====================

"MySQL slow" means a query took longer than ``catalogue.timeout_ms``
(``configs/serving.yaml``). The queries themselves are in ``catalogue.py``
(:class:`~shelfsense.serving.catalogue.CatalogueDB`) and run in a worker thread, so a
slow query never holds up other requests.

Similar items need no database: the item tower's vectors and the product cards are
already in memory for recommendations (``pipeline.py``, ``catalogue.py``). They do need
the models, so while the models are loading (or if they failed to load) the route
answers 503.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Annotated, Any, TypeVar

from fastapi import APIRouter, HTTPException, Path, Query, status

from shelfsense.serving.catalogue import CatalogueQueries, ProductQuery
from shelfsense.serving.feature_store import ITEM_ID
from shelfsense.serving.health import State
from shelfsense.serving.schemas import (
    DemoCustomerList,
    Error,
    Product,
    ProductPage,
    SimilarItem,
    SimilarResponse,
    TrendingItem,
    TrendingResponse,
)
from shelfsense.serving.state import ServingState

logger = logging.getLogger(__name__)

router = APIRouter(tags=["catalogue"])

T = TypeVar("T")

PRODUCT_NOT_FOUND = "Product not found"
CATALOGUE_DOWN = "Catalogue temporarily unavailable"
TRENDING_NOT_READY = (
    "Trending products are not ready yet: the API has not read the popular list from "
    "Redis and the product cards from MySQL. Check /ready."
)
MODELS_NOT_READY = (
    "Similar items need the models, which are not loaded (still loading, or loading "
    "failed). Recommendations still work; check /ready."
)

# The same limits as ProductId in docs/openapi.yaml.
ProductIdPath = Annotated[
    str,
    Path(
        alias="id",
        description="The product id.",
        min_length=1,
        max_length=32,
        pattern=r"^[A-Za-z0-9_-]+$",
    ),
]

_UNAVAILABLE: dict[int | str, dict[str, Any]] = {
    status.HTTP_503_SERVICE_UNAVAILABLE: {"model": Error}
}
_NOT_FOUND: dict[int | str, dict[str, Any]] = {status.HTTP_404_NOT_FOUND: {"model": Error}}


async def _ask(state: ServingState, question: Callable[[CatalogueQueries], T]) -> T:
    """Run one catalogue query in a worker thread; any failure or timeout is a 503."""
    db = state.catalogue_db
    if db is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=CATALOGUE_DOWN)
    timeout_ms = state.catalogue_settings.timeout_ms
    try:
        return await asyncio.wait_for(asyncio.to_thread(question, db), timeout=timeout_ms / 1000)
    except TimeoutError:
        logger.warning("A catalogue query took longer than %g ms.", timeout_ms)
    except Exception:
        logger.exception("A catalogue query failed.")
    raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=CATALOGUE_DOWN)


@router.get(
    "/v1/products",
    operation_id="listProducts",
    summary="Browse or search the catalogue",
    responses=_UNAVAILABLE,
)
async def list_products(
    state: State,
    category: Annotated[
        str | None, Query(description="Only products in this category.", max_length=64)
    ] = None,
    q: Annotated[
        str | None,
        Query(description="Text search on the product name.", min_length=1, max_length=100),
    ] = None,
    page: Annotated[int, Query(description="Page number, starting at 1.", ge=1)] = 1,
    page_size: Annotated[int, Query(description="Products per page.", ge=1, le=100)] = 24,
) -> ProductPage:
    """Newest products first. `q` finds products whose name contains every word typed
    (each word may be the start of a longer one: `knit swe` finds "Knit sweater")."""
    query = ProductQuery(category=category, q=q, page=page, page_size=page_size)
    results = await _ask(state, lambda db: db.list_products(query))
    return ProductPage(items=results.items, page=page, page_size=page_size, total=results.total)


# Declared before /v1/products/{id}, or "trending" would be taken for a product id.
@router.get(
    "/v1/products/trending",
    operation_id="getTrendingProducts",
    summary="Get the store's best sellers",
    responses=_UNAVAILABLE,
)
async def trending_products(
    state: State,
    k: Annotated[int, Query(description="How many products to return.", ge=1, le=50)] = 12,
) -> TrendingResponse:
    """The popular list (best sellers of the popular window, best first), for the
    storefront's "Trending" row. No models, nothing logged."""
    store, catalogue = state.store, state.catalogue
    if store is None or catalogue is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=TRENDING_NOT_READY)
    items: list[TrendingItem] = []
    for article, units in store.popular.select(ITEM_ID, "units").iter_rows():
        if len(items) == k:
            break
        product = catalogue.get(str(article))
        if product is not None:
            items.append(TrendingItem(units=int(units), product=product))
    return TrendingResponse(items=items)


@router.get(
    "/v1/products/{id}",
    operation_id="getProduct",
    summary="Get one product",
    responses={**_NOT_FOUND, **_UNAVAILABLE},
)
async def get_product(product_id: ProductIdPath, state: State) -> Product:
    product = await _ask(state, lambda db: db.get_product(product_id))
    if product is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=PRODUCT_NOT_FOUND)
    return product


@router.get(
    "/v1/products/{id}/similar",
    operation_id="getSimilarProducts",
    summary="Get items similar to a product",
    responses={**_NOT_FOUND, **_UNAVAILABLE},
)
async def similar_products(
    product_id: ProductIdPath,
    state: State,
    k: Annotated[int, Query(description="How many similar items to return.", ge=1, le=50)] = 8,
) -> SimilarResponse:
    """Nearest neighbours of the product in the item tower's vector space."""
    catalogue, recommender = state.catalogue, state.recommender
    if catalogue is None or recommender is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=MODELS_NOT_READY)
    if product_id not in catalogue:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=PRODUCT_NOT_FOUND)
    found = await asyncio.to_thread(recommender.similar, product_id, k)
    # None: a product that never sold before the index was built has no vector, so
    # nothing can be called similar to it. The page just shows no "similar" row.
    items = [
        SimilarItem(score=score, product=catalogue[article])
        for article, score in (found or [])
        if article in catalogue
    ]
    return SimilarResponse(product_id=product_id, items=items)


@router.get(
    "/v1/customers/demo",
    operation_id="listDemoCustomers",
    summary="List the demo customers for the customer switcher",
    responses=_UNAVAILABLE,
)
async def demo_customers(state: State) -> DemoCustomerList:
    """Synthetic customers only. Display names are made up."""
    customers = await _ask(state, lambda db: db.demo_customers())
    return DemoCustomerList(customers=customers)
