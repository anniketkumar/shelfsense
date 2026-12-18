"""The catalogue queries (``serving/catalogue.py``) against a real MySQL.

Skipped without ``SHELFSENSE_TEST_DATABASE_URL`` (see ``conftest.py``).

Besides the answers, ``EXPLAIN`` checks *how* MySQL finds them: from an index, and
without sorting the matching rows (``Using filesort``). That needs enough rows for MySQL's
planner to care, so the database gets 3,000 products in 7 categories, one of them with
40% of the products (like "Garment Upper body" in the H&M data).
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, insert, text

from shelfsense.db.models import Customer
from shelfsense.db.models import Product as ProductRow
from shelfsense.serving.app import Services, create_app
from shelfsense.serving.catalogue import CatalogueDB, ProductQuery
from shelfsense.serving.state import ModelStatus, ServingState

# Every /v1 route needs the API key (given to the state below).
API_KEY = "test-api-key"
API_HEADERS = {"X-API-Key": API_KEY}

N_PRODUCTS = 3000
DAY0 = dt.datetime(2018, 9, 20)
NAMES = ["Knit sweater", "Strap top", "Skinny jeans", "Jade HW jeans", "Knitted cardigan"]


def _category(i: int) -> str:
    # 40% in the big category, the rest spread over 5 smaller ones.
    return "Garment Upper body" if i % 5 < 2 else f"Category {i % 5}{i % 2}"


@pytest.fixture
def db(migrated: Engine) -> Engine:
    with migrated.begin() as connection:
        connection.execute(
            insert(ProductRow),
            [
                {
                    "id": f"{i:010d}",
                    "name": NAMES[i % len(NAMES)],
                    "category": _category(i),
                    "colour": "Black",
                    "price": Decimal("9.99"),
                    "image_url": None,
                    # Several products per day, so ties on the date are common.
                    "created_at": DAY0 + dt.timedelta(days=i // 7),
                }
                for i in range(N_PRODUCTS)
            ],
        )
        connection.execute(
            insert(Customer),
            [
                {"id": "c-b", "display_name": "Mira (loves Knitwear)", "is_demo": True,
                 "age_bucket": None, "segment": None},
                {"id": "c-a", "display_name": "Aiko (loves Shoes)", "is_demo": True,
                 "age_bucket": "25-34", "segment": "s1"},
                {"id": "c-c", "display_name": None, "is_demo": False,
                 "age_bucket": None, "segment": None},
                {"id": "c-d", "display_name": "No longer demo", "is_demo": False,
                 "age_bucket": None, "segment": None},
            ],
        )  # fmt: skip
        # Fresh statistics, as a database that has been running a while would have.
        connection.execute(text("ANALYZE TABLE products, customers"))
    return migrated


def _all_ids(catalogue: CatalogueDB, **filters: Any) -> list[str]:
    ids, page = [], 1
    while True:
        results = catalogue.list_products(ProductQuery(page=page, page_size=100, **filters))
        ids += [p.id for p in results.items]
        if not results.items:
            return ids
        page += 1


# ------------------------------------------------------------------ answers


def test_a_category_newest_first_in_pages(db: Engine) -> None:
    catalogue = CatalogueDB(db)
    first = catalogue.list_products(ProductQuery(category="Garment Upper body", page_size=5))
    expected_total = sum(_category(i) == "Garment Upper body" for i in range(N_PRODUCTS))
    assert first.total == expected_total == 1200
    assert all(p.category == "Garment Upper body" for p in first.items)
    newest_first = [p.created_at for p in first.items]
    assert newest_first == sorted(newest_first, reverse=True)
    assert first.items[0].created_at.tzinfo is not None  # sent as UTC

    # Every product exactly once across the pages, even with equal dates.
    ids = _all_ids(catalogue, category="Garment Upper body")
    assert len(ids) == len(set(ids)) == expected_total


def test_no_filter_lists_everything(db: Engine) -> None:
    catalogue = CatalogueDB(db)
    assert catalogue.list_products(ProductQuery()).total == N_PRODUCTS
    assert len(catalogue.list_products(ProductQuery()).items) == 24


def test_search_finds_every_word_as_a_prefix(db: Engine) -> None:
    catalogue = CatalogueDB(db)
    knit = catalogue.list_products(ProductQuery(q="knit"))
    assert knit.total == 1200  # "Knit sweater" and "Knitted cardigan"
    assert {p.name for p in knit.items} == {"Knit sweater", "Knitted cardigan"}
    both = catalogue.list_products(ProductQuery(q="KNIT swe"))
    assert both.total == 600 and {p.name for p in both.items} == {"Knit sweater"}
    in_category = catalogue.list_products(ProductQuery(q="strap", category="Garment Upper body"))
    assert in_category.total == 600
    assert {(p.name, p.category) for p in in_category.items} == {
        ("Strap top", "Garment Upper body")
    }
    assert (
        catalogue.list_products(ProductQuery(q="jeans", category="Garment Upper body")).total == 0
    )


@pytest.mark.parametrize("q", ["the", "zzzz", '"knit', "knit -sweater", "+(", "a*"])
def test_odd_search_text_never_breaks(db: Engine, q: str) -> None:
    results = CatalogueDB(db).list_products(ProductQuery(q=q))
    assert results.total >= 0  # no SQL error


def test_operators_in_search_text_are_ignored(db: Engine) -> None:
    # "-sweater" would mean "without sweater" to MySQL; here it is just a word.
    results = CatalogueDB(db).list_products(ProductQuery(q="knit -sweater"))
    assert {p.name for p in results.items} == {"Knit sweater"}


def test_get_product(db: Engine) -> None:
    catalogue = CatalogueDB(db)
    product = catalogue.get_product("0000000007")
    assert product is not None
    assert product.name == NAMES[7 % len(NAMES)] and product.price == 9.99
    assert product.created_at == (DAY0 + dt.timedelta(days=1)).replace(tzinfo=dt.UTC)
    assert catalogue.get_product("nope") is None


def test_demo_customers_by_name(db: Engine) -> None:
    customers = CatalogueDB(db).demo_customers()
    assert [(c.id, c.display_name) for c in customers] == [
        ("c-a", "Aiko (loves Shoes)"),
        ("c-b", "Mira (loves Knitwear)"),
    ]
    assert customers[0].age_bucket == "25-34" and customers[0].segment == "s1"


# ------------------------------------------------------------------ how MySQL finds them


def _explain(engine: Engine, statement: Any) -> list[dict[str, Any]]:
    sql = statement.compile(engine, compile_kwargs={"literal_binds": True})
    with engine.connect() as connection:
        return [dict(row._mapping) for row in connection.execute(text(f"EXPLAIN {sql}"))]


@pytest.mark.parametrize("category", ["Garment Upper body", "Category 30"])
@pytest.mark.parametrize("page", [1, 5])
def test_the_category_filter_reads_one_index_without_sorting(
    db: Engine, category: str, page: int
) -> None:
    statement = CatalogueDB(db).products_select(ProductQuery(category=category, page=page))
    (plan,) = _explain(db, statement)
    assert plan["key"] == "ix_products_category_created_at", plan
    assert plan["type"] == "ref", plan  # only this category's rows, found by the index
    assert "filesort" not in (plan["Extra"] or ""), plan


def test_search_uses_the_full_text_index(db: Engine) -> None:
    (plan,) = _explain(db, CatalogueDB(db).products_select(ProductQuery(q="knit")))
    assert plan["key"] == "ix_products_name_fulltext", plan
    assert plan["type"] == "fulltext", plan


# ------------------------------------------------------------------ through the API


def test_the_routes_against_mysql(db: Engine) -> None:
    state = ServingState(model_status=ModelStatus.FAILED, api_key=API_KEY)  # no models needed
    app = create_app(state, services=Services(catalogue_db=CatalogueDB(db)))
    with TestClient(app, headers=API_HEADERS) as client:
        page = client.get("/v1/products", params={"category": "Category 30", "page_size": 2})
        assert page.status_code == 200
        assert page.json()["total"] == 300 and len(page.json()["items"]) == 2
        product = client.get(f"/v1/products/{page.json()['items'][0]['id']}")
        assert product.status_code == 200 and product.json()["category"] == "Category 30"
        assert client.get("/v1/products/nope").status_code == 404
        demo = client.get("/v1/customers/demo").json()["customers"]
        assert [c["id"] for c in demo] == ["c-a", "c-b"]
