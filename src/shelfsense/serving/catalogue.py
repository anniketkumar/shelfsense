"""The catalogue: product cards for recommendations, and the MySQL queries behind the
storefront's product and demo-customer routes.

Two different ways of reading the ``products`` table live here:

1. :func:`load_catalogue`, the **cards in memory** (below), for ``POST /v1/recommend``
   and ``GET /v1/products/{id}/similar``.
2. :class:`CatalogueDB`, **a query per request**, for browsing and search
   (``GET /v1/products``), the product page (``GET /v1/products/{id}``) and the
   customer switcher (``GET /v1/customers/demo``). Those need filters, text search,
   pages and fields the cards don't hold (colour, date added), which is what a database
   is good at. If MySQL is down, only these routes answer 503; recommendations go on.

Product cards in memory
-----------------------

Each item in a ``POST /v1/recommend`` answer carries a short ``product`` card (name,
category, price, image) so the storefront can draw the row without asking again. The
cards come from the ``products`` table in MySQL (``make seed-db``).

Reading MySQL on every request would add a database round trip to the latency budget,
and the design doc says recommendations must keep working while MySQL is down (section
8). So the API reads every card **once at startup** and keeps them in memory (about 100
bytes each, roughly 15 MB for the 105,542 H&M articles **(guess, not measured)**).
Articles without a card are never recommended, because the storefront could not show
them.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol

from shelfsense.serving.schemas import DemoCustomer, Product, ProductSummary

if TYPE_CHECKING:
    from sqlalchemy import Engine

logger = logging.getLogger(__name__)

Catalogue = dict[str, ProductSummary]


def load_catalogue(engine: Engine) -> Catalogue:
    """Every product card in the ``products`` table, by product id."""
    from sqlalchemy import select

    from shelfsense.db.models import Product

    query = select(Product.id, Product.name, Product.category, Product.price, Product.image_url)
    with engine.connect() as connection:
        rows = connection.execute(query).all()
    cards = {
        str(row.id): ProductSummary(
            id=row.id,
            name=row.name,
            category=row.category,
            price=float(row.price),
            image_url=row.image_url,
        )
        for row in rows
    }
    logger.info("Read %s product cards from MySQL.", f"{len(cards):,}")
    return cards


# ------------------------------------------------------------------ queries per request


@dataclass(frozen=True)
class ProductQuery:
    """What ``GET /v1/products`` asks for: an optional category and search text, and
    which page (``page`` counts from 1)."""

    category: str | None = None
    q: str | None = None
    page: int = 1
    page_size: int = 24


@dataclass(frozen=True)
class ProductResults:
    """One page of products, and how many match across all pages."""

    items: list[Product]
    total: int


class CatalogueQueries(Protocol):
    """The catalogue questions the routes ask. :class:`CatalogueDB` answers them from
    MySQL; tests pass a stand-in. Every method blocks (the routes run them in a worker
    thread) and raises if the database can't be asked."""

    def list_products(self, query: ProductQuery) -> ProductResults: ...

    def get_product(self, product_id: str) -> Product | None: ...

    def demo_customers(self) -> list[DemoCustomer]: ...


# MySQL's built-in list of words its full-text index leaves out
# (INFORMATION_SCHEMA.INNODB_FT_DEFAULT_STOPWORD). A search that *requires* one of them
# finds nothing, so they are dropped from the search text instead.
STOPWORDS: Final = frozenset(
    {
        "a",
        "about",
        "an",
        "are",
        "as",
        "at",
        "be",
        "by",
        "com",
        "de",
        "en",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "la",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "und",
        "was",
        "what",
        "when",
        "where",
        "who",
        "will",
        "with",
        "www",
    }
)

_WORD = re.compile(r"\w+")


def search_terms(q: str) -> str | None:
    """Turn what the shopper typed into a MySQL full-text search, or ``None`` if nothing
    searchable is left.

    Each word becomes ``+word*``: ``+`` = the name must contain it, ``*`` = it may be
    the start of a longer word, so ``"knit swe"`` finds "Knit sweater" while typing.
    Everything that is not a letter or digit is dropped, so a shopper can't type the
    search engine's own operators (``-``, ``"``, ``(``, ...). Stopwords are dropped too
    (see :data:`STOPWORDS`).

    One limit of MySQL's index: words in product names shorter than 3 letters (like
    "HW") are not indexed, so searching for them finds nothing.
    """
    words = [w.lower() for w in _WORD.findall(q)]
    kept = [w for w in words if w not in STOPWORDS and w != "_"]
    if not kept:
        return None
    return " ".join(f"+{w}*" for w in kept)


def _utc(value: dt.datetime) -> dt.datetime:
    """MySQL keeps UTC times without a time zone; the API sends them with one."""
    return value.replace(tzinfo=dt.UTC) if value.tzinfo is None else value


def _product(row: Any) -> Product:
    return Product(
        id=row.id,
        name=row.name,
        category=row.category,
        price=float(row.price),
        image_url=row.image_url,
        colour=row.colour,
        created_at=_utc(row.created_at),
    )


class CatalogueDB:
    """The catalogue routes' questions, answered by MySQL with one or two small queries.

    Every query is built so MySQL can answer it from an index instead of reading all
    105,542 products (``tests/db/test_catalogue_mysql.py`` checks the category filter and
    the search with ``EXPLAIN``):

    ==========================  =========================================================
    Question                    Index used
    ==========================  =========================================================
    a category, newest first    ``ix_products_category_created_at`` (category, created_at)
    everything, newest first    ``ix_products_created_at``
    search text                 ``ix_products_name_fulltext`` (MATCH ... AGAINST)
    one product                 the primary key
    the demo customers          ``ix_customers_is_demo``
    ==========================  =========================================================

    One known cost: pages are found with ``OFFSET``, so a deep page (say page 100 of
    everything) makes MySQL step over all the rows before it. On 105,542 made-up rows,
    page 1 of everything read 24 rows from the date index, but page 100 sorted the whole
    table. The storefront shows a few pages at most, so this is left as it is.

    Products are listed **newest first** (``created_at``, the day the product first
    sold), then by id, so the order never changes between pages. With search text,
    they are listed in the same order (not by how well they match).
    """

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def products_select(self, query: ProductQuery) -> Any:
        """The ``SELECT`` for one page (``None`` = the search text can't match anything).
        Public so the tests can ``EXPLAIN`` it."""

        from shelfsense.db.models import Product as ProductRow

        statement = self._filtered(_product_columns(), query)
        if statement is None:
            return None
        return (
            statement.order_by(ProductRow.created_at.desc(), ProductRow.id.desc())
            .limit(query.page_size)
            .offset((query.page - 1) * query.page_size)
        )

    @staticmethod
    def _filtered(statement: Any, query: ProductQuery) -> Any:
        from sqlalchemy import text

        from shelfsense.db.models import Product as ProductRow

        if query.category is not None:
            statement = statement.where(ProductRow.category == query.category)
        if query.q is not None:
            terms = search_terms(query.q)
            if terms is None:
                return None
            # The search text is sent as a bound parameter (:terms), never pasted into
            # the SQL, so it can't change the query.
            statement = statement.where(
                text("MATCH (products.name) AGAINST (:terms IN BOOLEAN MODE)").bindparams(
                    terms=terms
                )
            )
        return statement

    def list_products(self, query: ProductQuery) -> ProductResults:
        from sqlalchemy import func, select

        page = self.products_select(query)
        if page is None:
            return ProductResults(items=[], total=0)
        count = self._filtered(select(func.count()).select_from(_products_table()), query)
        assert count is not None  # the same filters just worked for `page`
        with self.engine.connect() as connection:
            total = int(connection.execute(count).scalar_one())
            rows = connection.execute(page).all() if total else []
        return ProductResults(items=[_product(row) for row in rows], total=total)

    def get_product(self, product_id: str) -> Product | None:
        from shelfsense.db.models import Product as ProductRow

        with self.engine.connect() as connection:
            row = connection.execute(
                _product_columns().where(ProductRow.id == product_id)
            ).one_or_none()
        if row is None:
            return None
        return _product(row)

    def demo_customers(self) -> list[DemoCustomer]:
        from sqlalchemy import select, true

        from shelfsense.db.models import Customer

        query = (
            select(Customer.id, Customer.display_name, Customer.segment, Customer.age_bucket)
            .where(Customer.is_demo == true(), Customer.display_name.is_not(None))
            .order_by(Customer.display_name, Customer.id)
        )
        with self.engine.connect() as connection:
            rows = connection.execute(query).all()
        return [
            DemoCustomer(
                id=row.id,
                display_name=row.display_name,
                segment=row.segment,
                age_bucket=row.age_bucket,
            )
            for row in rows
        ]


def _product_columns() -> Any:
    """``SELECT`` the columns of :class:`~shelfsense.serving.schemas.Product`."""
    from sqlalchemy import select

    from shelfsense.db.models import Product as ProductRow

    return select(
        ProductRow.id,
        ProductRow.name,
        ProductRow.category,
        ProductRow.price,
        ProductRow.image_url,
        ProductRow.colour,
        ProductRow.created_at,
    )


def _products_table() -> Any:
    from shelfsense.db.models import Product as ProductRow

    return ProductRow.__table__
