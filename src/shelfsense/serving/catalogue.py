"""The product cards the recommend endpoint puts next to each recommended article.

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

import logging
from typing import TYPE_CHECKING

from shelfsense.serving.schemas import ProductSummary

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
