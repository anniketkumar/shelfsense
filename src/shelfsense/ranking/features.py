"""Cross features: numbers that describe one (customer, candidate article) **pair**.

The user table describes the customer and the item table describes the article
(:mod:`shelfsense.data.features`). The ranker also needs to know how well the two fit
together. These are the *cross* features added to every candidate row:

=================================  ===================================================
Column                             Meaning
=================================  ===================================================
``tt_score``                       the two-tower score (dot product of the customer
                                   and article vectors, -1 .. 1; bigger = closer)
``tt_rank``                        the candidate's place in the retriever's list
                                   (1 = closest)
``aff_match``                      category match: the share of the customer's past
                                   units that were in this article's product group
                                   (0 .. 1; 0 for customers without history)
``price_delta``                    article price minus the customer's average price
                                   paid (negative = cheaper than they usually buy)
``price_ratio``                    article price divided by the customer's average
``user_item_units``                how many units of **this exact article** the
                                   customer bought before (0 = never)
``days_since_user_item_purchase``  days from their last purchase of this article to the
                                   first day of the target week (empty = never)
=================================  ===================================================

"Item recency" (how new the article is, and how long since it last sold) is already
in the item table as ``days_since_first_sale`` and ``days_since_last_sale``.

Everything here is computed from the feature snapshot and from transactions on or
before its ``as_of`` day, never from the target week. The same functions will build
the features at serving time (#44), so training and serving can't drift apart.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Final

import polars as pl

from shelfsense.data.features import OTHER_GROUP, affinity_column
from shelfsense.data.split import DATE_COLUMN

USER_ID: Final = "customer_id"
ITEM_ID: Final = "article_id"

CROSS_FEATURES: Final = (
    "tt_score",
    "tt_rank",
    "aff_match",
    "price_delta",
    "price_ratio",
    "user_item_units",
    "days_since_user_item_purchase",
)


def user_item_history(hist: pl.LazyFrame, customers: Sequence[str]) -> pl.DataFrame:
    """Per (customer, article) the customer bought before: units and last day.

    ``hist`` must already be cut at the snapshot's ``as_of`` day
    (:func:`shelfsense.data.features.history`). Only ``customers`` are kept, so the
    table stays small (the buyers of one week, not all 1.4 million customers).
    """
    wanted = pl.DataFrame({USER_ID: list(customers)}).lazy()
    return (
        hist.join(wanted, on=USER_ID, how="semi")
        .group_by(USER_ID, ITEM_ID)
        .agg(
            pl.col("quantity").cast(pl.UInt32).sum().alias("user_item_units"),
            pl.col(DATE_COLUMN).max().alias("user_item_last_day"),
        )
        .collect(engine="streaming")
    )


def _aff_match(groups: Sequence[str]) -> pl.Expr:
    """The ``aff_<group>`` column that matches the article's ``affinity_group``."""
    expr: pl.Expr = pl.col(affinity_column(OTHER_GROUP))
    for group in reversed(list(groups)):
        expr = (
            pl.when(pl.col("affinity_group") == group)
            .then(pl.col(affinity_column(group)))
            .otherwise(expr)
        )
    return expr.cast(pl.Float32)


def add_cross_features(
    candidates: pl.DataFrame,
    users: pl.DataFrame,
    items: pl.DataFrame,
    history: pl.DataFrame,
    groups: Sequence[str],
    target_start: dt.date,
) -> pl.DataFrame:
    """Join user + item features onto the candidates and add the cross features.

    Args:
        candidates: ``customer_id``, ``article_id``, ``tt_score``, ``tt_rank``.
        users: user feature table (one snapshot).
        items: item feature table (the same snapshot).
        history: :func:`user_item_history` of the same snapshot.
        groups: the snapshot's affinity groups (``features.json``).
        target_start: first day of the target week ("days since" are counted to it).

    Returns:
        One row per candidate, in the candidates' order: ids, the cross features,
        then every user feature, then every item feature.
    """
    user_columns = [c for c in users.columns if c != USER_ID]
    item_columns = [c for c in items.columns if c != ITEM_ID]
    # One lazy query (three joins + the select) instead of four eager steps: the same
    # result, but Polars plans and runs it once. That saves a few milliseconds on the
    # API's 200-row tables (#44).
    joined = (
        candidates.lazy()
        .join(users.lazy(), on=USER_ID, how="left", maintain_order="left")
        .join(items.lazy(), on=ITEM_ID, how="left", maintain_order="left")
        .join(history.lazy(), on=[USER_ID, ITEM_ID], how="left", maintain_order="left")
    )
    return joined.select(
        USER_ID,
        ITEM_ID,
        pl.col("tt_score").cast(pl.Float32),
        pl.col("tt_rank").cast(pl.UInt16),
        _aff_match(groups).alias("aff_match"),
        (pl.col("median_price") - pl.col("avg_price")).cast(pl.Float32).alias("price_delta"),
        (pl.col("median_price") / pl.col("avg_price")).cast(pl.Float32).alias("price_ratio"),
        pl.col("user_item_units").fill_null(0).cast(pl.UInt32),
        (pl.lit(target_start) - pl.col("user_item_last_day"))
        .dt.total_days()
        .cast(pl.Int32)
        .alias("days_since_user_item_purchase"),
        *user_columns,
        *item_columns,
    ).collect()
