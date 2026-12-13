"""Tests for the cross features (shelfsense.ranking.features), on tiny hand-made tables."""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from shelfsense.ranking import features as rf

D = dt.date
GROUPS = ["Garment Upper body", "Shoes"]
TARGET = D(2020, 9, 9)


def users() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "customer_id": ["c1", "c2"],
            "avg_price": pl.Series([0.02, None], dtype=pl.Float32),
            "aff_garment_upper_body": pl.Series([0.5, 0.0], dtype=pl.Float32),
            "aff_shoes": pl.Series([0.3, 0.0], dtype=pl.Float32),
            "aff_other": pl.Series([0.2, 0.0], dtype=pl.Float32),
        }
    )


def items() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "article_id": ["a1", "a2", "a3"],
            "affinity_group": ["Garment Upper body", "Shoes", "other"],
            "median_price": pl.Series([0.03, 0.01, None], dtype=pl.Float32),
        }
    )


def candidates() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "customer_id": ["c1", "c1", "c1", "c2"],
            "article_id": ["a2", "a1", "a3", "a1"],
            "tt_score": [0.9, 0.8, 0.1, 0.5],
            "tt_rank": [1, 2, 3, 1],
        }
    )


def history_rows() -> pl.LazyFrame:
    return pl.DataFrame(
        {
            "t_dat": [D(2020, 9, 1), D(2020, 9, 8), D(2020, 8, 1), D(2020, 8, 1)],
            "customer_id": ["c1", "c1", "c1", "c9"],
            "article_id": ["a1", "a1", "a3", "a1"],
            "quantity": pl.Series([1, 2, 1, 5], dtype=pl.UInt16),
        }
    ).lazy()


def build() -> pl.DataFrame:
    hist = rf.user_item_history(history_rows(), ["c1", "c2"])
    return rf.add_cross_features(candidates(), users(), items(), hist, GROUPS, TARGET)


def test_user_item_history_keeps_only_the_wanted_customers() -> None:
    hist = rf.user_item_history(history_rows(), ["c1"]).sort("article_id")
    assert hist["customer_id"].to_list() == ["c1", "c1"]
    assert hist["user_item_units"].to_list() == [3, 1]
    assert hist["user_item_last_day"].to_list() == [D(2020, 9, 8), D(2020, 8, 1)]


def test_rows_keep_the_candidate_order() -> None:
    out = build()
    assert out["article_id"].to_list() == ["a2", "a1", "a3", "a1"]
    assert out.columns[:2] == ["customer_id", "article_id"]
    assert out.columns[2 : 2 + len(rf.CROSS_FEATURES)] == list(rf.CROSS_FEATURES)


def test_aff_match_picks_the_share_of_the_articles_group() -> None:
    # c1: Shoes 0.3, Garment Upper body 0.5, "other" 0.2. c2 has no history: 0.
    assert build()["aff_match"].to_list() == pytest.approx([0.3, 0.5, 0.2, 0.0])


def test_price_delta_and_ratio() -> None:
    out = build()
    assert out["price_delta"].to_list()[:2] == pytest.approx([-0.01, 0.01])
    assert out["price_ratio"].to_list()[:2] == pytest.approx([0.5, 1.5])
    # Unknown article price (a3) or customer average (c2): empty, not a made-up number.
    assert out["price_delta"].to_list()[2:] == [None, None]


def test_repeat_purchase_features() -> None:
    out = build()
    assert out["user_item_units"].to_list() == [0, 3, 1, 0]
    # Last bought on 2020-09-08 and 2020-08-01; target week starts 2020-09-09.
    assert out["days_since_user_item_purchase"].to_list() == [None, 1, 39, None]
