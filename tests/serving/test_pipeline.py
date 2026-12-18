"""The recommendation pipeline (serving/pipeline.py) on real (tiny) models.

The most important test here is the first one: the ranker must get **exactly** the
numbers at serving time that it was trained on. If serving built a feature slightly
differently (another "days since" origin, a missing join, a different category code), the
ranker would still answer, just worse, and nothing would crash to tell us.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from pathlib import Path

import fakeredis
import numpy as np
import polars as pl
import pytest

from shelfsense.serving import feature_store as fs
from shelfsense.serving.catalogue import Catalogue
from shelfsense.serving.models import LoadedModels
from shelfsense.serving.pipeline import (
    FALLBACK_POLICY,
    PipelineTimeoutError,
    Recommender,
    popular_list,
)

K = 6


@pytest.fixture(scope="module")
def ranker_rows(processed_dir: Path) -> pl.DataFrame:
    """The ranker's training-format rows for the test week (``make ranker-dataset``)."""
    return pl.read_parquet(sorted((processed_dir / "ranker" / "test").glob("part-*.parquet")))


@pytest.fixture(scope="module")
def customers(
    ranker_rows: pl.DataFrame, store: fs.StoreData, redis_server: fakeredis.FakeServer
) -> dict[str, fs.CustomerFeatures]:
    """A few buyers of the test week, read back from Redis the way the route reads them."""
    client = fakeredis.FakeAsyncRedis(server=redis_server)
    found = {}
    for cid in ranker_rows["customer_id"].unique().sort().head(8).to_list():
        customer = asyncio.run(fs.read_customer(client, store.meta, cid))
        assert customer is not None
        found[cid] = customer
    return found


def test_the_ranker_sees_the_same_numbers_as_in_training(
    recommender: Recommender,
    customers: dict[str, fs.CustomerFeatures],
    ranker_rows: pl.DataFrame,
) -> None:
    spec = recommender.models.ranker_features
    for cid, customer in customers.items():
        vector = recommender._user_vector(customer)
        rows, tt_score = recommender.candidates(customer, vector)
        served = recommender._ranker_rows(customer, rows, tt_score)
        trained = ranker_rows.filter(pl.col("customer_id") == cid)
        # The same candidates, in the same order (FAISS Flat = the exact search used
        # to build the training data).
        assert served["article_id"].to_list() == trained["article_id"].to_list(), cid
        x_served, x_trained = spec.matrix(served), spec.matrix(trained)
        tt = spec.features.index("tt_score")
        np.testing.assert_allclose(x_served[:, tt], x_trained[:, tt], atol=1e-5)
        others = [j for j in range(len(spec.features)) if j != tt]
        np.testing.assert_array_equal(x_served[:, others], x_trained[:, others])


def test_a_known_customer_gets_k_ranked_articles(
    recommender: Recommender, customers: dict[str, fs.CustomerFeatures]
) -> None:
    customer = next(iter(customers.values()))
    result = recommender.recommend(customer, K)
    assert result.policy == recommender.models.policy_state["policy"] != FALLBACK_POLICY
    assert not result.cold_start
    assert result.versions == {"retriever": "1", "ranker": "1", "bandit_policy": "1"}
    ids = [s.product_id for s in result.slots]
    assert len(ids) == K == len(set(ids))
    assert [s.rank for s in result.slots] == list(range(1, K + 1))
    slate = int(recommender.models.policy_state["slate_size"])
    for slot in result.slots:
        assert 0 < slot.propensity <= 1 and 0 <= slot.score <= 1
    # After the bandit's slots, the order is fixed (probability 1, never exploration)
    # and follows the calibrated probability.
    fixed = result.slots[slate:]
    assert all(s.propensity == 1.0 and not s.is_exploration for s in fixed)
    assert [s.score for s in fixed] == sorted((s.score for s in fixed), reverse=True)


def test_a_new_visitor_gets_popular_articles_reranked(
    recommender: Recommender, store: fs.StoreData
) -> None:
    result = recommender.recommend(None, K)
    assert result.cold_start and result.policy != FALLBACK_POLICY
    popular = set(store.popular["article_id"].head(recommender.n_candidates).to_list())
    assert {s.product_id for s in result.slots} <= popular
    assert len(result.slots) == K


def test_asking_for_more_than_there_are_candidates_returns_them_all(
    recommender: Recommender, customers: dict[str, fs.CustomerFeatures]
) -> None:
    result = recommender.recommend(next(iter(customers.values())), 50)
    assert len(result.slots) == recommender.n_candidates


def test_articles_missing_from_the_catalogue_are_never_shown(
    models: LoadedModels,
    store: fs.StoreData,
    catalogue: Catalogue,
    customers: dict[str, fs.CustomerFeatures],
) -> None:
    customer = next(iter(customers.values()))
    full = Recommender(models, store, catalogue, 10).recommend(customer, 3)
    hidden = full.slots[0].product_id
    smaller = {k: v for k, v in catalogue.items() if k != hidden}
    again = Recommender(models, store, smaller, 10).recommend(customer, 3)
    assert hidden not in {s.product_id for s in again.slots}
    assert hidden not in {s.product_id for s in popular_list(store, 50, smaller).slots}


def test_a_store_that_does_not_fit_the_index_is_refused(
    models: LoadedModels, store: fs.StoreData, catalogue: Catalogue
) -> None:
    fewer = dataclasses.replace(store, items=store.items.head(store.items.height - 1))
    with pytest.raises(fs.FeatureStoreError, match="no item features"):
        Recommender(models, fewer, catalogue, 10)


def test_the_popular_fallback_uses_no_models(store: fs.StoreData, catalogue: Catalogue) -> None:
    result = popular_list(store, 4, catalogue)
    assert result.policy == FALLBACK_POLICY
    assert result.versions == {"retriever": None, "ranker": None, "bandit_policy": None}
    assert [s.product_id for s in result.slots] == store.popular["article_id"].head(4).to_list()
    assert all(s.propensity == 1.0 and not s.is_exploration for s in result.slots)


def test_a_passed_deadline_stops_the_pipeline_before_the_bandit(
    recommender: Recommender, customers: dict[str, fs.CustomerFeatures]
) -> None:
    customer = next(iter(customers.values()))

    def learnt() -> dict[str, bytes | str]:
        return {k: v for k, v in recommender.bandit.snapshot().items() if k != "saved_at"}

    before = learnt()
    with pytest.raises(PipelineTimeoutError, match="user_tower"):
        recommender.recommend(customer, K, deadline=time.perf_counter() - 1)
    # It stopped after the first stage: the bandit was never asked.
    assert learnt() == before
    # A deadline far away changes nothing.
    result = recommender.recommend(customer, K, deadline=time.perf_counter() + 60)
    assert len(result.slots) == K
