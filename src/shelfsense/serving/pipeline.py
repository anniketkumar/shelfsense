"""One recommendation, start to finish: retrieve, rank, then let the bandit re-rank.

What :meth:`Recommender.recommend` does for one customer (design doc section 2.2)::

    customer features (from Redis)
      -> user tower                      the customer's vector (64 numbers)
      -> FAISS                           the n_candidates closest articles (200)
      -> cross features + ranker         a raw score for every candidate
      -> calibration                     "will buy" probability; sort, best first
      -> bandit (top n of the policy)    picks the first slate_size slots (3 of the top 20)
      -> the rest, by probability        fills the list up to k

A **new visitor** (no ``customer_id``, or one Redis knows nothing about) has no history to
search from, so their candidates are the popular list instead of FAISS (design section
6). Everything after that is the same: the ranker scores the popular articles for "a
customer with no purchases", and the bandit still picks the first slots, so even new
visitors see some exploration.

Training-serving consistency: the ranker's input rows are built by the same function
that built its training data (:func:`shelfsense.ranking.features.add_cross_features`),
from the same feature snapshot, and the bandit gets exactly the features
``make bandit-replay`` learned with (``[calibrated probability, article vector]`` with
the customer vector as context). ``tests/serving/test_pipeline.py`` checks the ranker
rows against the training rows number by number.

Everything here is plain, blocking Python. The route runs it in a worker thread so the
server keeps answering other requests meanwhile.
"""

from __future__ import annotations

import time
from collections.abc import Container
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import numpy.typing as npt
import polars as pl

from shelfsense.serving.feature_store import (
    ITEM_ID,
    USER_ID,
    CustomerFeatures,
    FeatureStoreError,
    StoreData,
    new_visitor,
)
from shelfsense.serving.live_bandit import LiveBandit, ShownItem

if TYPE_CHECKING:
    from shelfsense.serving.models import LoadedModels

FloatArray = npt.NDArray[np.float64]

#: The ``policy`` of a response served from the popular list instead of the models.
FALLBACK_POLICY: Final = "fallback:popular"


@dataclass(frozen=True)
class Slot:
    """One article in the returned list (``rank`` = list position, from 1)."""

    product_id: str
    rank: int
    score: float
    propensity: float
    is_exploration: bool


@dataclass(frozen=True)
class Recommendation:
    """What the pipeline returns for one request.

    Attributes:
        policy: the bandit policy's name (``linucb``), or :data:`FALLBACK_POLICY`.
        versions: registry version of each model used; ``None`` = not used.
        slots: the list, best first.
        cold_start: True if the candidates came from the popular list (new visitor).
        learnable: the shown items the bandit can learn from (it could have chosen
            them), with their bandit features; empty for the popular list.
        stage_seconds: how long each stage took (``user_tower``, ``retrieval``,
            ``ranker``, ``bandit``), for the Prometheus metrics; empty for the popular
            list.
    """

    policy: str
    versions: dict[str, str | None]
    slots: tuple[Slot, ...]
    cold_start: bool = False
    learnable: tuple[ShownItem, ...] = ()
    stage_seconds: dict[str, float] = field(default_factory=dict)


class PipelineTimeoutError(TimeoutError):
    """The request's deadline passed between two stages, so the rest was skipped."""


NO_MODELS: Final[dict[str, str | None]] = {
    "retriever": None,
    "ranker": None,
    "bandit_policy": None,
}


def popular_list(store: StoreData, k: int, available: Container[str]) -> Recommendation:
    """The fallback: the ``k`` best sellers (that are in the catalogue), no models used.

    ``score`` is the units sold in the popular window, ``propensity`` is 1 (nothing was
    left to chance) and nothing counts as exploration.
    """
    best = [
        (str(article), int(units))
        for article, units in store.popular.select(ITEM_ID, "units").iter_rows()
        if article in available
    ][:k]
    slots = tuple(
        Slot(article, rank, float(units), 1.0, False)
        for rank, (article, units) in enumerate(best, start=1)
    )
    return Recommendation(FALLBACK_POLICY, dict(NO_MODELS), slots)


class Recommender:
    """The loaded models plus the in-memory data they need, ready for requests.

    Built once, after the models are loaded and the feature store is read
    (:func:`shelfsense.serving.app` does it). Building it checks that the two fit: every
    article in the FAISS index must have item features, and the ranker's features must
    all be produced by the feature store's tables.

    Args:
        models: from :func:`shelfsense.serving.models.load_models`.
        store: from :func:`shelfsense.serving.feature_store.read_store`.
        available: ids of the articles the catalogue can show (others are skipped).
        n_candidates: articles the retriever hands to the ranker.
    """

    def __init__(
        self,
        models: LoadedModels,
        store: StoreData,
        available: Container[str],
        n_candidates: int,
    ) -> None:
        import torch

        self.models = models
        self.store = store
        self.available = available
        self.n_candidates = n_candidates
        state = models.policy_state
        self.policy_name = str(state["policy"])
        self.bandit_candidates = int(state["n_candidates"])
        self.versions: dict[str, str | None] = {
            "retriever": models.versions.get("retriever"),
            "ranker": models.versions.get("ranker"),
            "bandit_policy": models.versions.get("bandit-policy"),
        }
        # The bandit keeps learning from feedback, in its own copy of the policy; its
        # lock guards every use (random choices and learning are not thread-safe).
        self.bandit = LiveBandit(models.policy, self.versions["bandit_policy"] or "unknown")

        # Item features in FAISS row order, so "row i" means the same article everywhere.
        ids = pl.DataFrame({ITEM_ID: list(models.article_ids)})
        items = ids.join(store.items, on=ITEM_ID, how="left", maintain_order="left")
        missing = items.filter(pl.all_horizontal(pl.exclude(ITEM_ID).is_null())).height
        if items.height != len(models.article_ids) or missing:
            raise FeatureStoreError(
                f"{missing} article(s) in the FAISS index have no item features in Redis. "
                "Was `make load-redis` run on the snapshot the index was built from?"
            )
        self.items = items
        self.item_vectors = _index_vectors(models.index)
        self.in_catalogue = np.array([a in available for a in models.article_ids])
        position = {a: i for i, a in enumerate(models.article_ids)}
        self.row_of = position
        popular = [position[a] for a in store.popular[ITEM_ID].to_list() if a in position]
        self.popular_rows = np.array(
            [i for i in popular if self.in_catalogue[i]][:n_candidates], dtype=np.int64
        )

        visitor = new_visitor(store.meta)
        with torch.no_grad():
            self.visitor_vector = self._user_vector(visitor)
        self._check_columns(visitor)

    # ---------------------------------------------------------------- steps

    def _user_vector(self, customer: CustomerFeatures) -> npt.NDArray[np.float32]:
        import torch

        with torch.no_grad():
            tensor = self.models.retriever.user_vectors(
                self.models.encoder.users.encode(customer.user)
            )
        vector = np.ascontiguousarray(tensor.numpy(), dtype=np.float32)
        if not np.all(np.isfinite(vector)):
            raise FeatureStoreError("The retriever made a customer vector with NaN in it")
        return vector

    def _check_columns(self, visitor: CustomerFeatures) -> None:
        """Every column the ranker reads must come out of the feature tables."""
        rows = self._ranker_rows(visitor, np.arange(min(2, len(self.items))), np.zeros(2))
        missing = [c for c in self.models.ranker_features.features if c not in rows.columns]
        if missing:
            raise FeatureStoreError(
                f"The ranker reads {missing}, which the feature store does not have. "
                "Was `make load-redis` run with the features the ranker was trained on?"
            )

    def _ranker_rows(
        self, customer: CustomerFeatures, rows: npt.NDArray[np.int64], tt_score: Any
    ) -> pl.DataFrame:
        """The ranker's input for these candidates, built like its training data."""
        from shelfsense.ranking.features import add_cross_features

        candidates = pl.DataFrame(
            {
                USER_ID: [customer.customer_id] * len(rows),
                ITEM_ID: [self.models.article_ids[int(i)] for i in rows],
                "tt_score": np.asarray(tt_score[: len(rows)], dtype=np.float32),
                "tt_rank": np.arange(1, len(rows) + 1, dtype=np.uint16),
            }
        )
        return add_cross_features(
            candidates,
            customer.user,
            self.items[rows],
            customer.history,
            self.store.meta.groups,
            self.store.meta.target_start,
        )

    def candidates(
        self, customer: CustomerFeatures, vector: npt.NDArray[np.float32]
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
        """Index rows of the candidates and their two-tower scores, best first.

        Known customers: FAISS's ``n_candidates`` nearest articles. New visitors: the
        popular list, ordered by two-tower score so ``tt_rank`` means what it meant in
        training (1 = closest to the customer).
        """
        if customer.known:
            scores, rows = self.models.index.search(vector, self.n_candidates)
            keep = rows[0] >= 0
            return rows[0][keep].astype(np.int64), scores[0][keep].astype(np.float32)
        rows = self.popular_rows
        scores = (self.item_vectors[rows] @ vector[0].astype(np.float64)).astype(np.float32)
        order = np.argsort(-scores, kind="stable")
        return rows[order], scores[order]

    def score(
        self, customer: CustomerFeatures, rows: npt.NDArray[np.int64], tt_score: Any
    ) -> FloatArray:
        """Calibrated "will buy" probability of each candidate."""
        frame = self._ranker_rows(customer, rows, tt_score)
        x = self.models.ranker_features.matrix(frame)
        raw = np.asarray(self.models.ranker.predict(x, raw_score=True), dtype=np.float64)
        return np.asarray(self.models.calibration.predict(raw), dtype=np.float64)

    # ---------------------------------------------------------------- the request

    def recommend(
        self, customer: CustomerFeatures | None, k: int, deadline: float | None = None
    ) -> Recommendation:
        """The top ``k`` articles for ``customer`` (``None`` = a new visitor).

        ``deadline`` (a :func:`time.perf_counter` value): if it has passed when a stage
        ends, the rest is skipped with :class:`PipelineTimeoutError`. The route has
        already answered with the popular list by then, so finishing would only take
        CPU away from the requests still waiting (under heavy load that made every
        request late, #44). The bandit stage is never cut in half, so a skipped request
        changes nothing in the bandit.
        """
        from shelfsense.bandit.policies import Candidates

        stages: dict[str, float] = {}
        clock = time.perf_counter()

        def lap(stage: str) -> None:
            # Time since the last lap, for the per-stage latency metric.
            nonlocal clock
            now = time.perf_counter()
            stages[stage] = now - clock
            clock = now
            if deadline is not None and now > deadline and stage != "bandit":
                raise PipelineTimeoutError(f"Deadline passed after the {stage} stage")

        if customer is None:
            customer = new_visitor(self.store.meta)
        vector = self.visitor_vector if not customer.known else self._user_vector(customer)
        lap("user_tower")
        rows, tt_score = self.candidates(customer, vector)
        lap("retrieval")
        prob = self.score(customer, rows, tt_score)
        lap("ranker")
        # Articles the catalogue can't show are dropped only now, after the ranker saw
        # every candidate with its true place in the retriever's list.
        shown = self.in_catalogue[rows]
        rows, prob = rows[shown], prob[shown]
        if len(rows) == 0:
            raise FeatureStoreError("None of the candidates is in the catalogue")
        # Best probability first; ties keep the retriever's order (like the replay).
        order = np.argsort(-prob, kind="stable")
        rows, prob = rows[order], prob[order]

        top = min(self.bandit_candidates, len(rows))
        candidates = Candidates(
            item_ids=tuple(self.models.article_ids[int(i)] for i in rows[:top]),
            features=np.column_stack([prob[:top], self.item_vectors[rows[:top]]]),
            prior=prob[:top],
        )
        context = vector[0].astype(np.float64)
        with self.bandit.lock:
            slate = self.bandit.policy.select(context, candidates)

        picked = list(slate.indices)
        rest = [j for j in range(len(rows)) if j not in set(picked)]
        slots: list[Slot] = []
        for slot, j in enumerate(picked):
            slots.append(
                Slot(
                    self.models.article_ids[int(rows[j])],
                    slot + 1,
                    float(prob[j]),
                    float(slate.propensities[slot]),
                    bool(slate.explored[slot]),
                )
            )
        for j in rest[: max(0, k - len(slots))]:
            # After the bandit's slots the order is fixed: probability 1, no exploration.
            slots.append(
                Slot(self.models.article_ids[int(rows[j])], len(slots) + 1, float(prob[j]), 1.0,
                     False)
            )  # fmt: skip
        slots = slots[:k]
        # Shown items the bandit could have chosen (the first `top` by probability): what
        # it learns from when feedback comes (see live_bandit.py).
        shown_rows = [*picked, *rest[: max(0, k - len(picked))]][: len(slots)]
        learn = [j for j in shown_rows if j < top]
        x = self.bandit.policy.features(context, candidates.features[learn])
        learnable = tuple(
            ShownItem(candidates.item_ids[j], x[n], float(prob[j])) for n, j in enumerate(learn)
        )
        lap("bandit")
        return Recommendation(
            self.policy_name,
            dict(self.versions),
            tuple(slots),
            cold_start=not customer.known,
            learnable=learnable,
            stage_seconds=stages,
        )

    def similar(self, product_id: str, k: int) -> list[tuple[str, float]] | None:
        """The ``k`` articles closest to ``product_id`` in the item tower's space, most
        similar first, as ``(article id, score)``. ``None`` = the article is not in the
        FAISS index (it never sold before the index was built), so it has no vector.

        The score is the same inner product the retriever ranks with. Every article is
        compared (one matrix-vector product, about 1 ms for 105,542 articles of 64
        numbers **(guess, not measured)**), so the answer is exact whatever index type is
        used. The article itself and articles the catalogue can't show are left out.
        """
        row = self.row_of.get(product_id)
        if row is None:
            return None
        scores = (self.item_vectors @ self.item_vectors[row]).astype(np.float64)
        scores[~self.in_catalogue] = -np.inf
        scores[row] = -np.inf
        n = min(k, int(np.isfinite(scores).sum()))
        if n == 0:
            return []
        top = np.argpartition(-scores, n - 1)[:n]
        # Highest score first; equal scores in index order, so the answer never changes.
        top = top[np.lexsort((top, -scores[top]))]
        return [(self.models.article_ids[int(i)], float(scores[i])) for i in top]


def _index_vectors(index: Any) -> FloatArray:
    """Every article vector stored in the FAISS index, row ``i`` = article ``i``."""
    import faiss

    try:
        vectors = index.reconstruct_n(0, int(index.ntotal))
    except RuntimeError:
        # IVF indexes can only give vectors back after a lookup table is built.
        faiss.extract_index_ivf(index).make_direct_map()
        vectors = index.reconstruct_n(0, int(index.ntotal))
    return np.asarray(vectors, dtype=np.float64)
