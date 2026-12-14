"""Run the bandit on top of the ShelfSense ranker and estimate what it is worth, offline.

The question
------------
The ranker (``ranker@staging``) puts the 12 articles it believes in most on a customer's
page. The bandit (:mod:`shelfsense.bandit.policies`) may change the **first few slots**
(``slate_size``, 3 by default): it picks them from the ranker's top ``n_candidates``
(20), mostly trusting the ranker but sometimes trying something it is unsure about, so
it keeps learning. Is that worth it, compared with simply showing the ranker's top 3?

What the bandit sees
--------------------
* **Prior** (the "reward model"): the ranker's *calibrated* "will buy" probability of
  each candidate (``ranker_calibration.json``, #26). The bandit's guess is
  ``prior + θ · x`` and it only learns the correction θ, so before any feedback it ranks
  exactly like the ranker (:class:`~shelfsense.bandit.policies.Candidates`).
* **Features** ``x`` of a (customer, article) pair: a constant 1, the calibrated
  probability, and the element-wise product of the customer's and the article's
  two-tower vectors (``retriever@staging``, 64 numbers each). The products are the parts
  that add up to the two-tower score, so the bandit can re-weigh them per dimension.
  Every column except the constant is standardised with the mean and spread of the
  learning week (:class:`ProductFeatures`).

Where the rewards come from (a simulation on real data)
-------------------------------------------------------
Nobody ever saw a ShelfSense page, so there are no real clicks. Instead, a shown article
gets reward 1 if the customer **really bought it** in that week (H&M transactions), else
0. Because we know this for *every* candidate, not just the shown ones, we can compute
the exact value of any policy on a week: the expected number of purchases it puts in the
first slots (**full-information replay**). Real life would differ: a purchase made
on H&M's own site is not a click on our page, and showing an article could change
whether it is bought. This is the usual "supervised data turned into a bandit problem"
set-up, and the report says so.

Steps (:func:`run_replay`)
--------------------------
1. **Tune** (val week only). For every policy and setting in ``configs/bandit.yaml`` and
   every seed: shuffle the val customers, let the policy learn on the first 75 % one
   customer at a time (it only gets the reward of the articles it showed: real bandit
   feedback), freeze it, and measure its exact value on the other 25 %. The best mean
   over seeds wins for each policy.
2. **Learn** each policy's best setting on the whole val week (per seed), then freeze it.
3. **Replay on the test week** (never used before): the exact value of the ranker-only
   policy and of each frozen bandit, with a 95 % bootstrap interval over customers.
4. **Off-policy estimate on the test week**, the way it would be done with real logs:
   a *logging* policy (the ranker with ε-exploration, ``logging_epsilon``) serves every
   test customer, and its slates are written to an impression log (#29) with their
   propensities. From that log alone, IPS, SNIPS, DM and DR (#30) estimate each policy's
   value, and DR the difference "bandit - ranker-only", with bootstrap intervals. Since
   step 3 knows the true answer, we can see how close the estimates come.
5. **Register** the policy with the best tuned val score (seed 0's state) as
   ``bandit-policy@staging``.

Slates and off-policy estimates
-------------------------------
The estimators of :mod:`shelfsense.ope.estimators` judge one action per round. Here one
request shows ``slate_size`` articles. Because the reward of an article (bought or not)
does not depend on the slot it is shown in, a policy's value is
``Σ_a P(a is shown) · reward(a)``, so each shown article becomes one row whose
"propensity" is the logging policy's chance of showing it at all (divided by
``slate_size`` so every row's probabilities add up to 1), and the estimate is multiplied
back by ``slate_size`` (:func:`ope_rows`). The bootstrap resamples whole requests, never
single slots, because the slots of one request are not independent.

Every number is "purchases in the first ``slate_size`` slots per request". Spread over
seeds is the sample standard deviation.
"""

from __future__ import annotations

import datetime as dt
import itertools
import json
import logging
import math
import os
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import numpy.typing as npt
import polars as pl
import yaml

from shelfsense.bandit import DEFAULT_CONFIG, BanditError
from shelfsense.bandit.policies import (
    POLICIES,
    BanditPolicy,
    Candidates,
    EpsilonGreedy,
    FloatArray,
    LinearThompsonSampling,
    LinUCB,
    Slate,
    make_policy,
)
from shelfsense.data.ingest import peak_memory_mb
from shelfsense.ope.estimators import LoggedData

if TYPE_CHECKING:
    import lightgbm as lgb
    import torch

    from shelfsense.ranking.calibrate import Calibration
    from shelfsense.ranking.train import FeatureSpec
    from shelfsense.retrieval.encoding import FeatureEncoder
    from shelfsense.retrieval.model import TwoTowerModel

logger = logging.getLogger(__name__)

IntArray = npt.NDArray[np.int64]
StrArray = npt.NDArray[np.str_]

DEFAULT_REPORT: Final = Path("data/reports/bandit_replay.json")
DEFAULT_PLOT: Final = Path("data/reports/bandit_replay.png")
DEFAULT_LOG_DIR: Final = Path("data/logs/bandit_replay")
BANDIT_FOLDER: Final = "bandit"
RANKER_ONLY: Final = "ranker_only"
LOGGING_POLICY: Final = "ranker_epsilon"
ESTIMATORS: Final = ("ips", "snips", "dm", "dr")
POLICY_FILE: Final = "bandit_policy.json"
MODEL_ARTIFACT: Final = "model"

#: Chart and report labels.
LABELS: Final[dict[str, str]] = {
    RANKER_ONLY: "ranker only",
    "epsilon_greedy": "ε-greedy",
    "linucb": "LinUCB",
    "linear_ts": "Linear TS",
}


# ------------------------------------------------------------------ settings


@dataclass(frozen=True)
class ReplayConfig:
    """The ``replay:`` section of ``configs/bandit.yaml`` (see the comments there)."""

    learn_split: str = "val"
    eval_split: str = "test"
    n_candidates: int = 20
    slate_size: int = 3
    tune_share: float = 0.25
    seeds: tuple[int, ...] = (0, 1, 2)
    l2: float = 1.0
    grid: Mapping[str, tuple[Mapping[str, float], ...]] = field(
        default_factory=lambda: {
            "epsilon_greedy": tuple({"epsilon": e} for e in (0.0, 0.01, 0.05, 0.1)),
            "linucb": tuple({"alpha": a} for a in (0.001, 0.01, 0.1, 1.0)),
            "linear_ts": tuple({"v": v} for v in (0.001, 0.01, 0.1, 0.5)),
        }
    )
    propensity_samples: int = 100
    inclusion_draws: int = 200
    logging_epsilon: float = 0.2
    bootstrap: int = 1000
    level: float = 0.95
    batch_requests: int = 2000
    max_requests: int | None = None
    feature_stats_requests: int = 20000
    device: str = "auto"
    batch_size: int = 1024
    ranker_name: str = "ranker"
    ranker_alias: str = "staging"
    retriever_name: str = "retriever"
    retriever_alias: str = "staging"
    experiment: str = "bandit"
    model_name: str = "bandit-policy"
    alias: str = "staging"

    def __post_init__(self) -> None:
        if self.learn_split == self.eval_split:
            raise BanditError("learn_split and eval_split must be different weeks")
        if self.slate_size < 1 or self.n_candidates <= self.slate_size:
            raise BanditError("Need 1 <= slate_size < n_candidates")
        if math.perm(self.n_candidates, self.slate_size) > 2_000_000:
            raise BanditError("slate_size is too large for the exact ε-greedy probabilities")
        if not 0.0 < self.tune_share < 1.0:
            raise BanditError(f"tune_share must be between 0 and 1, got {self.tune_share}")
        if not self.seeds:
            raise BanditError("Give at least one seed")
        if not 0.0 < self.logging_epsilon <= 1.0:
            raise BanditError(
                "logging_epsilon must be above 0 (or some articles could never be logged, "
                f"and off-policy estimates would be impossible), got {self.logging_epsilon}"
            )
        if self.bootstrap < 100 or not 0.0 < self.level < 1.0:
            raise BanditError("bootstrap must be at least 100 and level between 0 and 1")
        if not self.grid:
            raise BanditError("grid must list at least one policy")
        for name, settings in self.grid.items():
            if name not in POLICIES:
                raise BanditError(
                    f"Unknown policy {name!r} in grid; choose from {sorted(POLICIES)}"
                )
            if not settings:
                raise BanditError(f"grid.{name} needs at least one setting")
        if min(self.propensity_samples, self.inclusion_draws, self.batch_requests) < 1:
            raise BanditError("propensity_samples, inclusion_draws, batch_requests must be >= 1")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ReplayConfig:
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(raw) - known
        if unknown:
            raise BanditError(f"Unknown replay settings: {sorted(unknown)}")
        values = dict(raw)
        if "seeds" in values:
            values["seeds"] = tuple(int(s) for s in values["seeds"])
        if "grid" in values:
            values["grid"] = {
                str(name): tuple({str(k): float(v) for k, v in s.items()} for s in settings)
                for name, settings in values["grid"].items()
            }
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["grid"] = {k: [dict(s) for s in v] for k, v in self.grid.items()}
        data["seeds"] = list(self.seeds)
        return data


def load_replay_config(path: Path = DEFAULT_CONFIG) -> ReplayConfig:
    """Read the ``replay:`` section of ``configs/bandit.yaml``."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = raw.get("replay")
    if not isinstance(section, Mapping):
        raise BanditError(f"{path} has no 'replay:' section")
    return ReplayConfig.from_mapping(section)


# ------------------------------------------------------------------ one week of requests


@dataclass(frozen=True)
class BanditWeek:
    """Every buyer of one week with the ranker's top candidates, best first.

    Attributes:
        split: ``val`` or ``test``.
        customer_ids: one per request, shape ``(n,)``.
        article_ids: every article that appears as a candidate, shape ``(m,)``.
        candidates: positions in ``article_ids``, shape ``(n, N)``; column 0 is the
            article with the highest calibrated probability.
        prob: calibrated "will buy" probability of each candidate, shape ``(n, N)``.
        label: 1.0 if the customer bought it that week, else 0.0, shape ``(n, N)``.
        user_vectors: two-tower customer vectors, shape ``(n, D)``.
        item_vectors: two-tower article vectors, shape ``(m, D)``.
    """

    split: str
    customer_ids: StrArray
    article_ids: StrArray
    candidates: IntArray
    prob: FloatArray
    label: FloatArray
    user_vectors: FloatArray
    item_vectors: FloatArray

    def __post_init__(self) -> None:
        n, width = self.candidates.shape
        if self.prob.shape != (n, width) or self.label.shape != (n, width):
            raise BanditError("candidates, prob and label must have the same shape")
        if self.customer_ids.shape != (n,) or self.user_vectors.shape[0] != n:
            raise BanditError("One customer id and one customer vector per request")
        if self.item_vectors.shape[0] != len(self.article_ids):
            raise BanditError("One article vector per article id")
        if self.user_vectors.shape[1] != self.item_vectors.shape[1]:
            raise BanditError("Customer and article vectors must have the same length")
        if n and (self.candidates.min() < 0 or self.candidates.max() >= len(self.article_ids)):
            raise BanditError("candidates point outside article_ids")
        if np.any(np.diff(self.prob, axis=1) > 1e-12):
            raise BanditError("Each request's candidates must be sorted by prob, highest first")
        if not np.isin(self.label, (0.0, 1.0)).all():
            raise BanditError("label must be 0 or 1")

    @property
    def n_requests(self) -> int:
        return int(self.candidates.shape[0])

    @property
    def n_candidates(self) -> int:
        return int(self.candidates.shape[1])

    def take(self, rows: IntArray) -> BanditWeek:
        """The given requests only (articles are kept as they are)."""
        return BanditWeek(
            self.split,
            self.customer_ids[rows],
            self.article_ids,
            self.candidates[rows],
            self.prob[rows],
            self.label[rows],
            self.user_vectors[rows],
            self.item_vectors,
        )

    def save(self, path: Path) -> Path:
        """Write to one ``.npz`` file (plain arrays, no pickle)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(
            tmp,
            split=np.array(self.split),
            customer_ids=self.customer_ids,
            article_ids=self.article_ids,
            candidates=self.candidates,
            prob=self.prob,
            label=self.label,
            user_vectors=self.user_vectors,
            item_vectors=self.item_vectors,
        )
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: Path) -> BanditWeek:
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Run `make bandit-replay` first.")
        with np.load(path, allow_pickle=False) as data:
            return cls(
                str(data["split"]),
                data["customer_ids"],
                data["article_ids"],
                data["candidates"].astype(np.int64),
                data["prob"].astype(np.float64),
                data["label"].astype(np.float64),
                data["user_vectors"].astype(np.float64),
                data["item_vectors"].astype(np.float64),
            )


def top_candidates_by_prob(frame: pl.DataFrame, n: int) -> pl.DataFrame:
    """Each customer's ``n`` candidates with the highest ``prob`` (ties: retriever rank)."""
    sizes = frame.group_by("customer_id").len()
    short = sizes.filter(pl.col("len") < n)
    if short.height:
        raise BanditError(
            f"{short.height} customer(s) have fewer than {n} candidates; lower n_candidates"
        )
    return (
        frame.sort(["customer_id", "prob", "tt_rank"], descending=[False, True, False])
        .group_by("customer_id", maintain_order=True)
        .head(n)
    )


def build_week(
    processed_dir: Path,
    split: str,
    booster: lgb.Booster,
    spec: FeatureSpec,
    calibration: Calibration,
    model: TwoTowerModel,
    encoder: FeatureEncoder,
    config: ReplayConfig,
    device: torch.device,
) -> BanditWeek:
    """Score ``split``'s ranker groups, keep the top candidates, add two-tower vectors."""
    from shelfsense.ranking.dataset import LABEL, RANKER_FOLDER, encode, read_snapshot

    folder = processed_dir / RANKER_FOLDER / split
    parts = sorted(folder.glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No ranker data in {folder}. Run `make ranker-dataset` first.")
    kept = []
    for path in parts:
        frame = pl.read_parquet(path)
        raw = np.asarray(booster.predict(spec.matrix(frame), raw_score=True), dtype=np.float64)
        small = frame.select(
            "customer_id", "article_id", "tt_rank", pl.col(LABEL).cast(pl.Float64)
        ).with_columns(prob=pl.Series(calibration.predict(raw)))
        kept.append(top_candidates_by_prob(small, config.n_candidates))
        del frame
    rows = pl.concat(kept).sort("customer_id", maintain_order=True)
    n = config.n_candidates
    customers = rows["customer_id"].gather_every(n)
    articles = rows["article_id"].unique().sort()
    position = pl.DataFrame({"article_id": articles, "pos": np.arange(len(articles))})
    rows = rows.join(position, on="article_id", how="left", maintain_order="left")

    tables = read_snapshot(processed_dir, split)
    users = pl.DataFrame({"customer_id": customers}).join(
        tables.users, on="customer_id", how="left", maintain_order="left"
    )
    items = pl.DataFrame({"article_id": articles}).join(
        tables.items, on="article_id", how="left", maintain_order="left"
    )
    if users.height != len(customers) or items.height != len(articles):
        raise BanditError(f"{split}: customers or articles are missing from the snapshot")
    model = model.to(device)
    user_vectors = encode(model, encoder.users.encode(users), "user", device, config.batch_size)
    item_vectors = encode(model, encoder.items.encode(items), "item", device, config.batch_size)
    week = BanditWeek(
        split,
        customers.cast(pl.String).to_numpy().astype(str),
        articles.cast(pl.String).to_numpy().astype(str),
        rows["pos"].to_numpy().astype(np.int64).reshape(-1, n),
        rows["prob"].to_numpy().reshape(-1, n),
        rows[LABEL].to_numpy().reshape(-1, n),
        user_vectors.cpu().numpy().astype(np.float64),
        item_vectors.cpu().numpy().astype(np.float64),
    )
    logger.info(
        "%s: %s requests x %d candidates, %s articles, %s bought among them (%.3f %%).",
        split,
        f"{week.n_requests:,}",
        n,
        f"{len(week.article_ids):,}",
        f"{int(week.label.sum()):,}",
        100 * week.label.mean(),
    )
    return week


# ------------------------------------------------------------------ features


@dataclass(frozen=True)
class ProductFeatures:
    """``x = [1, z(prob), z(u ⊙ v)]``: the bandit's features for (customer, article).

    ``u`` is the customer's two-tower vector (the *context*), ``v`` the article's, ``⊙``
    the element-wise product, and ``z`` standardises each column with :attr:`mean` and
    :attr:`std` (learnt from the learning week by :meth:`fit`). An item's feature row
    for :class:`~shelfsense.bandit.policies.Candidates` is ``[prob, v...]``.
    """

    mean: FloatArray
    std: FloatArray

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=np.float64)
        std = np.asarray(self.std, dtype=np.float64)
        if mean.ndim != 1 or mean.shape != std.shape or np.any(std <= 0):
            raise BanditError("mean and std must be 1-D, the same length, std above 0")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)

    @property
    def vector_dim(self) -> int:
        return int(self.mean.shape[0]) - 1

    @property
    def dim(self) -> int:
        """Length of one feature row (constant included)."""
        return int(self.mean.shape[0]) + 1

    def __call__(self, context: FloatArray, items: FloatArray) -> FloatArray:
        items = np.asarray(items, dtype=np.float64)
        raw = np.hstack([items[:, :1], items[:, 1:] * np.asarray(context)[None, :]])
        z = (raw - self.mean) / self.std
        out: FloatArray = np.hstack([np.ones((items.shape[0], 1)), z])
        return out

    def batch(self, users: FloatArray, prob: FloatArray, items: FloatArray) -> FloatArray:
        """Many requests at once: users ``(B, D)``, prob ``(B, N)``, items ``(B, N, D)``.

        Returns shape ``(B, N, d)``, the same rows :meth:`__call__` would give.
        """
        raw = np.concatenate([prob[:, :, None], items * users[:, None, :]], axis=2)
        z = (raw - self.mean) / self.std
        out: FloatArray = np.concatenate([np.ones((*prob.shape, 1)), z], axis=2)
        return out

    @classmethod
    def fit(cls, week: BanditWeek, rows: IntArray) -> ProductFeatures:
        """Mean and spread of every column over the candidates of ``rows``."""
        sub = week.take(rows)
        raw = np.concatenate(
            [
                sub.prob[:, :, None],
                sub.item_vectors[sub.candidates] * sub.user_vectors[:, None, :],
            ],
            axis=2,
        ).reshape(-1, sub.user_vectors.shape[1] + 1)
        std = raw.std(axis=0)
        return cls(raw.mean(axis=0), np.where(std > 1e-12, std, 1.0))

    def to_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProductFeatures:
        return cls(np.asarray(data["mean"]), np.asarray(data["std"]))


def request(week: BanditWeek, row: int) -> tuple[FloatArray, Candidates]:
    """The context and candidates of one request, ready for ``policy.select``."""
    cand = week.candidates[row]
    features = np.hstack([week.prob[row][:, None], week.item_vectors[cand]])
    ids = tuple(str(a) for a in week.article_ids[cand])
    return week.user_vectors[row], Candidates(ids, features, prior=week.prob[row])


def build_policy(
    name: str,
    settings: Mapping[str, float],
    featurizer: ProductFeatures,
    config: ReplayConfig,
    seed: int,
) -> BanditPolicy:
    extra: dict[str, Any] = dict(settings)
    if name == LinearThompsonSampling.name:
        extra["propensity_samples"] = config.propensity_samples
    return make_policy(
        name,
        featurizer.dim,
        slate_size=config.slate_size,
        l2=config.l2,
        featurizer=featurizer,
        seed=seed,
        **extra,
    )


# ------------------------------------------------------------------ learning


@dataclass(frozen=True)
class LearnStats:
    """What happened while a policy learned (all on the learning week)."""

    requests: int
    purchases_shown: float
    explored_share: float
    seconds: float


def learn(policy: BanditPolicy, week: BanditWeek, rows: IntArray) -> LearnStats:
    """Serve the requests in ``rows`` in that order; learn from the shown articles only."""
    start = time.perf_counter()
    hits = explored = slots = 0.0
    for row in rows:
        context, candidates = request(week, int(row))
        slate = policy.select(context, candidates)
        rewards = week.label[row, list(slate.indices)]
        policy.update_slate(context, candidates, slate, rewards.tolist())
        hits += float(rewards.sum())
        explored += float(slate.explored.sum())
        slots += len(slate)
    return LearnStats(
        requests=len(rows),
        purchases_shown=hits / max(len(rows), 1),
        explored_share=explored / max(slots, 1.0),
        seconds=round(time.perf_counter() - start, 1),
    )


# ------------------------------------------------------------------ what a frozen policy shows


def epsilon_inclusion(n: int, k: int, epsilon: float) -> FloatArray:
    """Exact chance that the item ranked ``r`` (0 = best) lands in the first ``k`` slots.

    The policy fills slot after slot: with probability ``1 - ε`` the best item left, else
    a uniformly random item left. Every ordered choice of ``k`` items is enumerated
    (``n!/(n-k)!`` of them: 6,840 for 20 candidates and 3 slots). The result adds up to k.
    """
    out = np.zeros(n)
    for picks in itertools.permutations(range(n), k):
        p = 1.0
        left = list(range(n))
        for pick in picks:
            p *= (1.0 - epsilon) * (pick == left[0]) + epsilon / len(left)
            left.remove(pick)
        for pick in picks:
            out[pick] += p
    return out


def epsilon_slot_probabilities(order: IntArray, picks: Sequence[int], epsilon: float) -> FloatArray:
    """Per-slot probabilities of the ε-greedy policy over ranked ``order`` (for the log)."""
    n = len(order)
    left = np.ones(n, dtype=bool)
    rank_of = np.empty(n, dtype=np.int64)
    rank_of[order] = np.arange(n)
    rows = []
    for pick in picks:
        idx = np.flatnonzero(left)
        best = idx[np.argmin(rank_of[idx])]
        p = np.zeros(n)
        p[idx] = epsilon / len(idx)
        p[best] += 1.0 - epsilon
        rows.append(p)
        left[pick] = False
    return np.vstack(rows)


def _top_k_mask(scores: FloatArray, k: int) -> FloatArray:
    order = np.argsort(-scores, axis=-1, kind="stable")[..., :k]
    out = np.zeros_like(scores)
    np.put_along_axis(out, order, 1.0, axis=-1)
    return out


def inclusion(
    policy: BanditPolicy | None,
    featurizer: ProductFeatures,
    week: BanditWeek,
    *,
    k: int,
    draws: int,
    batch_requests: int,
    seed: int,
) -> FloatArray:
    """Chance of each candidate being in the first ``k`` slots, for every request.

    The policy is frozen (no learning). ``None`` = the ranker-only policy (its top k by
    calibrated probability, i.e. the first k columns). Shape ``(n, N)``; rows add up to k.

    * ε-greedy: exact, from :func:`epsilon_inclusion` on the order of its guesses.
    * LinUCB: deterministic, its k best scores get 1.
    * Linear TS: ``draws`` simulated slates (a fresh θ per slot, like ``select``).
    """
    n, width = week.n_requests, week.n_candidates
    if policy is None:
        out = np.zeros((n, width))
        out[:, :k] = 1.0
        return out
    rng = np.random.default_rng([seed, 7])
    model = policy.model
    eps_by_rank = (
        epsilon_inclusion(width, k, policy.epsilon) if isinstance(policy, EpsilonGreedy) else None
    )
    root = None
    if isinstance(policy, LinearThompsonSampling):
        try:
            root = np.linalg.cholesky(model.a_inv)
        except np.linalg.LinAlgError:
            values, vectors = np.linalg.eigh(model.a_inv)
            root = vectors * np.sqrt(np.maximum(values, 0.0))
    parts = []
    for start in range(0, n, batch_requests):
        rows = slice(start, min(start + batch_requests, n))
        x = featurizer.batch(
            week.user_vectors[rows], week.prob[rows], week.item_vectors[week.candidates[rows]]
        )
        prior = week.prob[rows]
        mean = prior + x @ model.theta
        if eps_by_rank is not None:
            order = np.argsort(-mean, axis=1, kind="stable")
            part = np.zeros_like(mean)
            np.put_along_axis(part, order, np.broadcast_to(eps_by_rank, mean.shape), axis=1)
        elif isinstance(policy, LinUCB):
            width_ = np.sqrt(np.maximum(np.einsum("bnd,de,bne->bn", x, model.a_inv, x), 0.0))
            part = _top_k_mask(mean + policy.alpha * width_, k)
        elif isinstance(policy, LinearThompsonSampling):
            assert root is not None
            z = rng.standard_normal((model.dim, draws * k))
            thetas = model.theta[:, None] + policy.v * (root @ z)
            scores = (prior[:, :, None] + x @ thetas).reshape(x.shape[0], width, draws, k)
            taken = np.zeros((x.shape[0], width, draws), dtype=bool)
            for slot in range(k):
                s = np.where(taken, -np.inf, scores[:, :, :, slot])
                pick = np.argmax(s, axis=1)  # (B, draws)
                np.put_along_axis(taken, pick[:, None, :], True, axis=1)
            part = taken.mean(axis=2)
        else:
            raise BanditError(f"No inclusion rule for {type(policy).__name__}")
        parts.append(part)
    return np.vstack(parts)


def true_value(incl: FloatArray, label: FloatArray) -> FloatArray:
    """Expected purchases in the first slots, per request (full information)."""
    out: FloatArray = np.sum(incl * label, axis=1)
    return out


# ------------------------------------------------------------------ logging traffic


@dataclass(frozen=True)
class LoggedWeek:
    """The logging policy's slates on a week: positions (candidate columns) and rewards."""

    chosen: IntArray  # (n, k)
    reward: FloatArray  # (n, k)
    pscore: FloatArray  # (n, k): chance the logging policy shows that article at all


def simulate_logging(week: BanditWeek, k: int, epsilon: float, seed: int) -> LoggedWeek:
    """One slate per request from the ranker with ε-exploration (vectorised)."""
    rng = np.random.default_rng([seed, 11])
    n, width = week.n_requests, week.n_candidates
    left = np.ones((n, width), dtype=bool)
    chosen = np.zeros((n, k), dtype=np.int64)
    for slot in range(k):
        explore = rng.random(n) < epsilon
        best = np.argmax(left, axis=1)  # columns are already in ranker order
        u = rng.random((n, width))
        random_pick = np.argmax(np.where(left, u, -1.0), axis=1)
        pick = np.where(explore, random_pick, best)
        chosen[:, slot] = pick
        left[np.arange(n), pick] = False
    by_rank = epsilon_inclusion(width, k, epsilon)
    return LoggedWeek(
        chosen=chosen,
        reward=np.take_along_axis(week.label, chosen, axis=1),
        pscore=by_rank[chosen],
    )


def write_impression_log(
    week: BanditWeek,
    logged: LoggedWeek,
    epsilon: float,
    directory: Path,
    *,
    policy_version: str,
    ts: dt.datetime,
) -> int:
    """Write the logging policy's slates to an impression log (#29), checked."""
    import shutil

    from shelfsense.bandit.impressions import ImpressionLog

    shutil.rmtree(directory, ignore_errors=True)
    order = np.arange(week.n_candidates)
    with ImpressionLog(directory, flush_every=20_000) as log:
        for row in range(week.n_requests):
            _, candidates = request(week, row)
            picks = [int(p) for p in logged.chosen[row]]
            slots = epsilon_slot_probabilities(order, picks, epsilon)
            prior = week.prob[row]
            slate = Slate(
                items=tuple(candidates.item_ids[p] for p in picks),
                indices=tuple(picks),
                propensities=slots[np.arange(len(picks)), picks],
                explored=np.array([p != int(np.argmax(slots[s])) for s, p in enumerate(picks)]),
                expected_rewards=prior[picks],
                slot_probabilities=slots,
            )
            log.record(
                slate,
                candidates,
                np.zeros(0),
                policy=LOGGING_POLICY,
                policy_version=policy_version,
                request_id=str(
                    uuid.uuid5(uuid.NAMESPACE_URL, f"shelfsense/replay/{week.split}/{row}")
                ),
                ts=ts,
                customer_id=str(week.customer_ids[row]),
            )
        written = log.rows_written + len(log._pending)
    return written


# ------------------------------------------------------------------ off-policy estimates


@dataclass(frozen=True)
class RequestTerms:
    """Per-request pieces of IPS, SNIPS, DM and DR, so the bootstrap stays cheap.

    ``value = mean(ips)``, ``mean(dm)``, ``mean(dr)``; SNIPS = ``k * Σ num / Σ den``.
    """

    ips: FloatArray
    dm: FloatArray
    dr: FloatArray
    snips_num: FloatArray
    snips_den: FloatArray
    k: int

    def estimate(self, name: str, w: FloatArray | None = None) -> float:
        weights = np.ones_like(self.ips) if w is None else w
        if name == "snips":
            den = float(weights @ self.snips_den)
            return self.k * float(weights @ self.snips_num) / den if den > 0 else 0.0
        values = {"ips": self.ips, "dm": self.dm, "dr": self.dr}[name]
        return float(weights @ values) / float(weights.sum())


def request_terms(target: FloatArray, logged: LoggedWeek, reward_model: FloatArray) -> RequestTerms:
    """IPS/SNIPS/DM/DR pieces of a target policy (its inclusion probabilities)."""
    k = logged.chosen.shape[1]
    pi = np.take_along_axis(target, logged.chosen, axis=1)
    w = pi / logged.pscore
    q_logged = np.take_along_axis(reward_model, logged.chosen, axis=1)
    dm = np.sum(target * reward_model, axis=1)
    return RequestTerms(
        ips=np.sum(w * logged.reward, axis=1),
        dm=dm,
        dr=dm + np.sum(w * (logged.reward - q_logged), axis=1),
        snips_num=np.sum(w * logged.reward, axis=1),
        snips_den=np.sum(w, axis=1),
        k=k,
    )


def ope_rows(target: FloatArray, logged: LoggedWeek, reward_model: FloatArray) -> LoggedData:
    """The same data in the shape of :class:`~shelfsense.ope.estimators.LoggedData`.

    One row per shown article; probabilities divided by k so each row adds up to 1.
    ``k * estimator(rows)`` equals :meth:`RequestTerms.estimate` (checked in the tests).
    """
    k = logged.chosen.shape[1]
    return LoggedData(
        action=logged.chosen.reshape(-1),
        reward=logged.reward.reshape(-1),
        pscore=logged.pscore.reshape(-1) / k,
        action_dist=np.repeat(target / k, k, axis=0),
        estimated_rewards=np.repeat(reward_model, k, axis=0),
    )


def bootstrap_weights(n: int, times: int, seed: int) -> list[FloatArray]:
    """How often each request is drawn in each resample (requests, never single slots)."""
    rng = np.random.default_rng([seed, 13])
    return [
        np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64) for _ in range(times)
    ]


def interval(value: float, repeats: Sequence[float], level: float) -> dict[str, float]:
    tail = (1 - level) / 2 * 100
    lower, upper = np.percentile(np.asarray(repeats), [tail, 100 - tail])
    return {
        "value": value,
        "lower": float(lower),
        "upper": float(upper),
        "std": float(np.std(repeats, ddof=1)),
    }


# ------------------------------------------------------------------ the whole experiment


def mean_std(values: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "seeds": [float(v) for v in arr],
    }


def settings_label(settings: Mapping[str, float]) -> str:
    return ", ".join(f"{k}={v:g}" for k, v in settings.items())


def tune(
    week: BanditWeek, config: ReplayConfig
) -> tuple[dict[str, Any], dict[str, Mapping[str, float]]]:
    """Step 1: every policy x setting x seed on the val week; best mean held-out value."""
    rows_out: dict[str, Any] = {}
    best: dict[str, Mapping[str, float]] = {}
    n = week.n_requests
    cut = round(n * (1 - config.tune_share))
    ranker_values: list[float] = []
    per_seed: dict[int, tuple[IntArray, IntArray, ProductFeatures]] = {}
    for seed in config.seeds:
        order = np.random.default_rng([seed, 3]).permutation(n)
        learn_rows, held_rows = order[:cut], order[cut:]
        featurizer = ProductFeatures.fit(week, learn_rows[: config.feature_stats_requests])
        per_seed[seed] = (learn_rows, held_rows, featurizer)
        held = week.take(held_rows)
        ranker_values.append(
            float(
                true_value(
                    inclusion(
                        None,
                        featurizer,
                        held,
                        k=config.slate_size,
                        draws=1,
                        batch_requests=config.batch_requests,
                        seed=seed,
                    ),
                    held.label,
                ).mean()
            )
        )
    rows_out[RANKER_ONLY] = {"held_out_value": mean_std(ranker_values)}
    logger.info(
        "Tuning: ranker only, held-out val %.5f ± %.5f purchases per request.",
        rows_out[RANKER_ONLY]["held_out_value"]["mean"],
        rows_out[RANKER_ONLY]["held_out_value"]["std"],
    )
    for name, grid in config.grid.items():
        results = []
        for settings in grid:
            values, lifts, explored, seconds = [], [], [], []
            for seed in config.seeds:
                learn_rows, held_rows, featurizer = per_seed[seed]
                policy = build_policy(name, settings, featurizer, config, seed)
                stats = learn(policy, week, learn_rows)
                held = week.take(held_rows)
                incl = inclusion(
                    policy,
                    featurizer,
                    held,
                    k=config.slate_size,
                    draws=config.inclusion_draws,
                    batch_requests=config.batch_requests,
                    seed=seed,
                )
                value = float(true_value(incl, held.label).mean())
                values.append(value)
                lifts.append(value - ranker_values[config.seeds.index(seed)])
                explored.append(stats.explored_share)
                seconds.append(stats.seconds)
            result = {
                "settings": dict(settings),
                "held_out_value": mean_std(values),
                "lift_vs_ranker": mean_std(lifts),
                "explored_share_while_learning": mean_std(explored),
                "learn_seconds": mean_std(seconds),
            }
            results.append(result)
            logger.info(
                "Tuning: %s (%s): held-out val %.5f ± %.5f (lift %+.5f ± %.5f), explored %.1f %%.",
                LABELS[name],
                settings_label(settings),
                result["held_out_value"]["mean"],
                result["held_out_value"]["std"],
                result["lift_vs_ranker"]["mean"],
                result["lift_vs_ranker"]["std"],
                100 * result["explored_share_while_learning"]["mean"],
            )
        # Highest mean held-out value; on an exact tie the setting listed first wins.
        winner = max(results, key=lambda r: r["held_out_value"]["mean"])
        best[name] = winner["settings"]
        rows_out[name] = {
            "chosen": winner["settings"],
            "best_held_out_value": winner["held_out_value"]["mean"],
            "settings": results,
        }
    return rows_out, best


@dataclass
class FinalPolicy:
    """A policy learned on the whole learning week, for one seed."""

    name: str
    settings: Mapping[str, float]
    seed: int
    policy: BanditPolicy
    featurizer: ProductFeatures
    stats: LearnStats


def learn_final(
    week: BanditWeek, name: str, settings: Mapping[str, float], config: ReplayConfig, seed: int
) -> FinalPolicy:
    """Step 2: learn on every request of the learning week (shuffled by seed)."""
    order = np.random.default_rng([seed, 5]).permutation(week.n_requests)
    featurizer = ProductFeatures.fit(week, order[: config.feature_stats_requests])
    policy = build_policy(name, settings, featurizer, config, seed)
    stats = learn(policy, week, order)
    return FinalPolicy(name, settings, seed, policy, featurizer, stats)


def evaluate(
    eval_week: BanditWeek,
    finals: Mapping[str, Sequence[FinalPolicy]],
    config: ReplayConfig,
    log_dir: Path | None = None,
    policy_version: str = "",
) -> dict[str, Any]:
    """Steps 3 and 4: exact test value + off-policy estimates from a logged week."""
    k = config.slate_size
    n = eval_week.n_requests
    names = [RANKER_ONLY, *finals]
    truth: dict[str, list[dict[str, float]]] = {m: [] for m in names}
    lift_truth: dict[str, list[dict[str, float]]] = {m: [] for m in finals}
    estimates: dict[str, dict[str, list[dict[str, float]]]] = {
        m: {e: [] for e in ESTIMATORS} for m in names
    }
    lift_dr: dict[str, list[dict[str, float]]] = {m: [] for m in finals}
    changed: dict[str, list[float]] = {m: [] for m in finals}
    covered: dict[str, list[float]] = {m: [] for m in names}
    logged_value: list[float] = []
    for i, seed in enumerate(config.seeds):
        logged = simulate_logging(eval_week, k, config.logging_epsilon, seed)
        logged_value.append(float(logged.reward.sum(axis=1).mean()))
        if log_dir is not None and i == 0:
            written = write_impression_log(
                eval_week,
                logged,
                config.logging_epsilon,
                log_dir,
                policy_version=policy_version,
                ts=dt.datetime(2020, 9, 16, tzinfo=dt.UTC),
            )
            logger.info("Wrote %s logged slates (seed %d) to %s.", f"{written:,}", seed, log_dir)
        weights = bootstrap_weights(n, config.bootstrap, seed)
        incls: dict[str, FloatArray] = {}
        for name in names:
            if name == RANKER_ONLY:
                incls[name] = inclusion(
                    None,
                    finals[next(iter(finals))][i].featurizer,
                    eval_week,
                    k=k,
                    draws=1,
                    batch_requests=config.batch_requests,
                    seed=seed,
                )
            else:
                final = finals[name][i]
                incls[name] = inclusion(
                    final.policy,
                    final.featurizer,
                    eval_week,
                    k=k,
                    draws=config.inclusion_draws,
                    batch_requests=config.batch_requests,
                    seed=seed,
                )
        values = {m: true_value(incls[m], eval_week.label) for m in names}
        terms = {m: request_terms(incls[m], logged, eval_week.prob) for m in names}
        for name in names:
            v = values[name]
            truth[name].append(
                interval(float(v.mean()), [float(w @ v / n) for w in weights], config.level)
            )
            for est in ESTIMATORS:
                t = terms[name]
                estimates[name][est].append(
                    interval(t.estimate(est), [t.estimate(est, w) for w in weights], config.level)
                )
            covered[name].append(float(len(np.unique(eval_week.candidates[incls[name] > 0.5]))))
        base_v, base_t = values[RANKER_ONLY], terms[RANKER_ONLY]
        for name in finals:
            d = values[name] - base_v
            lift_truth[name].append(
                interval(float(d.mean()), [float(w @ d / n) for w in weights], config.level)
            )
            dd = terms[name].dr - base_t.dr
            lift_dr[name].append(
                interval(float(dd.mean()), [float(w @ dd / n) for w in weights], config.level)
            )
            changed[name].append(float(incls[name][:, k:].sum(axis=1).mean() / k))
        logger.info("Evaluated seed %d on %s.", seed, eval_week.split)
    out: dict[str, Any] = {"logging_policy_value": mean_std(logged_value), "policies": {}}
    for name in names:
        entry: dict[str, Any] = {
            "label": LABELS[name],
            "true_value": _summarise(truth[name]),
            "estimates": {e: _summarise(estimates[name][e]) for e in ESTIMATORS},
            "articles_in_first_slots": mean_std(covered[name]),
        }
        if name in finals:
            f0 = finals[name][0]
            entry["settings"] = dict(f0.settings)
            entry["true_lift_vs_ranker"] = _summarise(lift_truth[name])
            entry["dr_lift_vs_ranker"] = _summarise(lift_dr[name])
            entry["share_of_slots_changed"] = mean_std(changed[name])
            entry["learning"] = {
                "purchases_shown_per_request": mean_std(
                    [f.stats.purchases_shown for f in finals[name]]
                ),
                "explored_share": mean_std([f.stats.explored_share for f in finals[name]]),
                "seconds": mean_std([f.stats.seconds for f in finals[name]]),
            }
        out["policies"][name] = entry
    return out


def _summarise(per_seed: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    """Mean ± std over seeds of the value, plus every seed's interval."""
    return {
        **mean_std([s["value"] for s in per_seed]),
        "intervals": [dict(s) for s in per_seed],
        "excludes_zero": [bool(s["lower"] > 0 or s["upper"] < 0) for s in per_seed],
    }


def verdict(entry: Mapping[str, Any]) -> str:
    """Plain-English reading of one policy's lift (true replay and DR, every seed)."""

    def side(summary: Mapping[str, Any]) -> str:
        lows = [i["lower"] for i in summary["intervals"]]
        highs = [i["upper"] for i in summary["intervals"]]
        if all(lo > 0 for lo in lows):
            return "better"
        if all(hi < 0 for hi in highs):
            return "worse"
        return "no significant difference"

    t, d = side(entry["true_lift_vs_ranker"]), side(entry["dr_lift_vs_ranker"])
    return f"replay: {t}; DR estimate: {d}"


@dataclass
class ReplayReport:
    config: dict[str, Any]
    ranker: dict[str, str]
    retriever: dict[str, str]
    weeks: dict[str, dict[str, Any]]
    tuning: dict[str, Any]
    test: dict[str, Any]
    verdicts: dict[str, str]
    registered_policy: str
    registered_version: str | None = None
    seconds: float = 0.0
    peak_memory_mb: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"


def week_summary(week: BanditWeek, k: int) -> dict[str, Any]:
    return {
        "requests": week.n_requests,
        "candidates_per_request": week.n_candidates,
        "articles": len(week.article_ids),
        "purchases_among_candidates": int(week.label.sum()),
        "requests_with_a_purchase_among_candidates": int((week.label.sum(axis=1) > 0).sum()),
        f"purchases_in_ranker_top_{k}": int(week.label[:, :k].sum()),
    }


def run_replay(
    learn_week: BanditWeek,
    eval_week: BanditWeek,
    config: ReplayConfig,
    ranker: Mapping[str, str] | None = None,
    retriever: Mapping[str, str] | None = None,
    log_dir: Path | None = None,
) -> tuple[ReplayReport, FinalPolicy]:
    """Steps 1-4; returns the report and the policy to register (step 5 is separate)."""
    start = time.perf_counter()
    if config.max_requests is not None:
        learn_week = learn_week.take(np.arange(min(config.max_requests, learn_week.n_requests)))
        eval_week = eval_week.take(np.arange(min(config.max_requests, eval_week.n_requests)))
    tuning, best = tune(learn_week, config)
    finals = {
        name: [learn_final(learn_week, name, settings, config, seed) for seed in config.seeds]
        for name, settings in best.items()
    }
    for name, runs in finals.items():
        logger.info(
            "Learned %s (%s) on all of %s: %.1f s per seed.",
            LABELS[name],
            settings_label(runs[0].settings),
            learn_week.split,
            float(np.mean([r.stats.seconds for r in runs])),
        )
    ranker_version = (ranker or {}).get("version", "")
    test = evaluate(eval_week, finals, config, log_dir, policy_version=f"ranker-v{ranker_version}")
    chosen = max(best, key=lambda m: tuning[m]["best_held_out_value"])
    report = ReplayReport(
        config=config.to_dict(),
        ranker=dict(ranker or {}),
        retriever=dict(retriever or {}),
        weeks={
            "learn": {"split": learn_week.split, **week_summary(learn_week, config.slate_size)},
            "eval": {"split": eval_week.split, **week_summary(eval_week, config.slate_size)},
        },
        tuning=tuning,
        test=test,
        verdicts={m: verdict(test["policies"][m]) for m in finals},
        registered_policy=chosen,
        seconds=round(time.perf_counter() - start, 1),
        peak_memory_mb=round(peak_memory_mb()),
    )
    return report, finals[chosen][0]


# ------------------------------------------------------------------ saving the policy


def policy_state(
    final: FinalPolicy,
    config: ReplayConfig,
    ranker: Mapping[str, str],
    retriever: Mapping[str, str],
) -> dict[str, Any]:
    """Everything needed to rebuild the frozen policy: settings, A, b, feature scaling."""
    model = final.policy.model
    return {
        "policy": final.name,
        "settings": dict(final.settings),
        "seed": final.seed,
        "slate_size": config.slate_size,
        "n_candidates": config.n_candidates,
        "l2": model.l2,
        "n_updates": model.n_updates,
        "a": model.a.tolist(),
        "b": model.b.tolist(),
        "features": {
            "description": "x = [1, z(calibrated prob), z(customer vector * article vector)]",
            **final.featurizer.to_dict(),
        },
        "prior": "calibrated ranker probability",
        "ranker_version": str(ranker.get("version", "")),
        "retriever_version": str(retriever.get("version", "")),
    }


def policy_from_state(state: Mapping[str, Any], seed: int | None = None) -> BanditPolicy:
    """Rebuild a frozen policy from :func:`policy_state` (what serving will do)."""
    featurizer = ProductFeatures.from_dict(state["features"])
    extra: dict[str, Any] = dict(state["settings"])
    policy = make_policy(
        state["policy"],
        featurizer.dim,
        slate_size=int(state["slate_size"]),
        l2=float(state["l2"]),
        featurizer=featurizer,
        seed=seed,
        **extra,
    )
    model = policy.model
    model.a = np.asarray(state["a"], dtype=np.float64)
    model.b = np.asarray(state["b"], dtype=np.float64)
    model.a_inv = np.asarray(np.linalg.inv(model.a), dtype=np.float64)
    model.theta = model.a_inv @ model.b
    model.n_updates = int(state["n_updates"])
    return policy


def save_in_mlflow(
    report: ReplayReport,
    final: FinalPolicy,
    config: ReplayConfig,
    processed_dir: Path,
    plot: Path | None = None,
    config_files: Sequence[Path] = (),
    uri: str | None = None,
) -> str:
    """Log the run (metrics, report, chart) and register ``bandit-policy@staging``."""
    import mlflow
    import mlflow.pyfunc
    from mlflow.tracking import MlflowClient

    from shelfsense.bandit.mlflow_model import BanditPolicyModel
    from shelfsense.tracking import metric_name, start_run, tracking_uri

    state = policy_state(final, config, report.ranker, report.retriever)
    with start_run(
        config.experiment,
        run_name=f"bandit-replay-{final.name}",
        params={"model": "bandit-policy", "replay": config.to_dict()},
        processed_dir=processed_dir,
        config_files=config_files,
        tags={"model": "bandit-policy", "policy": final.name},
        uri=uri,
    ) as run:
        metrics: dict[str, float] = {}
        for name, entry in report.test["policies"].items():
            metrics[metric_name(f"test/{name}/true_value")] = entry["true_value"]["mean"]
            for est, summary in entry["estimates"].items():
                metrics[metric_name(f"test/{name}/{est}")] = summary["mean"]
            if "true_lift_vs_ranker" in entry:
                metrics[metric_name(f"test/{name}/true_lift")] = entry["true_lift_vs_ranker"][
                    "mean"
                ]
                metrics[metric_name(f"test/{name}/dr_lift")] = entry["dr_lift_vs_ranker"]["mean"]
        run.log_metrics(metrics)
        run.log_dict(json.loads(report.to_json()), "bandit_replay.json")
        if plot is not None and plot.is_file():
            run.log_artifact(plot)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / POLICY_FILE
            path.write_text(json.dumps(state) + "\n", encoding="utf-8")
            mlflow.set_tracking_uri(uri or tracking_uri())
            info = mlflow.pyfunc.log_model(
                name=MODEL_ARTIFACT,
                python_model=BanditPolicyModel(),
                artifacts={"policy": str(path)},
                pip_requirements=[f"numpy=={np.__version__}"],
            )
        run_id = run.run_id
    version = mlflow.register_model(info.model_uri, config.model_name)
    client = MlflowClient(uri or tracking_uri())
    client.set_registered_model_alias(config.model_name, config.alias, version.version)
    entry = report.test["policies"][final.name]
    tags = {
        "policy": final.name,
        "settings": settings_label(final.settings),
        "seed": str(final.seed),
        "slate_size": str(config.slate_size),
        "ranker_version": state["ranker_version"],
        "retriever_version": state["retriever_version"],
        "test_true_value": f"{entry['true_value']['mean']:.5f}",
        "test_dr": f"{entry['estimates']['dr']['mean']:.5f}",
        "verdict": report.verdicts[final.name],
    }
    for key, text in tags.items():
        client.set_model_version_tag(config.model_name, version.version, key, text)
    client.set_tag(run_id, "registered", f"{config.model_name}@{config.alias}")
    logger.info(
        "Registered %s version %s as %s@%s (%s, %s).",
        config.model_name,
        version.version,
        config.model_name,
        config.alias,
        LABELS[final.name],
        settings_label(final.settings),
    )
    return str(version.version)


def load_policy(
    uri: str | None = None, model_name: str = "bandit-policy", alias: str = "staging"
) -> tuple[BanditPolicy, dict[str, Any]]:
    """Load ``models:/<model_name>@<alias>`` as a frozen policy, plus its saved state."""
    import mlflow

    from shelfsense.tracking import tracking_uri

    mlflow.set_tracking_uri(uri or tracking_uri())
    with TemporaryDirectory() as tmp:
        local = Path(
            mlflow.artifacts.download_artifacts(f"models:/{model_name}@{alias}", dst_path=tmp)
        )
        files = list(local.rglob(POLICY_FILE))
        if not files:
            raise BanditError(f"models:/{model_name}@{alias} has no {POLICY_FILE}")
        state = json.loads(files[0].read_text(encoding="utf-8"))
    return policy_from_state(state), state


# ------------------------------------------------------------------ report + chart


def write_report(report: ReplayReport, path: Path = DEFAULT_REPORT) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(report.to_json(), encoding="utf-8")
    os.replace(tmp, path)
    return path


def plot_replay(report: ReplayReport, path: Path = DEFAULT_PLOT) -> Path:
    """Test-week value per policy: true value (filled) and each estimator (hollow), ± 95 %."""
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    family = (
        "Poppins"
        if any(f.name == "Poppins" for f in font_manager.fontManager.ttflist)
        else "DejaVu Sans"
    )
    policies = report.test["policies"]
    rows = ["true", *ESTIMATORS]
    markers = {"true": "o", "ips": "s", "snips": "D", "dm": "^", "dr": "v"}
    names_shown = {
        "true": "true value (replay)",
        "ips": "IPS",
        "snips": "SNIPS",
        "dm": "DM",
        "dr": "DR",
    }
    k = report.config["slate_size"]
    with plt.rc_context({"font.family": family, "font.size": 9}):
        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
        for p, entry in enumerate(policies.values()):
            for j, row in enumerate(rows):
                summary = entry["true_value"] if row == "true" else entry["estimates"][row]
                first = summary["intervals"][0]
                y = 1000 * first["value"]
                lo, hi = 1000 * first["lower"], 1000 * first["upper"]
                xpos = p + (j - (len(rows) - 1) / 2) * 0.13
                ax.errorbar(
                    xpos,
                    y,
                    yerr=[[y - lo], [hi - y]],
                    fmt=markers[row],
                    color="#000000",
                    mfc="#000000" if row == "true" else "#ffffff",
                    ms=5,
                    lw=1,
                    capsize=2,
                    label=names_shown[row] if p == 0 else None,
                )
        ax.set_xticks(range(len(policies)))
        ax.set_xticklabels([e["label"] for e in policies.values()])
        ax.set_ylabel(f"purchases in the first {k} slots per 1,000 requests")
        ax.set_title(
            f"Test week, seed {report.config['seeds'][0]}: 95 % bootstrap intervals over customers",
            loc="left",
        )
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.28))
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path


def log_summary(report: ReplayReport) -> None:
    k = report.config["slate_size"]
    for entry in report.test["policies"].values():
        t, dr = entry["true_value"], entry["estimates"]["dr"]
        logger.info(
            "Test %-10s true %.5f ± %.5f, DR %.5f ± %.5f purchases in the first %d slots.",
            entry["label"],
            t["mean"],
            t["std"],
            dr["mean"],
            dr["std"],
            k,
        )
    for name, text in report.verdicts.items():
        logger.info("%s vs ranker only: %s.", LABELS[name], text)
    logger.info(
        "Registered policy: %s. %.0f s, peak %.0f MB.",
        LABELS[report.registered_policy],
        report.seconds,
        report.peak_memory_mb,
    )


# ------------------------------------------------------------------ loading the models


def prepare_weeks(
    processed_dir: Path, config: ReplayConfig, reuse: bool = False
) -> tuple[tuple[BanditWeek, BanditWeek], dict[str, str], dict[str, str]]:
    """Load ranker@staging, its calibration and retriever@staging; build both weeks.

    The weeks are saved to ``<processed>/bandit/<split>.npz``; ``reuse=True`` reads them
    back instead of building them again (the models must still be the same versions).
    """
    from shelfsense.ranking.calibrate import load_calibration, load_ranker
    from shelfsense.ranking.dataset import DatasetConfig, load_retriever, pick_device

    booster, spec, ranker = load_ranker(None, config.ranker_name, config.ranker_alias)
    calibration = load_calibration(None, config.ranker_name, config.ranker_alias)
    model, encoder, retriever = load_retriever(
        DatasetConfig(retriever_name=config.retriever_name, retriever_alias=config.retriever_alias)
    )
    expected = ranker.get("retriever_version", "")
    if expected and expected != retriever["version"]:
        raise BanditError(
            f"{config.ranker_name} version {ranker['version']} was trained on retriever "
            f"version {expected}, but {config.retriever_alias} is version "
            f"{retriever['version']}: their scores would not match"
        )
    logger.info(
        "Using %s version %s (calibrated) and %s version %s.",
        ranker["model_name"],
        ranker["version"],
        retriever["model_name"],
        retriever["version"],
    )
    device = pick_device(config.device)
    weeks = []
    for split in (config.learn_split, config.eval_split):
        path = processed_dir / BANDIT_FOLDER / f"{split}.npz"
        if reuse and path.is_file():
            weeks.append(BanditWeek.load(path))
            logger.info("Reused %s.", path)
            continue
        week = build_week(
            processed_dir, split, booster, spec, calibration, model, encoder, config, device
        )
        week.save(path)
        weeks.append(week)
    return (weeks[0], weeks[1]), ranker, retriever
