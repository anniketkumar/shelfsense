"""Simulated shoppers who click: the stand-in for real traffic (all results are SIMULATED).

Why a simulator
---------------
ShelfSense has no real visitors, so nobody ever clicks on its pages. To compare two ways
of filling a page "online" (the A/B test, #46) we need shoppers whose clicks we can
generate. They are **semi-synthetic**: the shoppers, the articles and the candidate
lists are real (the test week of the H&M data); only the clicks are made up.

What a simulated shopper likes: the "truth" model
-------------------------------------------------
If the clicks came from ranker@staging itself, the ranker would be perfect by definition
and could never lose a test. So the clicks come from a **held-out model** that the
served system never sees (:func:`train_truth_model`):

* the same kind of LightGBM model and the same features, but trained on the purchases of
  the **val week** (ranker@staging learned from the last train week), with early stopping
  on the last train week;
* then calibrated with an isotonic curve on the **test week** (all candidates), so its
  "will buy this week" probabilities match how often test-week shoppers really bought.

How a shopper clicks: the position-based model
----------------------------------------------
For article ``a`` shown to shopper ``u`` in slot ``k`` (counted from 1)::

    P(click) = P(looks at slot k) x P(likes a)
    P(looks at slot k) = (1 / k) ** position_eta
    log-odds(likes a) = log-odds(truth(u, a)) + log(click_odds) + taste(u, a)

* ``position_eta``: how fast attention drops down the page (position bias).
* ``click_odds``: a click is much easier than a purchase; the odds of liking are this
  many times the odds of buying.
* ``taste(u, a)``: personal taste no model can see, normal noise with ``taste_std``,
  drawn once per seed and kept (the same shopper likes the same article the same amount
  every time it is shown).

All four numbers are **guesses** (see ``configs/sim.yaml``); the sanity check below only
shows that they give believable clicks, not that they are right.

Sanity check (:func:`check_world`)
----------------------------------
For every seed, four ways of filling the 12 slots from each shopper's pool are scored:
``oracle`` (the articles the simulated shopper likes most: the best possible page),
``ranker`` (ranker@staging's order), ``retriever`` (the two-tower order) and ``random``.
Each is scored exactly (expected clicks) and by rolling the dice once per shopper
(simulated clicks). The checks:

1. ranker's click rate per shown article is inside ``[ctr_min, ctr_max]``;
2. the expected click rate falls from each slot to the next (position bias works);
3. oracle > ranker > random (better pages get more clicks);
4. the simulated click rate is within ``max_z`` standard errors of the expected one.

Run it with ``make sim-check`` or ``shelfsense sim-check``.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import polars as pl
import yaml

from shelfsense.baselines import DEFAULT_REPORT_DIR
from shelfsense.data.ingest import peak_memory_mb
from shelfsense.sim import DEFAULT_CONFIG, SimError

if TYPE_CHECKING:
    import lightgbm as lgb

    from shelfsense.ranking.calibrate import Calibration, IsotonicCurve
    from shelfsense.ranking.train import FeatureSpec, TrainConfig

logger = logging.getLogger(__name__)

FloatArray = np.ndarray[Any, np.dtype[np.float64]]
IntArray = np.ndarray[Any, np.dtype[np.int64]]
StrArray = np.ndarray[Any, np.dtype[np.str_]]

SIM_FOLDER: Final = "sim"
WORLD_FILE: Final = "world.npz"
DEFAULT_REPORT: Final = DEFAULT_REPORT_DIR / "sim_check.json"
POLICIES: Final = ("oracle", "ranker", "retriever", "random")
#: Truth probabilities are kept between this and 1 minus this (log-odds stay finite).
MIN_PROBABILITY: Final = 1e-5


# ------------------------------------------------------------------ config


@dataclass(frozen=True)
class ClickConfig:
    """The ``click:`` section of ``configs/sim.yaml`` (meanings are explained there)."""

    truth_seed: int = 100
    pool_size: int = 50
    slots: int = 12
    position_eta: float = 1.0
    click_odds: float = 10.0
    taste_std: float = 0.5
    seeds: tuple[int, ...] = (0, 1, 2)
    ctr_min: float = 0.005
    ctr_max: float = 0.10
    max_z: float = 4.0
    ranker_name: str = "ranker"
    ranker_alias: str = "staging"

    def __post_init__(self) -> None:
        for name in ("pool_size", "slots"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise SimError(f"click.{name} must be a whole number of at least 1")
        if self.slots > self.pool_size:
            raise SimError("click.slots can't be more than click.pool_size")
        if self.position_eta < 0:
            raise SimError("click.position_eta must be 0 or more")
        if self.click_odds <= 0:
            raise SimError("click.click_odds must be above 0")
        if self.taste_std < 0:
            raise SimError("click.taste_std must be 0 or more")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise SimError("click.seeds must be a non-empty list without repeats")
        if not 0 <= self.ctr_min < self.ctr_max <= 1:
            raise SimError("click.ctr_min and ctr_max need 0 <= ctr_min < ctr_max <= 1")
        if self.max_z <= 0:
            raise SimError("click.max_z must be above 0")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ClickConfig:
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise SimError(f"Unknown click setting(s): {sorted(unknown)}")
        values = dict(raw)
        if "seeds" in values:
            if not isinstance(values["seeds"], list):
                raise SimError("click.seeds must be a list")
            values["seeds"] = tuple(values["seeds"])
        return cls(**values)


def load_click_config(path: Path = DEFAULT_CONFIG) -> ClickConfig:
    """Read the ``click:`` section of ``configs/sim.yaml``."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run from the repository root.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = document.get("click")
    if not isinstance(section, dict):
        raise SimError(f"{path} needs a 'click:' section")
    return ClickConfig.from_mapping(section)


# ------------------------------------------------------------------ the world


@dataclass(frozen=True)
class SimWorld:
    """Every simulated shopper (a real test-week buyer) with their pool of articles.

    Each row is one shopper; its ``P`` columns are the shopper's pool, sorted by
    ranker@staging's calibrated probability, highest first (so the ranker's page is
    simply columns ``0 .. slots-1``).

    Attributes:
        customer_ids: shape ``(n,)``.
        article_ids: every article in some pool, shape ``(m,)``.
        candidates: positions in ``article_ids``, shape ``(n, P)``.
        served: ranker@staging's calibrated "will buy" probability, shape ``(n, P)``.
        truth: the held-out truth model's calibrated probability, shape ``(n, P)``.
        retriever_rank: the two-tower rank (1 = best) among the 200 candidates.
        label: 1.0 if the shopper really bought the article that week, else 0.0.
        info: model versions and counts (text), saved with the world.
    """

    customer_ids: StrArray
    article_ids: StrArray
    candidates: IntArray
    served: FloatArray
    truth: FloatArray
    retriever_rank: IntArray
    label: FloatArray
    info: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n, width = self.candidates.shape
        for name in ("served", "truth", "retriever_rank", "label"):
            if getattr(self, name).shape != (n, width):
                raise SimError(f"{name} must have the same shape as candidates {(n, width)}")
        if self.customer_ids.shape != (n,):
            raise SimError("One customer id per shopper")
        if n and (self.candidates.min() < 0 or self.candidates.max() >= len(self.article_ids)):
            raise SimError("candidates point outside article_ids")
        if np.any(np.diff(self.served, axis=1) > 1e-12):
            raise SimError("Each shopper's pool must be sorted by served, highest first")
        if not ((self.truth > 0) & (self.truth < 1)).all():
            raise SimError("truth probabilities must be strictly between 0 and 1")

    @property
    def n_shoppers(self) -> int:
        return int(self.candidates.shape[0])

    @property
    def pool_size(self) -> int:
        return int(self.candidates.shape[1])

    def save(self, path: Path) -> Path:
        """Write to one ``.npz`` file (plain arrays, no pickle)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(
            tmp,
            customer_ids=self.customer_ids,
            article_ids=self.article_ids,
            candidates=self.candidates,
            served=self.served,
            truth=self.truth,
            retriever_rank=self.retriever_rank,
            label=self.label,
            info=np.array(json.dumps(dict(self.info))),
        )
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: Path) -> SimWorld:
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Run `make sim-check` first.")
        with np.load(path, allow_pickle=False) as data:
            return cls(
                data["customer_ids"],
                data["article_ids"],
                data["candidates"].astype(np.int64),
                data["served"].astype(np.float64),
                data["truth"].astype(np.float64),
                data["retriever_rank"].astype(np.int64),
                data["label"].astype(np.float64),
                json.loads(str(data["info"])),
            )


# ------------------------------------------------------------------ the click model


def examination(slots: int, eta: float) -> FloatArray:
    """``P(looks at slot k) = (1 / k) ** eta`` for k = 1 .. slots."""
    out: FloatArray = (1.0 / np.arange(1, slots + 1, dtype=np.float64)) ** eta
    return out


def logit(p: FloatArray) -> FloatArray:
    out: FloatArray = np.log(p) - np.log1p(-p)
    return out


def sigmoid(x: FloatArray) -> FloatArray:
    out: FloatArray = np.exp(-np.logaddexp(0.0, -x))
    return out


class ClickModel:
    """One simulated world: fixed hidden taste (from ``seed``) and a position-based model.

    ``attraction[i, j]`` is shopper ``i``'s chance of clicking pool article ``j`` *if they
    look at it*; ``click_probability`` multiplies in the slot's examination chance.
    """

    def __init__(self, world: SimWorld, config: ClickConfig, seed: int) -> None:
        self.world = world
        self.config = config
        self.seed = seed
        rng = np.random.default_rng(seed)
        taste = rng.normal(0.0, config.taste_std, size=world.truth.shape)
        self.attraction: FloatArray = sigmoid(
            logit(world.truth) + math.log(config.click_odds) + taste
        )
        self.examination = examination(config.slots, config.position_eta)

    def click_probability(self, rows: IntArray, slates: IntArray) -> FloatArray:
        """Chance of a click on each shown article.

        Args:
            rows: which shoppers, shape ``(r,)``.
            slates: pool positions shown, slot 1 first, shape ``(r, s)`` with
                ``s <= slots``.
        """
        if slates.ndim != 2 or slates.shape[0] != rows.shape[0]:
            raise SimError("slates must have one row per shopper")
        if slates.shape[1] > self.config.slots:
            raise SimError(f"A page has at most {self.config.slots} slots")
        liked = np.take_along_axis(self.attraction[rows], slates, axis=1)
        out: FloatArray = liked * self.examination[: slates.shape[1]]
        return out

    def clicks(self, rows: IntArray, slates: IntArray, rng: np.random.Generator) -> FloatArray:
        """Roll the dice: 1.0 where the simulated shopper clicked, else 0.0."""
        p = self.click_probability(rows, slates)
        out: FloatArray = (rng.random(p.shape) < p).astype(np.float64)
        return out


# ------------------------------------------------------------------ sanity check


def policy_slates(name: str, model: ClickModel, rng: np.random.Generator) -> IntArray:
    """Pool positions each simple policy shows, slot 1 first, shape ``(n, slots)``."""
    world, slots = model.world, model.config.slots
    if name == "ranker":
        return np.tile(np.arange(slots, dtype=np.int64), (world.n_shoppers, 1))
    if name == "retriever":
        order = np.argsort(world.retriever_rank, axis=1, kind="stable")
    elif name == "oracle":
        order = np.argsort(-model.attraction, axis=1, kind="stable")
    elif name == "random":
        order = np.argsort(rng.random(world.candidates.shape), axis=1)
    else:
        raise SimError(f"Unknown policy {name!r}; use one of {list(POLICIES)}")
    out: IntArray = order[:, :slots].astype(np.int64)
    return out


@dataclass(frozen=True)
class PolicyClicks:
    """One policy in one simulated world."""

    expected_ctr: float  # expected clicks per shown article
    simulated_ctr: float  # clicks rolled with the dice, per shown article
    standard_error: float  # of simulated_ctr
    z: float  # (simulated - expected) / standard_error
    pages_with_click: float  # share of shoppers with at least one simulated click
    expected_ctr_by_slot: list[float]


def score_policy(model: ClickModel, slates: IntArray, rng: np.random.Generator) -> PolicyClicks:
    rows = np.arange(model.world.n_shoppers, dtype=np.int64)
    p = model.click_probability(rows, slates)
    clicked = model.clicks(rows, slates, rng)
    expected = float(p.mean())
    simulated = float(clicked.mean())
    # Clicks are independent coin flips with known chances p: variance of the mean is
    # sum p(1-p) / N^2.
    se = float(math.sqrt(float((p * (1 - p)).sum())) / p.size)
    return PolicyClicks(
        expected_ctr=expected,
        simulated_ctr=simulated,
        standard_error=se,
        z=(simulated - expected) / se if se > 0 else 0.0,
        pages_with_click=float((clicked.sum(axis=1) > 0).mean()),
        expected_ctr_by_slot=[float(v) for v in p.mean(axis=0)],
    )


def seed_checks(results: Mapping[str, PolicyClicks], config: ClickConfig) -> dict[str, bool]:
    """The four sanity checks for one simulated world (see the module doc)."""
    ranker = results["ranker"]
    by_slot = ranker.expected_ctr_by_slot
    return {
        "ranker_ctr_in_range": config.ctr_min <= ranker.expected_ctr <= config.ctr_max,
        "ctr_falls_with_slot": config.position_eta == 0
        or all(b < a for a, b in itertools.pairwise(by_slot)),
        "oracle_beats_ranker_beats_random": results["oracle"].expected_ctr
        > ranker.expected_ctr
        > results["random"].expected_ctr,
        "simulated_matches_expected": all(abs(r.z) <= config.max_z for r in results.values()),
    }


@dataclass
class SimReport:
    """What ``sim-check`` found (saved as JSON). Every click number is SIMULATED."""

    label: str
    config: dict[str, Any]
    world: dict[str, Any]
    per_seed: dict[str, dict[str, Any]]
    summary: dict[str, dict[str, Any]]
    checks: dict[str, bool]
    passed: bool
    seconds: float = 0.0
    peak_memory_mb: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"


def _mean_std(values: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": float(arr.mean()), "std": std, "values": [float(v) for v in arr]}


def world_summary(world: SimWorld) -> dict[str, Any]:
    return {
        "shoppers": world.n_shoppers,
        "articles": len(world.article_ids),
        "pool_size": world.pool_size,
        "truth_mean": float(world.truth.mean()),
        "served_mean": float(world.served.mean()),
        "bought_in_pool": float(world.label.mean()),
        **dict(world.info),
    }


def check_world(world: SimWorld, config: ClickConfig) -> SimReport:
    """Score oracle / ranker / retriever / random in one world per seed; run the checks."""
    if world.pool_size < config.slots:
        raise SimError(f"The world's pools hold {world.pool_size} articles, fewer than slots")
    start = time.perf_counter()
    per_seed: dict[str, dict[str, Any]] = {}
    all_checks: dict[str, bool] = {}
    for seed in config.seeds:
        model = ClickModel(world, config, seed)
        rng = np.random.default_rng(seed + 1_000_000)
        results = {
            name: score_policy(model, policy_slates(name, model, rng), rng) for name in POLICIES
        }
        checks = seed_checks(results, config)
        per_seed[str(seed)] = {
            "policies": {name: asdict(r) for name, r in results.items()},
            "checks": checks,
        }
        for name, ok in checks.items():
            all_checks[name] = all_checks.get(name, True) and ok
        logger.info(
            "Seed %d: ranker CTR %.4f (simulated %.4f), oracle %.4f, random %.4f; checks %s",
            seed,
            results["ranker"].expected_ctr,
            results["ranker"].simulated_ctr,
            results["oracle"].expected_ctr,
            results["random"].expected_ctr,
            "passed" if all(checks.values()) else "FAILED",
        )
    summary: dict[str, dict[str, Any]] = {
        name: {
            metric: _mean_std([per_seed[str(s)]["policies"][name][metric] for s in config.seeds])
            for metric in ("expected_ctr", "simulated_ctr", "pages_with_click")
        }
        for name in POLICIES
    }
    for name in POLICIES:
        slots = np.array(
            [per_seed[str(s)]["policies"][name]["expected_ctr_by_slot"] for s in config.seeds]
        )
        summary[name]["expected_ctr_by_slot"] = [float(v) for v in slots.mean(axis=0)]
    return SimReport(
        label="SIMULATED: clicks come from a click model, not from real shoppers",
        config=asdict(config),
        world=world_summary(world),
        per_seed=per_seed,
        summary=summary,
        checks=all_checks,
        passed=all(all_checks.values()),
        seconds=round(time.perf_counter() - start, 1),
        peak_memory_mb=round(peak_memory_mb(), 1),
    )


# ------------------------------------------------------------------ building the world


def train_truth_model(
    processed_dir: Path, spec: FeatureSpec, train_config: TrainConfig, seed: int
) -> tuple[lgb.Booster, dict[str, Any]]:
    """LightGBM (binary) on the val week's purchases, early stopping on the train week.

    Same features and LightGBM settings as ranker@staging, but other weeks of labels, so
    it is a different model that the served system never sees.
    """
    import lightgbm as lgb

    from shelfsense.ranking.train import Variant, read_groups, train_one

    learn, _ = read_groups(processed_dir, "val", spec, spec.features)
    stop, _ = read_groups(processed_dir, "train", spec, spec.features)
    # The same settings as ranker training: some (min_data_in_leaf ...) decide binning.
    params = {**dict(train_config.params), "verbosity": -1}
    learn_set = lgb.Dataset(
        learn.x,
        label=learn.y,
        group=learn.groups,
        feature_name=list(spec.features),
        categorical_feature=spec.categorical,
        params=params,
        free_raw_data=True,
    )
    stop_set = lgb.Dataset(
        stop.x,
        label=stop.y,
        group=stop.groups,
        feature_name=list(spec.features),
        categorical_feature=spec.categorical,
        params=params,
        reference=learn_set,
        free_raw_data=True,
    )
    booster, result = train_one(
        train_config, Variant("truth", "binary"), seed, learn_set, stop_set, spec.features
    )
    info = {
        "truth_learn_rows": learn.rows,
        "truth_stop_rows": stop.rows,
        "truth_best_round": result.best_round,
        "truth_seconds": result.seconds,
    }
    return booster, info


def top_pool(frame: pl.DataFrame, n: int) -> pl.DataFrame:
    """Each customer's ``n`` candidates with the highest ``served`` (ties: retriever rank)."""
    short = frame.group_by("customer_id").len().filter(pl.col("len") < n)
    if short.height:
        raise SimError(
            f"{short.height} customer(s) have fewer than {n} candidates; lower pool_size"
        )
    return (
        frame.sort(["customer_id", "served", "tt_rank"], descending=[False, True, False])
        .group_by("customer_id", maintain_order=True)
        .head(n)
    )


def build_world(
    processed_dir: Path,
    booster: lgb.Booster,
    spec: FeatureSpec,
    calibration: Calibration,
    truth: lgb.Booster,
    config: ClickConfig,
    info: Mapping[str, Any] | None = None,
) -> SimWorld:
    """Score the test week with both models, calibrate the truth, keep each pool."""
    from shelfsense.ranking.calibrate import IsotonicCurve
    from shelfsense.ranking.dataset import LABEL, RANKER_FOLDER

    folder = processed_dir / RANKER_FOLDER / "test"
    parts = sorted(folder.glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No ranker data in {folder}. Run `make ranker-dataset` first.")
    kept, all_raw, all_labels = [], [], []
    for path in parts:
        frame = pl.read_parquet(path)
        x = spec.matrix(frame)
        served = calibration.predict(np.asarray(booster.predict(x, raw_score=True), np.float64))
        raw = np.asarray(truth.predict(x, raw_score=True), dtype=np.float64)
        del x
        small = frame.select(
            "customer_id", "article_id", "tt_rank", pl.col(LABEL).cast(pl.Float64)
        ).with_columns(served=pl.Series(served), truth_raw=pl.Series(raw))
        all_raw.append(raw)
        all_labels.append(small[LABEL].to_numpy())
        kept.append(top_pool(small, config.pool_size))
        del frame
    curve: IsotonicCurve = IsotonicCurve.fit(np.concatenate(all_raw), np.concatenate(all_labels))
    del all_raw, all_labels
    rows = pl.concat(kept).sort("customer_id", maintain_order=True)
    n = config.pool_size
    articles = rows["article_id"].unique().sort()
    position = pl.DataFrame({"article_id": articles, "pos": np.arange(len(articles))})
    rows = rows.join(position, on="article_id", how="left", maintain_order="left")
    truth_prob = np.clip(
        curve.predict(rows["truth_raw"].to_numpy()), MIN_PROBABILITY, 1 - MIN_PROBABILITY
    )
    details = {k: str(v) for k, v in (info or {}).items()}
    details["truth_calibration_points"] = str(len(curve.x))
    world = SimWorld(
        rows["customer_id"].gather_every(n).cast(pl.String).to_numpy().astype(str),
        articles.cast(pl.String).to_numpy().astype(str),
        rows["pos"].to_numpy().astype(np.int64).reshape(-1, n),
        rows["served"].to_numpy().reshape(-1, n),
        truth_prob.reshape(-1, n),
        rows["tt_rank"].to_numpy().astype(np.int64).reshape(-1, n),
        rows[LABEL].to_numpy().reshape(-1, n),
        details,
    )
    logger.info(
        "World: %s shoppers x %d articles each, %s articles in all; truth mean %.4f %%.",
        f"{world.n_shoppers:,}",
        n,
        f"{len(world.article_ids):,}",
        100 * world.truth.mean(),
    )
    return world


def prepare_world(
    processed_dir: Path,
    config: ClickConfig,
    ranker_config: Path,
    reuse: bool = False,
) -> SimWorld:
    """Load ranker@staging + calibration, train the truth model, build + save the world.

    Saved to ``<processed>/sim/world.npz``; ``reuse=True`` reads it back instead.
    """
    from shelfsense.ranking.calibrate import load_calibration, load_ranker
    from shelfsense.ranking.train import load_train_config

    path = processed_dir / SIM_FOLDER / WORLD_FILE
    if reuse and path.is_file():
        logger.info("Reused %s.", path)
        return SimWorld.load(path)
    booster, spec, ranker = load_ranker(None, config.ranker_name, config.ranker_alias)
    calibration = load_calibration(None, config.ranker_name, config.ranker_alias)
    logger.info("Using %s version %s (calibrated).", ranker["model_name"], ranker["version"])
    truth, info = train_truth_model(
        processed_dir, spec, load_train_config(ranker_config), config.truth_seed
    )
    info["ranker_version"] = ranker["version"]
    world = build_world(processed_dir, booster, spec, calibration, truth, config, info)
    world.save(path)
    return world


def write_report(report: SimReport, path: Path = DEFAULT_REPORT) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.to_json(), encoding="utf-8")
    return path


def log_summary(report: SimReport) -> None:
    logger.info(
        "SIMULATED clicks per shown article (mean ± std over %d seeds):", len(report.per_seed)
    )
    for name, entry in report.summary.items():
        ctr = entry["expected_ctr"]
        pages = entry["pages_with_click"]
        logger.info(
            "  %-9s %.4f ± %.4f   pages with a click %.3f",
            name,
            ctr["mean"],
            ctr["std"],
            pages["mean"],
        )
    for name, ok in report.checks.items():
        logger.info("  check %-34s %s", name, "passed" if ok else "FAILED")
