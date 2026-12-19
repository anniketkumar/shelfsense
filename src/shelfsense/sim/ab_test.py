"""A simulated A/B test: does the bandit help, with proper statistics?

Everything here is **SIMULATED**. There is no real traffic (a PRD non-goal), so the
shoppers are the semi-synthetic ones of :mod:`shelfsense.sim.click_model`: real test-week
buyers whose clicks come from a held-out "truth" model plus position bias.

The experiment
--------------
1. **Split the shoppers.** Each shopper is put in *control* or *treatment* by a coin flip
   (``treatment_share``, 50/50), once, and stays there for the whole test.
2. **Run N days.** Every day, each shopper visits with probability ``visit_rate`` and sees
   one page of ``slots`` (12) articles from their pool.

   * **Control (ranker only):** the ranker's top 12, every visit.
   * **Treatment (ranker + bandit):** exactly what the API does (``serving/pipeline.py``):
     ``bandit-policy@staging`` picks the first ``slate_size`` slots (3) from the ranker's
     top ``n_candidates`` (20), the ranker fills the rest in its own order. The bandit
     keeps learning from every click, the way ``POST /v1/feedback`` teaches it
     (``serving/live_bandit.py``): each shown article it could have chosen is learnt
     with reward ``click_reward`` (0.2) if clicked, else 0.

   The shopper clicks with the click model's chances (:class:`ClickModel`).
3. **Measure, per arm:**

   * **CTR**: clicks per shown article.
   * **Coverage**: share of all articles in the shoppers' pools that were shown at least
     once in the arm (do we show more of the catalogue?).
   * **Novelty**: mean "surprise" of a shown article, ``-log2(popularity)``, where
     popularity is the share of buyers of the last ``popularity_days`` of the train
     split who bought it. Higher = less obvious articles.
4. **Statistics.** The unit that was randomised is the shopper, so every interval treats
   a shopper's clicks as one unit (clicks of one shopper are not independent):

   * CTR and novelty are *ratio metrics* (sum over shoppers / sum over shoppers). Their
     standard error comes from the **delta method**; the difference between arms gets a
     95 % interval and a two-sided z-test p-value. The relative lift's interval is built
     on the log scale.
   * Coverage is not a per-shopper number, so its interval comes from a **Poisson
     bootstrap** over shoppers.
   * A **sample-ratio mismatch** (SRM) check: a chi-square test that the arms got the
     share of shoppers they should. If it fails, the split is broken and nothing else
     can be trusted.
5. **Power analysis.** From the control arm's spread: the smallest CTR lift this test
   could reliably detect (80 % power, 5 % significance), and how many shoppers per arm
   it would take to detect a 1 %, 2 % or 5 % lift.
6. **Seeds.** Every seed is a new simulated world (hidden taste), a new split, new visits
   and new clicks. Report = mean ± sample std over seeds. The verdict is "better" or
   "worse" only if the 95 % interval excludes 0 in **every** seed, else "no significant
   difference" (the same rule as ``make bandit-replay``).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from statistics import NormalDist
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import numpy.typing as npt
import polars as pl
import yaml

from shelfsense.baselines import DEFAULT_REPORT_DIR
from shelfsense.data.ingest import peak_memory_mb
from shelfsense.sim import DEFAULT_CONFIG, SimError
from shelfsense.sim.click_model import (
    SIM_FOLDER,
    ClickConfig,
    ClickModel,
    FloatArray,
    IntArray,
    SimWorld,
)

if TYPE_CHECKING:
    from shelfsense.bandit.policies import BanditPolicy

logger = logging.getLogger(__name__)

INPUTS_FILE: Final = "ab_inputs.npz"
DEFAULT_REPORT: Final = DEFAULT_REPORT_DIR / "ab_test.json"
DEFAULT_PLOT: Final = DEFAULT_REPORT_DIR / "ab_test.png"
ARMS: Final = ("control", "treatment")
ARM_LABELS: Final[dict[str, str]] = {
    "control": "ranker only",
    "treatment": "ranker + bandit",
}
METRICS: Final = ("ctr", "coverage", "novelty")
METRIC_LABELS: Final[dict[str, str]] = {
    "ctr": "CTR",
    "coverage": "coverage",
    "novelty": "novelty",
}
LABEL: Final = "SIMULATED: shoppers and clicks come from a click model, not from real traffic"


# ------------------------------------------------------------------ config


@dataclass(frozen=True)
class ABConfig:
    """The ``ab:`` section of ``configs/sim.yaml`` (meanings are explained there)."""

    days: int = 14
    visit_rate: float = 0.2
    treatment_share: float = 0.5
    seeds: tuple[int, ...] = (0, 1, 2)
    click_reward: float = 0.2
    popularity_days: int = 7
    bootstrap: int = 200
    level: float = 0.95
    power: float = 0.8
    lifts_to_detect: tuple[float, ...] = (0.01, 0.02, 0.05)
    max_shoppers: int | None = None
    policy_name: str = "bandit-policy"
    policy_alias: str = "staging"
    retriever_name: str = "retriever"
    retriever_alias: str = "staging"
    device: str = "auto"
    batch_size: int = 1024

    def __post_init__(self) -> None:
        for name in ("days", "popularity_days", "bootstrap", "batch_size"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise SimError(f"ab.{name} must be a whole number of at least 1")
        if self.max_shoppers is not None and (
            not isinstance(self.max_shoppers, int) or self.max_shoppers < 2
        ):
            raise SimError("ab.max_shoppers must be null or a whole number of at least 2")
        for name in ("visit_rate", "treatment_share"):
            if not 0 < getattr(self, name) < 1:
                raise SimError(f"ab.{name} must be between 0 and 1")
        for name in ("level", "power"):
            if not 0.5 <= getattr(self, name) < 1:
                raise SimError(f"ab.{name} must be at least 0.5 and below 1")
        if not self.click_reward > 0:
            raise SimError("ab.click_reward must be above 0")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise SimError("ab.seeds must be a non-empty list without repeats")
        if not self.lifts_to_detect or any(v <= 0 for v in self.lifts_to_detect):
            raise SimError("ab.lifts_to_detect must be a non-empty list of numbers above 0")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ABConfig:
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise SimError(f"Unknown ab setting(s): {sorted(unknown)}")
        values = dict(raw)
        for name in ("seeds", "lifts_to_detect"):
            if name in values:
                if not isinstance(values[name], list):
                    raise SimError(f"ab.{name} must be a list")
                values[name] = tuple(values[name])
        return cls(**values)


def load_ab_config(path: Path = DEFAULT_CONFIG) -> ABConfig:
    """Read the ``ab:`` section of ``configs/sim.yaml``."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run from the repository root.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = document.get("ab")
    if not isinstance(section, dict):
        raise SimError(f"{path} needs an 'ab:' section")
    return ABConfig.from_mapping(section)


# ------------------------------------------------------------------ inputs


@dataclass(frozen=True)
class ABInputs:
    """What the treatment arm and the metrics need on top of the world.

    Attributes:
        user_vectors: two-tower vector of every shopper (the bandit's context), ``(n, D)``.
        item_vectors: two-tower vector of every world article, ``(m, D)``.
        novelty: ``-log2(popularity)`` of every world article, ``(m,)``.
        info: model versions and the popularity window (text).
    """

    user_vectors: FloatArray
    item_vectors: FloatArray
    novelty: FloatArray
    info: Mapping[str, str] = field(default_factory=dict)

    def check(self, world: SimWorld) -> None:
        if self.user_vectors.shape[0] != world.n_shoppers:
            raise SimError("One shopper vector per shopper of the world is needed")
        if self.item_vectors.shape[0] != len(world.article_ids):
            raise SimError("One article vector per article of the world is needed")
        if self.novelty.shape != (len(world.article_ids),):
            raise SimError("One novelty value per article of the world is needed")
        if self.user_vectors.shape[1] != self.item_vectors.shape[1]:
            raise SimError("Shopper and article vectors must have the same length")

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(
            tmp,
            user_vectors=self.user_vectors,
            item_vectors=self.item_vectors,
            novelty=self.novelty,
            info=np.array(json.dumps(dict(self.info))),
        )
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: Path) -> ABInputs:
        with np.load(path, allow_pickle=False) as data:
            return cls(
                data["user_vectors"].astype(np.float64),
                data["item_vectors"].astype(np.float64),
                data["novelty"].astype(np.float64),
                json.loads(str(data["info"])),
            )


def article_novelty(
    train: pl.LazyFrame, article_ids: Sequence[str], days: int
) -> tuple[FloatArray, dict[str, str]]:
    """``-log2(popularity)`` per article, popularity from the last ``days`` days of ``train``.

    Popularity = (buyers of the article + 1) / (buyers of anything + 1): the +1 keeps an
    article nobody bought finite (it gets the highest novelty).
    """
    last = train.select(pl.col("t_dat").max()).collect().item()
    if last is None:
        raise SimError("The train split is empty")
    first = last - dt.timedelta(days=days - 1)
    window = train.filter(pl.col("t_dat") >= first)
    buyers = int(window.select(pl.col("customer_id").n_unique()).collect().item())
    counts = (
        window.group_by("article_id")
        .agg(pl.col("customer_id").n_unique().alias("buyers"))
        .collect()
    )
    lookup = dict(zip(counts["article_id"].to_list(), counts["buyers"].to_list(), strict=True))
    n = np.array([lookup.get(str(a), 0) for a in article_ids], dtype=np.float64)
    novelty: FloatArray = -np.log2((n + 1.0) / (buyers + 1.0))
    info = {"popularity_from": str(first), "popularity_to": str(last), "buyers": str(buyers)}
    return novelty, info


def prepare_inputs(
    processed_dir: Path,
    world: SimWorld,
    config: ABConfig,
    expected_retriever: str = "",
    reuse: bool = False,
) -> ABInputs:
    """Two-tower vectors (``retriever@staging``) of every shopper and article + novelty.

    Saved to ``<processed>/sim/ab_inputs.npz``; ``reuse=True`` reads it back instead.
    """
    path = processed_dir / SIM_FOLDER / INPUTS_FILE
    if reuse and path.is_file():
        inputs = ABInputs.load(path)
        inputs.check(world)
        logger.info("Reused %s.", path)
        return inputs
    from shelfsense.data.split import SPLIT_FOLDER
    from shelfsense.ranking.dataset import (
        DatasetConfig,
        encode,
        load_retriever,
        pick_device,
        read_snapshot,
    )

    model, encoder, retriever = load_retriever(
        DatasetConfig(retriever_name=config.retriever_name, retriever_alias=config.retriever_alias)
    )
    if expected_retriever and expected_retriever != retriever["version"]:
        raise SimError(
            f"{config.policy_name}@{config.policy_alias} learnt with retriever version "
            f"{expected_retriever}, but {config.retriever_name}@{config.retriever_alias} is "
            f"version {retriever['version']}: its features would not match"
        )
    tables = read_snapshot(processed_dir, "test")
    users = pl.DataFrame({"customer_id": world.customer_ids.tolist()}).join(
        tables.users, on="customer_id", how="left", maintain_order="left"
    )
    items = pl.DataFrame({"article_id": world.article_ids.tolist()}).join(
        tables.items, on="article_id", how="left", maintain_order="left"
    )
    if users.height != world.n_shoppers or items.height != len(world.article_ids):
        raise SimError("Shoppers or articles of the world are missing from the test snapshot")
    device = pick_device(config.device)
    model = model.to(device)
    user_vectors = encode(model, encoder.users.encode(users), "user", device, config.batch_size)
    item_vectors = encode(model, encoder.items.encode(items), "item", device, config.batch_size)
    train = processed_dir / SPLIT_FOLDER / "train.parquet"
    if not train.is_file():
        raise FileNotFoundError(f"{train} not found. Run `make split` first.")
    novelty, info = article_novelty(
        pl.scan_parquet(train), world.article_ids.tolist(), config.popularity_days
    )
    inputs = ABInputs(
        user_vectors.detach().cpu().numpy().astype(np.float64),
        item_vectors.detach().cpu().numpy().astype(np.float64),
        novelty,
        {"retriever_version": retriever["version"], **info},
    )
    inputs.check(world)
    inputs.save(path)
    return inputs


# ------------------------------------------------------------------ statistics


def _z(level: float) -> float:
    return NormalDist().inv_cdf(0.5 + level / 2)


def two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


@dataclass(frozen=True)
class RatioStat:
    """``sum(num) / sum(den)`` over shoppers, with its delta-method variance."""

    value: float
    variance: float
    users: int
    per_user_variance: float  # variance of one shopper's linearised contribution

    @property
    def standard_error(self) -> float:
        return math.sqrt(self.variance)


def ratio_stat(num: npt.ArrayLike, den: npt.ArrayLike) -> RatioStat:
    """Delta method for a ratio of sums over independent shoppers (each ``den`` > 0).

    ``Var(R) ≈ (Var(y) - 2 R Cov(x, y) + R² Var(x)) / (N x̄²)``, with ``y`` = num and
    ``x`` = den per shopper. With one impression per shopper it is ``p (1 - p) / N``.
    """
    y = np.asarray(num, dtype=np.float64)
    x = np.asarray(den, dtype=np.float64)
    n = len(x)
    if n < 2 or np.any(x <= 0):
        raise SimError("A ratio metric needs at least 2 shoppers, each with den > 0")
    r = float(y.sum() / x.sum())
    linear = (y - r * x) / x.mean()
    per_user = float(linear.var(ddof=1))
    return RatioStat(r, per_user / n, n, per_user)


def compare(control: RatioStat, treatment: RatioStat, level: float) -> dict[str, Any]:
    """Treatment minus control: difference, relative lift, intervals and p-value."""
    z = _z(level)
    diff = treatment.value - control.value
    se = math.sqrt(control.variance + treatment.variance)
    out: dict[str, Any] = {
        "control": control.value,
        "treatment": treatment.value,
        "difference": diff,
        "difference_lower": diff - z * se,
        "difference_upper": diff + z * se,
        "p_value": two_sided_p(diff / se) if se > 0 else 1.0,
    }
    if control.value > 0 and treatment.value > 0:
        log_se = math.sqrt(
            control.variance / control.value**2 + treatment.variance / treatment.value**2
        )
        log_lift = math.log(treatment.value / control.value)
        out["lift"] = math.expm1(log_lift)
        out["lift_lower"] = math.expm1(log_lift - z * log_se)
        out["lift_upper"] = math.expm1(log_lift + z * log_se)
    else:
        out["lift"] = out["lift_lower"] = out["lift_upper"] = float("nan")
    out["excludes_zero"] = bool(out["difference_lower"] > 0 or out["difference_upper"] < 0)
    return out


def coverage_bootstrap(
    shown: Sequence[tuple[IntArray, IntArray]],
    n_articles: int,
    times: int,
    level: float,
    seed: int,
) -> dict[str, Any]:
    """Coverage of control vs treatment, with a Poisson bootstrap over shoppers.

    ``shown[arm]`` = (shopper of each shown pair, article of each shown pair), one pair
    per distinct (shopper, article) shown in that arm. Each draw gives every shopper a
    Poisson(1) weight; an article counts as covered if a shopper with weight > 0 saw it.
    """
    rng = np.random.default_rng([seed, 2])
    values = []
    draws = np.empty((times, 2))
    for a, (users, articles) in enumerate(shown):
        values.append(len(np.unique(articles)) / n_articles)
        if len(users) == 0:
            draws[:, a] = 0.0
            continue
        n_users = int(users.max()) + 1
        for t in range(times):
            weight = rng.poisson(1.0, n_users)[users]
            draws[t, a] = np.count_nonzero(np.bincount(articles, weights=weight, minlength=1))
        draws[:, a] /= n_articles
    tail = (1 - level) / 2
    diff = draws[:, 1] - draws[:, 0]
    ok = draws[:, 0] > 0
    lift = draws[ok, 1] / draws[ok, 0] - 1
    control, treatment = values
    share_below = float((diff <= 0).mean())
    share_above = float((diff >= 0).mean())
    out: dict[str, Any] = {
        "control": control,
        "treatment": treatment,
        "difference": treatment - control,
        "difference_lower": float(np.quantile(diff, tail)),
        "difference_upper": float(np.quantile(diff, 1 - tail)),
        # Bootstrap p-value: twice the share of draws on the far side of 0.
        "p_value": min(1.0, 2 * min(share_below, share_above)),
        "lift": treatment / control - 1 if control > 0 else float("nan"),
        "lift_lower": float(np.quantile(lift, tail)) if len(lift) else float("nan"),
        "lift_upper": float(np.quantile(lift, 1 - tail)) if len(lift) else float("nan"),
    }
    out["excludes_zero"] = bool(out["difference_lower"] > 0 or out["difference_upper"] < 0)
    return out


def srm_check(
    n_control: int, n_treatment: int, share: float, alpha: float = 0.001
) -> dict[str, Any]:
    """Sample-ratio mismatch: chi-square test (1 degree of freedom) of the arm sizes."""
    total = n_control + n_treatment
    expected = (total * (1 - share), total * share)
    chi2 = sum(
        (obs - exp) ** 2 / exp for obs, exp in zip((n_control, n_treatment), expected, strict=True)
    )
    p = math.erfc(math.sqrt(chi2 / 2))
    return {
        "control": n_control,
        "treatment": n_treatment,
        "expected_treatment_share": share,
        "chi2": chi2,
        "p_value": p,
        "passed": bool(p >= alpha),
    }


def power_analysis(control: RatioStat, users_per_arm: int, config: ABConfig) -> dict[str, Any]:
    """Smallest detectable CTR lift now, and shoppers per arm needed for set lifts.

    Two arms of ``N`` shoppers each, per-shopper variance ``s²`` of the linearised CTR:
    a difference ``d`` is detected with power ``1 - b`` at significance level ``a``
    (two-sided) when ``d ≥ (z_{1-a/2} + z_{1-b}) · √(2 s² / N)``, so
    ``N = 2 s² (z_{1-a/2} + z_{1-b})² / d²``.
    """
    alpha = 1 - config.level
    zsum = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(config.power)
    s2 = control.per_user_variance
    mde = zsum * math.sqrt(2 * s2 / users_per_arm)
    return {
        "alpha": alpha,
        "power": config.power,
        "control_ctr": control.value,
        "per_shopper_variance": s2,
        "users_per_arm": users_per_arm,
        "mde_absolute": mde,
        "mde_relative": mde / control.value if control.value > 0 else float("nan"),
        "users_per_arm_needed": {
            f"{lift:g}": math.ceil(2 * s2 * zsum**2 / (lift * control.value) ** 2)
            for lift in config.lifts_to_detect
        },
    }


# ------------------------------------------------------------------ the simulation


@dataclass
class ArmLog:
    """Per-shopper totals of one arm (only shoppers of that arm are non-zero)."""

    impressions: FloatArray
    clicks: FloatArray
    novelty: FloatArray
    daily_impressions: list[float] = field(default_factory=list)
    daily_clicks: list[float] = field(default_factory=list)

    @classmethod
    def empty(cls, n: int) -> ArmLog:
        return cls(np.zeros(n), np.zeros(n), np.zeros(n))

    def add(self, rows: IntArray, clicks: FloatArray, novelty: FloatArray) -> None:
        np.add.at(self.impressions, rows, clicks.shape[1])
        np.add.at(self.clicks, rows, clicks.sum(axis=1))
        np.add.at(self.novelty, rows, novelty.sum(axis=1))


def treatment_page(
    policy: BanditPolicy,
    world: SimWorld,
    inputs: ABInputs,
    row: int,
    n_candidates: int,
    slots: int,
    ids: tuple[str, ...],
) -> tuple[list[int], FloatArray, FloatArray]:
    """One treatment page, as the API builds it: the bandit's slots, then the ranker's.

    Returns the pool positions shown (slot 1 first), the candidate features and the
    priors (calibrated ranker probabilities) of the top ``n_candidates``.
    """
    from shelfsense.bandit.policies import Candidates

    prior = world.served[row, :n_candidates]
    features = np.column_stack([prior, inputs.item_vectors[world.candidates[row, :n_candidates]]])
    slate = policy.select(inputs.user_vectors[row], Candidates(ids, features, prior=prior))
    picked = list(slate.indices)
    chosen = set(picked)
    rest = [j for j in range(world.pool_size) if j not in chosen]
    return (picked + rest)[:slots], features, prior


def simulate_seed(
    world: SimWorld,
    inputs: ABInputs,
    state: Mapping[str, Any],
    click: ClickConfig,
    config: ABConfig,
    seed: int,
) -> tuple[dict[str, ArmLog], dict[str, tuple[IntArray, IntArray]], IntArray, dict[str, Any]]:
    """Run one seed: split, N days of visits, clicks, the bandit learning online."""
    from shelfsense.bandit.replay import policy_from_state

    n, slots = world.n_shoppers, click.slots
    k = min(int(state["n_candidates"]), world.pool_size)
    model = ClickModel(world, click, seed)
    rng = np.random.default_rng([seed, 46])
    treated = rng.random(n) < config.treatment_share
    visits = rng.random((config.days, n)) < config.visit_rate
    policy = policy_from_state(state, seed=seed)
    start_updates = policy.model.n_updates
    ids = tuple(str(j) for j in range(k))
    pool_novelty = inputs.novelty[world.candidates]
    logs = {arm: ArmLog.empty(n) for arm in ARMS}
    shown = {arm: np.zeros((n, world.pool_size), dtype=bool) for arm in ARMS}
    ranker_page = np.arange(slots, dtype=np.int64)
    bandit_slots = explored = 0
    for day in range(config.days):
        # Control: the ranker's top `slots`, every visit.
        rows = np.flatnonzero(visits[day] & ~treated)
        pages = np.tile(ranker_page, (len(rows), 1))
        clicks = model.clicks(rows, pages, rng)
        logs["control"].add(rows, clicks, np.take_along_axis(pool_novelty[rows], pages, axis=1))
        shown["control"][rows[:, None], pages] = True
        logs["control"].daily_impressions.append(float(clicks.size))
        logs["control"].daily_clicks.append(float(clicks.sum()))
        # Treatment: one shopper at a time, in a random order, learning after each page.
        rows = np.flatnonzero(visits[day] & treated)
        rng.shuffle(rows)
        day_impressions = day_clicks = 0.0
        for row in rows.tolist():
            page, features, prior = treatment_page(policy, world, inputs, row, k, slots, ids)
            one = np.array([row], dtype=np.int64)
            page_arr = np.array([page], dtype=np.int64)
            clicked = model.clicks(one, page_arr, rng)
            logs["treatment"].add(one, clicked, pool_novelty[row, page_arr])
            shown["treatment"][row, page] = True
            day_impressions += clicked.size
            day_clicks += float(clicked.sum())
            bandit_slots += min(policy.slate_size, k)
            explored += sum(1 for j in page[: policy.slate_size] if j >= policy.slate_size)
            # Learn every shown article the bandit could have chosen (as live_bandit.py).
            learn = [i for i, j in enumerate(page) if j < k]
            x = policy.features(inputs.user_vectors[row], features[[page[i] for i in learn]])
            for xi, i in zip(x, learn, strict=True):
                reward = config.click_reward * float(clicked[0, i])
                policy.model.update(xi, reward - float(prior[page[i]]))
        logs["treatment"].daily_impressions.append(day_impressions)
        logs["treatment"].daily_clicks.append(day_clicks)
    pairs: dict[str, tuple[IntArray, IntArray]] = {}
    for arm in ARMS:
        users, cols = np.nonzero(shown[arm])
        pairs[arm] = (users.astype(np.int64), world.candidates[users, cols].astype(np.int64))
    stats = {
        "bandit_updates": policy.model.n_updates - start_updates,
        "bandit_slots_outside_ranker_top": explored / max(bandit_slots, 1),
    }
    return logs, pairs, treated.astype(np.int64), stats


def analyse_seed(
    world: SimWorld,
    logs: Mapping[str, ArmLog],
    pairs: Mapping[str, tuple[IntArray, IntArray]],
    config: ABConfig,
    seed: int,
) -> dict[str, Any]:
    """Arms, comparisons (CTR, coverage, novelty), SRM and power for one seed."""
    ctr: dict[str, RatioStat] = {}
    nov: dict[str, RatioStat] = {}
    arms: dict[str, Any] = {}
    for arm in ARMS:
        log = logs[arm]
        seen = log.impressions > 0
        ctr[arm] = ratio_stat(log.clicks[seen], log.impressions[seen])
        nov[arm] = ratio_stat(log.novelty[seen], log.impressions[seen])
        arms[arm] = {
            "label": ARM_LABELS[arm],
            "shoppers": int(seen.sum()),
            "impressions": int(log.impressions.sum()),
            "clicks": int(log.clicks.sum()),
            "ctr": ctr[arm].value,
            # This arm's own CTR interval (delta method); the admin console shows it.
            "ctr_lower": ctr[arm].value - _z(config.level) * ctr[arm].standard_error,
            "ctr_upper": ctr[arm].value + _z(config.level) * ctr[arm].standard_error,
            "novelty": nov[arm].value,
            "daily_ctr": [
                c / i if i else 0.0
                for c, i in zip(log.daily_clicks, log.daily_impressions, strict=True)
            ],
        }
    coverage = coverage_bootstrap(
        [pairs["control"], pairs["treatment"]],
        len(world.article_ids),
        config.bootstrap,
        config.level,
        seed,
    )
    for arm in ARMS:
        arms[arm]["coverage"] = coverage[arm]
    return {
        "srm": srm_check(
            arms["control"]["shoppers"], arms["treatment"]["shoppers"], config.treatment_share
        ),
        "arms": arms,
        "comparisons": {
            "ctr": compare(ctr["control"], ctr["treatment"], config.level),
            "coverage": coverage,
            "novelty": compare(nov["control"], nov["treatment"], config.level),
        },
        "power": power_analysis(
            ctr["control"],
            min(arms["control"]["shoppers"], arms["treatment"]["shoppers"]),
            config,
        ),
    }


def mean_std(values: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": float(arr.mean()), "std": std, "values": [float(v) for v in arr]}


def verdict(comparisons: Sequence[Mapping[str, Any]], higher: str, lower: str) -> str:
    """``higher``/``lower`` only if the interval excludes 0 the same way in every seed."""
    if all(c["difference_lower"] > 0 for c in comparisons):
        return higher
    if all(c["difference_upper"] < 0 for c in comparisons):
        return lower
    return "no significant difference"


@dataclass
class ABReport:
    """What ``make ab-test`` found (saved as JSON). Every number is SIMULATED."""

    label: str
    config: dict[str, Any]
    click_config: dict[str, Any]
    world: dict[str, Any]
    policy: dict[str, Any]
    per_seed: dict[str, dict[str, Any]]
    summary: dict[str, Any]
    verdicts: dict[str, str]
    srm_passed: bool
    seconds: float = 0.0
    peak_memory_mb: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"


def subsample(
    world: SimWorld, inputs: ABInputs, n: int, seed: int = 0
) -> tuple[SimWorld, ABInputs]:
    """The first ``n`` shoppers of a fixed shuffle (a quick smoke run)."""
    if n >= world.n_shoppers:
        return world, inputs
    rows = np.sort(np.random.default_rng(seed).permutation(world.n_shoppers)[:n])
    small = SimWorld(
        world.customer_ids[rows],
        world.article_ids,
        world.candidates[rows],
        world.served[rows],
        world.truth[rows],
        world.retriever_rank[rows],
        world.label[rows],
        world.info,
    )
    return small, ABInputs(inputs.user_vectors[rows], inputs.item_vectors, inputs.novelty,
                           inputs.info)  # fmt: skip


def run_ab_test(
    world: SimWorld,
    inputs: ABInputs,
    state: Mapping[str, Any],
    click: ClickConfig,
    config: ABConfig,
    policy_info: Mapping[str, str] | None = None,
) -> ABReport:
    """Every seed of the simulated A/B test, then the summary and the verdicts."""
    if world.pool_size < click.slots:
        raise SimError(f"The world's pools hold {world.pool_size} articles, fewer than slots")
    ranker_version = str(state.get("ranker_version", ""))
    if ranker_version and ranker_version != str(world.info.get("ranker_version", ranker_version)):
        raise SimError(
            f"The bandit policy learnt on ranker version {ranker_version}, but the world was "
            f"built with version {world.info.get('ranker_version')}. Run `make sim-check` "
            "again (or re-run `make bandit-replay`) so both use the same ranker"
        )
    inputs.check(world)
    if config.max_shoppers is not None:
        world, inputs = subsample(world, inputs, config.max_shoppers)
    start = time.perf_counter()
    per_seed: dict[str, dict[str, Any]] = {}
    for seed in config.seeds:
        t0 = time.perf_counter()
        logs, pairs, _, stats = simulate_seed(world, inputs, state, click, config, seed)
        result = analyse_seed(world, logs, pairs, config, seed)
        result["bandit"] = stats
        result["seconds"] = round(time.perf_counter() - t0, 1)
        per_seed[str(seed)] = result
        c = result["comparisons"]["ctr"]
        logger.info(
            "Seed %d: CTR control %.5f, treatment %.5f, lift %+.2f %% [%+.2f, %+.2f], p %.3f "
            "(%.0f s).",
            seed,
            c["control"],
            c["treatment"],
            100 * c["lift"],
            100 * c["lift_lower"],
            100 * c["lift_upper"],
            c["p_value"],
            result["seconds"],
        )
    seeds = [per_seed[str(s)] for s in config.seeds]
    summary: dict[str, Any] = {}
    for metric in METRICS:
        comps = [s["comparisons"][metric] for s in seeds]
        summary[metric] = {
            key: mean_std([c[key] for c in comps])
            for key in ("control", "treatment", "difference", "lift", "p_value")
        }
    summary["power"] = {
        key: mean_std([s["power"][key] for s in seeds])
        for key in ("mde_absolute", "mde_relative", "users_per_arm")
    }
    summary["power"]["users_per_arm_needed"] = {
        lift: mean_std([s["power"]["users_per_arm_needed"][lift] for s in seeds])
        for lift in seeds[0]["power"]["users_per_arm_needed"]
    }
    verdicts = {
        "ctr": verdict([s["comparisons"]["ctr"] for s in seeds], "better", "worse"),
        "coverage": verdict([s["comparisons"]["coverage"] for s in seeds], "higher", "lower"),
        "novelty": verdict([s["comparisons"]["novelty"] for s in seeds], "higher", "lower"),
    }
    config_dict = asdict(config)
    return ABReport(
        label=LABEL,
        config=config_dict,
        click_config=asdict(click),
        world={
            "shoppers": world.n_shoppers,
            "articles": len(world.article_ids),
            "pool_size": world.pool_size,
            **dict(world.info),
            **{f"inputs_{k}": v for k, v in inputs.info.items()},
        },
        policy={
            "name": str(state.get("policy", "")),
            "settings": dict(state.get("settings", {})),
            "slate_size": int(state["slate_size"]),
            "n_candidates": int(state["n_candidates"]),
            "ranker_version": ranker_version,
            **dict(policy_info or {}),
        },
        per_seed=per_seed,
        summary=summary,
        verdicts=verdicts,
        srm_passed=all(s["srm"]["passed"] for s in seeds),
        seconds=round(time.perf_counter() - start, 1),
        peak_memory_mb=round(peak_memory_mb(), 1),
    )


# ------------------------------------------------------------------ loading


def load_world_and_policy(
    processed_dir: Path, config: ABConfig
) -> tuple[SimWorld, dict[str, Any], dict[str, str]]:
    """The saved world (``make sim-check``) and ``bandit-policy@staging`` with its version."""
    import mlflow
    from mlflow.tracking import MlflowClient

    from shelfsense.bandit.replay import load_policy
    from shelfsense.sim.click_model import WORLD_FILE
    from shelfsense.tracking import tracking_uri

    world = SimWorld.load(processed_dir / SIM_FOLDER / WORLD_FILE)
    _, state = load_policy(None, config.policy_name, config.policy_alias)
    mlflow.set_tracking_uri(tracking_uri())
    version = MlflowClient().get_model_version_by_alias(config.policy_name, config.policy_alias)
    info = {"model_name": config.policy_name, "alias": config.policy_alias,
            "version": str(version.version)}  # fmt: skip
    logger.info(
        "World: %s shoppers; policy %s version %s (%s).",
        f"{world.n_shoppers:,}",
        config.policy_name,
        info["version"],
        state.get("policy"),
    )
    return world, state, info


# ------------------------------------------------------------------ report + chart


def write_report(report: ABReport, path: Path = DEFAULT_REPORT) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(report.to_json(), encoding="utf-8")
    os.replace(tmp, path)
    return path


def plot_ab(report: ABReport, path: Path = DEFAULT_PLOT) -> Path:
    """Left: lift of each metric with its 95 % interval, per seed. Right: CTR by day."""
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
    seeds = list(report.per_seed)
    markers = ["o", "s", "D", "^", "v"]
    level = round(100 * report.config["level"])
    with plt.rc_context({"font.family": family, "font.size": 9}):
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(9.5, 4.0), dpi=150, gridspec_kw={"width_ratios": [1.1, 1]}
        )
        for m, metric in enumerate(METRICS):
            for s, seed in enumerate(seeds):
                c = report.per_seed[seed]["comparisons"][metric]
                y = 100 * c["lift"]
                lo, hi = 100 * c["lift_lower"], 100 * c["lift_upper"]
                left.errorbar(
                    m + (s - (len(seeds) - 1) / 2) * 0.18,
                    y,
                    yerr=[[max(y - lo, 0.0)], [max(hi - y, 0.0)]],
                    fmt=markers[s % len(markers)],
                    color="#000000",
                    mfc="#ffffff",
                    ms=5,
                    lw=1,
                    capsize=2,
                    label=f"seed {seed}" if m == 0 else None,
                )
        left.axhline(0, color="#000000", lw=0.8, ls=":")
        left.set_xticks(range(len(METRICS)))
        left.set_xticklabels([METRIC_LABELS[m] for m in METRICS])
        left.set_ylabel("treatment vs control (%)")
        left.set_title(f"Lift with {level} % intervals (SIMULATED)", loc="left")
        left.legend(frameon=False, ncol=len(seeds), loc="lower center",
                    bbox_to_anchor=(0.5, -0.3))  # fmt: skip
        for arm, style in (("control", "-"), ("treatment", "--")):
            daily = np.array([report.per_seed[s]["arms"][arm]["daily_ctr"] for s in seeds])
            days = np.arange(1, daily.shape[1] + 1)
            right.plot(days, 100 * daily.mean(axis=0), style, color="#000000", lw=1.2,
                       label=ARM_LABELS[arm])  # fmt: skip
        right.set_xlabel("day")
        right.set_ylabel("CTR (%), mean over seeds")
        right.set_title("Click rate by day (SIMULATED)", loc="left")
        right.legend(frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.3))
        for ax in (left, right):
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path


def log_summary(report: ABReport) -> None:
    logger.info("SIMULATED A/B test, mean ± std over %d seeds:", len(report.per_seed))
    for metric in METRICS:
        s = report.summary[metric]
        logger.info(
            "  %-9s control %.5f, treatment %.5f, lift %+.2f %% ± %.2f: %s",
            METRIC_LABELS[metric],
            s["control"]["mean"],
            s["treatment"]["mean"],
            100 * s["lift"]["mean"],
            100 * s["lift"]["std"],
            report.verdicts[metric],
        )
    power = report.summary["power"]
    logger.info(
        "  smallest CTR lift this test can detect (%.0f %% power): %.2f %%",
        100 * report.config["power"],
        100 * power["mde_relative"]["mean"],
    )
    logger.info(
        "  sample-ratio check %s. %.0f s, peak %.0f MB.",
        "passed" if report.srm_passed else "FAILED",
        report.seconds,
        report.peak_memory_mb,
    )
