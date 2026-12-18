"""Train the LightGBM ranker, pick the best setting on validation, and register it.

The retriever finds 200 candidates per customer; the ranker re-orders them so the
articles the customer is most likely to buy come first. The final list is the top 12.

What one run does (data from ``make ranker-dataset``)::

    learn from      train groups: candidates for 2020-09-02 .. 09-08 (only groups with a purchase)
    stop early on   val groups that have at least one bought candidate, NDCG@12
    choose on       every val buyer, MAP@12 of the re-ordered top 12
    score once on   every test buyer (2020-09-16 .. 09-22)

1. **Features to numbers.** :class:`FeatureSpec` turns each candidate row into one row
   of numbers. Text columns (product group, colour ...) become category codes, using
   the categories seen in the train groups only; a category never seen in train
   becomes "missing". True/false becomes 1/0.
2. **Training** (per variant, per seed). LightGBM grows one small decision tree per
   *round*. ``lambdarank`` learns the order *inside* each customer's group (bought
   articles above the rest); ``binary`` (the comparison in ADR-003) learns "bought or
   not" for each row on its own. After every round the model is scored on the val
   groups (NDCG@12). The best round is kept (**a tie goes to the later round**);
   training stops after ``patience`` rounds without a new best (*early stopping*).
3. **Choosing.** Every variant is trained with every seed (the seed changes which rows
   and features each tree sees). Each model re-orders every val buyer's 200 candidates
   and the top 12 are scored with the same metrics as every other model
   (``docs/eval_report.md``). The variant with the best **mean** val MAP@12 wins.
4. **Test.** Only the chosen variant's seeds are scored on the test week. The
   retriever's own order (no ranker) is scored too, as the reference line.
5. **Log and register.** One MLflow run per (variant, seed). The chosen variant's seed
   with the best val MAP@12 is saved as an MLflow model with its ``ranker_features.json``
   and registered as ``ranker@staging``. A feature importance chart (how much each
   feature helped the chosen variant, mean over its seeds) is saved next to the report.

Two different "NDCG@12" numbers appear, on purpose:

* **LightGBM's**, used only for early stopping. It only knows the 200 candidates, so a
  customer whose purchases are all among the candidates can reach 1.0.
* **Ours** (``shelfsense.eval.metrics``), used for every comparison. It counts *every*
  article the customer bought, including those the retriever missed, so it is much
  lower and comparable with the baselines.

Run it with ``make train-ranker`` or ``shelfsense train-ranker``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final

import lightgbm as lgb
import numpy as np
import polars as pl
import yaml

from shelfsense.baselines import DEFAULT_REPORT_DIR
from shelfsense.baselines.popularity import buyer_counts, purchases_by_customer
from shelfsense.data.ingest import DEFAULT_OUT_DIR, peak_memory_mb
from shelfsense.data.split import SPLIT_FOLDER
from shelfsense.eval.metrics import evaluate
from shelfsense.ranking import DEFAULT_CONFIG, RankingError
from shelfsense.ranking.dataset import LABEL, RANKER_FOLDER, SUMMARY_FILE
from shelfsense.ranking.features import ITEM_ID, USER_ID

logger = logging.getLogger(__name__)

DEFAULT_REPORT: Final = DEFAULT_REPORT_DIR / "ranker.json"
DEFAULT_PLOT: Final = DEFAULT_REPORT_DIR / "ranker_feature_importance.png"
MODEL_ARTIFACT: Final = "model"
SPEC_FILE: Final = "ranker_features.json"
SCORE: Final = "score"
OBJECTIVES: Final = ("lambdarank", "binary")
# Which history counts as "popular before the week" for novelty, like the other models.
HISTORY_SPLITS: Final = {"val": ("train",), "test": ("train", "val")}
RETRIEVER_ORDER: Final = "retriever-order"

# ------------------------------------------------------------------ config


@dataclass(frozen=True)
class Variant:
    """One setting to compare on validation (everything else is shared)."""

    name: str
    objective: str = "lambdarank"

    def __post_init__(self) -> None:
        if self.objective not in OBJECTIVES:
            raise RankingError(
                f"Variant {self.name!r}: objective must be one of {list(OBJECTIVES)}, "
                f"got {self.objective!r}"
            )


@dataclass(frozen=True)
class TrainConfig:
    """The ``train:`` and ``register:`` sections of ``configs/ranker.yaml``."""

    variants: tuple[Variant, ...] = (Variant("lambdarank"),)
    seeds: tuple[int, ...] = (0, 1, 2)
    max_rounds: int = 1000
    patience: int = 50
    eval_at: int = 12
    ks: tuple[int, ...] = (12,)
    select_metric: str = "map@12"
    params: Mapping[str, Any] = field(default_factory=dict)
    experiment: str = "ranking"
    model_name: str = "ranker"
    alias: str = "staging"

    def __post_init__(self) -> None:
        for name in ("max_rounds", "patience", "eval_at"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise RankingError(f"train.{name} must be a whole number of at least 1")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise RankingError("train.seeds must be a non-empty list without repeats")
        if not self.variants:
            raise RankingError("train.variants must list at least one variant")
        names = [v.name for v in self.variants]
        if len(set(names)) != len(names):
            raise RankingError(f"train.variants names must be unique, got {names}")
        if not self.ks or any(k < 1 for k in self.ks):
            raise RankingError("train.ks must be a list of whole numbers >= 1")
        allowed = {f"{m}@{k}" for m in ("map", "ndcg", "recall", "precision") for k in self.ks}
        if self.select_metric not in allowed:
            raise RankingError(
                f"train.select_metric must be one of {sorted(allowed)}, got {self.select_metric!r}"
            )
        # These are set by the code, so a value in the config would be silently ignored.
        reserved = {"objective", "metric", "eval_at", "seed", "verbosity", "num_iterations"}
        clash = reserved & set(self.params)
        if clash:
            raise RankingError(f"train.params must not set {sorted(clash)} (set by the code)")

    @property
    def top_k(self) -> int:
        """How many re-ordered articles to keep per customer for scoring."""
        return max(self.ks)


def load_train_config(path: Path = DEFAULT_CONFIG) -> TrainConfig:
    """Read the ``train:`` and ``register:`` sections of ``configs/ranker.yaml``."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run from the repository root.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    train = document.get("train")
    register = document.get("register") or {}
    if not isinstance(train, dict) or not isinstance(register, dict):
        raise RankingError(f"{path} needs a 'train:' section (and 'register:' is a mapping)")
    known = {f.name for f in fields(TrainConfig)} - {"model_name", "alias"}
    unknown = set(train) - known
    if unknown:
        raise RankingError(f"Unknown train setting(s): {sorted(unknown)}")
    unknown = set(register) - {"model_name", "alias"}
    if unknown:
        raise RankingError(f"Unknown register setting(s): {sorted(unknown)}")
    values: dict[str, Any] = dict(train)
    if "variants" in values:
        raw = values["variants"]
        if not isinstance(raw, list) or not all(isinstance(v, dict) for v in raw):
            raise RankingError("train.variants must be a list of {name, objective} mappings")
        try:
            values["variants"] = tuple(Variant(**v) for v in raw)
        except TypeError as error:
            raise RankingError(f"train.variants: {error}") from error
    for key in ("seeds", "ks"):
        if key in values:
            if not isinstance(values[key], list):
                raise RankingError(f"train.{key} must be a list")
            values[key] = tuple(values[key])
    if "params" in values and not isinstance(values["params"], dict):
        raise RankingError("train.params must be a mapping of LightGBM settings")
    values.update({k: str(v) for k, v in register.items()})
    return TrainConfig(**values)


# ------------------------------------------------------------------ features -> numbers


#: Rows turned into numbers at once by :meth:`FeatureSpec.matrix` (about 70 MB of
#: float32 for 18 features; keeps memory flat on the 28-million-row training data).
MATRIX_CHUNK_ROWS: Final = 1_000_000


@dataclass(frozen=True)
class FeatureSpec:
    """Which columns the ranker reads, in which order, and the category codes.

    Saved with the model as ``ranker_features.json``, so serving builds exactly the
    same numbers as training.
    """

    features: tuple[str, ...]
    categories: Mapping[str, tuple[str, ...]]  # column -> categories; code = position

    @property
    def categorical(self) -> list[str]:
        return [c for c in self.features if c in self.categories]

    @classmethod
    def fit(cls, frame: pl.DataFrame, features: Sequence[str]) -> FeatureSpec:
        """Learn the category lists from ``frame`` (the train groups)."""
        missing = [c for c in features if c not in frame.columns]
        if missing:
            raise RankingError(f"Ranker data has no column(s) {missing}")
        categories = {}
        for name in features:
            dtype = frame.schema[name]
            if isinstance(dtype, pl.Enum):
                # An Enum already has a fixed list (for example the age buckets).
                categories[name] = tuple(str(c) for c in dtype.categories)
            elif _is_category(dtype):
                seen = frame[name].cast(pl.String).drop_nulls().unique().sort()
                categories[name] = tuple(seen.to_list())
        return cls(tuple(features), categories)

    def matrix(self, frame: pl.DataFrame) -> np.ndarray[Any, np.dtype[np.float32]]:
        """One float32 row per candidate. Missing values and unseen categories = NaN."""
        missing = [c for c in self.features if c not in frame.columns]
        if missing:
            raise RankingError(f"Ranker input has no column(s) {missing}")
        # One `select` turns every column into float32 (categories become their code):
        # Polars runs one query instead of one per column, which matters for the API's
        # 200-row tables (#44). Large training tables are done in slices of
        # MATRIX_CHUNK_ROWS rows, so only one slice is ever copied at a time.
        exprs = [self._column_expr(name) for name in self.features]
        x = np.empty((frame.height, len(self.features)), dtype=np.float32)
        for start in range(0, frame.height, MATRIX_CHUNK_ROWS):
            part = frame.slice(start, MATRIX_CHUNK_ROWS).select(exprs)
            x[start : start + part.height] = part.to_numpy()
        return x

    def _column_expr(self, name: str) -> pl.Expr:
        """``name`` as float32: category -> its code (unseen -> null), null -> NaN."""
        column = pl.col(name)
        if name in self.categories:
            known = self.categories[name]
            column = column.cast(pl.String).replace_strict(
                known, range(len(known)), default=None, return_dtype=pl.Int64
            )
        return column.cast(pl.Float32).fill_null(float("nan")).alias(name)

    def to_json(self) -> str:
        data = {
            "features": list(self.features),
            "categories": {k: list(v) for k, v in self.categories.items()},
        }
        return json.dumps(data, indent=2) + "\n"

    def save(self, folder: Path) -> Path:
        path = folder / SPEC_FILE
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> FeatureSpec:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            tuple(data["features"]),
            {k: tuple(v) for k, v in data["categories"].items()},
        )


def _is_category(dtype: pl.DataType) -> bool:
    """Text columns (product group, colour ...) become category codes."""
    return isinstance(dtype, pl.Enum | pl.Categorical) or dtype == pl.String


# ------------------------------------------------------------------ reading the groups


def _parts(processed_dir: Path, split: str) -> list[Path]:
    folder = processed_dir / RANKER_FOLDER / split
    parts = sorted(folder.glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No ranker data in {folder}. Run `make ranker-dataset` first.")
    return parts


def read_dataset_summary(processed_dir: Path) -> dict[str, Any]:
    """``ranker.json`` written by ``make ranker-dataset`` (features, retriever version)."""
    path = processed_dir / RANKER_FOLDER / SUMMARY_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `make ranker-dataset` first.")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def group_sizes(customers: pl.Series) -> np.ndarray[Any, np.dtype[np.int32]]:
    """Rows per group, in order. Each customer's rows must be one block."""
    runs = customers.rle()
    if runs.struct.field("value").n_unique() != len(runs):
        raise RankingError("Ranker rows are not grouped by customer (rows of one customer split)")
    return runs.struct.field("len").to_numpy().astype(np.int32)


def only_groups_with_purchase(frame: pl.DataFrame) -> pl.DataFrame:
    """Keep the customers with at least one bought candidate (row order unchanged)."""
    return frame.filter(pl.col(LABEL).max().over(USER_ID) > 0)


@dataclass
class GroupData:
    """Numbers ready for LightGBM: features, labels and group sizes."""

    x: np.ndarray[Any, np.dtype[np.float32]]
    y: np.ndarray[Any, np.dtype[np.float32]]
    groups: np.ndarray[Any, np.dtype[np.int32]]

    @property
    def rows(self) -> int:
        return int(self.x.shape[0])


def read_groups(
    processed_dir: Path, split: str, spec: FeatureSpec | None, features: Sequence[str]
) -> tuple[GroupData, FeatureSpec]:
    """All groups of ``split`` with at least one bought candidate, as numbers.

    With ``spec=None`` (the train split) the category lists are learned from the data
    first (a quick pass that reads only the text columns). Then the part files are read
    one at a time and turned into numbers, so the full table is never in memory.
    """
    parts = _parts(processed_dir, split)
    if spec is None:
        schema = pl.read_parquet_schema(parts[0])
        missing = [c for c in features if c not in schema]
        if missing:
            raise RankingError(f"Ranker data has no column(s) {missing}")
        text = [c for c in features if _is_category(schema[c])]
        sample = pl.concat(
            [
                only_groups_with_purchase(
                    pl.read_parquet(p, columns=[USER_ID, LABEL, *text])
                ).select(text)
                for p in parts
            ],
            how="vertical_relaxed",
        )
        spec = FeatureSpec(tuple(features), FeatureSpec.fit(sample, text).categories)
    xs, ys, groups = [], [], []
    for path in parts:
        frame = only_groups_with_purchase(pl.read_parquet(path))
        if frame.height:
            xs.append(spec.matrix(frame))
            ys.append(frame[LABEL].cast(pl.Float32).to_numpy())
            groups.append(group_sizes(frame[USER_ID]))
        del frame
    if not xs:
        raise RankingError(f"{split}: no group has a bought candidate, nothing to learn from")
    x = xs[0] if len(xs) == 1 else np.concatenate(xs)
    del xs
    return GroupData(x=x, y=np.concatenate(ys), groups=np.concatenate(groups)), spec


# ------------------------------------------------------------------ training


def lgb_params(config: TrainConfig, variant: Variant, seed: int) -> dict[str, Any]:
    """The LightGBM settings of one model (shared ``params`` + objective + seed)."""
    return {
        **dict(config.params),
        "objective": variant.objective,
        # LightGBM's NDCG on the candidates, only for early stopping (see module doc).
        "metric": "ndcg",
        "eval_at": [config.eval_at],
        # One seed sets every random choice (which rows and features each tree sees).
        "seed": seed,
        "verbosity": -1,
    }


class _EarlyStopping:
    """Keep the best round; **a tie goes to the later round**; stop after ``patience``.

    LightGBM's own early stopping keeps the *earlier* round on a tie, which breaks the
    project rule, hence this small callback.
    """

    order = 30  # run after LightGBM's own callbacks

    def __init__(self, patience: int, metric: str) -> None:
        self.patience = patience
        self.metric = metric
        self.best = -math.inf
        self.best_round = 0
        self.history: list[float] = []

    def __call__(self, env: lgb.callback.CallbackEnv) -> None:
        values = [r[2] for r in env.evaluation_result_list or [] if r[1] == self.metric]
        if not values:
            raise RankingError(f"LightGBM did not report {self.metric} on the val groups")
        value = float(values[0])
        self.history.append(value)
        current = env.iteration + 1  # rounds counted from 1
        if value >= self.best:
            self.best, self.best_round = value, current
        elif current - self.best_round >= self.patience:
            raise lgb.callback.EarlyStopException(
                self.best_round - 1, list(env.evaluation_result_list or [])
            )


@dataclass
class SeedResult:
    """One trained model (one variant, one seed)."""

    variant: str
    seed: int
    best_round: int
    rounds_run: int
    history: list[float]  # LightGBM val NDCG@eval_at after each round
    lgb_val_ndcg: float
    val: dict[str, float] = field(default_factory=dict)
    test: dict[str, float] | None = None
    importance: dict[str, float] = field(default_factory=dict)  # gain share per feature
    seconds: float = 0.0
    run_id: str | None = None


def importance_shares(booster: lgb.Booster, features: Sequence[str]) -> dict[str, float]:
    """Each feature's share of the total *gain* (how much it improved the trees), 0 .. 1."""
    gain = booster.feature_importance(importance_type="gain", iteration=booster.best_iteration)
    total = float(gain.sum())
    return {
        name: (float(value) / total if total else 0.0)
        for name, value in zip(features, gain, strict=True)
    }


def train_one(
    config: TrainConfig,
    variant: Variant,
    seed: int,
    train_set: lgb.Dataset,
    val_set: lgb.Dataset,
    features: Sequence[str],
) -> tuple[lgb.Booster, SeedResult]:
    """Train one model with early stopping on LightGBM val NDCG@eval_at."""
    start = time.perf_counter()
    metric = f"ndcg@{config.eval_at}"
    stopper = _EarlyStopping(config.patience, metric)
    booster = lgb.train(
        lgb_params(config, variant, seed),
        train_set,
        num_boost_round=config.max_rounds,
        valid_sets=[val_set],
        valid_names=["val"],
        callbacks=[stopper],
    )
    # LightGBM keeps every round it grew; predictions use only the best ones.
    booster.best_iteration = stopper.best_round
    result = SeedResult(
        variant=variant.name,
        seed=seed,
        best_round=stopper.best_round,
        rounds_run=len(stopper.history),
        history=stopper.history,
        lgb_val_ndcg=stopper.best,
        importance=importance_shares(booster, features),
        seconds=round(time.perf_counter() - start, 1),
    )
    logger.info(
        "%s seed %d: best round %d of %d, LightGBM val %s %.5f (%.1f s)",
        variant.name,
        seed,
        result.best_round,
        result.rounds_run,
        metric,
        result.lgb_val_ndcg,
        result.seconds,
    )
    return booster, result


# ------------------------------------------------------------------ re-ranking + scoring

Scorer = Callable[[np.ndarray[Any, np.dtype[np.float32]]], np.ndarray[Any, Any]]


def top_lists(frame: pl.DataFrame, scores: np.ndarray[Any, Any], k: int) -> dict[str, list[str]]:
    """Customer -> their ``k`` best candidates by score (a tie: the retriever's order)."""
    ranked = (
        frame.select(USER_ID, ITEM_ID, "tt_rank")
        .with_columns(pl.Series(SCORE, scores, dtype=pl.Float64))
        .sort([USER_ID, SCORE, "tt_rank"], descending=[False, True, False])
        .group_by(USER_ID, maintain_order=True)
        .head(k)
        .group_by(USER_ID, maintain_order=True)
        .agg(pl.col(ITEM_ID))
    )
    return dict(zip(ranked[USER_ID].to_list(), ranked[ITEM_ID].to_list(), strict=True))


def rerank_split(
    processed_dir: Path, split: str, spec: FeatureSpec, scorers: Mapping[str, Scorer], k: int
) -> dict[str, dict[str, list[str]]]:
    """Re-order every group of ``split`` with each scorer; keep each customer's top ``k``.

    Reads one part file at a time. ``retriever-order`` (the candidates as the retriever
    ranked them, no ranker) is always added as the reference line.
    """
    lists: dict[str, dict[str, list[str]]] = {name: {} for name in [*scorers, RETRIEVER_ORDER]}
    for path in _parts(processed_dir, split):
        frame = pl.read_parquet(path)
        x = spec.matrix(frame)
        for name, scorer in scorers.items():
            lists[name].update(top_lists(frame, scorer(x), k))
        order = -frame["tt_rank"].cast(pl.Float64).to_numpy()
        lists[RETRIEVER_ORDER].update(top_lists(frame, order, k))
    return lists


@dataclass
class EvalWeek:
    """The right answers of one week, plus what coverage and novelty need."""

    relevant: dict[str, set[str]]
    catalogue: set[str]
    buyers: dict[str, int]
    n_customers: int


def eval_week(processed_dir: Path, split: str) -> EvalWeek:
    """Every purchase of the val or test week (also those the retriever missed)."""
    split_dir = processed_dir / SPLIT_FOLDER
    relevant = purchases_by_customer(pl.scan_parquet(split_dir / f"{split}.parquet"))
    history = pl.concat(
        [pl.scan_parquet(split_dir / f"{s}.parquet") for s in HISTORY_SPLITS[split]]
    )
    buyers, n_customers = buyer_counts(history)
    catalogue = set(
        pl.read_parquet(processed_dir / "articles.parquet", columns=[ITEM_ID])[ITEM_ID].to_list()
    )
    return EvalWeek(relevant, catalogue, buyers, n_customers)


def score_lists(
    lists: Mapping[str, Mapping[str, Sequence[str]]], week: EvalWeek, ks: Sequence[int]
) -> dict[str, dict[str, float]]:
    """``shelfsense.eval.metrics.evaluate`` for each scorer's lists."""
    return {
        name: evaluate(
            recs,
            week.relevant,
            ks,
            catalogue=week.catalogue,
            buyers=week.buyers,
            n_customers=week.n_customers,
        )
        for name, recs in lists.items()
    }


def _scorer(booster: lgb.Booster) -> Scorer:
    def predict(x: np.ndarray[Any, np.dtype[np.float32]]) -> np.ndarray[Any, Any]:
        return np.asarray(booster.predict(x, num_iteration=booster.best_iteration))

    return predict


# ------------------------------------------------------------------ choosing


def mean_spread(values: Sequence[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (0 for a single value)."""
    if not values:
        return float("nan"), float("nan")
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def pick_variant(results: Sequence[SeedResult], metric: str, order: Sequence[str]) -> str:
    """The variant with the best mean val score; a tie goes to the one listed first."""
    means = {
        name: mean_spread([r.val[metric] for r in results if r.variant == name])[0]
        for name in order
    }
    return min(order, key=lambda name: (-means[name], order.index(name)))


def pick_seed(results: Sequence[SeedResult], metric: str) -> SeedResult:
    """The model to register: best val score; a tie goes to the smaller seed."""
    return min(results, key=lambda r: (-r.val[metric], r.seed))


def summarise(results: Sequence[SeedResult]) -> dict[str, dict[str, dict[str, list[float]]]]:
    """Variant -> ``val``/``test`` -> metric -> ``[mean, standard deviation]`` over seeds."""
    out: dict[str, dict[str, dict[str, list[float]]]] = {}
    for name in dict.fromkeys(r.variant for r in results):
        mine = [r for r in results if r.variant == name]
        out[name] = {}
        for split in ("val", "test"):
            scored = [s for r in mine if (s := getattr(r, split))]
            if scored:
                out[name][split] = {
                    metric: list(mean_spread([s[metric] for s in scored])) for metric in scored[0]
                }
    return out


def importance_summary(results: Sequence[SeedResult]) -> dict[str, list[float]]:
    """Feature -> ``[mean, standard deviation]`` gain share over seeds, biggest first."""
    features = list(results[0].importance)
    table = {f: list(mean_spread([r.importance[f] for r in results])) for f in features}
    return dict(sorted(table.items(), key=lambda kv: (-kv[1][0], kv[0])))


# ------------------------------------------------------------------ the whole run


@dataclass
class TrainReport:
    """Everything a run produced, saved as JSON (scores only, no customer or article ids)."""

    dataset: dict[str, Any]
    features: list[str]
    categorical_features: list[str]
    train_groups: int
    train_rows: int
    val_groups_for_early_stopping: int
    val_rows_for_early_stopping: int
    chosen_variant: str
    registered_seed: int
    summary: dict[str, dict[str, dict[str, list[float]]]]  # variant -> split -> metric -> [m, s]
    retriever_order: dict[str, dict[str, float]]  # split -> metrics (no ranker)
    importance: dict[str, list[float]]  # chosen variant: feature -> [mean, std] gain share
    runs: list[SeedResult]
    config: dict[str, Any]
    registered_version: str | None = None
    seconds: float = 0.0
    peak_memory_mb: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"


OnRunDone = Callable[[SeedResult, Variant], str | None]


def run_training(
    processed_dir: Path = DEFAULT_OUT_DIR,
    config: TrainConfig | None = None,
    on_run_done: OnRunDone | None = None,
) -> tuple[TrainReport, dict[int, lgb.Booster], FeatureSpec]:
    """Train every variant and seed, choose on val, score the choice on test.

    ``on_run_done`` is called after each model is scored on val (the CLI logs it to
    MLflow there, so a crash later doesn't lose finished runs); it may return a run id.
    Returns the report, the chosen variant's models (by seed) and the feature spec.
    """
    config = config or TrainConfig()
    start = time.perf_counter()
    summary = read_dataset_summary(processed_dir)
    features = [str(f) for f in summary["features"]]

    train, spec = read_groups(processed_dir, "train", None, features)
    val, _ = read_groups(processed_dir, "val", spec, features)
    logger.info(
        "Train: %s groups, %s rows. Val (groups with a bought candidate, for early "
        "stopping): %s groups, %s rows. %d features (%d categorical).",
        f"{len(train.groups):,}",
        f"{train.rows:,}",
        f"{len(val.groups):,}",
        f"{val.rows:,}",
        len(spec.features),
        len(spec.categorical),
    )
    # Binned once, shared by every model. Categorical columns are split by category, not
    # by "smaller/bigger than".
    train_set = lgb.Dataset(
        train.x,
        label=train.y,
        group=train.groups,
        feature_name=list(spec.features),
        categorical_feature=spec.categorical,
        # The same settings as training: some of them (min_data_in_leaf, max_bin ...)
        # already decide how the numbers are binned.
        params={**dict(config.params), "verbosity": -1},
        free_raw_data=True,
    )
    val_set = lgb.Dataset(
        val.x,
        label=val.y,
        group=val.groups,
        feature_name=list(spec.features),
        categorical_feature=spec.categorical,
        params={**dict(config.params), "verbosity": -1},
        reference=train_set,
        free_raw_data=True,
    )
    # Bin the numbers now, then drop the raw tables: only the binned copy stays in memory.
    train_set.construct()
    val_set.construct()
    counts = (len(train.groups), train.rows, len(val.groups), val.rows)
    del train, val

    results: list[SeedResult] = []
    boosters: dict[tuple[str, int], lgb.Booster] = {}
    for variant in config.variants:
        for seed in config.seeds:
            booster, result = train_one(config, variant, seed, train_set, val_set, spec.features)
            boosters[variant.name, seed] = booster
            results.append(result)
    del train_set, val_set

    logger.info("Re-ordering every val buyer's candidates with each model ...")
    week = eval_week(processed_dir, "val")
    scorers = {f"{v}/{s}": _scorer(b) for (v, s), b in boosters.items()}
    val_scores = score_lists(
        rerank_split(processed_dir, "val", spec, scorers, config.top_k), week, config.ks
    )
    for result in results:
        result.val = val_scores[f"{result.variant}/{result.seed}"]
        if on_run_done is not None:
            result.run_id = on_run_done(
                result, next(v for v in config.variants if v.name == result.variant)
            )
    retriever_order = {"val": val_scores[RETRIEVER_ORDER]}

    metric = config.select_metric
    chosen = pick_variant(results, metric, [v.name for v in config.variants])
    logger.info("Chosen on val (mean %s): %s", metric, chosen)
    chosen_boosters = {s: b for (v, s), b in boosters.items() if v == chosen}
    del boosters

    week = eval_week(processed_dir, "test")
    scorers = {str(s): _scorer(b) for s, b in chosen_boosters.items()}
    test_scores = score_lists(
        rerank_split(processed_dir, "test", spec, scorers, config.top_k), week, config.ks
    )
    for result in results:
        if result.variant == chosen:
            result.test = test_scores[str(result.seed)]
    retriever_order["test"] = test_scores[RETRIEVER_ORDER]

    mine = [r for r in results if r.variant == chosen]
    best = pick_seed(mine, metric)
    report = TrainReport(
        dataset={
            "retriever": summary.get("retriever", {}),
            "n_candidates": summary.get("n_candidates"),
        },
        features=list(spec.features),
        categorical_features=spec.categorical,
        train_groups=counts[0],
        train_rows=counts[1],
        val_groups_for_early_stopping=counts[2],
        val_rows_for_early_stopping=counts[3],
        chosen_variant=chosen,
        registered_seed=best.seed,
        summary=summarise(results),
        retriever_order=retriever_order,
        importance=importance_summary(mine),
        runs=results,
        config=_config_dict(config),
        seconds=round(time.perf_counter() - start, 1),
        peak_memory_mb=round(peak_memory_mb()),
    )
    return report, chosen_boosters, spec


def _config_dict(config: TrainConfig) -> dict[str, Any]:
    data = asdict(config)
    data["params"] = dict(config.params)
    return data


# ------------------------------------------------------------------ feature importance chart


def plot_importance(report: TrainReport, path: Path = DEFAULT_PLOT) -> Path:
    """Horizontal bars: each feature's share of the gain (mean over seeds, ± std)."""
    # Draw to a file, never to a screen. Set before the import: notebooks such as Colab
    # set MPLBACKEND to their own inline backend, which a plain script can't load.
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    rows = list(report.importance.items())[::-1]  # biggest at the top
    names = [name for name, _ in rows]
    means = [100 * value[0] for _, value in rows]
    spreads = [100 * value[1] for _, value in rows]
    family = (
        "Poppins"
        if any(f.name == "Poppins" for f in font_manager.fontManager.ttflist)
        else "DejaVu Sans"
    )
    with plt.rc_context({"font.family": family, "font.size": 9}):
        fig, ax = plt.subplots(figsize=(7, 0.24 * len(rows) + 1.2), dpi=150)
        ax.barh(names, means, xerr=spreads, color="black", error_kw={"ecolor": "#888", "lw": 0.8})
        ax.set_xlabel("Share of total gain (%), mean ± std over seeds")
        ax.set_title(f"Ranker feature importance ({report.chosen_variant})", loc="left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.margins(y=0.01)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path


# ------------------------------------------------------------------ MLflow


def run_params(config: TrainConfig, variant: Variant, seed: int) -> dict[str, Any]:
    return {
        "model": "lightgbm-ranker",
        "variant": variant.name,
        "objective": variant.objective,
        "seed": seed,
        "max_rounds": config.max_rounds,
        "patience": config.patience,
        "eval_at": config.eval_at,
        "lightgbm": dict(config.params),
    }


def mlflow_logger(
    config: TrainConfig,
    processed_dir: Path,
    config_files: Sequence[Path] = (),
    uri: str | None = None,
) -> OnRunDone:
    """An ``on_run_done`` callback that logs each finished model as one MLflow run."""
    from shelfsense.tracking import start_run

    retriever = read_dataset_summary(processed_dir).get("retriever", {})

    def log(result: SeedResult, variant: Variant) -> str:
        with start_run(
            config.experiment,
            run_name=f"ranker-{variant.name}-seed{result.seed}",
            params=run_params(config, variant, result.seed),
            processed_dir=processed_dir,
            config_files=config_files,
            tags={
                "model": "lightgbm-ranker",
                "variant": variant.name,
                "retriever_version": str(retriever.get("version", "")),
            },
            uri=uri,
        ) as run:
            _log_curve(run.run_id, f"lgb_val_ndcg_at_{config.eval_at}", result.history)
            run.log_metrics({f"val/{k}": v for k, v in result.val.items()})
            run.log_metrics(
                {
                    "best_round": result.best_round,
                    "rounds_run": result.rounds_run,
                    "train_seconds": result.seconds,
                }
            )
            run.log_dict({"gain_share": result.importance}, "feature_importance.json")
            return run.run_id

    return log


def _log_curve(run_id: str, name: str, values: Sequence[float]) -> None:
    """One value per round, sent in batches (one call per round is slow on Drive)."""
    from mlflow.entities import Metric
    from mlflow.tracking import MlflowClient

    now = int(time.time() * 1000)
    metrics = [Metric(name, float(v), now, step) for step, v in enumerate(values, start=1)]
    client = MlflowClient()
    for i in range(0, len(metrics), 1000):  # MLflow takes at most 1,000 metrics per call
        client.log_batch(run_id, metrics=metrics[i : i + 1000])


def finish_in_mlflow(
    report: TrainReport,
    boosters: Mapping[int, lgb.Booster],
    spec: FeatureSpec,
    config: TrainConfig,
    plot: Path | None = None,
    uri: str | None = None,
) -> str | None:
    """Add test scores and tags to the runs, then register the chosen model.

    Returns the registered model version, or ``None`` if the runs were not logged.
    """
    import mlflow
    import mlflow.lightgbm
    from mlflow.tracking import MlflowClient

    from shelfsense.tracking import metric_name, tracking_uri

    mlflow.set_tracking_uri(uri or tracking_uri())
    client = MlflowClient()
    for result in report.runs:
        if result.run_id is None:
            return None
        client.set_tag(
            result.run_id, "chosen_on_val", str(result.variant == report.chosen_variant).lower()
        )
        for name, value in (result.test or {}).items():
            client.log_metric(result.run_id, metric_name(f"test/{name}"), float(value))
    best = next(
        r
        for r in report.runs
        if r.variant == report.chosen_variant and r.seed == report.registered_seed
    )
    assert best.run_id is not None
    booster = boosters[best.seed]
    with TemporaryDirectory() as tmp, mlflow.start_run(run_id=best.run_id):
        spec_file = spec.save(Path(tmp))
        info = mlflow.lightgbm.log_model(
            booster,
            name=MODEL_ARTIFACT,
            extra_files=[str(spec_file)],
            pip_requirements=[f"lightgbm=={lgb.__version__}"],
        )
        if plot is not None and plot.is_file():
            mlflow.log_artifact(str(plot))
    version = mlflow.register_model(info.model_uri, config.model_name)
    client.set_registered_model_alias(config.model_name, config.alias, version.version)
    retriever = report.dataset.get("retriever", {})
    tags = {
        "variant": report.chosen_variant,
        "seed": str(best.seed),
        "best_round": str(best.best_round),
        # The ranker learned from this retriever's candidates and scores: serve them together.
        "retriever_version": str(retriever.get("version", "")),
        f"val_{metric_name(config.select_metric)}": f"{best.val[config.select_metric]:.5f}",
    }
    if best.test is not None:
        tags[f"test_{metric_name(config.select_metric)}"] = f"{best.test[config.select_metric]:.5f}"
    for key, text in tags.items():
        client.set_model_version_tag(config.model_name, version.version, key, text)
    client.set_tag(best.run_id, "registered", f"{config.model_name}@{config.alias}")
    logger.info(
        "Registered %s version %s as %s@%s (variant %s, seed %d).",
        config.model_name,
        version.version,
        config.model_name,
        config.alias,
        report.chosen_variant,
        best.seed,
    )
    return str(version.version)


def load_registered(
    uri: str | None = None, model_name: str = "ranker", alias: str = "staging"
) -> tuple[lgb.Booster, FeatureSpec]:
    """Load ``models:/<model_name>@<alias>`` and its feature spec (what serving will do)."""
    import mlflow
    import mlflow.lightgbm

    from shelfsense.tracking import tracking_uri

    mlflow.set_tracking_uri(uri or tracking_uri())
    model_uri = f"models:/{model_name}@{alias}"
    with TemporaryDirectory() as tmp:
        local = Path(mlflow.artifacts.download_artifacts(model_uri, dst_path=tmp))
        booster = mlflow.lightgbm.load_model(str(local))
        spec_files = list(local.rglob(SPEC_FILE))
        if not spec_files:
            raise RankingError(f"{model_uri} has no {SPEC_FILE}")
        spec = FeatureSpec.load(spec_files[0])
    if not isinstance(booster, lgb.Booster):
        raise RankingError(f"{model_uri} is not a LightGBM Booster")
    return booster, spec


# ------------------------------------------------------------------ report


def write_report(report: TrainReport, path: Path = DEFAULT_REPORT) -> None:
    """Save the report as JSON (written to a temporary file first, then renamed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(report.to_json(), encoding="utf-8")
    os.replace(tmp, path)


def log_summary(report: TrainReport, config: TrainConfig) -> None:
    """Print the results table (mean ± standard deviation over seeds) to the log."""
    n = len(config.seeds)
    shown = ("map@12", "ndcg@12", "recall@12")
    for split, scores in report.retriever_order.items():
        parts = [f"{m} {scores[m]:.5f}" for m in shown if m in scores]
        logger.info("%-20s %-4s %s (no ranker)", RETRIEVER_ORDER, split, "  ".join(parts))
    for variant, splits in report.summary.items():
        for split, metrics in splits.items():
            parts = [
                f"{m} {metrics[m][0]:.5f} ± {metrics[m][1]:.5f}" for m in shown if m in metrics
            ]
            chosen = "  (chosen on val)" if variant == report.chosen_variant else ""
            logger.info("%-20s %-4s %s (%d seeds)%s", variant, split, "  ".join(parts), n, chosen)
    top = ", ".join(f"{name} {100 * v[0]:.1f} %" for name, v in list(report.importance.items())[:5])
    logger.info("Top features by gain share: %s", top)
    logger.info(
        "Registered seed %d of %s. Done in %.1f s, peak memory %.0f MB.",
        report.registered_seed,
        report.chosen_variant,
        report.seconds,
        report.peak_memory_mb,
    )


__all__ = [
    "DEFAULT_CONFIG",
    "FeatureSpec",
    "TrainConfig",
    "Variant",
    "load_registered",
    "load_train_config",
    "run_training",
]
