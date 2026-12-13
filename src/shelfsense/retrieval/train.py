"""Train the two-tower model, pick the best setting on validation, and register it.

What one run does, with the real H&M dates (``train_weeks: 4``)::

    training pairs     4 weeks before the val week, each with features from just before it
                       week 1: features up to 09-01 -> purchases 09-02 .. 09-08
                       week 2: features up to 08-25 -> purchases 08-26 .. 09-01  ... and so on
    validation         features up to 09-08 (train end)  -> purchases 09-09 .. 09-15
    test               features up to 09-15 (val end)    -> purchases 09-16 .. 09-22

1. **Training pairs.** For each training week, every distinct (customer, article) bought
   that week is one pair. The features for that week come only from transactions
   *before* it (``shelfsense.data.features``), so the model never sees the answer
   inside its own inputs. More weeks = more pairs, at the cost of building one feature
   snapshot per week.
2. **Encoding.** :mod:`shelfsense.retrieval.encoding` turns the feature tables into
   tensors. Id lists and scales are learned from the training weeks only.
3. **Training** (per variant, per seed). Batches of pairs; each customer's bought
   article is the right answer and the other articles in the batch are the wrong ones
   (*in-batch negatives*, a sampled softmax). Log-Q correction stops best sellers from
   being punished just for showing up in many batches. After every epoch (one pass over
   all pairs) the model retrieves 200 articles for every val customer and we measure
   Recall@200. The best epoch is kept (**a tie goes to the later epoch**); training
   stops after ``patience`` epochs without a new best (*early stopping*).
4. **Choosing.** Every variant (for example with vs without customer-id embeddings) is
   trained with every seed. The variant with the best **mean** val Recall@200 wins.
   The test week is never used for any choice.
5. **Test.** Only the chosen variant's seeds are scored on the test week, using the
   test feature snapshot (the model itself is not retrained on the val week).
6. **Log and register.** One MLflow run per (variant, seed) with the per-epoch curves
   and the val (and test) scores. The chosen variant's seed with the best val
   Recall@200 is saved as an MLflow model and registered as ``retriever@staging``.

Run it with ``make train-retriever`` or ``shelfsense train-retriever``.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import logging
import math
import os
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final

import numpy as np
import polars as pl
import torch
import yaml
from torch import Tensor

from shelfsense.baselines import DEFAULT_REPORT_DIR
from shelfsense.baselines.popularity import buyer_counts, purchases_by_customer
from shelfsense.data import features as feat
from shelfsense.data.ingest import DEFAULT_OUT_DIR, peak_memory_mb
from shelfsense.data.split import DATE_COLUMN, SPLIT_FOLDER, read_boundaries
from shelfsense.eval.metrics import evaluate, recall_at_k
from shelfsense.retrieval import DEFAULT_CONFIG, RetrievalError
from shelfsense.retrieval.encoding import (
    ITEM_ID,
    USER_ID,
    FeatureEncoder,
    TableEncoder,
    describe,
)
from shelfsense.retrieval.model import (
    ModelConfig,
    TowerInput,
    TwoTowerModel,
    count_parameters,
    in_batch_softmax_loss,
    load_model_config,
)

logger = logging.getLogger(__name__)

DEFAULT_REPORT: Final = DEFAULT_REPORT_DIR / "two_tower.json"
MODEL_ARTIFACT: Final = "model"

# ------------------------------------------------------------------ config


@dataclass(frozen=True)
class Variant:
    """One setting to compare on validation (everything else comes from ``train:``)."""

    name: str
    user_ids: bool = True  # customer-id embeddings on/off
    item_ids: bool = True  # article-id embeddings on/off
    logq_correction: bool = True


@dataclass(frozen=True)
class TrainConfig:
    """The ``train:`` and ``register:`` sections of ``configs/retrieval.yaml``."""

    train_weeks: int = 4
    batch_size: int = 2048
    learning_rate: float = 1e-3
    max_epochs: int = 15
    patience: int = 3
    seeds: tuple[int, ...] = (0, 1, 2)
    n_candidates: int = 200
    ks: tuple[int, ...] = (12, 200)
    eval_batch_size: int = 1024
    device: str = "auto"
    variants: tuple[Variant, ...] = (Variant("with-customer-ids"),)
    experiment: str = "retrieval"
    model_name: str = "retriever"
    alias: str = "staging"

    def __post_init__(self) -> None:
        def whole(name: str, value: object, minimum: int) -> None:
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise RetrievalError(f"train.{name} must be a whole number >= {minimum}")

        whole("train_weeks", self.train_weeks, 1)
        whole("batch_size", self.batch_size, 2)
        whole("max_epochs", self.max_epochs, 1)
        whole("patience", self.patience, 1)
        whole("n_candidates", self.n_candidates, 1)
        whole("eval_batch_size", self.eval_batch_size, 1)
        if not self.learning_rate > 0:
            raise RetrievalError(f"train.learning_rate must be > 0, got {self.learning_rate}")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise RetrievalError(f"train.seeds must be distinct and not empty, got {self.seeds}")
        if self.n_candidates not in self.ks or any(k < 1 for k in self.ks):
            raise RetrievalError(
                f"train.ks must be >= 1 and include n_candidates ({self.n_candidates}), "
                f"got {self.ks}"
            )
        if max(self.ks) > self.n_candidates:
            raise RetrievalError(f"train.ks can't go above n_candidates, got {self.ks}")
        names = [v.name for v in self.variants]
        if not names or len(set(names)) != len(names):
            raise RetrievalError(f"train.variants must have distinct names, got {names}")
        if self.device not in ("auto", "cpu", "cuda"):
            raise RetrievalError(f"train.device must be auto, cpu or cuda, got {self.device!r}")

    @property
    def select_metric(self) -> str:
        """The validation score that picks the epoch and the variant."""
        return f"recall@{self.n_candidates}"


def _variants(raw: object) -> tuple[Variant, ...]:
    if not isinstance(raw, dict) or not raw:
        raise RetrievalError("train.variants must map a name to its settings")
    known = {f.name for f in fields(Variant)} - {"name"}
    out = []
    for name, settings in raw.items():
        settings = settings or {}
        if not isinstance(settings, dict) or set(settings) - known:
            raise RetrievalError(
                f"train.variants.{name}: settings must be among {sorted(known)}, got {settings}"
            )
        if any(not isinstance(v, bool) for v in settings.values()):
            raise RetrievalError(f"train.variants.{name}: settings must be true or false")
        out.append(Variant(name=str(name), **settings))
    return tuple(out)


def load_train_config(path: Path = DEFAULT_CONFIG) -> tuple[ModelConfig, TrainConfig]:
    """Read ``model:``, ``train:``, ``register:`` and ``experiment`` from the YAML file."""
    model_config = load_model_config(path)
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    train = document.get("train")
    register = document.get("register") or {}
    if not isinstance(train, dict) or not isinstance(register, dict):
        raise RetrievalError(f"{path} needs a 'train:' section (and 'register:' is a mapping)")
    train = dict(train)
    known = {f.name for f in fields(TrainConfig)} - {"experiment", "model_name", "alias"}
    unknown = set(train) - known
    if unknown:
        raise RetrievalError(f"Unknown train setting(s): {sorted(unknown)}")
    unknown = set(register) - {"model_name", "alias"}
    if unknown:
        raise RetrievalError(f"Unknown register setting(s): {sorted(unknown)}")
    if "variants" in train:
        train["variants"] = _variants(train["variants"])
    for key in ("seeds", "ks"):
        if key in train:
            train[key] = tuple(train[key])
    if "learning_rate" in train:
        train["learning_rate"] = float(train["learning_rate"])
    values: dict[str, Any] = {
        **train,
        "experiment": str(document.get("experiment", "retrieval")),
        **{k: str(v) for k, v in register.items()},
    }
    try:
        config = TrainConfig(**values)
    except TypeError as error:
        raise RetrievalError(f"Bad train setting: {error}") from error
    return model_config, config


# ------------------------------------------------------------------ data


@dataclass
class TrainData:
    """All training pairs, already turned into tensors (one row per pair)."""

    encoder: FeatureEncoder  # with ids; variants without ids switch them off
    users: TowerInput
    items: TowerInput
    log_q: Tensor  # log(share of the pairs) of each pair's article
    item_keys: Tensor  # a whole number per article, to spot the same article twice
    weeks: list[dict[str, Any]]  # dates and pair counts, for the log and MLflow

    @property
    def n_pairs(self) -> int:
        return self.users.batch_size


@dataclass
class EvalSet:
    """One scored week: who bought what, and the tensors to retrieve for them."""

    name: str
    customers: list[str]
    users: TowerInput
    items: TowerInput
    article_ids: np.ndarray[Any, Any]
    relevant: dict[str, set[str]]
    catalogue: set[str]
    buyers: dict[str, int]
    n_customers: int


def training_snapshots(
    train_end: dt.date, days_per_week: int, n_weeks: int, first_day: dt.date
) -> list[feat.Snapshot]:
    """The ``n_weeks`` weeks that end on ``train_end``, newest first.

    Weeks whose features would have no history at all (they start on the first day of
    the data) are left out.
    """
    one_day = dt.timedelta(days=1)
    week = dt.timedelta(days=days_per_week)
    out = []
    for n in range(n_weeks):
        target_end = train_end - n * week
        target_start = target_end - week + one_day
        if target_start <= first_day:
            break
        out.append(
            feat.Snapshot(f"train-w{n + 1}", target_start - one_day, target_start, target_end)
        )
    return out


def _pairs(split_dir: Path, start: dt.date, end: dt.date) -> pl.DataFrame:
    """Distinct (customer, article) bought between ``start`` and ``end`` (both included)."""
    return (
        pl.concat([pl.scan_parquet(split_dir / f"{n}.parquet") for n in ("train", "val", "test")])
        .filter(pl.col(DATE_COLUMN).is_between(start, end))
        .select(USER_ID, ITEM_ID)
        .unique()
        .sort(USER_ID, ITEM_ID)
        .collect()
    )


def build_train_data(
    processed_dir: Path,
    feature_config: feat.FeatureConfig,
    config: TrainConfig,
) -> TrainData:
    """Build the feature snapshot of every training week, and the pairs it predicts."""
    split_dir = processed_dir / SPLIT_FOLDER
    bounds = read_boundaries(split_dir)
    days_per_week = json.loads((split_dir / "split.json").read_text(encoding="utf-8"))["config"][
        "days_per_week"
    ]
    first_day = (
        pl.scan_parquet(split_dir / "train.parquet").select(pl.col(DATE_COLUMN).min()).collect()
    ).item()
    snapshots = training_snapshots(bounds.train_end, days_per_week, config.train_weeks, first_day)
    if not snapshots:
        raise RetrievalError("Train is too short for even one training week with history.")
    articles = pl.read_parquet(processed_dir / "articles.parquet")
    customers = pl.read_parquet(processed_dir / "customers.parquet", columns=[USER_ID, "age"])
    groups = feat.choose_affinity_groups(articles, feature_config.affinity_groups)

    pair_users: list[pl.DataFrame] = []
    pair_items: list[pl.DataFrame] = []
    newest: tuple[pl.DataFrame, pl.DataFrame] | None = None
    weeks = []
    for snapshot in snapshots:
        pairs = _pairs(split_dir, snapshot.target_start, snapshot.target_end)
        if pairs.is_empty():
            logger.warning("%s: no purchases in %s, skipped.", snapshot.name, snapshot.target_start)
            continue
        hist = feat.history(split_dir, snapshot.as_of)
        users = feat.build_user_features(
            hist, customers, articles, snapshot, feature_config, groups
        )
        items, _ = feat.build_item_features(hist, articles, snapshot, feature_config, groups)
        # The same data contracts as `make features`: they also reject leaked "days since".
        feat.check_features("user_features", users, feat.user_schema(feature_config, groups))
        feat.check_features("item_features", items, feat.item_schema(feature_config))
        if newest is None:
            newest = (users, items)
        pair_users.append(pairs.select(USER_ID).join(users, on=USER_ID, maintain_order="left"))
        pair_items.append(pairs.select(ITEM_ID).join(items, on=ITEM_ID, maintain_order="left"))
        weeks.append(
            {
                "name": snapshot.name,
                "features_up_to": snapshot.as_of.isoformat(),
                "target_start": snapshot.target_start.isoformat(),
                "target_end": snapshot.target_end.isoformat(),
                "pairs": pairs.height,
            }
        )
        logger.info(
            "%s: features up to %s -> %s pairs in %s .. %s",
            snapshot.name,
            snapshot.as_of,
            f"{pairs.height:,}",
            snapshot.target_start,
            snapshot.target_end,
        )
    if newest is None:
        raise RetrievalError("No training week has any purchases.")
    all_users = pl.concat(pair_users)
    all_items = pl.concat(pair_items)
    # Id lists and scales: learned from the training weeks only (the newest snapshot
    # for scales and category lists, every pair for the ids).
    encoder = FeatureEncoder(
        users=TableEncoder.fit(newest[0], USER_ID, all_users[USER_ID].to_list()),
        items=TableEncoder.fit(newest[1], ITEM_ID, all_items[ITEM_ID].to_list()),
    )
    counts = all_items.group_by(ITEM_ID).len()
    with_q = all_items.select(ITEM_ID).join(counts, on=ITEM_ID, maintain_order="left")
    log_q = torch.from_numpy(
        np.log(with_q["len"].to_numpy().astype(np.float64) / all_items.height).astype(np.float32)
    )
    keys = (
        all_items.select(ITEM_ID)
        .join(
            articles.select(ITEM_ID).with_row_index("key"),
            on=ITEM_ID,
            how="left",
            maintain_order="left",
        )["key"]
        .to_numpy()
        .astype(np.int64)
    )
    return TrainData(
        encoder=encoder,
        users=encoder.users.encode(all_users),
        items=encoder.items.encode(all_items),
        log_q=log_q,
        item_keys=torch.from_numpy(keys),
        weeks=weeks,
    )


def build_eval_set(
    processed_dir: Path, name: str, encoder: FeatureEncoder, history_splits: Sequence[str]
) -> EvalSet:
    """The val or test week: buyers, their features (snapshot ``name``) and all articles."""
    split_dir = processed_dir / SPLIT_FOLDER
    folder = processed_dir / feat.FEATURES_FOLDER / name
    for table in ("user_features", "item_features"):
        if not (folder / f"{table}.parquet").is_file():
            raise FileNotFoundError(f"{folder / table}.parquet not found. Run `make features`.")
    relevant = purchases_by_customer(pl.scan_parquet(split_dir / f"{name}.parquet"))
    customers = sorted(c for c, items in relevant.items() if items)
    users = (
        pl.DataFrame({USER_ID: customers})
        .join(pl.read_parquet(folder / "user_features.parquet"), on=USER_ID, how="left")
        .sort(USER_ID)
    )
    if users["has_history"].null_count():
        raise RetrievalError(f"{name}: some buyers are missing from user_features.parquet")
    items = pl.read_parquet(folder / "item_features.parquet").sort(ITEM_ID)
    history = pl.concat([pl.scan_parquet(split_dir / f"{s}.parquet") for s in history_splits])
    buyers, n_customers = buyer_counts(history)
    article_ids = items[ITEM_ID].to_numpy()
    return EvalSet(
        name=name,
        customers=customers,
        users=encoder.users.encode(users),
        items=encoder.items.encode(items),
        article_ids=article_ids,
        relevant=relevant,
        catalogue=set(article_ids.tolist()),
        buyers=buyers,
        n_customers=n_customers,
    )


# ------------------------------------------------------------------ retrieval


def _rows(batch: TowerInput, index: Tensor | slice) -> TowerInput:
    return TowerInput(batch.ids[index], batch.categorical[index], batch.dense[index])


@torch.no_grad()
def item_vectors(
    model: TwoTowerModel, items: TowerInput, device: torch.device, batch_size: int
) -> Tensor:
    """Every article's vector, ``[n_items, output_dim]`` (dropout off)."""
    model.eval()
    parts = [
        model.item_vectors(_rows(items, slice(i, i + batch_size)).to(device))
        for i in range(0, items.batch_size, batch_size)
    ]
    return torch.cat(parts)


@torch.no_grad()
def retrieve(
    model: TwoTowerModel,
    users: TowerInput,
    items: TowerInput,
    k: int,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray[Any, Any]:
    """For each user row, the positions of the ``k`` closest articles, best first.

    This is exact search (every article is compared). FAISS (#22) will do the same job
    faster and slightly less exactly.
    """
    model.eval()
    vectors = item_vectors(model, items, device, batch_size)
    k = min(k, vectors.shape[0])
    out = []
    for i in range(0, users.batch_size, batch_size):
        user_vecs = model.user_vectors(_rows(users, slice(i, i + batch_size)).to(device))
        out.append(torch.topk(user_vecs @ vectors.T, k, dim=1).indices.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, k), dtype=np.int64)


def recommendations(top: np.ndarray[Any, Any], data: EvalSet) -> dict[str, list[str]]:
    """Customer id -> list of article ids, from :func:`retrieve`'s positions."""
    ids = data.article_ids[top]
    return {customer: ids[row].tolist() for row, customer in enumerate(data.customers)}


def quick_recall(top: np.ndarray[Any, Any], data: EvalSet, k: int) -> float:
    """Mean Recall@k over the scored customers (the same number ``evaluate`` gives)."""
    if not data.customers:
        return 0.0
    ids = data.article_ids[top[:, :k]]
    total = sum(
        recall_at_k(ids[row].tolist(), data.relevant[c], k) for row, c in enumerate(data.customers)
    )
    return total / len(data.customers)


def score(
    model: TwoTowerModel, data: EvalSet, config: TrainConfig, device: torch.device
) -> dict[str, float]:
    """Every metric (``shelfsense.eval.metrics.evaluate``) on one week."""
    top = retrieve(
        model, data.users, data.items, config.n_candidates, device, config.eval_batch_size
    )
    return evaluate(
        recommendations(top, data),
        data.relevant,
        config.ks,
        catalogue=data.catalogue,
        buyers=data.buyers,
        n_customers=data.n_customers,
    )


# ------------------------------------------------------------------ training


@dataclass
class SeedResult:
    """One trained model (one variant, one seed)."""

    variant: str
    seed: int
    best_epoch: int
    epochs_run: int
    history: list[dict[str, float]]
    val: dict[str, float]
    n_parameters: int
    seconds: float
    test: dict[str, float] | None = None
    run_id: str | None = None
    state: dict[str, Tensor] = field(default_factory=dict, repr=False)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RetrievalError("train.device is cuda, but no GPU is available.")
    return torch.device(name)


def variant_encoder(encoder: FeatureEncoder, variant: Variant) -> FeatureEncoder:
    """The encoder with id embeddings switched off where the variant says so."""

    def maybe_off(table: TableEncoder, on: bool) -> TableEncoder:
        return table if on else replace(table, use_ids=False, id_vocab={})

    return FeatureEncoder(
        users=maybe_off(encoder.users, variant.user_ids),
        items=maybe_off(encoder.items, variant.item_ids),
    )


def train_one(
    model_config: ModelConfig,
    config: TrainConfig,
    variant: Variant,
    seed: int,
    data: TrainData,
    val: EvalSet,
    device: torch.device,
) -> tuple[TwoTowerModel, SeedResult]:
    """Train one model with early stopping on val Recall@n_candidates."""
    start = time.perf_counter()
    encoder = variant_encoder(data.encoder, variant)
    torch.manual_seed(seed)  # same seed -> same starting weights and dropout
    shuffle = torch.Generator().manual_seed(seed)  # same seed -> same batch order
    model = TwoTowerModel(encoder.users.spec, encoder.items.spec, model_config).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    k = config.n_candidates
    best = -math.inf
    best_epoch = 0
    best_state: dict[str, Tensor] = {}
    history: list[dict[str, float]] = []
    epochs_without_best = 0
    epoch = 0
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        order = torch.randperm(data.n_pairs, generator=shuffle)
        losses = []
        for i in range(0, data.n_pairs, config.batch_size):
            index = order[i : i + config.batch_size]
            if index.numel() < 2:
                continue  # one pair has no wrong answers to learn from
            scores = model(_rows(data.users, index).to(device), _rows(data.items, index).to(device))
            loss = in_batch_softmax_loss(
                scores,
                log_q=data.log_q[index].to(device) if variant.logq_correction else None,
                item_keys=data.item_keys[index].to(device),
            )
            optimiser.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            optimiser.step()
            losses.append(float(loss.item()))
        top = retrieve(model, val.users, val.items, k, device, config.eval_batch_size)
        recall = quick_recall(top, val, k)
        train_loss = statistics.fmean(losses) if losses else float("nan")
        history.append({"epoch": epoch, "train_loss": train_loss, f"val_recall@{k}": recall})
        # ">=": a tie goes to the later epoch.
        if recall >= best:
            best, best_epoch, epochs_without_best = recall, epoch, 0
            best_state = {n: t.detach().cpu().clone() for n, t in model.state_dict().items()}
        else:
            epochs_without_best += 1
        logger.info(
            "%s seed %d epoch %2d: loss %.4f  val recall@%d %.5f%s",
            variant.name,
            seed,
            epoch,
            train_loss,
            k,
            recall,
            "  (best)" if best_epoch == epoch else "",
        )
        if epochs_without_best >= config.patience:
            logger.info("No new best for %d epochs: stopping early.", config.patience)
            break
    model.load_state_dict(best_state)
    result = SeedResult(
        variant=variant.name,
        seed=seed,
        best_epoch=best_epoch,
        epochs_run=epoch,
        history=history,
        val=score(model, val, config, device),
        n_parameters=count_parameters(model),
        seconds=round(time.perf_counter() - start, 1),
        state=best_state,
    )
    return model, result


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
    """The run to register: best val score; a tie goes to the smaller seed."""
    return min(results, key=lambda r: (-r.val[metric], r.seed))


# ------------------------------------------------------------------ the whole run


@dataclass
class TrainReport:
    """Everything a run produced, saved as JSON (scores only, no customer or article ids)."""

    weeks: list[dict[str, Any]]
    n_pairs: int
    encoder: dict[str, Any]
    device: str
    chosen_variant: str
    registered_seed: int
    summary: dict[str, dict[str, dict[str, list[float]]]]  # variant -> split -> metric -> [m, s]
    runs: list[SeedResult]
    registered_version: str | None = None
    seconds: float = 0.0
    peak_memory_mb: float = 0.0

    def to_json(self) -> str:
        data = asdict(self)
        for run in data["runs"]:
            del run["state"]
        return json.dumps(data, indent=2) + "\n"


def summarise(results: Sequence[SeedResult]) -> dict[str, dict[str, dict[str, list[float]]]]:
    """Variant -> ``val``/``test`` -> metric -> ``[mean, standard deviation]`` over seeds."""
    out: dict[str, dict[str, dict[str, list[float]]]] = {}
    for name in dict.fromkeys(r.variant for r in results):
        mine = [r for r in results if r.variant == name]
        out[name] = {}
        for split in ("val", "test"):
            scored = [s for r in mine if (s := getattr(r, split)) is not None]
            if scored:
                out[name][split] = {
                    metric: list(mean_spread([s[metric] for s in scored])) for metric in scored[0]
                }
    return out


OnRunDone = Callable[[SeedResult, TrainData, Variant], str | None]


def run_training(
    processed_dir: Path = DEFAULT_OUT_DIR,
    model_config: ModelConfig | None = None,
    config: TrainConfig | None = None,
    feature_config: feat.FeatureConfig | None = None,
    on_run_done: OnRunDone | None = None,
) -> tuple[TrainReport, dict[int, TwoTowerModel], FeatureEncoder]:
    """Train every variant and seed, choose on val, score the choice on test.

    ``on_run_done`` is called after each model is trained (the CLI logs it to MLflow
    there, so a crash later doesn't lose finished runs); it may return a run id.
    Returns the report, the trained models of the chosen variant (by seed) and the
    encoder (with ids; :func:`variant_encoder` gives the chosen variant's version).
    """
    model_config = model_config or ModelConfig()
    config = config or TrainConfig()
    feature_config = feature_config or feat.FeatureConfig()
    start = time.perf_counter()
    device = pick_device(config.device)
    logger.info("Training on %s.", device)

    data = build_train_data(processed_dir, feature_config, config)
    logger.info(
        "%s training pairs; %s customer ids, %s article ids.",
        f"{data.n_pairs:,}",
        f"{len(data.encoder.users.id_vocab):,}",
        f"{len(data.encoder.items.id_vocab):,}",
    )
    val = build_eval_set(processed_dir, "val", data.encoder, ["train"])
    logger.info("Val week: %s customers to score.", f"{len(val.customers):,}")

    results: list[SeedResult] = []
    models: dict[tuple[str, int], TwoTowerModel] = {}
    for variant in config.variants:
        for seed in config.seeds:
            model, result = train_one(model_config, config, variant, seed, data, val, device)
            model.cpu()
            models[variant.name, seed] = model
            if on_run_done is not None:
                result.run_id = on_run_done(result, data, variant)
            results.append(result)
    metric = config.select_metric
    chosen = pick_variant(results, metric, [v.name for v in config.variants])
    logger.info("Chosen on val (mean %s): %s", metric, chosen)
    # Free the models of the variants that lost.
    models = {key: m for key, m in models.items() if key[0] == chosen}
    del val

    test = build_eval_set(processed_dir, "test", data.encoder, ["train", "val"])
    logger.info("Test week: %s customers to score.", f"{len(test.customers):,}")
    for result in results:
        if result.variant == chosen:
            model = models[chosen, result.seed].to(device)
            result.test = score(model, test, config, device)
            model.cpu()
    best = pick_seed([r for r in results if r.variant == chosen], metric)
    report = TrainReport(
        weeks=data.weeks,
        n_pairs=data.n_pairs,
        encoder={"users": describe(data.encoder.users), "items": describe(data.encoder.items)},
        device=str(device),
        chosen_variant=chosen,
        registered_seed=best.seed,
        summary=summarise(results),
        runs=results,
        seconds=round(time.perf_counter() - start, 1),
        peak_memory_mb=round(peak_memory_mb()),
    )
    return report, {seed: m for (_, seed), m in models.items()}, data.encoder


# ------------------------------------------------------------------ MLflow


def _mlflow_pytorch() -> Any:
    """``import mlflow.pytorch`` without its side effect on logging.

    Importing it runs ``logging.basicConfig`` (in MLflow's Lightning add-on), which adds
    a second handler to the root logger, so every log line would be printed twice.
    """
    root = logging.getLogger()
    before = list(root.handlers)
    level = root.level
    import mlflow.pytorch

    for handler in [h for h in root.handlers if h not in before]:
        root.removeHandler(handler)
    root.setLevel(level)
    return mlflow.pytorch


def run_params(
    model_config: ModelConfig, config: TrainConfig, variant: Variant, seed: int, data: TrainData
) -> dict[str, Any]:
    return {
        "model": "two-tower",
        "variant": variant.name,
        "seed": seed,
        "user_ids": variant.user_ids,
        "item_ids": variant.item_ids,
        "logq_correction": variant.logq_correction,
        "train_weeks": config.train_weeks,
        "n_pairs": data.n_pairs,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "max_epochs": config.max_epochs,
        "patience": config.patience,
        "n_candidates": config.n_candidates,
        "model_config": asdict(model_config),
        "encoder": {
            "users": describe(variant_encoder(data.encoder, variant).users),
            "items": describe(variant_encoder(data.encoder, variant).items),
        },
    }


def mlflow_logger(
    model_config: ModelConfig,
    config: TrainConfig,
    processed_dir: Path,
    config_files: Sequence[Path] = (),
    uri: str | None = None,
) -> OnRunDone:
    """An ``on_run_done`` callback that logs each finished model as one MLflow run."""
    from shelfsense.tracking import start_run

    def log(result: SeedResult, data: TrainData, variant: Variant) -> str:
        with start_run(
            config.experiment,
            run_name=f"two-tower-{variant.name}-seed{result.seed}",
            params=run_params(model_config, config, variant, result.seed, data),
            processed_dir=processed_dir,
            config_files=config_files,
            tags={"model": "two-tower", "variant": variant.name},
            uri=uri,
        ) as run:
            for row in result.history:
                step = int(row["epoch"])
                run.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=step)
            run.log_metrics({f"val/{k}": v for k, v in result.val.items()})
            run.log_metrics(
                {
                    "best_epoch": result.best_epoch,
                    "epochs_run": result.epochs_run,
                    "n_parameters": result.n_parameters,
                    "train_seconds": result.seconds,
                }
            )
            run.log_dict({"weeks": data.weeks}, "training_weeks.json")
            return run.run_id

    return log


def finish_in_mlflow(
    report: TrainReport,
    models: Mapping[int, TwoTowerModel],
    encoder: FeatureEncoder,
    config: TrainConfig,
    uri: str | None = None,
) -> str | None:
    """Add test scores and tags to the runs, then register the chosen model.

    Returns the registered model version, or ``None`` if the runs were not logged.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    from shelfsense.tracking import metric_name, tracking_uri

    mlflow.set_tracking_uri(uri or tracking_uri())
    client = MlflowClient()
    chosen_runs = [r for r in report.runs if r.variant == report.chosen_variant]
    for result in report.runs:
        if result.run_id is None:
            return None
        client.set_tag(
            result.run_id, "chosen_on_val", str(result.variant == report.chosen_variant).lower()
        )
    for result in chosen_runs:
        assert result.run_id is not None
        for name, value in (result.test or {}).items():
            client.log_metric(result.run_id, metric_name(f"test/{name}"), float(value))
    best = next(r for r in chosen_runs if r.seed == report.registered_seed)
    assert best.run_id is not None
    variant = next(v for v in config.variants if v.name == report.chosen_variant)
    model = models[best.seed].cpu().eval()
    with TemporaryDirectory() as tmp, mlflow.start_run(run_id=best.run_id):
        encoder_file = variant_encoder(encoder, variant).save(Path(tmp))
        info = _mlflow_pytorch().log_model(
            copy.deepcopy(model),
            name=MODEL_ARTIFACT,
            # The whole Python object (needs the shelfsense package to load it again).
            serialization_format="pickle",
            extra_files=[str(encoder_file)],
            pip_requirements=[f"torch=={torch.__version__.split('+')[0]}"],
        )
    version = mlflow.register_model(info.model_uri, config.model_name)
    client.set_registered_model_alias(config.model_name, config.alias, version.version)
    client.set_model_version_tag(config.model_name, version.version, "variant", variant.name)
    client.set_model_version_tag(config.model_name, version.version, "seed", str(best.seed))
    for name in (config.select_metric,):
        client.set_model_version_tag(
            config.model_name, version.version, f"val_{metric_name(name)}", f"{best.val[name]:.5f}"
        )
        if best.test is not None:
            client.set_model_version_tag(
                config.model_name,
                version.version,
                f"test_{metric_name(name)}",
                f"{best.test[name]:.5f}",
            )
    client.set_tag(best.run_id, "registered", f"{config.model_name}@{config.alias}")
    logger.info(
        "Registered %s version %s as %s@%s (variant %s, seed %d).",
        config.model_name,
        version.version,
        config.model_name,
        config.alias,
        variant.name,
        best.seed,
    )
    return str(version.version)


def load_registered(
    uri: str | None = None, model_name: str = "retriever", alias: str = "staging"
) -> tuple[TwoTowerModel, FeatureEncoder]:
    """Load ``models:/<model_name>@<alias>`` and its encoder (what serving will do)."""
    import mlflow

    from shelfsense.tracking import tracking_uri

    mlflow.set_tracking_uri(uri or tracking_uri())
    model_uri = f"models:/{model_name}@{alias}"
    with TemporaryDirectory() as tmp:
        local = Path(mlflow.artifacts.download_artifacts(model_uri, dst_path=tmp))
        model = _mlflow_pytorch().load_model(str(local))
        encoder_files = list(local.rglob("encoder.json"))
        if not encoder_files:
            raise RetrievalError(f"{model_uri} has no encoder.json")
        encoder = FeatureEncoder.load(encoder_files[0])
    if not isinstance(model, TwoTowerModel):
        raise RetrievalError(f"{model_uri} is not a TwoTowerModel")
    return model, encoder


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
    for variant, splits in report.summary.items():
        for split, metrics in splits.items():
            parts = [
                f"{m} {metrics[m][0]:.5f} ± {metrics[m][1]:.5f}"
                for m in ("map@12", config.select_metric)
                if m in metrics
            ]
            chosen = "  (chosen on val)" if variant == report.chosen_variant else ""
            logger.info("%-20s %-4s %s (%d seeds)%s", variant, split, "  ".join(parts), n, chosen)
    logger.info(
        "Registered seed %d of %s. Done in %.1f s, peak memory %.0f MB.",
        report.registered_seed,
        report.chosen_variant,
        report.seconds,
        report.peak_memory_mb,
    )


__all__ = [
    "DEFAULT_CONFIG",
    "TrainConfig",
    "Variant",
    "load_registered",
    "load_train_config",
    "run_training",
]
