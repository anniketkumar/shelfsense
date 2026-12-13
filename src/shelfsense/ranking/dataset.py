"""Build the ranker's training data from real retrieval output.

The ranker (LightGBM LambdaRank, ADR-003) does not look at the whole catalogue. It only
re-orders the ~200 candidates the retriever found for one customer. So it has to learn
from exactly that situation: "here are the 200 articles the retriever picked for this
customer; which ones did they really buy?"

One **group** = one customer in one week:

* the 200 candidates ``retriever@staging`` finds for them (exact search over every
  article, the same result as the Flat FAISS index chosen in ADR-002),
* a **label** per candidate: 1 if the customer bought that article in the target week,
  else 0,
* **features** per candidate: the customer's features, the article's features and the
  cross features of :mod:`shelfsense.ranking.features` (two-tower score, category
  match, price delta, repeat purchase ...).

Which weeks (the feature snapshots of ``make features``)::

    split  features use history up to  target week (labels)   who gets a group
    train  2020-09-01                  2020-09-02 .. 09-08     buyers with >= 1 bought
                                                               article among candidates
    val    2020-09-08 (train end)      2020-09-09 .. 09-15     every buyer of the week
    test   2020-09-15 (val end)        2020-09-16 .. 09-22     every buyer of the week

Train groups without any bought candidate are dropped: every label is 0, so LambdaRank
can't learn an order from them (ADR-003). Val and test keep every buyer, so the ranker
is later scored on all of them, like every other model in ``docs/eval_report.md``.

How target leakage is prevented: the features come from the snapshot (history up to
``as_of``, checked again here against the feature schemas, which reject "days since"
of 0 or less), the repeat-purchase history uses the same cut, and the target week is
only read to write the ``label`` column. ``tests/ranking/test_dataset.py`` proves it:
changing what customers bought in the target week changes the labels and nothing else.

Output: ``<processed>/ranker/<split>/part-*.parquet`` (rows sorted by customer, then
retriever rank, so each group is one block of rows) and ``<processed>/ranker/ranker.json``
(group sizes, label counts, candidate recall, the retriever version, the feature list).
"""

from __future__ import annotations

import datetime as dt
import fnmatch
import json
import logging
import os
import shutil
import statistics
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
import polars as pl
import torch
import yaml

from shelfsense.baselines import DEFAULT_REPORT_DIR
from shelfsense.data import features as feat
from shelfsense.data.ingest import peak_memory_mb
from shelfsense.data.split import DATE_COLUMN, SPLIT_FOLDER, SPLIT_NAMES
from shelfsense.ranking import DEFAULT_CONFIG, RankingError
from shelfsense.ranking.features import (
    ITEM_ID,
    USER_ID,
    add_cross_features,
    user_item_history,
)
from shelfsense.retrieval.encoding import FeatureEncoder
from shelfsense.retrieval.model import TowerInput, TwoTowerModel

logger = logging.getLogger(__name__)

RANKER_FOLDER: Final = "ranker"
SUMMARY_FILE: Final = "ranker.json"
DEFAULT_REPORT: Final = DEFAULT_REPORT_DIR / "ranker_dataset.json"
LABEL: Final = "label"
COMPRESSION: Final = "zstd"
# Never dropped: the retriever's rank orders ties and gives the "retriever order" line.
KEEP_ALWAYS: Final = ("tt_rank",)

# ------------------------------------------------------------------ config


@dataclass(frozen=True)
class DatasetConfig:
    """The ``dataset:`` section of ``configs/ranker.yaml``."""

    n_candidates: int = 200
    splits: tuple[str, ...] = feat.SNAPSHOT_NAMES
    drop_train_groups_without_purchase: bool = True
    customers_per_chunk: int = 10_000
    batch_size: int = 1024
    device: str = "auto"
    retriever_name: str = "retriever"
    retriever_alias: str = "staging"
    # Features left out of the ranker data: exact names or patterns with * (the feature
    # ablation, docs/experiments/ranker-features.md, found they don't help).
    drop_features: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("n_candidates", "customers_per_chunk", "batch_size"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise RankingError(
                    f"dataset.{name} must be a whole number of at least 1, got {value!r}"
                )
        unknown = set(self.splits) - set(feat.SNAPSHOT_NAMES)
        if unknown or not self.splits:
            raise RankingError(
                f"dataset.splits must be some of {list(feat.SNAPSHOT_NAMES)}, "
                f"got {list(self.splits)}"
            )
        if not isinstance(self.drop_train_groups_without_purchase, bool):
            raise RankingError("dataset.drop_train_groups_without_purchase must be true or false")
        if self.device not in ("auto", "cpu", "cuda"):
            raise RankingError(f"dataset.device must be auto, cpu or cuda, got {self.device!r}")
        if not all(isinstance(f, str) and f for f in self.drop_features):
            raise RankingError("dataset.drop_features must be a list of feature names")
        kept = set(KEEP_ALWAYS) & set(self.drop_features)
        if kept:
            raise RankingError(f"dataset.drop_features can't drop {sorted(kept)} (needed)")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> DatasetConfig:
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(raw) - known
        if unknown:
            raise RankingError(f"Unknown key(s) in dataset config: {sorted(unknown)}")
        values = dict(raw)
        for key in ("splits", "drop_features"):
            if key in values:
                if not isinstance(values[key], list):
                    raise RankingError(f"dataset.{key} must be a list, got {values[key]!r}")
                values[key] = tuple(values[key])
        return cls(**values)


def load_config(path: Path = DEFAULT_CONFIG) -> DatasetConfig:
    """Read the ``dataset:`` section of ``configs/ranker.yaml``."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run from the repository root.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = document.get("dataset")
    if not isinstance(section, dict):
        raise RankingError(f"{path} has no 'dataset:' section")
    return DatasetConfig.from_mapping(section)


# ------------------------------------------------------------------ inputs


@dataclass
class SnapshotTables:
    """One feature snapshot as written by ``make features``, checked again."""

    snapshot: feat.Snapshot
    groups: list[str]
    users: pl.DataFrame
    items: pl.DataFrame


def read_snapshot(processed_dir: Path, name: str) -> SnapshotTables:
    """Load one snapshot and re-check it against the feature schemas (leakage guard)."""
    folder = processed_dir / feat.FEATURES_FOLDER / name
    for file in ("features.json", "user_features.parquet", "item_features.parquet"):
        if not (folder / file).is_file():
            raise FileNotFoundError(f"{folder / file} not found. Run `make features` first.")
    meta = json.loads((folder / "features.json").read_text(encoding="utf-8"))
    raw = meta["snapshot"]
    snapshot = feat.Snapshot(
        name=str(raw["name"]),
        as_of=_date(raw["as_of"]),
        target_start=_date(raw["target_start"]),
        target_end=_date(raw["target_end"]),
    )
    if not snapshot.as_of < snapshot.target_start <= snapshot.target_end:
        raise RankingError(f"Snapshot {name}: history must end before the target week starts")
    config = feat.FeatureConfig.from_mapping(meta["config"])
    groups = [str(g) for g in meta["affinity_groups"]]
    users = pl.read_parquet(folder / "user_features.parquet")
    items = pl.read_parquet(folder / "item_features.parquet").sort(ITEM_ID)
    feat.check_features("user_features", users, feat.user_schema(config, groups))
    feat.check_features("item_features", items, feat.item_schema(config))
    return SnapshotTables(snapshot, groups, users, items)


def _date(value: str) -> dt.date:
    return dt.date.fromisoformat(value)


def target_purchases(split_dir: Path, snapshot: feat.Snapshot) -> pl.DataFrame:
    """Distinct (customer, article) bought in the snapshot's target week: the labels."""
    paths = [split_dir / f"{n}.parquet" for n in SPLIT_NAMES]
    return (
        pl.concat([pl.scan_parquet(p) for p in paths])
        .filter(pl.col(DATE_COLUMN).is_between(snapshot.target_start, snapshot.target_end))
        .select(USER_ID, ITEM_ID)
        .unique()
        .sort(USER_ID, ITEM_ID)
        .collect()
    )


# ------------------------------------------------------------------ retrieval


def _rows(batch: TowerInput, index: slice) -> TowerInput:
    return TowerInput(batch.ids[index], batch.categorical[index], batch.dense[index])


@torch.no_grad()
def encode(
    model: TwoTowerModel, batch: TowerInput, kind: str, device: torch.device, batch_size: int
) -> torch.Tensor:
    """Vectors for every row of ``batch`` (dropout off), on ``device``."""
    model.eval()
    vectors = model.user_vectors if kind == "user" else model.item_vectors
    parts = [
        vectors(_rows(batch, slice(i, i + batch_size)).to(device))
        for i in range(0, batch.batch_size, batch_size)
    ]
    return torch.cat(parts)


@torch.no_grad()
def top_candidates(
    user_vectors: torch.Tensor, item_vectors: torch.Tensor, k: int, batch_size: int
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Exact top-``k`` by dot product: (scores, article positions), best first."""
    k = min(k, item_vectors.shape[0])
    scores, positions = [], []
    for i in range(0, user_vectors.shape[0], batch_size):
        top = torch.topk(user_vectors[i : i + batch_size] @ item_vectors.T, k, dim=1)
        scores.append(top.values.cpu().numpy())
        positions.append(top.indices.cpu().numpy())
    if not scores:
        return np.zeros((0, k), dtype=np.float32), np.zeros((0, k), dtype=np.int64)
    return np.concatenate(scores), np.concatenate(positions)


# ------------------------------------------------------------------ one split


@dataclass
class SplitSummary:
    """What one split produced. Saved in ``ranker.json`` (counts only, never ids)."""

    split: str
    features_up_to: str
    target_start: str
    target_end: str
    buyers: int
    cold_buyers: int
    purchases: int
    groups: int
    groups_dropped_without_purchase: int
    rows: int
    positives: int
    group_size: dict[str, float]
    positives_per_group: dict[str, float]
    share_of_groups_with_purchase: float
    candidate_recall: float
    seconds: float


@dataclass
class _Counter:
    sizes: list[int] = field(default_factory=list)
    positives: list[int] = field(default_factory=list)
    recalls: list[float] = field(default_factory=list)
    dropped: int = 0
    cold: int = 0


def _stats(values: Sequence[int]) -> dict[str, float]:
    if not values:
        return {"min": 0, "mean": 0.0, "max": 0}
    return {
        "min": min(values),
        "mean": round(statistics.fmean(values), 3),
        "max": max(values),
    }


def build_split(
    processed_dir: Path,
    name: str,
    model: TwoTowerModel,
    encoder: FeatureEncoder,
    config: DatasetConfig,
    device: torch.device,
) -> tuple[SplitSummary, list[str]]:
    """Write ``<processed>/ranker/<name>/part-*.parquet``; return counts + columns."""
    start = time.perf_counter()
    split_dir = processed_dir / SPLIT_FOLDER
    tables = read_snapshot(processed_dir, name)
    snapshot = tables.snapshot
    labels = target_purchases(split_dir, snapshot)
    buyers = labels[USER_ID].unique().sort().to_list()
    known = tables.users.join(pl.DataFrame({USER_ID: buyers}), on=USER_ID, how="semi")
    if known.height != len(buyers):
        raise RankingError(f"{name}: some buyers are missing from user_features.parquet")
    relevant = labels.group_by(USER_ID).len("n_bought")

    items = tables.items
    item_vectors = encode(model, encoder.items.encode(items), "item", device, config.batch_size)
    article_ids = items[ITEM_ID].to_numpy()
    history = user_item_history(feat.history(split_dir, snapshot.as_of), buyers)
    drop_empty = name == "train" and config.drop_train_groups_without_purchase

    out_dir = processed_dir / RANKER_FOLDER / name
    tmp_dir = out_dir.with_name(f"{name}.tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True)
    count = _Counter()
    columns: list[str] = []
    part = 0
    for i in range(0, len(buyers), config.customers_per_chunk):
        chunk = buyers[i : i + config.customers_per_chunk]
        users = tables.users.join(pl.DataFrame({USER_ID: chunk}), on=USER_ID, how="semi").sort(
            USER_ID
        )
        count.cold += int((~users["has_history"]).sum())
        user_vectors = encode(model, encoder.users.encode(users), "user", device, config.batch_size)
        scores, positions = top_candidates(
            user_vectors, item_vectors, config.n_candidates, config.batch_size
        )
        k = positions.shape[1]
        candidates = pl.DataFrame(
            {
                USER_ID: np.repeat(users[USER_ID].to_numpy(), k),
                ITEM_ID: article_ids[positions.ravel()],
                "tt_score": scores.ravel().astype(np.float32),
                "tt_rank": np.tile(np.arange(1, k + 1, dtype=np.uint16), users.height),
            }
        )
        rows = add_cross_features(
            candidates,
            users,
            items,
            history.join(pl.DataFrame({USER_ID: chunk}), on=USER_ID, how="semi"),
            tables.groups,
            snapshot.target_start,
        )
        rows = (
            rows.join(
                labels.with_columns(pl.lit(1, dtype=pl.UInt8).alias(LABEL)),
                on=[USER_ID, ITEM_ID],
                how="left",
                maintain_order="left",
            )
            .with_columns(pl.col(LABEL).fill_null(0))
            .select(USER_ID, ITEM_ID, LABEL, pl.exclude(USER_ID, ITEM_ID, LABEL))
        )
        _check_no_leak(rows, name)
        rows = rows.drop(columns_to_drop(rows.columns, config.drop_features))
        per_group = (
            rows.group_by(USER_ID, maintain_order=True)
            .agg(pl.len().alias("size"), pl.col(LABEL).cast(pl.UInt32).sum().alias("pos"))
            .join(relevant, on=USER_ID, how="left", maintain_order="left")
        )
        count.recalls += (per_group["pos"] / per_group["n_bought"]).to_list()
        if drop_empty:
            keep = per_group.filter(pl.col("pos") > 0)
            count.dropped += per_group.height - keep.height
            rows = rows.join(keep.select(USER_ID), on=USER_ID, how="semi", maintain_order="left")
            per_group = keep
        count.sizes += per_group["size"].to_list()
        count.positives += per_group["pos"].to_list()
        columns = rows.columns
        if rows.height:
            rows.write_parquet(tmp_dir / f"part-{part:05d}.parquet", compression=COMPRESSION)
            part += 1
    shutil.rmtree(out_dir, ignore_errors=True)
    os.replace(tmp_dir, out_dir)  # Never leaves a half-written split behind.

    groups_seen = len(count.recalls)
    with_purchase = sum(1 for r in count.recalls if r > 0)
    summary = SplitSummary(
        split=name,
        features_up_to=snapshot.as_of.isoformat(),
        target_start=snapshot.target_start.isoformat(),
        target_end=snapshot.target_end.isoformat(),
        buyers=len(buyers),
        cold_buyers=count.cold,
        purchases=labels.height,
        groups=len(count.sizes),
        groups_dropped_without_purchase=count.dropped,
        rows=sum(count.sizes),
        positives=sum(count.positives),
        group_size=_stats(count.sizes),
        positives_per_group=_stats(count.positives),
        share_of_groups_with_purchase=round(with_purchase / groups_seen, 4) if groups_seen else 0.0,
        candidate_recall=round(statistics.fmean(count.recalls), 4) if count.recalls else 0.0,
        seconds=round(time.perf_counter() - start, 1),
    )
    return summary, columns


def columns_to_drop(columns: Sequence[str], drop: Sequence[str]) -> list[str]:
    """The feature columns named (or matched by a * pattern) in ``drop``.

    An exact name that isn't a column, or a pattern that matches nothing, is an error, so
    a typo can't silently keep a feature.
    """
    features = [c for c in columns if c not in (USER_ID, ITEM_ID, LABEL)]
    out: list[str] = []
    for entry in drop:
        found = [c for c in features if fnmatch.fnmatchcase(c, entry)]
        if not found:
            raise RankingError(f"dataset.drop_features: {entry!r} matches no feature")
        out += [c for c in found if c not in out]
    needed = [c for c in out if c in KEEP_ALWAYS]
    if needed:
        raise RankingError(f"dataset.drop_features can't drop {needed} (needed)")
    return out


def _check_no_leak(rows: pl.DataFrame, name: str) -> None:
    """Every "days since" must point to a day before the target week (>= 1)."""
    days = [c for c in rows.columns if c.startswith("days_since_")]
    bad = [c for c in days if (rows[c].drop_nulls() < 1).any()]
    if bad:
        raise RankingError(f"{name}: {bad} have values < 1, so they use the target week (leak)")


# ------------------------------------------------------------------ the whole job


@dataclass
class DatasetReport:
    retriever: dict[str, str]
    n_candidates: int
    n_articles: int
    label: str
    group_column: str
    features: list[str]
    categorical_features: list[str]
    splits: list[SplitSummary]
    config: dict[str, Any]
    seconds: float = 0.0
    peak_memory_mb: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def build_dataset(
    processed_dir: Path,
    model: TwoTowerModel,
    encoder: FeatureEncoder,
    config: DatasetConfig | None = None,
    retriever: Mapping[str, str] | None = None,
) -> DatasetReport:
    """Build every split in ``config.splits`` and write ``ranker.json``."""
    config = config or DatasetConfig()
    start = time.perf_counter()
    device = pick_device(config.device)
    model = model.to(device)
    summaries: list[SplitSummary] = []
    columns: list[str] = []
    for name in feat.SNAPSHOT_NAMES:
        if name not in config.splits:
            continue
        summary, columns = build_split(processed_dir, name, model, encoder, config, device)
        log_split(summary)
        summaries.append(summary)
    features = [c for c in columns if c not in (USER_ID, ITEM_ID, LABEL)]
    n_articles = pl.scan_parquet(processed_dir / "articles.parquet").select(pl.len()).collect()
    sample = next((processed_dir / RANKER_FOLDER).glob("*/part-*.parquet"), None)
    categorical = []
    if sample is not None:
        schema = pl.read_parquet_schema(sample)
        categorical = [
            c
            for c in features
            if isinstance(schema[c], pl.Categorical | pl.Enum) or schema[c] == pl.String
        ]
    report = DatasetReport(
        retriever=dict(retriever or {}),
        n_candidates=config.n_candidates,
        n_articles=int(n_articles.item()),
        label=LABEL,
        group_column=USER_ID,
        features=features,
        categorical_features=categorical,
        splits=summaries,
        config=asdict(config),
        seconds=round(time.perf_counter() - start, 1),
        peak_memory_mb=round(peak_memory_mb()),
    )
    folder = processed_dir / RANKER_FOLDER
    tmp = folder / f"{SUMMARY_FILE}.tmp"
    tmp.write_text(report.to_json(), encoding="utf-8")
    os.replace(tmp, folder / SUMMARY_FILE)
    return report


def load_retriever(
    config: DatasetConfig, uri: str | None = None
) -> tuple[TwoTowerModel, FeatureEncoder, dict[str, str]]:
    """``models:/<retriever_name>@<retriever_alias>``, its encoder and its version."""
    import mlflow
    from mlflow.tracking import MlflowClient

    from shelfsense.retrieval.train import load_registered
    from shelfsense.tracking import tracking_uri

    mlflow.set_tracking_uri(uri or tracking_uri())
    version = MlflowClient().get_model_version_by_alias(
        config.retriever_name, config.retriever_alias
    )
    model, encoder = load_registered(uri, config.retriever_name, config.retriever_alias)
    info = {
        "model_name": config.retriever_name,
        "alias": config.retriever_alias,
        "version": str(version.version),
    }
    return model, encoder, info


def write_report(report: DatasetReport, path: Path = DEFAULT_REPORT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(report.to_json(), encoding="utf-8")
    os.replace(tmp, path)


def log_split(s: SplitSummary) -> None:
    """The group sizes and label counts of one split, in the log."""
    logger.info(
        "%-5s features up to %s -> labels %s .. %s: %s buyers (%s cold), %s purchases",
        s.split,
        s.features_up_to,
        s.target_start,
        s.target_end,
        f"{s.buyers:,}",
        f"{s.cold_buyers:,}",
        f"{s.purchases:,}",
    )
    logger.info(
        "      %s groups (%s dropped: no bought candidate), %s rows, group size "
        "min/mean/max %s/%s/%s",
        f"{s.groups:,}",
        f"{s.groups_dropped_without_purchase:,}",
        f"{s.rows:,}",
        s.group_size["min"],
        s.group_size["mean"],
        s.group_size["max"],
    )
    logger.info(
        "      %s positive rows (%.2f %%), bought per group mean/max %s/%s, "
        "%.1f %% of buyers have a bought candidate, candidate recall %.4f (%.1f s)",
        f"{s.positives:,}",
        100 * s.positives / s.rows if s.rows else 0.0,
        s.positives_per_group["mean"],
        s.positives_per_group["max"],
        100 * s.share_of_groups_with_purchase,
        s.candidate_recall,
        s.seconds,
    )
