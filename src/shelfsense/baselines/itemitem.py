"""Item-item co-occurrence baseline: "customers who bought this also bought ...".

The classic simple *personalised* recommender. The ranker built later has to beat it on
MAP@12 (PRD success metrics).

How one customer's list is made:

1. **Baskets.** A basket is everything one customer bought on one day. Only baskets from
   the last ``history_days`` days of the history are used, and baskets with more than
   ``max_basket_size`` articles are skipped (huge baskets pair everything with everything
   and would use a lot of memory for little signal).
2. **Pair counts.** Two different articles in the same basket are "bought together" once.
   ``count(a, b)`` = the number of baskets that hold both.
3. **Similarity.** Either the raw ``count`` or ``cosine`` =
   ``count(a, b) / sqrt(baskets(a) * baskets(b))``, which stops best sellers from being
   everyone's neighbour. Each article keeps its ``n_neighbours`` most similar articles.
4. **Seeds.** The customer's ``n_seed_items`` most recently bought articles (any time in
   the history, newest first).
5. **Scores.** An article's score is the sum of its similarity to each seed. The highest
   scores come first; ties are broken by ``article_id``.
6. **Fill.** If that gives fewer than ``n_items`` articles (and for customers with no
   history at all), the rest of the list is filled from the popularity list of the last
   ``fill_window_days`` days, skipping articles already in the list. Without a fill, cold
   customers would get nothing and the comparison with popularity would not be fair.

``history_days`` and ``similarity`` are chosen on the validation week, then the chosen
setting is rebuilt from train + val and scored once on the test week, exactly like the
popularity baselines (see ``shelfsense.baselines.popularity``). Nothing is random, so a run
gives exactly the same numbers every time.

Run it with ``make baseline-itemitem`` or ``shelfsense itemitem``.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

import polars as pl
import yaml

from shelfsense.baselines import DEFAULT_CONFIG, DEFAULT_REPORT_DIR, BaselineError
from shelfsense.baselines.popularity import (
    buyer_counts,
    purchases_by_customer,
    read_boundaries,
    top_items,
)
from shelfsense.data.ingest import DEFAULT_OUT_DIR, peak_memory_mb
from shelfsense.data.split import DATE_COLUMN, SPLIT_FOLDER
from shelfsense.eval.metrics import evaluate
from shelfsense.tracking import start_run

logger = logging.getLogger(__name__)

DEFAULT_REPORT: Final = DEFAULT_REPORT_DIR / "itemitem.json"
SIMILARITIES: Final = ("count", "cosine")

__all__ = ["ItemItemConfig", "load_config", "run_itemitem"]


# ------------------------------------------------------------------ config


@dataclass(frozen=True)
class ItemItemConfig:
    """The ``item_item:`` section of ``configs/baselines.yaml`` (plus the experiment)."""

    n_items: int = 200
    ks: tuple[int, ...] = (12, 200)
    history_days: tuple[int, ...] = (28, 84)
    similarity: tuple[str, ...] = SIMILARITIES
    max_basket_size: int = 30
    n_neighbours: int = 50
    n_seed_items: int = 12
    fill_window_days: int = 14
    experiment: str = "baselines"

    def __post_init__(self) -> None:
        if self.n_items < 1:
            raise BaselineError(f"n_items must be 1 or more, got {self.n_items}")
        if not self.ks or any(k < 1 or k > self.n_items for k in self.ks):
            raise BaselineError(f"every k in ks must be between 1 and n_items, got {self.ks}")
        if not self.history_days or any(days < 1 for days in self.history_days):
            raise BaselineError(f"history_days needs values of 1 or more, got {self.history_days}")
        if len(set(self.history_days)) != len(self.history_days):
            raise BaselineError(f"history_days has a repeated value: {self.history_days}")
        if not self.similarity or any(s not in SIMILARITIES for s in self.similarity):
            raise BaselineError(f"similarity must be from {SIMILARITIES}, got {self.similarity}")
        if len(set(self.similarity)) != len(self.similarity):
            raise BaselineError(f"similarity has a repeated value: {self.similarity}")
        for name in ("max_basket_size", "n_neighbours", "n_seed_items", "fill_window_days"):
            minimum = 2 if name == "max_basket_size" else 1
            if getattr(self, name) < minimum:
                raise BaselineError(f"{name} must be {minimum} or more")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], experiment: str) -> ItemItemConfig:
        known = {
            "n_items",
            "ks",
            "history_days",
            "similarity",
            "max_basket_size",
            "n_neighbours",
            "n_seed_items",
            "fill_window_days",
        }
        unknown = set(raw) - known
        if unknown:
            raise BaselineError(f"Unknown item_item setting(s): {sorted(unknown)}")
        try:
            return cls(
                n_items=int(raw.get("n_items", cls.n_items)),
                ks=tuple(int(k) for k in raw.get("ks", cls.ks)),
                history_days=tuple(int(d) for d in raw.get("history_days", cls.history_days)),
                similarity=tuple(str(s) for s in raw.get("similarity", cls.similarity)),
                max_basket_size=int(raw.get("max_basket_size", cls.max_basket_size)),
                n_neighbours=int(raw.get("n_neighbours", cls.n_neighbours)),
                n_seed_items=int(raw.get("n_seed_items", cls.n_seed_items)),
                fill_window_days=int(raw.get("fill_window_days", cls.fill_window_days)),
                experiment=experiment,
            )
        except (TypeError, ValueError) as error:
            raise BaselineError(f"Bad item_item setting: {error}") from error


def load_config(path: Path = DEFAULT_CONFIG) -> ItemItemConfig:
    """Read the ``item_item:`` section of the baselines YAML file."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run from the repository root.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = document.get("item_item")
    if not isinstance(section, dict):
        raise BaselineError(f"{path} has no 'item_item:' section")
    return ItemItemConfig.from_mapping(section, str(document.get("experiment", "baselines")))


# ------------------------------------------------------------------ building blocks


def variant_name(similarity: str, history_days: int) -> str:
    """``("cosine", 28)`` -> ``"cosine-28d"``."""
    return f"{similarity}-{history_days}d"


def neighbours(
    history: pl.LazyFrame,
    end: dt.date,
    history_days: int,
    similarity: str,
    max_basket_size: int,
    n_neighbours: int,
) -> pl.DataFrame:
    """For each article, its ``n_neighbours`` most similar articles.

    Only baskets from the ``history_days`` days up to and including ``end`` count.

    Returns a table with ``article_id``, ``neighbour_id`` and ``similarity``, sorted by
    article, then most similar first (ties: smallest ``neighbour_id`` first).
    """
    day = pl.col(DATE_COLUMN)
    in_window = (day <= end) & (day > end - dt.timedelta(days=history_days))
    # One row per (basket, article). Basket ids are small integers so the self-join below
    # does not copy the long customer id strings into every pair.
    baskets = (
        history.filter(in_window)
        .group_by("customer_id", DATE_COLUMN)
        .agg(pl.col("article_id").unique())
        .filter(pl.col("article_id").list.len() <= max_basket_size)
        .select("article_id")
        .with_row_index("basket")
        .explode("article_id")
        .collect()
    )
    article_baskets = baskets.group_by("article_id").agg(pl.len().alias("n_baskets"))
    pairs = (
        baskets.lazy()
        .join(baskets.lazy(), on="basket", suffix="_other")
        .filter(pl.col("article_id") != pl.col("article_id_other"))
        .group_by("article_id", "article_id_other")
        .agg(pl.len().alias("count"))
        .rename({"article_id_other": "neighbour_id"})
    )
    if similarity == "count":
        scored = pairs.with_columns(pl.col("count").cast(pl.Float64).alias("similarity"))
    elif similarity == "cosine":
        counts = article_baskets.lazy()
        scored = (
            pairs.join(counts, on="article_id")
            .join(
                counts.rename({"article_id": "neighbour_id", "n_baskets": "n_other"}),
                on="neighbour_id",
            )
            .with_columns(
                (
                    pl.col("count")
                    / (pl.col("n_baskets") * pl.col("n_other")).cast(pl.Float64).sqrt()
                ).alias("similarity")
            )
        )
    else:
        raise BaselineError(f"Unknown similarity {similarity!r}")
    return (
        scored.select("article_id", "neighbour_id", "similarity")
        .sort(["article_id", "similarity", "neighbour_id"], descending=[False, True, False])
        .group_by("article_id", maintain_order=True)
        .head(n_neighbours)
        .collect()
    )


def seed_items(
    history: pl.LazyFrame, end: dt.date, customers: Collection[str], n_seed_items: int
) -> pl.DataFrame:
    """Each listed customer's ``n_seed_items`` most recently bought articles.

    Returns ``customer_id`` and ``article_id`` (newest purchase first; same day: smallest
    ``article_id`` first). Customers with no history up to ``end`` are left out.
    """
    wanted = pl.DataFrame({"customer_id": sorted(customers)}, schema={"customer_id": pl.String})
    return (
        history.filter(pl.col(DATE_COLUMN) <= end)
        .join(wanted.lazy(), on="customer_id", how="semi")
        .group_by("customer_id", "article_id")
        .agg(pl.col(DATE_COLUMN).max().alias("last_day"))
        .sort(["customer_id", "last_day", "article_id"], descending=[False, True, False])
        .group_by("customer_id", maintain_order=True)
        .head(n_seed_items)
        .select("customer_id", "article_id")
        .collect()
    )


def score_customers(seeds: pl.DataFrame, table: pl.DataFrame, n_items: int) -> dict[str, list[str]]:
    """Customer id -> up to ``n_items`` articles, best summed similarity first."""
    ranked = (
        seeds.lazy()
        .join(table.lazy(), on="article_id")
        .group_by("customer_id", "neighbour_id")
        .agg(pl.col("similarity").sum())
        .sort(["customer_id", "similarity", "neighbour_id"], descending=[False, True, False])
        .group_by("customer_id", maintain_order=True)
        .agg(pl.col("neighbour_id").head(n_items))
        .collect()
    )
    return dict(ranked.iter_rows())


def fill_up(personal: Sequence[str], fallback: Sequence[str], n_items: int) -> list[str]:
    """``personal`` first, then ``fallback`` articles not already in it, cut to ``n_items``."""
    out = list(personal[:n_items])
    seen = set(out)
    for item in fallback:
        if len(out) >= n_items:
            break
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


def recommend(
    history: pl.LazyFrame,
    end: dt.date,
    customers: Collection[str],
    config: ItemItemConfig,
    similarity: str,
    history_days: int,
) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Full lists for ``customers``, plus how many item-item articles each list starts with."""
    table = neighbours(
        history, end, history_days, similarity, config.max_basket_size, config.n_neighbours
    )
    seeds = seed_items(history, end, customers, config.n_seed_items)
    personal = score_customers(seeds, table, config.n_items)
    fallback = top_items(history, config.n_items, end, config.fill_window_days)
    fallback_items = fallback["article_id"].to_list()
    lists = {c: fill_up(personal.get(c, []), fallback_items, config.n_items) for c in customers}
    n_personal = {c: min(len(personal.get(c, [])), config.n_items) for c in customers}
    return lists, n_personal


def personal_share(
    n_personal: Mapping[str, int], relevant: Mapping[str, Collection[str]], k: int
) -> dict[str, float]:
    """How much of the top ``k`` came from item-item (the rest is popularity fill)."""
    scored = [c for c, items in relevant.items() if items]
    if not scored:
        return {f"personal_share@{k}": 0.0, "personal_customers": 0.0}
    return {
        f"personal_share@{k}": sum(min(n_personal.get(c, 0), k) for c in scored)
        / (k * len(scored)),
        "personal_customers": sum(1 for c in scored if n_personal.get(c, 0) > 0) / len(scored),
    }


def pick_setting(
    val_scores: Mapping[tuple[str, int], Mapping[str, float]],
    similarity_order: Sequence[str],
    metric: str = "map@12",
) -> tuple[str, int]:
    """Best validation score; a tie goes to the shorter history, then the first similarity."""
    if not val_scores:
        raise BaselineError("No item-item settings to choose from.")
    return min(
        val_scores,
        key=lambda s: (-val_scores[s][metric], s[1], similarity_order.index(s[0])),
    )


# ------------------------------------------------------------------ the whole run


@dataclass
class ItemItemVariant:
    """Scores of one setting (similarity + history length)."""

    name: str
    similarity: str
    history_days: int
    val: dict[str, float]
    test: dict[str, float] | None = None  # None = not scored on test (not chosen)
    chosen_on_val: bool = False


@dataclass
class ItemItemReport:
    """Everything a run produced, saved as JSON (aggregate numbers only, no ids)."""

    val_history_end: str
    test_history_end: str
    val_customers: int
    test_customers: int
    chosen: str
    variants: list[ItemItemVariant]
    seconds: float = 0.0
    peak_memory_mb: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"


def _score(
    history: pl.LazyFrame,
    end: dt.date,
    relevant: Mapping[str, Collection[str]],
    config: ItemItemConfig,
    similarity: str,
    history_days: int,
    catalogue: Collection[str],
    buyers: Mapping[str, int],
    n_customers: int,
) -> dict[str, float]:
    customers = [c for c, items in relevant.items() if items]
    lists, n_personal = recommend(history, end, customers, config, similarity, history_days)
    scores = evaluate(
        lists, relevant, config.ks, catalogue=catalogue, buyers=buyers, n_customers=n_customers
    )
    scores.update(personal_share(n_personal, relevant, min(config.ks)))
    return scores


def run_itemitem(
    processed_dir: Path = DEFAULT_OUT_DIR, config: ItemItemConfig | None = None
) -> ItemItemReport:
    """Build, choose and score the item-item settings. Does not log to MLflow."""
    config = config or ItemItemConfig()
    start = time.perf_counter()
    split_dir = processed_dir / SPLIT_FOLDER
    bounds = read_boundaries(split_dir)
    for name in ("train", "val", "test"):
        if not (split_dir / f"{name}.parquet").is_file():
            raise FileNotFoundError(f"{split_dir / name}.parquet not found. Run `make data`.")
    train = pl.scan_parquet(split_dir / "train.parquet")
    val = pl.scan_parquet(split_dir / "val.parquet")
    test = pl.scan_parquet(split_dir / "test.parquet")
    catalogue = set(
        pl.scan_parquet(processed_dir / "articles.parquet")
        .select("article_id")
        .collect()["article_id"]
        .to_list()
    )
    metric = "map@12" if 12 in config.ks else f"map@{min(config.ks)}"

    # 1. Validation: every setting, built from train only.
    val_relevant = purchases_by_customer(val)
    buyers, n_customers = buyer_counts(train)
    on_val: dict[tuple[str, int], dict[str, float]] = {}
    for days in config.history_days:
        for similarity in config.similarity:
            scores = _score(
                train, bounds.train_end, val_relevant, config, similarity, days,
                catalogue, buyers, n_customers,
            )  # fmt: skip
            on_val[(similarity, days)] = scores
            logger.info(
                "val  %-12s %s %.5f", variant_name(similarity, days), metric, scores[metric]
            )

    # 2. Choose on val only.
    chosen = pick_setting(on_val, config.similarity, metric)
    logger.info("Chosen on val: %s", variant_name(*chosen))

    # 3. Test: the chosen setting rebuilt from train + val, scored once.
    test_relevant = purchases_by_customer(test)
    history = pl.concat([train, val])
    buyers, n_customers = buyer_counts(history)
    on_test = _score(
        history, bounds.val_end, test_relevant, config, chosen[0], chosen[1],
        catalogue, buyers, n_customers,
    )  # fmt: skip

    variants = [
        ItemItemVariant(
            name=variant_name(similarity, days),
            similarity=similarity,
            history_days=days,
            val=scores,
            test=on_test if (similarity, days) == chosen else None,
            chosen_on_val=(similarity, days) == chosen,
        )
        for (similarity, days), scores in on_val.items()
    ]
    return ItemItemReport(
        val_history_end=bounds.train_end.isoformat(),
        test_history_end=bounds.val_end.isoformat(),
        val_customers=sum(1 for items in val_relevant.values() if items),
        test_customers=sum(1 for items in test_relevant.values() if items),
        chosen=variant_name(*chosen),
        variants=variants,
        seconds=round(time.perf_counter() - start, 1),
        peak_memory_mb=round(peak_memory_mb()),
    )


def log_to_mlflow(
    report: ItemItemReport,
    config: ItemItemConfig,
    processed_dir: Path,
    config_files: Sequence[Path] = (),
    uri: str | None = None,
) -> list[str]:
    """One MLflow run per setting. Returns the run ids."""
    run_ids = []
    for variant in report.variants:
        params = {
            "model": "itemitem",
            "variant": variant.name,
            "similarity": variant.similarity,
            "history_days": variant.history_days,
            "max_basket_size": config.max_basket_size,
            "n_neighbours": config.n_neighbours,
            "n_seed_items": config.n_seed_items,
            "fill_window_days": config.fill_window_days,
            "n_items": config.n_items,
            "ks": ",".join(str(k) for k in config.ks),
            "val_history_end": report.val_history_end,
            "test_history_end": report.test_history_end,
        }
        tags = {
            "model": "itemitem",
            "chosen_on_val": str(variant.chosen_on_val).lower(),
            "scored_on_test": str(variant.test is not None).lower(),
        }
        with start_run(
            config.experiment,
            run_name=f"itemitem-{variant.name}",
            params=params,
            processed_dir=processed_dir,
            config_files=config_files,
            tags=tags,
            uri=uri,
        ) as run:
            run.log_metrics({f"val/{name}": value for name, value in variant.val.items()})
            if variant.test is not None:
                run.log_metrics({f"test/{name}": value for name, value in variant.test.items()})
            run_ids.append(run.run_id)
    return run_ids


def write_report(report: ItemItemReport, path: Path = DEFAULT_REPORT) -> None:
    """Save the report as JSON (written to a temporary file first, then renamed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(report.to_json(), encoding="utf-8")
    os.replace(tmp, path)


def log_summary(report: ItemItemReport) -> None:
    """Print a small results table to the log."""
    logger.info(
        "Scored %d val customers and %d test customers.",
        report.val_customers,
        report.test_customers,
    )
    for v in report.variants:
        test = "not scored" if v.test is None else f"{v.test.get('map@12', float('nan')):.5f}"
        logger.info(
            "%-12s val map@12 %.5f  test map@12 %s%s",
            v.name,
            v.val.get("map@12", float("nan")),
            test,
            "  (chosen on val)" if v.chosen_on_val else "",
        )
    logger.info("Done in %.1f s, peak memory %.0f MB.", report.seconds, report.peak_memory_mb)
