"""Popularity baselines: "recommend what sells".

Fashion sales are very concentrated (the top 20 % of articles sell about 80 % of units,
see ``docs/experiments/eda.md``), so simply showing the best sellers is a strong, honest
baseline. Every personalised model in this project has to beat it.

Two kinds of popularity list. Both give **every customer the same list**:

* **global**: the articles with the most units sold over the whole history.
* **recent window** (``recent-7d``, ``recent-14d`` ...): the articles with the most units
  sold in the last N days of the history. The EDA found recent popularity predicts next
  week about twice as well as all-history popularity.

"Units" means the sum of ``quantity`` (ingest merged identical rows into ``quantity``).
Ties are broken by ``article_id`` (smallest first), so the lists never change between
runs. Nothing is random, so a run gives exactly the same numbers every time.

How a run is scored (ADR-006), with the real H&M dates::

    history for val:   train ............ 2020-09-08 | val week 09-09..09-15 (scored)
    history for test:  train + val ...... 2020-09-15 | test week 09-16..09-22 (scored once)

1. **Validation.** Build the global list and one list per ``window_days`` from train
   only, and score each on the customers who bought something in the val week.
2. **Pick the window.** The window with the best val MAP@12 is chosen (a tie goes to
   the shorter window, the more recent one). The test week is never used to choose.
3. **Test.** Rebuild the global list and the chosen window's list from train **plus**
   val, so "the last 7 days" really is the week just before the test week, and score
   them once on the test week. The other windows are not scored on test.
4. **Log.** One MLflow run per list (``popularity-global``, ``popularity-recent-7d`` ...)
   with ``val/…`` metrics, ``test/…`` metrics where scored, and the article lists.

Run it with ``make baseline-popularity`` or ``shelfsense popularity``.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

import polars as pl
import yaml

from shelfsense.baselines import DEFAULT_CONFIG, DEFAULT_REPORT_DIR, BaselineError
from shelfsense.data.ingest import DEFAULT_OUT_DIR, peak_memory_mb
from shelfsense.data.split import DATE_COLUMN, SPLIT_FOLDER, SplitBoundaries
from shelfsense.eval.metrics import evaluate
from shelfsense.tracking import start_run

logger = logging.getLogger(__name__)

DEFAULT_REPORT: Final = DEFAULT_REPORT_DIR / "popularity.json"
GLOBAL: Final = "global"

__all__ = ["DEFAULT_CONFIG", "BaselineError", "run_popularity"]


# ------------------------------------------------------------------ config


@dataclass(frozen=True)
class PopularityConfig:
    """The ``popularity:`` section of ``configs/baselines.yaml`` (plus the experiment)."""

    n_items: int = 200
    ks: tuple[int, ...] = (12, 200)
    window_days: tuple[int, ...] = (7, 14, 28)
    experiment: str = "baselines"

    def __post_init__(self) -> None:
        if self.n_items < 1:
            raise BaselineError(f"n_items must be 1 or more, got {self.n_items}")
        if not self.ks or any(k < 1 or k > self.n_items for k in self.ks):
            raise BaselineError(f"every k in ks must be between 1 and n_items, got {self.ks}")
        if any(days < 1 for days in self.window_days):
            raise BaselineError(f"window_days must all be 1 or more, got {self.window_days}")
        if len(set(self.window_days)) != len(self.window_days):
            raise BaselineError(f"window_days has a repeated value: {self.window_days}")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], experiment: str) -> PopularityConfig:
        known = {"n_items", "ks", "window_days"}
        unknown = set(raw) - known
        if unknown:
            raise BaselineError(f"Unknown popularity setting(s): {sorted(unknown)}")
        try:
            n_items = int(raw.get("n_items", cls.n_items))
            ks = tuple(int(k) for k in raw.get("ks", cls.ks))
            window_days = tuple(int(d) for d in raw.get("window_days", cls.window_days))
        except (TypeError, ValueError) as error:
            raise BaselineError(f"Bad popularity setting: {error}") from error
        return cls(n_items=n_items, ks=ks, window_days=window_days, experiment=experiment)


def load_config(path: Path = DEFAULT_CONFIG) -> PopularityConfig:
    """Read the ``popularity:`` section of the baselines YAML file."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run from the repository root.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = document.get("popularity")
    if not isinstance(section, dict):
        raise BaselineError(f"{path} has no 'popularity:' section")
    return PopularityConfig.from_mapping(section, str(document.get("experiment", "baselines")))


# ------------------------------------------------------------------ building blocks


def variant_name(window_days: int | None) -> str:
    """``None`` -> ``"global"``, ``7`` -> ``"recent-7d"``."""
    return GLOBAL if window_days is None else f"recent-{window_days}d"


def top_items(
    history: pl.LazyFrame, n_items: int, end: dt.date, window_days: int | None = None
) -> pl.DataFrame:
    """The ``n_items`` best-selling articles up to and including ``end``.

    With ``window_days``, only the last ``window_days`` days count: for 7 days and
    ``end`` = 2020-09-08 that is 2020-09-02 to 2020-09-08.

    Returns a table with ``article_id`` and ``units``, best seller first.
    """
    day = pl.col(DATE_COLUMN)
    in_window = day <= end
    if window_days is not None:
        in_window &= day > end - dt.timedelta(days=window_days)
    return (
        history.filter(in_window)
        .group_by("article_id")
        .agg(pl.col("quantity").cast(pl.Int64).sum().alias("units"))
        .sort(["units", "article_id"], descending=[True, False])
        .head(n_items)
        .collect()
    )


def purchases_by_customer(week: pl.LazyFrame) -> dict[str, set[str]]:
    """Customer id -> the articles they bought (the "right answers" for one week)."""
    table = week.group_by("customer_id").agg(pl.col("article_id").unique()).collect()
    return {customer: set(articles) for customer, articles in table.iter_rows()}


def buyer_counts(history: pl.LazyFrame) -> tuple[dict[str, int], int]:
    """For novelty: distinct buyers per article, and distinct customers in total."""
    per_article = (
        history.group_by("article_id").agg(pl.col("customer_id").n_unique().alias("n")).collect()
    )
    n_customers = history.select(pl.col("customer_id").n_unique()).collect().item()
    return dict(per_article.iter_rows()), int(n_customers)


def score_list(
    items: Sequence[str],
    relevant: Mapping[str, Collection[str]],
    ks: Sequence[int],
    catalogue: Collection[str],
    buyers: Mapping[str, int],
    n_customers: int,
) -> dict[str, float]:
    """Score one list that every customer gets (see ``shelfsense.eval.metrics.evaluate``)."""
    same_for_everyone = dict.fromkeys(relevant, items)
    return evaluate(
        same_for_everyone,
        relevant,
        ks,
        catalogue=catalogue,
        buyers=buyers,
        n_customers=n_customers,
    )


def pick_window(val_scores: Mapping[int, Mapping[str, float]], metric: str = "map@12") -> int:
    """The window with the best validation score; a tie goes to the shorter window."""
    if not val_scores:
        raise BaselineError("No recent windows to choose from (window_days is empty).")
    return min(val_scores, key=lambda days: (-val_scores[days][metric], days))


# ------------------------------------------------------------------ the whole run


@dataclass
class VariantResult:
    """Scores of one popularity list."""

    name: str
    window_days: int | None
    val: dict[str, float]
    test: dict[str, float] | None = None  # None = not scored on test (not chosen)
    chosen_on_val: bool = False
    val_items: list[str] = field(default_factory=list, repr=False)
    test_items: list[str] = field(default_factory=list, repr=False)


@dataclass
class PopularityReport:
    """Everything a run produced, saved as JSON (aggregate numbers only, no article ids)."""

    val_history_end: str
    test_history_end: str
    val_customers: int
    test_customers: int
    chosen_window_days: int | None
    variants: list[VariantResult]
    seconds: float = 0.0
    peak_memory_mb: float = 0.0

    def to_json(self) -> str:
        data = asdict(self)
        for variant in data["variants"]:
            del variant["val_items"], variant["test_items"]
        return json.dumps(data, indent=2) + "\n"


def read_boundaries(split_dir: Path) -> SplitBoundaries:
    """The split dates saved by ``make split`` in ``split.json``."""
    path = split_dir / "split.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `make data` (or `make split`) first.")
    raw = json.loads(path.read_text(encoding="utf-8"))["boundaries"]

    def day(key: str) -> dt.date:
        return dt.date.fromisoformat(raw[key])

    start = raw["train_start"]
    return SplitBoundaries(
        train_start=None if start is None else dt.date.fromisoformat(start),
        train_end=day("train_end"),
        val_start=day("val_start"),
        val_end=day("val_end"),
        test_start=day("test_start"),
        test_end=day("test_end"),
    )


def _build_and_score(
    history: pl.LazyFrame,
    end: dt.date,
    windows: Sequence[int | None],
    relevant: Mapping[str, Collection[str]],
    config: PopularityConfig,
    catalogue: Collection[str],
) -> dict[int | None, tuple[list[str], dict[str, float]]]:
    buyers, n_customers = buyer_counts(history)
    out: dict[int | None, tuple[list[str], dict[str, float]]] = {}
    for days in windows:
        items = top_items(history, config.n_items, end, days)["article_id"].to_list()
        if len(items) < config.n_items:
            logger.warning(
                "%s: only %d articles sold in the window (wanted %d).",
                variant_name(days),
                len(items),
                config.n_items,
            )
        out[days] = (items, score_list(items, relevant, config.ks, catalogue, buyers, n_customers))
    return out


def run_popularity(
    processed_dir: Path = DEFAULT_OUT_DIR,
    config: PopularityConfig | None = None,
) -> PopularityReport:
    """Build, choose and score the popularity lists. Does not log to MLflow."""
    config = config or PopularityConfig()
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

    # 1. Validation: lists from train only.
    val_relevant = purchases_by_customer(val)
    windows: list[int | None] = [None, *config.window_days]
    on_val = _build_and_score(train, bounds.train_end, windows, val_relevant, config, catalogue)
    for days, (_, scores) in on_val.items():
        logger.info(
            "val  %-14s map@12 %.5f", variant_name(days), scores.get("map@12", float("nan"))
        )

    # 2. Choose the window on val only.
    chosen = (
        pick_window({d: on_val[d][1] for d in config.window_days}, _choice_metric(config))
        if config.window_days
        else None
    )
    logger.info("Chosen on val: %s", variant_name(chosen) if chosen else "no recent window")

    # 3. Test: lists rebuilt from train + val, scored once.
    test_relevant = purchases_by_customer(test)
    test_windows: list[int | None] = [None] if chosen is None else [None, chosen]
    on_test = _build_and_score(
        pl.concat([train, val]), bounds.val_end, test_windows, test_relevant, config, catalogue
    )

    variants = []
    for days in windows:
        val_items, val_scores = on_val[days]
        test_items, test_scores = on_test.get(days, ([], None))
        variants.append(
            VariantResult(
                name=variant_name(days),
                window_days=days,
                val=val_scores,
                test=test_scores,
                chosen_on_val=days is not None and days == chosen,
                val_items=val_items,
                test_items=test_items,
            )
        )
    return PopularityReport(
        val_history_end=bounds.train_end.isoformat(),
        test_history_end=bounds.val_end.isoformat(),
        val_customers=len([c for c, items in val_relevant.items() if items]),
        test_customers=len([c for c, items in test_relevant.items() if items]),
        chosen_window_days=chosen,
        variants=variants,
        seconds=round(time.perf_counter() - start, 1),
        peak_memory_mb=round(peak_memory_mb()),
    )


def _choice_metric(config: PopularityConfig) -> str:
    """MAP@12 if 12 is one of the cut-offs, else MAP at the smallest cut-off."""
    return "map@12" if 12 in config.ks else f"map@{min(config.ks)}"


def log_to_mlflow(
    report: PopularityReport,
    config: PopularityConfig,
    processed_dir: Path,
    config_files: Sequence[Path] = (),
    uri: str | None = None,
) -> list[str]:
    """One MLflow run per list. Returns the run ids."""
    run_ids = []
    for variant in report.variants:
        params = {
            "model": "popularity",
            "variant": variant.name,
            "window_days": variant.window_days or "all",
            "n_items": config.n_items,
            "ks": ",".join(str(k) for k in config.ks),
            "val_history_end": report.val_history_end,
            "test_history_end": report.test_history_end,
        }
        tags = {
            "model": "popularity",
            "chosen_on_val": str(variant.chosen_on_val).lower(),
            "scored_on_test": str(variant.test is not None).lower(),
        }
        with start_run(
            config.experiment,
            run_name=f"popularity-{variant.name}",
            params=params,
            processed_dir=processed_dir,
            config_files=config_files,
            tags=tags,
            uri=uri,
        ) as run:
            run.log_metrics({f"val/{name}": value for name, value in variant.val.items()})
            if variant.test is not None:
                run.log_metrics({f"test/{name}": value for name, value in variant.test.items()})
            # The lists themselves, so a later model can be compared item by item.
            run.log_dict({"val": variant.val_items, "test": variant.test_items}, "top_items.json")
            run_ids.append(run.run_id)
    return run_ids


def write_report(report: PopularityReport, path: Path = DEFAULT_REPORT) -> None:
    """Save the report as JSON (written to a temporary file first, then renamed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(report.to_json(), encoding="utf-8")
    os.replace(tmp, path)


def log_summary(report: PopularityReport) -> None:
    """Print a small results table to the log."""
    logger.info(
        "Scored %d val customers and %d test customers.",
        report.val_customers,
        report.test_customers,
    )
    for v in report.variants:
        test = "not scored" if v.test is None else f"{v.test.get('map@12', float('nan')):.5f}"
        logger.info(
            "%-14s val map@12 %.5f  test map@12 %s%s",
            v.name,
            v.val.get("map@12", float("nan")),
            test,
            "  (chosen on val)" if v.chosen_on_val else "",
        )
    logger.info("Done in %.1f s, peak memory %.0f MB.", report.seconds, report.peak_memory_mb)
