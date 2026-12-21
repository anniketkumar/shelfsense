"""Score the served models separately for new and returning customers.

Every number in ``docs/eval_report.md`` mixes two very different groups of test-week
buyers:

* **returning** customers bought something before the test week, so the models have
  their history to work with;
* **new** customers bought nothing before (``has_history`` is false in the test
  feature snapshot), so every list they get rests on article features and popularity.

This command scores the same lists on the same test week, but once per group, so the
model card (``docs/model_card.md``) can say who the models serve well. It trains
nothing and changes no model. What one run does::

    load        ranker@<alias> (default: production) and the ranker data's test groups
    build       three lists per test buyer: popularity-recent-14d, the retriever's own
                order, and the ranker's top 12
    split       the buyers into returning / new with the test snapshot's has_history
    score       each list on each group (shelfsense.eval.metrics.evaluate)
    spread      MAP@12 and Recall@12 resampled over customers (bootstrap, 200 times)
    log         one MLflow run in the "model-card" experiment + a JSON report

The scores have no randomness (one registered model, fixed data), so instead of seeds
the spread comes from drawing each group's customers again with replacement: ``±`` is
the standard deviation over those draws, and ``low``/``high`` the 95 % interval.

Run it with ``make segment-eval`` or ``shelfsense segment-eval``.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
import polars as pl

from shelfsense.baselines import DEFAULT_REPORT_DIR
from shelfsense.baselines.popularity import top_items, variant_name
from shelfsense.data.ingest import peak_memory_mb
from shelfsense.data.split import SPLIT_FOLDER
from shelfsense.eval.metrics import average_precision_at_k, evaluate, recall_at_k
from shelfsense.ranking import RankingError

logger = logging.getLogger(__name__)

DEFAULT_REPORT: Final = DEFAULT_REPORT_DIR / "segments.json"
EXPERIMENT: Final = "model-card"
RETURNING: Final = "returning"
NEW: Final = "new"
SEGMENTS: Final = (RETURNING, NEW)
RANKER: Final = "ranker"
CUSTOMER_ID: Final = "customer_id"


class SegmentError(RankingError):
    """The data or the models don't fit together (a clear message for the user)."""


# ------------------------------------------------------------------ pure helpers


def customer_segments(users: pl.DataFrame) -> dict[str, str]:
    """Customer id -> ``returning`` (has history before the week) or ``new``."""
    missing = {CUSTOMER_ID, "has_history"} - set(users.columns)
    if missing:
        raise SegmentError(f"user features are missing column(s) {sorted(missing)}")
    return {
        customer: RETURNING if has_history else NEW
        for customer, has_history in users.select(CUSTOMER_ID, "has_history").iter_rows()
    }


def split_relevant(
    relevant: Mapping[str, Collection[str]], segments: Mapping[str, str]
) -> dict[str, dict[str, Collection[str]]]:
    """The week's purchases, one dict per segment. Every buyer must have a segment."""
    unknown = [customer for customer in relevant if customer not in segments]
    if unknown:
        raise SegmentError(
            f"{len(unknown)} test buyer(s) have no row in the test user features, e.g. "
            f"{unknown[0]}. Run `make features` again."
        )
    parts: dict[str, dict[str, Collection[str]]] = {name: {} for name in SEGMENTS}
    for customer, items in relevant.items():
        parts[segments[customer]][customer] = items
    return parts


def per_customer(
    recommendations: Mapping[str, Sequence[str]],
    relevant: Mapping[str, Collection[str]],
    k: int,
) -> dict[str, np.ndarray[Any, np.dtype[np.float64]]]:
    """AP@k and Recall@k of each scored customer (same customers as ``evaluate``)."""
    scored = [customer for customer, items in relevant.items() if items]
    ap = [average_precision_at_k(recommendations.get(c, ()), relevant[c], k) for c in scored]
    recall = [recall_at_k(recommendations.get(c, ()), relevant[c], k) for c in scored]
    return {
        f"map@{k}": np.asarray(ap, dtype=np.float64),
        f"recall@{k}": np.asarray(recall, dtype=np.float64),
    }


def bootstrap_mean(
    values: np.ndarray[Any, np.dtype[np.float64]], times: int, seed: int
) -> dict[str, float]:
    """The mean, plus its standard deviation and 95 % interval over ``times`` resamples."""
    n = len(values)
    mean = float(values.mean()) if n else 0.0
    if n < 2 or times < 2:
        return {"value": mean, "std": 0.0, "low": mean, "high": mean}
    rng = np.random.default_rng(seed)
    means = np.array([values[rng.integers(0, n, n)].mean() for _ in range(times)])
    return {
        "value": mean,
        "std": float(means.std(ddof=1)),
        "low": float(np.quantile(means, 0.025)),
        "high": float(np.quantile(means, 0.975)),
    }


# ------------------------------------------------------------------ the run


@dataclass
class SegmentReport:
    """Everything one run measured; saved as JSON and logged to MLflow."""

    ranker: dict[str, str]
    popularity_window_days: int
    k: int
    bootstrap_times: int
    seed: int
    customers: dict[str, int] = field(default_factory=dict)
    # model -> segment -> metric -> value (``evaluate``'s flat dict)
    scores: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)
    # model -> segment -> metric -> {value, std, low, high}
    spread: dict[str, dict[str, dict[str, dict[str, float]]]] = field(default_factory=dict)
    seconds: float = 0.0
    peak_memory_mb: float = 0.0
    mlflow_run_id: str = ""


def popularity_list(processed_dir: Path, end: Any, window_days: int, k: int) -> list[str]:
    """The ``window_days`` best sellers up to ``end`` (train + val), like the baseline."""
    split_dir = processed_dir / SPLIT_FOLDER
    history = pl.concat([pl.scan_parquet(split_dir / f"{s}.parquet") for s in ("train", "val")])
    return top_items(history, k, end, window_days)["article_id"].to_list()


def check_retriever(ranker: Mapping[str, str], dataset_summary: Mapping[str, Any]) -> None:
    """The ranker must be scored on candidates from the retriever it was trained on."""
    wanted = ranker.get("retriever_version", "")
    built = str((dataset_summary.get("retriever") or {}).get("version", ""))
    if wanted and built and wanted != built:
        raise SegmentError(
            f"{ranker.get('model_name', 'ranker')} version {ranker.get('version')} was trained "
            f"on retriever version {wanted}, but the ranker data was built from version "
            f"{built}. Run `make ranker-dataset` with that retriever first."
        )


def run_segments(
    processed_dir: Path,
    scorer: Any,
    spec: Any,
    ranker: Mapping[str, str],
    *,
    window_days: int = 14,
    k: int = 12,
    bootstrap_times: int = 200,
    seed: int = 0,
) -> SegmentReport:
    """Build the three lists for every test buyer and score them per segment."""
    # Imported here: the ranking package pulls in LightGBM.
    from shelfsense.ranking.dataset import read_snapshot
    from shelfsense.ranking.train import (
        RETRIEVER_ORDER,
        eval_week,
        read_dataset_summary,
        rerank_split,
    )

    start = time.perf_counter()
    check_retriever(ranker, read_dataset_summary(processed_dir))
    tables = read_snapshot(processed_dir, "test")
    segments = customer_segments(tables.users)
    week = eval_week(processed_dir, "test")
    parts = split_relevant(week.relevant, segments)

    popular = popularity_list(processed_dir, tables.snapshot.as_of, window_days, k)
    reranked = rerank_split(processed_dir, "test", spec, {RANKER: scorer}, k)
    lists: dict[str, Mapping[str, Sequence[str]]] = {
        f"popularity-{variant_name(window_days)}": dict.fromkeys(week.relevant, popular),
        RETRIEVER_ORDER: reranked[RETRIEVER_ORDER],
        RANKER: reranked[RANKER],
    }

    report = SegmentReport(
        ranker=dict(ranker),
        popularity_window_days=window_days,
        k=k,
        bootstrap_times=bootstrap_times,
        seed=seed,
        customers={name: len(part) for name, part in parts.items()},
    )
    for model, recs in lists.items():
        report.scores[model] = {}
        report.spread[model] = {}
        for name in (*SEGMENTS, "all"):
            relevant = week.relevant if name == "all" else parts[name]
            report.scores[model][name] = evaluate(
                recs,
                relevant,
                (k,),
                catalogue=week.catalogue,
                buyers=week.buyers,
                n_customers=week.n_customers,
            )
            report.spread[model][name] = {
                metric: bootstrap_mean(values, bootstrap_times, seed)
                for metric, values in per_customer(recs, relevant, k).items()
            }
    report.seconds = time.perf_counter() - start
    report.peak_memory_mb = peak_memory_mb()
    return report


# ------------------------------------------------------------------ output


def log_to_mlflow(
    report: SegmentReport, processed_dir: Path, config_files: Sequence[Path] = ()
) -> str:
    """One run in the ``model-card`` experiment; metrics named ``test/<segment>/<model>/...``."""
    from shelfsense.tracking import metric_name, start_run

    params = {
        "split": "test",
        "k": report.k,
        "popularity_window_days": report.popularity_window_days,
        "bootstrap_times": report.bootstrap_times,
        "seed": report.seed,
    }
    tags = {
        "model": "segment-eval",
        "ranker_version": report.ranker.get("version", ""),
        "ranker_alias": report.ranker.get("alias", ""),
        "retriever_version": report.ranker.get("retriever_version", ""),
    }
    with start_run(
        EXPERIMENT,
        run_name="segments-test",
        params=params,
        processed_dir=processed_dir,
        config_files=config_files,
        tags=tags,
    ) as run:
        metrics: dict[str, float] = {
            f"customers/{name}": float(count) for name, count in report.customers.items()
        }
        for model, by_segment in report.scores.items():
            for name, values in by_segment.items():
                for metric, value in values.items():
                    metrics[metric_name(f"test/{name}/{model}/{metric}")] = float(value)
        for model, spread_by_segment in report.spread.items():
            for name, by_metric in spread_by_segment.items():
                for metric, spread in by_metric.items():
                    base = metric_name(f"test/{name}/{model}/{metric}")
                    metrics[f"{base}_std"] = spread["std"]
                    metrics[f"{base}_low"] = spread["low"]
                    metrics[f"{base}_high"] = spread["high"]
        run.log_metrics(metrics)
        return run.run_id


def write_report(report: SegmentReport, path: Path = DEFAULT_REPORT) -> None:
    """Save the report as JSON (written to a temporary file first, then renamed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def log_summary(report: SegmentReport) -> None:
    """One line per model and segment: MAP@12 and Recall@12 with their spread."""
    k = report.k
    logger.info(
        "Test buyers: %s returning, %s new (%.0f s, peak %.0f MB).",
        f"{report.customers.get(RETURNING, 0):,}",
        f"{report.customers.get(NEW, 0):,}",
        report.seconds,
        report.peak_memory_mb,
    )
    for model, by_segment in report.spread.items():
        for name in (*SEGMENTS, "all"):
            ap, recall = by_segment[name][f"map@{k}"], by_segment[name][f"recall@{k}"]
            logger.info(
                "%-22s %-9s MAP@%d %.5f ± %.5f   Recall@%d %.4f ± %.4f",
                model,
                name,
                k,
                ap["value"],
                ap["std"],
                k,
                recall["value"],
                recall["std"],
            )
