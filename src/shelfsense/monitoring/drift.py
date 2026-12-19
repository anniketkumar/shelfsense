"""The weekly drift report (`make drift-report`): is this week's traffic still like training?

Models learn from the past. When shoppers or the items they see change (a new season, a
marketing campaign, many new visitors), the models slowly get worse without any error
showing up. A drift check compares a recent window with the data the models were trained
on, and says how different they are. It does not retrain anything (that is a person's
choice, or the retrain job later); it tells on-call **when** to look.

Two comparisons, each one an Evidently "data drift" report:

``requests``
    Who asks for recommendations: one row per request (per shopping visit in the
    training data). Columns: ``customer_type`` (``returning`` = bought before,
    ``new`` = known customer, first visit, ``anonymous`` = no customer id), and the
    customer's ``age_bucket``, ``n_purchase_days``, ``avg_price`` and ``online_share``
    from the served feature snapshot.
``items``
    The item mix: one row per shown item (per bought item in the training data).
    Columns: ``product_group_name``, ``colour_group_name`` and ``median_price``.

The **reference** is the last ``reference_weeks`` of the training split (the newest
data the served models saw). The **current** window is either the last ``window_days``
of the API's impression log (``make export-logs`` first), or a whole later split
(``--current-split test``: the H&M test week), which checks the job on real data before
there is real traffic.

For each column Evidently picks a test that fits its size and type (its defaults):
with more than 1,000 reference rows, Wasserstein distance (numbers) or Jensen-Shannon
distance (categories), "drifted" at 0.1 or more; with fewer, the K-S or chi-square test,
"drifted" when the p-value is below 0.05. A column with no values on one side (prices when
every visitor was anonymous) is skipped. The **drift share** of a comparison is the share
of its compared columns that drifted; at ``drift_share`` (0.5) or more the whole comparison counts
as drifted.

Output, one folder per window (named by its last day)::

    <out_dir>/<YYYY-MM-DD>/
        requests.html    Evidently's interactive report (open it in a browser)
        items.html
        drift.json       the numbers below, for scripts and the next job

The summary numbers also go to Prometheus through its Pushgateway (``--pushgateway``),
because a job that runs once a week is not around when Prometheus comes to read::

    shelfsense_drift_share{dataset}                  share of columns that drifted (0..1)
    shelfsense_drift_detected{dataset}               1 if drift_share >= the threshold
    shelfsense_drift_column_score{dataset,column,method}   each column's test result
    shelfsense_drift_column_drifted{dataset,column}  1 if that column drifted
    shelfsense_drift_rows{dataset,side}              rows compared (reference, current)
    shelfsense_drift_window_end_timestamp_seconds    end of the current window
    shelfsense_drift_last_run_timestamp_seconds      when the job ran
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import time
import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Final, Literal

import polars as pl
import yaml

from shelfsense.data.split import read_boundaries
from shelfsense.monitoring import DEFAULT_CONFIG, DriftError

logger = logging.getLogger(__name__)

DEFAULT_OUT_DIR: Final = Path("data/reports/drift")
DEFAULT_LOGS_DIR: Final = Path("data/logs/export")
SUMMARY_FILE: Final = "drift.json"

ColumnKind = Literal["num", "cat"]

#: The compared columns of each dataset and their kind (number or category).
COLUMNS: Final[dict[str, dict[str, ColumnKind]]] = {
    "requests": {
        "customer_type": "cat",
        "age_bucket": "cat",
        "n_purchase_days": "num",
        "avg_price": "num",
        "online_share": "num",
    },
    "items": {
        "product_group_name": "cat",
        "colour_group_name": "cat",
        "median_price": "num",
    },
}

#: Below this many current rows the report still runs, but with a warning: a few dozen
#: requests can look "drifted" by chance. (guess)
FEW_ROWS: Final = 100


# ------------------------------------------------------------------ settings


@dataclass(frozen=True)
class DriftConfig:
    """The ``drift:`` section of ``configs/drift.yaml``."""

    window_days: int = 7
    reference_weeks: int = 4
    features_snapshot: str = "test"
    max_rows: int = 200_000
    seed: int = 0
    drift_share: float = 0.5
    pushgateway_job: str = "shelfsense-drift"

    def __post_init__(self) -> None:
        if self.window_days < 1:
            raise DriftError("drift.window_days must be at least 1")
        if self.reference_weeks < 1:
            raise DriftError("drift.reference_weeks must be at least 1")
        if self.max_rows < 1:
            raise DriftError("drift.max_rows must be at least 1")
        if not 0 < self.drift_share <= 1:
            raise DriftError("drift.drift_share must be above 0 and at most 1")
        if self.features_snapshot not in {"train", "val", "test"}:
            raise DriftError("drift.features_snapshot must be train, val or test")

    @classmethod
    def from_mapping(cls, section: Mapping[str, Any]) -> DriftConfig:
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(section) - known)
        if unknown:
            raise DriftError(f"Unknown drift setting(s): {', '.join(unknown)}")
        return cls(**dict(section))


def load_config(path: Path = DEFAULT_CONFIG) -> DriftConfig:
    """Read the ``drift:`` section of a YAML config file."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run from the repository root.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = document.get("drift")
    if not isinstance(section, dict):
        raise DriftError(f"{path} has no 'drift:' section")
    return DriftConfig.from_mapping(section)


# ------------------------------------------------------------------ input rows


@dataclass(frozen=True)
class Rows:
    """The raw rows of one side, before the feature columns are added.

    ``visits``: one row per request (``customer_id``, may be null; ``returning``: did this
    customer buy before, null = look it up in the snapshot). ``items``: one row per shown
    or bought item (``product_id``).
    """

    visits: pl.DataFrame
    items: pl.DataFrame
    start: dt.date
    end: dt.date
    source: str


def reference_rows(processed_dir: Path, config: DriftConfig) -> Rows:
    """The last ``reference_weeks`` of the training split.

    A visit is one customer on one day. ``returning`` = the customer bought something on
    an earlier day of the training data.
    """
    split_dir = processed_dir / "split"
    train_end = read_boundaries(split_dir).train_end
    start = train_end - dt.timedelta(days=7 * config.reference_weeks - 1)
    train = pl.scan_parquet(split_dir / "train.parquet")
    first_day = train.group_by("customer_id").agg(first_day=pl.col("t_dat").min())
    window = train.filter(pl.col("t_dat").is_between(start, train_end))
    visits = (
        window.select("customer_id", "t_dat")
        .unique()
        .join(first_day, on="customer_id", how="left")
        .select("customer_id", returning=pl.col("first_day") < pl.col("t_dat"))
        .collect()
    )
    items = window.select(product_id=pl.col("article_id")).collect()
    if visits.is_empty():
        raise DriftError(f"No training transactions between {start} and {train_end}")
    return Rows(visits, items, start, train_end, "train")


def current_rows_from_logs(logs_dir: Path, config: DriftConfig, until: dt.date | None) -> Rows:
    """The last ``window_days`` of the API's impression log (``make export-logs``).

    ``until`` = the last day of the window (UTC); default: the newest day in the log.
    """
    from shelfsense.db.export import read_export

    impressions = read_export(logs_dir, "impressions")
    if impressions.is_empty():
        raise DriftError(f"The impression log in {logs_dir} is empty")
    day = pl.col("ts").dt.date()
    end = until or impressions.select(day.max()).item()
    start = end - dt.timedelta(days=config.window_days - 1)
    window = impressions.filter(day.is_between(start, end))
    if window.is_empty():
        raise DriftError(f"No impressions between {start} and {end} in {logs_dir}")
    visits = (
        window.group_by("request_id")
        .agg(pl.col("customer_id").first())
        .select("customer_id", returning=pl.lit(None, dtype=pl.Boolean))
    )
    items = window.select("product_id")
    return Rows(visits, items, start, end, "logs")


def current_rows_from_split(processed_dir: Path, name: str) -> Rows:
    """A whole later split (``val`` or ``test``) as the current window.

    Uses real H&M weeks to try the report before there is real traffic. ``returning`` is
    looked up in the feature snapshot (``has_history``), like for the impression log.
    """
    split_dir = processed_dir / "split"
    start, end = read_boundaries(split_dir).window(name)
    frame = pl.read_parquet(split_dir / f"{name}.parquet")
    if frame.is_empty():
        raise DriftError(f"{split_dir / name}.parquet is empty")
    visits = (
        frame.select("customer_id", "t_dat")
        .unique()
        .select("customer_id", returning=pl.lit(None, dtype=pl.Boolean))
    )
    items = frame.select(product_id=pl.col("article_id"))
    assert start is not None  # val and test always have a first day
    return Rows(visits, items, start, end, f"split:{name}")


# ------------------------------------------------------------------ feature columns


def request_table(visits: pl.DataFrame, users: pl.DataFrame) -> pl.DataFrame:
    """One row per visit with the ``requests`` columns (see :data:`COLUMNS`)."""
    joined = visits.join(
        users.select(
            "customer_id",
            pl.col("age_bucket").cast(pl.String),
            "has_history",
            pl.col("n_purchase_days").cast(pl.Float64),
            pl.col("avg_price").cast(pl.Float64),
            pl.col("online_share").cast(pl.Float64),
        ),
        on="customer_id",
        how="left",
    )
    known = pl.col("has_history").is_not_null()
    returning = pl.coalesce("returning", "has_history")
    customer_type = (
        pl.when(~known)
        .then(pl.lit("anonymous"))
        .when(returning)
        .then(pl.lit("returning"))
        .otherwise(pl.lit("new"))
    )
    # Numbers only mean something for customers who bought before; a new or anonymous
    # visitor gets nulls (Evidently compares the non-null values).
    has_numbers = known & returning
    return joined.select(
        customer_type=customer_type,
        age_bucket=pl.col("age_bucket").fill_null("unknown"),
        **{
            name: pl.when(has_numbers).then(pl.col(name))
            for name in ("n_purchase_days", "avg_price", "online_share")
        },
    )


def item_table(items: pl.DataFrame, item_features: pl.DataFrame) -> pl.DataFrame:
    """One row per shown or bought item with the ``items`` columns."""
    lookup = item_features.select(
        product_id=pl.col("article_id"),
        product_group_name=pl.col("product_group_name").cast(pl.String),
        colour_group_name=pl.col("colour_group_name").cast(pl.String),
        median_price=pl.col("median_price").cast(pl.Float64),
    )
    return items.join(lookup, on="product_id", how="left").select(
        pl.col("product_group_name").fill_null("unknown"),
        pl.col("colour_group_name").fill_null("unknown"),
        "median_price",
    )


def _sample(frame: pl.DataFrame, max_rows: int, seed: int) -> pl.DataFrame:
    return frame if frame.height <= max_rows else frame.sample(max_rows, seed=seed)


# ------------------------------------------------------------------ comparing


@dataclass(frozen=True)
class ColumnDrift:
    column: str
    kind: ColumnKind
    method: str
    threshold: float
    score: float | None
    drifted: bool


@dataclass(frozen=True)
class DatasetDrift:
    name: str
    reference_rows: int
    current_rows: int
    drift_share: float
    drifted_columns: int
    dataset_drift: bool
    columns: list[ColumnDrift]
    report: str


#: The ``method`` of a column that had no values on one side.
SKIPPED: Final = "skipped (no values)"


def _is_p_value(method: str) -> bool:
    # Evidently's statistical tests report a p-value ("K-S p_value"): small = drifted.
    # Its distances ("Wasserstein distance (normed)") are the other way round.
    return "p_value" in method


def compare(
    name: str,
    reference: pl.DataFrame,
    current: pl.DataFrame,
    *,
    drift_share: float,
    html_path: Path,
) -> DatasetDrift:
    """Run Evidently's data drift report on one dataset and save its HTML."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    # A column with no values on one side can't be compared (e.g. prices when every
    # visitor this week was anonymous). It is listed as skipped, not as drifted.
    kinds = {
        column: kind
        for column, kind in COLUMNS[name].items()
        if reference[column].null_count() < reference.height
        and current[column].null_count() < current.height
    }
    skipped = [c for c in COLUMNS[name] if c not in kinds]
    definition = DataDefinition(
        numerical_columns=[c for c, k in kinds.items() if k == "num"],
        categorical_columns=[c for c, k in kinds.items() if k == "cat"],
    )

    def dataset(frame: pl.DataFrame) -> Any:
        return Dataset.from_pandas(
            frame.select(list(kinds)).to_pandas(), data_definition=definition
        )

    report = Report([DataDriftPreset(drift_share=drift_share)])
    with warnings.catch_warnings():
        # scipy warns about categories that only one side has; the tests handle them.
        warnings.simplefilter("ignore", RuntimeWarning)
        result = report.run(dataset(current), dataset(reference))
    html_path.parent.mkdir(parents=True, exist_ok=True)
    result.save_html(str(html_path))

    share = 0.0
    columns: dict[str, ColumnDrift] = {
        c: ColumnDrift(c, COLUMNS[name][c], SKIPPED, 0.0, None, False) for c in skipped
    }
    for metric in result.dict()["metrics"]:
        config = metric["config"]
        kind = config["type"].rsplit(":", 1)[-1]
        if kind == "DriftedColumnsCount":
            share = float(metric["value"]["share"])
        elif kind == "ValueDrift":
            column, method = config["column"], str(config["method"])
            threshold = float(config["threshold"])
            raw = metric["value"]
            score = None if raw is None else float(raw)
            drifted = score is not None and (
                score < threshold if _is_p_value(method) else score >= threshold
            )
            columns[column] = ColumnDrift(column, kinds[column], method, threshold, score, drifted)
    ordered = [columns[c] for c in COLUMNS[name] if c in columns]
    return DatasetDrift(
        name=name,
        reference_rows=reference.height,
        current_rows=current.height,
        drift_share=share,
        drifted_columns=sum(c.drifted for c in ordered),
        dataset_drift=share >= drift_share,
        columns=ordered,
        report=html_path.name,
    )


# ------------------------------------------------------------------ the job


@dataclass(frozen=True)
class DriftSummary:
    window_start: dt.date
    window_end: dt.date
    source: str
    reference_start: dt.date
    reference_end: dt.date
    datasets: list[DatasetDrift]
    config: DriftConfig
    created_at: str

    def to_json(self) -> dict[str, Any]:
        return {
            "created_at": self.created_at,
            "current": {
                "source": self.source,
                "start": self.window_start.isoformat(),
                "end": self.window_end.isoformat(),
            },
            "reference": {
                "source": "train",
                "start": self.reference_start.isoformat(),
                "end": self.reference_end.isoformat(),
            },
            "datasets": {d.name: _dataset_json(d) for d in self.datasets},
            "config": asdict(self.config),
        }


def _dataset_json(dataset: DatasetDrift) -> dict[str, Any]:
    data = asdict(dataset)
    data.pop("name")
    return data


def drift_report(
    processed_dir: Path,
    out_dir: Path,
    config: DriftConfig,
    *,
    logs_dir: Path = DEFAULT_LOGS_DIR,
    current_split: str | None = None,
    until: dt.date | None = None,
) -> tuple[DriftSummary, Path]:
    """Compare the current window with training; write both HTML reports and drift.json.

    Returns the summary and the folder it was written to.
    """
    snapshot_dir = processed_dir / "features" / config.features_snapshot
    users_path = snapshot_dir / "user_features.parquet"
    items_path = snapshot_dir / "item_features.parquet"
    for path in (users_path, items_path):
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Run `make features` first.")

    reference = reference_rows(processed_dir, config)
    if current_split is not None:
        current = current_rows_from_split(processed_dir, current_split)
    else:
        current = current_rows_from_logs(logs_dir, config, until)
    logger.info(
        "Drift: current %s %s..%s vs reference train %s..%s",
        current.source,
        current.start,
        current.end,
        reference.start,
        reference.end,
    )

    users = pl.read_parquet(users_path)
    item_features = pl.read_parquet(items_path)
    folder = out_dir / current.end.isoformat()
    tables = {
        "requests": (
            request_table(reference.visits, users),
            request_table(current.visits, users),
        ),
        "items": (
            item_table(reference.items, item_features),
            item_table(current.items, item_features),
        ),
    }
    results = []
    for name, (ref, cur) in tables.items():
        if cur.height < FEW_ROWS:
            logger.warning("Only %d current %s: drift results are noisy", cur.height, name)
        ref = _sample(ref, config.max_rows, config.seed)
        cur = _sample(cur, config.max_rows, config.seed)
        result = compare(
            name, ref, cur, drift_share=config.drift_share, html_path=folder / f"{name}.html"
        )
        skipped = sum(c.method == SKIPPED for c in result.columns)
        logger.info(
            "Drift %s: %d of %d compared columns drifted (share %.2f)%s%s",
            name,
            result.drifted_columns,
            len(result.columns) - skipped,
            result.drift_share,
            f", {skipped} skipped (no values)" if skipped else "",
            " -> DRIFT" if result.dataset_drift else "",
        )
        results.append(result)

    summary = DriftSummary(
        window_start=current.start,
        window_end=current.end,
        source=current.source,
        reference_start=reference.start,
        reference_end=reference.end,
        datasets=results,
        config=config,
        created_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    )
    (folder / SUMMARY_FILE).write_text(
        json.dumps(summary.to_json(), indent=2) + "\n", encoding="utf-8"
    )
    logger.info("Drift report written to %s", folder)
    return summary, folder


# ------------------------------------------------------------------ Prometheus


def drift_registry(summary: DriftSummary, *, now: float | None = None) -> Any:
    """The summary as Prometheus gauges (in their own registry, ready to push)."""
    from prometheus_client import CollectorRegistry, Gauge

    registry = CollectorRegistry()

    def gauge(name: str, doc: str, labels: tuple[str, ...] = ()) -> Gauge:
        return Gauge(f"shelfsense_drift_{name}", doc, labels, registry=registry)

    share = gauge("share", "Share of columns that drifted (0..1)", ("dataset",))
    detected = gauge("detected", "1 if the drift share reached the threshold", ("dataset",))
    score = gauge(
        "column_score", "Each column's drift test result", ("dataset", "column", "method")
    )
    drifted = gauge("column_drifted", "1 if this column drifted", ("dataset", "column"))
    rows = gauge("rows", "Rows compared", ("dataset", "side"))
    for d in summary.datasets:
        share.labels(d.name).set(d.drift_share)
        detected.labels(d.name).set(int(d.dataset_drift))
        rows.labels(d.name, "reference").set(d.reference_rows)
        rows.labels(d.name, "current").set(d.current_rows)
        for c in d.columns:
            drifted.labels(d.name, c.column).set(int(c.drifted))
            if c.score is not None:
                score.labels(d.name, c.column, c.method).set(c.score)
    window_end = dt.datetime.combine(
        summary.window_end + dt.timedelta(days=1), dt.time(), tzinfo=dt.UTC
    )
    gauge("window_end_timestamp_seconds", "End of the current window (Unix time)").set(
        window_end.timestamp()
    )
    gauge("last_run_timestamp_seconds", "When the drift job ran (Unix time)").set(
        time.time() if now is None else now
    )
    return registry


def push_metrics(summary: DriftSummary, url: str, job: str) -> None:
    """Send the summary to a Prometheus Pushgateway, replacing the job's last push."""
    from prometheus_client import push_to_gateway

    push_to_gateway(url, job=job, registry=drift_registry(summary))
    logger.info("Drift metrics pushed to %s (job %s)", url, job)
