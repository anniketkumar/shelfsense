"""The weekly drift report (src/shelfsense/monitoring/drift.py) on the made-up sample.

The sample's data and feature snapshots are built once (``make data`` + ``make
features``). The "impression log" is written here, so each test knows exactly what the
API served: one week like the training data, or one week that is clearly different.
"""

from __future__ import annotations

import datetime as dt
import json
import threading
import uuid
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import ClassVar

import polars as pl
import pytest
from prometheus_client import generate_latest
from prometheus_client.parser import text_string_to_metric_families
from typer.testing import CliRunner

from shelfsense.cli import app as cli_app
from shelfsense.db.export import COLUMNS as EXPORT_COLUMNS
from shelfsense.monitoring import DriftError, drift

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = REPO_ROOT / "tests" / "fixtures" / "hm_sample"
LOG_END = dt.date(2026, 12, 20)


@pytest.fixture(scope="module")
def processed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The sample's Parquet files, split and feature snapshots."""
    out = tmp_path_factory.mktemp("drift") / "processed"
    config = str(REPO_ROOT / "configs" / "data.yaml")
    runner = CliRunner()
    for step in (["data", "--raw-dir", str(SAMPLE)], ["features"]):
        result = runner.invoke(
            cli_app, [step[0], "--processed-dir", str(out), "--config", config, *step[1:]]
        )
        assert result.exit_code == 0, result.output
    return out


def write_log(
    folder: Path,
    processed: Path,
    *,
    days: int = 10,
    requests_per_day: int = 40,
    like_training: bool = True,
    seed: int = 0,
) -> Path:
    """A fake ``make export-logs`` folder: 12 shown items per request.

    ``like_training``: customers and items drawn the way the training weeks look. Else
    every request is anonymous and every item comes from one product group.
    """
    train = pl.read_parquet(processed / "split" / "train.parquet")
    # Shoppers and items as often as they appear in the last training weeks.
    last_day = train["t_dat"].max()
    assert isinstance(last_day, dt.date)
    recent = train.filter(pl.col("t_dat") > last_day - dt.timedelta(days=28))
    customers = recent.select("customer_id", "t_dat").unique().sort(pl.all())["customer_id"]
    if like_training:
        products = recent["article_id"]
    else:
        items = pl.read_parquet(processed / "features" / "test" / "item_features.parquet")
        group = items["product_group_name"].cast(pl.String).mode().sort()[0]
        products = items.filter(pl.col("product_group_name").cast(pl.String) != group)["article_id"]
    rows: list[dict[str, object]] = []
    n_requests = days * requests_per_day
    picked_customers = customers.sample(n_requests, with_replacement=True, seed=seed)
    picked_products = products.sample(n_requests * 12, with_replacement=True, seed=seed + 1)
    for i in range(n_requests):
        day = LOG_END - dt.timedelta(days=i % days)
        ts = dt.datetime.combine(day, dt.time(12), tzinfo=dt.UTC)
        request_id = str(uuid.UUID(int=i))
        customer = picked_customers[i] if like_training else None
        for rank in range(12):
            rows.append(
                {
                    "id": len(rows) + 1,
                    "request_id": request_id,
                    "ts": ts,
                    "policy_version": "linucb:v1",
                    "customer_id": customer,
                    "session_id": None,
                    "rank": rank + 1,
                    "product_id": picked_products[i * 12 + rank],
                    "score": 0.5,
                    "propensity": 1.0,
                    "is_exploration": False,
                }
            )
    target = folder / "impressions"
    target.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=EXPORT_COLUMNS["impressions"]).write_parquet(
        target / "part-00000.parquet"
    )
    return folder


CONFIG = drift.DriftConfig(reference_weeks=2)


# ------------------------------------------------------------------ settings


def test_the_repository_config_loads() -> None:
    config = drift.load_config(REPO_ROOT / "configs" / "drift.yaml")
    assert config.window_days == 7
    assert config.features_snapshot == "test"
    assert config.pushgateway_job == "shelfsense-drift"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"window_days": 0}, "window_days"),
        ({"drift_share": 0}, "drift_share"),
        ({"features_snapshot": "later"}, "features_snapshot"),
        ({"max_rows": 0}, "max_rows"),
        ({"surprise": 1}, "Unknown"),
    ],
)
def test_bad_settings_are_refused(change: dict[str, object], message: str) -> None:
    with pytest.raises(DriftError, match=message):
        drift.DriftConfig.from_mapping(change)


def test_a_config_without_a_drift_section_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "x.yaml"
    path.write_text("other: {}\n", encoding="utf-8")
    with pytest.raises(DriftError, match="drift:"):
        drift.load_config(path)


# ------------------------------------------------------------------ the columns


def test_request_table_tells_returning_new_and_anonymous_apart() -> None:
    users = pl.DataFrame(
        {
            "customer_id": ["old", "fresh"],
            "age_bucket": ["25-34", "16-24"],
            "has_history": [True, False],
            "n_purchase_days": [3, 0],
            "avg_price": [0.03, None],
            "online_share": [0.5, None],
        }
    )
    visits = pl.DataFrame(
        {"customer_id": ["old", "fresh", None, "nobody"], "returning": [None] * 4},
        schema={"customer_id": pl.String, "returning": pl.Boolean},
    )
    table = drift.request_table(visits, users)
    assert table["customer_type"].to_list() == ["returning", "new", "anonymous", "anonymous"]
    assert table["age_bucket"].to_list() == ["25-34", "16-24", "unknown", "unknown"]
    assert table["n_purchase_days"].to_list() == [3.0, None, None, None]
    # In the training data, "returning" comes from the visit itself, not the snapshot.
    first_visit = visits.head(1).with_columns(returning=pl.lit(False))
    again = drift.request_table(first_visit, users)
    assert again["customer_type"].to_list() == ["new"]
    assert again["avg_price"].to_list() == [None]


def test_item_table_marks_unknown_products() -> None:
    features = pl.DataFrame(
        {
            "article_id": ["a"],
            "product_group_name": ["Shoes"],
            "colour_group_name": ["Black"],
            "median_price": [0.02],
        },
        schema_overrides={"median_price": pl.Float32},
    )
    table = drift.item_table(pl.DataFrame({"product_id": ["a", "gone"]}), features)
    assert table.columns == list(drift.COLUMNS["items"])
    assert table["product_group_name"].to_list() == ["Shoes", "unknown"]
    assert table["median_price"][1] is None


# ------------------------------------------------------------------ comparing


def _frame(values: list[float], groups: list[str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "product_group_name": groups,
            "colour_group_name": ["Black"] * len(groups),
            "median_price": values,
        }
    )


def test_compare_finds_no_drift_in_the_same_data(tmp_path: Path) -> None:
    same = _frame([i / 100 for i in range(200)], ["A", "B"] * 100)
    result = drift.compare("items", same, same, drift_share=0.5, html_path=tmp_path / "x.html")
    assert result.drift_share == 0
    assert not result.dataset_drift
    assert [c.column for c in result.columns] == list(drift.COLUMNS["items"])
    assert (tmp_path / "x.html").stat().st_size > 10_000


def test_compare_flags_moved_columns(tmp_path: Path) -> None:
    reference = _frame([i / 100 for i in range(200)], ["A", "B"] * 100)
    current = _frame([5 + i / 100 for i in range(200)], ["C"] * 200)
    result = drift.compare(
        "items", reference, current, drift_share=0.5, html_path=tmp_path / "x.html"
    )
    drifted = {c.column for c in result.columns if c.drifted}
    assert drifted == {"product_group_name", "median_price"}
    # Our per-column reading agrees with Evidently's own count.
    assert result.drifted_columns == round(result.drift_share * len(result.columns))
    assert result.dataset_drift
    # 200 rows: Evidently uses p-value tests (drifted when below 0.05).
    price = next(c for c in result.columns if c.column == "median_price")
    assert "p_value" in price.method
    assert price.threshold == 0.05


# ------------------------------------------------------------------ the whole job


def test_report_from_the_impression_log(processed: Path, tmp_path: Path) -> None:
    logs = write_log(tmp_path / "logs", processed)
    summary, folder = drift.drift_report(processed, tmp_path / "out", CONFIG, logs_dir=logs)
    assert folder == tmp_path / "out" / LOG_END.isoformat()
    assert {p.name for p in folder.iterdir()} == {"requests.html", "items.html", "drift.json"}
    # The window is the last 7 days of a 10-day log.
    assert (summary.window_start, summary.window_end) == (
        LOG_END - dt.timedelta(days=6),
        LOG_END,
    )
    requests, items = summary.datasets
    assert requests.current_rows == 7 * 40
    assert items.current_rows == 7 * 40 * 12
    saved = json.loads((folder / "drift.json").read_text(encoding="utf-8"))
    assert saved["current"] == {"source": "logs", "start": "2026-12-14", "end": "2026-12-20"}
    assert saved["datasets"]["items"]["report"] == "items.html"
    assert set(saved["datasets"]["requests"]["columns"][0]) == {
        "column", "kind", "method", "threshold", "score", "drifted",
    }  # fmt: skip


def test_a_week_unlike_training_is_flagged(processed: Path, tmp_path: Path) -> None:
    logs = write_log(tmp_path / "logs", processed, like_training=False)
    summary, _ = drift.drift_report(processed, tmp_path / "out", CONFIG, logs_dir=logs)
    by_name = {d.name: d for d in summary.datasets}
    requests = {c.column: c for c in by_name["requests"].columns}
    assert requests["customer_type"].drifted  # everyone anonymous
    # ...so there are no prices to compare: skipped, not drifted, and no crash.
    assert requests["avg_price"].method == drift.SKIPPED
    assert requests["avg_price"].score is None
    assert not requests["avg_price"].drifted
    items = {c.column: c for c in by_name["items"].columns}
    assert items["product_group_name"].drifted  # the biggest group vanished


def test_until_picks_an_older_window(processed: Path, tmp_path: Path) -> None:
    logs = write_log(tmp_path / "logs", processed)
    until = LOG_END - dt.timedelta(days=3)
    summary, folder = drift.drift_report(
        processed, tmp_path / "out", CONFIG, logs_dir=logs, until=until
    )
    assert summary.window_end == until
    assert summary.datasets[0].current_rows == 7 * 40
    assert folder.name == until.isoformat()


def test_report_on_a_later_split(processed: Path, tmp_path: Path) -> None:
    summary, folder = drift.drift_report(processed, tmp_path / "out", CONFIG, current_split="test")
    assert summary.source == "split:test"
    test = pl.read_parquet(processed / "split" / "test.parquet")
    assert summary.datasets[1].current_rows == test.height
    assert summary.window_end == test["t_dat"].max()
    assert (folder / "items.html").is_file()


def test_reference_is_the_last_training_weeks(processed: Path) -> None:
    rows = drift.reference_rows(processed, CONFIG)
    train = pl.read_parquet(processed / "split" / "train.parquet")
    assert rows.end == train["t_dat"].max()
    assert rows.start == rows.end - dt.timedelta(days=13)
    window = train.filter(pl.col("t_dat") >= rows.start)
    assert rows.items.height == window.height
    assert rows.visits.height == window.select("customer_id", "t_dat").unique().height


def test_max_rows_samples_both_sides(processed: Path, tmp_path: Path) -> None:
    logs = write_log(tmp_path / "logs", processed)
    small = drift.DriftConfig(reference_weeks=2, max_rows=50)
    summary, _ = drift.drift_report(processed, tmp_path / "out", small, logs_dir=logs)
    for dataset in summary.datasets:
        assert dataset.reference_rows <= 50
        assert dataset.current_rows <= 50


def test_an_empty_window_is_an_error(processed: Path, tmp_path: Path) -> None:
    logs = write_log(tmp_path / "logs", processed)
    with pytest.raises(DriftError, match="No impressions"):
        drift.drift_report(
            processed, tmp_path / "out", CONFIG, logs_dir=logs, until=dt.date(2020, 1, 1)
        )


def test_missing_inputs_say_what_to_run(processed: Path, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make export-logs"):
        drift.drift_report(processed, tmp_path / "out", CONFIG, logs_dir=tmp_path / "none")
    with pytest.raises(FileNotFoundError, match="make features"):
        drift.drift_report(tmp_path, tmp_path / "out", CONFIG, current_split="test")


# ------------------------------------------------------------------ Prometheus


def fake_summary() -> drift.DriftSummary:
    """A summary with every metric filled in (also used by the Grafana dashboard test)."""
    column = drift.ColumnDrift("customer_type", "cat", "Jensen-Shannon distance", 0.1, 0.3, True)
    dataset = drift.DatasetDrift("requests", 1000, 200, 1.0, 1, True, [column], "requests.html")
    day = dt.date(2026, 12, 20)
    return drift.DriftSummary(
        day - dt.timedelta(days=6), day, "logs", dt.date(2020, 8, 12), dt.date(2020, 9, 8),
        [dataset], drift.DriftConfig(), "2026-12-21T00:00:00+00:00",
    )  # fmt: skip


def _samples(text: str) -> dict[tuple[str, tuple[tuple[str, str], ...]], float]:
    return {
        (s.name, tuple(sorted(s.labels.items()))): s.value
        for family in text_string_to_metric_families(text)
        for s in family.samples
    }


def test_drift_registry_holds_the_summary() -> None:
    samples = _samples(generate_latest(drift.drift_registry(fake_summary(), now=123.0)).decode())
    assert samples[("shelfsense_drift_share", (("dataset", "requests"),))] == 1.0
    assert samples[("shelfsense_drift_detected", (("dataset", "requests"),))] == 1.0
    key = (("column", "customer_type"), ("dataset", "requests"))
    assert samples[("shelfsense_drift_column_drifted", key)] == 1.0
    method = (*key[:1], ("dataset", "requests"), ("method", "Jensen-Shannon distance"))
    assert samples[("shelfsense_drift_column_score", method)] == 0.3
    assert samples[("shelfsense_drift_rows", (("dataset", "requests"), ("side", "current")))] == 200
    assert samples[("shelfsense_drift_last_run_timestamp_seconds", ())] == 123.0
    end = dt.datetime(2026, 12, 21, tzinfo=dt.UTC).timestamp()
    assert samples[("shelfsense_drift_window_end_timestamp_seconds", ())] == end


class _Gateway(BaseHTTPRequestHandler):
    received: ClassVar[list[tuple[str, str, str]]] = []

    def do_PUT(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"])).decode()
        self.received.append(("PUT", self.path, body))
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def gateway() -> Iterator[tuple[str, list[tuple[str, str, str]]]]:
    """A stand-in Pushgateway that remembers what it was sent."""
    _Gateway.received = []
    server = HTTPServer(("127.0.0.1", 0), _Gateway)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", _Gateway.received
    server.shutdown()
    server.server_close()


def test_push_replaces_the_jobs_metrics(gateway: tuple[str, list[tuple[str, str, str]]]) -> None:
    url, received = gateway
    drift.push_metrics(fake_summary(), url, "shelfsense-drift")
    ((method, path, body),) = received
    # PUT = replace everything the job pushed last time (a column that is gone disappears).
    assert method == "PUT"
    assert path == "/metrics/job/shelfsense-drift"
    assert 'shelfsense_drift_share{dataset="requests"} 1.0' in body


def test_cli_writes_the_report_and_pushes(
    processed: Path, tmp_path: Path, gateway: tuple[str, list[tuple[str, str, str]]]
) -> None:
    url, received = gateway
    logs = write_log(tmp_path / "logs", processed)
    config = tmp_path / "drift.yaml"
    config.write_text("drift:\n  reference_weeks: 2\n", encoding="utf-8")
    args = [
        "drift-report", "--processed-dir", str(processed), "--logs-dir", str(logs),
        "--out-dir", str(tmp_path / "out"), "--config", str(config), "--pushgateway", url,
    ]  # fmt: skip
    result = CliRunner().invoke(cli_app, args)
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / LOG_END.isoformat() / "drift.json").is_file()
    assert len(received) == 1


def test_cli_without_a_reachable_pushgateway_fails_after_writing(
    processed: Path, tmp_path: Path
) -> None:
    args = [
        "drift-report", "--processed-dir", str(processed), "--current-split", "test",
        "--out-dir", str(tmp_path / "out"), "--pushgateway", "http://127.0.0.1:9",
    ]  # fmt: skip
    result = CliRunner().invoke(cli_app, args)
    assert result.exit_code == 1
    assert list((tmp_path / "out").glob("*/drift.json"))


def test_cli_reports_a_missing_log_clearly(processed: Path, tmp_path: Path) -> None:
    args = [
        "drift-report", "--processed-dir", str(processed),
        "--logs-dir", str(tmp_path / "none"), "--out-dir", str(tmp_path / "out"),
    ]  # fmt: skip
    result = CliRunner(env={"SHELFSENSE_PUSHGATEWAY_URL": ""}).invoke(cli_app, args)
    assert result.exit_code == 1
