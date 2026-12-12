"""Tests for the popularity baselines (shelfsense.baselines.popularity).

Most tests use a tiny hand-made split, small enough to work out the right answer on
paper. The last tests run the real command on the made-up sample in tests/fixtures/,
logging to a throwaway SQLite MLflow store.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import polars as pl
import pytest
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from shelfsense.baselines import BaselineError
from shelfsense.baselines import popularity as pop
from shelfsense.cli import app
from shelfsense.data.snapshot import write_raw_snapshot

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = REPO_ROOT / "tests" / "fixtures" / "hm_sample"

D = dt.date


def transactions(rows: list[tuple[dt.date, str, str, int]]) -> pl.DataFrame:
    """(day, customer, article, quantity) rows in the shape the split files have."""
    days, customers, articles, quantities = zip(*rows, strict=True)
    return pl.DataFrame(
        {
            "t_dat": list(days),
            "customer_id": list(customers),
            "article_id": list(articles),
            "price": pl.Series([0.01] * len(rows), dtype=pl.Float32),
            "sales_channel_id": pl.Series([2] * len(rows), dtype=pl.Int8),
            "quantity": pl.Series(list(quantities), dtype=pl.UInt16),
        }
    )


# A tiny world. Train ends 09-08, val is 09-09..09-15, test is 09-16..09-22.
# - Article "old" sold a lot long ago, so it tops the global list.
# - Article "new" sold in the last week of train, so it tops the 7-day list.
# - Article "mid" sold 10 days before the end of train: in the 14-day list, not the 7-day.
# - In the val week everyone buys "new"; in the test week everyone buys "val_hit",
#   which only sold during the val week. So a list built from train + val finds it.
TRAIN = transactions(
    [
        (D(2020, 1, 1), "c1", "old", 50),
        (D(2020, 8, 29), "c2", "mid", 5),
        (D(2020, 9, 2), "c3", "new", 3),
        (D(2020, 9, 8), "c4", "new", 1),
    ]
)
VAL = transactions(
    [
        (D(2020, 9, 9), "c1", "new", 1),
        (D(2020, 9, 10), "c2", "new", 1),
        (D(2020, 9, 12), "c5", "val_hit", 9),
    ]
)
TEST = transactions(
    [
        (D(2020, 9, 16), "c1", "val_hit", 1),
        (D(2020, 9, 17), "c6", "val_hit", 1),
    ]
)
ARTICLES = ["mid", "new", "old", "val_hit", "never_sold"]


@pytest.fixture
def processed(tmp_path: Path) -> Path:
    out = tmp_path / "processed"
    split = out / "split"
    split.mkdir(parents=True)
    TRAIN.write_parquet(split / "train.parquet")
    VAL.write_parquet(split / "val.parquet")
    TEST.write_parquet(split / "test.parquet")
    boundaries = {
        "train_start": None,
        "train_end": "2020-09-08",
        "val_start": "2020-09-09",
        "val_end": "2020-09-15",
        "test_start": "2020-09-16",
        "test_end": "2020-09-22",
    }
    (split / "split.json").write_text(json.dumps({"boundaries": boundaries}))
    pl.DataFrame({"article_id": ARTICLES}).write_parquet(out / "articles.parquet")
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "articles.csv").write_text("article_id\n0108775015\n")
    write_raw_snapshot(raw, out, ["articles.csv"])
    return out


SMALL = pop.PopularityConfig(n_items=3, ks=(1, 3), window_days=(7, 14))


# ------------------------------------------------------------------ building blocks


def test_global_list_counts_units_not_rows() -> None:
    top = pop.top_items(TRAIN.lazy(), 10, D(2020, 9, 8))
    assert top.rows() == [("old", 50), ("mid", 5), ("new", 4)]


def test_window_keeps_only_the_last_n_days_including_the_end_day() -> None:
    # 7 days ending 09-08 = 09-02..09-08: both "new" sales, not "mid" (08-29).
    seven = pop.top_items(TRAIN.lazy(), 10, D(2020, 9, 8), window_days=7)
    assert seven.rows() == [("new", 4)]
    fourteen = pop.top_items(TRAIN.lazy(), 10, D(2020, 9, 8), window_days=14)
    assert fourteen["article_id"].to_list() == ["mid", "new"]
    # A window of 6 days (09-03..09-08) drops the 09-02 sale.
    assert pop.top_items(TRAIN.lazy(), 10, D(2020, 9, 8), window_days=6).rows() == [("new", 1)]


def test_rows_after_the_end_day_are_never_used() -> None:
    both = pl.concat([TRAIN, VAL])
    top = pop.top_items(both.lazy(), 10, D(2020, 9, 8))
    assert "val_hit" not in top["article_id"].to_list()


def test_ties_are_broken_by_article_id_and_n_items_is_respected() -> None:
    tied = transactions([(D(2020, 9, 1), "c", a, 2) for a in ["b", "c", "a"]])
    top = pop.top_items(tied.lazy(), 2, D(2020, 9, 8))
    assert top["article_id"].to_list() == ["a", "b"]


def test_purchases_by_customer_gives_unique_articles() -> None:
    week = transactions(
        [
            (D(2020, 9, 9), "c1", "x", 1),
            (D(2020, 9, 10), "c1", "x", 2),
            (D(2020, 9, 9), "c2", "y", 1),
        ]
    )
    assert pop.purchases_by_customer(week.lazy()) == {"c1": {"x"}, "c2": {"y"}}


def test_buyer_counts_for_novelty() -> None:
    buyers, n_customers = pop.buyer_counts(TRAIN.lazy())
    assert buyers == {"old": 1, "mid": 1, "new": 2}
    assert n_customers == 4


def test_score_list_gives_everyone_the_same_list() -> None:
    relevant = {"a": {"x"}, "b": {"y"}}
    scores = pop.score_list(["x", "z"], relevant, [1], ["x", "y", "z"], {"x": 1}, 2)
    # a: hit at position 1 (AP 1.0); b: no hit (AP 0) -> MAP 0.5.
    assert scores["map@1"] == 0.5
    assert scores["coverage@1"] == pytest.approx(1 / 3)


def test_pick_window_prefers_the_best_score_then_the_shorter_window() -> None:
    assert pop.pick_window({7: {"map@12": 0.1}, 14: {"map@12": 0.2}}) == 14
    assert pop.pick_window({28: {"map@12": 0.2}, 7: {"map@12": 0.2}}) == 7
    with pytest.raises(BaselineError):
        pop.pick_window({})


# ------------------------------------------------------------------ config


def test_repo_config_loads() -> None:
    config = pop.load_config(REPO_ROOT / "configs" / "baselines.yaml")
    assert config == pop.PopularityConfig(
        n_items=200, ks=(12, 200), window_days=(7, 14, 28), experiment="baselines"
    )


@pytest.mark.parametrize(
    "section",
    [
        {"n_items": 0},
        {"ks": [300]},
        {"ks": []},
        {"window_days": [0]},
        {"window_days": [7, 7]},
        {"window_days": ["a week"]},
        {"typo": 1},
    ],
)
def test_bad_config_is_refused(section: dict[str, object]) -> None:
    with pytest.raises(BaselineError):
        pop.PopularityConfig.from_mapping(section, "baselines")


def test_config_without_popularity_section(tmp_path: Path) -> None:
    path = tmp_path / "b.yaml"
    path.write_text("experiment: x\n")
    with pytest.raises(BaselineError, match="popularity"):
        pop.load_config(path)


# ------------------------------------------------------------------ the whole run


def test_run_scores_val_chooses_a_window_and_scores_test(processed: Path) -> None:
    report = pop.run_popularity(processed, SMALL)
    by_name = {v.name: v for v in report.variants}
    assert list(by_name) == ["global", "recent-7d", "recent-14d"]

    # Val buyers: c1 and c2 bought "new", c5 bought "val_hit" (unknown in train).
    assert report.val_customers == 3
    assert by_name["global"].val_items == ["old", "mid", "new"]
    assert by_name["recent-7d"].val_items == ["new"]
    # 7-day list: "new" at position 1 for 2 of 3 customers -> MAP@1 = 2/3.
    assert by_name["recent-7d"].val["map@1"] == pytest.approx(2 / 3)
    assert by_name["global"].val["map@1"] == 0.0
    # 14-day list puts "mid" first, so 7 days wins on MAP@1 (the metric when 12 is not a k).
    assert report.chosen_window_days == 7
    assert by_name["recent-7d"].chosen_on_val
    assert not by_name["recent-14d"].chosen_on_val


def test_test_lists_are_rebuilt_from_train_plus_val(processed: Path) -> None:
    report = pop.run_popularity(processed, SMALL)
    by_name = {v.name: v for v in report.variants}
    assert report.test_history_end == "2020-09-15"
    # The 7-day window now ends on 09-15, so it is the val week: "val_hit" sold 9 units.
    assert by_name["recent-7d"].test_items == ["val_hit", "new"]
    assert by_name["recent-7d"].test is not None
    assert by_name["recent-7d"].test["map@1"] == 1.0
    # Only the global list and the chosen window are scored on test.
    assert by_name["global"].test is not None
    assert by_name["recent-14d"].test is None
    assert by_name["recent-14d"].test_items == []


def test_runs_are_identical_every_time(processed: Path) -> None:
    first = pop.run_popularity(processed, SMALL)
    second = pop.run_popularity(processed, SMALL)
    assert [(v.val, v.test, v.val_items) for v in first.variants] == [
        (v.val, v.test, v.val_items) for v in second.variants
    ]


def test_no_windows_means_global_only(processed: Path) -> None:
    config = pop.PopularityConfig(n_items=3, ks=(1,), window_days=())
    report = pop.run_popularity(processed, config)
    assert [v.name for v in report.variants] == ["global"]
    assert report.chosen_window_days is None
    assert report.variants[0].test is not None


def test_report_json_holds_scores_but_no_article_ids(processed: Path, tmp_path: Path) -> None:
    report = pop.run_popularity(processed, SMALL)
    path = tmp_path / "reports" / "popularity.json"
    pop.write_report(report, path)
    text = path.read_text()
    assert "val_hit" not in text and '"old"' not in text
    data = json.loads(text)
    assert data["chosen_window_days"] == 7
    assert data["variants"][0]["val"]["map@1"] == 0.0


def test_missing_split_gives_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make data"):
        pop.run_popularity(tmp_path, SMALL)


# ------------------------------------------------------------------ CLI + MLflow


@pytest.fixture(scope="module")
def sample_processed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("sample") / "processed"
    args = ["data", "--raw-dir", str(SAMPLE), "--processed-dir", str(out)]
    result = CliRunner().invoke(app, [*args, "--config", str(REPO_ROOT / "configs/data.yaml")])
    assert result.exit_code == 0, result.output
    return out


def test_cli_logs_one_mlflow_run_per_list(
    sample_processed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    client = MlflowClient(uri)
    client.create_experiment("baselines", artifact_location=(tmp_path / "art").as_uri())
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(REPO_ROOT)  # the default config paths are relative to the repo root
    report = tmp_path / "popularity.json"

    result = CliRunner().invoke(
        app, ["popularity", "--processed-dir", str(sample_processed), "--report", str(report)]
    )
    assert result.exit_code == 0, result.output
    assert report.is_file()

    experiment = client.get_experiment_by_name("baselines")
    assert experiment is not None
    runs = {
        r.info.run_name: r for r in client.search_runs([experiment.experiment_id], max_results=10)
    }
    assert set(runs) == {
        "popularity-global",
        "popularity-recent-7d",
        "popularity-recent-14d",
        "popularity-recent-28d",
    }
    chosen = [r for r in runs.values() if r.data.tags["chosen_on_val"] == "true"]
    assert len(chosen) == 1
    for run in runs.values():
        metrics = run.data.metrics
        assert "val/map_at_12" in metrics and "val/recall_at_200" in metrics
        scored_on_test = run.data.tags["scored_on_test"] == "true"
        assert ("test/map_at_12" in metrics) == scored_on_test
        assert run.data.params["model"] == "popularity"
        assert run.data.tags["data.raw_snapshot_sha256"]
    assert runs["popularity-global"].data.tags["scored_on_test"] == "true"
    artifacts = {a.path for a in client.list_artifacts(runs["popularity-global"].info.run_id)}
    assert {"top_items.json", "config", "data"} <= artifacts


def test_cli_without_raw_snapshot_fails_before_scoring(
    sample_processed: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    copy = tmp_path / "processed"
    (copy / "split").mkdir(parents=True)
    for name in ("train", "val", "test"):
        (copy / "split" / f"{name}.parquet").write_bytes(
            (sample_processed / "split" / f"{name}.parquet").read_bytes()
        )
    (copy / "split" / "split.json").write_bytes(
        (sample_processed / "split/split.json").read_bytes()
    )
    (copy / "articles.parquet").write_bytes((sample_processed / "articles.parquet").read_bytes())
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    monkeypatch.chdir(REPO_ROOT)

    result = CliRunner().invoke(
        app,
        ["popularity", "--processed-dir", str(copy), "--report", str(tmp_path / "r.json")],
    )
    assert result.exit_code == 1
    assert "raw_snapshot.json" in caplog.text
    assert "Chosen on val" not in caplog.text  # stopped before any scoring
