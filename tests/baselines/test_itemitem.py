"""Tests for the item-item co-occurrence baseline (shelfsense.baselines.itemitem).

Most tests use a tiny hand-made split, small enough to work out the right answer on
paper. The last test runs the real command on the made-up sample in tests/fixtures/,
logging to a throwaway SQLite MLflow store.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path

import polars as pl
import pytest
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from shelfsense.baselines import BaselineError
from shelfsense.baselines import itemitem as ii
from shelfsense.cli import app
from shelfsense.data.snapshot import write_raw_snapshot

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = REPO_ROOT / "tests" / "fixtures" / "hm_sample"

D = dt.date
END = D(2020, 9, 8)  # last day of train


def transactions(rows: list[tuple[dt.date, str, str]]) -> pl.DataFrame:
    """(day, customer, article) rows in the shape the split files have."""
    days, customers, articles = zip(*rows, strict=True)
    return pl.DataFrame(
        {
            "t_dat": list(days),
            "customer_id": list(customers),
            "article_id": list(articles),
            "price": pl.Series([0.01] * len(rows), dtype=pl.Float32),
            "sales_channel_id": pl.Series([2] * len(rows), dtype=pl.Int8),
            "quantity": pl.Series([1] * len(rows), dtype=pl.UInt16),
        }
    )


# A tiny world. Baskets in the last 28 days of train:
#   c1 09-01: a b      c2 09-02: a b c      c3 09-03: a c
# so count(a,b) = 2, count(a,c) = 2, count(b,c) = 1; baskets(a) = 3, b = 2, c = 2.
# Older baskets: c5 07-01: b d (inside 84 days, outside 28); c4 2020-01-01: a d (outside both).
# c1 also bought "x" alone on another day (a basket of one makes no pair).
TRAIN = transactions(
    [
        (D(2020, 1, 1), "c4", "a"),
        (D(2020, 1, 1), "c4", "d"),
        (D(2020, 7, 1), "c5", "b"),
        (D(2020, 7, 1), "c5", "d"),
        (D(2020, 9, 1), "c1", "a"),
        (D(2020, 9, 1), "c1", "b"),
        (D(2020, 9, 2), "c2", "a"),
        (D(2020, 9, 2), "c2", "b"),
        (D(2020, 9, 2), "c2", "c"),
        (D(2020, 9, 3), "c3", "a"),
        (D(2020, 9, 3), "c3", "c"),
        (D(2020, 9, 5), "c1", "x"),
    ]
)
# Val: c1 (seeds x, a, b) buys "c", the top item-item pick. c9 has no history at all.
VAL = transactions([(D(2020, 9, 10), "c1", "c"), (D(2020, 9, 11), "c9", "a")])
# Test: two warm customers.
TEST = transactions([(D(2020, 9, 17), "c5", "a"), (D(2020, 9, 18), "c3", "b")])
ARTICLES = ["a", "b", "c", "d", "x", "never_sold"]


def neighbour_rows(table: pl.DataFrame) -> list[tuple[str, str, float]]:
    return [(a, n, round(s, 4)) for a, n, s in table.iter_rows()]


# ------------------------------------------------------------------ neighbours


def test_count_pairs_inside_same_day_baskets_of_the_window() -> None:
    table = ii.neighbours(TRAIN.lazy(), END, 28, "count", 30, 50)
    assert neighbour_rows(table) == [
        ("a", "b", 2.0),
        ("a", "c", 2.0),  # tie with b: smaller id first
        ("b", "a", 2.0),
        ("b", "c", 1.0),
        ("c", "a", 2.0),
        ("c", "b", 1.0),
    ]


def test_longer_history_adds_older_baskets() -> None:
    table = ii.neighbours(TRAIN.lazy(), END, 84, "count", 30, 50)
    assert ("b", "d", 1.0) in neighbour_rows(table)  # c5's basket on 07-01
    assert ("a", "d", 1.0) not in neighbour_rows(table)  # 2020-01-01 is still too old


def test_rows_after_the_end_day_are_never_used() -> None:
    late = transactions([(D(2020, 9, 9), "c7", "a"), (D(2020, 9, 9), "c7", "x")])
    table = ii.neighbours(pl.concat([TRAIN, late]).lazy(), END, 28, "count", 30, 50)
    assert "x" not in table["neighbour_id"].to_list()


def test_cosine_divides_by_both_basket_counts() -> None:
    table = ii.neighbours(TRAIN.lazy(), END, 28, "cosine", 30, 50)
    rows = {(a, n): s for a, n, s in table.iter_rows()}
    assert rows[("a", "b")] == pytest.approx(2 / math.sqrt(3 * 2))
    assert rows[("b", "c")] == pytest.approx(1 / math.sqrt(2 * 2))


def test_big_baskets_are_skipped_and_neighbours_are_capped() -> None:
    # max_basket_size 2 drops c2's basket of three: only a-b (c1) and a-c (c3) remain.
    table = ii.neighbours(TRAIN.lazy(), END, 28, "count", 2, 50)
    assert neighbour_rows(table) == [
        ("a", "b", 1.0),
        ("a", "c", 1.0),
        ("b", "a", 1.0),
        ("c", "a", 1.0),
    ]
    one_each = ii.neighbours(TRAIN.lazy(), END, 28, "count", 30, 1)
    assert one_each["neighbour_id"].to_list() == ["b", "a", "a"]


# ------------------------------------------------------------------ seeds, scores, fill


def test_seeds_are_the_newest_articles_first() -> None:
    seeds = ii.seed_items(TRAIN.lazy(), END, ["c1", "c2", "nobody"], 2)
    assert seeds.rows() == [("c1", "x"), ("c1", "a"), ("c2", "a"), ("c2", "b")]


def test_scores_sum_the_similarity_to_every_seed() -> None:
    table = ii.neighbours(TRAIN.lazy(), END, 28, "count", 30, 50)
    seeds = ii.seed_items(TRAIN.lazy(), END, ["c1"], 12)  # x, a, b
    # c: 2 (from a) + 1 (from b) = 3; a: 2 (from b); b: 2 (from a). "x" has no neighbours.
    assert ii.score_customers(seeds, table, 10) == {"c1": ["c", "a", "b"]}
    assert ii.score_customers(seeds, table, 1) == {"c1": ["c"]}


def test_fill_up_skips_duplicates_and_cuts_to_length() -> None:
    assert ii.fill_up(["c", "a"], ["a", "b", "d"], 4) == ["c", "a", "b", "d"]
    assert ii.fill_up(["c", "a"], ["a", "b", "d"], 1) == ["c"]
    assert ii.fill_up([], ["a", "b"], 5) == ["a", "b"]


def test_recommend_fills_cold_customers_from_recent_popularity() -> None:
    config = ii.ItemItemConfig(n_items=3, ks=(1, 3), fill_window_days=14)
    lists, n_personal = ii.recommend(TRAIN.lazy(), END, ["c1", "c9"], config, "count", 28)
    assert lists["c1"] == ["c", "a", "b"]
    assert n_personal == {"c1": 3, "c9": 0}
    # 14-day popularity: a 3, b 2, c 2 (tie -> by id), x 1.
    assert lists["c9"] == ["a", "b", "c"]


def test_personal_share() -> None:
    share = ii.personal_share({"p": 12, "q": 3}, {"p": {"a"}, "q": {"b"}, "r": {"c"}}, 12)
    assert share["personal_share@12"] == pytest.approx(15 / 36)
    assert share["personal_customers"] == pytest.approx(2 / 3)


def test_pick_setting_prefers_score_then_shorter_history_then_config_order() -> None:
    order = ["count", "cosine"]
    best = {("cosine", 84): {"map@12": 0.2}, ("count", 28): {"map@12": 0.1}}
    assert ii.pick_setting(best, order) == ("cosine", 84)
    tie = {("cosine", 84): {"map@12": 0.1}, ("cosine", 28): {"map@12": 0.1}}
    assert ii.pick_setting(tie, order) == ("cosine", 28)
    tie = {("cosine", 28): {"map@12": 0.1}, ("count", 28): {"map@12": 0.1}}
    assert ii.pick_setting(tie, order) == ("count", 28)
    with pytest.raises(BaselineError):
        ii.pick_setting({}, order)


# ------------------------------------------------------------------ config


def test_repo_config_loads() -> None:
    config = ii.load_config(REPO_ROOT / "configs" / "baselines.yaml")
    assert config == ii.ItemItemConfig(
        n_items=200,
        ks=(12, 200),
        history_days=(28, 84),
        similarity=("count", "cosine"),
        max_basket_size=30,
        n_neighbours=50,
        n_seed_items=12,
        fill_window_days=14,
        experiment="baselines",
    )


@pytest.mark.parametrize(
    "section",
    [
        {"n_items": 0},
        {"ks": [300]},
        {"history_days": []},
        {"history_days": [28, 28]},
        {"similarity": ["jaccard"]},
        {"max_basket_size": 1},
        {"n_neighbours": 0},
        {"colour": "red"},
        {"n_items": "many"},
    ],
)
def test_bad_config_is_refused(section: dict[str, object]) -> None:
    with pytest.raises(BaselineError):
        ii.ItemItemConfig.from_mapping(section, "x")


def test_config_without_item_item_section(tmp_path: Path) -> None:
    path = tmp_path / "b.yaml"
    path.write_text("experiment: x\n")
    with pytest.raises(BaselineError, match="item_item"):
        ii.load_config(path)


# ------------------------------------------------------------------ the whole run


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


SMALL = ii.ItemItemConfig(n_items=3, ks=(1, 3), history_days=(28, 84))


def test_run_scores_every_setting_on_val_and_only_the_chosen_one_on_test(
    processed: Path,
) -> None:
    report = ii.run_itemitem(processed, SMALL)
    names = [v.name for v in report.variants]
    assert names == ["count-28d", "cosine-28d", "count-84d", "cosine-84d"]
    assert report.val_customers == 2
    count_28 = report.variants[0]
    # c1 gets "c" first (hit); c9 is cold and gets "a" first from the fill (hit).
    assert count_28.val["map@1"] == 1.0
    assert count_28.val["personal_customers"] == 0.5
    # Everything ties at 1.0, so the shortest history and first similarity win.
    assert report.chosen == "count-28d"
    assert [v.test is not None for v in report.variants] == [True, False, False, False]
    assert report.test_history_end == "2020-09-15"


def test_runs_are_identical_every_time(processed: Path) -> None:
    first = ii.run_itemitem(processed, SMALL)
    second = ii.run_itemitem(processed, SMALL)
    assert [(v.val, v.test) for v in first.variants] == [(v.val, v.test) for v in second.variants]


def test_report_json_holds_scores_but_no_ids(processed: Path, tmp_path: Path) -> None:
    report = ii.run_itemitem(processed, SMALL)
    path = tmp_path / "reports" / "itemitem.json"
    ii.write_report(report, path)
    text = path.read_text()
    assert '"c1"' not in text and '"never_sold"' not in text
    assert json.loads(text)["chosen"] == "count-28d"


def test_missing_split_gives_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make data"):
        ii.run_itemitem(tmp_path, SMALL)


# ------------------------------------------------------------------ CLI + MLflow


def test_cli_logs_one_mlflow_run_per_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processed = tmp_path / "processed"
    data_args = ["data", "--raw-dir", str(SAMPLE), "--processed-dir", str(processed)]
    data_config = str(REPO_ROOT / "configs/data.yaml")
    result = CliRunner().invoke(app, [*data_args, "--config", data_config])
    assert result.exit_code == 0, result.output

    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    client = MlflowClient(uri)
    client.create_experiment("baselines", artifact_location=(tmp_path / "art").as_uri())
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(REPO_ROOT)  # the default config paths are relative to the repo root
    report = tmp_path / "itemitem.json"

    result = CliRunner().invoke(
        app, ["itemitem", "--processed-dir", str(processed), "--report", str(report)]
    )
    assert result.exit_code == 0, result.output
    assert report.is_file()

    experiment = client.get_experiment_by_name("baselines")
    assert experiment is not None
    runs = {
        r.info.run_name: r for r in client.search_runs([experiment.experiment_id], max_results=10)
    }
    assert set(runs) == {
        "itemitem-count-28d",
        "itemitem-cosine-28d",
        "itemitem-count-84d",
        "itemitem-cosine-84d",
    }
    chosen = [r for r in runs.values() if r.data.tags["chosen_on_val"] == "true"]
    assert len(chosen) == 1
    for run in runs.values():
        metrics = run.data.metrics
        assert "val/map_at_12" in metrics and "val/personal_share_at_12" in metrics
        assert ("test/map_at_12" in metrics) == (run.data.tags["scored_on_test"] == "true")
        assert run.data.params["model"] == "itemitem"
        assert run.data.tags["data.raw_snapshot_sha256"]
