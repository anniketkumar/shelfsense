"""Tests for the MLflow run helper (shelfsense.tracking).

The runs go to a throwaway SQLite database in a temporary folder, so these tests need
no MLflow server and leave nothing behind.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from shelfsense import tracking
from shelfsense.data.snapshot import SnapshotError, read_raw_snapshot, write_raw_snapshot

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> str:
    """One SQLite store for the whole file (creating one takes a couple of seconds)."""
    folder = tmp_path_factory.mktemp("mlflow")
    uri = f"sqlite:///{(folder / 'mlflow.db').as_posix()}"
    # Artefacts go to the temporary folder, not to ./mlartifacts in the repo.
    MlflowClient(uri).create_experiment("tests", artifact_location=(folder / "art").as_uri())
    return uri


@pytest.fixture
def processed(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "articles.csv").write_text("article_id\n0108775015\n")
    write_raw_snapshot(raw, tmp_path / "processed", ["articles.csv"])
    return tmp_path / "processed"


def client(store: str) -> MlflowClient:
    return MlflowClient(store)


# ------------------------------------------------------------------ small helpers


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("map@12", "map_at_12"),
        ("recall@200", "recall_at_200"),
        ("coverage", "coverage"),
        ("val/ndcg@12", "val/ndcg_at_12"),
        ("loss (train)", "loss _train_"),
    ],
)
def test_metric_name_is_made_mlflow_safe(name: str, expected: str) -> None:
    assert tracking.metric_name(name) == expected


def test_flatten_params_nested_config() -> None:
    params = {"split": {"val_weeks": 1, "end_date": None}, "seed": 42, "ks": (12, 200)}
    assert tracking.flatten_params(params) == {
        "split.val_weeks": "1",
        "split.end_date": "None",
        "seed": "42",
        "ks": "(12, 200)",
    }


def test_flatten_params_refuses_huge_values() -> None:
    with pytest.raises(ValueError, match="artefact"):
        tracking.flatten_params({"vocab": "x" * 6001})


def test_tracking_uri_env_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert tracking.tracking_uri() == "http://localhost:5000"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///elsewhere.db")
    assert tracking.tracking_uri() == "sqlite:///elsewhere.db"


def test_git_info_reads_this_checkout() -> None:
    info = tracking.git_info(REPO_ROOT)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert info.sha == head
    assert info.root == REPO_ROOT
    assert info.dirty == bool(info.diff)


def test_git_info_outside_a_checkout(tmp_path: Path) -> None:
    info = tracking.git_info(tmp_path)
    assert info.sha == "unknown"
    assert info.dirty is False


# ------------------------------------------------------------------ start_run


def test_run_records_code_data_params_metrics_and_files(
    store: str, processed: Path, tmp_path: Path
) -> None:
    config = tmp_path / "data.yaml"
    config.write_text("split:\n  val_weeks: 1\n")
    with tracking.start_run(
        "tests",
        run_name="popularity",
        params={"split": {"val_weeks": 1}, "seed": 7},
        processed_dir=processed,
        config_files=[config],
        uri=store,
    ) as run:
        run.log_metrics({"map@12": 0.25, "recall@12": 0.5})
        run.log_metrics({"loss": 1.0}, step=1)
        run.log_dict({"note": "hi"}, "extra/note.json")

    stored = client(store).get_run(run.run_id)
    tags = stored.data.tags
    git = tracking.git_info()
    assert stored.info.status == "FINISHED"
    assert stored.info.run_name == "popularity"
    assert tags["git.sha"] == git.sha == tags["mlflow.source.git.commit"]
    assert tags["git.dirty"] == str(git.dirty).lower()
    assert tags["data.raw_snapshot_sha256"] == read_raw_snapshot(processed).snapshot_sha256
    assert len(tags["deps.uv_lock_sha256"]) == 64
    assert tags["shelfsense.version"]
    assert stored.data.params == {"split.val_weeks": "1", "seed": "7"}
    assert stored.data.metrics == {"map_at_12": 0.25, "recall_at_12": 0.5, "loss": 1.0}

    files = {f.path for f in client(store).list_artifacts(run.run_id)}
    assert {"data", "config", "extra"} <= files
    assert [f.path for f in client(store).list_artifacts(run.run_id, "data")] == [
        "data/raw_snapshot.json"
    ]
    assert [f.path for f in client(store).list_artifacts(run.run_id, "config")] == [
        "config/data.yaml"
    ]


def test_uncommitted_changes_are_saved_with_the_run(
    store: str, processed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dirty = tracking.GitInfo(
        sha="a" * 40, branch="feature/x", dirty=True, diff="+print('hi')\n", root=None
    )
    monkeypatch.setattr(tracking, "git_info", lambda cwd=None: dirty)
    with tracking.start_run("tests", processed_dir=processed, uri=store) as run:
        pass

    stored = client(store).get_run(run.run_id)
    assert stored.data.tags["git.dirty"] == "true"
    assert stored.data.tags["deps.uv_lock_sha256"] == "unknown"  # no checkout root
    diff = mlflow.artifacts.load_text(f"{stored.info.artifact_uri}/git/uncommitted.diff")
    assert diff == "+print('hi')\n"


def test_error_inside_the_run_marks_it_failed(store: str, processed: Path) -> None:
    with (
        pytest.raises(RuntimeError, match="boom"),
        tracking.start_run("tests", processed_dir=processed, uri=store) as run,
    ):
        raise RuntimeError("boom")
    assert client(store).get_run(run.run_id).info.status == "FAILED"


def count_runs(store: str) -> int:
    experiment = client(store).get_experiment_by_name("tests")
    assert experiment is not None
    return len(client(store).search_runs([experiment.experiment_id], max_results=1000))


def test_missing_snapshot_fails_before_a_run_is_created(store: str, tmp_path: Path) -> None:
    before = count_runs(store)
    with (
        pytest.raises(SnapshotError),
        tracking.start_run("tests", processed_dir=tmp_path, uri=store),
    ):
        pass
    assert count_runs(store) == before


def test_missing_config_fails_before_a_run_is_created(
    store: str, processed: Path, tmp_path: Path
) -> None:
    before = count_runs(store)
    with (
        pytest.raises(FileNotFoundError, match=r"nope\.yaml"),
        tracking.start_run(
            "tests", processed_dir=processed, config_files=[tmp_path / "nope.yaml"], uri=store
        ),
    ):
        pass
    assert count_runs(store) == before
