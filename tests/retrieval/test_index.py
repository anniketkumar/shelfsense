"""Tests for the FAISS index benchmark (shelfsense.retrieval.index).

Most tests use random vectors (made up, so the recall numbers only check the mechanics).
The last test trains a tiny retriever on the made-up sample, runs `shelfsense build-index`
with a throwaway SQLite MLflow store and loads the saved index back.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from shelfsense.cli import app
from shelfsense.retrieval import RetrievalError
from shelfsense.retrieval import index as ix

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = REPO_ROOT / "tests" / "fixtures" / "hm_sample"


def unit_vectors(n: int, dim: int, seed: int) -> np.ndarray[Any, Any]:
    """Random vectors of length 1 in a few clumps (like real embeddings, not uniform)."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(20, dim))
    vectors = centres[rng.integers(0, 20, n)] + 0.3 * rng.normal(size=(n, dim))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors.astype(np.float32)


ITEMS = unit_vectors(3000, 16, seed=0)
QUERIES = unit_vectors(200, 16, seed=1)


# ------------------------------------------------------------------ config


def test_repo_config_loads() -> None:
    config = ix.load_index_config(REPO_ROOT / "configs/retrieval.yaml")
    assert config.k == 200
    assert config.budget_ms == 10.0
    assert config.latency_threads == 1
    assert config.hnsw_ef_search == (200, 400, 800)


def test_missing_section_gives_defaults(tmp_path: Path) -> None:
    path = tmp_path / "r.yaml"
    path.write_text("train: {}\n")
    assert ix.load_index_config(path) == ix.IndexConfig()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("index:\n  colour: red\n", "Unknown index setting"),
        ("index:\n  hnsw_m: []\n", "hnsw_m"),
        ("index:\n  ivf_nprobe: [0]\n", "ivf_nprobe"),
        ("index:\n  k: 0\n", "index.k"),
        ("index:\n  budget_ms: 0\n", "budget_ms"),
        ("index: [1]\n", "mapping"),
    ],
)
def test_bad_config_is_rejected(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "r.yaml"
    path.write_text(text)
    with pytest.raises(RetrievalError, match=message):
        ix.load_index_config(path)


# ------------------------------------------------------------------ building + searching


def test_flat_is_exact() -> None:
    index = ix.build_index(ITEMS, ix.IndexSpec("flat"))
    found = ix.search(index, QUERIES, 10)
    expected = np.argsort(-(QUERIES @ ITEMS.T), axis=1)[:, :10]
    assert ix.recall_vs_exact(found, expected) > 0.999  # ties may swap the last place


def test_hnsw_finds_almost_everything_with_a_big_ef_search() -> None:
    exact = ix.search(ix.build_index(ITEMS, ix.IndexSpec("flat")), QUERIES, 50)
    spec = ix.IndexSpec("hnsw", {"m": 16, "ef_construction": 100}, {"ef_search": 400})
    found = ix.search(ix.build_index(ITEMS, spec), QUERIES, 50)
    assert found.shape == (200, 50)
    assert ix.recall_vs_exact(found, exact) > 0.95


def test_ivf_searching_every_cluster_is_exact() -> None:
    exact = ix.search(ix.build_index(ITEMS, ix.IndexSpec("flat")), QUERIES, 50)
    index = ix.build_index(ITEMS, ix.IndexSpec("ivf", {"nlist": 16}, {"nprobe": 1}))
    one = ix.recall_vs_exact(ix.search(index, QUERIES, 50), exact)
    ix.set_search_params(index, ix.IndexSpec("ivf", {"nlist": 16}, {"nprobe": 16}))
    every = ix.recall_vs_exact(ix.search(index, QUERIES, 50), exact)
    assert one < every
    assert every > 0.999


def test_k_larger_than_the_catalogue_is_cut() -> None:
    index = ix.build_index(ITEMS[:30], ix.IndexSpec("flat"))
    assert ix.search(index, QUERIES[:2], 200).shape == (2, 30)


def test_empty_vectors_are_rejected() -> None:
    with pytest.raises(RetrievalError, match="non-empty"):
        ix.build_index(np.zeros((0, 4), dtype=np.float32), ix.IndexSpec("flat"))


def test_effective_nlist() -> None:
    assert ix.effective_nlist(1024, 105_542) == 1024
    assert ix.effective_nlist(1024, 3000) == 76  # 3000 // 39
    assert ix.effective_nlist(256, 60) == 1


def test_recall_vs_exact_counts_shared_positions() -> None:
    exact = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    found = np.array([[3, 2, 9, 8], [4, 5, 6, 7]])  # order does not matter
    assert ix.recall_vs_exact(found, exact) == pytest.approx(6 / 8)


def test_latency_has_percentiles_in_order() -> None:
    index = ix.build_index(ITEMS, ix.IndexSpec("flat"))
    times = ix.latency_ms(index, QUERIES[:60], 10, threads=1)
    assert 0 < times["p50"] <= times["p95"] <= times["p99"]


def test_candidate_specs_group_search_values_under_one_build() -> None:
    config = ix.IndexConfig(hnsw_m=(8,), hnsw_ef_search=(10, 20), ivf_nlist=(16, 4096))
    groups = ix.candidate_specs(config, 3000)
    assert [g[0].kind for g in groups] == ["flat", "hnsw", "ivf", "ivf"]
    assert [s.search["ef_search"] for s in groups[1]] == [10, 20]
    assert groups[3][0].build == {"nlist": 76}  # 4096 lowered for 3,000 articles
    assert [s.search["nprobe"] for s in groups[2]] == [8, 16]  # 32, 64 capped to 16


# ------------------------------------------------------------------ choosing


def row(name: str, recall: float, p95: float, memory: float) -> ix.BenchmarkRow:
    return ix.BenchmarkRow(
        name=name,
        kind="flat",
        build={},
        search={},
        recall_vs_exact=recall,
        recall_vs_purchases=0.0,
        latency_ms={"p50": p95, "p95": p95, "p99": p95, "mean": p95},
        memory_mb=memory,
        build_seconds=0.0,
        fits_budget=p95 <= 10.0,
    )


def test_choose_takes_best_recall_within_budget() -> None:
    rows = [row("exact-slow", 1.0, 30.0, 27), row("a", 0.90, 2.0, 27), row("b", 0.97, 4.0, 54)]
    assert ix.choose(rows, ix.IndexConfig()).name == "b"


def test_choose_prefers_less_memory_when_recall_is_close() -> None:
    rows = [row("flat", 1.0, 5.0, 27.0), row("hnsw", 0.995, 1.0, 54.0)]
    assert ix.choose(rows, ix.IndexConfig()).name == "flat"
    rows = [row("hnsw", 1.0, 1.0, 54.0), row("ivf", 0.992, 2.0, 28.0)]
    assert ix.choose(rows, ix.IndexConfig()).name == "ivf"


def test_choose_same_memory_goes_to_lower_latency() -> None:
    rows = [row("x", 0.99, 3.0, 27.0), row("y", 0.99, 1.0, 27.0)]
    assert ix.choose(rows, ix.IndexConfig()).name == "y"


def test_choose_falls_back_to_fastest_when_nothing_fits() -> None:
    rows = [row("a", 1.0, 30.0, 27), row("b", 0.9, 12.0, 27)]
    assert ix.choose(rows, ix.IndexConfig()).name == "b"


def test_benchmark_rows_on_random_vectors() -> None:
    config = ix.IndexConfig(
        k=20,
        hnsw_m=(8,),
        hnsw_ef_search=(20, 100),
        ivf_nlist=(16,),
        ivf_nprobe=(1, 16),
        latency_queries=30,
    )
    ids = np.array([f"a{i}" for i in range(ITEMS.shape[0])])
    customers = [f"c{i}" for i in range(QUERIES.shape[0])]
    queries = ix.Queries(QUERIES, customers, {c: {"a0"} for c in customers})
    rows = ix.benchmark(ITEMS, queries, ids, config)
    assert [r.name for r in rows] == [
        "flat",
        "hnsw m=8 ef_construction=200 ef_search=20",
        "hnsw m=8 ef_construction=200 ef_search=100",
        "ivf nlist=16 nprobe=1",
        "ivf nlist=16 nprobe=16",
    ]
    assert rows[0].recall_vs_exact == 1.0
    assert rows[4].recall_vs_exact > 0.999
    assert rows[2].memory_mb > rows[0].memory_mb  # the graph links cost memory
    assert all(0 <= r.recall_vs_purchases <= 1 for r in rows)


# ------------------------------------------------------------------ saving


def test_save_and_read_back(tmp_path: Path) -> None:
    spec = ix.IndexSpec("hnsw", {"m": 8, "ef_construction": 40}, {"ef_search": 77})
    index = ix.build_index(ITEMS[:500], spec)
    ids = [f"a{i}" for i in range(500)]
    ix.save_index(index, ids, spec, tmp_path, extra={"retriever_version": "3"})
    loaded, meta = ix.read_index(tmp_path)
    assert meta["article_ids"] == ids and meta["retriever_version"] == "3"
    assert loaded.hnsw.efSearch == 77
    assert (ix.search(loaded, QUERIES, 5) == ix.search(index, QUERIES, 5)).all()


# ------------------------------------------------------------------ the whole command


@pytest.fixture(scope="module")
def registered(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, str, Path]]:
    """The sample through `data` + `features`, and a tiny retriever registered @staging."""
    tmp = tmp_path_factory.mktemp("index")
    folder = tmp / "processed"
    data_config = str(REPO_ROOT / "configs/data.yaml")
    config = tmp / "retrieval.yaml"
    config.write_text(
        "model:\n  output_dim: 8\n  id_embedding_dim: 4\n  categorical_embedding_dim: 4\n"
        "  hidden_dims: [16]\n"
        "experiment: retrieval\n"
        "train:\n  train_weeks: 2\n  batch_size: 32\n  max_epochs: 1\n  seeds: [0, 1, 2]\n"
        "  device: cpu\n  variants:\n    no-customer-ids: {user_ids: false}\n"
        "register:\n  model_name: retriever\n  alias: staging\n"
        "index:\n  hnsw_m: [4]\n  hnsw_ef_search: [200]\n  ivf_nlist: [8]\n"
        "  ivf_nprobe: [1]\n  latency_queries: 20\n"
    )
    uri = f"sqlite:///{(tmp / 'mlflow.db').as_posix()}"
    MlflowClient(uri).create_experiment("retrieval", artifact_location=(tmp / "art").as_uri())
    runner = CliRunner()
    mp = pytest.MonkeyPatch()
    mp.setenv("MLFLOW_TRACKING_URI", uri)
    mp.chdir(REPO_ROOT)
    for args in (
        ["data", "--raw-dir", str(SAMPLE), "--processed-dir", str(folder)],
        ["features", "--processed-dir", str(folder)],
    ):
        result = runner.invoke(app, [*args, "--config", data_config])
        assert result.exit_code == 0, result.output
    result = runner.invoke(
        app,
        [
            "train-retriever",
            "--processed-dir",
            str(folder),
            "--config",
            str(config),
            "--report",
            str(tmp / "two_tower.json"),
        ],
    )
    assert result.exit_code == 0, result.output
    yield folder, uri, config
    mp.undo()


def test_cli_benchmarks_and_versions_the_index_with_the_retriever(
    registered: tuple[Path, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processed, uri, config = registered
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(REPO_ROOT)
    report = tmp_path / "faiss_index.json"
    result = CliRunner().invoke(
        app,
        [
            "build-index",
            "--processed-dir",
            str(processed),
            "--config",
            str(config),
            "--report",
            str(report),
        ],
    )
    assert result.exit_code == 0, result.output
    saved = json.loads(report.read_text())
    names = [r["name"] for r in saved["rows"]]
    # 60 articles: IVF is lowered to one cluster.
    assert names == ["flat", "hnsw m=4 ef_construction=200 ef_search=200", "ivf nlist=1 nprobe=1"]
    assert saved["rows"][0]["recall_vs_exact"] == 1.0
    assert saved["chosen"] in names
    assert saved["retriever"]["version"] == "1"

    client = MlflowClient(uri)
    version = client.get_model_version_by_alias("retriever", "staging")
    assert version.tags[ix.INDEX_TAG] == saved["index_uri"]
    run_id = saved["index_uri"].split("/")[1]
    assert client.get_run(run_id).data.tags["data.raw_snapshot_sha256"]

    index, meta = ix.load_index(uri)
    assert int(index.ntotal) == len(meta["article_ids"]) == saved["n_articles"]
    assert meta["retriever_version"] == "1" and meta["dim"] == 8

    # A new retriever version without its own index must not reuse the old one.
    source = client.get_model_version("retriever", "1").source
    assert source is not None
    new = client.create_model_version("retriever", source)
    client.set_model_version_tag("retriever", new.version, ix.INDEX_TAG, saved["index_uri"])
    client.set_registered_model_alias("retriever", "staging", new.version)
    try:
        with pytest.raises(RetrievalError, match="built for retriever version 1"):
            ix.load_index(uri)
    finally:
        client.set_registered_model_alias("retriever", "staging", "1")
