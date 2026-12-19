"""Shared fixtures for the API tests.

``registry`` runs the whole offline pipeline once on the tiny sample (about 25 s) and
registers every model in a throwaway MLflow registry (a SQLite file in a temp folder, no
server): a retriever with its FAISS index, a calibrated ranker and a bandit policy. Every
test file in this folder that needs real models shares that one run.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import fakeredis
import pytest
import redis
from alembic import command
from alembic.config import Config
from mlflow.tracking import MlflowClient
from sqlalchemy import create_engine, make_url, text
from typer.testing import CliRunner

from shelfsense.cli import app as cli_app
from shelfsense.db.seed import build_products, load_config
from shelfsense.serving.catalogue import Catalogue
from shelfsense.serving.feature_store import StoreData, load_feature_store, read_store
from shelfsense.serving.models import FeatureStoreSettings, LoadedModels, ServingConfig, load_models
from shelfsense.serving.pipeline import Recommender
from shelfsense.serving.schemas import ProductSummary

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = REPO_ROOT / "tests" / "fixtures" / "hm_sample"
# The tiny ranker below learns from 10 candidates per customer, so serving must hand
# it 10 too (the real setting is 200).
N_CANDIDATES = 10


# Every /v1 route needs X-API-Key (serving/security.py), and the app reads the key from
# SHELFSENSE_API_KEY when it is built. Every test here gets this test key; tests that call
# the API send API_HEADERS. Tests about the key itself change or remove it.
TEST_API_KEY = "test-api-key"
API_HEADERS = {"X-API-Key": TEST_API_KEY}


@pytest.fixture(autouse=True)
def _api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHELFSENSE_API_KEY", TEST_API_KEY)


@pytest.fixture(scope="session")
def registry(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Run the pipeline on the sample; register every model @staging and @production.

    Returns the registry's MLFLOW_TRACKING_URI. The sample's Parquet files are in
    :func:`processed_dir`.
    """
    tmp = tmp_path_factory.mktemp("registry")
    processed = tmp / "processed"
    uri = f"sqlite:///{(tmp / 'mlflow.db').as_posix()}"
    client = MlflowClient(uri)
    for experiment in ("retrieval", "ranking", "bandit"):
        client.create_experiment(experiment, artifact_location=(tmp / experiment).as_uri())
    retrieval = tmp / "retrieval.yaml"
    retrieval.write_text(
        "model:\n  output_dim: 8\n  id_embedding_dim: 4\n  categorical_embedding_dim: 4\n"
        "  hidden_dims: [16]\n"
        "experiment: retrieval\n"
        "train:\n  train_weeks: 2\n  batch_size: 32\n  max_epochs: 1\n  seeds: [0]\n"
        "  device: cpu\n  variants:\n    no-customer-ids: {user_ids: false}\n"
        "register:\n  model_name: retriever\n  alias: staging\n"
        "index:\n  hnsw_m: [4]\n  hnsw_ef_search: [200]\n  ivf_nlist: [8]\n"
        "  ivf_nprobe: [1]\n  latency_queries: 20\n"
    )
    ranker = tmp / "ranker.yaml"
    ranker.write_text(
        "dataset:\n  n_candidates: 10\n  device: cpu\n  customers_per_chunk: 7\n"
        "train:\n  variants:\n    - {name: binary, objective: binary}\n"
        "  seeds: [0]\n  max_rounds: 5\n  patience: 3\n"
        "  params: {learning_rate: 0.1, num_leaves: 4, min_data_in_leaf: 2,"
        " deterministic: true, force_row_wise: true, num_threads: 1}\n"
        "calibrate:\n  bins: 4\n  bootstrap: 20\n"
        "register:\n  model_name: ranker\n  alias: staging\n"
    )
    bandit = tmp / "bandit.yaml"
    bandit.write_text(
        "replay:\n  n_candidates: 5\n  slate_size: 2\n  seeds: [0]\n  device: cpu\n"
        "  bootstrap: 100\n  inclusion_draws: 20\n  propensity_samples: 10\n"
        "  grid:\n    epsilon_greedy: [{epsilon: 0.0}]\n    linucb: [{alpha: 0.1}]\n"
        "    linear_ts: [{v: 0.1}]\n"
    )
    data = str(REPO_ROOT / "configs/data.yaml")
    steps = [
        ["data", "--raw-dir", str(SAMPLE), "--config", data],
        ["features", "--config", data],
        ["train-retriever", "--config", str(retrieval), "--report", str(tmp / "tt.json")],
        ["build-index", "--config", str(retrieval), "--report", str(tmp / "ix.json")],
        ["ranker-dataset", "--config", str(ranker), "--report", str(tmp / "rd.json")],
        ["train-ranker", "--config", str(ranker), "--report", str(tmp / "rk.json"),
         "--plot", str(tmp / "rk.png")],
        ["calibrate-ranker", "--config", str(ranker), "--report", str(tmp / "cal.json"),
         "--plot", str(tmp / "cal.png")],
        ["bandit-replay", "--config", str(bandit), "--report", str(tmp / "bp.json"),
         "--plot", str(tmp / "bp.png"), "--log-dir", str(tmp / "logs")],
    ]  # fmt: skip
    mp = pytest.MonkeyPatch()
    mp.setenv("MLFLOW_TRACKING_URI", uri)
    mp.chdir(REPO_ROOT)
    runner = CliRunner()
    for step in steps:
        result = runner.invoke(cli_app, [step[0], "--processed-dir", str(processed), *step[1:]])
        assert result.exit_code == 0, (step[0], result.output)
    mp.undo()  # don't leak the URI or the folder into other tests
    # The API serves @production (configs/serving.yaml). In a real release `make promote`
    # moves it after the eval gate; the sample's tiny models would fail the real gate.
    for name in ("retriever", "ranker", "bandit-policy"):
        version = client.get_model_version_by_alias(name, "staging").version
        client.set_registered_model_alias(name, "production", version)
    return uri


@pytest.fixture(scope="session")
def processed_dir(registry: str) -> Path:
    """The sample's Parquet files, feature snapshots and ranker data (next to the registry)."""
    return Path(registry.removeprefix("sqlite:///")).parent / "processed"


# ------------------------------------------------------------------ what the API holds


@pytest.fixture(scope="session")
def models(registry: str) -> LoadedModels:
    return load_models(ServingConfig(), uri=registry)


@pytest.fixture(scope="session")
def redis_server(processed_dir: Path) -> fakeredis.FakeServer:
    """An in-memory stand-in for Redis, filled by ``make load-redis``'s code.

    Shared by many tests: only read from it. Tests that break Redis use their own.
    """
    server = fakeredis.FakeServer()
    load_feature_store(processed_dir, fakeredis.FakeRedis(server=server), FeatureStoreSettings())
    return server


@pytest.fixture(scope="session")
def store(redis_server: fakeredis.FakeServer) -> StoreData:
    return asyncio.run(read_store(fakeredis.FakeAsyncRedis(server=redis_server)))


@pytest.fixture(scope="session")
def catalogue(processed_dir: Path) -> Catalogue:
    """The product cards ``make seed-db`` would put in MySQL, without MySQL."""
    products = build_products(processed_dir, load_config(REPO_ROOT / "configs" / "db.yaml"))
    return {
        row["id"]: ProductSummary(
            id=row["id"],
            name=row["name"],
            category=row["category"],
            price=float(row["price"]),
            image_url=row["image_url"],
        )
        for row in products.iter_rows(named=True)
    }


@pytest.fixture(scope="session")
def recommender(models: LoadedModels, store: StoreData, catalogue: Catalogue) -> Recommender:
    return Recommender(models, store, catalogue, N_CANDIDATES)


# ------------------------------------------------------------- real Redis + MySQL
# For the tests marked `stack` (CI job api-stack). See test_recommend_stack.py.
REDIS_ENV = "SHELFSENSE_TEST_REDIS_URL"
MYSQL_ENV = "SHELFSENSE_TEST_DATABASE_URL"
REQUIRE_ENV = "SHELFSENSE_REQUIRE_STACK"


@pytest.fixture(scope="module")
def urls() -> tuple[str, str]:
    redis_url, mysql_url = os.environ.get(REDIS_ENV), os.environ.get(MYSQL_ENV)
    if not redis_url or not mysql_url:
        if os.environ.get(REQUIRE_ENV):
            pytest.fail(f"{REQUIRE_ENV} is set, but {REDIS_ENV} or {MYSQL_ENV} is not")
        pytest.skip(f"{REDIS_ENV} and {MYSQL_ENV} are not set: no Redis + MySQL to test against")
    return redis_url, mysql_url


@pytest.fixture(scope="module")
def stack(urls: tuple[str, str], registry: str, processed_dir: Path) -> Iterator[dict[str, str]]:
    """A migrated + seeded MySQL database and a loaded Redis; yields their URLs."""
    redis_url, server_url = urls
    name = f"shelfsense_test_{uuid.uuid4().hex[:12]}"
    admin = create_engine(server_url)
    with admin.begin() as connection:
        connection.execute(text(f"CREATE DATABASE `{name}`"))
    db_url = make_url(server_url).set(database=name).render_as_string(hide_password=False)
    client = redis.Redis.from_url(redis_url)
    client.flushdb()
    mp = pytest.MonkeyPatch()
    mp.setenv("SHELFSENSE_DATABASE_URL", db_url)
    mp.setenv("SHELFSENSE_REDIS_URL", redis_url)
    mp.setenv("MLFLOW_TRACKING_URI", registry)
    mp.chdir(REPO_ROOT)
    try:
        alembic = Config(str(REPO_ROOT / "alembic.ini"))
        command.upgrade(alembic, "head")  # make db-migrate
        runner = CliRunner()
        for step in ("seed-db", "load-redis"):  # make seed-db, make load-redis
            result = runner.invoke(cli_app, [step, "--processed-dir", str(processed_dir)])
            assert result.exit_code == 0, (step, result.output)
        yield {"redis": redis_url, "db": db_url}
    finally:
        mp.undo()
        client.flushdb()
        client.close()
        with admin.begin() as connection:
            connection.execute(text(f"DROP DATABASE IF EXISTS `{name}`"))
        admin.dispose()
