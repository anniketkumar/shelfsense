"""Loading the models at startup: `/ready` stays 503 until they are loaded and warmed up.

Two kinds of tests:

* fast ones with a fake loader (no MLflow): what the API does while loading, after
  success and after a failure;
* one real run against a throwaway MLflow registry (a SQLite file in a temp folder,
  no server): the whole pipeline runs on the tiny sample to register a retriever with
  its FAISS index, a calibrated ranker and a bandit policy, and the API loads them.
"""

from __future__ import annotations

import dataclasses
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from shelfsense.bandit.policies import LinUCB
from shelfsense.cli import app as cli_app
from shelfsense.serving import models as sm
from shelfsense.serving.app import create_app
from shelfsense.serving.state import ModelStatus, ServingState

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = REPO_ROOT / "tests" / "fixtures" / "hm_sample"


def _fake_models() -> sm.LoadedModels:
    """Stands in for real models where only "was something loaded?" matters."""
    return cast(sm.LoadedModels, object())


# ------------------------------------------------------------------ the app lifecycle


def test_ready_is_503_until_the_models_are_loaded() -> None:
    release, started = threading.Event(), threading.Event()
    loaded = _fake_models()

    def slow_loader() -> sm.LoadedModels:
        started.set()
        assert release.wait(timeout=10), "test never released the loader"
        return loaded

    state = ServingState()
    with TestClient(create_app(state, loader=slow_loader)) as client:
        assert started.wait(timeout=10)
        # Still loading: alive, but not ready.
        assert client.get("/health").status_code == 200
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json()["checks"]["models"] is False
        release.set()
        body = _wait_until_not_loading(client, state)
    assert body["ready"] is True and body["checks"]["models"] is True
    assert body["serving_mode"] == "normal"
    assert state.models is loaded and state.load_error is None


def test_a_failed_load_serves_popularity_only() -> None:
    def broken_loader() -> sm.LoadedModels:
        raise sm.ModelLoadError("Could not load the model of ranker@staging: gone")

    state = ServingState()
    with TestClient(create_app(state, loader=broken_loader)) as client:
        body = _wait_until_not_loading(client, state)
    assert body["ready"] is True and body["checks"]["models"] is False
    assert body["serving_mode"] == "popularity_only"
    assert state.model_status is ModelStatus.FAILED and state.models is None
    assert state.load_error is not None and "ranker@staging" in state.load_error


def test_nothing_is_loaded_when_the_state_is_already_decided() -> None:
    def must_not_run() -> sm.LoadedModels:
        raise AssertionError("loader called")

    state = ServingState(model_status=ModelStatus.FAILED)
    with TestClient(create_app(state, loader=must_not_run)) as client:
        assert client.get("/ready").json()["serving_mode"] == "popularity_only"


def test_shutting_down_while_loading_does_not_hang() -> None:
    release = threading.Event()

    def stuck_loader() -> sm.LoadedModels:
        release.wait(timeout=10)
        return _fake_models()

    state = ServingState()
    with TestClient(create_app(state, loader=stuck_loader)) as client:
        assert client.get("/ready").status_code == 503
    release.set()
    assert state.model_status is ModelStatus.LOADING  # the late result is thrown away


def _wait_until_not_loading(client: TestClient, state: ServingState) -> dict[str, Any]:
    for _ in range(200):
        if state.model_status is not ModelStatus.LOADING:
            break
        threading.Event().wait(0.05)
    response = client.get("/ready")
    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    return body


# ------------------------------------------------------------------ settings + checks


def test_the_repository_config_loads() -> None:
    config = sm.load_serving_config(REPO_ROOT / "configs" / "serving.yaml")
    assert str(config.retriever) == "retriever@staging"
    assert str(config.ranker) == "ranker@staging"
    assert str(config.bandit_policy) == "bandit-policy@staging"
    assert config.warm_up_candidates == 10


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("models: {}\nextra: 1\n", "Unknown serving setting"),
        ("models:\n  retriever: {name: r, alias: a}\n", "needs exactly"),
        (
            "models:\n  retriever: {name: r}\n  ranker: {name: k, alias: a}\n"
            "  bandit_policy: {name: b, alias: a}\n",
            "models.retriever needs exactly",
        ),
        (
            "models:\n  retriever: {name: r, alias: a}\n  ranker: {name: k, alias: a}\n"
            "  bandit_policy: {name: b, alias: a}\nwarm_up_candidates: 0\n",
            "at least 1",
        ),
    ],
)
def test_bad_configs_are_refused(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "serving.yaml"
    path.write_text(text)
    with pytest.raises(sm.ModelLoadError, match=message):
        sm.load_serving_config(path)


def test_models_made_with_other_versions_are_refused() -> None:
    config = sm.ServingConfig()
    versions = {"retriever": "2", "ranker": "3", "bandit-policy": "1"}
    ok_policy = {"retriever_version": "2", "ranker_version": "3"}
    sm._check_versions_match(config, versions, {"retriever_version": "2"}, ok_policy)
    # Old models without the tags are let through (nothing to compare).
    sm._check_versions_match(config, versions, {}, {})
    with pytest.raises(sm.ModelLoadError, match=r"ranker@staging was trained on .* version 1"):
        sm._check_versions_match(config, versions, {"retriever_version": "1"}, ok_policy)
    stale = {"retriever_version": "2", "ranker_version": "2"}
    with pytest.raises(sm.ModelLoadError, match=r"learnt with ranker version 2.*3 is loaded"):
        sm._check_versions_match(config, versions, {"retriever_version": "2"}, stale)


# ------------------------------------------------------------------ a real (throwaway) registry


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """Run the pipeline on the sample; every model ends up @staging in a SQLite registry."""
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
    yield uri
    mp.undo()


def test_the_api_loads_every_registered_model(
    registry: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", registry)
    monkeypatch.chdir(REPO_ROOT)  # configs/serving.yaml, like `make serve`
    state = ServingState()
    with TestClient(create_app(state)) as client:  # the real loader
        body = _wait_until_not_loading(client, state)
    assert state.load_error is None
    assert body["serving_mode"] == "normal" and body["checks"]["models"] is True
    models = state.models
    assert models is not None
    assert models.versions == {"retriever": "1", "ranker": "1", "bandit-policy": "1"}
    assert models.index.ntotal == len(models.article_ids) > 0
    assert models.ranker.num_feature() == len(models.ranker_features.features)
    assert models.calibration.ranker_version == "1"
    assert models.policy_state["ranker_version"] == "1"
    assert not models.retriever.training  # eval mode: dropout off


def test_warm_up_catches_models_that_do_not_fit(registry: str) -> None:
    models = sm.load_models(sm.ServingConfig(), uri=registry)
    assert sm.warm_up(models, n_candidates=3) >= 0.0
    # A policy built for vectors of another length cannot score these candidates.
    wrong = dataclasses.replace(models, policy=LinUCB(dim=3, alpha=0.1))
    with pytest.raises(sm.ModelLoadError, match="Warm-up failed"):
        sm.warm_up(wrong)
    # A ranker whose feature list does not match the booster.
    spec = dataclasses.replace(models.ranker_features, features=("only_one",))
    with pytest.raises(sm.ModelLoadError, match="lists 1"):
        sm.warm_up(dataclasses.replace(models, ranker_features=spec))
    assert np.isfinite(models.calibration.predict(np.array([0.0]))).all()


def test_a_missing_alias_names_the_model(registry: str) -> None:
    config = sm.ServingConfig(ranker=sm.ModelRef("ranker", "production"))
    with pytest.raises(sm.ModelLoadError, match="ranker@production"):
        sm.load_models(config, uri=registry)
