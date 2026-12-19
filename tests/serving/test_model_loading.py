"""Loading the models at startup: `/ready` stays 503 until they are loaded and warmed up.

Two kinds of tests:

* fast ones with a fake loader (no MLflow): what the API does while loading, after
  success and after a failure;
* the real loader against the throwaway MLflow registry of ``conftest.py`` (the whole
  pipeline run on the tiny sample), which the API must load.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import threading
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient

from shelfsense.bandit.policies import LinUCB
from shelfsense.serving import models as sm
from shelfsense.serving.app import Services, create_app
from shelfsense.serving.state import ModelStatus, ServingState

REPO_ROOT = Path(__file__).resolve().parents[2]
# No Redis or MySQL here: these tests are only about the models.
NO_SERVICES = Services()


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
    with TestClient(
        create_app(state, config=sm.ServingConfig(), services=NO_SERVICES, loader=slow_loader)
    ) as client:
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
    with TestClient(
        create_app(state, config=sm.ServingConfig(), services=NO_SERVICES, loader=broken_loader)
    ) as client:
        body = _wait_until_not_loading(client, state)
    assert body["ready"] is True and body["checks"]["models"] is False
    assert body["serving_mode"] == "popularity_only"
    assert state.model_status is ModelStatus.FAILED and state.models is None
    assert state.load_error is not None and "ranker@staging" in state.load_error


def test_nothing_is_loaded_when_the_state_is_already_decided() -> None:
    def must_not_run() -> sm.LoadedModels:
        raise AssertionError("loader called")

    state = ServingState(model_status=ModelStatus.FAILED)
    with TestClient(
        create_app(state, config=sm.ServingConfig(), services=NO_SERVICES, loader=must_not_run)
    ) as client:
        assert client.get("/ready").json()["serving_mode"] == "popularity_only"


def test_shutting_down_while_loading_does_not_hang() -> None:
    release = threading.Event()

    def stuck_loader() -> sm.LoadedModels:
        release.wait(timeout=10)
        return _fake_models()

    state = ServingState()
    with TestClient(
        create_app(state, config=sm.ServingConfig(), services=NO_SERVICES, loader=stuck_loader)
    ) as client:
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
    assert str(config.retriever) == "retriever@production"
    assert str(config.ranker) == "ranker@production"
    assert str(config.bandit_policy) == "bandit-policy@production"
    assert config.warm_up_candidates == 10
    assert config.admin == sm.AdminSettings(
        refresh_seconds=60, timeout_ms=2000, latency_samples=100_000
    )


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
        (
            "models:\n  retriever: {name: r, alias: a}\n  ranker: {name: k, alias: a}\n"
            "  bandit_policy: {name: b, alias: a}\nadmin: {refresh_seconds: 0}\n",
            "admin.refresh_seconds must be a number above 0",
        ),
        (
            "models:\n  retriever: {name: r, alias: a}\n  ranker: {name: k, alias: a}\n"
            "  bandit_policy: {name: b, alias: a}\nadmin: {latency_samples: 1.5}\n",
            "admin.latency_samples must be a whole number",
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
    with pytest.raises(sm.ModelLoadError, match=r"ranker@production was trained on .* version 1"):
        sm._check_versions_match(config, versions, {"retriever_version": "1"}, ok_policy)
    stale = {"retriever_version": "2", "ranker_version": "2"}
    with pytest.raises(sm.ModelLoadError, match=r"learnt with ranker version 2.*3 is loaded"):
        sm._check_versions_match(config, versions, {"retriever_version": "2"}, stale)


# ------------------------------------------------------------------ a real (throwaway) registry


def test_the_api_loads_every_registered_model(
    registry: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", registry)
    monkeypatch.chdir(REPO_ROOT)  # configs/serving.yaml, like `make serve`
    state = ServingState()
    with TestClient(create_app(state, services=NO_SERVICES)) as client:  # the real loader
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
    # What GET /v1/admin/models shows: one entry per model, by role.
    assert [(e.name, e.version, e.alias) for e in models.registry] == [
        ("retriever", "1", "production"),
        ("ranker", "1", "production"),
        ("bandit-policy", "1", "production"),
    ]
    for entry in models.registry:
        assert entry.promoted_at.tzinfo is not None
        assert entry.promoted_at <= dt.datetime.now(dt.UTC)


def test_a_promoted_at_tag_wins_over_the_registration_time(
    registry: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", registry)
    ref = sm.ModelRef("ranker", "staging")
    registered = sm._registry_entry("ranker", ref, "1").promoted_at
    client = MlflowClient(registry)
    client.set_model_version_tag("ranker", "1", sm.PROMOTED_AT_TAG, "2030-01-02T03:04:05")
    try:
        entry = sm._registry_entry("ranker", ref, "1")
    finally:
        client.delete_model_version_tag("ranker", "1", sm.PROMOTED_AT_TAG)
    assert entry.promoted_at == dt.datetime(2030, 1, 2, 3, 4, 5, tzinfo=dt.UTC)
    assert sm._registry_entry("ranker", ref, "1").promoted_at == registered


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
    config = sm.ServingConfig(ranker=sm.ModelRef("ranker", "canary"))
    with pytest.raises(sm.ModelLoadError, match="ranker@canary"):
        sm.load_models(config, uri=registry)
