"""`make promote`: move a model's alias in the MLflow registry and stamp the time.

* fast tests on a small registry of their own (two empty versions of one model);
* one end-to-end test on the throwaway registry of ``conftest.py``: promote every model,
  restart (start) the API on the new alias, and check that ``GET /v1/admin/models``
  shows the promotion. That is what the admin models page reads.
"""

from __future__ import annotations

import datetime as dt
import threading
from collections.abc import Iterator
from pathlib import Path

import mlflow
import pytest
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from shelfsense.cli import app as cli_app
from shelfsense.serving import models as sm
from shelfsense.serving.app import Services, create_app
from shelfsense.serving.promote import PromoteError, promote
from shelfsense.serving.state import ModelStatus, ServingState

REPO_ROOT = Path(__file__).resolve().parents[2]
ADMIN_KEY = "test-admin-key"
WHEN = dt.datetime(2026, 12, 19, 10, 30, tzinfo=dt.UTC)


@pytest.fixture
def small_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A registry with versions 1 and 2 of "ranker"; ranker@staging -> 1."""
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    client = MlflowClient(uri)
    client.create_registered_model("ranker")
    for _ in range(2):
        client.create_model_version("ranker", source=(tmp_path / "model").as_uri())
    client.set_registered_model_alias("ranker", "staging", "1")
    # The API's own reads (MlflowClient() with no URI) follow mlflow's current URI,
    # which other tests may have set: point it here, then put it back.
    before = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(uri)
    yield uri
    mlflow.set_tracking_uri(before)


def test_promote_moves_the_alias_and_stamps_the_time(small_registry: str) -> None:
    done = promote("ranker", "2", "staging", now=WHEN)
    assert (done.previous_version, done.version, done.promoted_at) == ("1", "2", WHEN)
    client = MlflowClient(small_registry)
    assert str(client.get_model_version_by_alias("ranker", "staging").version) == "2"
    tags = client.get_model_version("ranker", "2").tags
    assert tags[sm.PROMOTED_AT_TAG] == "2026-12-19T10:30:00+00:00"
    # The API reads that tag back as the promotion time.
    entry = sm._registry_entry("ranker", sm.ModelRef("ranker", "staging"), "2")
    assert entry.promoted_at == WHEN


def test_a_new_alias_has_no_previous_version(small_registry: str) -> None:
    assert promote("ranker", "1", "production").previous_version is None


def test_an_unknown_version_or_model_changes_nothing(small_registry: str) -> None:
    with pytest.raises(PromoteError, match="no version 9"):
        promote("ranker", "9", "staging")
    with pytest.raises(PromoteError, match="'nope'"):
        promote("nope", "1", "staging")
    client = MlflowClient(small_registry)
    assert str(client.get_model_version_by_alias("ranker", "staging").version) == "1"


def test_the_cli_moves_the_alias_the_api_loads(small_registry: str) -> None:
    config = REPO_ROOT / "configs" / "serving.yaml"
    result = CliRunner().invoke(
        cli_app, ["promote", "--model", "ranker", "--version", "2", "--config", str(config)]
    )
    assert result.exit_code == 0, result.output
    client = MlflowClient(small_registry)
    assert str(client.get_model_version_by_alias("ranker", "staging").version) == "2"


def test_the_cli_refuses_a_model_the_api_does_not_load(small_registry: str) -> None:
    result = CliRunner().invoke(cli_app, ["promote", "--model", "nope", "--version", "1"])
    assert result.exit_code == 1


# ------------------------------------------------------------------ end to end


def test_the_admin_models_route_reflects_a_promotion(
    registry: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Promote every model to @production, start the API on @production, read the route."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", registry)
    monkeypatch.setenv("SHELFSENSE_ADMIN_KEY", ADMIN_KEY)
    names = ("retriever", "ranker", "bandit-policy")
    client = MlflowClient(registry)
    try:
        for name in names:
            promote(name, "1", "production", now=WHEN)
        config = sm.ServingConfig(
            retriever=sm.ModelRef("retriever", "production"),
            ranker=sm.ModelRef("ranker", "production"),
            bandit_policy=sm.ModelRef("bandit-policy", "production"),
        )
        state = ServingState()
        app = create_app(
            state,
            config=config,
            services=Services(),
            loader=lambda: sm.load_models(config, uri=registry),
        )
        with TestClient(app) as api:
            _wait_until_loaded(api, state)
            response = api.get("/v1/admin/models", headers={"X-Admin-Key": ADMIN_KEY})
    finally:
        for name in names:
            client.delete_registered_model_alias(name, "production")
            client.delete_model_version_tag(name, "1", sm.PROMOTED_AT_TAG)
    assert response.status_code == 200
    rows = response.json()["models"]
    assert [(m["name"], m["version"], m["alias"]) for m in rows] == [
        (name, "1", "production") for name in names
    ]
    assert {dt.datetime.fromisoformat(m["promoted_at"]) for m in rows} == {WHEN}


def _wait_until_loaded(api: TestClient, state: ServingState) -> None:
    for _ in range(1200):  # up to 60 s
        if state.model_status is not ModelStatus.LOADING:
            break
        threading.Event().wait(0.05)
    assert state.model_status is ModelStatus.LOADED, state.load_error
