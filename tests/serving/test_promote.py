"""`make promote`: move a model's alias in the MLflow registry and stamp the time.

* fast tests on a small registry of their own (two empty versions of one model);
* the eval gate, ``make rollback`` and ``make eval-check`` on versions whose training
  runs logged made-up test scores;
* one end-to-end test on the throwaway registry of ``conftest.py``: promote every model,
  restart (start) the API on the new alias, and check that ``GET /v1/admin/models``
  shows the promotion. That is what the admin models page reads.
"""

from __future__ import annotations

import datetime as dt
import json
import threading
from collections.abc import Iterator
from pathlib import Path

import mlflow
import pytest
from fastapi.testclient import TestClient
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from shelfsense.cli import app as cli_app
from shelfsense.serving import models as sm
from shelfsense.serving.app import Services, create_app
from shelfsense.serving.promote import (
    GateConfig,
    GateRule,
    PromoteError,
    check_gate,
    load_gate_config,
    previous_version_tag,
    promote,
    rollback,
)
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


def test_the_cli_moves_the_alias_the_api_loads_only_through_the_gate(
    small_registry: str,
) -> None:
    """The API loads @production, so that is the default; these versions have no score."""
    config = REPO_ROOT / "configs" / "serving.yaml"
    result = CliRunner().invoke(
        cli_app, ["promote", "--model", "ranker", "--version", "2", "--config", str(config)]
    )
    assert result.exit_code == 1
    client = MlflowClient(small_registry)
    with pytest.raises(MlflowException):
        client.get_model_version_by_alias("ranker", "production")
    # Any other alias is moved without the gate.
    result = CliRunner().invoke(
        cli_app, ["promote", "--model", "ranker", "--version", "2", "--alias", "staging"]
    )
    assert result.exit_code == 0, result.output
    assert str(client.get_model_version_by_alias("ranker", "staging").version) == "2"


def test_the_cli_refuses_a_model_the_api_does_not_load(small_registry: str) -> None:
    result = CliRunner().invoke(cli_app, ["promote", "--model", "nope", "--version", "1"])
    assert result.exit_code == 1


# ------------------------------------------------------------------ eval gate + rollback

GATE = GateConfig(
    gated_aliases=("production",),
    tolerance=0.01,
    rules={
        "ranker": GateRule("test/map_at_12", 0.013),
        "bandit-policy": GateRule("test/{policy}/true_value"),
    },
)


@pytest.fixture
def scored_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Ranker versions 1-4 with test MAP@12 0.017, 0.012 (below baseline), 0.018, 0.0179;
    bandit-policy version 1 (policy tag "linucb") with a true value. All @staging -> 1."""
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    client = MlflowClient(uri)
    experiment = client.create_experiment("t", artifact_location=(tmp_path / "a").as_uri())

    def version(name: str, metrics: dict[str, float], tags: dict[str, str] | None = None) -> None:
        run = client.create_run(experiment)
        for key, value in metrics.items():
            client.log_metric(run.info.run_id, key, value)
        client.create_model_version(
            name, source=(tmp_path / "m").as_uri(), run_id=run.info.run_id, tags=tags
        )

    client.create_registered_model("ranker")
    for score in (0.017, 0.012, 0.018, 0.0179):
        version("ranker", {"test/map_at_12": score})
    client.create_registered_model("bandit-policy")
    version("bandit-policy", {"test/linucb/true_value": 0.0435}, {"policy": "linucb"})
    for name in ("ranker", "bandit-policy"):
        client.set_registered_model_alias(name, "staging", "1")
    before = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(uri)
    yield uri
    mlflow.set_tracking_uri(before)


def _alias(uri: str, name: str, alias: str) -> str:
    return str(MlflowClient(uri).get_model_version_by_alias(name, alias).version)


def test_the_repo_gate_config_loads() -> None:
    gate = load_gate_config(REPO_ROOT / "configs" / "release.yaml")
    assert gate.gated_aliases == ("production",)
    assert set(gate.rules) == {"retriever", "ranker", "bandit-policy"}
    assert gate.rules["ranker"] == GateRule("test/map_at_12", 0.01298)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("tolerance: 0.1\n", "models"),
        ("models:\n  ranker: {min: 0.1}\n", "metric"),
        ("models:\n  ranker: {metric: m, max: 1}\n", "only"),
        ("tolerance: 2\nmodels: {}\n", "below 1"),
        ("models:\n  ranker: {metric: m, min: high}\n", "number"),
    ],
)
def test_bad_gate_configs_are_refused(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "release.yaml"
    path.write_text(text)
    with pytest.raises(PromoteError, match=message):
        load_gate_config(path)


def test_the_gate_checks_the_baseline_and_the_current_version(scored_registry: str) -> None:
    client = MlflowClient(scored_registry)
    first = check_gate(client, "ranker", "1", "production", GATE)
    assert first.passed and first.value == 0.017 and first.current_version is None
    below = check_gate(client, "ranker", "2", "production", GATE)
    assert not below.passed and "below the baseline" in below.reasons[0]
    promote("ranker", "3", "production", gate=GATE)  # 0.018
    # 0.0179 is within 1 % of 0.018: seed noise, let through. 0.017 is not.
    assert check_gate(client, "ranker", "4", "production", GATE).passed
    worse = check_gate(client, "ranker", "1", "production", GATE)
    assert not worse.passed and "lower than ranker@production (version 3)" in worse.reasons[0]
    assert worse.current_value == 0.018


def test_the_metric_name_takes_version_tags(scored_registry: str) -> None:
    client = MlflowClient(scored_registry)
    result = check_gate(client, "bandit-policy", "1", "production", GATE)
    assert result.passed and result.metric == "test/linucb/true_value"
    assert result.value == 0.0435


def test_a_version_without_its_score_or_rule_is_refused(small_registry: str) -> None:
    client = MlflowClient(small_registry)
    missing = check_gate(client, "ranker", "1", "production", GATE)
    assert not missing.passed and "has no 'test/map_at_12'" in missing.reasons[0]
    no_rule = check_gate(client, "ranker", "1", "production", GateConfig())
    assert not no_rule.passed and "no eval check" in no_rule.reasons[0]


def test_a_failed_gate_moves_nothing(scored_registry: str) -> None:
    promote("ranker", "1", "production", gate=GATE)
    with pytest.raises(PromoteError, match="did not pass the eval gate"):
        promote("ranker", "2", "production", gate=GATE)
    assert _alias(scored_registry, "ranker", "production") == "1"
    # Other aliases are not gated.
    promote("ranker", "2", "staging", gate=GATE)
    assert _alias(scored_registry, "ranker", "staging") == "2"


def test_rollback_goes_back_one_promotion_at_a_time(scored_registry: str) -> None:
    promote("ranker", "1", "production", gate=GATE)
    with pytest.raises(PromoteError, match="first one promoted"):
        rollback("ranker", "production")
    promote("ranker", "3", "production", gate=GATE)
    tags = MlflowClient(scored_registry).get_model_version("ranker", "3").tags
    assert tags[previous_version_tag("production")] == "1"
    done = rollback("ranker", "production", now=WHEN)
    assert (done.version, done.previous_version) == ("1", "3")
    assert _alias(scored_registry, "ranker", "production") == "1"
    stamp = MlflowClient(scored_registry).get_model_version("ranker", "1").tags
    assert stamp[sm.PROMOTED_AT_TAG] == "2026-12-19T10:30:00+00:00"


def test_rollback_needs_the_alias(scored_registry: str) -> None:
    with pytest.raises(PromoteError, match="does not exist"):
        rollback("ranker", "production")
    with pytest.raises(PromoteError, match="'nope'"):
        rollback("nope", "production")


def test_make_promote_and_make_rollback_from_the_cli(scored_registry: str) -> None:
    runner = CliRunner()
    serving = ["--config", str(REPO_ROOT / "configs" / "serving.yaml")]
    gate = ["--gate-config", str(REPO_ROOT / "configs" / "release.yaml")]
    for version in ("1", "3"):
        result = runner.invoke(
            cli_app, ["promote", "--model", "ranker", "--version", version, *serving, *gate]
        )
        assert result.exit_code == 0, result.output
    refused = runner.invoke(
        cli_app, ["promote", "--model", "ranker", "--version", "2", *serving, *gate]
    )
    assert refused.exit_code == 1
    result = runner.invoke(cli_app, ["rollback", "--model", "ranker", *serving])
    assert result.exit_code == 0, result.output
    assert _alias(scored_registry, "ranker", "production") == "1"


def test_eval_check_reports_every_staging_model(scored_registry: str, tmp_path: Path) -> None:
    config = tmp_path / "release.yaml"
    config.write_text(
        "models:\n  ranker: {metric: test/map_at_12, min: 0.013}\n"
        "  bandit-policy: {metric: 'test/{policy}/true_value'}\n"
    )
    report = tmp_path / "eval_check.json"
    args = ["eval-check", "--gate-config", str(config), "--report", str(report)]
    result = CliRunner().invoke(cli_app, args)
    assert result.exit_code == 0, result.output
    assert "| ranker | 1 | `test/map_at_12` | 0.01700 | 0.01300 | - | pass |" in result.output
    body = json.loads(report.read_text())
    assert body["passed"] and [m["model"] for m in body["models"]] == ["ranker", "bandit-policy"]
    # Nothing moved.
    with pytest.raises(MlflowException):
        MlflowClient(scored_registry).get_model_version_by_alias("ranker", "production")
    # A @staging version below the baseline fails the check.
    MlflowClient(scored_registry).set_registered_model_alias("ranker", "staging", "2")
    assert CliRunner().invoke(cli_app, args).exit_code == 1
    assert not json.loads(report.read_text())["passed"]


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
        # conftest.py already pointed @production at version 1: only the stamp is new.
        for name in names:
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
