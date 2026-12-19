"""`make retrain`: retrain every model, then promote them together through the eval gate.

* fast tests of the promotion on a small registry whose versions logged made-up test
  scores: all three pass -> all promoted; one is worse -> none is promoted;
* the API restart against a stand-in HTTP server;
* one end-to-end run of `shelfsense retrain` on the made-up sample with the tiny
  settings in configs/sample/ (what `make retrain-sample` runs).
"""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import mlflow
import pytest
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from shelfsense.cli import app as cli_app
from shelfsense.serving import retrain as rt
from shelfsense.serving.promote import GateConfig, GateRule, load_gate_config, promote
from shelfsense.serving.retrain import (
    RetrainError,
    promote_together,
    reload_api,
    served_versions,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = REPO_ROOT / "tests" / "fixtures" / "hm_sample"

GATE = GateConfig(
    gated_aliases=("production",),
    tolerance=0.01,
    rules={
        "retriever": GateRule("test/recall_at_200", 0.17),
        "ranker": GateRule("test/map_at_12", 0.013),
        "bandit-policy": GateRule("test/{policy}/true_value"),
    },
)
METRICS = {
    "retriever": "test/recall_at_200",
    "ranker": "test/map_at_12",
    "bandit-policy": "test/linucb/true_value",
}


class Registry:
    """A throwaway registry; :meth:`add` registers a version with a made-up test score."""

    def __init__(self, tmp_path: Path) -> None:
        self.uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
        self.client = MlflowClient(self.uri)
        self.tmp = tmp_path
        self.experiment = self.client.create_experiment(
            "t", artifact_location=(tmp_path / "a").as_uri()
        )
        for name in METRICS:
            self.client.create_registered_model(name)

    def add(self, name: str, score: float, alias: str) -> str:
        run = self.client.create_run(self.experiment)
        self.client.log_metric(run.info.run_id, METRICS[name], score)
        tags = {"policy": "linucb"} if name == "bandit-policy" else None
        version = self.client.create_model_version(
            name, source=(self.tmp / "m").as_uri(), run_id=run.info.run_id, tags=tags
        ).version
        self.client.set_registered_model_alias(name, alias, version)
        return str(version)

    def alias(self, name: str, alias: str) -> str | None:
        try:
            return str(self.client.get_model_version_by_alias(name, alias).version)
        except MlflowException:
            return None

    def aliases(self, alias: str) -> dict[str, str | None]:
        return {name: self.alias(name, alias) for name in METRICS}


@pytest.fixture
def registry(tmp_path: Path) -> Iterator[Registry]:
    """@production: retriever 0.19, ranker 0.0178, bandit 0.0435 (all version 1)."""
    reg = Registry(tmp_path)
    for name, score in (("retriever", 0.19), ("ranker", 0.0178), ("bandit-policy", 0.0435)):
        reg.add(name, score, "production")
    before = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(reg.uri)
    yield reg
    mlflow.set_tracking_uri(before)


def _stage(reg: Registry, retriever: float, ranker: float, bandit: float) -> None:
    """Register version 2 of each model as @staging, as a retrain would."""
    reg.add("retriever", retriever, "staging")
    reg.add("ranker", ranker, "staging")
    reg.add("bandit-policy", bandit, "staging")


def test_new_versions_that_pass_the_gate_are_promoted_together(registry: Registry) -> None:
    _stage(registry, 0.20, 0.0180, 0.0440)
    decision = promote_together(registry.uri, GATE)
    assert decision.promoted
    assert registry.aliases("production") == {name: "2" for name in METRICS}
    assert decision.previous == {name: "1" for name in METRICS}
    # Each version remembers what it replaced, so `make rollback` works after a retrain.
    tags = registry.client.get_model_version("ranker", "2").tags
    assert tags["production_previous_version"] == "1"
    assert json.loads(json.dumps(decision.to_dict()))["promoted"] is True


def test_the_gate_refuses_a_worse_model_and_then_nothing_moves(registry: Registry) -> None:
    """The ranker got worse (0.0150 < 0.0178 - 1 %); the other two got better."""
    _stage(registry, 0.20, 0.0150, 0.0440)
    decision = promote_together(registry.uri, GATE)
    assert not decision.promoted
    assert [r.passed for r in decision.results] == [True, False, True]
    assert "lower than ranker@production (version 1)" in decision.results[1].reasons[0]
    # All or nothing: the better retriever and bandit stay unpromoted too.
    assert registry.aliases("production") == {name: "1" for name in METRICS}


def test_the_gate_refuses_a_model_below_its_baseline(tmp_path: Path) -> None:
    """The first retrain (nothing in production yet) still has to beat the baselines."""
    reg = Registry(tmp_path)
    _stage(reg, 0.10, 0.0180, 0.0440)  # retriever below popularity (0.17)
    decision = promote_together(reg.uri, GATE)
    assert not decision.promoted
    assert "below the baseline" in decision.results[0].reasons[0]
    assert reg.aliases("production") == {name: None for name in METRICS}


def test_a_missing_staging_version_is_an_error(registry: Registry) -> None:
    registry.add("retriever", 0.2, "staging")
    with pytest.raises(RetrainError, match="ranker@staging does not exist"):
        promote_together(registry.uri, GATE)


def test_models_that_do_not_load_together_are_never_promoted(registry: Registry) -> None:
    _stage(registry, 0.20, 0.0180, 0.0440)

    def broken(alias: str) -> None:
        raise RetrainError(f"The new @{alias} models can't be served: they don't fit")

    with pytest.raises(RetrainError, match="can't be served"):
        promote_together(registry.uri, GATE, check_fit=broken)
    assert registry.aliases("production") == {name: "1" for name in METRICS}


def test_a_failure_half_way_puts_the_aliases_back(
    registry: Registry, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stage(registry, 0.20, 0.0180, 0.0440)
    real = promote

    def flaky(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "bandit-policy":
            raise MlflowException("registry went away")
        return real(name, *args, **kwargs)

    monkeypatch.setattr("shelfsense.serving.retrain.promote", flaky)
    with pytest.raises(RetrainError, match="put back"):
        promote_together(registry.uri, GATE)
    assert registry.aliases("production") == {name: "1" for name in METRICS}


# ------------------------------------------------------------------ reload


def test_served_versions_reads_the_model_version_gauge() -> None:
    text = (
        "# HELP shelfsense_model_version 1 for each registered model version the API loaded.\n"
        'shelfsense_model_version{model="ranker",version="7"} 1.0\n'
        'shelfsense_model_version{model="retriever",version="3"} 1.0\n'
        'shelfsense_model_version{model="bandit-policy",version="2"} 0.0\n'
        'shelfsense_requests_total{route="/v1/recommend"} 5.0\n'
    )
    assert served_versions(text) == {"ranker": "7", "retriever": "3"}


class _FakeApi(BaseHTTPRequestHandler):
    ready: ClassVar[dict[str, Any]] = {}
    versions: ClassVar[dict[str, str]] = {}

    def do_GET(self) -> None:
        if self.path == "/health":
            body = '{"status": "ok"}'
        elif self.path == "/ready":
            body = json.dumps(self.ready)
        elif self.path == "/metrics":
            body = "".join(
                f'shelfsense_model_version{{model="{m}",version="{v}"}} 1.0\n'
                for m, v in self.versions.items()
            )
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *args: Any) -> None:  # keep the test output quiet
        pass


@pytest.fixture
def fake_api() -> Iterator[tuple[str, type[_FakeApi]]]:
    class Api(_FakeApi):  # its own copy of the class settings, for this test only
        pass

    handler = Api
    handler.ready = {"ready": True, "checks": {"models": True}, "serving_mode": "normal"}
    handler.versions = {"retriever": "2", "ranker": "2", "bandit-policy": "2"}
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", handler
    server.shutdown()


NEW = {"retriever": "2", "ranker": "2", "bandit-policy": "2"}
OK_COMMAND = f'"{sys.executable}" -c pass'


def test_reload_restarts_the_api_and_checks_the_versions(
    fake_api: tuple[str, type[_FakeApi]], tmp_path: Path
) -> None:
    url, _ = fake_api
    marker = tmp_path / "restarted"
    command = f'"{sys.executable}" -c "import pathlib; pathlib.Path(r\'{marker}\').touch()"'
    result = reload_api(url, command, NEW, poll_seconds=0.01)
    assert result.reloaded and result.serving == NEW
    assert marker.exists()


def test_reload_fails_if_the_api_serves_other_versions(
    fake_api: tuple[str, type[_FakeApi]],
) -> None:
    url, handler = fake_api
    handler.versions = {"retriever": "1", "ranker": "2", "bandit-policy": "2"}
    with pytest.raises(RetrainError, match="wanted retriever 2"):
        reload_api(url, OK_COMMAND, NEW, poll_seconds=0.01)


def test_reload_fails_if_the_api_could_not_load_the_models(
    fake_api: tuple[str, type[_FakeApi]],
) -> None:
    url, handler = fake_api
    handler.ready = {"ready": True, "checks": {"models": False}, "serving_mode": "popularity_only"}
    with pytest.raises(RetrainError, match="could not load the new models"):
        reload_api(url, OK_COMMAND, NEW, poll_seconds=0.01)


def test_reload_fails_if_the_command_fails(fake_api: tuple[str, type[_FakeApi]]) -> None:
    url, _ = fake_api
    with pytest.raises(RetrainError, match="reload command failed"):
        reload_api(url, f'"{sys.executable}" -c "raise SystemExit(3)"', NEW)


def test_reload_is_skipped_without_a_command_or_a_running_api(
    fake_api: tuple[str, type[_FakeApi]],
) -> None:
    url, _ = fake_api
    assert not reload_api(url, "", NEW).reloaded
    nothing = reload_api("http://127.0.0.1:9", OK_COMMAND, NEW)  # port 9: nobody listens
    assert not nothing.reloaded and "No API running" in nothing.message


# ------------------------------------------------------------------ end to end


def test_retrain_runs_end_to_end_on_the_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`make retrain-sample`: every step, the gate, the promotion (no API to restart)."""
    processed = tmp_path / "processed"
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    client = MlflowClient(uri)
    for experiment in ("retrieval", "ranking", "bandit"):
        client.create_experiment(experiment, artifact_location=(tmp_path / experiment).as_uri())
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(REPO_ROOT)
    runner = CliRunner()
    data = str(REPO_ROOT / "configs" / "data.yaml")
    made = runner.invoke(
        cli_app, ["data", "--raw-dir", str(SAMPLE), "--processed-dir", str(processed),
                  "--config", data],
    )  # fmt: skip
    assert made.exit_code == 0, made.output
    sample = REPO_ROOT / "configs" / "sample"
    result = runner.invoke(
        cli_app,
        [
            "retrain",
            "--processed-dir", str(processed),
            "--data-config", data,
            "--retrieval-config", str(sample / "retrieval.yaml"),
            "--ranker-config", str(sample / "ranker.yaml"),
            "--bandit-config", str(sample / "bandit.yaml"),
            "--gate-config", str(sample / "release.yaml"),
            "--report-dir", str(tmp_path / "reports"),
            "--replay-log-dir", str(tmp_path / "logs"),
            "--api-url", "http://127.0.0.1:9",
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    report = json.loads((tmp_path / "reports" / "retrain.json").read_text())
    assert report["promoted"] is True
    assert report["reload"]["reloaded"] is False
    for name in rt.MODELS:
        staging = client.get_model_version_by_alias(name, "staging").version
        assert client.get_model_version_by_alias(name, "production").version == staging
    # Every step wrote its usual report next to retrain.json.
    for step_report in ("two_tower.json", "faiss_index.json", "ranker.json", "bandit_replay.json"):
        assert (tmp_path / "reports" / step_report).is_file()
    # A gate the new ranker can't pass (MAP@12 of at least 0.99): nothing moves.
    before = {n: client.get_model_version_by_alias(n, "production").version for n in rt.MODELS}
    sample_gate = load_gate_config(sample / "release.yaml")
    strict = GateConfig(
        sample_gate.gated_aliases,
        sample_gate.tolerance,
        {**sample_gate.rules, "ranker": GateRule("test/map_at_12", 0.99)},
    )
    assert not promote_together(uri, strict).promoted
    after = {n: client.get_model_version_by_alias(n, "production").version for n in rt.MODELS}
    assert after == before
