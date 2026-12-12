"""Log a run to a real MLflow server (the one from docker/docker-compose.yml).

Skipped unless SHELFSENSE_MLFLOW_SERVER is set, for example::

    make mlflow-up
    SHELFSENSE_MLFLOW_SERVER=http://localhost:5000 uv run pytest tests/integration

CI does this in the ``mlflow-server`` job.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

from shelfsense.data.snapshot import write_raw_snapshot
from shelfsense.tracking import start_run

SERVER = os.environ.get("SHELFSENSE_MLFLOW_SERVER")

pytestmark = pytest.mark.skipif(not SERVER, reason="SHELFSENSE_MLFLOW_SERVER not set")


def test_helper_logs_a_run_with_files_to_the_server(tmp_path: Path) -> None:
    assert SERVER is not None
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "articles.csv").write_text("article_id\n0108775015\n")
    write_raw_snapshot(raw, tmp_path, ["articles.csv"])

    with start_run(
        "smoke-test", run_name="server-check", processed_dir=tmp_path, uri=SERVER
    ) as run:
        run.log_params({"seed": 1})
        run.log_metrics({"map@12": 0.5})

    client = MlflowClient(SERVER)
    stored = client.get_run(run.run_id)
    assert stored.info.status == "FINISHED"
    assert stored.data.metrics["map_at_12"] == 0.5
    assert len(stored.data.tags["git.sha"]) in (40, len("unknown"))
    # The artefact went through the server's upload endpoint, not to a local folder.
    assert stored.info.artifact_uri.startswith("mlflow-artifacts:")
    assert [f.path for f in client.list_artifacts(run.run_id, "data")] == ["data/raw_snapshot.json"]
