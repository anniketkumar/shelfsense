"""Log every training or evaluation run to MLflow, with what is needed to reproduce it.

MLflow is an experiment tracker: a small database plus a web page where each *run*
(one training or evaluation job) is a row with its settings, scores and output files.
Every script in this project logs through :func:`start_run`, so every run carries the
same facts:

=============================  ==========================================================
What                           Why
=============================  ==========================================================
params (settings)              which hyperparameters / config produced the result
metrics (scores)               the numbers to compare, e.g. ``map_at_12``
artefacts (files)              config files, the raw-data snapshot, plots, models
``git.sha`` tag                the exact code version (``git checkout <sha>`` gets it back)
``git.dirty`` tag + diff       ``true`` if there were uncommitted changes; the changes
                               themselves are saved as ``git/uncommitted.diff``
``data.raw_snapshot_sha256``   the exact raw H&M CSVs (see ``shelfsense.data.snapshot``)
``deps.uv_lock_sha256``        the exact library versions (``uv.lock``)
=============================  ==========================================================

Example::

    from shelfsense.tracking import start_run

    with start_run("baselines", run_name="popularity", params={"window_days": 7}) as run:
        scores = evaluate(recs, relevant, ks=(12,))   # {"map@12": 0.021, ...}
        run.log_metrics(scores)                       # stored as "map_at_12"
        run.log_artifact(Path("docs/experiments/popularity.png"))

Where runs go: the ``MLFLOW_TRACKING_URI`` environment variable if it is set, otherwise
the MLflow server from ``docker compose`` at ``http://localhost:5000``.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, Final

# MLflow sends anonymous usage statistics by default. Turn that off unless the user has
# chosen otherwise. This must happen before mlflow is imported.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow  # Must stay below the line above.

from shelfsense.data.ingest import DEFAULT_OUT_DIR
from shelfsense.data.snapshot import SNAPSHOT_FILE, read_raw_snapshot, sha256_file

logger = logging.getLogger(__name__)

DEFAULT_TRACKING_URI: Final = "http://localhost:5000"
UNKNOWN: Final = "unknown"

# MLflow only allows letters, digits and _ - . : / and spaces in names.
_NOT_ALLOWED_IN_NAME: Final = re.compile(r"[^\w\-.:/ ]")
# MLflow refuses a parameter value longer than this.
_MAX_PARAM_LENGTH: Final = 6000


def tracking_uri() -> str:
    """Where runs are stored: ``$MLFLOW_TRACKING_URI``, or the local Docker server."""
    return os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI


def metric_name(name: str) -> str:
    """Make a name MLflow accepts: ``map@12`` -> ``map_at_12``.

    ``shelfsense.eval.metrics.evaluate`` uses ``@`` (the usual way to write "at k"),
    which MLflow rejects. Any other character MLflow rejects becomes ``_``.
    """
    return _NOT_ALLOWED_IN_NAME.sub("_", name.replace("@", "_at_"))


def flatten_params(params: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    """Turn nested settings into flat ``"section.key": "value"`` pairs.

    MLflow params are a flat list of text values, but our configs are nested YAML, e.g.
    ``{"split": {"val_weeks": 1}}`` becomes ``{"split.val_weeks": "1"}``.
    """
    flat: dict[str, str] = {}
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(flatten_params(value, prefix=f"{name}."))
        else:
            text = str(value)
            if len(text) > _MAX_PARAM_LENGTH:
                raise ValueError(
                    f"Param {name!r} is {len(text)} characters; MLflow allows "
                    f"{_MAX_PARAM_LENGTH}. Log it as an artefact instead."
                )
            flat[metric_name(name)] = text
    return flat


@dataclass(frozen=True)
class GitInfo:
    """The code version a run used."""

    sha: str  # Full commit hash, or "unknown" outside a git checkout.
    branch: str
    dirty: bool  # True if there are uncommitted changes to tracked files.
    diff: str  # Those uncommitted changes, as a patch ("" if clean).
    root: Path | None  # Top folder of the checkout.


def _git(*args: str, cwd: Path) -> str:
    result = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True, timeout=30
    )
    return result.stdout


def git_info(cwd: Path | None = None) -> GitInfo:
    """Read the commit, branch and uncommitted changes of the checkout around ``cwd``."""
    here = cwd or Path.cwd()
    try:
        root = Path(_git("rev-parse", "--show-toplevel", cwd=here).strip())
        sha = _git("rev-parse", "HEAD", cwd=root).strip()
        branch = _git("rev-parse", "--abbrev-ref", "HEAD", cwd=root).strip()
        # Only tracked files: new untracked files (data, notebooks) don't count.
        diff = _git("diff", "HEAD", "--no-color", cwd=root)
    except (OSError, subprocess.SubprocessError):
        logger.warning("Not inside a git checkout (or git is missing): git.sha = unknown.")
        return GitInfo(sha=UNKNOWN, branch=UNKNOWN, dirty=False, diff="", root=None)
    return GitInfo(sha=sha, branch=branch, dirty=bool(diff), diff=diff, root=root)


class TrackedRun:
    """The run you are logging to. Use the ``log_*`` methods inside ``with start_run(...)``."""

    def __init__(self, active: mlflow.ActiveRun) -> None:
        self._active = active

    @property
    def run_id(self) -> str:
        """MLflow's id for this run (also shown in the web UI)."""
        return str(self._active.info.run_id)

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Record settings. Nested dicts are flattened to ``"a.b"`` names."""
        mlflow.log_params(flatten_params(params))

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        """Record scores. ``step`` is for per-epoch curves (epoch number)."""
        mlflow.log_metrics({metric_name(k): float(v) for k, v in metrics.items()}, step=step)

    def log_artifact(self, path: Path, folder: str | None = None) -> None:
        """Copy a file (or a whole folder) into the run's artefacts."""
        if path.is_dir():
            mlflow.log_artifacts(str(path), artifact_path=folder)
        else:
            mlflow.log_artifact(str(path), artifact_path=folder)

    def log_dict(self, data: Mapping[str, Any], name: str) -> None:
        """Save a dict as a JSON or YAML artefact (picked from ``name``'s extension)."""
        mlflow.log_dict(dict(data), name)

    def set_tags(self, tags: Mapping[str, str]) -> None:
        """Add labels you can filter runs by in the web UI."""
        mlflow.set_tags(dict(tags))


@contextmanager
def start_run(
    experiment: str,
    *,
    run_name: str | None = None,
    params: Mapping[str, Any] | None = None,
    processed_dir: Path = DEFAULT_OUT_DIR,
    config_files: Sequence[Path] = (),
    tags: Mapping[str, str] | None = None,
    uri: str | None = None,
) -> Iterator[TrackedRun]:
    """Start an MLflow run that records the code, data and library versions.

    Args:
        experiment: Group of related runs, e.g. ``"baselines"``. Created if new.
        run_name: Label for this run in the web UI, e.g. ``"popularity-7d"``.
        params: Settings to record (nested dicts are fine).
        processed_dir: The folder the run's data came from. Its ``raw_snapshot.json``
            gives the raw-data hash; the run fails early if the file is missing.
        config_files: Files (e.g. ``configs/data.yaml``) to save with the run.
        tags: Extra labels.
        uri: Where to store the run. Default: :func:`tracking_uri`.

    The run is marked FINISHED when the ``with`` block ends, or FAILED if it raises.
    """
    # Check everything that can fail *before* the run exists, so a mistake doesn't
    # leave a half-empty run behind.
    snapshot = read_raw_snapshot(processed_dir)
    missing = [str(p) for p in config_files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Config file(s) not found: {missing}")
    git = git_info()
    if git.dirty:
        logger.warning(
            "Uncommitted changes: the run records them as git/uncommitted.diff, but "
            "commit first if you want a clean, reproducible run."
        )
    lock = (git.root / "uv.lock") if git.root else None

    run_tags = {
        "git.sha": git.sha,
        "git.branch": git.branch,
        "git.dirty": str(git.dirty).lower(),
        # MLflow's own tag for the code version; the web UI shows it as "Source".
        "mlflow.source.git.commit": git.sha,
        "data.raw_snapshot_sha256": snapshot.snapshot_sha256,
        "data.processed_dir": str(processed_dir),
        "deps.uv_lock_sha256": sha256_file(lock) if lock and lock.is_file() else UNKNOWN,
        "shelfsense.version": version("shelfsense"),
        **(tags or {}),
    }

    mlflow.set_tracking_uri(uri or tracking_uri())
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name, tags=run_tags) as active:
        run = TrackedRun(active)
        logger.info(
            "MLflow run %s (%s) in experiment %r at %s",
            run.run_id,
            run_name or "unnamed",
            experiment,
            mlflow.get_tracking_uri(),
        )
        if params:
            run.log_params(params)
        run.log_artifact(processed_dir / SNAPSHOT_FILE, folder="data")
        for config in config_files:
            run.log_artifact(config, folder="config")
        if git.dirty:
            mlflow.log_text(git.diff, "git/uncommitted.diff")
        yield run
