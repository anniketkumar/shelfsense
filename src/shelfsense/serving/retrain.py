"""Retrain every model with one command: ``make retrain``.

The training commands (``make train-retriever``, ``make train-ranker`` and so on) each
register a new model version as ``@staging``. ``make retrain`` runs them all in order
(see :data:`STEPS` and ``shelfsense retrain`` in ``cli.py``) and then uses this module to
decide whether the new versions reach customers:

1. **They load and fit together.** The API refuses to start when the ranker was trained
   on another retriever version (``serving/models.py``), so the three new ``@staging``
   versions are loaded exactly as the API would load them before anything moves.
2. **Eval gate.** Each new version must pass :func:`~shelfsense.serving.promote.check_gate`
   for ``@production``: beat its baseline and not score lower than the version it would
   replace (``configs/release.yaml``).
3. **All or nothing.** The three models belong together, so they are promoted together:
   if one fails the gate, none moves and the API keeps the models it has.
4. **Reload.** The API reads the aliases only when it starts, so after a promotion
   :func:`reload_api` restarts it (``docker compose restart api`` by default), waits
   until it is ready and checks, on ``/metrics``, that it serves the new versions.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from shelfsense.serving.promote import GateConfig, GateResult, check_gate, promote

if TYPE_CHECKING:
    from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)

# The training steps of `make retrain`, in order (the names of their `shelfsense` commands).
STEPS: Final = (
    "features",
    "train-retriever",
    "build-index",
    "ranker-dataset",
    "train-ranker",
    "calibrate-ranker",
    "bandit-replay",
)

# The registered models, in the order they are promoted. Each one is made from the
# ones before it (the ranker from the retriever's candidates, and so on).
MODELS: Final = ("retriever", "ranker", "bandit-policy")


class RetrainError(RuntimeError):
    """A step of the retrain failed (not a refusal by the eval gate)."""


# ------------------------------------------------------------------ promotion


@dataclass(frozen=True)
class Decision:
    """What the eval gate decided for the newly trained versions."""

    source: str  # the alias training wrote, e.g. "staging"
    target: str  # the alias the API serves, e.g. "production"
    versions: Mapping[str, str]  # model name -> the new version
    previous: Mapping[str, str | None]  # model name -> what `target` pointed at before
    results: Sequence[GateResult]
    promoted: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_alias": self.source,
            "target_alias": self.target,
            "promoted": self.promoted,
            "versions": dict(self.versions),
            "previous_versions": dict(self.previous),
            "gate": [r.to_dict() for r in self.results],
        }


def _alias_version(client: MlflowClient, name: str, alias: str) -> str | None:
    from mlflow.exceptions import MlflowException

    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def promote_together(
    uri: str,
    gate: GateConfig,
    source: str = "staging",
    target: str = "production",
    models: Sequence[str] = MODELS,
    check_fit: Callable[[str], None] | None = None,
    now: dt.datetime | None = None,
) -> Decision:
    """Promote every model's ``@source`` version to ``@target``, or none of them.

    Args:
        uri: the MLflow registry.
        gate: the eval gate settings (``configs/release.yaml``).
        source: the alias the training steps wrote.
        target: the alias the API serves.
        models: the registered models that belong together.
        check_fit: called with ``source`` before the gate; raises if the new versions
            can't be served together (see :func:`check_models_load`). ``None``: skip.
        now: the promotion time (for tests).

    Returns:
        The gate's results and whether the versions were promoted. A refusal by the gate
        is a normal outcome, not an error: nothing moves.

    Raises:
        RetrainError: a model has no ``@source`` version, the new versions don't fit
            together, or moving an alias failed (the ones already moved are put back).
    """
    from mlflow.tracking import MlflowClient

    client = MlflowClient(uri)
    versions: dict[str, str] = {}
    for name in models:
        version = _alias_version(client, name, source)
        if version is None:
            raise RetrainError(f"{name}@{source} does not exist: did its training step run?")
        versions[name] = version
    if check_fit is not None:
        check_fit(source)
    results = [check_gate(client, name, versions[name], target, gate) for name in models]
    previous = {name: _alias_version(client, name, target) for name in models}
    if not all(r.passed for r in results):
        return Decision(source, target, versions, previous, results, promoted=False)
    when = (now or dt.datetime.now(dt.UTC)).replace(microsecond=0)
    moved: list[str] = []
    for name in models:
        try:
            # No gate here: it was just checked above, on the same versions.
            promote(name, versions[name], target, uri=uri, now=when)
        except Exception as error:  # PromoteError, or MLflow failing half-way
            for done in moved:  # put the aliases back, so the three still fit together
                old = previous[done]
                if old is None:
                    client.delete_registered_model_alias(done, target)
                else:
                    client.set_registered_model_alias(done, target, old)
            raise RetrainError(
                f"Promoting {name} failed, so the aliases were put back: {error}"
            ) from error
        moved.append(name)
    return Decision(source, target, versions, previous, results, promoted=True)


def check_models_load(uri: str, serving_config: Path) -> Callable[[str], None]:
    """A ``check_fit`` that loads the three models from ``alias`` as the API would.

    That catches, before anything moves, every reason the API would refuse to start
    with them: a missing FAISS index or calibration, or versions that don't fit together.
    """

    def check(alias: str) -> None:
        from dataclasses import replace

        from shelfsense.serving.models import (
            ModelLoadError,
            ModelRef,
            load_models,
            load_serving_config,
            warm_up,
        )

        config = load_serving_config(serving_config)
        config = replace(
            config,
            retriever=ModelRef(config.retriever.name, alias),
            ranker=ModelRef(config.ranker.name, alias),
            bandit_policy=ModelRef(config.bandit_policy.name, alias),
        )
        try:
            warm_up(load_models(config, uri=uri), config.warm_up_candidates)
        except ModelLoadError as error:
            raise RetrainError(f"The new @{alias} models can't be served: {error}") from error
        logger.info("The new @%s models load and fit together.", alias)

    return check


# ------------------------------------------------------------------ reload


@dataclass(frozen=True)
class ReloadResult:
    """What :func:`reload_api` did."""

    reloaded: bool
    message: str
    serving: Mapping[str, str] = field(default_factory=dict)  # model -> version on /metrics

    def to_dict(self) -> dict[str, Any]:
        return {"reloaded": self.reloaded, "message": self.message, "serving": dict(self.serving)}


_VERSION_LINE = re.compile(
    r'^shelfsense_model_version\{(?=[^}]*model="(?P<model>[^"]+)")'
    r'(?=[^}]*version="(?P<version>[^"]+)")[^}]*\}\s+(?P<value>\S+)'
)


def served_versions(metrics_text: str) -> dict[str, str]:
    """Model -> version from the API's ``shelfsense_model_version`` gauge."""
    found: dict[str, str] = {}
    for line in metrics_text.splitlines():
        match = _VERSION_LINE.match(line)
        if match and float(match["value"]) > 0:
            found[match["model"]] = match["version"]
    return found


def _get(url: str, timeout: float) -> tuple[int, str]:
    """Status code and body of a GET; raises OSError if nothing answers."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return int(response.status), response.read().decode("utf-8")
    except urllib.error.HTTPError as error:  # 4xx/5xx still means "something answered"
        return int(error.code), error.read().decode("utf-8", "replace")


def reload_api(
    api_url: str,
    command: str,
    expected: Mapping[str, str],
    wait_seconds: float = 180.0,
    poll_seconds: float = 2.0,
) -> ReloadResult:
    """Restart the running API with ``command`` and check it serves ``expected``.

    Args:
        api_url: where the API answers, e.g. ``http://localhost:8000``.
        command: the restart command, e.g. ``docker compose -f docker/docker-compose.yml
            restart api``. Empty: don't restart.
        expected: model name -> the version it must serve afterwards.
        wait_seconds: how long the API may take to load the models again.
        poll_seconds: time between two ``/ready`` checks.

    Returns:
        ``reloaded=False`` with the reason when there is nothing to restart (no command,
        or no API running at ``api_url``: it loads the new versions when it next starts).

    Raises:
        RetrainError: the command failed, the API did not get ready in time, or it serves
            other versions than ``expected``.
    """
    base = api_url.rstrip("/")
    if not command.strip():
        return ReloadResult(False, "No reload command: restart the API yourself to serve them.")
    try:
        _get(f"{base}/health", timeout=5)
    except OSError:
        return ReloadResult(
            False, f"No API running at {base}: it loads the new versions when it next starts."
        )
    logger.info("Restarting the API: %s", command)
    try:
        subprocess.run(shlex.split(command, posix=os.name != "nt"), check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise RetrainError(
            f"The reload command failed ({error}). The new versions are promoted: restart "
            "the API yourself."
        ) from error
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            status, body = _get(f"{base}/ready", timeout=5)
            if status == 200:
                ready = json.loads(body)
                if not ready.get("checks", {}).get("models"):
                    raise RetrainError(
                        "The API restarted but could not load the new models "
                        f"(serving_mode {ready.get('serving_mode')}). Roll back with "
                        "`make rollback MODEL=<name>` for each model, then restart it."
                    )
                break
        except OSError:
            pass  # still restarting
        if time.monotonic() > deadline:
            raise RetrainError(f"The API at {base} was not ready after {wait_seconds:.0f} s.")
        time.sleep(poll_seconds)
    _, metrics_text = _get(f"{base}/metrics", timeout=10)
    serving = served_versions(metrics_text)
    wrong = {m: v for m, v in expected.items() if serving.get(m) != v}
    if wrong:
        raise RetrainError(
            "The API restarted but does not serve the new versions: wanted "
            + ", ".join(f"{m} {v}" for m, v in wrong.items())
            + f"; it serves {serving or 'nothing'}."
        )
    return ReloadResult(True, "The API restarted and serves the new versions.", serving)
