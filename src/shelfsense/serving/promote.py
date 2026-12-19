"""Promote a registered model version: ``make promote MODEL=ranker VERSION=3``.

The API loads every model by alias (``models:/<name>@<alias>``, see
``configs/serving.yaml``), so "promoting" version 3 of the ranker means pointing the
ranker's alias at version 3. This module does that in the MLflow registry and also
writes the version's ``promoted_at`` tag, because MLflow itself does not remember when
an alias was moved. The admin models page (``GET /v1/admin/models``) shows that time.

The API reads the aliases only when it starts, so restart it afterwards.

**Eval gate.** Moving an alias that the API serves in production (``gated_aliases`` in
``configs/release.yaml``) only works if the version passes :func:`check_gate`: its test
score, logged in MLflow by the run that trained it, must beat the model's baseline and
must not be lower than the score of the version the alias points at now. ``make
eval-check`` runs the same check without moving anything.

**Rollback.** Each promotion writes ``<alias>_previous_version`` on the new version, so
``make rollback MODEL=ranker`` can point the alias back at the version it replaced. A
rollback skips the gate: the old version already passed it, and a rollback must work
fast when the new version misbehaves.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import yaml

from shelfsense.serving.models import PROMOTED_AT_TAG

if TYPE_CHECKING:
    from mlflow.tracking import MlflowClient

DEFAULT_GATE_CONFIG: Final = Path("configs/release.yaml")


def previous_version_tag(alias: str) -> str:
    """The version tag that remembers what ``alias`` pointed at before this version."""
    return f"{alias}_previous_version"


class PromoteError(RuntimeError):
    """The promotion can't be done (unknown model or version, or a failed gate)."""


# ------------------------------------------------------------------ eval gate


@dataclass(frozen=True)
class GateRule:
    """One model's check: which logged test metric, and the baseline it must reach."""

    metric: str  # may contain {tag_name}, filled from the version's tags
    minimum: float | None = None


@dataclass(frozen=True)
class GateConfig:
    """``configs/release.yaml``."""

    gated_aliases: tuple[str, ...] = ("production",)
    tolerance: float = 0.01
    rules: Mapping[str, GateRule] = field(default_factory=dict)


def load_gate_config(path: Path = DEFAULT_GATE_CONFIG) -> GateConfig:
    """Read and check the eval gate settings."""
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("models"), dict):
        raise PromoteError(f"{path}: needs a 'models:' section")
    aliases = raw.get("gated_aliases", ["production"])
    if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
        raise PromoteError(f"{path}: gated_aliases must be a list of alias names")
    tolerance = raw.get("tolerance", 0.01)
    if isinstance(tolerance, bool) or not isinstance(tolerance, int | float):
        raise PromoteError(f"{path}: tolerance must be a number")
    if not 0 <= tolerance < 1:
        raise PromoteError(f"{path}: tolerance must be at least 0 and below 1")
    rules: dict[str, GateRule] = {}
    for name, rule in raw["models"].items():
        if not isinstance(rule, dict) or not isinstance(rule.get("metric"), str):
            raise PromoteError(f"{path}: models.{name} needs a 'metric'")
        if set(rule) - {"metric", "min"}:
            raise PromoteError(f"{path}: models.{name} takes only 'metric' and 'min'")
        minimum = rule.get("min")
        if minimum is not None and (
            isinstance(minimum, bool) or not isinstance(minimum, int | float)
        ):
            raise PromoteError(f"{path}: models.{name}.min must be a number")
        rules[str(name)] = GateRule(rule["metric"], None if minimum is None else float(minimum))
    return GateConfig(tuple(aliases), float(tolerance), rules)


@dataclass(frozen=True)
class GateResult:
    """What the eval gate found for one model version."""

    name: str
    version: str
    alias: str
    metric: str
    value: float | None
    minimum: float | None
    current_version: str | None  # what the alias points at now (None: nothing yet)
    current_value: float | None
    reasons: tuple[str, ...]  # why it failed; empty if it passed

    @property
    def passed(self) -> bool:
        return not self.reasons

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.name,
            "version": self.version,
            "alias": self.alias,
            "metric": self.metric,
            "value": self.value,
            "min": self.minimum,
            "current_version": self.current_version,
            "current_value": self.current_value,
            "passed": self.passed,
            "reasons": list(self.reasons),
        }


def _alias_version(client: MlflowClient, name: str, alias: str) -> str | None:
    from mlflow.exceptions import MlflowException

    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def _test_score(
    client: MlflowClient, name: str, version: str, metric: str
) -> tuple[str, float | None]:
    """The metric's name (tags filled in) and its value on the version's training run."""
    model_version = client.get_model_version(name, version)
    try:
        filled = metric.format_map(dict(model_version.tags))
    except KeyError:  # the version lacks a tag the metric name needs
        return metric, None
    if not model_version.run_id:
        return filled, None
    value = client.get_run(model_version.run_id).data.metrics.get(filled)
    return filled, None if value is None else float(value)


def check_gate(
    client: MlflowClient, name: str, version: str, alias: str, gate: GateConfig
) -> GateResult:
    """Check whether ``version`` of ``name`` may take ``alias``.

    Two rules, both on the test score that the version's training run logged:

    1. it reaches the model's baseline (``min`` in the config), if it has one;
    2. it is not lower than the score of the version ``alias`` points at now, minus
       ``tolerance`` (a share of that score, so seed-to-seed noise does not block).
    """
    rule = gate.rules.get(name)
    if rule is None:
        return GateResult(
            name, version, alias, "", None, None, None, None,
            (f"configs/release.yaml has no eval check for '{name}'",),
        )  # fmt: skip
    metric, value = _test_score(client, name, version, rule.metric)
    reasons: list[str] = []
    if value is None:
        reasons.append(f"version {version} has no '{metric}' in its MLflow run")
    elif rule.minimum is not None and value < rule.minimum:
        reasons.append(f"{metric} {value:.5f} is below the baseline {rule.minimum:.5f}")
    current = _alias_version(client, name, alias)
    current_value: float | None = None
    if current is not None and current != version:
        _, current_value = _test_score(client, name, current, rule.metric)
        floor = None if current_value is None else current_value * (1 - gate.tolerance)
        if value is not None and floor is not None and value < floor:
            reasons.append(
                f"{metric} {value:.5f} is lower than {name}@{alias} (version {current}): "
                f"{current_value:.5f}"
            )
    return GateResult(
        name, version, alias, metric, value, rule.minimum, current, current_value,
        tuple(reasons),
    )  # fmt: skip


# ------------------------------------------------------------------ promote / rollback


@dataclass(frozen=True)
class Promotion:
    """What one promotion changed."""

    name: str
    alias: str
    version: str
    previous_version: str | None  # None if the alias did not exist before
    promoted_at: dt.datetime
    gate: GateResult | None = None  # None: the alias is not gated


def promote(
    name: str,
    version: str,
    alias: str,
    uri: str | None = None,
    now: dt.datetime | None = None,
    gate: GateConfig | None = None,
) -> Promotion:
    """Point ``<name>@<alias>`` at ``version`` and record when that happened.

    Args:
        name: the registered model name, e.g. ``"ranker"``.
        version: the version to promote, e.g. ``"3"``.
        alias: the alias to move, e.g. ``"staging"``.
        uri: the MLflow registry. Default: ``$MLFLOW_TRACKING_URI``, else the local
            Docker server (see :func:`shelfsense.tracking.tracking_uri`).
        now: the promotion time (for tests). Default: the current UTC time.
        gate: the eval gate settings. If ``alias`` is one of its gated aliases, the
            version must pass :func:`check_gate` first. ``None``: no check.

    Raises:
        PromoteError: the model or the version does not exist, or the gate failed
            (then nothing changes).
    """
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    from shelfsense.tracking import tracking_uri

    client = MlflowClient(uri or tracking_uri())
    try:
        client.get_model_version(name, version)
    except MlflowException as error:
        raise PromoteError(f"There is no version {version} of the model '{name}'.") from error
    result: GateResult | None = None
    if gate is not None and alias in gate.gated_aliases:
        result = check_gate(client, name, version, alias, gate)
        if not result.passed:
            raise PromoteError(
                f"{name} version {version} did not pass the eval gate for @{alias}: "
                + "; ".join(result.reasons)
            )
    previous = _alias_version(client, name, alias)
    when = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC).replace(microsecond=0)
    # Tags first: if the alias move then fails, the API still serves the old version,
    # and a stray tag on a version nobody serves does no harm.
    client.set_model_version_tag(name, version, PROMOTED_AT_TAG, when.isoformat())
    if previous is not None and previous != version:
        client.set_model_version_tag(name, version, previous_version_tag(alias), previous)
    client.set_registered_model_alias(name, alias, version)
    return Promotion(name, alias, version, previous, when, result)


def rollback(
    name: str, alias: str, uri: str | None = None, now: dt.datetime | None = None
) -> Promotion:
    """Point ``<name>@<alias>`` back at the version it pointed at before the last promotion.

    The version to go back to is the current version's ``<alias>_previous_version`` tag,
    written by :func:`promote`. No eval gate: that version already passed it.

    Raises:
        PromoteError: the model has no such alias, or nothing to roll back to.
    """
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    from shelfsense.tracking import tracking_uri

    client = MlflowClient(uri or tracking_uri())
    try:
        client.get_registered_model(name)
    except MlflowException as error:
        raise PromoteError(f"There is no model called '{name}'.") from error
    current = _alias_version(client, name, alias)
    if current is None:
        raise PromoteError(f"{name}@{alias} does not exist, so there is nothing to roll back.")
    target = client.get_model_version(name, current).tags.get(previous_version_tag(alias))
    if not target:
        raise PromoteError(
            f"{name}@{alias} (version {current}) has no earlier version to go back to: "
            "it was the first one promoted to this alias."
        )
    try:
        client.get_model_version(name, target)
    except MlflowException as error:
        raise PromoteError(f"The earlier version {target} of '{name}' is gone.") from error
    when = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC).replace(microsecond=0)
    client.set_model_version_tag(name, target, PROMOTED_AT_TAG, when.isoformat())
    client.set_registered_model_alias(name, alias, target)
    return Promotion(name, alias, target, current, when)
