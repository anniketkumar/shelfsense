"""Promote a registered model version: ``make promote MODEL=ranker VERSION=3``.

The API loads every model by alias (``models:/<name>@<alias>``, see
``configs/serving.yaml``), so "promoting" version 3 of the ranker means pointing the
ranker's alias at version 3. This module does that in the MLflow registry and also
writes the version's ``promoted_at`` tag, because MLflow itself does not remember when
an alias was moved. The admin models page (``GET /v1/admin/models``) shows that time.

The API reads the aliases only when it starts, so restart it afterwards.

There is no quality check here: the release and retrain work adds an eval gate in front
of this command later.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from shelfsense.serving.models import PROMOTED_AT_TAG


class PromoteError(RuntimeError):
    """The promotion can't be done (unknown model or version)."""


@dataclass(frozen=True)
class Promotion:
    """What one promotion changed."""

    name: str
    alias: str
    version: str
    previous_version: str | None  # None if the alias did not exist before
    promoted_at: dt.datetime


def promote(
    name: str,
    version: str,
    alias: str,
    uri: str | None = None,
    now: dt.datetime | None = None,
) -> Promotion:
    """Point ``<name>@<alias>`` at ``version`` and record when that happened.

    Args:
        name: the registered model name, e.g. ``"ranker"``.
        version: the version to promote, e.g. ``"3"``.
        alias: the alias to move, e.g. ``"staging"``.
        uri: the MLflow registry. Default: ``$MLFLOW_TRACKING_URI``, else the local
            Docker server (see :func:`shelfsense.tracking.tracking_uri`).
        now: the promotion time (for tests). Default: the current UTC time.

    Raises:
        PromoteError: the model or the version does not exist.
    """
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    from shelfsense.tracking import tracking_uri

    client = MlflowClient(uri or tracking_uri())
    try:
        client.get_model_version(name, version)
    except MlflowException as error:
        raise PromoteError(f"There is no version {version} of the model '{name}'.") from error
    try:
        previous: str | None = str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException:
        previous = None
    when = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC).replace(microsecond=0)
    # Tag first: if the alias move then fails, the API still serves the old version,
    # and a stray tag on a version nobody serves does no harm.
    client.set_model_version_tag(name, version, PROMOTED_AT_TAG, when.isoformat())
    client.set_registered_model_alias(name, alias, version)
    return Promotion(name, alias, version, previous, when)
