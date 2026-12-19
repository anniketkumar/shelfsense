"""Load the models the API needs from the MLflow Model Registry, then warm them up.

The API never reads a model from a file path. It asks MLflow for
``models:/<name>@<alias>`` (names and aliases in ``configs/serving.yaml``), so promoting
or rolling back a model means moving an alias in MLflow and restarting the API.

What :func:`load_models` loads, in this order::

    retriever@production     two-tower model + encoder.json (customer -> vector)
      + its FAISS index      tag faiss_index_uri (vector -> nearest articles)
    ranker@production        LightGBM booster + ranker_features.json
      + its calibration      tag calibration_uri (raw score -> "will buy" probability)
    bandit-policy@production frozen LinUCB policy (policy.json)

Then it checks that the four were made for each other: the index and the calibration
already refuse another version (their own loaders check it), and here the ranker and the
bandit policy must name the same retriever (and ranker) versions that were loaded. A
policy learnt on another ranker's probabilities would choose with the wrong numbers.

:func:`warm_up` then sends one made-up request through every model. It proves the
shapes fit (for example, the bandit expects vectors as long as the retriever makes) and
makes PyTorch, FAISS and LightGBM do their slow first-call setup now, not on the first
real customer. The API reports "ready" only after both steps worked.
"""

from __future__ import annotations

import datetime as dt
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import yaml

if TYPE_CHECKING:
    import lightgbm as lgb

    from shelfsense.bandit.policies import BanditPolicy
    from shelfsense.ranking.calibrate import Calibration
    from shelfsense.ranking.train import FeatureSpec
    from shelfsense.retrieval.encoding import FeatureEncoder
    from shelfsense.retrieval.model import TwoTowerModel

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Final = Path("configs/serving.yaml")
# Optional model version tag: when the version got its alias (see RegistryEntry).
PROMOTED_AT_TAG: Final = "promoted_at"


class ModelLoadError(RuntimeError):
    """A model could not be loaded, or the loaded models do not fit together."""


# ------------------------------------------------------------------ settings


@dataclass(frozen=True)
class ModelRef:
    """One registered model: ``models:/<name>@<alias>``."""

    name: str
    alias: str

    def __str__(self) -> str:
        return f"{self.name}@{self.alias}"


@dataclass(frozen=True)
class RecommendSettings:
    """``recommend:`` in ``configs/serving.yaml``: how ``POST /v1/recommend`` runs."""

    # Candidates the retriever hands to the ranker. Must be the ``n_candidates`` the
    # ranker was trained with (``configs/ranker.yaml``, ``dataset:``), because the
    # ranker reads each candidate's place in that list (``tt_rank``).
    n_candidates: int = 200
    # The whole request must finish within this, or a popular list is served instead.
    timeout_ms: float = 80.0
    # Redis must answer within this, or it counts as down for that request.
    redis_timeout_ms: float = 20.0
    # How often to try again to read Redis / MySQL at startup while they are unreachable.
    retry_seconds: float = 5.0

    def __post_init__(self) -> None:
        if not isinstance(self.n_candidates, int) or self.n_candidates < 1:
            raise ModelLoadError("recommend.n_candidates must be a whole number of at least 1")
        for name in ("timeout_ms", "redis_timeout_ms", "retry_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
                raise ModelLoadError(f"recommend.{name} must be a number above 0")


@dataclass(frozen=True)
class FeatureStoreSettings:
    """``feature_store:`` in ``configs/serving.yaml``: what ``make load-redis`` writes."""

    # Which feature snapshot (``make features``) to serve: ``test`` is the newest.
    snapshot: str = "test"
    # The popular list: best sellers of the last N days before the snapshot's last day.
    popular_window_days: int = 14
    popular_items: int = 200
    # Per customer, only this many of their most recently bought articles are kept for
    # the "bought this article before" features.
    max_history_items: int = 100
    # Customers written to Redis per round trip.
    batch_size: int = 5000

    def __post_init__(self) -> None:
        for name in ("popular_window_days", "popular_items", "max_history_items", "batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ModelLoadError(f"feature_store.{name} must be a whole number of at least 1")


@dataclass(frozen=True)
class FeedbackSettings:
    """``feedback:`` in ``configs/serving.yaml``: how ``POST /v1/feedback`` learns."""

    # How long a served list is remembered in Redis, so feedback on it can find it.
    # Feedback arriving later is answered 404 and not learnt.
    impression_ttl_hours: float = 24.0
    # How often the live bandit parameters are copied to Redis, and the reward log
    # buffer written to disk (seconds). Both also happen once at shutdown.
    save_seconds: float = 5.0
    # Folder of the reward log (Parquet parts, one row per feedback call).
    reward_log_dir: str = "data/logs/rewards"
    # Rows kept in memory before a reward log part is written early.
    flush_rows: int = 1000
    # Reward of each storefront event type, used by ``POST /v1/events``.
    click_reward: float = 0.2
    add_to_cart_reward: float = 1.0

    def __post_init__(self) -> None:
        for name in ("impression_ttl_hours", "save_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
                raise ModelLoadError(f"feedback.{name} must be a number above 0")
        rows = self.flush_rows
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
            raise ModelLoadError("feedback.flush_rows must be a whole number of at least 1")
        if not isinstance(self.reward_log_dir, str) or not self.reward_log_dir:
            raise ModelLoadError("feedback.reward_log_dir must be a folder path")
        for name in ("click_reward", "add_to_cart_reward"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ModelLoadError(f"feedback.{name} must be a number between 0 and 1")
            if not 0 <= value <= 1:
                raise ModelLoadError(f"feedback.{name} must be a number between 0 and 1")


@dataclass(frozen=True)
class LogSettings:
    """``logs:`` in ``configs/serving.yaml``: how impressions and events are written to
    MySQL (``serving/log_writer.py``)."""

    # Write the waiting rows at least this often (seconds).
    flush_seconds: float = 1.0
    # ... or as soon as this many rows are waiting.
    batch_rows: int = 1000
    # More rows than this waiting (MySQL down for a long time): new rows are dropped.
    max_pending_rows: int = 500_000
    # After a failed write, wait this long before trying again (seconds).
    retry_seconds: float = 2.0
    # At shutdown, keep trying to write what is left for up to this long (seconds).
    shutdown_seconds: float = 5.0

    def __post_init__(self) -> None:
        for name in ("flush_seconds", "retry_seconds", "shutdown_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
                raise ModelLoadError(f"logs.{name} must be a number above 0")
        for name in ("batch_rows", "max_pending_rows"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ModelLoadError(f"logs.{name} must be a whole number of at least 1")
        if self.max_pending_rows < self.batch_rows:
            raise ModelLoadError("logs.max_pending_rows must be at least logs.batch_rows")


@dataclass(frozen=True)
class CatalogueSettings:
    """``catalogue:`` in ``configs/serving.yaml``: the product and demo-customer routes
    (``serving/catalogue.py``)."""

    # A MySQL query that takes longer than this is given up and answered 503, so a stuck
    # database can't keep storefront pages waiting (milliseconds).
    timeout_ms: float = 2000.0

    def __post_init__(self) -> None:
        value = self.timeout_ms
        if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
            raise ModelLoadError("catalogue.timeout_ms must be a number above 0")


@dataclass(frozen=True)
class AdminSettings:
    """``admin:`` in ``configs/serving.yaml``: the admin console's routes
    (``serving/admin.py``)."""

    # The KPIs of a window are kept and handed out again for this long; after that, the
    # next request starts a fresh count in the background (seconds).
    refresh_seconds: float = 60.0
    # How long a request waits for MySQL when there is no earlier answer to give, before
    # answering 503 (milliseconds). Also the limit for the experiments query.
    timeout_ms: float = 2000.0
    # How many recent /v1/recommend times are kept for the p95 latency.
    latency_samples: int = 100_000

    def __post_init__(self) -> None:
        for name in ("refresh_seconds", "timeout_ms"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
                raise ModelLoadError(f"admin.{name} must be a number above 0")
        n = self.latency_samples
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ModelLoadError("admin.latency_samples must be a whole number of at least 1")


@dataclass(frozen=True)
class SecuritySettings:
    """``security:`` in ``configs/serving.yaml``: the rate limits and the request size
    limit (``serving/security.py``)."""

    # Requests per second each API key may make, on average, and how many it may make in
    # a quick burst on top of that (the "bucket size").
    requests_per_second: float = 100.0
    burst: int = 200
    # The same for the admin key (the admin console asks a few times a minute).
    admin_requests_per_second: float = 5.0
    admin_burst: int = 20
    # Wrong or missing keys one client address may send per minute before it gets 429.
    failed_keys_per_minute: int = 10
    # How many client addresses the failed-key counter remembers at most.
    max_tracked_clients: int = 10_000
    # Largest request body accepted, in bytes; a bigger one gets 413.
    max_body_bytes: int = 65_536

    def __post_init__(self) -> None:
        for name in ("requests_per_second", "admin_requests_per_second"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
                raise ModelLoadError(f"security.{name} must be a number above 0")
        for name in (
            "burst",
            "admin_burst",
            "failed_keys_per_minute",
            "max_tracked_clients",
            "max_body_bytes",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ModelLoadError(f"security.{name} must be a whole number of at least 1")


@dataclass(frozen=True)
class ServingConfig:
    """``configs/serving.yaml``."""

    retriever: ModelRef = ModelRef("retriever", "production")
    ranker: ModelRef = ModelRef("ranker", "production")
    bandit_policy: ModelRef = ModelRef("bandit-policy", "production")
    warm_up_candidates: int = 10
    recommend: RecommendSettings = RecommendSettings()
    feature_store: FeatureStoreSettings = FeatureStoreSettings()
    feedback: FeedbackSettings = FeedbackSettings()
    logs: LogSettings = LogSettings()
    catalogue: CatalogueSettings = CatalogueSettings()
    admin: AdminSettings = AdminSettings()
    security: SecuritySettings = SecuritySettings()

    def __post_init__(self) -> None:
        n = self.warm_up_candidates
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ModelLoadError("warm_up_candidates must be a whole number of at least 1")


def _section(document: Mapping[str, Any], name: str, kind: type[Any], path: Path) -> Any:
    """One optional settings section; unknown keys are an error (catches typos)."""
    raw = document.get(name) or {}
    if not isinstance(raw, dict):
        raise ModelLoadError(f"{path}: '{name}:' must be a mapping")
    known = {f.name for f in fields(kind)}
    unknown = set(raw) - known
    if unknown:
        raise ModelLoadError(f"{path}: unknown {name} setting(s): {sorted(unknown)}")
    return kind(**raw)


def load_serving_config(path: Path = DEFAULT_CONFIG) -> ServingConfig:
    """Read ``configs/serving.yaml`` (run the API from the repository root)."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run from the repository root.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    sections = {
        "models",
        "warm_up_candidates",
        "recommend",
        "feature_store",
        "feedback",
        "logs",
        "catalogue",
        "admin",
        "security",
    }
    unknown = set(document) - sections
    if unknown:
        raise ModelLoadError(f"Unknown serving setting(s): {sorted(unknown)}")
    models = document.get("models") or {}
    if not isinstance(models, dict):
        raise ModelLoadError(f"{path}: 'models:' must be a mapping")
    expected = {"retriever", "ranker", "bandit_policy"}
    if set(models) != expected:
        raise ModelLoadError(f"{path}: 'models:' needs exactly {sorted(expected)}")
    refs = {}
    for key, value in models.items():
        if not isinstance(value, dict) or set(value) != {"name", "alias"}:
            raise ModelLoadError(f"{path}: models.{key} needs exactly 'name' and 'alias'")
        refs[key] = ModelRef(str(value["name"]), str(value["alias"]))
    return ServingConfig(
        **refs,
        warm_up_candidates=document.get("warm_up_candidates", 10),
        recommend=_section(document, "recommend", RecommendSettings, path),
        feature_store=_section(document, "feature_store", FeatureStoreSettings, path),
        feedback=_section(document, "feedback", FeedbackSettings, path),
        logs=_section(document, "logs", LogSettings, path),
        catalogue=_section(document, "catalogue", CatalogueSettings, path),
        admin=_section(document, "admin", AdminSettings, path),
        security=_section(document, "security", SecuritySettings, path),
    )


# ------------------------------------------------------------------ what gets loaded


@dataclass(frozen=True)
class RegistryEntry:
    """Which registered version of one model the API loaded, for ``GET /v1/admin/models``.

    ``promoted_at`` is when that version got its alias. MLflow does not keep the time an
    alias was moved, so it is the version's ``promoted_at`` tag (an ISO 8601 time) if
    the version has one, otherwise the time the version was registered. Today every
    version gets its alias in the same run that registers it, so the two are the same.
    """

    name: str  # what the model does: "retriever", "ranker" or "bandit-policy"
    version: str
    alias: str
    promoted_at: dt.datetime


@dataclass(frozen=True)
class LoadedModels:
    """Everything the recommend endpoint needs, loaded once at startup.

    Attributes:
        retriever: the two-tower model (CPU, eval mode).
        encoder: turns customer / article feature rows into the retriever's input.
        index: the FAISS index of every article vector.
        article_ids: the article id of each index row (row ``i`` = ``article_ids[i]``).
        ranker: the LightGBM booster.
        ranker_features: which columns the ranker reads, in which order.
        calibration: ranker raw score -> calibrated probability.
        policy: the frozen bandit policy that picks the final slate.
        policy_state: the saved policy (settings, versions it was learnt with).
        versions: model name -> registry version that was loaded, e.g. ``{"ranker": "2"}``.
        registry: version, alias and promotion time of each loaded model (for the admin
            console; empty in tests that build models by hand).
    """

    retriever: TwoTowerModel
    encoder: FeatureEncoder
    index: Any
    article_ids: tuple[str, ...]
    ranker: lgb.Booster
    ranker_features: FeatureSpec
    calibration: Calibration
    policy: BanditPolicy
    policy_state: dict[str, Any]
    versions: dict[str, str]
    registry: tuple[RegistryEntry, ...] = ()


def _version_of(ref: ModelRef) -> str:
    """The version number that ``<name>@<alias>`` points to right now."""
    from mlflow.tracking import MlflowClient

    return str(MlflowClient().get_model_version_by_alias(ref.name, ref.alias).version)


def _registry_entry(role: str, ref: ModelRef, version: str) -> RegistryEntry:
    """Read when ``version`` of ``ref`` was promoted (see :class:`RegistryEntry`)."""
    from mlflow.tracking import MlflowClient

    found = MlflowClient().get_model_version(ref.name, version)
    tagged = (found.tags or {}).get(PROMOTED_AT_TAG)
    if tagged:
        promoted_at = dt.datetime.fromisoformat(tagged)
        if promoted_at.tzinfo is None:
            promoted_at = promoted_at.replace(tzinfo=dt.UTC)
    else:
        promoted_at = dt.datetime.fromtimestamp(found.creation_timestamp / 1000, tz=dt.UTC)
    return RegistryEntry(name=role, version=version, alias=ref.alias, promoted_at=promoted_at)


def _step(what: str, ref: ModelRef, load: Callable[[], Any]) -> Any:
    """Run one loading step; on any error say clearly which model failed."""
    try:
        return load()
    except Exception as error:
        raise ModelLoadError(f"Could not load {what} of {ref}: {error}") from error


def load_models(config: ServingConfig | None = None, uri: str | None = None) -> LoadedModels:
    """Load the retriever, its index, the ranker, its calibration and the bandit policy.

    Args:
        config: which models to load (default: ``configs/serving.yaml``).
        uri: MLflow tracking URI (default: ``$MLFLOW_TRACKING_URI``, else the local server).

    Raises:
        ModelLoadError: a model is missing or broken, or the models do not fit together.
    """
    import mlflow

    from shelfsense.bandit.replay import load_policy
    from shelfsense.ranking.calibrate import load_calibration, load_ranker
    from shelfsense.retrieval.index import load_index
    from shelfsense.retrieval.train import load_registered
    from shelfsense.tracking import tracking_uri

    config = config or load_serving_config()
    mlflow.set_tracking_uri(uri or tracking_uri())
    rt, rk, bp = config.retriever, config.ranker, config.bandit_policy

    retriever_version = _step("the version", rt, lambda: _version_of(rt))
    retriever, encoder = _step("the model", rt, lambda: load_registered(uri, rt.name, rt.alias))
    index, index_meta = _step("the FAISS index", rt, lambda: load_index(uri, rt.name, rt.alias))
    ranker, ranker_features, ranker_info = _step(
        "the model", rk, lambda: load_ranker(uri, rk.name, rk.alias)
    )
    calibration = _step("the calibration", rk, lambda: load_calibration(uri, rk.name, rk.alias))
    policy_version = _step("the version", bp, lambda: _version_of(bp))
    policy, policy_state = _step("the policy", bp, lambda: load_policy(uri, bp.name, bp.alias))

    versions = {
        rt.name: retriever_version,
        rk.name: ranker_info["version"],
        bp.name: policy_version,
    }
    _check_versions_match(config, versions, ranker_info, policy_state)
    registry = tuple(
        _step("the registry details", ref, partial(_registry_entry, role, ref, versions[ref.name]))
        for role, ref in (("retriever", rt), ("ranker", rk), ("bandit-policy", bp))
    )
    models = LoadedModels(
        retriever=retriever.cpu().eval(),
        encoder=encoder,
        index=index,
        article_ids=tuple(str(a) for a in index_meta["article_ids"]),
        ranker=ranker,
        ranker_features=ranker_features,
        calibration=calibration,
        policy=policy,
        policy_state=policy_state,
        versions=versions,
        registry=registry,
    )
    logger.info(
        "Loaded %s v%s (+ %s index of %s articles), %s v%s, %s v%s.",
        rt,
        retriever_version,
        index_meta.get("kind", "?"),
        f"{len(models.article_ids):,}",
        rk,
        versions[rk.name],
        bp,
        policy_version,
    )
    return models


def _check_versions_match(
    config: ServingConfig,
    versions: dict[str, str],
    ranker_info: dict[str, str],
    policy_state: dict[str, Any],
) -> None:
    """The ranker and the policy must have been made with the loaded models."""
    rt, rk, bp = config.retriever, config.ranker, config.bandit_policy
    wanted = [
        (f"{rk} was trained on candidates of {rt.name}", ranker_info.get("retriever_version"),
         versions[rt.name]),
        (f"{bp} was learnt with {rt.name}", policy_state.get("retriever_version"),
         versions[rt.name]),
        (f"{bp} was learnt with {rk.name}", policy_state.get("ranker_version"),
         versions[rk.name]),
    ]  # fmt: skip
    problems = [
        f"{what} version {made_with}, but version {loaded} is loaded"
        for what, made_with, loaded in wanted
        if made_with and str(made_with) != loaded
    ]
    if problems:
        raise ModelLoadError(
            "The models do not fit together: " + "; ".join(problems) + ". Retrain the later "
            "steps or move the aliases back."
        )


# ------------------------------------------------------------------ warm-up


def warm_up(models: LoadedModels, n_candidates: int = 10) -> float:
    """Send one made-up request through every model; return how long it took (ms).

    The customer is a brand-new visitor (no id, every feature missing, every yes/no
    feature "no").
    The ranker gets all-missing features too. Nothing here is kept or logged anywhere.

    Raises:
        ModelLoadError: a model fails on the request, or the shapes do not fit together.
    """
    import numpy as np
    import polars as pl
    import torch

    from shelfsense.bandit.policies import Candidates

    start = time.perf_counter()
    try:
        users = models.encoder.users
        row: dict[str, pl.Series] = {users.id_column: pl.Series([None], dtype=pl.String)}
        row.update({name: pl.Series([None], dtype=pl.String) for name in users.categories})
        # Yes/no columns (like "has history") are "no" for a new visitor, not missing.
        row.update(
            {
                name: pl.Series([0.0 if kind == "flag" else None], dtype=pl.Float64)
                for name, kind in users.dense
            }
        )
        with torch.no_grad():
            vector = models.retriever.user_vectors(users.encode(pl.DataFrame(row))).numpy()
        vector = np.ascontiguousarray(vector, dtype=np.float32)
        if not np.all(np.isfinite(vector)):
            raise ModelLoadError("the retriever made a customer vector with NaN in it")

        k = min(n_candidates, len(models.article_ids))
        _, rows = models.index.search(vector, k)
        found = [int(i) for i in rows[0] if i >= 0]
        if not found:
            raise ModelLoadError("the FAISS index returned no articles")
        item_ids = tuple(models.article_ids[i] for i in found)

        n_features = len(models.ranker_features.features)
        if models.ranker.num_feature() != n_features:
            raise ModelLoadError(
                f"the ranker reads {models.ranker.num_feature()} features, but its "
                f"ranker_features.json lists {n_features}"
            )
        x = np.full((len(found), n_features), np.nan, dtype=np.float32)
        raw = np.asarray(models.ranker.predict(x, raw_score=True), dtype=np.float64)
        probability = models.calibration.predict(raw)

        item_vectors = np.zeros((len(found), vector.shape[1]), dtype=np.float64)
        candidates = Candidates(
            item_ids=item_ids,
            features=np.column_stack([probability, item_vectors]),
            prior=probability,
        )
        slate = models.policy.select(vector[0].astype(np.float64), candidates)
        if len(slate) == 0:
            raise ModelLoadError("the bandit policy chose no articles")
    except ModelLoadError as error:
        raise ModelLoadError(f"Warm-up failed: {error}") from error
    except Exception as error:
        raise ModelLoadError(f"Warm-up failed (do the models fit together?): {error}") from error
    ms = (time.perf_counter() - start) * 1000
    logger.info("Warm-up request went through every model in %.0f ms.", ms)
    return ms


def load_and_warm_up(config: ServingConfig | None = None, uri: str | None = None) -> LoadedModels:
    """What the API runs at startup: :func:`load_models`, then :func:`warm_up`."""
    config = config or load_serving_config()
    start = time.perf_counter()
    models = load_models(config, uri)
    warm_up(models, config.warm_up_candidates)
    logger.info("Models ready in %.1f s.", time.perf_counter() - start)
    return models
