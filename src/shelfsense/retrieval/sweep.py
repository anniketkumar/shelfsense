"""Sweep a few two-tower settings and measure what each one costs and gains.

This lives on the ``exp/two-tower-dims`` branch only (experiment branches are never
merged). The results are written up in ``docs/experiments/two-tower.md`` through a
separate docs branch.

The knobs compared (``configs/sweep_two_tower.yaml``):

``output_dim``
    Length of the customer and article vectors (32 / 64 / 128). Longer vectors can hold
    more detail, but FAISS has more numbers to compare per article (slower search, more
    memory) and the model has more weights.
``temperature``
    Scores are divided by it before the softmax. Smaller = the model is pushed harder to
    put the bought article far above the others.
``batch_size``
    With in-batch negatives every *other* article in the batch is a wrong answer, so
    the batch size **is** the number of negatives per customer (batch 2048 = 2,047
    negatives). Caveat: a bigger batch also means fewer optimiser steps per epoch, so
    this knob changes two things at once.

What one sweep does (``make sweep-retriever``):

1. Build the training pairs and the val week once (the same code as
   ``make train-retriever``), for the variant named in the sweep config.
2. **One knob at a time** (default): start from the settings in
   ``configs/retrieval.yaml`` (the *base*) and change one knob per setting, so 3 knobs
   x 3 values = 7 different settings (the base is shared). ``grid: true`` would try
   every combination instead (27 settings), about 4x the time.
3. Train every setting with every seed (early stopping on val Recall@200, ties to the
   later epoch, exactly like ``train-retriever``). Record val Recall@200 / MAP@12,
   the epochs it needed, seconds per epoch and the number of weights.
4. For each setting, time a FAISS Flat index over its article vectors: p95 for one
   customer at a time on one CPU thread, and the index size.
5. The setting with the best **mean** val Recall@200 is the "val winner" (a tie goes
   to the one listed first, so the base wins ties). Only the val winner and the base
   are scored on the test week, so test never takes part in a choice.
6. Every (setting, seed) is one MLflow run in experiment ``retrieval-sweep``. Nothing
   is registered: ``retriever@staging`` stays as it is.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import logging
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
import yaml

from shelfsense.baselines import DEFAULT_REPORT_DIR
from shelfsense.data import features as feat
from shelfsense.data.ingest import DEFAULT_OUT_DIR, peak_memory_mb
from shelfsense.retrieval import DEFAULT_CONFIG, RetrievalError
from shelfsense.retrieval import index as ix
from shelfsense.retrieval import train as tr
from shelfsense.retrieval.model import ModelConfig, TwoTowerModel

logger = logging.getLogger(__name__)

DEFAULT_SWEEP_CONFIG: Final = DEFAULT_CONFIG.parent / "sweep_two_tower.yaml"
DEFAULT_REPORT: Final = DEFAULT_REPORT_DIR / "two_tower_sweep.json"
# Knobs a sweep may change, and which section of configs/retrieval.yaml each belongs to.
MODEL_KNOBS: Final = frozenset({"output_dim", "temperature", "dropout", "id_dropout"})
TRAIN_KNOBS: Final = frozenset({"batch_size", "learning_rate"})


# ------------------------------------------------------------------ config


@dataclass(frozen=True)
class SweepConfig:
    """``configs/sweep_two_tower.yaml``."""

    axes: dict[str, tuple[float, ...]]
    variant: str = "no-customer-ids"
    grid: bool = False
    experiment: str = "retrieval-sweep"
    latency_queries: int = 2000
    latency_threads: int = 1

    def __post_init__(self) -> None:
        if not self.axes:
            raise RetrievalError("sweep: 'axes' needs at least one knob")
        unknown = set(self.axes) - MODEL_KNOBS - TRAIN_KNOBS
        if unknown:
            raise RetrievalError(
                f"sweep: unknown knob(s) {sorted(unknown)}; "
                f"allowed: {sorted(MODEL_KNOBS | TRAIN_KNOBS)}"
            )
        for name, values in self.axes.items():
            if not values or len(set(values)) != len(values):
                raise RetrievalError(f"sweep.axes.{name} must be a list of distinct values")
        if self.latency_queries < 1 or self.latency_threads < 1:
            raise RetrievalError("sweep: latency_queries and latency_threads must be >= 1")


def load_sweep_config(path: Path = DEFAULT_SWEEP_CONFIG) -> SweepConfig:
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(document, dict):
        raise RetrievalError(f"{path} must be a mapping")
    known = {f.name for f in fields(SweepConfig)}
    unknown = set(document) - known
    if unknown:
        raise RetrievalError(f"Unknown sweep setting(s): {sorted(unknown)}")
    raw_axes = document.get("axes")
    if not isinstance(raw_axes, dict):
        raise RetrievalError(f"{path} needs 'axes:' (knob -> list of values)")
    axes = {}
    for name, values in raw_axes.items():
        if not isinstance(values, list):
            raise RetrievalError(f"sweep.axes.{name} must be a list")
        axes[str(name)] = tuple(values)
    try:
        return SweepConfig(**{**document, "axes": axes})
    except TypeError as error:
        raise RetrievalError(f"Bad sweep setting: {error}") from error


@dataclass(frozen=True)
class Setting:
    """One point of the sweep: the base settings with some knobs changed."""

    name: str
    changes: dict[str, float]  # knob -> value, only the ones that differ from the base
    model: ModelConfig
    train: tr.TrainConfig


def _base_value(knob: str, model: ModelConfig, train: tr.TrainConfig) -> Any:
    return getattr(model if knob in MODEL_KNOBS else train, knob)


def _name(values: dict[str, Any]) -> str:
    short = {"output_dim": "dim", "temperature": "t", "batch_size": "b"}
    return "-".join(f"{short.get(k, k)}{v:g}" for k, v in values.items())


def make_settings(sweep: SweepConfig, model: ModelConfig, train: tr.TrainConfig) -> list[Setting]:
    """The settings to train, the base first; duplicates are dropped."""
    base = {knob: _base_value(knob, model, train) for knob in sweep.axes}
    if sweep.grid:
        points = [
            dict(zip(sweep.axes, combo, strict=True))
            for combo in itertools.product(*sweep.axes.values())
        ]
        points.sort(key=lambda p: p != base)  # base first (if it is in the grid)
        if base not in points:
            points.insert(0, base)
    else:
        points = [base] + [
            {**base, knob: value} for knob, values in sweep.axes.items() for value in values
        ]
    settings: list[Setting] = []
    seen: set[str] = set()
    for point in points:
        name = _name(point)
        if name in seen:
            continue
        seen.add(name)
        model_changes: dict[str, Any] = {k: v for k, v in point.items() if k in MODEL_KNOBS}
        train_changes: dict[str, Any] = {k: v for k, v in point.items() if k in TRAIN_KNOBS}
        try:
            setting_model = dataclasses.replace(model, **model_changes)
            setting_train = dataclasses.replace(train, experiment=sweep.experiment, **train_changes)
        except (TypeError, ValueError) as error:
            raise RetrievalError(f"sweep setting {name}: {error}") from error
        changes = {k: v for k, v in point.items() if v != base[k]}
        settings.append(Setting(name, changes, setting_model, setting_train))
    return settings


# ------------------------------------------------------------------ measuring


def flat_index_cost(
    model: TwoTowerModel,
    val: tr.EvalSet,
    sweep: SweepConfig,
    k: int,
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:
    """p50/p95 ms per customer and size in MB of a FAISS Flat index of this model."""
    items = tr.item_vectors(model, val.items, device, batch_size).cpu().numpy()
    n = min(sweep.latency_queries, len(val.customers))
    rows = np.random.default_rng(0).choice(len(val.customers), size=n, replace=False)
    with torch.no_grad():
        model.eval()
        users = model.user_vectors(tr._rows(val.users, torch.from_numpy(np.sort(rows))).to(device))
    index = ix.build_index(items.astype(np.float32), ix.IndexSpec("flat"))
    timing = ix.latency_ms(index, users.cpu().numpy().astype(np.float32), k, sweep.latency_threads)
    return {
        "flat_p50_ms": timing["p50"],
        "flat_p95_ms": timing["p95"],
        "flat_index_mb": ix.index_bytes(index) / 1e6,
    }


@dataclass
class SettingResult:
    """All seeds of one setting."""

    name: str
    changes: dict[str, float]
    model_config: dict[str, Any]
    batch_size: int
    n_parameters: int
    index_cost: dict[str, float]
    summary: dict[str, dict[str, list[float]]]  # val/test -> metric -> [mean, spread]
    runs: list[tr.SeedResult] = field(default_factory=list)


METRICS: Final = ("recall@200", "map@12")


def summarise_setting(runs: Sequence[tr.SeedResult]) -> dict[str, dict[str, list[float]]]:
    """``val``/``test`` -> metric -> ``[mean, sample std]``, plus training-cost numbers."""
    out: dict[str, dict[str, list[float]]] = {}
    for split in ("val", "test"):
        scored = [s for r in runs if (s := getattr(r, split)) is not None]
        if scored:
            out[split] = {
                m: list(tr.mean_spread([s[m] for s in scored])) for m in METRICS if m in scored[0]
            }
    out["cost"] = {
        "best_epoch": list(tr.mean_spread([r.best_epoch for r in runs])),
        "epochs_run": list(tr.mean_spread([r.epochs_run for r in runs])),
        # Includes scoring val after every epoch (the same for every setting).
        "seconds_per_epoch": list(tr.mean_spread([r.seconds / r.epochs_run for r in runs])),
        # Runs whose best epoch was the last allowed one: they might still be improving.
        "hit_max_epochs": [float(sum(r.best_epoch == r.epochs_run for r in runs)), 0.0],
    }
    return out


def pick_winner(results: Sequence[SettingResult], metric: str = "recall@200") -> str:
    """Best mean val score; a tie goes to the setting listed first (the base)."""
    order = [r.name for r in results]
    means = {r.name: r.summary["val"][metric][0] for r in results}
    return min(order, key=lambda name: (-means[name], order.index(name)))


@dataclass
class SweepReport:
    variant: str
    base: str
    winner: str
    seeds: list[int]
    n_pairs: int
    device: str
    settings: list[SettingResult]
    seconds: float = 0.0
    peak_memory_mb: float = 0.0

    def to_json(self) -> str:
        data = asdict(self)
        for setting in data["settings"]:
            for run in setting["runs"]:
                del run["state"]
        return json.dumps(data, indent=2) + "\n"


# ------------------------------------------------------------------ the whole sweep


def run_sweep(
    processed_dir: Path = DEFAULT_OUT_DIR,
    sweep: SweepConfig | None = None,
    model_config: ModelConfig | None = None,
    train_config: tr.TrainConfig | None = None,
    feature_config: feat.FeatureConfig | None = None,
    log_to_mlflow: bool = False,
    config_files: Sequence[Path] = (),
) -> SweepReport:
    """Train every setting x seed, time its Flat index, test the val winner and the base."""
    start = time.perf_counter()
    model_config = model_config or ModelConfig()
    train_config = train_config or tr.TrainConfig()
    feature_config = feature_config or feat.FeatureConfig()
    sweep = sweep or SweepConfig(axes={"output_dim": (32, 64, 128)})
    variants = {v.name: v for v in train_config.variants}
    if sweep.variant not in variants:
        raise RetrievalError(
            f"sweep.variant {sweep.variant!r} is not in train variants ({sorted(variants)})"
        )
    settings = make_settings(sweep, model_config, train_config)
    logger.info(
        "%d settings x %d seeds = %d models: %s",
        len(settings),
        len(train_config.seeds),
        len(settings) * len(train_config.seeds),
        ", ".join(s.name for s in settings),
    )
    device = tr.pick_device(train_config.device)
    logger.info("Training on %s.", device)
    data = tr.build_train_data(processed_dir, feature_config, train_config)
    val = tr.build_eval_set(processed_dir, "val", data.encoder, ["train"])
    k = train_config.n_candidates

    results: list[SettingResult] = []
    for setting in settings:
        # The run name in MLflow and the log: "<variant>_<setting>".
        variant = dataclasses.replace(
            variants[sweep.variant], name=f"{sweep.variant}_{setting.name}"
        )
        log = (
            tr.mlflow_logger(setting.model, setting.train, processed_dir, config_files)
            if log_to_mlflow
            else None
        )
        runs: list[tr.SeedResult] = []
        cost: dict[str, float] = {}
        for seed in train_config.seeds:
            model, run = tr.train_one(
                setting.model, setting.train, variant, seed, data, val, device
            )
            if not cost:  # latency only depends on the vector length, one seed is enough
                cost = flat_index_cost(model, val, sweep, k, device, train_config.eval_batch_size)
            if log is not None:
                run.run_id = log(run, data, variant)
            runs.append(run)
            del model
        result = SettingResult(
            name=setting.name,
            changes=setting.changes,
            model_config=asdict(setting.model),
            batch_size=setting.train.batch_size,
            n_parameters=runs[0].n_parameters,
            index_cost=cost,
            summary=summarise_setting(runs),
            runs=runs,
        )
        results.append(result)
        recall = result.summary["val"]["recall@200"]
        logger.info(
            "%-22s val recall@200 %.5f ± %.5f  (%d weights, Flat p95 %.2f ms)",
            setting.name,
            recall[0],
            recall[1],
            result.n_parameters,
            cost["flat_p95_ms"],
        )
    winner = pick_winner(results)
    logger.info("Val winner: %s (base: %s)", winner, results[0].name)
    del val

    test = tr.build_eval_set(processed_dir, "test", data.encoder, ["train", "val"])
    for result, setting in zip(results, settings, strict=True):
        if result.name not in (winner, results[0].name):
            continue
        variant = variants[sweep.variant]
        encoder = tr.variant_encoder(data.encoder, variant)
        for run in result.runs:
            model = TwoTowerModel(encoder.users.spec, encoder.items.spec, setting.model)
            model.load_state_dict(run.state)
            run.test = tr.score(model.to(device), test, setting.train, device)
        result.summary = summarise_setting(result.runs)
    if log_to_mlflow:
        tag_in_mlflow(results, winner)
    return SweepReport(
        variant=sweep.variant,
        base=results[0].name,
        winner=winner,
        seeds=list(train_config.seeds),
        n_pairs=data.n_pairs,
        device=str(device),
        settings=results,
        seconds=round(time.perf_counter() - start, 1),
        peak_memory_mb=round(peak_memory_mb()),
    )


def tag_in_mlflow(results: Sequence[SettingResult], winner: str, uri: str | None = None) -> None:
    """Tag every run with its setting, and add the test scores of the winner and the base."""
    import mlflow
    from mlflow.tracking import MlflowClient

    from shelfsense.tracking import metric_name, tracking_uri

    mlflow.set_tracking_uri(uri or tracking_uri())
    client = MlflowClient()
    for result in results:
        for run in result.runs:
            if run.run_id is None:
                continue
            client.set_tag(run.run_id, "sweep_setting", result.name)
            client.set_tag(run.run_id, "sweep_base", str(result is results[0]).lower())
            client.set_tag(run.run_id, "sweep_winner", str(result.name == winner).lower())
            for name, value in (run.test or {}).items():
                client.log_metric(run.run_id, metric_name(f"test/{name}"), float(value))


# ------------------------------------------------------------------ report


def write_report(report: SweepReport, path: Path = DEFAULT_REPORT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(report.to_json(), encoding="utf-8")
    os.replace(tmp, path)


def _pm(values: Sequence[float], digits: int = 4) -> str:
    return f"{values[0]:.{digits}f} ± {values[1]:.{digits}f}"


def markdown_table(report: SweepReport) -> str:
    """The val table for the write-up (mean ± sample std over seeds)."""
    lines = [
        "| Setting | Changed | Val Recall@200 | Val MAP@12 | Weights | Best epoch "
        "| s / epoch | Flat p95 ms | Index MB |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in report.settings:
        changed = ", ".join(f"{k} {v:g}" for k, v in r.changes.items()) or "(base)"
        flag = " (winner)" if r.name == report.winner else ""
        cost = r.summary["cost"]
        lines.append(
            f"| {r.name}{flag} | {changed} | {_pm(r.summary['val']['recall@200'])} "
            f"| {_pm(r.summary['val']['map@12'], 5)} | {r.n_parameters:,} "
            f"| {cost['best_epoch'][0]:.1f} | {cost['seconds_per_epoch'][0]:.1f} "
            f"| {r.index_cost['flat_p95_ms']:.2f} | {r.index_cost['flat_index_mb']:.1f} |"
        )
    tested = [r for r in report.settings if "test" in r.summary]
    if tested:
        lines += ["", "| Setting | Test Recall@200 | Test MAP@12 |", "|---|---|---|"]
        for r in tested:
            lines.append(
                f"| {r.name} | {_pm(r.summary['test']['recall@200'])} "
                f"| {_pm(r.summary['test']['map@12'], 5)} |"
            )
    return "\n".join(lines)


__all__ = [
    "SweepConfig",
    "SweepReport",
    "load_sweep_config",
    "make_settings",
    "markdown_table",
    "run_sweep",
    "write_report",
]
