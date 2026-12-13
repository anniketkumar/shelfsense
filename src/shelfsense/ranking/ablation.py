"""Feature ablation: retrain the ranker without one feature group at a time.

The ranker (``make train-ranker``) reads 39 features. Some may not help at all: they
cost time to build at serving, and can even add noise. An *ablation* finds them by
taking a feature group away, training the ranker again (same settings, same seeds) and
checking how much worse it gets on the validation week:

* clearly worse without the group  -> the group **helps**, keep it;
* about the same                   -> **no clear effect**, a candidate for removal;
* clearly better without the group -> **removing helps**, remove it.

What one run does (data from ``make ranker-dataset``, settings from ``configs/ranker.yaml``
``train:`` plus ``configs/ablation_ranker.yaml``)::

    baseline     every feature (the same model as ranker@staging), every seed
    one setting  per group: every feature except that group's, every seed
    extra        hand-picked single features or mixes
    reduced      every feature except all the groups/features that did not help

1. **Same models, fewer columns.** The train and val groups are read once. For each
   setting the dropped columns are cut out and LightGBM is trained with every seed,
   with the same early stopping as ``make train-ranker`` (a tie goes to the later round).
2. **Scored like everything else.** Each model re-orders every val buyer's 200
   candidates; the top 12 are scored with ``shelfsense.eval.metrics`` (MAP@12 decides).
3. **Paired by seed.** "How much worse" is measured seed by seed: setting with seed 0
   minus baseline with seed 0, and so on. The same seed means the same random choices
   of rows, so the difference shows the effect of the columns, not luck. The deltas are
   reported as mean ± standard deviation.
4. **Verdict.** The noise level is the baseline's own spread over seeds (standard
   deviation of val MAP@12). A mean delta below minus the noise = *helps*; above plus
   the noise = *removing helps*; in between = *no clear effect*.
5. **Reduced check.** Features that are useless one at a time can still be useful
   together (two that carry the same information each cover for the other). So one
   last setting drops *everything* that did not help, and it is checked the same way.
6. **Test** is scored only for ``test_settings`` (baseline and reduced by default), so
   the test week is never used to choose.

Each model is one MLflow run in the ``ranking-ablation`` experiment; nothing is
registered. The report is rewritten after every setting, and ``--resume`` skips the
settings it already holds (a Colab session can drop in the middle of a long run).

Run it with ``make ablate-ranker`` or ``shelfsense ablate-ranker``.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

import lightgbm as lgb
import numpy as np
import yaml

from shelfsense.baselines import DEFAULT_REPORT_DIR
from shelfsense.data.ingest import DEFAULT_OUT_DIR, peak_memory_mb
from shelfsense.ranking import RankingError
from shelfsense.ranking import train as rt

logger = logging.getLogger(__name__)

DEFAULT_ABLATION_CONFIG: Final = Path("configs/ablation_ranker.yaml")
DEFAULT_REPORT: Final = DEFAULT_REPORT_DIR / "ranker_ablation.json"
DEFAULT_PLOT: Final = DEFAULT_REPORT_DIR / "ranker_ablation.png"
BASELINE: Final = "baseline"
REDUCED: Final = "reduced"
KINDS: Final = (BASELINE, "group", "extra", REDUCED)
HELPS: Final = "helps"
NO_EFFECT: Final = "no clear effect"
REMOVING_HELPS: Final = "removing helps"


# ------------------------------------------------------------------ config


@dataclass(frozen=True)
class AblationConfig:
    """``configs/ablation_ranker.yaml``."""

    groups: Mapping[str, tuple[str, ...]]
    variant: str = "binary"
    extra: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    reduced: bool = True
    test_settings: tuple[str, ...] = (BASELINE, REDUCED)
    experiment: str = "ranking-ablation"

    def __post_init__(self) -> None:
        if not self.groups:
            raise RankingError("ablation groups must list at least one group")
        names = [*self.groups, *self.extra]
        if len(set(names)) != len(names):
            raise RankingError("ablation group and extra names must all be different")
        if {BASELINE, REDUCED} & set(names):
            raise RankingError(f"'{BASELINE}' and '{REDUCED}' are reserved setting names")
        for kind, table in (("groups", self.groups), ("extra", self.extra)):
            for name, members in table.items():
                if not members or not all(isinstance(m, str) and m for m in members):
                    raise RankingError(f"ablation {kind}.{name} must be a non-empty list of names")
        unknown = set(self.test_settings) - {BASELINE, REDUCED, *names}
        if unknown:
            raise RankingError(f"ablation test_settings has unknown setting(s) {sorted(unknown)}")


def load_ablation_config(path: Path = DEFAULT_ABLATION_CONFIG) -> AblationConfig:
    """Read ``configs/ablation_ranker.yaml``."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run from the repository root.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(document, dict):
        raise RankingError(f"{path} must be a mapping of settings")
    known = {"variant", "groups", "extra", "reduced", "test_settings", "experiment"}
    unknown = set(document) - known
    if unknown:
        raise RankingError(f"Unknown ablation setting(s): {sorted(unknown)}")
    values: dict[str, Any] = dict(document)
    for key in ("groups", "extra"):
        table = values.get(key) or {}
        if not isinstance(table, dict) or not all(isinstance(v, list) for v in table.values()):
            raise RankingError(f"ablation {key} must map each name to a list of features")
        values[key] = {str(k): tuple(v) for k, v in table.items()}
    if "test_settings" in values:
        if not isinstance(values["test_settings"], list):
            raise RankingError("ablation test_settings must be a list")
        values["test_settings"] = tuple(values["test_settings"])
    if not isinstance(values.get("reduced", True), bool):
        raise RankingError("ablation reduced must be true or false")
    return AblationConfig(**values)


# ------------------------------------------------------------------ settings


@dataclass(frozen=True)
class Setting:
    """One model setup: the features it leaves out."""

    name: str
    kind: str  # baseline | group | extra | reduced
    drop: tuple[str, ...]


def resolve_groups(
    groups: Mapping[str, Sequence[str]], features: Sequence[str]
) -> dict[str, tuple[str, ...]]:
    """Group -> its features, in the ranker's feature order.

    Exact names are claimed first, then the ``*`` patterns take what is left. Every
    feature must end up in exactly one group, so no feature is skipped by accident.
    """
    owner: dict[str, str] = {}
    for group, members in groups.items():
        for name in members:
            if "*" in name:
                continue
            if name not in features:
                raise RankingError(f"Group {group!r}: the ranker data has no feature {name!r}")
            if name in owner:
                raise RankingError(f"Feature {name!r} is in groups {owner[name]!r} and {group!r}")
            owner[name] = group
    for group, members in groups.items():
        for pattern in (m for m in members if "*" in m):
            for name in features:
                if fnmatch.fnmatchcase(name, pattern) and name not in owner:
                    owner[name] = group
    left = [f for f in features if f not in owner]
    if left:
        raise RankingError(f"Feature(s) {left} are in no ablation group")
    resolved = {g: tuple(f for f in features if owner[f] == g) for g in groups}
    empty = [g for g, members in resolved.items() if not members]
    if empty:
        raise RankingError(f"Ablation group(s) {empty} match no feature")
    return resolved


def build_settings(config: AblationConfig, features: Sequence[str]) -> list[Setting]:
    """Baseline, one setting per group, then the extras (the reduced one comes later).

    An extra entry is a group name (all its features) or a feature name.
    """
    groups = resolve_groups(config.groups, features)
    settings = [Setting(BASELINE, BASELINE, ())]
    settings += [Setting(name, "group", members) for name, members in groups.items()]
    for name, members in config.extra.items():
        drop: list[str] = []
        for member in members:
            if member in groups:
                drop += groups[member]
            elif member in features:
                drop.append(member)
            else:
                raise RankingError(f"Extra {name!r}: {member!r} is neither a group nor a feature")
        settings.append(Setting(name, "extra", _in_order(drop, features)))
    for setting in settings:
        if len(setting.drop) >= len(features):
            raise RankingError(f"Setting {setting.name!r} would leave the ranker no features")
    return settings


def _in_order(names: Sequence[str], features: Sequence[str]) -> tuple[str, ...]:
    wanted = set(names)
    return tuple(f for f in features if f in wanted)


# ------------------------------------------------------------------ results + verdicts


@dataclass
class SettingResult:
    """Every seed of one setting, its scores and (once the baseline exists) its verdict."""

    name: str
    kind: str
    drop: list[str]
    n_features: int
    runs: list[rt.SeedResult]
    val: dict[str, list[float]] = field(default_factory=dict)  # metric -> [mean, std]
    test: dict[str, list[float]] | None = None
    delta: list[float] | None = None  # select metric minus baseline, paired by seed: [m, s]
    test_delta: list[float] | None = None
    verdict: str | None = None
    seconds: float = 0.0


def seed_summary(runs: Sequence[rt.SeedResult], split: str) -> dict[str, list[float]]:
    """Metric -> ``[mean, standard deviation]`` over seeds (empty if not scored)."""
    scored = [s for r in runs if (s := getattr(r, split))]
    if not scored:
        return {}
    return {m: list(rt.mean_spread([s[m] for s in scored])) for m in scored[0]}


def paired_delta(
    runs: Sequence[rt.SeedResult], baseline: Sequence[rt.SeedResult], metric: str, split: str
) -> list[float] | None:
    """Setting minus baseline, seed by seed: ``[mean, standard deviation]`` of the gaps."""
    base = {r.seed: s[metric] for r in baseline if (s := getattr(r, split))}
    gaps = [s[metric] - base[r.seed] for r in runs if (s := getattr(r, split)) and r.seed in base]
    if not gaps:
        return None
    return list(rt.mean_spread(gaps))


def verdict(mean_delta: float, noise: float) -> str:
    """Helps / no clear effect / removing helps, against the baseline's seed spread."""
    if mean_delta < -noise:
        return HELPS
    if mean_delta > noise:
        return REMOVING_HELPS
    return NO_EFFECT


def reduced_drop(results: Sequence[SettingResult], features: Sequence[str]) -> tuple[str, ...]:
    """Every feature of every group/extra setting whose verdict is not *helps*."""
    drop = [
        f
        for r in results
        if r.kind in ("group", "extra") and r.verdict is not None and r.verdict != HELPS
        for f in r.drop
    ]
    return _in_order(drop, features)


@dataclass
class AblationReport:
    """The whole ablation, saved as JSON (scores only, no customer or article ids)."""

    dataset: dict[str, Any]
    variant: str
    features: list[str]
    select_metric: str
    seeds: list[int]
    noise: float | None = None  # baseline std of the select metric on val
    settings: list[SettingResult] = field(default_factory=list)
    retriever_order: dict[str, dict[str, float]] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0
    peak_memory_mb: float = 0.0

    def result(self, name: str) -> SettingResult | None:
        return next((r for r in self.settings if r.name == name), None)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> AblationReport:
        data = json.loads(text)
        settings = []
        for item in data.pop("settings"):
            runs = [rt.SeedResult(**run) for run in item.pop("runs")]
            settings.append(SettingResult(runs=runs, **item))
        return cls(settings=settings, **data)


def update_verdicts(report: AblationReport) -> None:
    """Fill in the deltas and verdicts of every setting against the baseline."""
    base = report.result(BASELINE)
    if base is None:
        return
    metric = report.select_metric
    report.noise = base.val[metric][1]
    for item in report.settings:
        if item.name == BASELINE:
            continue
        item.delta = paired_delta(item.runs, base.runs, metric, "val")
        item.test_delta = paired_delta(item.runs, base.runs, metric, "test")
        item.verdict = None if item.delta is None else verdict(item.delta[0], report.noise)


# ------------------------------------------------------------------ the whole run

OnRunDone = Callable[[rt.SeedResult, SettingResult], str | None]


def _config_dict(train: rt.TrainConfig, config: AblationConfig) -> dict[str, Any]:
    """Both configs as plain JSON values (so a saved report compares equal on --resume)."""
    data = {
        "train": rt._config_dict(train),
        "ablation": {
            "variant": config.variant,
            "groups": {k: list(v) for k, v in config.groups.items()},
            "extra": {k: list(v) for k, v in config.extra.items()},
            "reduced": config.reduced,
            "test_settings": list(config.test_settings),
            "experiment": config.experiment,
        },
    }
    result: dict[str, Any] = json.loads(json.dumps(data))
    return result


def run_ablation(
    processed_dir: Path = DEFAULT_OUT_DIR,
    train_config: rt.TrainConfig | None = None,
    config: AblationConfig | None = None,
    *,
    previous: AblationReport | None = None,
    on_run_done: OnRunDone | None = None,
    on_setting_done: Callable[[AblationReport], None] | None = None,
) -> AblationReport:
    """Train and score every setting; return the report.

    ``previous`` (from ``--resume``) must come from the same settings; the settings it
    already holds are kept, not trained again. ``on_run_done`` is called for each model
    once it is scored (the CLI logs it to MLflow there); ``on_setting_done`` after each
    setting (the CLI saves the report there).
    """
    train_config = train_config or rt.TrainConfig()
    if config is None:
        raise RankingError("run_ablation needs the ablation settings")
    variant = next((v for v in train_config.variants if v.name == config.variant), None)
    if variant is None:
        names = [v.name for v in train_config.variants]
        raise RankingError(f"ablation variant {config.variant!r} is not in train.variants {names}")
    start = time.perf_counter()
    summary = rt.read_dataset_summary(processed_dir)
    features = [str(f) for f in summary["features"]]
    settings = build_settings(config, features)
    metric = train_config.select_metric

    report = AblationReport(
        dataset={
            "retriever": summary.get("retriever", {}),
            "n_candidates": summary.get("n_candidates"),
        },
        variant=variant.name,
        features=features,
        select_metric=metric,
        seeds=list(train_config.seeds),
        config=_config_dict(train_config, config),
    )
    if previous is not None:
        if (previous.config, previous.features) != (report.config, report.features):
            raise RankingError(
                "--resume: the saved report was made with other settings or features. "
                "Delete it (or leave out --resume) to start again."
            )
        report.settings = list(previous.settings)
        report.retriever_order = previous.retriever_order
        start -= previous.seconds
        logger.info("Resuming: %d setting(s) already done.", len(report.settings))

    train, spec = rt.read_groups(processed_dir, "train", None, features)
    val, _ = rt.read_groups(processed_dir, "val", spec, features)
    logger.info(
        "Train: %s rows, val (for early stopping): %s rows, %d features, %d settings x %d seeds.",
        f"{train.rows:,}",
        f"{val.rows:,}",
        len(features),
        len(settings) + int(config.reduced),
        len(train_config.seeds),
    )
    weeks: dict[str, rt.EvalWeek] = {}

    def week(split: str) -> rt.EvalWeek:
        if split not in weeks:
            weeks[split] = rt.eval_week(processed_dir, split)
        return weeks[split]

    def run_setting(setting: Setting) -> None:
        if report.result(setting.name) is not None:
            logger.info("%s: already done, skipped.", setting.name)
            return
        began = time.perf_counter()
        keep = [j for j, f in enumerate(features) if f not in setting.drop]
        kept = [features[j] for j in keep]
        logger.info(
            "Setting %s: %d of %d features (without %s)",
            setting.name,
            len(kept),
            len(features),
            ", ".join(setting.drop) or "nothing",
        )
        boosters = _train_setting(train_config, variant, train, val, keep, kept, spec)
        item = SettingResult(
            name=setting.name,
            kind=setting.kind,
            drop=list(setting.drop),
            n_features=len(kept),
            runs=[result for _, result in boosters],
        )
        scorers = {str(r.seed): _column_scorer(b, keep) for b, r in boosters}
        splits = ["val", *(["test"] if setting.name in config.test_settings else [])]
        for split in splits:
            lists = rt.rerank_split(processed_dir, split, spec, scorers, train_config.top_k)
            scores = rt.score_lists(lists, week(split), train_config.ks)
            for _, result in boosters:
                setattr(result, split, scores[str(result.seed)])
            report.retriever_order.setdefault(split, scores[rt.RETRIEVER_ORDER])
        item.val = seed_summary(item.runs, "val")
        item.test = seed_summary(item.runs, "test") or None
        item.seconds = round(time.perf_counter() - began, 1)
        report.settings.append(item)
        update_verdicts(report)
        if on_run_done is not None:
            for result in item.runs:
                result.run_id = on_run_done(result, item)
        report.seconds = round(time.perf_counter() - start, 1)
        report.peak_memory_mb = round(peak_memory_mb())
        _log_setting(report, item)
        if on_setting_done is not None:
            on_setting_done(report)

    for setting in settings:
        run_setting(setting)
    if config.reduced:
        drop = reduced_drop(report.settings, features)
        if not drop:
            logger.info("Every group and extra helps: no reduced setting to train.")
        elif len(drop) >= len(features):
            logger.warning("Nothing would be left in the reduced setting: skipped.")
        else:
            done = report.result(REDUCED)
            if done is not None and tuple(done.drop) != drop:
                raise RankingError(
                    "--resume: the saved reduced setting drops other features. "
                    "Delete the report and start again."
                )
            run_setting(Setting(REDUCED, REDUCED, drop))
    report.seconds = round(time.perf_counter() - start, 1)
    report.peak_memory_mb = round(peak_memory_mb())
    return report


def _train_setting(
    train_config: rt.TrainConfig,
    variant: rt.Variant,
    train: rt.GroupData,
    val: rt.GroupData,
    keep: Sequence[int],
    kept: Sequence[str],
    spec: rt.FeatureSpec,
) -> list[tuple[lgb.Booster, rt.SeedResult]]:
    """Every seed on the kept columns (binned once, shared by the seeds)."""
    categorical = [c for c in spec.categorical if c in kept]
    params = {**dict(train_config.params), "verbosity": -1}
    train_set = lgb.Dataset(
        train.x[:, keep],
        label=train.y,
        group=train.groups,
        feature_name=list(kept),
        categorical_feature=categorical,
        params=params,
        free_raw_data=True,
    )
    val_set = lgb.Dataset(
        val.x[:, keep],
        label=val.y,
        group=val.groups,
        feature_name=list(kept),
        categorical_feature=categorical,
        params=params,
        reference=train_set,
        free_raw_data=True,
    )
    train_set.construct()
    val_set.construct()
    out = [
        rt.train_one(train_config, variant, seed, train_set, val_set, kept)
        for seed in train_config.seeds
    ]
    del train_set, val_set
    return out


def _column_scorer(booster: lgb.Booster, keep: Sequence[int]) -> rt.Scorer:
    """Score full-width feature rows with a model that only knows the kept columns."""
    columns = np.asarray(keep)

    def predict(x: np.ndarray[Any, np.dtype[np.float32]]) -> np.ndarray[Any, Any]:
        return np.asarray(booster.predict(x[:, columns], num_iteration=booster.best_iteration))

    return predict


def _log_setting(report: AblationReport, item: SettingResult) -> None:
    metric = report.select_metric
    mean, std = item.val[metric]
    line = f"{item.name}: val {metric} {mean:.5f} ± {std:.5f}"
    if item.delta is not None:
        line += f", vs baseline {item.delta[0]:+.5f} ± {item.delta[1]:.5f} ({item.verdict})"
    if item.test:
        line += f", test {item.test[metric][0]:.5f} ± {item.test[metric][1]:.5f}"
    logger.info("%s (%.0f s)", line, item.seconds)


# ------------------------------------------------------------------ report + chart


def write_report(report: AblationReport, path: Path = DEFAULT_REPORT) -> None:
    """Save the report as JSON (written to a temporary file first, then renamed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(report.to_json(), encoding="utf-8")
    os.replace(tmp, path)


def read_report(path: Path) -> AblationReport:
    return AblationReport.from_json(path.read_text(encoding="utf-8"))


def plot_ablation(report: AblationReport, path: Path = DEFAULT_PLOT) -> Path:
    """One bar per setting: val change against the baseline, mean ± std over seeds.

    The grey band is the baseline's own seed spread (the noise level). Black bars =
    the left-out features help; white bars = no clear effect or removing them helps.
    """
    os.environ["MPLBACKEND"] = "Agg"  # see train.plot_importance
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    rows = [r for r in report.settings if r.delta is not None]
    rows.sort(key=lambda r: (r.delta or [0.0])[0], reverse=True)  # most harmful drop at bottom
    scale = 1000.0  # MAP@12 changes are tiny: show them in thousandths
    names = [f"{r.name} (-{len(r.drop)})" for r in rows]
    means = [scale * (r.delta or [0.0, 0.0])[0] for r in rows]
    spreads = [scale * (r.delta or [0.0, 0.0])[1] for r in rows]
    colours = ["black" if r.verdict == HELPS else "white" for r in rows]
    family = (
        "Poppins"
        if any(f.name == "Poppins" for f in font_manager.fontManager.ttflist)
        else "DejaVu Sans"
    )
    noise = scale * (report.noise or 0.0)
    with plt.rc_context({"font.family": family, "font.size": 9}):
        fig, ax = plt.subplots(figsize=(8, 0.3 * len(rows) + 1.6), dpi=150)
        ax.axvspan(-noise, noise, color="#e6e6e6", zorder=0, lw=0)
        ax.axvline(0, color="#888", lw=0.8, zorder=1)
        ax.barh(
            names,
            means,
            xerr=spreads,
            color=colours,
            edgecolor="black",
            linewidth=0.8,
            error_kw={"ecolor": "#a0a0a0", "lw": 1.0},
            zorder=2,
        )
        metric = report.select_metric.upper()
        ax.set_xlabel(
            f"Change in val {metric} without the features (x 0.001), "
            f"mean ± std over {len(report.seeds)} seeds\n"
            "Grey band: the baseline's own seed spread. Black: the features help."
        )
        ax.set_title(f"Ranker feature ablation ({report.variant})", loc="left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.margins(y=0.02)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path


# ------------------------------------------------------------------ MLflow


def mlflow_logger(
    train_config: rt.TrainConfig,
    config: AblationConfig,
    processed_dir: Path,
    config_files: Sequence[Path] = (),
    uri: str | None = None,
) -> OnRunDone:
    """An ``on_run_done`` callback that logs each finished model as one MLflow run."""
    from shelfsense.tracking import metric_name, start_run

    retriever = rt.read_dataset_summary(processed_dir).get("retriever", {})
    variant = next(v for v in train_config.variants if v.name == config.variant)

    def log(result: rt.SeedResult, item: SettingResult) -> str:
        params = rt.run_params(train_config, variant, result.seed)
        params.update({"setting": item.name, "n_features": item.n_features})
        with start_run(
            config.experiment,
            run_name=f"ablation-{item.name}-seed{result.seed}",
            params=params,
            processed_dir=processed_dir,
            config_files=config_files,
            tags={
                "model": "lightgbm-ranker",
                "variant": variant.name,
                "setting": item.name,
                "setting_kind": item.kind,
                "retriever_version": str(retriever.get("version", "")),
            },
            uri=uri,
        ) as run:
            rt._log_curve(run.run_id, f"lgb_val_ndcg_at_{train_config.eval_at}", result.history)
            run.log_metrics({f"val/{k}": v for k, v in result.val.items()})
            if result.test:
                run.log_metrics({metric_name(f"test/{k}"): v for k, v in result.test.items()})
            run.log_metrics(
                {
                    "best_round": result.best_round,
                    "rounds_run": result.rounds_run,
                    "train_seconds": result.seconds,
                }
            )
            run.log_dict({"dropped": item.drop}, "dropped_features.json")
            run.log_dict({"gain_share": result.importance}, "feature_importance.json")
            return run.run_id

    return log


def log_summary(report: AblationReport) -> None:
    """Print the table (sorted from most to least useful) to the log."""
    metric = report.select_metric
    base = report.result(BASELINE)
    if base is not None:
        logger.info(
            "baseline: val %s %.5f ± %.5f (noise level %.5f)",
            metric,
            base.val[metric][0],
            base.val[metric][1],
            report.noise or 0.0,
        )
    rows = sorted(
        (r for r in report.settings if r.delta is not None), key=lambda r: (r.delta or [0.0])[0]
    )
    for item in rows:
        assert item.delta is not None
        logger.info(
            "%-34s %2d dropped  %+.5f ± %.5f  %s",
            item.name,
            len(item.drop),
            item.delta[0],
            item.delta[1],
            item.verdict,
        )
    logger.info("Done in %.1f s, peak memory %.0f MB.", report.seconds, report.peak_memory_mb)


__all__ = [
    "AblationConfig",
    "AblationReport",
    "Setting",
    "build_settings",
    "load_ablation_config",
    "plot_ablation",
    "resolve_groups",
    "run_ablation",
]
