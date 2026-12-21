"""The ``shelfsense`` command: one entry point for every pipeline step.

Each command is a thin wrapper. The real work happens in ``shelfsense.data``; this file
only reads the options, sets up logging, and turns a known failure into a short error
message and exit code 1 (instead of a long Python traceback).

Commands (run ``shelfsense --help`` or ``shelfsense <command> --help`` for the options)::

    shelfsense ingest     raw CSVs   -> Parquet, then validate
    shelfsense validate   check the Parquet files against their data contracts
    shelfsense split      Parquet    -> train / val / test by time
    shelfsense data       all of the above, in order: rebuild the data from scratch
    shelfsense features   user and item feature tables, one snapshot per split boundary
    shelfsense popularity score the popularity baselines and log them to MLflow
    shelfsense itemitem   score the item-item co-occurrence baseline and log it to MLflow
    shelfsense train-retriever  train the two-tower model, log it to MLflow, register it
    shelfsense build-index      benchmark FAISS indexes, save the chosen one with the retriever
    shelfsense ranker-dataset   candidates + labels + features for the ranker, one group per buyer
    shelfsense train-ranker     train the LightGBM ranker, log it to MLflow, register it
    shelfsense calibrate-ranker turn ranker scores into probabilities (isotonic), save with it
    shelfsense bandit-regret    check the bandit policies in a made-up world (regret chart)
    shelfsense validate-impressions  check an impression log (slates + propensities)
    shelfsense bandit-replay    run the bandit on the real ranker; replay + off-policy estimates
    shelfsense ope-synthetic    check the off-policy estimators in a made-up world
    shelfsense ope-obd          compare the off-policy estimators with obp on real data
    shelfsense seed-db          load the catalogue and customers into MySQL
    shelfsense load-redis       copy the served feature snapshot + popular list into Redis
    shelfsense export-logs      copy the MySQL impression + event logs to Parquet (for OPE)
    shelfsense db-retention     move impressions + events older than N days to Parquet
    shelfsense backup-db        dump the whole MySQL database to a .sql.gz file
    shelfsense restore-db       load a backup back into MySQL
    shelfsense slow-queries     sum up MySQL's slow-query log, slowest kinds of query first
    shelfsense load-test        Locust against the running API at 10/50/100 req/s; p50/p95/p99
    shelfsense drift-report     compare this week's requests + item mix with training (Evidently)
    shelfsense alert-drill      make every Grafana alert rule fire once with made-up numbers
    shelfsense sim-check        build the simulated shoppers and check their clicks (SIMULATED)
    shelfsense ab-test          A/B test ranker vs ranker + bandit on simulated shoppers
    shelfsense demo-world       write the public demo's made-up shop as H&M-style CSVs

The Makefile calls these (``make ingest``, ``make data`` ...).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from shelfsense.bandit import DEFAULT_CONFIG as BANDIT_CONFIG
from shelfsense.bandit import BanditError
from shelfsense.baselines import DEFAULT_CONFIG as BASELINES_CONFIG
from shelfsense.baselines import DEFAULT_REPORT_DIR, BaselineError
from shelfsense.data import features as feat
from shelfsense.data.ingest import DEFAULT_OUT_DIR, DEFAULT_RAW_DIR, ingest_all, peak_memory_mb
from shelfsense.data.schemas import DataValidationError, validate_all
from shelfsense.data.snapshot import SnapshotError, read_raw_snapshot
from shelfsense.data.split import (
    DEFAULT_CONFIG,
    SplitError,
    load_config,
    log_summary,
    split_transactions,
)
from shelfsense.db import DEFAULT_CONFIG as DB_CONFIG
from shelfsense.db import DatabaseError
from shelfsense.monitoring import DEFAULT_CONFIG as DRIFT_CONFIG
from shelfsense.monitoring import DriftError
from shelfsense.ope import DEFAULT_CONFIG as OPE_CONFIG
from shelfsense.ope import OPEError
from shelfsense.perf import PerfError
from shelfsense.ranking import DEFAULT_CONFIG as RANKER_CONFIG
from shelfsense.ranking import RankingError
from shelfsense.retrieval import DEFAULT_CONFIG as RETRIEVAL_CONFIG
from shelfsense.retrieval import RetrievalError
from shelfsense.sim import DEFAULT_CONFIG as SIM_CONFIG
from shelfsense.sim import SimError

if TYPE_CHECKING:
    from sqlalchemy import Engine

    from shelfsense.serving.promote import GateResult

logger = logging.getLogger("shelfsense")

app = typer.Typer(
    help="ShelfSense pipeline commands.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)


class Table(StrEnum):
    """The three H&M tables."""

    articles = "articles"
    customers = "customers"
    transactions = "transactions"


# Options shared by several commands. Defaults match the folders in docs/design.md.
RawDir = Annotated[Path, typer.Option(help="Folder with the raw H&M CSV files.")]
ProcessedDir = Annotated[Path, typer.Option(help="Folder for the Parquet files.")]
ConfigFile = Annotated[Path, typer.Option(help="YAML file with the 'split:' settings.")]
Tables = Annotated[
    list[Table] | None,
    typer.Option("--table", help="Only this table. Repeat for more. Default: all three."),
]


class _CliLogHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """Prints the pipeline's log lines to the terminal (stderr)."""


@app.callback()
def _setup_logging() -> None:
    # Every module logger is named "shelfsense.…", so one handler here shows them all.
    # Replace the handler on every run, so it always writes to the current terminal.
    package_logger = logging.getLogger("shelfsense")
    package_logger.setLevel(logging.INFO)
    for old in [h for h in package_logger.handlers if isinstance(h, _CliLogHandler)]:
        package_logger.removeHandler(old)
    handler = _CliLogHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    package_logger.addHandler(handler)


@contextmanager
def _exit_on_known_errors() -> Iterator[None]:
    """Show a known failure as one clear log line and exit with code 1."""
    try:
        yield
    except (
        DataValidationError,
        SplitError,
        feat.FeatureError,
        BaselineError,
        BanditError,
        OPEError,
        RetrievalError,
        RankingError,
        SnapshotError,
        DatabaseError,
        PerfError,
        SimError,
        DriftError,
        FileNotFoundError,
    ) as error:
        logger.error("%s", error)
        raise typer.Exit(code=1) from error


def _names(tables: list[Table] | None) -> list[str] | None:
    return None if tables is None else [t.value for t in tables]


@app.command()
def ingest(
    raw_dir: RawDir = DEFAULT_RAW_DIR,
    out_dir: ProcessedDir = DEFAULT_OUT_DIR,
    table: Tables = None,
    skip_validation: Annotated[
        bool, typer.Option(help="Don't check the files afterwards (not recommended).")
    ] = False,
) -> None:
    """Convert the raw H&M CSVs to typed Parquet, then check them."""
    with _exit_on_known_errors():
        ingest_all(raw_dir, out_dir, _names(table))
        if not skip_validation:
            validate_all(out_dir, _names(table))
            logger.info("All checks passed.")


@app.command()
def validate(
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    table: Tables = None,
) -> None:
    """Check the Parquet files against their data contracts."""
    with _exit_on_known_errors():
        validate_all(processed_dir, _names(table))
        logger.info("All checks passed.")


@app.command()
def split(
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    config: ConfigFile = DEFAULT_CONFIG,
) -> None:
    """Split transactions.parquet into train / val / test by time."""
    start = time.perf_counter()
    with _exit_on_known_errors():
        summary = split_transactions(processed_dir, load_config(config))
    log_summary(summary, time.perf_counter() - start)


@app.command()
def data(
    raw_dir: RawDir = DEFAULT_RAW_DIR,
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    config: ConfigFile = DEFAULT_CONFIG,
) -> None:
    """Rebuild all data from the raw CSVs: ingest, validate, then split."""
    start = time.perf_counter()
    with _exit_on_known_errors():
        # Read the config first, so a typo in it fails in a second, not after ingest.
        split_config = load_config(config)
        logger.info("Step 1/3: ingest %s -> %s", raw_dir, processed_dir)
        ingest_all(raw_dir, processed_dir)
        logger.info("Step 2/3: validate")
        validate_all(processed_dir)
        logger.info("Step 3/3: split (%s)", config)
        split_start = time.perf_counter()
        summary = split_transactions(processed_dir, split_config)
    log_summary(summary, time.perf_counter() - split_start)
    logger.info(
        "Data ready in %s. Total %.1f s, peak memory %.0f MB.",
        processed_dir,
        time.perf_counter() - start,
        peak_memory_mb(),
    )


@app.command()
def features(
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    config: Annotated[
        Path, typer.Option(help="YAML file with the 'features:' settings.")
    ] = DEFAULT_CONFIG,
) -> None:
    """Build the user and item feature tables from data before each split boundary."""
    start = time.perf_counter()
    with _exit_on_known_errors():
        summaries = feat.build_features(processed_dir, feat.load_config(config))
    for summary in summaries:
        feat.log_summary(summary)
    logger.info(
        "Features in %s. Done in %.1f s, peak memory %.0f MB.",
        processed_dir / feat.FEATURES_FOLDER,
        time.perf_counter() - start,
        peak_memory_mb(),
    )


@app.command()
def popularity(
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    config: Annotated[
        Path, typer.Option(help="YAML file with the 'popularity:' settings.")
    ] = BASELINES_CONFIG,
    data_config: Annotated[
        Path, typer.Option(help="The data config used for the split (saved with the run).")
    ] = DEFAULT_CONFIG,
    report: Annotated[
        Path, typer.Option(help="Where to save the scores as JSON.")
    ] = DEFAULT_REPORT_DIR / "popularity.json",
) -> None:
    """Score the global and recent-window popularity baselines; log them to MLflow."""
    # Imported here, not at the top: it loads MLflow, which takes a few seconds.
    from shelfsense.baselines import popularity as pop

    with _exit_on_known_errors():
        settings = pop.load_config(config)
        # Fail now, not after scoring, if the MLflow run would refuse to start.
        read_raw_snapshot(processed_dir)
        results = pop.run_popularity(processed_dir, settings)
        pop.write_report(results, report)
        pop.log_summary(results)
        run_ids = pop.log_to_mlflow(
            results, settings, processed_dir, config_files=[config, data_config]
        )
    logger.info("Report: %s. MLflow runs: %s", report, ", ".join(run_ids))


@app.command()
def itemitem(
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    config: Annotated[
        Path, typer.Option(help="YAML file with the 'item_item:' settings.")
    ] = BASELINES_CONFIG,
    data_config: Annotated[
        Path, typer.Option(help="The data config used for the split (saved with the run).")
    ] = DEFAULT_CONFIG,
    report: Annotated[
        Path, typer.Option(help="Where to save the scores as JSON.")
    ] = DEFAULT_REPORT_DIR / "itemitem.json",
) -> None:
    """Score the item-item co-occurrence ("bought together") baseline; log it to MLflow."""
    # Imported here, not at the top: it loads MLflow, which takes a few seconds.
    from shelfsense.baselines import itemitem as ii

    with _exit_on_known_errors():
        settings = ii.load_config(config)
        # Fail now, not after scoring, if the MLflow run would refuse to start.
        read_raw_snapshot(processed_dir)
        results = ii.run_itemitem(processed_dir, settings)
        ii.write_report(results, report)
        ii.log_summary(results)
        run_ids = ii.log_to_mlflow(
            results, settings, processed_dir, config_files=[config, data_config]
        )
    logger.info("Report: %s. MLflow runs: %s", report, ", ".join(run_ids))


@app.command("train-retriever")
def train_retriever(
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    config: Annotated[
        Path, typer.Option(help="YAML file with the 'model:', 'train:' and 'register:' settings.")
    ] = RETRIEVAL_CONFIG,
    data_config: Annotated[
        Path, typer.Option(help="YAML file with the 'features:' settings (saved with the run).")
    ] = DEFAULT_CONFIG,
    report: Annotated[
        Path, typer.Option(help="Where to save the scores as JSON.")
    ] = DEFAULT_REPORT_DIR / "two_tower.json",
) -> None:
    """Train the two-tower retrieval model; log every seed to MLflow; register the best."""
    # Imported here, not at the top: PyTorch and MLflow take a few seconds to load.
    from shelfsense.retrieval import train as tr

    with _exit_on_known_errors():
        model_config, settings = tr.load_train_config(config)
        feature_config = feat.load_config(data_config)
        # Fail now, not after an hour of training, if the MLflow run would refuse to start.
        read_raw_snapshot(processed_dir)
        on_run_done = tr.mlflow_logger(
            model_config, settings, processed_dir, config_files=[config, data_config]
        )
        results, models, encoder = tr.run_training(
            processed_dir, model_config, settings, feature_config, on_run_done
        )
        results.registered_version = tr.finish_in_mlflow(results, models, encoder, settings)
        tr.write_report(results, report)
        tr.log_summary(results, settings)
    logger.info("Report: %s", report)


@app.command("build-index")
def build_index(
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    config: Annotated[
        Path, typer.Option(help="YAML file with the 'index:' and 'register:' settings.")
    ] = RETRIEVAL_CONFIG,
    report: Annotated[
        Path, typer.Option(help="Where to save the benchmark as JSON.")
    ] = DEFAULT_REPORT_DIR / "faiss_index.json",
) -> None:
    """Benchmark Flat / HNSW / IVF on retriever@staging; save the chosen index with it."""
    # Imported here, not at the top: PyTorch, FAISS and MLflow take a few seconds to load.
    from shelfsense.retrieval import index as ix
    from shelfsense.retrieval import train as tr

    with _exit_on_known_errors():
        settings = ix.load_index_config(config)
        _, train_settings = tr.load_train_config(config)
        # Fail now, not after the benchmark, if the MLflow run would refuse to start.
        read_raw_snapshot(processed_dir)
        results, index, article_ids = ix.run_benchmark(
            processed_dir, settings, None, train_settings.model_name, train_settings.alias
        )
        results.index_uri = ix.save_in_mlflow(
            results,
            index,
            article_ids,
            processed_dir,
            config_files=[config],
            experiment=train_settings.experiment,
        )
        ix.write_report(results, report)
        logger.info("Results:\n%s", ix.markdown_table(results))
    logger.info("Report: %s", report)


@app.command("ranker-dataset")
def ranker_dataset(
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    config: Annotated[
        Path, typer.Option(help="YAML file with the 'dataset:' settings.")
    ] = RANKER_CONFIG,
    report: Annotated[
        Path, typer.Option(help="Where to save the group sizes and label counts as JSON.")
    ] = DEFAULT_REPORT_DIR / "ranker_dataset.json",
) -> None:
    """Build the ranker's groups: retriever@staging candidates, labels and features."""
    # Imported here, not at the top: PyTorch and MLflow take a few seconds to load.
    from shelfsense.ranking import dataset as rd

    with _exit_on_known_errors():
        settings = rd.load_config(config)
        model, encoder, retriever = rd.load_retriever(settings)
        logger.info(
            "Candidates from %s version %s (@%s).",
            retriever["model_name"],
            retriever["version"],
            retriever["alias"],
        )
        results = rd.build_dataset(processed_dir, model, encoder, settings, retriever)
        rd.write_report(results, report)
        logger.info(
            "Ranker data in %s (%d features). Done in %.1f s, peak memory %s MB.",
            processed_dir / rd.RANKER_FOLDER,
            len(results.features),
            results.seconds,
            f"{results.peak_memory_mb:,.0f}",
        )
    logger.info("Report: %s", report)


@app.command("train-ranker")
def train_ranker(
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    config: Annotated[
        Path, typer.Option(help="YAML file with the 'train:' and 'register:' settings.")
    ] = RANKER_CONFIG,
    report: Annotated[
        Path, typer.Option(help="Where to save the scores as JSON.")
    ] = DEFAULT_REPORT_DIR / "ranker.json",
    plot: Annotated[
        Path, typer.Option(help="Where to save the feature importance chart (PNG).")
    ] = DEFAULT_REPORT_DIR / "ranker_feature_importance.png",
) -> None:
    """Train the LightGBM ranker (all variants x seeds); log to MLflow; register the best."""
    # Imported here, not at the top: LightGBM and MLflow take a few seconds to load.
    from shelfsense.ranking import train as rt

    with _exit_on_known_errors():
        settings = rt.load_train_config(config)
        # Fail now, not after an hour of training, if the MLflow run would refuse to start.
        read_raw_snapshot(processed_dir)
        on_run_done = rt.mlflow_logger(settings, processed_dir, config_files=[config])
        results, boosters, spec = rt.run_training(processed_dir, settings, on_run_done)
        rt.plot_importance(results, plot)
        results.registered_version = rt.finish_in_mlflow(results, boosters, spec, settings, plot)
        rt.write_report(results, report)
        rt.log_summary(results, settings)
    logger.info("Report: %s. Feature importance chart: %s", report, plot)


@app.command("calibrate-ranker")
def calibrate_ranker(
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    config: Annotated[
        Path, typer.Option(help="YAML file with the 'calibrate:' and 'register:' settings.")
    ] = RANKER_CONFIG,
    report: Annotated[
        Path, typer.Option(help="Where to save the before/after scores as JSON.")
    ] = DEFAULT_REPORT_DIR / "ranker_calibration.json",
    plot: Annotated[
        Path, typer.Option(help="Where to save the reliability diagram (PNG).")
    ] = DEFAULT_REPORT_DIR / "ranker_reliability.png",
) -> None:
    """Calibrate ranker@staging's scores (isotonic); save the curve with the ranker."""
    # Imported here, not at the top: LightGBM and MLflow take a few seconds to load.
    from shelfsense.ranking import calibrate as rc

    with _exit_on_known_errors():
        settings = rc.load_calibration_config(config)
        # Fail now, not after scoring 28 million rows, if the MLflow run would refuse to start.
        read_raw_snapshot(processed_dir)
        booster, spec, ranker = rc.load_ranker(None, settings.model_name, settings.alias)
        logger.info(
            "Calibrating %s version %s (@%s, %s).",
            ranker["model_name"],
            ranker["version"],
            ranker["alias"],
            ranker["variant"] or "unknown variant",
        )
        results, calibration = rc.run_calibration(processed_dir, booster, spec, ranker, settings)
        rc.plot_reliability(results, plot)
        results.calibration_uri = rc.save_in_mlflow(
            results, calibration, settings, processed_dir, plot, config_files=[config]
        )
        rc.write_report(results, report)
        rc.log_summary(results)
    logger.info("Report: %s. Reliability diagram: %s", report, plot)


@app.command("segment-eval")
def segment_eval(
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    alias: Annotated[
        str, typer.Option(help="Which registered ranker to score: models:/ranker@<alias>.")
    ] = "production",
    window_days: Annotated[
        int, typer.Option(help="Days of sales behind the popularity list (the chosen baseline).")
    ] = 14,
    bootstrap: Annotated[
        int, typer.Option(help="How many times to resample customers for the spread.")
    ] = 200,
    report: Annotated[
        Path, typer.Option(help="Where to save the scores per segment as JSON.")
    ] = DEFAULT_REPORT_DIR / "segments.json",
) -> None:
    """Score popularity, retriever and ranker on the test week for new vs returning buyers."""
    # Imported here, not at the top: LightGBM and MLflow take a few seconds to load.
    from shelfsense.eval import segments as sg
    from shelfsense.ranking import calibrate as rc
    from shelfsense.ranking.train import _scorer

    with _exit_on_known_errors():
        # Fail now, not after scoring every test buyer, if the MLflow run would refuse to start.
        read_raw_snapshot(processed_dir)
        booster, spec, ranker = rc.load_ranker(None, "ranker", alias)
        logger.info("Scoring ranker version %s (@%s) per segment.", ranker["version"], alias)
        results = sg.run_segments(
            processed_dir,
            _scorer(booster),
            spec,
            ranker,
            window_days=window_days,
            bootstrap_times=bootstrap,
        )
        results.mlflow_run_id = sg.log_to_mlflow(results, processed_dir)
        sg.write_report(results, report)
        sg.log_summary(results)
    logger.info("Report: %s. MLflow run: %s", report, results.mlflow_run_id)


@app.command("bandit-regret")
def bandit_regret(
    config: Annotated[
        Path, typer.Option(help="YAML file with the 'regret:' settings.")
    ] = BANDIT_CONFIG,
    report: Annotated[
        Path, typer.Option(help="Where to save the regret numbers as JSON.")
    ] = DEFAULT_REPORT_DIR / "bandit_regret.json",
    plot: Annotated[
        Path, typer.Option(help="Where to save the regret chart (PNG).")
    ] = DEFAULT_REPORT_DIR / "bandit_regret.png",
) -> None:
    """Play every bandit policy in made-up worlds with a known best item; chart the regret."""
    from shelfsense.bandit import synthetic

    with _exit_on_known_errors():
        settings = synthetic.load_regret_config(config)
        results = synthetic.run_regret_experiment(settings)
        synthetic.write_report(results, report)
        synthetic.plot_regret(results, plot)
    logger.info("Report: %s. Chart: %s", report, plot)


@app.command("bandit-replay")
def bandit_replay(
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    config: Annotated[
        Path, typer.Option(help="YAML file with the 'replay:' settings.")
    ] = BANDIT_CONFIG,
    report: Annotated[
        Path, typer.Option(help="Where to save the results as JSON.")
    ] = DEFAULT_REPORT_DIR / "bandit_replay.json",
    plot: Annotated[Path, typer.Option(help="Where to save the chart (PNG).")] = DEFAULT_REPORT_DIR
    / "bandit_replay.png",
    log_dir: Annotated[
        Path, typer.Option(help="Where to write the logging policy's impression log.")
    ] = Path("data/logs/bandit_replay"),
    reuse_weeks: Annotated[
        bool,
        typer.Option(help="Reuse the weeks saved by an earlier run in PROCESSED_DIR/bandit/."),
    ] = False,
) -> None:
    """Run the bandit on top of ranker@staging: tune on val, replay + OPE on test, register."""
    # Imported here, not at the top: LightGBM, PyTorch and MLflow take a few seconds to load.
    from shelfsense.bandit import replay

    with _exit_on_known_errors():
        settings = replay.load_replay_config(config)
        # Fail now, not after half an hour, if the MLflow run would refuse to start.
        read_raw_snapshot(processed_dir)
        weeks, ranker, retriever = replay.prepare_weeks(processed_dir, settings, reuse_weeks)
        results, chosen = replay.run_replay(
            weeks[0], weeks[1], settings, ranker, retriever, log_dir
        )
        replay.plot_replay(results, plot)
        results.registered_version = replay.save_in_mlflow(
            results, chosen, settings, processed_dir, plot, config_files=[config]
        )
        replay.write_report(results, report)
        replay.log_summary(results)
    logger.info("Report: %s. Chart: %s. Impression log: %s", report, plot, log_dir)


@app.command("validate-impressions")
def validate_impressions(
    path: Annotated[
        Path, typer.Argument(help="Impression log directory (part-*.parquet) or one file.")
    ] = Path("data/logs/impressions"),
) -> None:
    """Check an impression log against its contract (each slot's probabilities add up to 1)."""
    from shelfsense.bandit import impressions

    with _exit_on_known_errors():
        df = impressions.read_impressions(path)
    slots = int(df["chosen"].list.len().sum())
    logger.info("Impression log OK: %d slates, %d slots, in %s", df.height, slots, path)


@app.command("sim-check")
def sim_check(
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    config: Annotated[
        Path, typer.Option(help="YAML file with the 'click:' settings.")
    ] = SIM_CONFIG,
    ranker_config: Annotated[
        Path, typer.Option(help="YAML file with the ranker's 'train:' settings (truth model).")
    ] = RANKER_CONFIG,
    report: Annotated[
        Path, typer.Option(help="Where to save the check results as JSON.")
    ] = DEFAULT_REPORT_DIR / "sim_check.json",
    reuse_world: Annotated[
        bool,
        typer.Option(help="Reuse the world saved by an earlier run in PROCESSED_DIR/sim/."),
    ] = False,
) -> None:
    """Build the simulated shoppers (truth model + test-week pools) and check their clicks."""
    # Imported here, not at the top: LightGBM and MLflow take a few seconds to load.
    from shelfsense.sim import click_model

    with _exit_on_known_errors():
        settings = click_model.load_click_config(config)
        world = click_model.prepare_world(processed_dir, settings, ranker_config, reuse_world)
        results = click_model.check_world(world, settings)
        click_model.write_report(results, report)
        click_model.log_summary(results)
    logger.info("Report: %s (all click numbers are SIMULATED)", report)
    if not results.passed:
        logger.error("At least one sanity check failed; see %s", report)
        raise typer.Exit(code=1)


@app.command("ab-test")
def ab_test(
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    config: Annotated[
        Path, typer.Option(help="YAML file with the 'click:' and 'ab:' settings.")
    ] = SIM_CONFIG,
    report: Annotated[
        Path, typer.Option(help="Where to save the A/B results as JSON.")
    ] = DEFAULT_REPORT_DIR / "ab_test.json",
    plot: Annotated[Path, typer.Option(help="Where to save the chart (PNG).")] = DEFAULT_REPORT_DIR
    / "ab_test.png",
    reuse_inputs: Annotated[
        bool,
        typer.Option(help="Reuse the vectors + novelty saved earlier in PROCESSED_DIR/sim/."),
    ] = False,
) -> None:
    """Simulated A/B test: ranker only vs ranker + bandit; CTR, coverage, novelty with CIs."""
    from shelfsense.sim import ab_test as ab
    from shelfsense.sim import click_model

    with _exit_on_known_errors():
        click = click_model.load_click_config(config)
        settings = ab.load_ab_config(config)
        world, state, policy_info = ab.load_world_and_policy(processed_dir, settings)
        inputs = ab.prepare_inputs(
            processed_dir, world, settings, str(state.get("retriever_version", "")), reuse_inputs
        )
        results = ab.run_ab_test(world, inputs, state, click, settings, policy_info)
        ab.write_report(results, report)
        ab.plot_ab(results, plot)
        ab.log_summary(results)
    logger.info("Report: %s, chart: %s (all numbers are SIMULATED)", report, plot)
    if not results.srm_passed:
        logger.error("The sample-ratio check failed: the split is broken; see %s", report)
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()


@app.command("ope-synthetic")
def ope_synthetic(
    config: Annotated[
        Path, typer.Option(help="YAML file with the 'synthetic:' settings.")
    ] = OPE_CONFIG,
    report: Annotated[
        Path, typer.Option(help="Where to save the estimator errors as JSON.")
    ] = DEFAULT_REPORT_DIR / "ope_synthetic.json",
) -> None:
    """Run IPS, SNIPS, DM and DR in made-up worlds with a known true value; report the errors."""
    from shelfsense.ope import synthetic

    with _exit_on_known_errors():
        settings = synthetic.load_synthetic_config(config)
        results = synthetic.run_synthetic_experiment(settings)
        synthetic.write_report(results, report)
    logger.info("Report: %s", report)


@app.command("ope-obd")
def ope_obd(
    reference: Annotated[
        Path, typer.Option(help="obp's numbers, from scripts/obp_reference/run_obp.py.")
    ] = DEFAULT_REPORT_DIR / "obp_reference.json",
    obd_dir: Annotated[
        Path | None,
        typer.Option(help="Open Bandit Dataset folder. Default: the one obp used."),
    ] = None,
    report: Annotated[
        Path, typer.Option(help="Where to save the comparison as JSON.")
    ] = DEFAULT_REPORT_DIR / "ope_obd.json",
) -> None:
    """Run IPS, SNIPS, DM and DR on the Open Bandit Dataset; fail if they differ from obp."""
    from shelfsense.ope import obd

    with _exit_on_known_errors():
        result = obd.compare_with_obp(obd.read_reference(reference), obd_dir)
        obd.write_report(result, report)
    logger.info("Report: %s", report)
    if not result["passed"]:
        for problem in result["problems"]:
            logger.error("%s", problem)
        raise typer.Exit(code=1)
    logger.info("All estimates match obp (%d seeds).", len(result["seeds"]))


@app.command("demo-world")
def demo_world(
    out_dir: Annotated[
        Path, typer.Option(help="Folder for the made-up shop's CSVs (H&M file format).")
    ] = Path("data/demo/raw"),
    config: Annotated[Path, typer.Option(help="YAML file with the 'world:' settings.")] = Path(
        "configs/demo.yaml"
    ),
) -> None:
    """Write the public demo's made-up shop: articles, customers and purchases.

    The files have the H&M names and columns, so `shelfsense data --raw-dir <out-dir>`
    and the rest of the pipeline run on them unchanged (docs/deploy.md).
    """
    from shelfsense.demo.world import load_config as load_world_config
    from shelfsense.demo.world import write_world

    try:
        counts = write_world(out_dir, load_world_config(config))
    except (ValueError, KeyError, FileNotFoundError) as error:
        logger.error("%s", error)
        raise typer.Exit(code=1) from error
    for name, rows in counts.items():
        logger.info("%-24s %9s rows", name, f"{rows:,}")
    logger.info("Made-up shop written to %s.", out_dir)


@app.command("seed-db")
def seed_db(
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    config: Annotated[Path, typer.Option(help="YAML file with the 'seed:' settings.")] = DB_CONFIG,
) -> None:
    """Load the catalogue and the customers (with demo customers) into MySQL.

    The database is $SHELFSENSE_DATABASE_URL (default: the Docker MySQL). Migrate it
    first with `make db-migrate`.
    """
    from sqlalchemy.exc import OperationalError

    from shelfsense.db import seed
    from shelfsense.db.session import make_engine

    engine = make_engine()
    where = engine.url.render_as_string(hide_password=True)
    try:
        with _exit_on_known_errors():
            seed.seed_database(engine, processed_dir, seed.load_config(config))
    except OperationalError as error:
        # The usual cause: MySQL isn't running, or the URL / password is wrong.
        logger.error("Can't use the database at %s: %s", where, error.orig)
        logger.error("Is MySQL running (`make db-up`), and is $SHELFSENSE_DATABASE_URL right?")
        raise typer.Exit(code=1) from error
    finally:
        engine.dispose()


@app.command("save-experiments")
def save_experiments(
    ab_report: Annotated[
        Path, typer.Option(help="The simulated A/B results from `make ab-test`.")
    ] = DEFAULT_REPORT_DIR / "ab_test.json",
    replay_report: Annotated[
        Path, typer.Option(help="The OPE estimates from `make bandit-replay`.")
    ] = Path("docs/experiments/bandit_replay.json"),
) -> None:
    """Write the simulated A/B and OPE results to MySQL's experiments table (checked first).

    The database is $SHELFSENSE_DATABASE_URL (default: the Docker MySQL). Running it
    again replaces the rows instead of adding more.
    """
    from sqlalchemy.exc import OperationalError

    from shelfsense.db import experiments
    from shelfsense.db.session import make_engine

    engine = make_engine()
    where = engine.url.render_as_string(hide_password=True)
    try:
        with _exit_on_known_errors():
            experiments.save_experiments(engine, ab_report, replay_report)
    except OperationalError as error:
        logger.error("Can't use the database at %s: %s", where, error.orig)
        logger.error("Is MySQL running (`make db-up`), and is $SHELFSENSE_DATABASE_URL right?")
        raise typer.Exit(code=1) from error
    finally:
        engine.dispose()


@app.command("load-redis")
def load_redis(
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    config: Annotated[
        Path, typer.Option(help="YAML file with the 'feature_store:' settings.")
    ] = Path("configs/serving.yaml"),
) -> None:
    """Copy one feature snapshot, every customer's purchase history and the popular list
    into Redis, where the API reads them (`make load-redis`).

    Redis is $SHELFSENSE_REDIS_URL (default: the Docker Redis on port 6379).
    """
    import redis

    from shelfsense.serving.app import redis_url
    from shelfsense.serving.feature_store import FeatureStoreError, load_feature_store
    from shelfsense.serving.models import ModelLoadError, load_serving_config

    url = redis_url()
    client = redis.Redis.from_url(url)
    try:
        with _exit_on_known_errors():
            settings = load_serving_config(config).feature_store
            load_feature_store(processed_dir, client, settings)
    except (FeatureStoreError, ModelLoadError) as error:
        logger.error("%s", error)
        raise typer.Exit(code=1) from error
    except redis.ConnectionError as error:
        logger.error("Can't reach Redis at %s: %s", url, error)
        logger.error("Is Redis running (`make redis-up`), and is $SHELFSENSE_REDIS_URL right?")
        raise typer.Exit(code=1) from error
    finally:
        client.close()


@app.command("export-logs")
def export_logs(
    out_dir: Annotated[
        Path, typer.Option(help="Folder for the Parquet copy (replaced on each run).")
    ] = Path("data/logs/export"),
    since: Annotated[
        datetime | None,
        typer.Option(help="Only rows from this UTC time on, e.g. 2026-12-01 or 2026-12-01T09:00."),
    ] = None,
    until: Annotated[datetime | None, typer.Option(help="Only rows before this UTC time.")] = None,
    chunk_rows: Annotated[
        int, typer.Option(min=1, help="Rows read from MySQL per query (one Parquet part each).")
    ] = 200_000,
) -> None:
    """Copy the impressions and events tables from MySQL to Parquet, where OPE reads them.

    The database is $SHELFSENSE_DATABASE_URL (default: the Docker MySQL).
    """
    from sqlalchemy.exc import OperationalError

    from shelfsense.db.export import export_logs as run_export
    from shelfsense.db.session import make_engine

    engine = make_engine()
    where = engine.url.render_as_string(hide_password=True)
    try:
        with _exit_on_known_errors():
            run_export(engine, out_dir, since=since, until=until, chunk_rows=chunk_rows)
    except OperationalError as error:
        logger.error("Can't use the database at %s: %s", where, error.orig)
        logger.error("Is MySQL running (`make db-up`), and is $SHELFSENSE_DATABASE_URL right?")
        raise typer.Exit(code=1) from error
    finally:
        engine.dispose()


def _on_database(action: Callable[[Engine], object]) -> None:
    """Run ``action`` on the $SHELFSENSE_DATABASE_URL engine; known failures exit with 1."""
    from sqlalchemy.exc import OperationalError

    from shelfsense.db.session import make_engine

    engine = make_engine()
    where = engine.url.render_as_string(hide_password=True)
    try:
        with _exit_on_known_errors():
            action(engine)
    except OperationalError as error:
        logger.error("Can't use the database at %s: %s", where, error.orig)
        logger.error("Is MySQL running (`make db-up`), and is $SHELFSENSE_DATABASE_URL right?")
        raise typer.Exit(code=1) from error
    finally:
        engine.dispose()


ClientOption = Annotated[
    str | None,
    typer.Option(
        help="Run mysqldump/mysql through this command, e.g. "
        "'docker compose -f docker/docker-compose.yml exec -T -e MYSQL_PWD mysql'. "
        "Default: the ones installed on this computer."
    ),
]


@app.command("db-retention")
def db_retention(
    config: Annotated[
        Path, typer.Option(help="YAML file with the 'retention:' settings.")
    ] = DB_CONFIG,
    keep_days: Annotated[
        int | None,
        typer.Option(min=1, help="Days of logs to keep in MySQL (overrides the config)."),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Only count the rows that would move.")
    ] = False,
) -> None:
    """Move impressions and events older than keep_days from MySQL to Parquet files.

    The database is $SHELFSENSE_DATABASE_URL (default: the Docker MySQL). Each chunk is
    written to disk before it is deleted, so stopping it half-way loses nothing.
    """
    from dataclasses import replace

    from shelfsense.db import retention

    with _exit_on_known_errors():
        settings = retention.load_config(config)
    if keep_days is not None:
        settings = replace(settings, keep_days=keep_days)
    _on_database(lambda engine: retention.archive_old_logs(engine, settings, dry_run=dry_run))


@app.command("backup-db")
def backup_db(
    out_dir: Annotated[Path, typer.Option(help="Folder for the backups.")] = Path("data/backups"),
    keep: Annotated[int, typer.Option(min=1, help="How many of the newest backups to keep.")] = 7,
    client: ClientOption = None,
) -> None:
    """Dump the whole database ($SHELFSENSE_DATABASE_URL) to out_dir/shelfsense-<time>.sql.gz."""
    from shelfsense.db.backup import backup_database
    from shelfsense.db.session import database_url

    with _exit_on_known_errors():
        backup_database(database_url(), out_dir, keep=keep, client=client)


@app.command("restore-db")
def restore_db(
    backup: Annotated[Path, typer.Argument(help="The .sql.gz file from `make db-backup`.")],
    yes: Annotated[
        bool, typer.Option("--yes", help="Confirm: the tables in the backup are replaced.")
    ] = False,
    client: ClientOption = None,
) -> None:
    """Load a backup into $SHELFSENSE_DATABASE_URL, replacing the tables it contains."""
    from shelfsense.db.backup import restore_database
    from shelfsense.db.session import database_url

    if not yes:
        logger.error(
            "This replaces every table in the database with the backup's copy. "
            "Add --yes (or make db-restore ... YES=1) to go ahead."
        )
        raise typer.Exit(code=1)
    with _exit_on_known_errors():
        restore_database(database_url(), backup, client=client)


@app.command("slow-queries")
def slow_queries(
    log: Annotated[
        str, typer.Argument(help="The slow-query log file, or - to read it from the input.")
    ] = "-",
    top: Annotated[int, typer.Option(min=1, help="How many kinds of query to show.")] = 10,
) -> None:
    """Sum up MySQL's slow-query log: each kind of query, how often and how slow."""
    import sys

    from shelfsense.db.slowlog import parse, report

    if log == "-":
        kinds = parse(sys.stdin)
    else:
        path = Path(log)
        if not path.is_file():
            logger.error("%s not found.", path)
            raise typer.Exit(code=1)
        with path.open(encoding="utf-8", errors="replace") as lines:
            kinds = parse(lines)
    typer.echo(report(kinds, top))


@app.command("load-test")
def load_test(
    host: Annotated[str, typer.Option(help="The running API.")] = "http://localhost:8000",
    config: Annotated[Path, typer.Option(help="YAML file with the 'loadtest:' settings.")] = Path(
        "configs/loadtest.yaml"
    ),
    report: Annotated[Path, typer.Option(help="Where to write the JSON report.")] = Path(
        "data/reports/load_test.json"
    ),
    work_dir: Annotated[
        Path, typer.Option(help="Folder for Locust's CSV files and the customer id sample.")
    ] = Path("data/reports/load_test"),
    rate: Annotated[
        list[int] | None,
        typer.Option("--rate", help="Only this rate (req/s). Repeat for more. Default: config."),
    ] = None,
    run_seconds: Annotated[
        int | None, typer.Option(min=1, help="Measured seconds per rate. Default: config.")
    ] = None,
    warm_up_seconds: Annotated[
        int | None, typer.Option(min=0, help="Unmeasured warm-up seconds. Default: config.")
    ] = None,
    allow_no_models: Annotated[
        bool,
        typer.Option(
            help="Run even if the API has no models (popular list only). Only for checking "
            "the tooling, e.g. in CI: the times then say nothing about the pipeline."
        ),
    ] = False,
) -> None:
    """Load-test `POST /v1/recommend` with Locust and report p50/p95/p99 per rate
    (`make load-test`).

    The API must already be running (`make serve`, or the `api` service in Docker), with
    the key in $SHELFSENSE_API_KEY. Customer ids are sampled from Redis
    ($SHELFSENSE_REDIS_URL). Needs Locust: `uv sync --group loadtest`.
    """
    import dataclasses

    from shelfsense.perf import loadtest as lt
    from shelfsense.serving.app import redis_url

    with _exit_on_known_errors():
        settings = lt.load_config(config)
        changes: dict[str, object] = {}
        if rate:
            changes["rates"] = tuple(sorted(rate))
        if run_seconds is not None:
            changes["run_seconds"] = run_seconds
        if warm_up_seconds is not None:
            changes["warm_up_seconds"] = warm_up_seconds
        settings = dataclasses.replace(settings, **changes)  # type: ignore[arg-type]
        result = lt.run_load_test(
            settings, host, redis_url(), work_dir, report, require_models=not allow_no_models
        )
    if result.meets_target is False:
        logger.warning(
            "The latency target was NOT met at every rate >= %d/s.", settings.target_rate
        )


class CurrentSplit(StrEnum):
    """A later split to use as the current window instead of the impression log."""

    val = "val"
    test = "test"


@app.command("drift-report")
def drift_report(
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    logs_dir: Annotated[
        Path, typer.Option(help="The impression log copied by `make export-logs`.")
    ] = Path("data/logs/export"),
    out_dir: Annotated[
        Path, typer.Option(help="Reports go to <out-dir>/<last day of the window>/.")
    ] = Path("data/reports/drift"),
    config: Annotated[Path, typer.Option(help="YAML file with the 'drift:' settings.")] = (
        DRIFT_CONFIG
    ),
    until: Annotated[
        datetime | None,
        typer.Option(help="Last day (UTC) of the window, e.g. 2026-12-20. Default: newest day."),
    ] = None,
    current_split: Annotated[
        CurrentSplit | None,
        typer.Option(
            help="Compare this split (a real H&M week) instead of the impression log, "
            "to try the report before there is traffic."
        ),
    ] = None,
    pushgateway: Annotated[
        str | None,
        typer.Option(
            envvar="SHELFSENSE_PUSHGATEWAY_URL",
            help="Prometheus Pushgateway to send the summary to, e.g. http://localhost:9091. "
            "Not set = no push.",
        ),
    ] = None,
) -> None:
    """Compare this week's requests and item mix with the training data (Evidently):
    two HTML reports + drift.json, and the drift share pushed to Prometheus
    (`make drift-report`)."""
    from urllib.error import URLError

    from shelfsense.monitoring import drift

    with _exit_on_known_errors():
        settings = drift.load_config(config)
        summary, _ = drift.drift_report(
            processed_dir,
            out_dir,
            settings,
            logs_dir=logs_dir,
            current_split=None if current_split is None else current_split.value,
            until=None if until is None else until.date(),
        )
    if pushgateway:
        try:
            drift.push_metrics(summary, pushgateway, settings.pushgateway_job)
        except (URLError, OSError) as error:
            logger.error("Can't push to the Pushgateway at %s: %s", pushgateway, error)
            logger.error("Is it running (`make prometheus-up`)? The report itself was written.")
            raise typer.Exit(code=1) from error
    else:
        logger.info("No --pushgateway (or $SHELFSENSE_PUSHGATEWAY_URL): metrics not pushed.")


@app.command("alert-drill")
def alert_drill(
    pushgateway: Annotated[
        str,
        typer.Option(
            envvar="SHELFSENSE_PUSHGATEWAY_URL",
            help="Prometheus Pushgateway that gets the made-up numbers.",
        ),
    ] = "http://localhost:9091",
    grafana: Annotated[
        str,
        typer.Option(envvar="SHELFSENSE_GRAFANA_URL", help="Grafana, to watch the alerts."),
    ] = "http://localhost:3001",
    timeout: Annotated[
        float, typer.Option(help="Give up after this many seconds.", min=60)
    ] = 600.0,
) -> None:
    """Make every Grafana alert rule fire once with made-up numbers, then clean up
    (`make alert-drill`, about 7 minutes)."""
    from urllib.error import URLError

    from shelfsense.monitoring import alert_drill as drill

    try:
        fired = drill.run_drill(pushgateway, grafana, timeout_s=timeout)
    except (URLError, OSError) as error:
        logger.error("Can't reach the Pushgateway or Grafana: %s", error)
        logger.error("Are they running (`make grafana-up`)?")
        raise typer.Exit(code=1) from error
    except drill.AlertDrillError as error:
        logger.error("%s", error)
        raise typer.Exit(code=1) from error
    for uid, seconds in fired.items():
        logger.info("Fired: %-26s after %.0f s", uid, seconds)
    logger.info("All %d alert rules fired.", len(fired))


@app.command()
def promote(
    model: Annotated[
        str, typer.Option(help="Registered model name: retriever, ranker or bandit-policy.")
    ],
    version: Annotated[str, typer.Option(help="The version to promote, e.g. 3.")],
    alias: Annotated[
        str | None,
        typer.Option(help="The alias to move. Default: the one the API loads (serving config)."),
    ] = None,
    config: Annotated[
        Path, typer.Option(help="YAML file with the API's 'models:' settings.")
    ] = Path("configs/serving.yaml"),
    gate_config: Annotated[
        Path, typer.Option(help="YAML file with the eval gate settings.")
    ] = Path("configs/release.yaml"),
) -> None:
    """Point a model's alias at another registered version (`make promote`).

    The registry is $MLFLOW_TRACKING_URI. Moving @production first runs the eval gate
    (configs/release.yaml) and refuses a version that fails it. The API reads the aliases
    when it starts, so restart it afterwards; the admin models page then shows the new
    version.
    """
    from shelfsense.serving.models import ModelLoadError
    from shelfsense.serving.promote import PromoteError, load_gate_config
    from shelfsense.serving.promote import promote as do_promote

    try:
        if alias is None:
            alias = _served_alias(model, config)
        done = do_promote(model, version, alias, gate=load_gate_config(gate_config))
    except (PromoteError, ModelLoadError, FileNotFoundError) as error:
        logger.error("%s", error)
        raise typer.Exit(code=1) from error
    if done.gate is not None:
        logger.info("Eval gate passed: %s", _gate_line(done.gate))
    before = f"version {done.previous_version}" if done.previous_version else "nothing"
    logger.info(
        "%s@%s now points at version %s (was %s), promoted at %s.",
        done.name,
        done.alias,
        done.version,
        before,
        done.promoted_at.isoformat(),
    )
    logger.info("Restart the API to serve it.")


def _served_alias(model: str, config: Path) -> str:
    """The alias the API loads for ``model`` (configs/serving.yaml)."""
    from shelfsense.serving.models import load_serving_config
    from shelfsense.serving.promote import PromoteError

    serving = load_serving_config(config)
    refs = {r.name: r.alias for r in (serving.retriever, serving.ranker, serving.bandit_policy)}
    if model not in refs:
        raise PromoteError(
            f"The API does not load a model called '{model}' ({config}); "
            f"pick one of {', '.join(refs)} or give --alias."
        )
    return refs[model]


def _gate_line(result: GateResult) -> str:
    value = "missing" if result.value is None else f"{result.value:.5f}"
    parts = [f"{result.name} v{result.version} {result.metric} = {value}"]
    if result.minimum is not None:
        parts.append(f"baseline {result.minimum:.5f}")
    if result.current_version is not None and result.current_version != result.version:
        current = "missing" if result.current_value is None else f"{result.current_value:.5f}"
        parts.append(f"now @{result.alias}: v{result.current_version} {current}")
    return ", ".join(parts)


@app.command()
def rollback(
    model: Annotated[
        str, typer.Option(help="Registered model name: retriever, ranker or bandit-policy.")
    ],
    alias: Annotated[
        str | None,
        typer.Option(help="The alias to move back. Default: the one the API loads."),
    ] = None,
    config: Annotated[
        Path, typer.Option(help="YAML file with the API's 'models:' settings.")
    ] = Path("configs/serving.yaml"),
) -> None:
    """Point a model's alias back at the version it replaced (`make rollback`).

    Undoes the last `make promote` of that alias. No eval gate: the earlier version
    passed it already. Restart the API afterwards.
    """
    from shelfsense.serving.models import ModelLoadError
    from shelfsense.serving.promote import PromoteError
    from shelfsense.serving.promote import rollback as do_rollback

    try:
        done = do_rollback(model, alias or _served_alias(model, config))
    except (PromoteError, ModelLoadError, FileNotFoundError) as error:
        logger.error("%s", error)
        raise typer.Exit(code=1) from error
    logger.info(
        "%s@%s rolled back to version %s (was %s), at %s.",
        done.name,
        done.alias,
        done.version,
        done.previous_version,
        done.promoted_at.isoformat(),
    )
    logger.info("Restart the API to serve it.")


@app.command("eval-check")
def eval_check(
    source: Annotated[str, typer.Option(help="The alias whose versions are checked.")] = "staging",
    target: Annotated[
        str, typer.Option(help="The alias they would be promoted to.")
    ] = "production",
    gate_config: Annotated[
        Path, typer.Option(help="YAML file with the eval gate settings.")
    ] = Path("configs/release.yaml"),
    report: Annotated[Path, typer.Option(help="Where to write the JSON report.")] = (
        DEFAULT_REPORT_DIR / "eval_check.json"
    ),
) -> None:
    """Run the eval gate on every model's @staging version without moving anything.

    Prints one line per model and a Markdown table for the release PR, writes the JSON
    report, and exits with 1 if any model would be refused.
    """
    import json

    from mlflow.tracking import MlflowClient

    from shelfsense.serving.promote import PromoteError, check_gate, load_gate_config
    from shelfsense.tracking import tracking_uri

    try:
        gate = load_gate_config(gate_config)
        client = MlflowClient(tracking_uri())
        results = []
        for name in gate.rules:
            version = client.get_model_version_by_alias(name, source).version
            results.append(check_gate(client, name, str(version), target, gate))
    except (PromoteError, FileNotFoundError) as error:
        logger.error("%s", error)
        raise typer.Exit(code=1) from error
    except Exception as error:  # MLflow: a model or alias is missing
        logger.error("Could not read the registry: %s", error)
        raise typer.Exit(code=1) from error
    report.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "source_alias": source,
        "target_alias": target,
        "tolerance": gate.tolerance,
        "passed": all(r.passed for r in results),
        "models": [r.to_dict() for r in results],
    }
    report.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    for result in results:
        verdict = "PASS" if result.passed else "FAIL: " + "; ".join(result.reasons)
        logger.info("%s -> %s", _gate_line(result), verdict)
    typer.echo(_gate_table(results, source, target))
    logger.info("Report: %s", report)
    if not body["passed"]:
        raise typer.Exit(code=1)


def _gate_table(results: list[GateResult], source: str, target: str) -> str:
    """The eval check as a Markdown table, ready to paste into a pull request."""

    def number(value: float | None) -> str:
        return "-" if value is None else f"{value:.5f}"

    lines = [
        f"| Model | @{source} version | Test metric | Score | Baseline | Now @{target} | Result |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        now = (
            "-" if r.current_version is None else f"v{r.current_version}: {number(r.current_value)}"
        )
        verdict = "pass" if r.passed else "**fail**"
        lines.append(
            f"| {r.name} | {r.version} | `{r.metric}` | {number(r.value)} | "
            f"{number(r.minimum)} | {now} | {verdict} |"
        )
    return "\n".join(lines)


@app.command()
def retrain(
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    data_config: Annotated[
        Path, typer.Option(help="YAML file with the 'features:' settings.")
    ] = DEFAULT_CONFIG,
    retrieval_config: Annotated[
        Path, typer.Option(help="Retriever + FAISS index settings.")
    ] = RETRIEVAL_CONFIG,
    ranker_config: Annotated[
        Path, typer.Option(help="Ranker data, training and calibration settings.")
    ] = RANKER_CONFIG,
    bandit_config: Annotated[Path, typer.Option(help="Bandit replay settings.")] = BANDIT_CONFIG,
    config: Annotated[
        Path, typer.Option(help="YAML file with the API's 'models:' settings.")
    ] = Path("configs/serving.yaml"),
    gate_config: Annotated[
        Path, typer.Option(help="YAML file with the eval gate settings.")
    ] = Path("configs/release.yaml"),
    report_dir: Annotated[
        Path, typer.Option(help="Folder for every step's report and retrain.json.")
    ] = DEFAULT_REPORT_DIR,
    replay_log_dir: Annotated[
        Path, typer.Option(help="Where the bandit replay writes its impression log.")
    ] = Path("data/logs/bandit_replay"),
    api_url: Annotated[
        str, typer.Option(help="Where the running API answers (restarted after a promotion).")
    ] = "http://localhost:8000",
    reload_cmd: Annotated[
        str, typer.Option(help="Command that restarts the API. Empty: don't restart it.")
    ] = "docker compose -f docker/docker-compose.yml restart api",
) -> None:
    """Retrain every model, then promote them together if they pass the eval gate.

    Steps: features, retriever, FAISS index, ranker data, ranker, calibration, bandit
    policy (each registers a new @staging version), then a check that the new versions
    load together, the eval gate (configs/release.yaml), the promotion of all three to the
    alias the API serves (or of none, if one fails the gate), and a restart of the API if
    one is running. Writes REPORT_DIR/retrain.json. Exits with 1 if a step fails; a
    refusal by the eval gate is a normal outcome (exit 0, nothing moves).
    """
    import json

    from shelfsense.serving.promote import PromoteError, load_gate_config
    from shelfsense.serving.retrain import (
        STEPS,
        RetrainError,
        check_models_load,
        promote_together,
        reload_api,
    )
    from shelfsense.tracking import tracking_uri

    try:  # check the settings now, not after hours of training
        gate = load_gate_config(gate_config)
        target = _served_alias("ranker", config)
    except (PromoteError, FileNotFoundError) as error:
        logger.error("%s", error)
        raise typer.Exit(code=1) from error
    start = time.perf_counter()
    steps = {
        "features": lambda: features(processed_dir, data_config),
        "train-retriever": lambda: train_retriever(
            processed_dir, retrieval_config, data_config, report_dir / "two_tower.json"
        ),
        "build-index": lambda: build_index(
            processed_dir, retrieval_config, report_dir / "faiss_index.json"
        ),
        "ranker-dataset": lambda: ranker_dataset(
            processed_dir, ranker_config, report_dir / "ranker_dataset.json"
        ),
        "train-ranker": lambda: train_ranker(
            processed_dir,
            ranker_config,
            report_dir / "ranker.json",
            report_dir / "ranker_feature_importance.png",
        ),
        "calibrate-ranker": lambda: calibrate_ranker(
            processed_dir,
            ranker_config,
            report_dir / "ranker_calibration.json",
            report_dir / "ranker_reliability.png",
        ),
        "bandit-replay": lambda: bandit_replay(
            processed_dir,
            bandit_config,
            report_dir / "bandit_replay.json",
            report_dir / "bandit_replay.png",
            replay_log_dir,
            False,
        ),
    }
    for number, name in enumerate(STEPS, start=1):
        logger.info("Retrain step %d of %d: %s", number, len(STEPS), name)
        try:
            steps[name]()
        except typer.Exit:
            logger.error("Retrain stopped at step '%s'; nothing was promoted.", name)
            raise
    uri = tracking_uri()
    try:
        decision = promote_together(
            uri, gate, target=target, check_fit=check_models_load(uri, config)
        )
    except RetrainError as error:
        logger.error("%s", error)
        raise typer.Exit(code=1) from error
    for result in decision.results:
        verdict = "PASS" if result.passed else "FAIL: " + "; ".join(result.reasons)
        logger.info("%s -> %s", _gate_line(result), verdict)
    reload, reload_error = None, None
    if decision.promoted:
        logger.info(
            "Promoted to @%s: %s.",
            target,
            ", ".join(f"{m} version {v}" for m, v in decision.versions.items()),
        )
        try:
            reload = reload_api(api_url, reload_cmd, decision.versions)
            logger.info("%s", reload.message)
        except RetrainError as error:
            reload_error = str(error)
    else:
        logger.warning(
            "The eval gate refused the new versions, so nothing was promoted: the API "
            "keeps serving the models it has."
        )
    report = report_dir / "retrain.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    body = {
        **decision.to_dict(),
        "reload": {"reloaded": False, "message": reload_error}
        if reload_error
        else (None if reload is None else reload.to_dict()),
        "seconds": round(time.perf_counter() - start, 1),
    }
    report.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    typer.echo(_gate_table(list(decision.results), decision.source, target))
    logger.info("Report: %s", report)
    if reload_error:
        logger.error("%s", reload_error)
        raise typer.Exit(code=1)
