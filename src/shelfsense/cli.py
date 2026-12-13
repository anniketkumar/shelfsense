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
    shelfsense ablate-ranker    retrain the ranker without each feature group in turn

The Makefile calls these (``make ingest``, ``make data`` ...).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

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
from shelfsense.ranking import DEFAULT_CONFIG as RANKER_CONFIG
from shelfsense.ranking import RankingError
from shelfsense.retrieval import DEFAULT_CONFIG as RETRIEVAL_CONFIG
from shelfsense.retrieval import RetrievalError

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
        RetrievalError,
        RankingError,
        SnapshotError,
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


@app.command("ablate-ranker")
def ablate_ranker(
    processed_dir: ProcessedDir = DEFAULT_OUT_DIR,
    config: Annotated[
        Path, typer.Option(help="YAML file with the 'train:' settings (seeds, LightGBM params).")
    ] = RANKER_CONFIG,
    ablation_config: Annotated[
        Path, typer.Option(help="YAML file with the feature groups to leave out.")
    ] = Path("configs/ablation_ranker.yaml"),
    report: Annotated[
        Path, typer.Option(help="Where to save the scores as JSON (rewritten after each setting).")
    ] = DEFAULT_REPORT_DIR / "ranker_ablation.json",
    plot: Annotated[
        Path, typer.Option(help="Where to save the ablation chart (PNG).")
    ] = DEFAULT_REPORT_DIR / "ranker_ablation.png",
    resume: Annotated[
        bool, typer.Option(help="Keep the settings already in the report; train only the rest.")
    ] = False,
) -> None:
    """Retrain the ranker without each feature group in turn; log every model to MLflow."""
    # Imported here, not at the top: LightGBM and MLflow take a few seconds to load.
    from shelfsense.ranking import ablation as ra
    from shelfsense.ranking import train as rt

    with _exit_on_known_errors():
        train_settings = rt.load_train_config(config)
        settings = ra.load_ablation_config(ablation_config)
        previous = ra.read_report(report) if resume and report.is_file() else None
        # Fail now, not after an hour of training, if the MLflow run would refuse to start.
        read_raw_snapshot(processed_dir)
        on_run_done = ra.mlflow_logger(
            train_settings, settings, processed_dir, config_files=[config, ablation_config]
        )
        results = ra.run_ablation(
            processed_dir,
            train_settings,
            settings,
            previous=previous,
            on_run_done=on_run_done,
            on_setting_done=lambda partial: ra.write_report(partial, report),
        )
        ra.write_report(results, report)
        ra.plot_ablation(results, plot)
        ra.log_summary(results)
    logger.info("Report: %s. Chart: %s", report, plot)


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


if __name__ == "__main__":
    app()
