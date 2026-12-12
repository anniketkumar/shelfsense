# ShelfSense

[![CI](https://github.com/anniketkumar/shelfsense/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/anniketkumar/shelfsense/actions/workflows/ci.yml)

A production-style e-commerce recommender with a contextual-bandit re-ranking layer.

Work in progress.

## Development

You need [uv](https://docs.astral.sh/uv/) and `make`. uv downloads Python 3.11 for you.

```bash
make install      # create .venv with the dev tools and set up the pre-commit git hook
make lint         # ruff: style and common mistakes
make typecheck    # mypy: type hints
make test         # pytest with a coverage report
make data         # rebuild all data from the raw H&M CSVs in data/raw/: ingest, validate, split
make ingest       # raw CSVs -> Parquet in data/processed/, then validate
make validate     # check the Parquet files against their data contracts
make split        # train / val / test by time (settings in configs/data.yaml)
make data-sample  # the same as `make data`, on a small made-up sample (no download needed)
```

The `make` data targets call the `shelfsense` command, which `uv sync` installs.
Run `uv run shelfsense --help` to see every command and option, and change folders for one
run with, for example, `make data RAW_DIR=/content/raw PROCESSED_DIR=/content/processed`.
