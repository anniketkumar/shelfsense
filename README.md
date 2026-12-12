# ShelfSense

[![CI](https://github.com/anniketkumar/shelfsense/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/anniketkumar/shelfsense/actions/workflows/ci.yml)

A production-style e-commerce recommender with a contextual-bandit re-ranking layer.

Work in progress.

## Development

You need [uv](https://docs.astral.sh/uv/) and `make`. uv downloads Python 3.11 for you.

```bash
make install    # create .venv with the dev tools and set up the pre-commit git hook
make lint       # ruff: style and common mistakes
make typecheck  # mypy: type hints
make test       # pytest with a coverage report
make ingest     # raw H&M CSVs in data/raw/ -> Parquet in data/processed/, then validate
make validate   # check the Parquet files against their data contracts
```
