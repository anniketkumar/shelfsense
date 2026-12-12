# Shortcuts for common commands. Run `make <target>`, for example `make test`.
.PHONY: install lint format typecheck test ingest validate split

install:  ## Create .venv with all dev tools and set up the git hook
	uv sync
	uv run pre-commit install

lint:  ## Check style and common mistakes (changes nothing)
	uv run ruff check .
	uv run ruff format --check .

format:  ## Auto-fix what ruff can fix and reformat the code
	uv run ruff check --fix .
	uv run ruff format .

typecheck:  ## Check type hints
	uv run mypy

test:  ## Run the tests with a coverage report
	uv run pytest --cov --cov-report=term-missing

ingest:  ## Convert the raw H&M CSVs in data/raw/ to Parquet in data/processed/, then validate
	uv run python -m shelfsense.data.ingest

validate:  ## Check the Parquet files in data/processed/ against their schemas
	uv run python -m shelfsense.data.schemas

split:  ## Split data/processed/transactions.parquet into train/val/test by time (configs/data.yaml)
	uv run python -m shelfsense.data.split
