# Shortcuts for common commands. Run `make <target>`, for example `make test`.
.PHONY: install lint format typecheck test ingest validate split eda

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

# `make eda` turns the notebook into a plain Python script and runs that. It does not use a
# Jupyter kernel, because Colab's global IPython settings load Colab-only add-ons that crash
# a kernel started from our own environment. The script copy goes to EDA_EXEC_DIR.
EDA_EXEC_DIR ?= data/eda

eda:  ## Run notebooks/01_eda.ipynb on the train split; charts + eda_summary.json go to docs/experiments/
	uv run --group eda jupyter nbconvert --to python notebooks/01_eda.ipynb --output-dir $(EDA_EXEC_DIR)
	MPLBACKEND=Agg uv run --group eda python $(EDA_EXEC_DIR)/01_eda.py
