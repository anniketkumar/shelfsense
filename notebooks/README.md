# Notebooks

Notebooks are for **exploring** the data. Code in `src/` never imports them (a test checks this).

| Notebook | What it answers | Write-up |
| --- | --- | --- |
| `01_eda.ipynb` | Popularity long tail, repeat buying, seasonality and drift, cold start | [`docs/experiments/eda.md`](../docs/experiments/eda.md) |

## Running

1. Make the data first: `make ingest` then `make split`.
2. Run `make eda`. It runs the notebook's code from top to bottom as a plain Python script
   (no Jupyter kernel needed), prints every summary, and saves:
   - charts to `docs/experiments/figures/eda/`,
   - every quoted number to `docs/experiments/eda_summary.json`,
   - the script copy it ran to `data/eda/01_eda.py`, which git ignores.

On the full H&M data it runs on Colab (CPU). The last cell prints the run time and peak memory.

## Rules

- **Commit notebooks without outputs.** Outputs can contain rows of H&M data, which the
  licence does not let us share (`docs/data_licences.md`). Only aggregate charts and numbers
  go in the repo. Clear outputs with:

  ```bash
  uv run --group eda jupyter nbconvert --clear-output --inplace notebooks/01_eda.ipynb
  ```

- Only read the **train** split when making design choices. Val and test are for scoring.
