"""Guards for notebooks/: the licence rule and the "never imported" rule from issue #13.

- A committed notebook must have no outputs. Outputs can hold printed rows of H&M data,
  and the licence forbids sharing those (docs/data_licences.md). Charts are saved as
  separate image files instead.
- Code in src/ must never import a notebook. Notebooks are for exploring, not for reuse.
- Every chart linked from docs/experiments/eda.md must exist.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
SRC_FILES = sorted((ROOT / "src").rglob("*.py"))
EDA_DOC = ROOT / "docs" / "experiments" / "eda.md"


def load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        notebook: dict[str, Any] = json.load(f)
    return notebook


def code_cells(notebook: dict[str, Any]) -> list[str]:
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


def test_there_is_an_eda_notebook() -> None:
    assert ROOT / "notebooks" / "01_eda.ipynb" in NOTEBOOKS


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_has_no_outputs(path: Path) -> None:
    notebook = load(path)
    dirty = [
        i
        for i, cell in enumerate(notebook["cells"])
        if cell["cell_type"] == "code" and (cell.get("outputs") or cell.get("execution_count"))
    ]
    assert not dirty, (
        f"{path.name}: cells {dirty} still have outputs. Clear them with "
        f"`uv run --group eda jupyter nbconvert --clear-output --inplace notebooks/{path.name}`"
    )


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_code_is_valid_python(path: Path) -> None:
    for i, source in enumerate(code_cells(load(path))):
        # Lines starting with ! or % are Jupyter shell/magic commands, not Python.
        python = "\n".join(
            "" if line.lstrip().startswith(("!", "%")) else line for line in source.splitlines()
        )
        try:
            ast.parse(python)
        except SyntaxError as error:
            pytest.fail(f"{path.name} cell {i}: {error}")


@pytest.mark.parametrize("path", SRC_FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_src_never_imports_notebooks(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert ".ipynb" not in text, f"{path} mentions a notebook file"
    for node in ast.walk(ast.parse(text)):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        assert not any(n.split(".")[0] == "notebooks" for n in names), f"{path} imports notebooks"


def test_eda_doc_charts_exist() -> None:
    links = re.findall(r"\]\(([^)]+\.png)\)", EDA_DOC.read_text(encoding="utf-8"))
    assert links, "eda.md should link at least one chart"
    missing = [link for link in links if not (EDA_DOC.parent / link).is_file()]
    assert not missing, f"eda.md links charts that don't exist: {missing}"
