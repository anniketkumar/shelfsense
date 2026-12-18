"""Checks for scripts/backlog/backlog.toml and the issue bodies the script renders."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "create_backlog.py"


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("create_backlog", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["create_backlog"] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


def test_backlog_file_has_no_problems(script: ModuleType) -> None:
    backlog = script.load_backlog()
    assert script.validate(backlog) == []
    assert [label.name for label in backlog.labels] == ["area:eval"]
    assert len(backlog.milestones) == 10
    assert len(backlog.issues) == 65


def test_titles_have_no_task_or_milestone_labels(script: ModuleType) -> None:
    for issue in script.load_backlog().issues:
        lowered = issue.title.lower()
        assert "task" not in lowered
        assert "milestone" not in lowered
        assert not any(f"m{n}" in lowered.split() for n in range(10))


def test_body_follows_the_feature_template(script: ModuleType) -> None:
    issue = script.load_backlog().issues[3]  # first data issue, a type:feature
    body = issue.body(10)
    headings = [line for line in body.splitlines() if line.startswith("## ")]
    assert headings == [
        "## Context",
        "## What",
        "## Acceptance criteria",
        "## Out of scope",
        "## Notes",
    ]
    assert "- [ ] Tests added and CI green" in body
    assert "`feature/10-ingest-raw`" in body
    assert "{number}" not in body


def test_validate_catches_an_unknown_milestone(script: ModuleType) -> None:
    backlog = script.load_backlog()
    bad = script.Issue(
        title="x",
        branch="feature/{number}-x",
        milestone="nope",
        labels=["type:feature", "area:data", "priority:P0"],
        context="c",
        what="w",
        acceptance=["a"],
        out_of_scope=["o"],
    )
    broken = script.Backlog(backlog.labels, backlog.milestones, [*backlog.issues, bad])
    assert any("unknown milestone" in p for p in script.validate(broken))
