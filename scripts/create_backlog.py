"""Create the ShelfSense milestones and issues on GitHub from scripts/backlog/backlog.toml.

It uses your own `gh` login, so everything is created by your account.

    uv run python scripts/create_backlog.py                     # dry run: only prints the plan
    uv run python scripts/create_backlog.py --apply             # really create what is missing
    uv run python scripts/create_backlog.py --apply --project 1 # also add issues to project #1

Safe to re-run: milestones and issues that already exist (same title) are skipped.
Needs only the Python standard library and the GitHub CLI (`gh`).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_REPO = "anniketkumar/shelfsense"
BACKLOG_FILE = Path(__file__).parent / "backlog" / "backlog.toml"
FEATURE_DONE_ITEM = "Tests added and CI green"
PAUSE_SECONDS = 1.0  # GitHub limits how fast new content can be created


@dataclass(frozen=True)
class Label:
    name: str
    color: str
    description: str


@dataclass(frozen=True)
class Milestone:
    title: str
    description: str


@dataclass(frozen=True)
class Issue:
    title: str
    branch: str
    milestone: str
    labels: list[str]
    context: str
    what: str
    acceptance: list[str]
    out_of_scope: list[str]
    notes: list[str] = field(default_factory=list)

    def body(self, number: int) -> str:
        """Render the issue body in the shape of .github/ISSUE_TEMPLATE/feature.md."""
        acceptance = list(self.acceptance)
        if "type:feature" in self.labels and FEATURE_DONE_ITEM not in acceptance:
            acceptance.append(FEATURE_DONE_ITEM)
        branch = self.branch.replace("{number}", str(number))
        notes = [f"Branch: `{branch}`", *self.notes]
        parts = [
            "## Context",
            self.context.strip(),
            "## What",
            self.what.strip(),
            "## Acceptance criteria",
            "\n".join(f"- [ ] {item}" for item in acceptance),
            "## Out of scope",
            "\n".join(f"- {item}" for item in self.out_of_scope),
            "## Notes",
            "\n".join(f"- {item}" for item in notes),
        ]
        return "\n\n".join(parts) + "\n"


@dataclass(frozen=True)
class Backlog:
    labels: list[Label]
    milestones: list[Milestone]
    issues: list[Issue]


def load_backlog(path: Path = BACKLOG_FILE) -> Backlog:
    """Read the TOML file into milestones and issues."""
    with path.open("rb") as f:
        data = tomllib.load(f)
    labels = [Label(**lb) for lb in data.get("label", [])]
    milestones = [Milestone(**m) for m in data.get("milestone", [])]
    issues = [Issue(**i) for i in data.get("issue", [])]
    return Backlog(labels, milestones, issues)


def validate(backlog: Backlog) -> list[str]:
    """Return a list of problems in the backlog file (empty means it is fine)."""
    problems: list[str] = []
    milestone_titles = {m.title for m in backlog.milestones}
    if len(milestone_titles) != len(backlog.milestones):
        problems.append("two milestones share a title")
    seen: set[str] = set()
    for issue in backlog.issues:
        where = f"issue {issue.title!r}"
        if issue.title in seen:
            problems.append(f"{where}: duplicate title")
        seen.add(issue.title)
        if issue.milestone not in milestone_titles:
            problems.append(f"{where}: unknown milestone {issue.milestone!r}")
        for prefix in ("type:", "area:", "priority:"):
            if not any(label.startswith(prefix) for label in issue.labels):
                problems.append(f"{where}: needs a {prefix}* label")
        if not issue.acceptance:
            problems.append(f"{where}: no acceptance criteria")
    return problems


# ---------------------------------------------------------------- GitHub calls


def gh_api(path: str, method: str = "GET", payload: dict[str, Any] | None = None) -> Any:
    """Call the GitHub REST API through the `gh` CLI and return the parsed JSON."""
    cmd = ["gh", "api", "--method", method, path]
    if payload is not None:
        cmd += ["--input", "-"]
    result = subprocess.run(
        cmd,
        input=json.dumps(payload) if payload is not None else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if result.returncode != 0:
        sys.exit(f"gh api {method} {path} failed:\n{result.stderr.strip()}")
    return json.loads(result.stdout) if result.stdout.strip() else None


def gh_list(path: str) -> list[Any]:
    """Fetch every page of a list endpoint."""
    items: list[Any] = []
    page = 1
    while True:
        sep = "&" if "?" in path else "?"
        batch = gh_api(f"{path}{sep}per_page=100&page={page}")
        items.extend(batch)
        if len(batch) < 100:
            return items
        page += 1


def add_to_project(owner: str, project: int, issue_url: str) -> None:
    """Add an issue to a user-owned GitHub Project (adding it twice does nothing)."""
    cmd = ["gh", "project", "item-add", str(project), "--owner", owner, "--url", issue_url]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    if result.returncode != 0:
        sys.exit(
            f"Adding {issue_url} to project {project} failed:\n{result.stderr.strip()}\n"
            "Tip: run `gh auth refresh -s project` once, then re-run this script."
        )


# ---------------------------------------------------------------- main


def run(repo: str, apply: bool, project: int | None) -> None:
    backlog = load_backlog()
    problems = validate(backlog)
    if problems:
        sys.exit("backlog.toml has problems:\n- " + "\n- ".join(problems))

    mode = "APPLY" if apply else "DRY RUN (nothing is created; add --apply to create)"
    print(f"Repository: {repo}\nMode: {mode}\n")

    # Labels: create the ones listed in backlog.toml; every other label must already exist.
    existing_labels = {label["name"] for label in gh_list(f"repos/{repo}/labels")}
    declared = {label.name for label in backlog.labels}
    used = {lb for i in backlog.issues for lb in i.labels}
    missing = sorted(used - existing_labels - declared)
    if missing:
        sys.exit(f"These labels do not exist on GitHub yet: {', '.join(missing)}")
    print("Labels")
    for label in backlog.labels:
        if label.name in existing_labels:
            print(f"  exists   {label.name}")
            continue
        print(f"  create   {label.name}")
        if apply:
            gh_api(
                f"repos/{repo}/labels",
                "POST",
                {"name": label.name, "color": label.color, "description": label.description},
            )
            time.sleep(PAUSE_SECONDS)

    # Milestones: create the missing ones, remember every milestone's number.
    milestone_numbers = {
        m["title"]: m["number"] for m in gh_list(f"repos/{repo}/milestones?state=all")
    }
    print("\nMilestones")
    for m in backlog.milestones:
        if m.title in milestone_numbers:
            print(f"  exists   {m.title}")
            continue
        print(f"  create   {m.title}")
        if apply:
            created = gh_api(
                f"repos/{repo}/milestones",
                "POST",
                {"title": m.title, "description": m.description},
            )
            milestone_numbers[m.title] = created["number"]
            time.sleep(PAUSE_SECONDS)

    # Issues: issues and pull requests share one number sequence, so the next
    # number is the highest existing one plus one.
    existing = gh_list(f"repos/{repo}/issues?state=all")
    by_title = {item["title"]: item for item in existing if "pull_request" not in item}
    next_number = max((item["number"] for item in existing), default=0) + 1

    print("\nIssues")
    for issue in backlog.issues:
        if issue.title in by_title:
            found = by_title[issue.title]
            print(f"  exists   #{found['number']:<4} {issue.title}")
            if apply and project is not None:
                add_to_project(repo.split("/")[0], project, found["html_url"])
            continue
        print(f"  create   #{next_number:<4} {issue.title}  [{issue.milestone}]")
        if apply:
            payload = {
                "title": issue.title,
                "body": issue.body(next_number),
                "labels": issue.labels,
                "milestone": milestone_numbers[issue.milestone],
            }
            created = gh_api(f"repos/{repo}/issues", "POST", payload)
            if created["number"] != next_number:
                # Someone else took a number meanwhile: fix the branch name in the body.
                gh_api(
                    f"repos/{repo}/issues/{created['number']}",
                    "PATCH",
                    {"body": issue.body(created["number"])},
                )
            next_number = created["number"]
            if project is not None:
                add_to_project(repo.split("/")[0], project, created["html_url"])
            time.sleep(PAUSE_SECONDS)
        next_number += 1

    print("\nDone." if apply else "\nDry run finished. Re-run with --apply to create these.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--repo", default=DEFAULT_REPO, help="owner/name (default: %(default)s)")
    parser.add_argument("--apply", action="store_true", help="really create (default: dry run)")
    parser.add_argument("--project", type=int, help="also add issues to this user Project number")
    args = parser.parse_args(argv)
    if shutil.which("gh") is None:
        sys.exit("The GitHub CLI `gh` is not installed. See scripts/README.md.")
    run(args.repo, args.apply, args.project)


if __name__ == "__main__":
    main()
