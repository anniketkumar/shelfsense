# scripts/

## create_backlog.py

Creates the project's GitHub milestones and issues from [`backlog/backlog.toml`](backlog/backlog.toml).
It runs on your own computer with your own GitHub login, so GitHub shows you as the author.

### 1. Install the GitHub CLI (`gh`) once

| System | Command |
|---|---|
| Windows | `winget install --id GitHub.cli` |
| macOS | `brew install gh` |
| Ubuntu / Debian | see <https://github.com/cli/cli/blob/trunk/docs/install_linux.md> |

Close and reopen your terminal, then check it works: `gh --version`.

### 2. Log in once

```bash
gh auth login
```

Pick **GitHub.com**, **HTTPS**, and **Login with a web browser**. Copy the one-time code it shows,
press Enter, and paste the code in the browser page that opens.

Optional, only if you want the issues added to your "ShelfSense" project board:

```bash
gh auth refresh -s project            # lets gh edit Projects
gh project list --owner anniketkumar  # the first column is the project's number
```

### 3. Dry run (changes nothing)

From the repository folder:

```bash
uv run python scripts/create_backlog.py
```

It prints every milestone and issue it would create, with the issue number each one should get.

### 4. Create them for real

```bash
uv run python scripts/create_backlog.py --apply
# or, to also put every issue on the project board (use your project's number):
uv run python scripts/create_backlog.py --apply --project 1
```

### Re-running is safe

A milestone or issue whose title already exists on GitHub is skipped, so if the script stops
halfway (no internet, rate limit), just run the same command again. The script only creates the
labels listed under `[[label]]` in the backlog file (for now just `area:eval`); if any other label
is missing it stops before creating anything.

### Editing the backlog

Change `backlog/backlog.toml`, then run `uv run pytest tests/unit/test_backlog.py` to check it.
Changing an issue's text in the file does not update an issue that already exists on GitHub.
