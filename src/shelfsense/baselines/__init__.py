"""Simple, non-learned recommenders that every real model has to beat.

This file stays tiny on purpose: the CLI imports it on every command, while the
baseline modules themselves (which import MLflow, a slow import) load only when used.
"""

from pathlib import Path
from typing import Final

DEFAULT_CONFIG: Final = Path("configs/baselines.yaml")
DEFAULT_REPORT_DIR: Final = Path("data/reports")


class BaselineError(ValueError):
    """The baseline config is invalid or the split files are missing or unusable."""
