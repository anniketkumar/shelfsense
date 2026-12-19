"""Monitoring jobs that run next to the API: the weekly drift report (`make drift-report`)."""

from pathlib import Path
from typing import Final

DEFAULT_CONFIG: Final = Path("configs/drift.yaml")


class DriftError(ValueError):
    """A drift setting is invalid, or there is no data to compare."""
