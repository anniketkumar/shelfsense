"""Retrieval: the two-tower model that narrows the catalogue to ~200 candidates (ADR-001)."""

from pathlib import Path
from typing import Final

DEFAULT_CONFIG: Final = Path("configs/retrieval.yaml")


class RetrievalError(ValueError):
    """The retrieval config is invalid or a model input has the wrong shape."""
