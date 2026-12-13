"""Ranking: the LightGBM model that orders the retriever's ~200 candidates (ADR-003)."""

from pathlib import Path
from typing import Final

DEFAULT_CONFIG: Final = Path("configs/ranker.yaml")


class RankingError(ValueError):
    """The ranker config is invalid or its input data is missing or unusable."""
