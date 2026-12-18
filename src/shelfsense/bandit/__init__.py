"""Bandit: the exploration layer that re-ranks the ranker's top slots (design §2)."""

from pathlib import Path
from typing import Final

DEFAULT_CONFIG: Final = Path("configs/bandit.yaml")


class BanditError(ValueError):
    """A bandit setting is invalid, or the input does not fit the policy."""
