"""Simulator: made-up shoppers that click, so online ideas can be tried without traffic.

Every number it produces is **simulated** and must be labelled that way (PRD non-goal:
there is no real user traffic).
"""

from pathlib import Path
from typing import Final

DEFAULT_CONFIG: Final = Path("configs/sim.yaml")


class SimError(ValueError):
    """A simulator setting is invalid, or its input does not fit."""
