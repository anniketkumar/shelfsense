"""Off-policy evaluation (OPE): score a new policy using only the logs of the old one."""

from pathlib import Path
from typing import Final

DEFAULT_CONFIG: Final = Path("configs/ope.yaml")


class OPEError(ValueError):
    """The logged data or a setting does not fit the estimator."""
