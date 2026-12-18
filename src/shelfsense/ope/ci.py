"""Bootstrap 95% confidence intervals for any off-policy estimate.

One OPE number on its own says nothing about how much it would move with a different week
of traffic. The **bootstrap** answers that without any formula:

1. Make a new log of the same size by drawing rounds from the real log **with
   replacement** (some rounds appear twice, some not at all).
2. Run the estimator on it.
3. Repeat ``n_boot`` times (1,000 by default). The spread of these numbers is how much the
   estimate wobbles from one log to the next.

The 95% interval runs from the 2.5th to the 97.5th percentile of the repeats (the
"percentile" bootstrap). If two policies' intervals for their *difference* include 0, the
honest verdict is "no significant difference".

Limits: rounds are treated as independent. Repeat visits by one customer are not, so on
real logs the interval is probably a little too narrow (guess; #32 can resample whole
customers instead).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from shelfsense.ope import OPEError
from shelfsense.ope.estimators import LoggedData


@dataclass(frozen=True)
class Interval:
    """An estimate with its bootstrap confidence interval.

    Attributes:
        value: the estimator on the full log (not the mean of the repeats).
        lower: lower end of the interval.
        upper: upper end of the interval.
        level: share of the repeats inside the interval, e.g. 0.95.
        std: standard deviation of the repeats (the estimate's "standard error").
        n_boot: number of repeats.
    """

    value: float
    lower: float
    upper: float
    level: float
    std: float
    n_boot: int

    def contains(self, x: float) -> bool:
        """True if ``x`` lies inside the interval (ends included)."""
        return self.lower <= x <= self.upper


def bootstrap_ci(
    data: LoggedData,
    estimator: Callable[[LoggedData], float],
    *,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap interval for ``estimator(data)``.

    Args:
        data: the logged rounds.
        estimator: any function of a :class:`LoggedData`, e.g.
            :func:`~shelfsense.ope.estimators.doubly_robust`.
        n_boot: number of resampled logs (at least 100).
        level: confidence level, between 0 and 1 (0.95 = 95%).
        seed: seeds the resampling, so the same call gives the same interval.
    """
    if n_boot < 100:
        raise OPEError(f"n_boot must be at least 100, got {n_boot}")
    if not 0 < level < 1:
        raise OPEError(f"level must be between 0 and 1, got {level}")
    rng = np.random.default_rng(seed)
    n = len(data)
    repeats = np.array([estimator(data.take(rng.integers(0, n, size=n))) for _ in range(n_boot)])
    tail = (1 - level) / 2 * 100
    lower, upper = np.percentile(repeats, [tail, 100 - tail])
    return Interval(
        value=estimator(data),
        lower=float(lower),
        upper=float(upper),
        level=level,
        std=float(repeats.std(ddof=1)),
        n_boot=n_boot,
    )
