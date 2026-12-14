"""Off-policy estimators: IPS, SNIPS, Direct Method and Doubly Robust.

The question
------------
Policy A (the **logging policy**) served real traffic and we logged, for every request:
the context, which candidate it showed (the **action**), the reward (click = 1, no click
= 0) and the **propensity**, the chance A had of showing that candidate. We now have a
new policy B (the **target policy**) and want its **value**: the average reward it *would*
have earned on the same traffic. We cannot just replay the log, because B would often have
shown something else, and we never saw how the customer reacts to that.

The four estimators answer it in different ways (``n`` logged rounds, ``π(a|x)`` = the
target policy's chance of action ``a`` in context ``x``, ``p`` = the logged propensity):

* **IPS** (Inverse Propensity Scoring): ``mean(w · r)`` with weight ``w = π(a|x) / p``.
  A round B would have played twice as often as A counts twice; a round B would never play
  counts 0. On average this is exactly right (**unbiased**) as long as A gave every action
  B might pick a chance above 0. Its weakness is **variance**: when A rarely showed an
  action (tiny ``p``) that B likes, one lucky click gets a huge weight and the estimate
  jumps around a lot from one log to the next.
* **SNIPS** (Self-Normalised IPS): ``sum(w · r) / sum(w)``. Divides by the weights' own
  total instead of ``n``, so one huge weight also inflates the bottom of the fraction and
  is partly cancelled. Much steadier than IPS; slightly biased on small logs (the bias
  vanishes as the log grows).
* **DM** (Direct Method): ignore the weights; use a **reward model** ``q̂(x, a)`` (a guess
  of the click chance of every action) and average ``Σ_a π(a|x) · q̂(x, a)``. Very steady,
  but exactly as wrong as the model: if ``q̂`` is off, DM is off by the same amount, and no
  amount of data fixes it.
* **DR** (Doubly Robust): start from DM, then fix its mistake on the action that was
  really shown, with an IPS weight: ``DM + mean(w · (r - q̂(x, a)))``. It is right on
  average if **either** the propensities **or** the reward model are right (hence
  "doubly" robust), and when the model is decent the correction term is small, so it
  keeps most of DM's steadiness.

All four take a :class:`LoggedData`. Each logged round is one decision among a fixed list of
``n_actions`` slots (for ShelfSense: the candidate positions of one request). An action a
policy cannot pick in a round (for example a padding slot) just gets probability 0.

**Clipping** (optional, IPS and DR): cap every weight at ``clip``. Fewer wild jumps
(lower variance) in exchange for some bias towards the logging policy. Off by default.

The argument names follow the ``obp`` library (``action_dist``, ``pscore``), so #31 can
compare these numbers with ``obp``'s own estimators on the Open Bandit Dataset.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from shelfsense.ope import OPEError

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

#: A row of ``action_dist`` may miss 1 by this much (rounding).
SUM_TOLERANCE: Final = 1e-6


@dataclass(frozen=True)
class LoggedData:
    """What the logging policy did, plus what the target policy would have done.

    Attributes:
        action: index of the action shown in each round, shape ``(n,)``.
        reward: reward observed for it (a click = 1.0), shape ``(n,)``.
        pscore: the logging policy's probability of that action (its propensity),
            each in ``(0, 1]``, shape ``(n,)``.
        action_dist: the **target** policy's probability of every action in each round,
            rows add up to 1, shape ``(n, n_actions)``.
        estimated_rewards: the reward model's guess ``q̂(x, a)`` for every action, shape
            ``(n, n_actions)``. Only DM and DR need it.
    """

    action: IntArray
    reward: FloatArray
    pscore: FloatArray
    action_dist: FloatArray
    estimated_rewards: FloatArray | None = None

    def __post_init__(self) -> None:
        action = np.asarray(self.action)
        reward = np.asarray(self.reward, dtype=np.float64)
        pscore = np.asarray(self.pscore, dtype=np.float64)
        dist = np.asarray(self.action_dist, dtype=np.float64)
        n = action.shape[0] if action.ndim == 1 else -1
        if n < 1 or reward.shape != (n,) or pscore.shape != (n,):
            raise OPEError(
                "action, reward and pscore must be 1-D with the same length (at least 1); got "
                f"{action.shape}, {reward.shape}, {pscore.shape}"
            )
        if dist.ndim != 2 or dist.shape[0] != n or dist.shape[1] < 1:
            raise OPEError(f"action_dist must have shape (n={n}, n_actions); got {dist.shape}")
        if not np.issubdtype(action.dtype, np.integer):
            raise OPEError(f"action must hold integer indices; got dtype {action.dtype}")
        if action.min() < 0 or action.max() >= dist.shape[1]:
            raise OPEError(f"action indices must be in 0..{dist.shape[1] - 1}")
        if not np.all(np.isfinite(reward)):
            raise OPEError("reward has NaN or infinite values")
        bad = ~((pscore > 0) & (pscore <= 1))
        if bad.any():
            raise OPEError(
                f"pscore must be in (0, 1]; {int(bad.sum())} round(s) are not, e.g. "
                f"round {int(np.argmax(bad))} has {pscore[np.argmax(bad)]}"
            )
        if np.any(dist < 0) or not np.all(np.isfinite(dist)):
            raise OPEError("action_dist has negative, NaN or infinite values")
        off = np.abs(dist.sum(axis=1) - 1) > SUM_TOLERANCE
        if off.any():
            raise OPEError(
                f"action_dist rows must add up to 1; {int(off.sum())} round(s) do not, e.g. "
                f"round {int(np.argmax(off))} adds up to {dist[np.argmax(off)].sum():.6f}"
            )
        estimated = self.estimated_rewards
        if estimated is not None:
            estimated = np.asarray(estimated, dtype=np.float64)
            if estimated.shape != dist.shape:
                raise OPEError(
                    f"estimated_rewards must have shape {dist.shape} (like action_dist); "
                    f"got {estimated.shape}"
                )
            if not np.all(np.isfinite(estimated)):
                raise OPEError("estimated_rewards has NaN or infinite values")
        object.__setattr__(self, "action", action.astype(np.int64))
        object.__setattr__(self, "reward", reward)
        object.__setattr__(self, "pscore", pscore)
        object.__setattr__(self, "action_dist", dist)
        object.__setattr__(self, "estimated_rewards", estimated)

    def __len__(self) -> int:
        return int(self.action.shape[0])

    @property
    def n_actions(self) -> int:
        """Number of action slots per round."""
        return int(self.action_dist.shape[1])

    def take(self, rows: IntArray) -> LoggedData:
        """A new log made of the given rounds (repeats allowed): used by the bootstrap."""
        return LoggedData(
            self.action[rows],
            self.reward[rows],
            self.pscore[rows],
            self.action_dist[rows],
            None if self.estimated_rewards is None else self.estimated_rewards[rows],
        )


def importance_weights(data: LoggedData, clip: float | None = None) -> FloatArray:
    """``w = π(a|x) / p`` per round: how much more (or less) the target would play it.

    Args:
        data: the log.
        clip: if given, cap every weight at this value (must be above 0).
    """
    target = data.action_dist[np.arange(len(data)), data.action]
    weights: FloatArray = target / data.pscore
    if clip is not None:
        if not clip > 0:
            raise OPEError(f"clip must be above 0, got {clip}")
        weights = np.minimum(weights, clip)
    return weights


def ips(data: LoggedData, clip: float | None = None) -> float:
    """Inverse Propensity Scoring: ``mean(w · r)``."""
    return float(np.mean(importance_weights(data, clip) * data.reward))


def snips(data: LoggedData) -> float:
    """Self-Normalised IPS: ``sum(w · r) / sum(w)``; 0 if every weight is 0."""
    weights = importance_weights(data)
    total = weights.sum()
    if total == 0:
        return 0.0
    return float(np.sum(weights * data.reward) / total)


def direct_method(data: LoggedData) -> float:
    """Direct Method: ``mean(Σ_a π(a|x) · q̂(x, a))``; trusts the reward model fully."""
    return float(np.mean(_model_value(data)))


def doubly_robust(data: LoggedData, clip: float | None = None) -> float:
    """Doubly Robust: DM plus an IPS-weighted fix of the model's error on the shown action."""
    estimated = _require_model(data)
    rows = np.arange(len(data))
    residual = data.reward - estimated[rows, data.action]
    return float(np.mean(_model_value(data) + importance_weights(data, clip) * residual))


def _require_model(data: LoggedData) -> FloatArray:
    if data.estimated_rewards is None:
        raise OPEError("DM and DR need estimated_rewards (a reward model's guesses)")
    return data.estimated_rewards


def _model_value(data: LoggedData) -> FloatArray:
    out: FloatArray = np.sum(data.action_dist * _require_model(data), axis=1)
    return out


#: Every estimator by its short name, as used in configs and reports.
ESTIMATORS: Final[dict[str, Callable[[LoggedData], float]]] = {
    "ips": ips,
    "snips": snips,
    "dm": direct_method,
    "dr": doubly_robust,
}


def estimate_all(data: LoggedData, names: tuple[str, ...] | None = None) -> dict[str, float]:
    """Run several estimators (all four by default) on the same log."""
    chosen = tuple(ESTIMATORS) if names is None else names
    unknown = set(chosen) - set(ESTIMATORS)
    if unknown:
        raise OPEError(f"Unknown estimator(s) {sorted(unknown)}; choose from {sorted(ESTIMATORS)}")
    return {name: ESTIMATORS[name](data) for name in chosen}
