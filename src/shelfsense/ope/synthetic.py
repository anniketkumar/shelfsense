"""A made-up world where the true value of a policy is known, to check the OPE estimators.

On real logs we never learn what the target policy would really have earned, so we cannot
tell which estimator is closest. Here we make the world up:

* ``n_actions`` items, each with a hidden feature vector; every round draws a random
  context (``context_dim`` numbers);
* the **true click chance** of an item is ``sigmoid(logit)`` with
  ``logit = 2 · (context · item) / √context_dim + item bias`` (biases around -1.5, so the
  average item is clicked about 28 % of the time);
* the **logging policy** (the old one that made the log) is a softmax over a score that
  is only partly the true logit (30 %) and mostly an unrelated direction: a mediocre
  policy that still gives every item some chance;
* the **target policy** (the new one we want to judge) is a softmax over the true logit
  with ``target_temperature`` (higher = greedier), so it really is better;
* its **true value** is ``mean over contexts of Σ_a π(a|x) · click chance(x, a)``,
  computed on ``truth_contexts`` fresh contexts (no clicks drawn, so no noise to speak of).

Each seed makes one world, then draws ``n_logs`` independent logs of ``n_rounds`` rounds
from it and runs every estimator on each. Over those logs we measure every estimator's
**bias** (mean estimate - truth), **spread** (standard deviation of the estimates) and
**RMSE** (root mean squared error, both combined: the "how far off is one run" number).

DM and DR need a reward model, fitted on each log. Two are tried, so the report shows what
happens when the model is decent and when it is poor:

* ``per_action``: one straight-line (ridge) model per item, on ``[1, context]``. The truth
  is an S-curve, so it is close but not exact.
* ``additive``: one model for all items, ``item bias + context weights``. Every item moves
  the same way with the context, so it cannot personalise: a poor model.

The confidence intervals are checked too: for ``ci_logs`` logs per seed, how often the 95%
bootstrap interval contains the true value ("coverage"; should be about 0.95).

Run it with ``make ope-synthetic`` or ``shelfsense ope-synthetic``.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Final

import numpy as np
import yaml

from shelfsense.ope import DEFAULT_CONFIG, OPEError
from shelfsense.ope.ci import bootstrap_ci
from shelfsense.ope.estimators import ESTIMATORS, FloatArray, IntArray, LoggedData

logger = logging.getLogger(__name__)

DEFAULT_REPORT: Final = Path("data/reports/ope_synthetic.json")

#: The reward models tried, by name.
REWARD_MODELS: Final = ("per_action", "additive")

#: Share of the logging policy's score that is the true logit (the rest is unrelated).
LOGGING_TRUE_SHARE: Final = 0.3

#: Ridge strength of the reward models.
RIDGE_L2: Final = 1.0


def sigmoid(z: FloatArray) -> FloatArray:
    """``1 / (1 + e^-z)``: turns any number into a probability."""
    out: FloatArray = 1.0 / (1.0 + np.exp(-z))
    return out


def softmax(scores: FloatArray) -> FloatArray:
    """Row-wise softmax: higher score, higher probability; every row adds up to 1."""
    shifted = scores - scores.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    out: FloatArray = e / e.sum(axis=1, keepdims=True)
    return out


@dataclass(frozen=True)
class ClickWorld:
    """A made-up world with known click chances, a logging policy and a target policy."""

    n_actions: int = 10
    context_dim: int = 5
    logging_temperature: float = 1.0
    target_temperature: float = 3.0
    seed: int = 0
    items: FloatArray = field(init=False, repr=False)
    bias: FloatArray = field(init=False, repr=False)
    other: FloatArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.n_actions < 2 or self.context_dim < 1:
            raise OPEError("n_actions must be at least 2 and context_dim at least 1")
        if not (self.logging_temperature >= 0 and self.target_temperature >= 0):
            raise OPEError("temperatures must be 0 or more")
        rng = np.random.default_rng([self.seed, 1])
        object.__setattr__(self, "items", rng.standard_normal((self.n_actions, self.context_dim)))
        object.__setattr__(self, "bias", rng.normal(-1.5, 0.5, self.n_actions))
        object.__setattr__(self, "other", rng.standard_normal((self.n_actions, self.context_dim)))

    def contexts(self, n: int, rng: np.random.Generator) -> FloatArray:
        """``n`` random contexts."""
        out: FloatArray = rng.standard_normal((n, self.context_dim))
        return out

    def true_logit(self, x: FloatArray) -> FloatArray:
        """Shape ``(n, n_actions)``; the click chance is its sigmoid."""
        out: FloatArray = 2 * x @ self.items.T / np.sqrt(self.context_dim) + self.bias
        return out

    def click_chance(self, x: FloatArray) -> FloatArray:
        """The true expected reward of every action in every context."""
        return sigmoid(self.true_logit(x))

    def logging_policy(self, x: FloatArray) -> FloatArray:
        """The old policy's probabilities (the propensities come from here)."""
        unrelated = x @ self.other.T / np.sqrt(self.context_dim)
        score = LOGGING_TRUE_SHARE * self.true_logit(x) + unrelated
        return softmax(self.logging_temperature * score)

    def target_policy(self, x: FloatArray) -> FloatArray:
        """The new policy's probabilities: a softmax over the true logit."""
        return softmax(self.target_temperature * self.true_logit(x))

    def true_value(self, policy: str, n_contexts: int, rng: np.random.Generator) -> float:
        """Expected clicks per round of ``"target"`` or ``"logging"``, on fresh contexts."""
        x = self.contexts(n_contexts, rng)
        dist = self.target_policy(x) if policy == "target" else self.logging_policy(x)
        return float(np.mean(np.sum(dist * self.click_chance(x), axis=1)))

    def draw_log(
        self, n_rounds: int, rng: np.random.Generator
    ) -> tuple[FloatArray, IntArray, FloatArray, FloatArray]:
        """Let the logging policy serve ``n_rounds`` requests.

        Returns:
            contexts, the shown action, the click (0/1) and its propensity.
        """
        x = self.contexts(n_rounds, rng)
        dist = self.logging_policy(x)
        # Inverse-CDF draw: the first action whose running total passes a uniform number.
        cumulative = dist.cumsum(axis=1)
        cumulative[:, -1] = 1.0
        action: IntArray = (cumulative > rng.random((n_rounds, 1))).argmax(axis=1).astype(np.int64)
        rows = np.arange(n_rounds)
        clicks: FloatArray = (rng.random(n_rounds) < self.click_chance(x)[rows, action]).astype(
            np.float64
        )
        return x, action, clicks, dist[rows, action]


def fit_reward_model(
    kind: str, x: FloatArray, action: IntArray, reward: FloatArray, n_actions: int
) -> FloatArray:
    """Fit a reward model on a log; return its guess for every action of every logged round.

    Guesses are clipped to [0, 1] (they are click chances).
    """
    n, d = x.shape
    ones = np.ones((n, 1))
    if kind == "per_action":
        design = np.hstack([ones, x])
        weights = np.zeros((n_actions, d + 1))
        for a in range(n_actions):
            rows = design[action == a]
            gram = rows.T @ rows + RIDGE_L2 * np.eye(d + 1)
            weights[a] = np.linalg.solve(gram, rows.T @ reward[action == a])
        guess = design @ weights.T
    elif kind == "additive":
        design = np.hstack([np.eye(n_actions)[action], x])
        gram = design.T @ design + RIDGE_L2 * np.eye(n_actions + d)
        w = np.linalg.solve(gram, design.T @ reward)
        guess = w[:n_actions][None, :] + (x @ w[n_actions:])[:, None]
    else:
        raise OPEError(f"Unknown reward model {kind!r}; choose from {list(REWARD_MODELS)}")
    out: FloatArray = np.clip(guess, 0.0, 1.0)
    return out


def make_logged_data(
    world: ClickWorld, n_rounds: int, model: str, rng: np.random.Generator
) -> LoggedData:
    """Draw one log from ``world`` and package it (with a fitted reward model) for OPE."""
    x, action, clicks, pscore = world.draw_log(n_rounds, rng)
    estimated = fit_reward_model(model, x, action, clicks, world.n_actions)
    return LoggedData(action, clicks, pscore, world.target_policy(x), estimated)


@dataclass(frozen=True)
class SyntheticConfig:
    """The ``synthetic:`` section of ``configs/ope.yaml``."""

    seeds: tuple[int, ...] = (0, 1, 2)
    n_logs: int = 200
    n_rounds: int = 2000
    n_actions: int = 10
    context_dim: int = 5
    logging_temperature: float = 1.0
    target_temperature: float = 3.0
    truth_contexts: int = 200_000
    reward_models: tuple[str, ...] = REWARD_MODELS
    ci_logs: int = 50
    n_boot: int = 200
    ci_level: float = 0.95

    def __post_init__(self) -> None:
        object.__setattr__(self, "seeds", tuple(int(s) for s in self.seeds))
        object.__setattr__(self, "reward_models", tuple(self.reward_models))
        if len(self.seeds) < 1 or len(set(self.seeds)) != len(self.seeds):
            raise OPEError("seeds must be a non-empty list without repeats")
        unknown = set(self.reward_models) - set(REWARD_MODELS)
        if unknown or not self.reward_models:
            raise OPEError(f"reward_models must be some of {list(REWARD_MODELS)}")
        if self.n_logs < 2 or self.n_rounds < 10 or self.truth_contexts < 1000:
            raise OPEError("need n_logs >= 2, n_rounds >= 10 and truth_contexts >= 1000")
        if not 0 <= self.ci_logs <= self.n_logs:
            raise OPEError("ci_logs must be between 0 and n_logs")


def load_synthetic_config(path: Path = DEFAULT_CONFIG) -> SyntheticConfig:
    """Read the ``synthetic:`` section of ``configs/ope.yaml``."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run from the repository root.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = document.get("synthetic")
    if not isinstance(section, dict):
        raise OPEError(f"{path} needs a 'synthetic:' section")
    unknown = set(section) - {f.name for f in fields(SyntheticConfig)}
    if unknown:
        raise OPEError(f"Unknown synthetic setting(s): {sorted(unknown)}")
    values = dict(section)
    for key in ("seeds", "reward_models"):
        if key in values:
            values[key] = tuple(values[key])
    return SyntheticConfig(**values)


def run_seed(config: SyntheticConfig, seed: int, model: str) -> dict[str, Any]:
    """One world: every estimator on ``n_logs`` logs; bias, spread, RMSE and CI coverage."""
    world = ClickWorld(
        config.n_actions,
        config.context_dim,
        config.logging_temperature,
        config.target_temperature,
        seed,
    )
    truth = world.true_value("target", config.truth_contexts, np.random.default_rng([seed, 3]))
    logging_value = world.true_value(
        "logging", config.truth_contexts, np.random.default_rng([seed, 3])
    )
    # Same logs for both reward models: only the model differs between them.
    rng = np.random.default_rng([seed, 4])
    estimates: dict[str, list[float]] = {name: [] for name in ESTIMATORS}
    covered: dict[str, int] = dict.fromkeys(ESTIMATORS, 0)
    for i in range(config.n_logs):
        data = make_logged_data(world, config.n_rounds, model, rng)
        for name, estimator in ESTIMATORS.items():
            if i < config.ci_logs:
                interval = bootstrap_ci(
                    data, estimator, n_boot=config.n_boot, level=config.ci_level, seed=i
                )
                estimates[name].append(interval.value)
                covered[name] += interval.contains(truth)
            else:
                estimates[name].append(estimator(data))
    out: dict[str, Any] = {"true_value": truth, "logging_value": logging_value, "estimators": {}}
    for name, values in estimates.items():
        errors = np.asarray(values) - truth
        out["estimators"][name] = {
            "bias": float(errors.mean()),
            "std": float(np.std(values, ddof=1)),
            "rmse": float(np.sqrt(np.mean(errors**2))),
            "ci_coverage": covered[name] / config.ci_logs if config.ci_logs else None,
        }
    return out


def run_synthetic_experiment(config: SyntheticConfig) -> dict[str, Any]:
    """Every reward model x every seed; the report as a plain dict (mean ± std over seeds)."""
    report: dict[str, Any] = {
        "config": {
            **asdict(config),
            "seeds": list(config.seeds),
            "reward_models": list(config.reward_models),
        },
        "reward_models": {},
    }
    for model in config.reward_models:
        start = time.perf_counter()
        per_seed = {str(seed): run_seed(config, seed, model) for seed in config.seeds}
        summary: dict[str, Any] = {}
        for name in ESTIMATORS:
            summary[name] = {
                metric: _spread([s["estimators"][name][metric] for s in per_seed.values()])
                for metric in ("bias", "std", "rmse", "ci_coverage")
                if config.ci_logs or metric != "ci_coverage"
            }
        best = min(summary, key=lambda n: summary[n]["rmse"]["mean"])
        report["reward_models"][model] = {
            "summary": summary,
            "lowest_rmse": best,
            "per_seed": per_seed,
            "seconds": time.perf_counter() - start,
        }
        logger.info(
            "%s reward model: %s",
            model,
            ", ".join(
                f"{n} RMSE {summary[n]['rmse']['mean']:.4f} ± {summary[n]['rmse']['std']:.4f}"
                for n in ESTIMATORS
            ),
        )
    return report


def _spread(values: list[float]) -> dict[str, float]:
    """Mean ± standard deviation over seeds (population formula), plus min and max."""
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def write_report(report: dict[str, Any], path: Path = DEFAULT_REPORT) -> Path:
    """Save the report as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
