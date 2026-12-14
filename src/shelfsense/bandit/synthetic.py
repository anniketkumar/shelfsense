"""A made-up world where the true reward is known, to check the bandit policies.

On real data we never know how good the *best* item was, so we cannot measure how much a
policy lost by exploring. Here we make the world up, so we can:

* every round, draw a random context and ``n_candidates`` random items;
* the **true** expected reward of each item is ``θ* · x``, with ``x`` built by
  :func:`~shelfsense.bandit.policies.outer_features` and θ* drawn once per world (the
  policies never see it); the reward the policy receives adds normal noise to it;
* **regret** of a round = (sum of the true rewards of the best ``slate_size`` items)
  - (sum of the true rewards of the items the policy showed). Cumulative regret adds it
  up over the rounds.

A policy that keeps making the same share of mistakes forever (ε-greedy with a fixed ε)
has regret that grows in a straight line. A policy that learns to stop exploring (LinUCB,
LinTS) has regret that grows ever more slowly ("sub-linearly"; theory says about √T).

The **growth exponent** measures this: fit ``log(regret) = a + slope · log(round)`` over
the later rounds. A straight line has slope 1, √T has slope 0.5.

Run it with ``make bandit-regret`` or ``shelfsense bandit-regret``: every policy in
``configs/bandit.yaml`` is run in the same worlds (one per seed), and the report gives
mean ± standard deviation over the seeds, plus a chart.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Final

import numpy as np
import yaml

from shelfsense.bandit import DEFAULT_CONFIG, BanditError
from shelfsense.bandit.policies import (
    POLICIES,
    BanditPolicy,
    Candidates,
    FloatArray,
    make_policy,
    outer_dim,
    outer_features,
)

logger = logging.getLogger(__name__)

DEFAULT_REPORT: Final = Path("data/reports/bandit_regret.json")
DEFAULT_PLOT: Final = Path("data/reports/bandit_regret.png")

#: Chart labels and line styles (black and white, told apart by dash pattern).
STYLE: Final[dict[str, tuple[str, str]]] = {
    "epsilon_greedy": ("ε-greedy", ":"),
    "linucb": ("LinUCB", "-"),
    "linear_ts": ("Linear TS", "--"),
}


@dataclass(frozen=True)
class LinearWorld:
    """A made-up world whose expected reward is exactly linear in the outer features."""

    context_dim: int = 4
    item_dim: int = 4
    n_candidates: int = 20
    noise_std: float = 0.5
    seed: int = 0
    theta: FloatArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if min(self.context_dim, self.item_dim) < 1 or self.n_candidates < 1:
            raise BanditError("context_dim, item_dim and n_candidates must be at least 1")
        if not self.noise_std >= 0:
            raise BanditError(f"noise_std must be 0 or more, got {self.noise_std}")
        rng = np.random.default_rng([self.seed, 1])
        # Scaled so a typical true reward is about ±1, whatever the size of the world.
        theta = rng.standard_normal(self.dim) / np.sqrt(self.dim)
        object.__setattr__(self, "theta", theta)

    @property
    def dim(self) -> int:
        """Length of one feature row."""
        return outer_dim(self.context_dim, self.item_dim)

    def draw_round(self, rng: np.random.Generator) -> tuple[FloatArray, Candidates, FloatArray]:
        """One request: its context, its candidates and their true expected rewards."""
        context = rng.standard_normal(self.context_dim)
        items = rng.standard_normal((self.n_candidates, self.item_dim))
        ids = tuple(f"item-{i}" for i in range(self.n_candidates))
        true_mean: FloatArray = outer_features(context, items) @ self.theta
        return context, Candidates(ids, items), true_mean


def run_policy(policy: BanditPolicy, world: LinearWorld, rounds: int, seed: int) -> FloatArray:
    """Play ``rounds`` requests; return the cumulative regret after each one.

    The world's random numbers (contexts, items, noise) come from ``seed`` alone, so two
    policies run with the same seed face exactly the same requests.
    """
    if rounds < 1:
        raise BanditError(f"rounds must be at least 1, got {rounds}")
    rng = np.random.default_rng([seed, 2])
    regret = np.empty(rounds)
    for t in range(rounds):
        context, candidates, true_mean = world.draw_round(rng)
        noise = rng.normal(0.0, world.noise_std, size=len(candidates))
        slate = policy.select(context, candidates)
        shown = np.asarray(slate.indices)
        best = np.sort(true_mean)[::-1][: len(shown)].sum()
        regret[t] = best - true_mean[shown].sum()
        policy.update_slate(context, candidates, slate, list(true_mean[shown] + noise[shown]))
    out: FloatArray = np.cumsum(regret)
    return out


def growth_exponent(cumulative: FloatArray, start_share: float = 0.1) -> float:
    """Slope of log(regret) against log(round), over rounds after ``start_share``."""
    t = np.arange(1, len(cumulative) + 1, dtype=np.float64)
    keep = (t >= max(2.0, start_share * len(t))) & (cumulative > 0)
    if keep.sum() < 2:
        return float("nan")
    slope = np.polyfit(np.log(t[keep]), np.log(cumulative[keep]), 1)[0]
    return float(slope)


@dataclass(frozen=True)
class RegretConfig:
    """The ``regret:`` section of ``configs/bandit.yaml``."""

    rounds: int = 3000
    seeds: tuple[int, ...] = (0, 1, 2)
    context_dim: int = 4
    item_dim: int = 4
    n_candidates: int = 20
    noise_std: float = 0.5
    slate_size: int = 1
    l2: float = 1.0
    policies: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {
            "epsilon_greedy": {"epsilon": 0.1},
            "linucb": {"alpha": 1.0},
            "linear_ts": {"v": 0.5, "propensity_samples": 200},
        }
    )
    #: Rounds at which the report lists the cumulative regret.
    checkpoints: int = 10

    def __post_init__(self) -> None:
        object.__setattr__(self, "seeds", tuple(int(s) for s in self.seeds))
        if len(self.seeds) < 1 or len(set(self.seeds)) != len(self.seeds):
            raise BanditError("seeds must be a non-empty list without repeats")
        unknown = set(self.policies) - set(POLICIES)
        if unknown:
            raise BanditError(
                f"Unknown polic(ies) {sorted(unknown)}; choose from {sorted(POLICIES)}"
            )
        if not self.policies:
            raise BanditError("regret.policies needs at least one policy")
        if self.rounds < 10 or self.checkpoints < 1:
            raise BanditError("rounds must be at least 10 and checkpoints at least 1")


def load_regret_config(path: Path = DEFAULT_CONFIG) -> RegretConfig:
    """Read the ``regret:`` section of ``configs/bandit.yaml``."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run from the repository root.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = document.get("regret")
    if not isinstance(section, dict):
        raise BanditError(f"{path} needs a 'regret:' section")
    unknown = set(section) - {f.name for f in fields(RegretConfig)}
    if unknown:
        raise BanditError(f"Unknown regret setting(s): {sorted(unknown)}")
    values = dict(section)
    if "seeds" in values:
        values["seeds"] = tuple(values["seeds"])
    return RegretConfig(**values)


def run_regret_experiment(config: RegretConfig) -> dict[str, Any]:
    """Run every policy in every seed's world; return the report as a plain dict."""
    rounds = config.rounds
    marks = np.unique(
        np.linspace(rounds / config.checkpoints, rounds, config.checkpoints).astype(int)
    )
    report: dict[str, Any] = {
        "config": {**asdict(config), "seeds": list(config.seeds)},
        "checkpoints": marks.tolist(),
        "policies": {},
    }
    for name, settings in config.policies.items():
        curves = []
        seconds = []
        for seed in config.seeds:
            world = LinearWorld(
                config.context_dim, config.item_dim, config.n_candidates, config.noise_std, seed
            )
            policy = make_policy(
                name, world.dim, slate_size=config.slate_size, l2=config.l2, seed=seed, **settings
            )
            start = time.perf_counter()
            curves.append(run_policy(policy, world, rounds, seed))
            seconds.append(time.perf_counter() - start)
        stacked = np.vstack(curves)
        final = stacked[:, -1]
        slopes = np.array([growth_exponent(c) for c in curves])
        report["policies"][name] = {
            "settings": settings,
            "final_regret": _spread(final),
            "growth_exponent": _spread(slopes),
            "per_seed": {
                str(s): {"final_regret": float(f), "growth_exponent": float(g)}
                for s, f, g in zip(config.seeds, final, slopes, strict=True)
            },
            "curve_mean": stacked.mean(axis=0)[marks - 1].tolist(),
            "curve_std": stacked.std(axis=0)[marks - 1].tolist(),
            "seconds_per_1000_rounds": float(np.mean(seconds) / rounds * 1000),
            # Every round, for the chart (not written to the JSON report).
            "_mean": stacked.mean(axis=0),
            "_std": stacked.std(axis=0),
        }
        logger.info(
            "%s: final regret %.1f ± %.1f, growth exponent %.2f ± %.2f (%d seeds)",
            name,
            final.mean(),
            final.std(),
            slopes.mean(),
            slopes.std(),
            len(config.seeds),
        )
    return report


def _spread(values: FloatArray) -> dict[str, float]:
    """Mean ± standard deviation (over seeds, population formula), plus min and max."""
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def write_report(report: dict[str, Any], path: Path = DEFAULT_REPORT) -> Path:
    """Save the report as JSON (without the every-round curves)."""
    clean = {
        **report,
        "policies": {
            name: {k: v for k, v in result.items() if not k.startswith("_")}
            for name, result in report["policies"].items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def plot_regret(report: dict[str, Any], path: Path = DEFAULT_PLOT) -> Path:
    """Cumulative regret per round: mean line, ± one standard deviation band."""
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    family = (
        "Poppins"
        if any(f.name == "Poppins" for f in font_manager.fontManager.ttflist)
        else "DejaVu Sans"
    )
    seeds = len(report["config"]["seeds"])
    with plt.rc_context({"font.family": family, "font.size": 9}):
        fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
        for name, result in report["policies"].items():
            label, dash = STYLE.get(name, (name, "-"))
            mean, std = result["_mean"], result["_std"]
            t = np.arange(1, len(mean) + 1)
            ax.fill_between(t, mean - std, mean + std, color="#000000", alpha=0.08, lw=0)
            slope = result["growth_exponent"]
            ax.plot(
                t,
                mean,
                color="#000000",
                ls=dash,
                lw=1.4,
                label=f"{label} (growth exponent {slope['mean']:.2f} ± {slope['std']:.2f})",
            )
        ax.set_xlabel("round")
        ax.set_ylabel("cumulative regret (true reward lost)")
        ax.set_xlim(1, report["config"]["rounds"])
        ax.set_ylim(bottom=0)
        ax.set_title(
            f"Made-up linear world: mean of {seeds} seeds, band = ± 1 std",
            loc="left",
        )
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, loc="upper left")
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path
