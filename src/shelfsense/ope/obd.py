"""Check our off-policy estimators against the ``obp`` library on the Open Bandit Dataset.

Why
---
``estimators.py`` was only tested in a made-up world (#30). Here the same four estimators
run on **real logged data with real propensities** and are compared, number by number, with
``obp``: the library written by the people who released the dataset. If both give the same
answer on the same inputs, our formulas are right (or both are wrong in exactly the same
way, which is far less likely).

The data
--------
The **Open Bandit Dataset** (OBD) comes from ZOZOTOWN, a Japanese fashion shop. A widget
showed 3 of 80 items (positions 0, 1, 2); every row is one item at one position, with
``click`` (0/1) and ``propensity_score`` (the chance the shop's policy had of putting that
item at that position). Two policies made logs: ``random`` (every item equally likely, so
every propensity is 1/80) and ``bts`` (Bernoulli Thompson Sampling).

The evaluation (the classic one from the OBD paper)
---------------------------------------------------
* **Log:** the ``random`` policy's rows (``behavior_policy`` in ``configs/ope.yaml``).
* **Target policy:** Bernoulli Thompson Sampling with ZOZOTOWN's prior. obp works out its
  probability of every item at every position by simulating it (``n_sim`` times). It ignores
  the customer, so one ``(80 items x 3 positions)`` table describes it for every round.
  That table comes from obp's run (it is an *input* to the comparison, like the data).
* **Reward model** (for DM and DR): the click rate of every (item, position) pair in the
  log. Both sides compute it independently, and the tables are compared too.
* **Real-world answer:** the ``bts`` policy really ran, so the click rate of its own log is
  what the target policy really earned (the "on-policy" value).

Positions
---------
obp's estimators take a 3-D ``action_dist[round, item, position]`` plus each row's
position; ours take a 2-D ``action_dist[round, item]``. They are the same thing once every
row gets the column of its own position: ``ours[i] = obp[i, :, position[i]]``. That is
exactly what obp does inside every estimator, so no information is lost.

The check
---------
``scripts/obp_reference/run_obp.py`` (in its own Python 3.10 environment, because obp does
not install on 3.11) saves obp's numbers to a JSON file. :func:`compare_with_obp` loads the
same CSV files with our own reader, rebuilds the inputs, runs our estimators and reports
the differences. Point estimates must agree within ``point_tolerance`` (relative); bootstrap
interval ends within ``ci_tolerance`` times obp's interval width, since the two bootstraps draw
different random resamples. Run it with ``make ope-obd``.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Final

import numpy as np
import polars as pl
import yaml

from shelfsense.ope import DEFAULT_CONFIG, OPEError
from shelfsense.ope.ci import bootstrap_ci
from shelfsense.ope.estimators import (
    FloatArray,
    IntArray,
    LoggedData,
    direct_method,
    doubly_robust,
    ips,
    snips,
)

logger = logging.getLogger(__name__)

DEFAULT_REFERENCE: Final = Path("data/reports/obp_reference.json")
DEFAULT_REPORT: Final = Path("data/reports/ope_obd.json")

#: Our estimators under the names run_obp.py uses for obp's.
COMPARED: Final = ("ips", "snips", "dm", "dr", "ips_clip", "dr_clip")


@dataclass(frozen=True)
class ObdConfig:
    """The ``obd:`` section of ``configs/ope.yaml`` (shared with run_obp.py)."""

    behavior_policy: str = "random"
    campaign: str = "all"
    target_policy: str = "bts"
    seeds: tuple[int, ...] = (0, 1, 2)
    n_sim: int = 100_000
    clip: float = 10.0
    n_boot: int = 1000
    ci_level: float = 0.95
    ci_max_rounds: int = 50_000
    point_tolerance: float = 1e-9
    ci_tolerance: float = 0.15

    def __post_init__(self) -> None:
        if self.behavior_policy not in ("random", "bts"):
            raise OPEError(f"behavior_policy must be random or bts, got {self.behavior_policy}")
        if self.campaign not in ("all", "men", "women"):
            raise OPEError(f"campaign must be all, men or women, got {self.campaign}")
        if not self.seeds:
            raise OPEError("seeds must list at least one seed")
        if self.clip <= 0 or self.point_tolerance <= 0 or self.ci_tolerance <= 0:
            raise OPEError("clip, point_tolerance and ci_tolerance must be above 0")


def load_obd_config(path: Path = DEFAULT_CONFIG) -> ObdConfig:
    """Read the ``obd:`` section of ``configs/ope.yaml``."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run from the repository root.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = document.get("obd")
    if not isinstance(section, dict):
        raise OPEError(f"{path} needs an 'obd:' section")
    return config_from_dict(section)


def config_from_dict(section: dict[str, Any]) -> ObdConfig:
    """Build the settings from a dict (the YAML section, or the copy inside obp's file)."""
    unknown = set(section) - {f.name for f in fields(ObdConfig)}
    if unknown:
        raise OPEError(f"Unknown obd setting(s): {sorted(unknown)}")
    values: dict[str, Any] = dict(section)
    if "seeds" in values:
        values["seeds"] = tuple(values["seeds"])
    return ObdConfig(**values)


@dataclass(frozen=True)
class ObdLog:
    """One OBD log as arrays, one entry per row (an item shown at a position).

    Attributes:
        action: item id, ``0..n_actions-1``.
        position: 0-based position (OBD's 1, 2, 3 become 0, 1, 2).
        reward: click (1.0) or not (0.0).
        pscore: the logging policy's probability of this item at this position.
        n_actions: number of items (largest item id + 1, as obp counts them).
        len_list: number of positions.
    """

    action: IntArray
    position: IntArray
    reward: FloatArray
    pscore: FloatArray
    n_actions: int
    len_list: int

    def __len__(self) -> int:
        return int(self.action.shape[0])


def obd_csv(obd_dir: Path, policy: str, campaign: str) -> Path:
    """Where OBD keeps one log: ``<obd_dir>/<policy>/<campaign>/<campaign>.csv``."""
    return obd_dir / policy / campaign / f"{campaign}.csv"


def load_obd_log(obd_dir: Path, policy: str, campaign: str) -> ObdLog:
    """Read one OBD log with polars (only the 4 columns the estimators need).

    Rows are sorted by time, like obp does. Positions are renumbered 0, 1, 2 in the order
    of their values (a "dense rank"), also like obp.
    """
    path = obd_csv(obd_dir, policy, campaign)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Point --obd-dir at the Open Bandit Dataset.")
    frame = (
        pl.read_csv(path, columns=["timestamp", "item_id", "position", "click", "propensity_score"])
        .sort("timestamp", maintain_order=True)
        .with_columns((pl.col("position").rank("dense") - 1).alias("position"))
    )
    if frame.height == 0:
        raise OPEError(f"{path} has no rows")
    action = frame["item_id"].to_numpy().astype(np.int64)
    if action.min() < 0:
        raise OPEError(f"{path}: item_id must not be negative")
    position = frame["position"].to_numpy().astype(np.int64)
    reward = frame["click"].to_numpy().astype(np.float64)
    if not np.isin(reward, (0.0, 1.0)).all():
        raise OPEError(f"{path}: click must be 0 or 1")
    return ObdLog(
        action=action,
        position=position,
        reward=reward,
        pscore=frame["propensity_score"].to_numpy().astype(np.float64),
        n_actions=int(action.max()) + 1,
        len_list=int(position.max()) + 1,
    )


def ctr_table(log: ObdLog) -> FloatArray:
    """Click rate of every (item, position) pair; pairs never shown get the overall rate.

    Shape ``(n_actions, len_list)``. Used as the reward model ``q̂`` for DM and DR.
    """
    frame = pl.DataFrame({"a": log.action, "p": log.position, "r": log.reward})
    rates = frame.group_by("a", "p").agg(pl.col("r").mean())
    table = np.full((log.n_actions, log.len_list), float(log.reward.mean()))
    table[rates["a"].to_numpy(), rates["p"].to_numpy()] = rates["r"].to_numpy()
    return table


def to_logged_data(
    log: ObdLog, action_dist: FloatArray, estimated_rewards: FloatArray | None = None
) -> LoggedData:
    """Turn a log plus per-(item, position) tables into our 2-D :class:`LoggedData`.

    Args:
        log: the OBD rows.
        action_dist: the target policy's probabilities, shape ``(n_actions, len_list)``
            (the same for every round, as for Bernoulli TS) or ``(n, n_actions, len_list)``.
        estimated_rewards: the reward model, same shapes as ``action_dist``.

    Every row gets the column of its own position: ``out[i] = table[i, :, position[i]]``.
    """
    rows = np.arange(len(log))

    def at_position(table: FloatArray, name: str) -> FloatArray:
        shape = (log.n_actions, log.len_list)
        if table.shape == shape:
            out: FloatArray = table[:, log.position].T
        elif table.shape == (len(log), *shape):
            out = table[rows, :, log.position]
        else:
            raise OPEError(f"{name} must have shape {shape} or {(len(log), *shape)}")
        return np.ascontiguousarray(out)

    return LoggedData(
        action=log.action,
        reward=log.reward,
        pscore=log.pscore,
        action_dist=at_position(np.asarray(action_dist, dtype=np.float64), "action_dist"),
        estimated_rewards=None
        if estimated_rewards is None
        else at_position(np.asarray(estimated_rewards, dtype=np.float64), "estimated_rewards"),
    )


def our_estimates(data: LoggedData, clip: float) -> dict[str, float]:
    """Our value for every name in :data:`COMPARED`."""
    return {
        "ips": ips(data),
        "snips": snips(data),
        "dm": direct_method(data),
        "dr": doubly_robust(data),
        "ips_clip": ips(data, clip=clip),
        "dr_clip": doubly_robust(data, clip=clip),
    }


def relative_difference(ours: float, theirs: float) -> float:
    """``|ours - theirs| / |theirs|`` (plain difference when obp's value is 0)."""
    scale = abs(theirs) if theirs != 0 else 1.0
    return abs(ours - theirs) / scale


def compare_with_obp(
    reference: dict[str, Any], obd_dir: Path | None = None, config: ObdConfig | None = None
) -> dict[str, Any]:
    """Run our side on the same data as obp's ``reference`` and report the differences.

    Args:
        reference: the JSON written by ``scripts/obp_reference/run_obp.py``.
        obd_dir: the OBD folder; defaults to the one obp used (``reference["obd_dir"]``).
        config: the ``obd:`` settings; default = the ones obp ran with, so they cannot differ.

    Returns:
        The report: inputs compared, then per seed and estimator our value, obp's value and
        the relative difference, interval ends, and an overall ``passed``.
    """
    start = time.perf_counter()
    settings = config or config_from_dict(reference["settings"])
    folder = Path(obd_dir) if obd_dir is not None else Path(reference["obd_dir"])
    log = load_obd_log(folder, settings.behavior_policy, settings.campaign)
    problems: list[str] = []

    # 1. Did both readers see the same log?
    shape = {"n_rounds": len(log), "n_actions": log.n_actions, "len_list": log.len_list}
    for key, ours_n in shape.items():
        if ours_n != reference[key]:
            problems.append(f"{key}: ours {ours_n}, obp {reference[key]}")
    if problems:
        raise OPEError("The two readers disagree about the log: " + "; ".join(problems))
    click_rate = float(log.reward.mean())
    table = ctr_table(log)
    table_diff = float(np.max(np.abs(table - np.asarray(reference["ctr_table"]))))
    if table_diff > settings.point_tolerance:
        problems.append(f"ctr_table differs by up to {table_diff:.3g}")

    # 2. The real-world answer, if the target policy's own log is in the folder.
    on_policy = None
    if obd_csv(folder, settings.target_policy, settings.campaign).is_file():
        on_policy = float(
            load_obd_log(folder, settings.target_policy, settings.campaign).reward.mean()
        )

    # 3. Every estimator, every seed.
    with_ci = len(log) <= settings.ci_max_rounds
    seeds_out = []
    for run in reference["seeds"]:
        seed = int(run["seed"])
        data = to_logged_data(log, np.asarray(run["action_dist"]), table)
        ours = our_estimates(data, settings.clip)
        rows: dict[str, dict[str, Any]] = {}
        for name in COMPARED:
            theirs = float(run["estimates"][name])
            diff = relative_difference(ours[name], theirs)
            row: dict[str, Any] = {"ours": ours[name], "obp": theirs, "rel_diff": diff}
            if diff > settings.point_tolerance:
                problems.append(f"seed {seed} {name}: relative difference {diff:.3g}")
            if with_ci and run.get("intervals"):
                row.update(_compare_interval(data, name, seed, settings, run["intervals"][name]))
                if not row["ci_ok"]:
                    problems.append(f"seed {seed} {name}: interval ends differ too much")
            rows[name] = row
        seeds_out.append({"seed": seed, "estimators": rows})
        logger.info(
            "seed %d: largest relative difference %.2g",
            seed,
            max(r["rel_diff"] for r in rows.values()),
        )

    return {
        "obp_version": reference["obp_version"],
        "sample": reference["sample"],
        "settings": {k: list(v) if k == "seeds" else v for k, v in vars(settings).items()},
        **shape,
        "logged_click_rate": click_rate,
        "on_policy_value": on_policy,
        "obp_on_policy_value": reference["on_policy_value"],
        "ctr_table_max_abs_diff": table_diff,
        "intervals_compared": with_ci and any(r.get("intervals") for r in reference["seeds"]),
        "seeds": seeds_out,
        "summary": _summary(seeds_out, on_policy),
        "passed": not problems,
        "problems": problems,
        "seconds": round(time.perf_counter() - start, 1),
    }


#: Our estimators as ``f(log, clip)``, by the names in :data:`COMPARED`.
_ESTIMATORS_BY_NAME: Final[dict[str, Callable[[LoggedData, float], float]]] = {
    "ips": lambda d, c: ips(d),
    "snips": lambda d, c: snips(d),
    "dm": lambda d, c: direct_method(d),
    "dr": lambda d, c: doubly_robust(d),
    "ips_clip": lambda d, c: ips(d, clip=c),
    "dr_clip": lambda d, c: doubly_robust(d, clip=c),
}


def _compare_interval(
    data: LoggedData, name: str, seed: int, settings: ObdConfig, theirs: dict[str, float]
) -> dict[str, Any]:
    estimator = _ESTIMATORS_BY_NAME[name]
    interval = bootstrap_ci(
        data,
        lambda d: estimator(d, settings.clip),
        n_boot=settings.n_boot,
        level=settings.ci_level,
        seed=seed,
    )
    width = theirs["upper"] - theirs["lower"]
    gap = max(abs(interval.lower - theirs["lower"]), abs(interval.upper - theirs["upper"]))
    share = gap / width if width > 0 else (0.0 if gap == 0 else float("inf"))
    return {
        "ci_ours": [interval.lower, interval.upper],
        "ci_obp": [theirs["lower"], theirs["upper"]],
        "ci_gap_share": share,
        "ci_ok": share <= settings.ci_tolerance,
    }


def _summary(seeds: list[dict[str, Any]], on_policy: float | None) -> dict[str, Any]:
    """Per estimator: mean ± std over seeds of our value, largest difference, error vs truth."""
    out: dict[str, Any] = {}
    for name in COMPARED:
        values = np.array([s["estimators"][name]["ours"] for s in seeds])
        entry: dict[str, Any] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "max_rel_diff": max(s["estimators"][name]["rel_diff"] for s in seeds),
        }
        shares = [
            s["estimators"][name]["ci_gap_share"]
            for s in seeds
            if "ci_gap_share" in s["estimators"][name]
        ]
        if shares:
            entry["max_ci_gap_share"] = max(shares)
        if on_policy:
            # How far off each estimate is from what the policy really earned.
            entry["relative_error_vs_on_policy"] = float(abs(values.mean() - on_policy) / on_policy)
        out[name] = entry
    return out


def read_reference(path: Path = DEFAULT_REFERENCE) -> dict[str, Any]:
    """Load the JSON written by ``scripts/obp_reference/run_obp.py``."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run scripts/obp_reference/run_obp.py first (make obp-reference)."
        )
    reference: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    missing = {"obp_version", "settings", "n_rounds", "ctr_table", "seeds"} - set(reference)
    if missing:
        raise OPEError(f"{path} is not an obp reference file (missing {sorted(missing)})")
    return reference


def write_report(report: dict[str, Any], path: Path = DEFAULT_REPORT) -> Path:
    """Save the comparison as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path
