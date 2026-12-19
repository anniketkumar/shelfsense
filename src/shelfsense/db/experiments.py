"""Save the simulated A/B test and the OPE results to MySQL's ``experiments`` table.

The admin console reads experiment results from MySQL (``GET /v1/admin/experiments``),
not from JSON files, so ``make save-experiments`` copies them there. It reads two reports:

* ``ab_test.json`` from ``make ab-test`` (``sim/ab_test.py``): the simulated A/B test,
  ranker only (control) vs ranker + bandit (treatment), 3 seeds.
* ``bandit_replay.json`` from ``make bandit-replay`` (``bandit/replay.py``): IPS, SNIPS,
  DM and DR estimates of each policy's value on the logged test week, 3 seeds.

and writes one row per arm::

    name            sim-ab-ranker-vs-bandit
    arm             control | treatment
    policy_version  ranker:v2 | linucb:v2   (the same "name:vN" style as impressions)
    started_at      when the rows were written (UTC); the test itself is simulated
    ended_at        the same time: a finished experiment
    results         {"simulated": true, "impressions": ..., "ctr": {...}, "ope": [...]}

``results`` has the shape of ``ExperimentResults`` in ``docs/openapi.yaml``:

* ``impressions``: products shown to that arm, summed over the seeds.
* ``ctr``: the arm's click-through rate, the mean over the seeds, with an interval whose
  ends are the means of the seeds' 95% interval ends.
* ``ope``: the four estimates for the matching policy in the replay report (control =
  ``ranker_only``, treatment = the bandit policy), averaged over seeds the same way.
  These estimate *purchases per request* on real logged data, not simulated CTR.

Every row is checked against the API's ``ExperimentResults`` model *before* anything is
written, with two extra checks (``ci_low <= value <= ci_high``, and the same confidence
level everywhere). If any row fails, nothing is written. The rows of this experiment
are replaced in one transaction, so running it again never leaves duplicates.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from pydantic import ValidationError
from sqlalchemy import Engine, delete, insert, select

from shelfsense.db import DatabaseError
from shelfsense.db.models import Experiment
from shelfsense.serving.schemas import Estimate, ExperimentResults

logger = logging.getLogger(__name__)

EXPERIMENT_NAME: Final = "sim-ab-ranker-vs-bandit"
DEFAULT_AB_REPORT: Final = Path("data/reports/ab_test.json")
DEFAULT_REPLAY_REPORT: Final = Path("docs/experiments/bandit_replay.json")

#: Replay-report estimator keys -> the names the API uses.
ESTIMATORS: Final = {"ips": "IPS", "snips": "SNIPS", "dm": "DM", "dr": "DR"}
#: A/B arm -> the policy with the same behaviour in the replay report.
CONTROL_REPLAY_POLICY: Final = "ranker_only"


class ExperimentsError(DatabaseError):
    """A report is missing, has an unexpected shape, or gives results that fail the checks."""


@dataclass(frozen=True)
class ExperimentRow:
    """One row of the ``experiments`` table, already checked."""

    name: str
    arm: str
    policy_version: str
    started_at: dt.datetime  # UTC, without a time zone (how MySQL stores it)
    ended_at: dt.datetime | None
    results: dict[str, Any]


def read_report(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ExperimentsError(f"No report at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ExperimentsError(f"{path} is not a JSON object")
    return data


def _seed_mean_estimate(
    values: Sequence[float], lows: Sequence[float], highs: Sequence[float], level: float
) -> dict[str, float]:
    """One estimate from several seeds: the mean value, and the mean of each interval end."""
    if not values or not len(values) == len(lows) == len(highs):
        raise ExperimentsError("Each seed needs a value and both interval ends")
    return {
        "value": float(np.mean(values)),
        "ci_low": float(np.mean(lows)),
        "ci_high": float(np.mean(highs)),
        "confidence_level": level,
    }


def ab_ctr(ab: Mapping[str, Any], arm: str) -> tuple[int, dict[str, float]]:
    """(impressions summed over seeds, CTR estimate) of one arm of the A/B report."""
    try:
        seeds = [seed["arms"][arm] for seed in ab["per_seed"].values()]
        level = float(ab["config"]["level"])
        impressions = sum(int(s["impressions"]) for s in seeds)
        ctr = _seed_mean_estimate(
            [s["ctr"] for s in seeds],
            [s["ctr_lower"] for s in seeds],
            [s["ctr_upper"] for s in seeds],
            level,
        )
    except KeyError as error:
        raise ExperimentsError(
            f"The A/B report has no {error} for the {arm} arm. Reports made before the "
            "per-arm CTR interval was added need a new `make ab-test`."
        ) from error
    return impressions, ctr


def replay_ope(replay: Mapping[str, Any], policy: str) -> list[dict[str, Any]]:
    """IPS, SNIPS, DM and DR of one policy in the replay report, averaged over seeds."""
    try:
        level = float(replay["config"]["level"])
        estimates = replay["test"]["policies"][policy]["estimates"]
        out = []
        for key, name in ESTIMATORS.items():
            intervals = estimates[key]["intervals"]
            out.append(
                {
                    "estimator": name,
                    **_seed_mean_estimate(
                        [i["value"] for i in intervals],
                        [i["lower"] for i in intervals],
                        [i["upper"] for i in intervals],
                        level,
                    ),
                }
            )
    except KeyError as error:
        raise ExperimentsError(
            f"The replay report has no {error} for the policy {policy!r}"
        ) from error
    return out


def check_results(results: Mapping[str, Any]) -> dict[str, Any]:
    """``results`` checked against the API's ``ExperimentResults``, plus interval checks.

    Returns the checked dict (as the API would send it); raises ``ExperimentsError``.
    """
    try:
        model = ExperimentResults.model_validate(results, strict=True)
    except ValidationError as error:
        raise ExperimentsError(f"Results don't match ExperimentResults: {error}") from error
    estimates: list[Estimate] = [model.ctr, *model.ope]
    levels = {e.confidence_level for e in estimates}
    if len(levels) > 1:
        raise ExperimentsError(f"Mixed confidence levels: {sorted(levels)}")
    for e in estimates:
        values = (e.ci_low, e.value, e.ci_high)
        if not all(np.isfinite(values)) or not e.ci_low <= e.value <= e.ci_high:
            raise ExperimentsError(f"Bad interval: {e.ci_low} <= {e.value} <= {e.ci_high}")
    if not model.ctr.value <= 1 or not model.ctr.ci_low >= 0 or not model.ctr.ci_high <= 1:
        raise ExperimentsError(f"A CTR must be within 0..1: {model.ctr}")
    names = [o.estimator for o in model.ope]
    if len(names) != len(set(names)):
        raise ExperimentsError(f"An estimator appears twice: {names}")
    return model.model_dump(mode="json")


def build_rows(
    ab: Mapping[str, Any], replay: Mapping[str, Any], now: dt.datetime
) -> list[ExperimentRow]:
    """The control and treatment rows, checked. ``now`` is UTC without a time zone."""
    try:
        ranker_version = str(ab["world"]["ranker_version"])
        policy = ab["policy"]
        treatment_policy = str(policy["name"])
        treatment_version = f"{treatment_policy}:v{policy['version']}"
    except KeyError as error:
        raise ExperimentsError(f"The A/B report has no {error}") from error
    arms = {
        "control": (f"ranker:v{ranker_version}", CONTROL_REPLAY_POLICY),
        "treatment": (treatment_version, treatment_policy),
    }
    rows = []
    for arm, (policy_version, replay_policy) in arms.items():
        impressions, ctr = ab_ctr(ab, arm)
        results = check_results(
            {
                "simulated": True,
                "impressions": impressions,
                "ctr": ctr,
                "ope": replay_ope(replay, replay_policy),
            }
        )
        rows.append(ExperimentRow(EXPERIMENT_NAME, arm, policy_version, now, now, results))
    return rows


def save_rows(engine: Engine, rows: Sequence[ExperimentRow]) -> int:
    """Replace the rows of these experiments with ``rows``, in one transaction."""
    names = sorted({row.name for row in rows})
    with engine.begin() as connection:
        connection.execute(delete(Experiment).where(Experiment.name.in_(names)))
        connection.execute(
            insert(Experiment),
            [
                {
                    "name": row.name,
                    "arm": row.arm,
                    "policy_version": row.policy_version,
                    "started_at": row.started_at,
                    "ended_at": row.ended_at,
                    "results": row.results,
                }
                for row in rows
            ],
        )
    return len(rows)


def saved_rows(engine: Engine, name: str = EXPERIMENT_NAME) -> list[ExperimentRow]:
    """The rows of one experiment as stored, each ``results`` checked again."""
    with engine.connect() as connection:
        found = connection.execute(
            select(Experiment).where(Experiment.name == name).order_by(Experiment.arm)
        ).all()
    return [
        ExperimentRow(
            r.name, r.arm, r.policy_version, r.started_at, r.ended_at, check_results(r.results)
        )
        for r in found
    ]


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.UTC).replace(tzinfo=None, microsecond=0)


def save_experiments(
    engine: Engine,
    ab_report: Path = DEFAULT_AB_REPORT,
    replay_report: Path = DEFAULT_REPLAY_REPORT,
    now: dt.datetime | None = None,
) -> list[ExperimentRow]:
    """Read both reports, check the rows, write them, and read them back (checked again)."""
    rows = build_rows(read_report(ab_report), read_report(replay_report), now or utc_now())
    save_rows(engine, rows)
    stored = saved_rows(engine)
    if len(stored) != len(rows):
        raise ExperimentsError(f"Wrote {len(rows)} rows but found {len(stored)}")
    for row in stored:
        ctr = row.results["ctr"]
        logger.info(
            "%s / %s (%s): %d impressions, CTR %.4f [%.4f, %.4f], %d OPE estimates (SIMULATED)",
            row.name,
            row.arm,
            row.policy_version,
            row.results["impressions"],
            ctr["value"],
            ctr["ci_low"],
            ctr["ci_high"],
            len(row.results["ope"]),
        )
    return stored
