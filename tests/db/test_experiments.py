"""Saving the simulated A/B and OPE results to the experiments table (db/experiments.py).

The first tests need no database: they build and check rows. The rest need MySQL
(``SHELFSENSE_TEST_DATABASE_URL``, see conftest.py) and are skipped without it.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, func, insert, select
from typer.testing import CliRunner

from shelfsense.cli import app
from shelfsense.db import experiments as ex
from shelfsense.db.models import Experiment
from shelfsense.serving.admin_db import AdminDB

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_REPLAY = REPO_ROOT / "docs" / "experiments" / "bandit_replay.json"
NOW = dt.datetime(2026, 12, 19, 4, 0, 0)


def _arm(impressions: int, ctr: float, half: float) -> dict[str, Any]:
    return {
        "impressions": impressions,
        "ctr": ctr,
        "ctr_lower": ctr - half,
        "ctr_upper": ctr + half,
    }


def ab_report() -> dict[str, Any]:
    """The parts of an ab_test.json that the saver reads (3 seeds)."""
    return {
        "config": {"level": 0.95},
        "world": {"ranker_version": 2},
        "policy": {"name": "linucb", "version": "2"},
        "per_seed": {
            str(seed): {
                "arms": {
                    "control": _arm(1000 + seed, 0.03 + 0.001 * seed, 0.002),
                    "treatment": _arm(2000 + seed, 0.04 + 0.001 * seed, 0.003),
                }
            }
            for seed in range(3)
        },
    }


def _intervals(values: list[float], half: float) -> dict[str, Any]:
    return {"intervals": [{"value": v, "lower": v - half, "upper": v + half} for v in values]}


def replay_report() -> dict[str, Any]:
    """The parts of a bandit_replay.json that the saver reads."""
    estimates = {k: _intervals([0.04, 0.05, 0.06], 0.01) for k in ("ips", "snips", "dm", "dr")}
    return {
        "config": {"level": 0.95},
        "test": {
            "policies": {
                "ranker_only": {"estimates": copy.deepcopy(estimates)},
                "linucb": {"estimates": copy.deepcopy(estimates)},
            }
        },
    }


# ------------------------------------------------------------------ building rows


def test_rows_average_the_seeds_and_follow_the_api_shape() -> None:
    rows = ex.build_rows(ab_report(), replay_report(), NOW)
    assert [(r.name, r.arm, r.policy_version) for r in rows] == [
        (ex.EXPERIMENT_NAME, "control", "ranker:v2"),
        (ex.EXPERIMENT_NAME, "treatment", "linucb:v2"),
    ]
    control = rows[0].results
    assert control["simulated"] is True
    assert control["impressions"] == 1000 + 1001 + 1002  # summed over seeds
    assert control["ctr"] == pytest.approx(
        {"value": 0.031, "ci_low": 0.029, "ci_high": 0.033, "confidence_level": 0.95}
    )
    assert [o["estimator"] for o in control["ope"]] == ["IPS", "SNIPS", "DM", "DR"]
    assert control["ope"][3] == pytest.approx(
        {"estimator": "DR", "value": 0.05, "ci_low": 0.04, "ci_high": 0.06,
         "confidence_level": 0.95}
    )  # fmt: skip
    assert rows[1].results["impressions"] == 6003
    assert all(r.started_at == r.ended_at == NOW for r in rows)


def test_the_real_replay_report_gives_valid_rows() -> None:
    replay = json.loads(REAL_REPLAY.read_text())
    rows = ex.build_rows(ab_report(), replay, NOW)
    for row in rows:
        dr = row.results["ope"][3]
        assert dr["estimator"] == "DR" and 0 < dr["ci_low"] < dr["value"] < dr["ci_high"] < 1


def test_an_old_ab_report_without_arm_intervals_is_refused() -> None:
    ab = ab_report()
    del ab["per_seed"]["1"]["arms"]["treatment"]["ctr_lower"]
    with pytest.raises(ex.ExperimentsError, match="new `make ab-test`"):
        ex.build_rows(ab, replay_report(), NOW)


def test_a_missing_replay_policy_is_refused() -> None:
    replay = replay_report()
    del replay["test"]["policies"]["linucb"]
    with pytest.raises(ex.ExperimentsError, match="'linucb'"):
        ex.build_rows(ab_report(), replay, NOW)


GOOD: dict[str, Any] = {
    "simulated": True,
    "impressions": 10,
    "ctr": {"value": 0.05, "ci_low": 0.04, "ci_high": 0.06, "confidence_level": 0.95},
    "ope": [{"estimator": "DR", "value": 0.05, "ci_low": 0.04, "ci_high": 0.06,
             "confidence_level": 0.95}],
}  # fmt: skip


def _bad(path: tuple[Any, ...], value: Any) -> dict[str, Any]:
    results = copy.deepcopy(GOOD)
    target: Any = results
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return results


@pytest.mark.parametrize(
    ("results", "message"),
    [
        (_bad(("simulated",), "yes"), "ExperimentResults"),
        (_bad(("impressions",), -1), "ExperimentResults"),
        (_bad(("ctr", "confidence_level"), 1.0), "ExperimentResults"),
        (_bad(("ope", 0, "estimator"), "XYZ"), "ExperimentResults"),
        (_bad(("ctr", "ci_low"), 0.051), "Bad interval"),
        (_bad(("ctr", "value"), float("nan")), "Bad interval"),
        (_bad(("ope", 0, "confidence_level"), 0.9), "Mixed confidence"),
        (
            _bad(("ctr",), {"value": 1.2, "ci_low": 1.1, "ci_high": 1.3, "confidence_level": 0.95}),
            "within 0..1",
        ),
        (_bad(("ope",), GOOD["ope"] * 2), "twice"),
    ],
)
def test_bad_results_are_refused(results: dict[str, Any], message: str) -> None:
    with pytest.raises(ex.ExperimentsError, match=message):
        ex.check_results(results)


def test_good_results_pass() -> None:
    assert ex.check_results(GOOD) == GOOD


# ------------------------------------------------------------------ MySQL


def _write_reports(tmp_path: Path, ab: dict[str, Any] | None = None) -> tuple[Path, Path]:
    ab_path = tmp_path / "ab_test.json"
    replay_path = tmp_path / "bandit_replay.json"
    ab_path.write_text(json.dumps(ab or ab_report()))
    replay_path.write_text(json.dumps(replay_report()))
    return ab_path, replay_path


def _count(engine: Engine) -> int:
    with engine.connect() as connection:
        return int(connection.execute(select(func.count()).select_from(Experiment)).scalar_one())


def test_rows_are_saved_once_and_the_admin_api_reads_them(migrated: Engine, tmp_path: Path) -> None:
    ab_path, replay_path = _write_reports(tmp_path)
    with migrated.begin() as connection:  # another experiment's row must survive
        connection.execute(
            insert(Experiment),
            {"name": "other", "arm": "control", "policy_version": "fallback:popular",
             "started_at": dt.datetime(2026, 1, 1), "ended_at": None, "results": None},
        )  # fmt: skip
    first = ex.save_experiments(migrated, ab_path, replay_path, NOW)
    again = ex.save_experiments(migrated, ab_path, replay_path, NOW + dt.timedelta(hours=1))
    assert _count(migrated) == 3  # replaced, not added twice
    assert [r.results for r in first] == [r.results for r in again]
    arms = [a for a in AdminDB(migrated).experiments() if a.name == ex.EXPERIMENT_NAME]
    assert [(a.arm, a.policy_version) for a in arms] == [
        ("control", "ranker:v2"),
        ("treatment", "linucb:v2"),
    ]
    assert all(a.results is not None and a.results.simulated for a in arms)
    assert arms[0].started_at == (NOW + dt.timedelta(hours=1)).replace(tzinfo=dt.UTC)


def test_nothing_is_written_when_a_check_fails(migrated: Engine, tmp_path: Path) -> None:
    ab = ab_report()
    ab["per_seed"]["0"]["arms"]["treatment"]["ctr_lower"] = 0.9  # above the value
    ab_path, replay_path = _write_reports(tmp_path, ab)
    with pytest.raises(ex.ExperimentsError, match="Bad interval"):
        ex.save_experiments(migrated, ab_path, replay_path, NOW)
    assert _count(migrated) == 0


def test_cli_writes_the_rows(
    migrated: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ab_path, replay_path = _write_reports(tmp_path)
    monkeypatch.setenv(
        "SHELFSENSE_DATABASE_URL", migrated.url.render_as_string(hide_password=False)
    )
    result = CliRunner().invoke(
        app, ["save-experiments", "--ab-report", str(ab_path), "--replay-report", str(replay_path)]
    )
    assert result.exit_code == 0, result.output
    assert _count(migrated) == 2
    missing = CliRunner().invoke(
        app, ["save-experiments", "--ab-report", str(tmp_path / "no.json")]
    )
    assert missing.exit_code == 1
