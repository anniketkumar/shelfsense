"""Tests for the comparison with obp on the Open Bandit Dataset (shelfsense.ope.obd).

No real OBD data and no obp here: a few made-up CSV files in OBD's layout, and
``fixtures/obp_golden.json`` (a made-up log plus obp 0.5.7's answers on it, written by
``scripts/obp_reference/make_golden.py``).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from shelfsense.cli import app
from shelfsense.ope import OPEError
from shelfsense.ope.obd import (
    COMPARED,
    ObdConfig,
    ObdLog,
    compare_with_obp,
    ctr_table,
    load_obd_config,
    load_obd_log,
    our_estimates,
    read_reference,
    relative_difference,
    to_logged_data,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).parent / "fixtures" / "obp_golden.json"
N_ACTIONS, LEN_LIST = 5, 3


def write_obd(root: Path, policy: str, n: int, seed: int, campaign: str = "all") -> None:
    """A made-up OBD log: shuffled timestamps, positions 1-3, every item at least once."""
    rng = np.random.default_rng(seed)
    item = np.concatenate([np.arange(N_ACTIONS), rng.integers(0, N_ACTIONS, n - N_ACTIONS)])
    folder = root / policy / campaign
    folder.mkdir(parents=True)
    pl.DataFrame(
        {
            "": np.arange(n),
            "timestamp": [f"2019-11-24 00:{m // 60:02d}:{m % 60:02d}+00:00" for m in range(n)],
            "item_id": item,
            "position": rng.integers(1, LEN_LIST + 1, n),
            "click": (rng.random(n) < 0.3).astype(int),
            "propensity_score": np.full(n, 1 / N_ACTIONS),
            "user_feature_0": ["a"] * n,
        }
    ).sample(fraction=1.0, shuffle=True, seed=seed).write_csv(folder / f"{campaign}.csv")


def target_table() -> np.ndarray:
    weights = np.arange(1, N_ACTIONS + 1, dtype=float)[:, None] * np.ones(LEN_LIST)
    table: np.ndarray = weights / weights.sum(axis=0)
    return table


def reference_by_hand(obd_dir: Path, settings: ObdConfig) -> dict[str, Any]:
    """What run_obp.py would write, computed with obp's 3-D formulas written out by hand."""
    frame = pl.read_csv(obd_csv_path(obd_dir, settings.behavior_policy))
    action = frame["item_id"].to_numpy()
    position = frame["position"].to_numpy() - 1
    reward = frame["click"].to_numpy().astype(float)
    pscore = frame["propensity_score"].to_numpy()
    table = np.full((N_ACTIONS, LEN_LIST), reward.mean())
    for a in range(N_ACTIONS):
        for p in range(LEN_LIST):
            hit = (action == a) & (position == p)
            if hit.any():
                table[a, p] = reward[hit].mean()
    dist = target_table()
    w = dist[action, position] / pscore
    q_shown = table[action, position]
    dm_rounds = (dist * table).sum(axis=0)[position]
    estimates = {
        "ips": float(np.mean(w * reward)),
        "snips": float(np.sum(w * reward) / np.sum(w)),
        "dm": float(np.mean(dm_rounds)),
        "dr": float(np.mean(dm_rounds + w * (reward - q_shown))),
        "ips_clip": float(np.mean(np.minimum(w, settings.clip) * reward)),
        "dr_clip": float(np.mean(dm_rounds + np.minimum(w, settings.clip) * (reward - q_shown))),
    }
    return {
        "obp_version": "by hand",
        "obd_dir": str(obd_dir),
        "sample": False,
        "settings": {k: list(v) if k == "seeds" else v for k, v in vars(settings).items()},
        "n_rounds": len(action),
        "n_actions": N_ACTIONS,
        "len_list": LEN_LIST,
        "on_policy_value": None,
        "ctr_table": table.tolist(),
        "seeds": [
            {
                "seed": s,
                "action_dist": dist.tolist(),
                "estimates": dict(estimates),
                "intervals": None,
            }
            for s in settings.seeds
        ],
    }


def obd_csv_path(obd_dir: Path, policy: str) -> Path:
    return obd_dir / policy / "all" / "all.csv"


@pytest.fixture
def obd_dir(tmp_path: Path) -> Path:
    write_obd(tmp_path, "random", 400, seed=1)
    write_obd(tmp_path, "bts", 300, seed=2)
    return tmp_path


SETTINGS = ObdConfig(seeds=(0, 1), clip=2.0, n_boot=100, ci_max_rounds=0)


# ------------------------------------------------------------------ obp's own numbers


def test_golden_file_matches_obp() -> None:
    """Every estimator gives obp 0.5.7's number on a log where every round differs."""
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    raw = golden["inputs"]
    position = np.array(raw["position"])
    n_actions = np.array(raw["action_dist"]).shape[1]
    log = ObdLog(
        action=np.array(raw["action"], dtype=np.int64),
        position=position.astype(np.int64),
        reward=np.array(raw["reward"]),
        pscore=np.array(raw["pscore"]),
        n_actions=n_actions,
        len_list=int(position.max()) + 1,
    )
    data = to_logged_data(
        log, np.array(raw["action_dist"]), np.array(raw["estimated_rewards_by_reg_model"])
    )
    ours = our_estimates(data, clip=golden["clip"])
    for name in COMPARED:
        assert ours[name] == pytest.approx(golden["obp"][name], rel=1e-12, abs=0), name
    # The clip really bites in this file, so the clipped variants are a real test.
    assert ours["ips_clip"] != pytest.approx(ours["ips"], rel=1e-3)


# ------------------------------------------------------------------ reading OBD


def test_load_sorts_by_time_and_renumbers_positions(obd_dir: Path) -> None:
    log = load_obd_log(obd_dir, "random", "all")
    raw = pl.read_csv(obd_csv_path(obd_dir, "random")).sort("timestamp")
    assert len(log) == 400
    assert log.n_actions == N_ACTIONS and log.len_list == LEN_LIST
    assert np.array_equal(log.action, raw["item_id"].to_numpy())
    assert np.array_equal(log.position, raw["position"].to_numpy() - 1)
    assert log.pscore == pytest.approx(1 / N_ACTIONS)


def test_load_missing_log(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Open Bandit Dataset"):
        load_obd_log(tmp_path, "random", "all")


def test_load_rejects_clicks_that_are_not_0_or_1(obd_dir: Path) -> None:
    path = obd_csv_path(obd_dir, "random")
    frame = pl.read_csv(path).with_columns(pl.lit(2).alias("click"))
    frame.write_csv(path)
    with pytest.raises(OPEError, match="click must be 0 or 1"):
        load_obd_log(obd_dir, "random", "all")


def test_ctr_table_fills_unseen_pairs_with_the_overall_rate() -> None:
    log = ObdLog(
        action=np.array([0, 0, 1, 2]),
        position=np.array([0, 0, 1, 0]),
        reward=np.array([1.0, 0.0, 1.0, 0.0]),
        pscore=np.full(4, 0.5),
        n_actions=3,
        len_list=2,
    )
    table = ctr_table(log)
    assert table.shape == (3, 2)
    assert table[0, 0] == 0.5 and table[1, 1] == 1.0 and table[2, 0] == 0.0
    assert table[0, 1] == table[1, 0] == table[2, 1] == 0.5  # never shown: overall rate


# ------------------------------------------------------------------ 3-D to 2-D


def test_table_and_per_round_inputs_give_the_same_log(obd_dir: Path) -> None:
    log = load_obd_log(obd_dir, "random", "all")
    table = target_table()
    per_round = np.broadcast_to(table, (len(log), N_ACTIONS, LEN_LIST))
    a = to_logged_data(log, table, table)
    b = to_logged_data(log, per_round, per_round)
    assert np.array_equal(a.action_dist, b.action_dist)
    assert a.action_dist[0] == pytest.approx(table[:, log.position[0]])


def test_to_logged_data_rejects_wrong_shapes(obd_dir: Path) -> None:
    log = load_obd_log(obd_dir, "random", "all")
    with pytest.raises(OPEError, match="action_dist must have shape"):
        to_logged_data(log, np.ones((N_ACTIONS, LEN_LIST + 1)))


def test_relative_difference() -> None:
    assert relative_difference(1.1, 1.0) == pytest.approx(0.1)
    assert relative_difference(0.2, 0.0) == pytest.approx(0.2)


# ------------------------------------------------------------------ the comparison


def test_compare_passes_when_numbers_agree(obd_dir: Path) -> None:
    report = compare_with_obp(reference_by_hand(obd_dir, SETTINGS))
    assert report["passed"], report["problems"]
    assert report["ctr_table_max_abs_diff"] < 1e-12
    assert len(report["seeds"]) == 2
    assert report["on_policy_value"] == pytest.approx(
        pl.read_csv(obd_csv_path(obd_dir, "bts"))["click"].mean()
    )
    summary = report["summary"]["dr"]
    assert summary["max_rel_diff"] < 1e-12
    assert "relative_error_vs_on_policy" in summary


def test_compare_flags_a_different_estimate(obd_dir: Path) -> None:
    reference = reference_by_hand(obd_dir, SETTINGS)
    reference["seeds"][1]["estimates"]["snips"] *= 1.001
    report = compare_with_obp(reference)
    assert not report["passed"]
    diff = report["seeds"][1]["estimators"]["snips"]["rel_diff"]
    assert report["problems"] == [f"seed 1 snips: relative difference {diff:.3g}"]


def test_compare_flags_a_different_reward_table(obd_dir: Path) -> None:
    reference = reference_by_hand(obd_dir, SETTINGS)
    reference["ctr_table"][0][0] += 0.01
    report = compare_with_obp(reference)
    assert any("ctr_table" in p for p in report["problems"])


def test_compare_stops_when_the_logs_differ(obd_dir: Path) -> None:
    reference = reference_by_hand(obd_dir, SETTINGS)
    reference["n_rounds"] += 1
    with pytest.raises(OPEError, match="readers disagree"):
        compare_with_obp(reference)


def test_compare_checks_intervals(obd_dir: Path) -> None:
    settings = ObdConfig(seeds=(0,), clip=2.0, n_boot=100, ci_max_rounds=10_000)
    reference = reference_by_hand(obd_dir, settings)
    first = compare_with_obp(reference)  # no obp intervals in the file: none compared
    assert not first["intervals_compared"]
    # Our own intervals, used as "obp's", must pass; shifted ones must fail.
    ours = compare_with_obp(
        {**reference, "seeds": [{**reference["seeds"][0], "intervals": _wide()}]}
    )
    lower, upper = ours["seeds"][0]["estimators"]["dr"]["ci_ours"]
    same = copy.deepcopy(reference)
    same["seeds"][0]["intervals"] = {
        name: dict(
            zip(("lower", "upper"), ours["seeds"][0]["estimators"][name]["ci_ours"], strict=True)
        )
        for name in COMPARED
    }
    assert compare_with_obp(same)["passed"]
    shifted = copy.deepcopy(same)
    shifted["seeds"][0]["intervals"]["dr"] = {"lower": upper, "upper": upper + (upper - lower)}
    report = compare_with_obp(shifted)
    assert report["problems"] == ["seed 0 dr: interval ends differ too much"]


def _wide() -> dict[str, dict[str, float]]:
    return {name: {"lower": -1.0, "upper": 2.0} for name in COMPARED}


# ------------------------------------------------------------------ files and CLI


def test_repo_config_is_valid() -> None:
    config = load_obd_config(REPO_ROOT / "configs" / "ope.yaml")
    assert config.behavior_policy == "random" and config.target_policy == "bts"
    assert len(config.seeds) >= 3


def test_config_rejects_unknown_settings(tmp_path: Path) -> None:
    path = tmp_path / "ope.yaml"
    path.write_text("obd:\n  campaign: all\n  typo: 1\n", encoding="utf-8")
    with pytest.raises(OPEError, match="typo"):
        load_obd_config(path)
    with pytest.raises(OPEError, match="campaign"):
        ObdConfig(campaign="kids")


def test_read_reference_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"run_obp\.py"):
        read_reference(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(OPEError, match="not an obp reference"):
        read_reference(bad)


def test_cli_writes_report_and_fails_on_mismatch(obd_dir: Path, tmp_path: Path) -> None:
    reference = reference_by_hand(obd_dir, SETTINGS)
    ref_path, report_path = tmp_path / "ref.json", tmp_path / "out" / "ope_obd.json"
    ref_path.write_text(json.dumps(reference), encoding="utf-8")
    args = ["ope-obd", "--reference", str(ref_path), "--report", str(report_path)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert json.loads(report_path.read_text(encoding="utf-8"))["passed"]

    reference["seeds"][0]["estimates"]["ips"] += 0.1
    ref_path.write_text(json.dumps(reference), encoding="utf-8")
    assert CliRunner().invoke(app, args).exit_code == 1
