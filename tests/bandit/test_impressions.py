"""Tests for the impression log (shelfsense.bandit.impressions)."""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from shelfsense.bandit import BanditError
from shelfsense.bandit.impressions import (
    COLUMNS,
    SUM_TOLERANCE,
    ImpressionLog,
    check_impressions,
    make_row,
    read_impressions,
    to_frame,
    to_slot_rows,
)
from shelfsense.bandit.policies import POLICIES, Candidates, FloatArray, Slate, make_policy
from shelfsense.bandit.synthetic import LinearWorld
from shelfsense.cli import app
from shelfsense.data.schemas import DataValidationError

TS = dt.datetime(2026, 12, 14, 9, 0, tzinfo=dt.UTC)


def serve(
    policy_name: str,
    rounds: int = 30,
    slate_size: int = 4,
    seed: int = 0,
    log: ImpressionLog | None = None,
) -> list[dict[str, Any]]:
    """Play a small made-up world and return one log row per served slate.

    With ``log``, every slate is also recorded there, with the same fields.
    """
    world = LinearWorld(context_dim=2, item_dim=2, n_candidates=8, seed=seed)
    policy = make_policy(policy_name, world.dim, slate_size=slate_size, seed=seed)
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(rounds):
        context, candidates, true_mean = world.draw_round(rng)
        slate = policy.select(context, candidates)
        fields: dict[str, Any] = {
            "policy": policy.name,
            "policy_version": "v1",
            "request_id": str(uuid.uuid5(uuid.NAMESPACE_OID, f"{policy_name}-{seed}-{t}")),
            "ts": TS + dt.timedelta(seconds=t),
            "customer_id": f"customer-{t % 3}",
        }
        rows.append(make_row(slate, candidates, context, **fields))
        if log is not None:
            log.record(slate, candidates, context, **fields)
        policy.update_slate(context, candidates, slate, list(true_mean[list(slate.indices)]))
    return rows


@pytest.fixture(scope="module")
def good_log() -> pl.DataFrame:
    return to_frame([row for name in sorted(POLICIES) for row in serve(name)])


def failed_checks(df: pl.DataFrame) -> set[str]:
    with pytest.raises(DataValidationError) as info:
        check_impressions(df)
    # Our own checks read "name: what it means"; pandera's built-in ones keep their name.
    return {p.check.split(":")[0] for p in info.value.problems}


def edit_first_row(df: pl.DataFrame, column: str, value: object) -> pl.DataFrame:
    """Replace ``column`` in row 0 only, keeping the column's type."""
    new = df[column].to_list()
    new[0] = value
    return df.with_columns(pl.Series(column, new, dtype=COLUMNS[column]))


# ------------------------------------------------------------------ the contract


@pytest.mark.parametrize("policy_name", sorted(POLICIES))
def test_propensities_sum_to_1_per_slot(policy_name: str) -> None:
    df = to_frame(serve(policy_name))
    for probs in df["slot_probabilities"].to_list():
        sums = np.asarray(probs).sum(axis=1)
        np.testing.assert_allclose(sums, 1.0, atol=SUM_TOLERANCE)
    check_impressions(df)


def test_good_log_passes_and_has_the_issue_fields(good_log: pl.DataFrame) -> None:
    check_impressions(good_log)
    required = {
        "request_id",
        "context",
        "candidates",
        "chosen",
        "propensity",
        "policy_version",
        "ts",
    }
    assert required <= set(good_log.columns)
    assert good_log.height == 3 * 30


def test_propensity_is_the_chosen_items_slot_probability(good_log: pl.DataFrame) -> None:
    for row in good_log.iter_rows(named=True):
        probs = np.asarray(row["slot_probabilities"])
        expected = probs[np.arange(len(row["chosen"])), row["chosen_index"]]
        np.testing.assert_allclose(row["propensity"], expected)
        assert [row["candidates"][i] for i in row["chosen_index"]] == row["chosen"]


def test_slots_dont_sum_to_1_is_caught(good_log: pl.DataFrame) -> None:
    probs = good_log["slot_probabilities"][0].to_list()
    probs[1] = [p * 0.9 for p in probs[1]]
    bad = edit_first_row(good_log, "slot_probabilities", probs)
    assert "probabilities_sum_to_1" in failed_checks(bad)


def test_negative_probability_is_caught(good_log: pl.DataFrame) -> None:
    probs = good_log["slot_probabilities"][0].to_list()
    probs[0] = [0.0] * len(probs[0])
    probs[0][0], probs[0][1] = -0.5, 1.5
    bad = edit_first_row(good_log, "slot_probabilities", probs)
    assert "probabilities_in_0_1" in failed_checks(bad)


def test_propensity_that_disagrees_with_its_slot_is_caught(good_log: pl.DataFrame) -> None:
    props = good_log["propensity"][0].to_list()
    props[0] = props[0] / 2
    bad = edit_first_row(good_log, "propensity", props)
    assert failed_checks(bad) == {"propensity_matches_slot"}


def test_zero_propensity_is_caught(good_log: pl.DataFrame) -> None:
    row = good_log.row(0, named=True)
    probs = [list(p) for p in row["slot_probabilities"]]
    probs[0] = [0.0] * len(probs[0])
    probs[0][row["chosen_index"][0]] = 0.0
    other = next(i for i in range(len(probs[0])) if i != row["chosen_index"][0])
    probs[0][other] = 1.0
    props = list(row["propensity"])
    props[0] = 0.0
    bad = edit_first_row(edit_first_row(good_log, "slot_probabilities", probs), "propensity", props)
    assert "propensity_matches_slot" in failed_checks(bad)


def test_item_placed_earlier_must_get_0_later(good_log: pl.DataFrame) -> None:
    row = good_log.row(0, named=True)
    probs = [list(p) for p in row["slot_probabilities"]]
    first = row["chosen_index"][0]
    # Slot 2 gives the item already in slot 1 a share; slot 2 still sums to 1.
    probs[1] = [p * 0.5 for p in probs[1]]
    probs[1][first] += 0.5
    props = list(row["propensity"])
    props[1] = probs[1][row["chosen_index"][1]]
    bad = edit_first_row(edit_first_row(good_log, "slot_probabilities", probs), "propensity", props)
    assert failed_checks(bad) == {"placed_items_get_0_later"}


def test_wrong_number_of_slot_entries_is_caught(good_log: pl.DataFrame) -> None:
    bad = edit_first_row(good_log, "explored", good_log["explored"][0].to_list()[:-1])
    assert "one_entry_per_slot" in failed_checks(bad)


def test_probabilities_for_the_wrong_number_of_candidates_are_caught(
    good_log: pl.DataFrame,
) -> None:
    probs = [[*p, 0.0] for p in good_log["slot_probabilities"][0].to_list()]
    bad = edit_first_row(good_log, "slot_probabilities", probs)
    assert "one_probability_per_candidate" in failed_checks(bad)


def test_chosen_not_matching_its_index_is_caught(good_log: pl.DataFrame) -> None:
    chosen = good_log["chosen"][0].to_list()
    chosen[0] = "not-a-candidate"
    bad = edit_first_row(good_log, "chosen", chosen)
    assert "chosen_matches_index" in failed_checks(bad)


def test_repeated_items_are_caught(good_log: pl.DataFrame) -> None:
    candidates = good_log["candidates"][0].to_list()
    candidates[1] = candidates[0]
    bad = edit_first_row(good_log, "candidates", candidates)
    assert "unique_items" in failed_checks(bad)


def test_duplicate_request_id_and_bad_uuid_are_caught(good_log: pl.DataFrame) -> None:
    ids = good_log["request_id"].to_list()
    ids[1] = ids[0]
    ids[2] = "not-a-uuid"
    bad = good_log.with_columns(pl.Series("request_id", ids))
    checks = failed_checks(bad)
    assert any("unique" in c for c in checks)
    assert any("str_matches" in c for c in checks)


def test_missing_column_and_wrong_type_are_caught(good_log: pl.DataFrame) -> None:
    with pytest.raises(DataValidationError):
        check_impressions(good_log.drop("propensity"))
    with pytest.raises(DataValidationError):
        check_impressions(good_log.with_columns(pl.col("ts").dt.replace_time_zone(None)))


def test_problems_name_the_check_and_are_readable(good_log: pl.DataFrame) -> None:
    props = good_log["propensity"][0].to_list()
    props[0] = props[0] / 2
    with pytest.raises(DataValidationError, match="propensity_matches_slot") as info:
        check_impressions(edit_first_row(good_log, "propensity", props))
    (problem,) = info.value.problems
    assert problem.rows == 1
    assert problem.examples == (f"request_id {good_log['request_id'][0]}",)


# ------------------------------------------------------------------ building rows


def test_make_row_fills_id_and_time() -> None:
    slate, candidates, context = _one_slate()
    row = make_row(slate, candidates, context, policy="epsilon_greedy", policy_version="v1")
    assert len(str(row["request_id"])) == 36
    assert row["ts"].tzinfo is not None
    assert row["customer_id"] is None
    check_impressions(to_frame([row]))


def _one_slate() -> tuple[Slate, Candidates, FloatArray]:
    world = LinearWorld(context_dim=2, item_dim=2, n_candidates=5)
    context, candidates, _ = world.draw_round(np.random.default_rng(0))
    slate = make_policy("epsilon_greedy", world.dim, slate_size=3, seed=0).select(
        context, candidates
    )
    return slate, candidates, context


def test_make_row_rejects_naive_time_and_wrong_candidates() -> None:
    slate, candidates, context = _one_slate()
    with pytest.raises(BanditError, match="time zone"):
        make_row(
            slate, candidates, context, policy="p", policy_version="v1", ts=dt.datetime(2026, 1, 1)
        )
    fewer = Candidates(candidates.item_ids[:4], candidates.features[:4])
    with pytest.raises(BanditError):
        make_row(slate, fewer, context, policy="p", policy_version="v1")


# ------------------------------------------------------------------ writing and reading


def test_log_writes_parts_and_reads_back_the_same(tmp_path: Path) -> None:
    log_dir = tmp_path / "impressions"
    with ImpressionLog(log_dir, flush_every=10) as log:
        rows = serve("linear_ts", rounds=25, log=log)
    assert sorted(p.name for p in log_dir.iterdir()) == [
        "part-00000.parquet",
        "part-00001.parquet",
        "part-00002.parquet",
    ]
    assert log.rows_written == 25
    back = read_impressions(log_dir)
    assert back.equals(to_frame(rows))


def test_record_flushes_and_a_second_run_adds_new_parts(tmp_path: Path) -> None:
    world = LinearWorld(context_dim=2, item_dim=2, n_candidates=6)
    policy = make_policy("epsilon_greedy", world.dim, slate_size=2, seed=3)
    rng = np.random.default_rng(3)
    for _run in range(2):
        with ImpressionLog(tmp_path, flush_every=4) as log:
            for _ in range(5):
                context, candidates, _ = world.draw_round(rng)
                request_id = log.record(
                    policy.select(context, candidates),
                    candidates,
                    context,
                    policy=policy.name,
                    policy_version="v1",
                )
                assert len(request_id) == 36
    assert len(list(tmp_path.glob("part-*.parquet"))) == 4
    assert read_impressions(tmp_path).height == 10


def test_bad_batch_is_not_written(tmp_path: Path) -> None:
    slate, candidates, context = _one_slate()
    wrong = dataclasses.replace(slate, propensities=slate.propensities / 2)
    log = ImpressionLog(tmp_path)
    log.record(wrong, candidates, context, policy="epsilon_greedy", policy_version="v1")
    with pytest.raises(DataValidationError):
        log.flush()
    assert not list(tmp_path.glob("*.parquet"))


def test_read_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_impressions(tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="part"):
        read_impressions(tmp_path)
    with pytest.raises(BanditError):
        ImpressionLog(tmp_path, flush_every=0)


def test_read_one_file(tmp_path: Path) -> None:
    df = to_frame(serve("linucb", rounds=3))
    df.write_parquet(tmp_path / "one.parquet")
    assert read_impressions(tmp_path / "one.parquet").equals(df)


def test_slot_rows_match_the_mysql_shape(good_log: pl.DataFrame) -> None:
    slots = to_slot_rows(good_log)
    assert slots.height == int(good_log["chosen"].list.len().sum())
    assert slots.columns == [
        "request_id",
        "ts",
        "policy",
        "policy_version",
        "customer_id",
        "session_id",
        "rank",
        "product_id",
        "propensity",
        "is_exploration",
        "expected_reward",
    ]
    first = good_log.row(0, named=True)
    mine = slots.filter(pl.col("request_id") == first["request_id"])
    assert mine["rank"].to_list() == list(range(1, len(first["chosen"]) + 1))
    assert mine["product_id"].to_list() == first["chosen"]
    assert mine["propensity"].to_list() == first["propensity"]


def test_cli_validate_impressions(tmp_path: Path) -> None:
    to_frame(serve("linucb", rounds=3)).write_parquet(tmp_path / "part-00000.parquet")
    ok = CliRunner().invoke(app, ["validate-impressions", str(tmp_path)])
    assert ok.exit_code == 0, ok.output
    bad = to_frame(serve("linucb", rounds=3)).with_columns(
        pl.col("propensity").list.eval(pl.element() * 0.5)
    )
    bad.write_parquet(tmp_path / "part-00001.parquet")
    failed = CliRunner().invoke(app, ["validate-impressions", str(tmp_path)])
    assert failed.exit_code == 1
