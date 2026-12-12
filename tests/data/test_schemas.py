"""Tests for src/shelfsense/data/schemas.py.

Each "bad fixture" starts from tables that pass every check, breaks exactly one
thing, and asserts that validation fails loudly and names what broke.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Callable
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from shelfsense.cli import app
from shelfsense.data import schemas
from shelfsense.data.schemas import DataValidationError, validate_all

Tables = dict[str, pl.DataFrame]
Write = Callable[[Tables], Path]


def _set(table: str, column: str, row: int, value: object) -> Callable[[Tables], None]:
    """Make a change that puts ``value`` in one cell, keeping the column's type."""

    def change(t: Tables) -> None:
        df = t[table]
        dtype = df.schema[column]
        values = df[column].cast(pl.String if dtype == pl.Categorical else dtype).to_list()
        values[row] = value
        t[table] = df.with_columns(pl.Series(column, values).cast(dtype))

    return change


def _duplicate_first_row(table: str) -> Callable[[Tables], None]:
    def change(t: Tables) -> None:
        t[table] = pl.concat([t[table], t[table].head(1)])

    return change


def _drop(table: str, column: str) -> Callable[[Tables], None]:
    def change(t: Tables) -> None:
        t[table] = t[table].drop(column)

    return change


def _add_column(table: str) -> Callable[[Tables], None]:
    def change(t: Tables) -> None:
        t[table] = t[table].with_columns(pl.lit(1).alias("surprise"))

    return change


def _cast(table: str, column: str, dtype: pl.DataType) -> Callable[[Tables], None]:
    def change(t: Tables) -> None:
        t[table] = t[table].with_columns(pl.col(column).cast(dtype))

    return change


# (what breaks, the change, text that must appear in the error)
BAD_FIXTURES = [
    ("article id too short", _set("articles", "article_id", 0, "108775015"), "articles.article_id"),
    ("article id repeated", _duplicate_first_row("articles"), "field_uniqueness"),
    ("missing category", _set("articles", "section_name", 1, None), "not_nullable"),
    ("missing product name", _set("articles", "prod_name", 0, None), "articles.prod_name"),
    ("extra column", _add_column("articles"), "surprise"),
    ("missing column", _drop("customers", "age"), "age"),
    ("customer id not a hash", _set("customers", "customer_id", 0, "CUSTOMER-1"), "str_matches"),
    ("customer id repeated", _duplicate_first_row("customers"), "customers.customer_id"),
    ("age too low", _set("customers", "age", 1, 12), "in_range(16, 100)"),
    ("unknown club status", _set("customers", "club_member_status", 0, "GOLD"), "GOLD"),
    (
        "news frequency not normalised",
        _set("customers", "fashion_news_frequency", 0, "None"),
        "None",
    ),
    ("date after the data ends", _set("transactions", "t_dat", 2, dt.date(2021, 1, 1)), "t_dat"),
    ("missing date", _set("transactions", "t_dat", 0, None), "transactions.t_dat"),
    ("date stored as text", _cast("transactions", "t_dat", pl.String()), "t_dat"),
    ("free item", _set("transactions", "price", 0, 0.0), "transactions.price"),
    ("unscaled price", _set("transactions", "price", 0, 59.99), "59.99"),
    ("price as float64", _cast("transactions", "price", pl.Float64()), "Float32"),
    ("unknown sales channel", _set("transactions", "sales_channel_id", 1, 3), "sales_channel_id"),
    ("zero quantity", _set("transactions", "quantity", 0, 0), "transactions.quantity"),
    ("same purchase twice", _duplicate_first_row("transactions"), "multiple_fields_uniqueness"),
    ("unknown customer", _set("transactions", "customer_id", 2, "f" * 64), "exists in customers"),
    ("unknown article", _set("transactions", "article_id", 2, "0999999999"), "exists in articles"),
]


def test_good_tables_pass(write: Write, tables: Tables) -> None:
    validate_all(write(tables))  # No error = pass.


@pytest.mark.parametrize(
    ("change", "expected"),
    [pytest.param(change, expected, id=name) for name, change, expected in BAD_FIXTURES],
)
def test_bad_fixture_fails_loudly(
    write: Write, tables: Tables, change: Callable[[Tables], None], expected: str
) -> None:
    change(tables)
    with pytest.raises(DataValidationError) as caught:
        validate_all(write(tables))
    assert expected in str(caught.value)


def test_every_problem_is_reported_in_one_run(write: Write, tables: Tables) -> None:
    _set("customers", "age", 1, 12)(tables)
    _set("transactions", "quantity", 0, 0)(tables)
    _set("articles", "article_id", 0, "x")(tables)
    with pytest.raises(DataValidationError) as caught:
        validate_all(write(tables))
    failed = {(p.table, p.column) for p in caught.value.problems}
    assert {
        ("customers", "age"),
        ("transactions", "quantity"),
        ("articles", "article_id"),
    } <= failed


def test_problem_shows_count_and_examples(write: Write, tables: Tables) -> None:
    _set("customers", "age", 1, 12)(tables)
    with pytest.raises(DataValidationError) as caught:
        validate_all(write(tables))
    (problem,) = caught.value.problems
    assert problem.rows == 1
    assert problem.examples == ("12",)


def test_failures_in_different_months_are_added_up(write: Write, tables: Tables) -> None:
    # Row 0 is in 2018-09, row 2 is in 2020-09: checked in separate months.
    _set("transactions", "quantity", 0, 0)(tables)
    _set("transactions", "quantity", 2, 0)(tables)
    with pytest.raises(DataValidationError) as caught:
        validate_all(write(tables))
    (problem,) = caught.value.problems
    assert problem.rows == 2


def test_foreign_keys_skipped_when_a_table_is_broken(write: Write, tables: Tables) -> None:
    # A broken customers file would make every transaction look orphaned.
    # Report only the root cause.
    _set("customers", "customer_id", 0, "bad")(tables)
    with pytest.raises(DataValidationError) as caught:
        validate_all(write(tables))
    assert all(p.table == "customers" for p in caught.value.problems)


def test_one_table_can_be_checked_alone(write: Write, tables: Tables) -> None:
    _set("transactions", "customer_id", 2, "f" * 64)(tables)  # Orphan, but FKs need all three.
    folder = write(tables)
    validate_all(folder, ["transactions"])
    validate_all(folder, ["customers", "articles"])


def test_empty_transactions_pass(write: Write, tables: Tables) -> None:
    tables["transactions"] = tables["transactions"].clear()
    validate_all(write(tables))


def test_missing_file_has_helpful_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make ingest"):
        validate_all(tmp_path)


def test_unknown_table_name_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown table"):
        validate_all(tmp_path, ["orders"])


def test_command_line_exit_codes(
    write: Write, tables: Tables, caplog: pytest.LogCaptureFixture
) -> None:
    folder = write(tables)
    assert CliRunner().invoke(app, ["validate", "--processed-dir", str(folder)]).exit_code == 0

    _set("transactions", "sales_channel_id", 0, 9)(tables)
    folder = write(tables)
    with caplog.at_level(logging.ERROR):
        assert CliRunner().invoke(app, ["validate", "--processed-dir", str(folder)]).exit_code == 1
    assert "transactions.sales_channel_id" in caplog.text


def test_ingest_stops_when_raw_data_breaks_the_contract(tmp_path: Path, tables: Tables) -> None:
    """The pipeline fails loudly end to end: a bad raw CSV makes `make ingest` exit with 1."""
    raw = tmp_path / "raw"
    raw.mkdir()
    for name, df in tables.items():
        csv_name = "transactions_train.csv" if name == "transactions" else f"{name}.csv"
        df.drop("quantity", strict=False).write_csv(raw / csv_name)
    out = tmp_path / "processed"
    argv = ["ingest", "--raw-dir", str(raw), "--out-dir", str(out)]
    assert CliRunner().invoke(app, argv).exit_code == 0

    bad = pl.read_csv(raw / "transactions_train.csv").with_columns(
        pl.when(pl.col("article_id").cast(pl.String).str.ends_with("15"))
        .then(pl.lit("0000000001"))
        .otherwise(pl.col("article_id").cast(pl.String).str.zfill(10))
        .alias("article_id")
    )
    bad.write_csv(raw / "transactions_train.csv")
    assert CliRunner().invoke(app, argv).exit_code == 1
    assert CliRunner().invoke(app, [*argv, "--skip-validation"]).exit_code == 0


def test_guards_match_known_real_data_facts() -> None:
    """The real H&M values measured in #10 must all be allowed."""
    assert schemas.AGE_MIN <= 16 and schemas.AGE_MAX >= 99
    assert dt.date(2018, 9, 20) == schemas.FIRST_DAY
    assert dt.date(2020, 9, 22) == schemas.LAST_DAY
    assert schemas.PRICE_MAX >= 0.5915
    assert set(schemas.SALES_CHANNELS) == {1, 2}
