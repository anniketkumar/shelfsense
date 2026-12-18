"""Tests for turning feature tables into tower inputs (shelfsense.retrieval.encoding)."""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import polars as pl
import pytest
import torch

from shelfsense.retrieval import RetrievalError
from shelfsense.retrieval.encoding import FeatureEncoder, TableEncoder

# A tiny "user features" table with one column of every kind.
TABLE = pl.DataFrame(
    {
        "customer_id": ["c1", "c2", "c3"],
        "age_bucket": pl.Series(["16-24", "25-34", None]).cast(pl.Categorical),
        "has_history": [True, True, False],
        "n_units": pl.Series([0, 9, None], dtype=pl.UInt32),
        "avg_price": pl.Series([0.01, 0.04, None], dtype=pl.Float32),
        "online_share": pl.Series([0.5, 1.0, None], dtype=pl.Float32),
        "price_bucket": pl.Series([0, 9, None], dtype=pl.Int8),
    }
)


def fit(use_ids: bool = True) -> TableEncoder:
    # c3 is not in the training pairs, so it gets no id of its own.
    return TableEncoder.fit(TABLE, "customer_id", ["c2", "c1", "c2"], use_ids=use_ids)


def test_columns_get_the_right_rule() -> None:
    encoder = fit()
    assert encoder.id_vocab == {"c1": 1, "c2": 2}  # sorted, numbered from 1
    assert encoder.categories == {"age_bucket": ["16-24", "25-34"], "price_bucket": ["0", "9"]}
    assert encoder.dense == [
        ("has_history", "flag"),
        ("n_units", "count"),
        ("avg_price", "price"),
        ("online_share", "share"),
    ]
    # +1 everywhere for the "unknown" value 0.
    assert encoder.spec.n_ids == 2
    assert encoder.spec.categorical_sizes == (3, 3)
    assert encoder.spec.n_dense == 4


def test_encode_values() -> None:
    encoder = fit()
    batch = encoder.encode(TABLE)
    assert batch.ids.tolist() == [1, 2, 0]  # c3 unknown
    assert batch.categorical.tolist() == [[1, 1], [2, 2], [0, 0]]  # missing -> 0
    dense = batch.dense
    assert dense.dtype == torch.float32
    assert dense[:, 0].tolist() == [1.0, 1.0, 0.0]
    # n_units: log(1 + x), standardised with the training mean / sd of [log 1, log 10].
    logs = [math.log1p(0), math.log1p(9)]
    mean, sd = sum(logs) / 2, abs(logs[1] - logs[0]) / math.sqrt(2)
    assert dense[0, 1].item() == pytest.approx((logs[0] - mean) / sd, rel=1e-5)
    assert dense[1, 1].item() == pytest.approx((logs[1] - mean) / sd, rel=1e-5)
    assert dense[2, 1].item() == 0.0  # missing -> the average
    assert dense[:, 3].tolist() == [0.5, 1.0, 0.0]  # shares kept, missing -> 0
    assert dense[2, 2].item() == 0.0


def test_new_rows_use_the_training_scales() -> None:
    encoder = fit()
    later = TABLE.with_columns(pl.Series("n_units", [0, 9, 9], dtype=pl.UInt32))
    # Same value -> same number, whatever else the new table holds.
    assert encoder.encode(later).dense[2, 1] == encoder.encode(TABLE).dense[1, 1]


def test_unknown_category_value_becomes_zero() -> None:
    new = TABLE.with_columns(pl.Series("age_bucket", ["65+", "16-24", None]).cast(pl.Categorical))
    assert fit().encode(new).categorical[:, 0].tolist() == [0, 1, 0]


def test_one_row_and_no_rows_encode_like_the_whole_table() -> None:
    # The API encodes one customer at a time: each row must come out exactly as it does
    # inside a bigger table (same numbers, same dtypes).
    encoder = fit()
    whole = encoder.encode(TABLE)
    for i in range(TABLE.height):
        row = encoder.encode(TABLE.slice(i, 1))
        assert row.ids.tolist() == whole.ids[i : i + 1].tolist()
        assert row.categorical.tolist() == whole.categorical[i : i + 1].tolist()
        assert torch.equal(row.dense, whole.dense[i : i + 1])
    empty = encoder.encode(TABLE.head(0))
    assert empty.categorical.shape == (0, 2)
    assert empty.dense.shape == (0, 4)
    assert empty.categorical.dtype == torch.long
    assert empty.dense.dtype == torch.float32


def test_missing_flag_stays_missing() -> None:
    # A missing flag is NaN, not 0 (the API must fill flags itself, see serving/models.py).
    table = TABLE.with_columns(pl.Series("has_history", [True, None, False]))
    assert math.isnan(fit().encode(table).dense[1, 0].item())


def test_ids_switched_off() -> None:
    encoder = fit(use_ids=False)
    assert encoder.id_vocab == {}
    assert encoder.spec.n_ids == 0
    assert encoder.encode(TABLE).ids.tolist() == [0, 0, 0]


def test_missing_column_is_a_clear_error() -> None:
    with pytest.raises(RetrievalError, match="online_share"):
        fit().encode(TABLE.drop("online_share"))


def test_unknown_column_type_is_rejected() -> None:
    with_day = TABLE.with_columns(pl.lit(dt.date(2020, 1, 1)).alias("day"))
    with pytest.raises(RetrievalError, match="Don't know"):
        TableEncoder.fit(with_day, "customer_id", [])


def test_save_and_load_give_the_same_encoding(tmp_path: Path) -> None:
    encoder = FeatureEncoder(users=fit(), items=fit(use_ids=False))
    path = encoder.save(tmp_path / "enc")
    loaded = FeatureEncoder.load(path.parent)
    assert loaded == encoder
    for a, b in zip(
        (loaded.users.encode(TABLE).ids, loaded.users.encode(TABLE).dense),
        (encoder.users.encode(TABLE).ids, encoder.users.encode(TABLE).dense),
        strict=True,
    ):
        assert torch.equal(a, b)
