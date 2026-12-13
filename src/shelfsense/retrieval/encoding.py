"""Turn the feature tables (``shelfsense.data.features``) into tensors for the towers.

A neural network only understands numbers, so every column needs a rule:

==========================  ========================================================
Column kind                 What the encoder does
==========================  ========================================================
id (``customer_id`` ...)    looked up in an id list learned from the training pairs:
                            ``1 .. n`` for known ids, ``0`` = unknown (new customer
                            or article, or ids switched off)
category (colour, age ...)  looked up in a list of the values seen in the training
                            snapshot: ``1 .. n``, ``0`` = unknown or missing
``price_bucket``            treated as a category (0..9 becomes ``"0"``..``"9"``)
yes/no (``has_history``)    1.0 or 0.0
count or days (whole nr.)   ``log(1 + x)``, then *standardised* (minus the training
                            mean, divided by the training standard deviation), so
                            a customer with 500 units doesn't drown out the rest.
                            Missing (no history) becomes 0 = "average"; the yes/no
                            column says why it is missing.
price                       ``log(price)``, then standardised the same way
share (0..1)                kept as it is; missing becomes 0
==========================  ========================================================

The means, standard deviations and lists are **learned once from training data** and
then reused unchanged for validation, test and serving. They are saved with the model
(:meth:`FeatureEncoder.save`), because the API (#61) must encode a customer exactly
the way training did.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
import polars as pl
import torch

from shelfsense.retrieval import RetrievalError
from shelfsense.retrieval.model import UNKNOWN, TowerInput, TowerSpec

USER_ID: Final = "customer_id"
ITEM_ID: Final = "article_id"
# Float columns that are prices (log + standardise). Every other float is a share.
PRICE_COLUMNS: Final = frozenset({"avg_price", "median_price"})
# Whole-number columns that are labels, not amounts.
CATEGORY_INT_COLUMNS: Final = frozenset({"price_bucket"})
# A standard deviation of 0 (every value the same) would divide by zero.
MIN_STD: Final = 1e-6

ENCODER_FILE: Final = "encoder.json"


def _kind(name: str, dtype: pl.DataType) -> str:
    """Which rule from the table above a column follows."""
    if name in CATEGORY_INT_COLUMNS or isinstance(dtype, pl.Enum | pl.Categorical | pl.String):
        return "category"
    if dtype == pl.Boolean:
        return "flag"
    if dtype.is_integer():
        return "count"
    if dtype.is_float():
        return "price" if name in PRICE_COLUMNS else "share"
    raise RetrievalError(f"Don't know how to encode column {name!r} of type {dtype}")


@dataclass
class TableEncoder:
    """The learned encoding of one feature table (users or items).

    Attributes:
        id_column: ``customer_id`` or ``article_id``.
        use_ids: ``False`` = every id becomes 0 (the tower works from features only).
        id_vocab: id -> number ``1 .. n`` (empty when ``use_ids`` is off).
        categories: column -> list of known values; value at position ``p`` is ``p + 1``.
        dense: the ordinary-number columns, in order, with their rule.
        mean / std: per dense column (only used for "count" and "price" columns).
    """

    id_column: str
    use_ids: bool
    id_vocab: dict[str, int] = field(default_factory=dict, repr=False)
    categories: dict[str, list[str]] = field(default_factory=dict)
    dense: list[tuple[str, str]] = field(default_factory=list)
    mean: dict[str, float] = field(default_factory=dict)
    std: dict[str, float] = field(default_factory=dict)

    # ---------------------------------------------------------------- learning

    @classmethod
    def fit(
        cls, table: pl.DataFrame, id_column: str, ids: Iterable[str], use_ids: bool = True
    ) -> TableEncoder:
        """Learn the lists and scales from ``table`` and the ids from ``ids``.

        Args:
            table: one feature snapshot used for training (every row counts for the
                category lists and the scales).
            id_column: name of the id column in ``table``.
            ids: the ids that get their own embedding (for example, every customer in
                the training pairs). Sorted, so the numbering never depends on order.
            use_ids: ``False`` = no id embeddings at all.
        """
        if id_column not in table.columns:
            raise RetrievalError(f"Feature table has no {id_column!r} column")
        encoder = cls(id_column=id_column, use_ids=use_ids)
        if use_ids:
            encoder.id_vocab = {key: n for n, key in enumerate(sorted(set(ids)), start=1)}
        for name, dtype in table.schema.items():
            if name == id_column:
                continue
            kind = _kind(name, dtype)
            column = table[name]
            if kind == "category":
                values = column.cast(pl.String).drop_nulls().unique().sort().to_list()
                encoder.categories[name] = [str(v) for v in values]
                continue
            encoder.dense.append((name, kind))
            if kind in ("count", "price"):
                scaled = _scale(column.cast(pl.Float64), kind).drop_nulls().drop_nans()
                mean = float(scaled.mean() or 0.0) if scaled.len() else 0.0  # type: ignore[arg-type]
                std = float(scaled.std() or 0.0) if scaled.len() > 1 else 0.0  # type: ignore[arg-type]
                encoder.mean[name] = mean
                encoder.std[name] = max(std, MIN_STD)
        return encoder

    # ---------------------------------------------------------------- using

    @property
    def spec(self) -> TowerSpec:
        """The tower sizes this encoder produces (``+1`` = the unknown value 0)."""
        return TowerSpec(
            n_ids=len(self.id_vocab) if self.use_ids else 0,
            categorical_sizes=tuple(len(v) + 1 for v in self.categories.values()),
            n_dense=len(self.dense),
        )

    def encode(self, table: pl.DataFrame) -> TowerInput:
        """One tensor row per table row, in the table's order."""
        missing = [
            c
            for c in [self.id_column, *self.categories, *(n for n, _ in self.dense)]
            if c not in table.columns
        ]
        if missing:
            raise RetrievalError(f"Feature table is missing column(s): {missing}")
        size = table.height
        if self.use_ids and self.id_vocab:
            ids = _lookup(table[self.id_column], self.id_vocab)
        else:
            ids = torch.zeros(size, dtype=torch.long)
        if self.categories:
            categorical = torch.stack(
                [
                    _lookup(
                        table[name].cast(pl.String),
                        {value: n for n, value in enumerate(values, start=1)},
                    )
                    for name, values in self.categories.items()
                ],
                dim=1,
            )
        else:
            categorical = torch.zeros((size, 0), dtype=torch.long)
        columns = []
        for name, kind in self.dense:
            column = table[name].cast(pl.Float64)
            if kind == "flag":
                values = column
            elif kind == "share":
                values = column.fill_null(0.0)
            else:
                values = ((_scale(column, kind) - self.mean[name]) / self.std[name]).fill_null(0.0)
            columns.append(values.fill_nan(0.0).cast(pl.Float32).to_numpy())
        if columns:
            dense = torch.from_numpy(_stack(columns))
        else:
            dense = torch.zeros((size, 0), dtype=torch.float32)
        return TowerInput(ids=ids, categorical=categorical, dense=dense)

    # ---------------------------------------------------------------- saving

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # Saved as a plain list (position p = number p + 1): half the size of a dict.
        data["id_vocab"] = sorted(self.id_vocab, key=self.id_vocab.__getitem__)
        data["dense"] = [list(pair) for pair in self.dense]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TableEncoder:
        return cls(
            id_column=str(data["id_column"]),
            use_ids=bool(data["use_ids"]),
            id_vocab={str(key): n for n, key in enumerate(data["id_vocab"], start=1)},
            categories={str(k): [str(x) for x in v] for k, v in data["categories"].items()},
            dense=[(str(n), str(k)) for n, k in data["dense"]],
            mean={str(k): float(v) for k, v in data["mean"].items()},
            std={str(k): float(v) for k, v in data["std"].items()},
        )


@dataclass
class FeatureEncoder:
    """The encoders for both towers, saved together as one JSON file."""

    users: TableEncoder
    items: TableEncoder

    def save(self, folder: Path) -> Path:
        """Write ``encoder.json`` into ``folder`` and return its path."""
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / ENCODER_FILE
        data = {"users": self.users.to_dict(), "items": self.items.to_dict()}
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> FeatureEncoder:
        """Read an encoder saved by :meth:`save` (``path`` = the file or its folder)."""
        if path.is_dir():
            path = path / ENCODER_FILE
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            users=TableEncoder.from_dict(data["users"]),
            items=TableEncoder.from_dict(data["items"]),
        )


# ------------------------------------------------------------------ helpers


def _scale(column: pl.Series, kind: str) -> pl.Series:
    """``log(1 + x)`` for counts and days, ``log(x)`` for prices (always > 0)."""
    if kind == "count":
        return column.clip(lower_bound=0.0).log1p()
    return column.log()


def _lookup(column: pl.Series, vocab: Mapping[str, int]) -> torch.Tensor:
    """Each value's number in ``vocab``; anything unknown or missing becomes 0."""
    if not vocab:
        return torch.zeros(column.len(), dtype=torch.long)
    keys = pl.DataFrame(
        {"key": list(vocab), "n": list(vocab.values())},
        schema={"key": pl.String, "n": pl.Int64},
    )
    looked_up = (
        pl.DataFrame({"key": column.cast(pl.String)})
        .join(keys, on="key", how="left", maintain_order="left")
        .get_column("n")
        .fill_null(UNKNOWN)
    )
    return torch.from_numpy(looked_up.to_numpy().copy()).long()


def _stack(columns: Sequence[Any]) -> Any:
    return np.ascontiguousarray(np.stack(columns, axis=1), dtype=np.float32)


def describe(encoder: TableEncoder) -> dict[str, Any]:
    """Small summary for MLflow params (sizes only, never the ids themselves)."""
    return {
        "n_ids": len(encoder.id_vocab),
        "categories": {name: len(values) for name, values in encoder.categories.items()},
        "n_dense": len(encoder.dense),
    }


__all__ = ["ENCODER_FILE", "ITEM_ID", "USER_ID", "FeatureEncoder", "TableEncoder", "describe"]
