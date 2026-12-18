"""The impression log: one row for every slate the bandit serves, with its propensities.

Why log propensities?
---------------------
Off-policy evaluation (OPE, #30) answers "how many clicks *would* a new policy have got,
using only the traffic the old policy served?". It does that by re-weighting every logged
click by ``1 / propensity``: an item the old policy showed only 5 % of the time stands in
for the 95 % of times it was not shown. That only works if, at serving time, we wrote down
**how likely** the policy was to show each item. Afterwards it cannot be worked out again,
because the policy has since learnt from more feedback and would give different numbers.

What one row holds
------------------
One row = one served slate (one ``/v1/recommend`` call). The list columns all describe
the same slate, slot 1 first:

==================== ======================= ==============================================
column               type                    meaning
==================== ======================= ==============================================
request_id           string (UUID)           id of the request; events join on it later
ts                   datetime (UTC)          when the slate was served
policy               string                  policy name, e.g. ``linucb``
policy_version       string                  which trained version served it
customer_id          string or null          who saw it (null for a new visitor)
session_id           string or null          storefront session
context              list[float]             the request's features given to the policy
candidates           list[string]            every item the policy could choose from
chosen               list[string]            the item put in each slot
chosen_index         list[int]               where each chosen item sits in ``candidates``
propensity           list[float]             chance the policy had of putting that item in
                                             that slot, given the slots before it
explored             list[bool]              True when it was not the best guess left
expected_reward      list[float]             the policy's guessed reward for the item
slot_probabilities   list[list[float]]       for each slot, the chance of *every* candidate
==================== ======================= ==============================================

``chosen_index`` repeats what ``chosen`` says, but it lets the checks below look up
``slot_probabilities[slot][chosen_index]`` directly instead of searching the list.

Rewards are **not** in this log: clicks arrive later as separate events and are joined
back on ``request_id`` and item id (design §3.3). This module writes Parquet files for
offline replays (``make bandit-replay``). The live API writes its lists to the MySQL
``impressions`` table instead (``serving/log_writer.py``), one row per slot like
:func:`to_slot_rows`, and ``make export-logs`` copies them back to Parquet.

The data contract
-----------------
:data:`IMPRESSIONS_SCHEMA` (pandera) checks every row before it is written and again
when it is read. Besides column types it checks that the slate is self-consistent:

* every list has one entry per slot, and every slot's probabilities have one entry per
  candidate;
* **each slot's probabilities add up to 1** (within :data:`SUM_TOLERANCE`), and every
  probability is between 0 and 1;
* the logged propensity is exactly that slot's probability of the chosen item, and is
  above 0 (an item the policy could never pick cannot have been picked);
* the chosen items are distinct candidates, and an item placed in an earlier slot has
  probability 0 in later slots.

Use it like this::

    with ImpressionLog("data/logs/impressions") as log:
        slate = policy.select(context, candidates)
        log.record(slate, candidates, context, policy=policy.name, policy_version="v1")

    df = read_impressions("data/logs/impressions")   # validated on the way in
    slots = to_slot_rows(df)                        # one row per slot, like MySQL
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import logging
import re
import uuid
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Final, Self

import numpy as np
import pandera.polars as pa
import polars as pl
from pandera.api.polars.types import PolarsData
from pandera.errors import SchemaError, SchemaErrors

from shelfsense.bandit import BanditError
from shelfsense.bandit.policies import Candidates, FloatArray, Slate
from shelfsense.data.schemas import DataValidationError, Problem, problems_from

logger = logging.getLogger(__name__)

DEFAULT_LOG_DIR: Final = Path("data/logs/impressions")

#: How far a slot's probabilities may be from adding up to exactly 1 (rounding only).
SUM_TOLERANCE: Final = 1e-6

#: Rows kept in memory before :class:`ImpressionLog` writes them to a new Parquet file.
DEFAULT_FLUSH_EVERY: Final = 10_000

UUID_PATTERN: Final = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
POLICY_PATTERN: Final = r"^[a-z0-9_]+$"

TABLE: Final = "impressions"
PART_GLOB: Final = "part-*.parquet"
_PART_NAME = re.compile(r"^part-(\d+)\.parquet$")

#: Column names and types, in file order.
COLUMNS: Final[dict[str, pl.DataType]] = {
    "request_id": pl.String(),
    "ts": pl.Datetime("us", "UTC"),
    "policy": pl.String(),
    "policy_version": pl.String(),
    "customer_id": pl.String(),
    "session_id": pl.String(),
    "context": pl.List(pl.Float64),
    "candidates": pl.List(pl.String),
    "chosen": pl.List(pl.String),
    "chosen_index": pl.List(pl.Int32),
    "propensity": pl.List(pl.Float64),
    "explored": pl.List(pl.Boolean),
    "expected_reward": pl.List(pl.Float64),
    "slot_probabilities": pl.List(pl.List(pl.Float64)),
}

#: The list columns that hold one entry per slot.
PER_SLOT: Final = (
    "chosen",
    "chosen_index",
    "propensity",
    "explored",
    "expected_reward",
    "slot_probabilities",
)


# ------------------------------------------------------------------ row checks
#
# Each check gets the whole table and returns one True/False per slate (True = good).
# The slot-level checks unpack each slate into one row per slot ("explode"), check every
# slot, then fold the answers back into one per slate with ``all()``.


def _row_check(name: str, error: str, row_ok: pl.Expr) -> pa.Check:
    """A named pandera check from an expression that is True for every good row."""

    def check(data: PolarsData) -> pl.LazyFrame:
        return data.lazyframe.select(row_ok.fill_null(False).alias("ok"))

    return pa.Check(check, name=name, error=f"{name}: {error}")


_n_slots = pl.col("chosen").list.len()
_lengths_ok = pl.all_horizontal(*[pl.col(c).list.len() == _n_slots for c in PER_SLOT[1:]])


def _all_finite(column: str) -> pl.Expr:
    return pl.col(column).list.eval(pl.element().is_finite().all()).list.first()


ROW_CHECKS: Final = (
    _row_check(
        "one_entry_per_slot",
        "every per-slot list must have one entry per slot, and a slate at least one slot",
        (_n_slots >= 1) & _lengths_ok,
    ),
    _row_check(
        "slots_fit_candidates",
        "a slate cannot have more slots than candidates",
        _n_slots <= pl.col("candidates").list.len(),
    ),
    _row_check(
        "unique_items",
        "candidates and chosen items must not repeat",
        (pl.col("candidates").list.n_unique() == pl.col("candidates").list.len())
        & (pl.col("chosen").list.n_unique() == _n_slots),
    ),
    _row_check(
        "finite_numbers",
        "context and expected_reward must be finite numbers",
        _all_finite("context") & _all_finite("expected_reward"),
    ),
)


def _slot_check(name: str, error: str, slot_ok: pl.Expr) -> pa.Check:
    def check(data: PolarsData) -> pl.LazyFrame:
        frame = data.lazyframe
        # Rows whose lists have different lengths cannot be exploded. They already fail
        # one_entry_per_slot, so here they are skipped (counted as fine).
        good = frame.with_row_index("_row").filter(_lengths_ok)
        per_row = (
            good.with_columns(_all_chosen=pl.col("chosen_index"))
            .explode(list(PER_SLOT))
            .with_columns(_slot=pl.int_range(pl.len()).over("_row"))
            .group_by("_row")
            .agg(slot_ok.fill_null(False).all().alias("ok"))
        )
        return (
            frame.with_row_index("_row")
            .select("_row")
            .join(per_row, on="_row", how="left")
            .sort("_row")
            .select(pl.col("ok").fill_null(True))
        )

    return pa.Check(check, name=name, error=f"{name}: {error}")


_probs = pl.col("slot_probabilities")

SLOT_CHECKS: Final = (
    _slot_check(
        "one_probability_per_candidate",
        "each slot needs one probability per candidate",
        _probs.list.len() == pl.col("candidates").list.len(),
    ),
    _slot_check(
        "probabilities_sum_to_1",
        f"each slot's probabilities must add up to 1 (± {SUM_TOLERANCE})",
        (_probs.list.sum() - 1.0).abs() <= SUM_TOLERANCE,
    ),
    _slot_check(
        "probabilities_in_0_1",
        "every probability must be between 0 and 1",
        (_probs.list.min() >= 0.0) & (_probs.list.max() <= 1.0 + SUM_TOLERANCE),
    ),
    _slot_check(
        "chosen_matches_index",
        "chosen must be candidates[chosen_index]",
        (pl.col("chosen_index") >= 0)
        & (pl.col("chosen_index") < pl.col("candidates").list.len())
        & (
            pl.col("candidates").list.get(pl.col("chosen_index"), null_on_oob=True)
            == pl.col("chosen")
        ),
    ),
    _slot_check(
        "propensity_matches_slot",
        "propensity must be above 0 and equal the slot's probability of the chosen item",
        (pl.col("propensity") > 0.0)
        & (
            (_probs.list.get(pl.col("chosen_index"), null_on_oob=True) - pl.col("propensity")).abs()
            <= SUM_TOLERANCE
        ),
    ),
    _slot_check(
        "placed_items_get_0_later",
        "an item placed in an earlier slot must have probability 0 in later slots",
        _probs.list.gather(pl.col("_all_chosen").list.head(pl.col("_slot")), null_on_oob=True)
        .list.sum()
        .fill_null(0.0)
        == 0.0,
    ),
)

IMPRESSIONS_SCHEMA: Final = pa.DataFrameSchema(
    name=TABLE,
    columns={
        "request_id": pa.Column(pl.String, pa.Check.str_matches(UUID_PATTERN), unique=True),
        "ts": pa.Column(pl.Datetime("us", "UTC")),
        "policy": pa.Column(pl.String, pa.Check.str_matches(POLICY_PATTERN)),
        "policy_version": pa.Column(pl.String, pa.Check.str_length(min_value=1)),
        "customer_id": pa.Column(pl.String, nullable=True),
        "session_id": pa.Column(pl.String, nullable=True),
        "context": pa.Column(pl.List(pl.Float64)),
        "candidates": pa.Column(pl.List(pl.String)),
        "chosen": pa.Column(pl.List(pl.String)),
        "chosen_index": pa.Column(pl.List(pl.Int32)),
        "propensity": pa.Column(pl.List(pl.Float64)),
        "explored": pa.Column(pl.List(pl.Boolean)),
        "expected_reward": pa.Column(pl.List(pl.Float64)),
        "slot_probabilities": pa.Column(pl.List(pl.List(pl.Float64))),
    },
    checks=[*ROW_CHECKS, *SLOT_CHECKS],
    strict=True,
    ordered=True,
)


def check_impressions(df: pl.DataFrame) -> None:
    """Check a table of slates against :data:`IMPRESSIONS_SCHEMA`; raise on any problem.

    Raises:
        DataValidationError: listing every failed check, with example rows.
    """
    try:
        IMPRESSIONS_SCHEMA.validate(df, lazy=True)
    except (SchemaErrors, SchemaError) as error:
        raise DataValidationError([_short(p) for p in problems_from(TABLE, error)]) from error


def _short(problem: Problem) -> Problem:
    """Whole-slate checks show the whole row as an example; show only its request_id."""
    if problem.column != TABLE:
        return problem
    ids = []
    for example in problem.examples:
        try:
            ids.append(str(json.loads(example)["request_id"]))
        except (ValueError, KeyError, TypeError):
            ids.append(example[:80])
    return dataclasses.replace(problem, column="-", examples=tuple(f"request_id {i}" for i in ids))


# ------------------------------------------------------------------ building rows


def make_row(
    slate: Slate,
    candidates: Candidates,
    context: FloatArray | Sequence[float],
    *,
    policy: str,
    policy_version: str,
    request_id: str | None = None,
    ts: dt.datetime | None = None,
    customer_id: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Turn one served slate into one log row (a plain dict of :data:`COLUMNS`).

    Args:
        slate: what :meth:`BanditPolicy.select` returned.
        candidates: the candidates that were passed to ``select``.
        context: the context that was passed to ``select``.
        policy: the policy's name, e.g. ``policy.name``.
        policy_version: which trained version of the policy served it.
        request_id: the request's UUID; a new random one if not given.
        ts: when it was served; now (UTC) if not given. Must carry a time zone.
        customer_id: who saw it, or None for a new visitor.
        session_id: the storefront session, if any.
    """
    if len(slate.indices) and max(slate.indices) >= len(candidates):
        raise BanditError("The slate points at items that are not in these candidates")
    if slate.slot_probabilities.shape != (len(slate), len(candidates)):
        raise BanditError(
            f"slot_probabilities has shape {slate.slot_probabilities.shape}, expected "
            f"{(len(slate), len(candidates))}: were these the candidates passed to select()?"
        )
    when = ts if ts is not None else dt.datetime.now(dt.UTC)
    if when.tzinfo is None:
        raise BanditError("ts needs a time zone (use UTC), otherwise times are ambiguous")
    return {
        "request_id": request_id if request_id is not None else str(uuid.uuid4()),
        "ts": when.astimezone(dt.UTC),
        "policy": policy,
        "policy_version": policy_version,
        "customer_id": customer_id,
        "session_id": session_id,
        "context": [float(v) for v in np.asarray(context, dtype=np.float64).ravel()],
        "candidates": list(candidates.item_ids),
        "chosen": list(slate.items),
        "chosen_index": [int(i) for i in slate.indices],
        "propensity": [float(p) for p in slate.propensities],
        "explored": [bool(e) for e in slate.explored],
        "expected_reward": [float(r) for r in slate.expected_rewards],
        "slot_probabilities": slate.slot_probabilities.astype(np.float64).tolist(),
    }


def to_frame(rows: Sequence[dict[str, Any]]) -> pl.DataFrame:
    """Rows from :func:`make_row` as a table with the log's exact column types."""
    return pl.DataFrame(list(rows), schema=COLUMNS, orient="row")


# ------------------------------------------------------------------ writing


class ImpressionLog:
    """Collects served slates and writes them, checked, to Parquet files in ``directory``.

    Rows are kept in memory and written as a new ``part-NNNNN.parquet`` file every
    ``flush_every`` rows and when the log is closed. Existing parts are never touched,
    so several runs can add to the same directory. Use it as a context manager so the
    last rows are always written::

        with ImpressionLog(path) as log:
            log.record(slate, candidates, context, policy="linucb", policy_version="v1")

    Every file is checked against :data:`IMPRESSIONS_SCHEMA` *before* it is written: a
    bad slate raises :class:`DataValidationError` and nothing from that batch is saved.
    """

    def __init__(
        self, directory: Path | str = DEFAULT_LOG_DIR, flush_every: int = DEFAULT_FLUSH_EVERY
    ) -> None:
        if flush_every < 1:
            raise BanditError(f"flush_every must be at least 1, got {flush_every}")
        self.directory = Path(directory)
        self.flush_every = flush_every
        self.rows_written = 0
        self._pending: list[dict[str, Any]] = []

    def record(
        self,
        slate: Slate,
        candidates: Candidates,
        context: FloatArray | Sequence[float],
        **row_fields: Any,
    ) -> str:
        """Add one served slate (see :func:`make_row` for the fields). Returns its request_id."""
        row = make_row(slate, candidates, context, **row_fields)
        self._pending.append(row)
        if len(self._pending) >= self.flush_every:
            self.flush()
        return str(row["request_id"])

    def flush(self) -> Path | None:
        """Check and write the rows kept so far as one new part file (None if no rows)."""
        if not self._pending:
            return None
        df = to_frame(self._pending)
        check_impressions(df)
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"part-{_next_part(self.directory):05d}.parquet"
        df.write_parquet(path)
        self.rows_written += df.height
        self._pending = []
        logger.debug("Wrote %d slates to %s", df.height, path)
        return path

    def close(self) -> None:
        """Write any rows still in memory."""
        self.flush()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def _next_part(directory: Path) -> int:
    numbers = [int(m.group(1)) for p in directory.iterdir() if (m := _PART_NAME.match(p.name))]
    return max(numbers, default=-1) + 1


# ------------------------------------------------------------------ reading


def read_impressions(path: Path | str = DEFAULT_LOG_DIR, *, validate: bool = True) -> pl.DataFrame:
    """Read a log directory (all its part files, in order) or one Parquet file.

    Args:
        path: a directory written by :class:`ImpressionLog`, or a single Parquet file.
        validate: check the table against the schema (default). Turn off only for speed
            on a log that was already checked.

    Raises:
        FileNotFoundError: the path does not exist or the directory has no part files.
        DataValidationError: the log breaks its contract.
    """
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob(PART_GLOB))
        if not files:
            raise FileNotFoundError(f"No {PART_GLOB} files in {path}")
    elif path.is_file():
        files = [path]
    else:
        raise FileNotFoundError(f"Impression log not found: {path}")
    df = pl.concat([pl.read_parquet(f) for f in files], how="vertical")
    if validate:
        check_impressions(df)
    return df


def to_slot_rows(df: pl.DataFrame) -> pl.DataFrame:
    """One row per slot instead of per slate: the shape of the MySQL ``impressions`` table.

    Columns: request_id, ts, policy, policy_version, customer_id, session_id, ``rank``
    (slot number, 1 = first), product_id, propensity, is_exploration, expected_reward.
    This is the shape OPE works with: every shown item, with the chance it had.
    """
    return (
        df.select(
            "request_id",
            "ts",
            "policy",
            "policy_version",
            "customer_id",
            "session_id",
            pl.col("chosen").alias("product_id"),
            "propensity",
            pl.col("explored").alias("is_exploration"),
            "expected_reward",
        )
        .explode(["product_id", "propensity", "is_exploration", "expected_reward"])
        .with_columns(rank=pl.int_range(1, pl.len() + 1, dtype=pl.Int32).over("request_id"))
        .select(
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
        )
    )
