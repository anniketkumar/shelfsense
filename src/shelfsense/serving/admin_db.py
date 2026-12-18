"""The SQL behind the admin console: click-through rate by policy, exploration share,
catalogue coverage, and the experiments table.

Every number is computed by MySQL from the rows the API itself wrote (``log_writer.py``):
one ``impressions`` row per product shown, one ``events`` row per click or add-to-cart.

What each number means, for a time window (for example "the last 24 hours"):

=====================  ===================================================================
Number                 How it is counted
=====================  ===================================================================
impressions            products shown in the window (one row of ``impressions`` each)
clicks                 of those, how many got at least one **click** event (same
                       ``request_id`` and ``product_id``). Clicking the same item twice
                       counts once, so CTR can never go above 1. Add-to-cart events are
                       not clicks.
CTR                    clicks / impressions, per policy (``policy_version``, for example
                       ``linucb:v1`` or ``fallback:popular``)
exploration share      of all products shown, the share the bandit picked to explore
                       (``is_exploration``)
coverage               distinct products shown / products in the catalogue
=====================  ===================================================================

The window is "the last N hours, up to now", measured on ``impressions.ts``. A click is
counted for the impression it belongs to, even if it came a little after the window.
"""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol

from pydantic import ValidationError

from shelfsense.serving.schemas import ExperimentArm, ExperimentResults

if TYPE_CHECKING:
    from sqlalchemy import Engine

logger = logging.getLogger(__name__)

# How long before the window a click may be stamped and still be read (see clicks_select).
CLICK_SLACK: Final = dt.timedelta(hours=1)


@dataclass(frozen=True)
class PolicyCounts:
    """What one policy showed in the window, and how much of it was clicked or explored."""

    policy: str
    impressions: int
    clicks: int
    explorations: int


@dataclass(frozen=True)
class WindowCounts:
    """Everything ``GET /v1/admin/kpis`` needs from MySQL for one window."""

    policies: list[PolicyCounts]
    products_shown: int  # distinct products shown, across every policy
    catalogue_size: int  # rows in ``products``

    @property
    def impressions(self) -> int:
        return sum(p.impressions for p in self.policies)

    @property
    def exploration_share(self) -> float:
        """Share of shown products that were exploration picks (0 with no traffic)."""
        shown = self.impressions
        return sum(p.explorations for p in self.policies) / shown if shown else 0.0

    @property
    def coverage(self) -> float:
        """Share of the catalogue shown at least once (0 with an empty catalogue)."""
        if not self.catalogue_size:
            return 0.0
        return min(1.0, self.products_shown / self.catalogue_size)


class AdminQueries(Protocol):
    """The admin console's questions. :class:`AdminDB` answers them from MySQL; tests
    pass a stand-in. Every method blocks (the routes run them in a worker thread) and
    raises if the database can't be asked."""

    def window_counts(self, since: dt.datetime, until: dt.datetime) -> WindowCounts: ...

    def experiments(self) -> list[ExperimentArm]: ...


def _naive_utc(value: dt.datetime) -> dt.datetime:
    """MySQL stores UTC times without a time zone, so compare with the same kind."""
    return value.astimezone(dt.UTC).replace(tzinfo=None) if value.tzinfo else value


def _in_window(since: dt.datetime, until: dt.datetime) -> tuple[Any, Any]:
    from shelfsense.db.models import Impression

    return Impression.ts >= _naive_utc(since), Impression.ts < _naive_utc(until)


def _utc(value: dt.datetime) -> dt.datetime:
    return value.replace(tzinfo=dt.UTC) if value.tzinfo is None else value


class AdminDB:
    """The admin questions, answered by MySQL with four aggregate queries.

    How MySQL finds the rows (``tests/db/test_admin_mysql.py`` checks it with
    ``EXPLAIN``):

    * The window's impressions are read from ``ix_impressions_ts_covering`` (``ts``,
      ``policy_version``, ``is_exploration``, ``product_id``, ``request_id``; migration
      0003). It holds every column these queries need, so MySQL reads only the
      window's part of that index and never the table itself (a "covering" index).
      Without it, MySQL read all 3 million made-up impressions even for one hour.
    * The clicks are read from ``ix_events_type_ts``, and each one's impression is
      looked up by ``request_id`` (``uq_impressions_request_id_rank``).

    Even so, the work grows with the traffic in the window: on 3 million made-up
    impressions (30 days at about 1 list per second), "30d" took about 7 s. That is
    why the route keeps the answer and refreshes it in the background (``admin.py``).
    """

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    @staticmethod
    def per_policy_select(since: dt.datetime, until: dt.datetime) -> Any:
        """Impressions and exploration picks per policy. Public for ``EXPLAIN``."""
        from sqlalchemy import Integer, cast, func, select

        from shelfsense.db.models import Impression

        return (
            select(
                Impression.policy_version.label("policy"),
                func.count().label("impressions"),
                func.coalesce(func.sum(cast(Impression.is_exploration, Integer)), 0).label(
                    "explorations"
                ),
            )
            .where(*_in_window(since, until))
            .group_by(Impression.policy_version)
        )

    @staticmethod
    def clicks_select(since: dt.datetime, until: dt.datetime) -> Any:
        """Clicked impressions per policy. Public for ``EXPLAIN``.

        It starts from the click events (a few percent of the impressions) and looks up
        the impression each one belongs to, instead of asking "was it clicked?" for every
        impression. On 3 million made-up impressions that was about 4x faster.
        ``DISTINCT`` makes two clicks on the same item count once.

        Only clicks from :data:`CLICK_SLACK` before the window onwards are read. A click
        always comes after its impression, so this only matters if the storefront's
        clock is behind the API's: a click stamped up to an hour "too early" still counts.
        """
        from sqlalchemy import and_, func, select

        from shelfsense.db.models import Event, EventType, Impression

        clicks = (
            select(Event.request_id, Event.product_id)
            .where(Event.type == EventType.CLICK, Event.ts >= _naive_utc(since - CLICK_SLACK))
            .distinct()
            .subquery("clicks")
        )
        return (
            select(Impression.policy_version.label("policy"), func.count().label("clicks"))
            .join(
                clicks,
                and_(
                    Impression.request_id == clicks.c.request_id,
                    Impression.product_id == clicks.c.product_id,
                ),
            )
            .where(*_in_window(since, until))
            .group_by(Impression.policy_version)
        )

    @staticmethod
    def products_shown_select(since: dt.datetime, until: dt.datetime) -> Any:
        """How many different products were shown. Public for ``EXPLAIN``."""
        from sqlalchemy import distinct, func, select

        from shelfsense.db.models import Impression

        return select(func.count(distinct(Impression.product_id))).where(*_in_window(since, until))

    def window_counts(self, since: dt.datetime, until: dt.datetime) -> WindowCounts:
        from sqlalchemy import func, select

        from shelfsense.db.models import Product

        with self.engine.connect() as connection:
            rows = connection.execute(self.per_policy_select(since, until)).all()
            clicks = {
                r.policy: r.clicks for r in connection.execute(self.clicks_select(since, until))
            }
            shown = connection.execute(self.products_shown_select(since, until)).scalar_one()
            size = connection.execute(select(func.count()).select_from(Product)).scalar_one()
        return WindowCounts(
            policies=[
                PolicyCounts(
                    policy=row.policy,
                    impressions=int(row.impressions),
                    clicks=int(clicks.get(row.policy, 0)),
                    explorations=int(row.explorations),
                )
                for row in sorted(rows, key=lambda r: str(r.policy))
            ],
            products_shown=int(shown),
            catalogue_size=int(size),
        )

    def experiments(self) -> list[ExperimentArm]:
        """Every experiment arm, newest first. A ``results`` value that doesn't have the
        documented shape is logged and sent as ``null``, so one bad row can't break the
        whole admin page."""
        from sqlalchemy import select

        from shelfsense.db.models import Experiment

        query = select(Experiment).order_by(
            Experiment.started_at.desc(), Experiment.name, Experiment.arm, Experiment.id
        )
        with self.engine.connect() as connection:
            rows = connection.execute(query).all()
        return [_arm(row) for row in rows]


def _arm(row: Any) -> ExperimentArm:
    results = None
    if row.results is not None:
        try:
            results = ExperimentResults.model_validate(row.results)
        except ValidationError as error:
            logger.warning(
                "Experiment %s (%s, %s) has results in an unexpected shape; sending null. %s",
                row.id,
                row.name,
                row.arm,
                error,
            )
    return ExperimentArm(
        id=row.id,
        name=row.name,
        arm=row.arm,
        policy_version=row.policy_version,
        started_at=_utc(row.started_at),
        ended_at=_utc(row.ended_at) if row.ended_at is not None else None,
        results=results,
    )
