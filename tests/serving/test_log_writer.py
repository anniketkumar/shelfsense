"""The log writer: served lists wait in memory and are written to MySQL in batches.

Here the "database" is a Python list (``Sink``), so these tests check the queueing,
batching, retrying and shutdown rules without MySQL. ``tests/db/test_log_mysql.py``
checks the real inserts, and ``test_recommend_stack.py`` the whole API against MySQL.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import statistics
import time
import uuid
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

import fakeredis
import pytest
from fastapi.testclient import TestClient

from shelfsense.serving import feature_store as fs
from shelfsense.serving.app import Services, create_app
from shelfsense.serving.catalogue import Catalogue
from shelfsense.serving.log_writer import (
    LogBatch,
    LogWriter,
    event_row,
    impression_rows,
    policy_version,
    utc_now,
)
from shelfsense.serving.models import (
    LoadedModels,
    LogSettings,
    ModelLoadError,
    RecommendSettings,
    ServingConfig,
    load_serving_config,
)
from shelfsense.serving.pipeline import FALLBACK_POLICY, Recommendation, Recommender, Slot
from shelfsense.serving.state import ModelStatus, ServingState

from .conftest import API_HEADERS

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTEXT = {"ts": "2026-12-11T09:30:00Z", "channel": "web"}
SETTINGS = RecommendSettings(n_candidates=10, timeout_ms=5000, redis_timeout_ms=1000)
TS = dt.datetime(2026, 12, 18, 9, 30)


class Sink:
    """A fake MySQL: keeps every written batch; can be told to fail the next writes."""

    def __init__(self) -> None:
        self.batches: list[LogBatch] = []
        self.fail_next = 0

    def __call__(self, batch: LogBatch) -> None:
        if self.fail_next:
            self.fail_next -= 1
            raise ConnectionError("MySQL is down")
        self.batches.append(batch)

    @property
    def impressions(self) -> list[dict[str, Any]]:
        return [row for batch in self.batches for row in batch.impressions]

    @property
    def events(self) -> list[dict[str, Any]]:
        return [row for batch in self.batches for row in batch.events]


def _run(coroutine: Coroutine[Any, Any, Any]) -> Any:
    return asyncio.run(coroutine)


def _result(n: int = 3, policy: str = "linucb", version: str | None = "4") -> Recommendation:
    slots = tuple(
        Slot(f"p{i}", i, 1.0 / i, 0.5 if i == 1 else 1.0, i == 1) for i in range(1, n + 1)
    )
    versions = {"retriever": "1", "ranker": "2", "bandit_policy": version}
    return Recommendation(policy, versions, slots)


def _rows(request_id: str = "r", n: int = 3) -> list[dict[str, Any]]:
    return impression_rows(request_id, _result(n), customer_id="c1", session_id="s1", ts=TS)


# ------------------------------------------------------------------ the rows


def test_one_impression_row_per_shown_item_in_list_order() -> None:
    rows = impression_rows("req-1", _result(3), customer_id="c1", session_id="s1", ts=TS)
    assert [row["rank"] for row in rows] == [1, 2, 3]
    assert rows[0] == {
        "request_id": "req-1",
        "session_id": "s1",
        "customer_id": "c1",
        "product_id": "p1",
        "rank": 1,
        "score": 1.0,
        "propensity": 0.5,
        "is_exploration": True,
        "policy_version": "linucb:v4",
        "ts": TS,
    }


def test_the_policy_version_names_the_policy_and_its_version() -> None:
    assert policy_version(_result()) == "linucb:v4"
    assert policy_version(_result(version=None)) == "linucb"
    fallback = Recommendation(FALLBACK_POLICY, {"bandit_policy": None}, ())
    assert policy_version(fallback) == FALLBACK_POLICY


def test_event_rows_have_the_events_columns() -> None:
    assert event_row("r", "p1", "click", TS) == {
        "request_id": "r",
        "product_id": "p1",
        "type": "click",
        "ts": TS,
    }


def test_utc_now_has_no_time_zone() -> None:
    now = utc_now()
    assert now.tzinfo is None
    assert abs(now - dt.datetime.now(dt.UTC).replace(tzinfo=None)) < dt.timedelta(seconds=5)


# ------------------------------------------------------------------ queueing and writing


def test_rows_wait_in_memory_until_flushed() -> None:
    sink = Sink()
    writer = LogWriter(sink)
    writer.add_impressions(_rows("a"))
    writer.add_event(event_row("a", "p1", "click", TS))
    assert sink.batches == [] and writer.pending == 4
    assert _run(writer.flush())
    assert len(sink.batches) == 1 and len(sink.impressions) == 3 and len(sink.events) == 1
    assert writer.pending == 0
    assert (writer.written_impressions, writer.written_events) == (3, 1)


def test_the_background_task_writes_every_flush_seconds() -> None:
    sink = Sink()

    async def scenario() -> None:
        writer = LogWriter(sink, LogSettings(flush_seconds=0.05))
        task = asyncio.create_task(writer.run())
        writer.add_impressions(_rows("a"))
        await asyncio.sleep(0.3)
        assert len(sink.impressions) == 3
        writer.add_impressions(_rows("b"))
        await asyncio.sleep(0.3)
        writer.stop()
        await task
        await writer.close()

    _run(scenario())
    assert [row["request_id"] for row in sink.impressions] == ["a"] * 3 + ["b"] * 3
    assert len(sink.batches) == 2


def test_a_full_batch_is_written_without_waiting_for_the_timer() -> None:
    sink = Sink()

    async def scenario() -> None:
        writer = LogWriter(sink, LogSettings(flush_seconds=60, batch_rows=6))
        task = asyncio.create_task(writer.run())
        writer.add_impressions(_rows("a"))
        await asyncio.sleep(0.1)
        assert sink.batches == []  # 3 rows: below batch_rows, wait for the timer
        writer.add_impressions(_rows("b"))
        await asyncio.sleep(0.1)
        assert len(sink.impressions) == 6  # 6 rows: written at once
        writer.stop()
        await task

    _run(scenario())


def test_a_failed_write_keeps_the_rows_and_tries_again_in_order() -> None:
    sink = Sink()
    sink.fail_next = 2

    async def scenario() -> LogWriter:
        writer = LogWriter(sink, LogSettings(flush_seconds=0.02, retry_seconds=0.02))
        task = asyncio.create_task(writer.run())
        writer.add_impressions(_rows("a"))
        await asyncio.sleep(0.03)
        writer.add_impressions(_rows("b"))  # arrives while MySQL is down
        await asyncio.sleep(0.3)
        writer.stop()
        await task
        return writer

    writer = _run(scenario())
    assert writer.failed_writes == 2 and writer.dropped_rows == 0
    assert [row["request_id"] for row in sink.impressions] == ["a"] * 3 + ["b"] * 3


def test_too_many_waiting_rows_drops_whole_lists() -> None:
    sink = Sink()
    writer = LogWriter(sink, LogSettings(batch_rows=2, max_pending_rows=7))
    writer.add_impressions(_rows("a"))
    writer.add_impressions(_rows("b"))
    writer.add_impressions(_rows("c"))  # 9 > 7: the whole list is dropped
    writer.add_event(event_row("a", "p1", "click", TS))  # 7: still fits
    writer.add_event(event_row("a", "p2", "click", TS))  # 8: dropped
    assert writer.pending == 7 and writer.dropped_rows == 4
    assert _run(writer.flush())
    assert {row["request_id"] for row in sink.impressions} == {"a", "b"}


def test_close_writes_what_is_left() -> None:
    sink = Sink()
    writer = LogWriter(sink, LogSettings(flush_seconds=60))
    writer.add_impressions(_rows("a"))
    _run(writer.close())
    assert len(sink.impressions) == 3 and writer.pending == 0


def test_close_retries_then_gives_up_after_shutdown_seconds() -> None:
    sink = Sink()
    sink.fail_next = 1_000
    writer = LogWriter(sink, LogSettings(retry_seconds=0.02, shutdown_seconds=0.1))
    writer.add_impressions(_rows("a"))
    start = time.monotonic()
    _run(writer.close())
    assert time.monotonic() - start < 2
    assert writer.failed_writes >= 2 and writer.pending == 3


def test_queueing_a_list_takes_well_under_5_ms() -> None:
    # Acceptance: logging adds < 5 ms p95 to a request. The request's whole share of it
    # is building the rows and appending them; the insert happens later, elsewhere.
    writer = LogWriter(Sink(), LogSettings(max_pending_rows=10_000_000))
    result = _result(50)  # the largest list the API serves
    timings = []
    for _ in range(2000):
        start = time.perf_counter()
        writer.add_impressions(
            impression_rows(str(uuid.uuid4()), result, customer_id="c", session_id=None, ts=TS)
        )
        timings.append((time.perf_counter() - start) * 1000)
    p95 = statistics.quantiles(timings, n=100)[94]
    assert p95 < 5, f"p95 {p95:.3f} ms"


# ------------------------------------------------------------------ settings


def test_log_settings_are_read_from_the_config_file() -> None:
    config = load_serving_config(REPO_ROOT / "configs" / "serving.yaml")
    assert config.logs.flush_seconds > 0
    assert config.logs.max_pending_rows >= config.logs.batch_rows


@pytest.mark.parametrize(
    "bad",
    [
        {"flush_seconds": 0},
        {"retry_seconds": -1},
        {"shutdown_seconds": "soon"},
        {"batch_rows": 0},
        {"max_pending_rows": 1.5},
        {"batch_rows": 10, "max_pending_rows": 5},
    ],
)
def test_bad_log_settings_are_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(ModelLoadError, match="logs\\."):
        LogSettings(**bad)


# ------------------------------------------------------------------ through the API


@pytest.fixture
def state(
    redis_server: fakeredis.FakeServer,
    models: LoadedModels,
    store: fs.StoreData,
    catalogue: Catalogue,
    recommender: Recommender,
) -> ServingState:
    # A Redis of this test's own (a copy), so remembered lists don't leak between tests.
    own = fakeredis.FakeServer()
    source, target = fakeredis.FakeRedis(server=redis_server), fakeredis.FakeRedis(server=own)
    for key in source.scan_iter():
        target.set(key, source.get(key))  # type: ignore[arg-type]
    return ServingState(
        model_status=ModelStatus.LOADED,
        models=models,
        settings=SETTINGS,
        redis=fakeredis.FakeAsyncRedis(server=own),
        store=store,
        catalogue=catalogue,
        recommender=recommender,
    )


def test_every_served_list_is_logged_once_with_its_request_id(state: ServingState) -> None:
    sink = Sink()
    config = ServingConfig(recommend=SETTINGS)
    services = Services(redis=state.redis, write_logs=sink)
    session = str(uuid.uuid4())
    answers = []
    with TestClient(
        create_app(state, config=config, services=services), headers=API_HEADERS
    ) as client:
        for k in (3, 5, 12):
            body = {"k": k, "context": CONTEXT, "session_id": session, "customer_id": "c9"}
            answers.append(client.post("/v1/recommend", json=body).json())
        answers.append(client.post("/v1/recommend", json={"k": 4, "context": CONTEXT}).json())
    # The API has shut down: everything waiting was written.
    rows = sink.impressions
    assert len(rows) == sum(len(answer["items"]) for answer in answers) >= 3 + 5 + 4
    assert len({row["request_id"] for row in rows}) == len(answers)
    for answer in answers:
        logged = [row for row in rows if row["request_id"] == answer["request_id"]]
        assert [
            (r["product_id"], r["rank"], r["score"], r["propensity"], r["is_exploration"])
            for r in logged
        ] == [
            (i["product_id"], i["rank"], i["score"], i["propensity"], i["is_exploration"])
            for i in answer["items"]
        ]
        expected = f"{answer['policy']}:v{answer['model_versions']['bandit_policy']}"
        assert {r["policy_version"] for r in logged} == {expected}
    last = answers[-1]["request_id"]
    with_session = [r for r in rows if r["request_id"] != last]
    assert {(r["session_id"], r["customer_id"]) for r in with_session} == {(session, "c9")}
    without = [r for r in rows if r["request_id"] == last]
    assert {(r["session_id"], r["customer_id"]) for r in without} == {(None, None)}


def test_the_popular_fallback_is_logged_too(state: ServingState) -> None:
    sink = Sink()
    state.recommender = None
    state.model_status = ModelStatus.FAILED
    services = Services(write_logs=sink)
    with TestClient(
        create_app(state, config=ServingConfig(), services=services), headers=API_HEADERS
    ) as client:
        answer = client.post("/v1/recommend", json={"k": 3, "context": CONTEXT}).json()
    assert answer["policy"] == FALLBACK_POLICY
    assert [r["policy_version"] for r in sink.impressions] == [FALLBACK_POLICY] * 3
    assert {r["propensity"] for r in sink.impressions} == {1.0}


def test_mysql_down_does_not_slow_down_or_break_requests(state: ServingState) -> None:
    sink = Sink()
    sink.fail_next = 1_000
    services = Services(redis=state.redis, write_logs=sink)
    # No timed write during the requests; the one at shutdown fails and gives up.
    logs = LogSettings(flush_seconds=60, shutdown_seconds=0.1)
    config = ServingConfig(recommend=SETTINGS, logs=logs)
    with TestClient(
        create_app(state, config=config, services=services), headers=API_HEADERS
    ) as client:
        for _ in range(3):
            response = client.post("/v1/recommend", json={"k": 2, "context": CONTEXT})
            assert response.status_code == 200
        writer = state.log_writer
        assert writer is not None and writer.pending == 6
