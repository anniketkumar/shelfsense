"""`POST /v1/events`: storefront clicks and add-to-carts are stored and learnt.

Redis is fakeredis, and the log writer writes to a list in memory (the MySQL side of
the writer is tested in ``tests/db/test_log_mysql.py``). Every test gets its own
``Recommender``, so its own bandit.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from pathlib import Path
from typing import Any

import fakeredis
import numpy as np
import pytest
from fastapi.testclient import TestClient

from shelfsense.serving.app import create_app
from shelfsense.serving.catalogue import Catalogue
from shelfsense.serving.feature_store import StoreData
from shelfsense.serving.live_bandit import LiveBandit
from shelfsense.serving.log_writer import LogBatch, LogWriter
from shelfsense.serving.models import FeedbackSettings, LoadedModels, RecommendSettings
from shelfsense.serving.pipeline import FALLBACK_POLICY, Recommender
from shelfsense.serving.reward_log import RewardLog, read_rewards
from shelfsense.serving.state import ModelStatus, ServingState

from .conftest import API_HEADERS, N_CANDIDATES

CONTEXT = {"ts": "2026-12-11T09:30:00Z", "channel": "web"}
SETTINGS = RecommendSettings(n_candidates=N_CANDIDATES, timeout_ms=5000, redis_timeout_ms=1000)


class Sink:
    """Stands in for MySQL: keeps every batch the log writer writes."""

    def __init__(self) -> None:
        self.batches: list[LogBatch] = []

    def __call__(self, batch: LogBatch) -> None:
        self.batches.append(batch)

    @property
    def events(self) -> list[dict[str, Any]]:
        return [row for batch in self.batches for row in batch.events]


@pytest.fixture
def server() -> fakeredis.FakeServer:
    return fakeredis.FakeServer()


@pytest.fixture
def sink() -> Sink:
    return Sink()


@pytest.fixture
def state(
    server: fakeredis.FakeServer,
    models: LoadedModels,
    store: StoreData,
    catalogue: Catalogue,
    sink: Sink,
    tmp_path: Path,
) -> ServingState:
    return ServingState(
        model_status=ModelStatus.LOADED,
        models=models,
        settings=SETTINGS,
        redis=fakeredis.FakeAsyncRedis(server=server),
        store=store,
        catalogue=catalogue,
        recommender=Recommender(models, store, catalogue, N_CANDIDATES),
        reward_log=RewardLog(tmp_path / "rewards"),
        log_writer=LogWriter(sink),
    )


@pytest.fixture
def client(state: ServingState) -> TestClient:
    # No `with`: the state is used as given. Background tasks (learning the events) still
    # run before each call returns.
    return TestClient(create_app(state), headers=API_HEADERS)


def _recommend(client: TestClient) -> dict[str, Any]:
    response = client.post("/v1/recommend", json={"context": CONTEXT, "k": 5})
    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    return body


def _send(client: TestClient, *events: dict[str, Any]) -> int:
    return client.post("/v1/events", json={"events": list(events)}).status_code


def _event(request_id: str, product_id: str, kind: str = "click", **extra: Any) -> dict[str, Any]:
    return {"request_id": request_id, "product_id": product_id, "type": kind, **extra}


def _bandit(state: ServingState) -> LiveBandit:
    assert state.recommender is not None
    return state.recommender.bandit


def _written(state: ServingState, sink: Sink) -> list[dict[str, Any]]:
    """Flush the log writer (as its background task would) and return the event rows."""
    assert state.log_writer is not None
    asyncio.run(state.log_writer.flush())
    return sink.events


# ------------------------------------------------------------------ learning


def test_a_click_then_an_add_to_cart_is_learnt_like_feedback(
    client: TestClient, state: ServingState
) -> None:
    body = _recommend(client)
    request_id, product = body["request_id"], body["items"][0]["product_id"]
    bandit = _bandit(state)
    b_before = bandit.policy.model.b.copy()

    assert _send(client, _event(request_id, product, "click")) == 202
    b_click = bandit.policy.model.b.copy()
    assert not np.allclose(b_click, b_before)
    assert _send(client, _event(request_id, product, "click")) == 202  # sent twice
    np.testing.assert_allclose(bandit.policy.model.b, b_click)
    assert _send(client, _event(request_id, product, "add_to_cart")) == 202

    assert bandit.rewards == 2
    assert state.event_outcomes == {"learned": 2, "nothing_new": 1}
    assert state.reward_log is not None
    state.reward_log.flush()
    log = read_rewards(state.reward_log.directory)
    feedback = FeedbackSettings()
    assert log["reward"].to_list() == [
        feedback.click_reward,
        feedback.click_reward,
        feedback.add_to_cart_reward,
    ]
    assert log["added"].to_list() == pytest.approx([0.2, 0.0, 0.8])


def test_the_rewards_come_from_the_settings(state: ServingState, client: TestClient) -> None:
    state.feedback = FeedbackSettings(click_reward=0.5, add_to_cart_reward=0.9)
    body = _recommend(client)
    first, second = (item["product_id"] for item in body["items"][:2])
    rid = body["request_id"]
    assert _send(client, _event(rid, first, "click"), _event(rid, second, "add_to_cart")) == 202
    assert state.reward_log is not None
    state.reward_log.flush()
    assert read_rewards(state.reward_log.directory)["reward"].to_list() == [0.5, 0.9]


def test_events_on_a_fallback_list_are_stored_but_not_learnt(
    client: TestClient, state: ServingState, sink: Sink
) -> None:
    recommender, state.recommender = state.recommender, None
    body = _recommend(client)
    assert body["policy"] == FALLBACK_POLICY
    state.recommender = recommender
    b_before = _bandit(state).policy.model.b.copy()

    assert _send(client, _event(body["request_id"], body["items"][0]["product_id"])) == 202

    np.testing.assert_allclose(_bandit(state).policy.model.b, b_before)
    assert state.event_outcomes == {"not_learnable": 1}
    assert len(_written(state, sink)) == 1


def test_unknown_lists_are_stored_and_counted(
    client: TestClient, state: ServingState, sink: Sink
) -> None:
    body = _recommend(client)
    shown = body["items"][0]["product_id"]
    not_shown = next(
        p for p in state.catalogue or {} if p not in {i["product_id"] for i in body["items"]}
    )
    made_up = str(uuid.uuid4())

    assert _send(client, _event(made_up, shown), _event(body["request_id"], not_shown)) == 202

    assert state.event_outcomes == {"unknown_list": 2}
    assert [row["request_id"] for row in _written(state, sink)] == [made_up, body["request_id"]]


def test_redis_down_still_stores_the_events(
    client: TestClient, state: ServingState, server: fakeredis.FakeServer, sink: Sink
) -> None:
    body = _recommend(client)
    rid = body["request_id"]
    server.connected = False
    b_before = _bandit(state).policy.model.b.copy()

    events = [_event(rid, item["product_id"]) for item in body["items"][:3]]
    assert _send(client, *events) == 202

    np.testing.assert_allclose(_bandit(state).policy.model.b, b_before)
    assert state.event_outcomes == {"redis_unavailable": 3}
    assert len(_written(state, sink)) == 3


# ------------------------------------------------------------------ storing


def test_each_event_becomes_one_events_row(
    client: TestClient, state: ServingState, sink: Sink
) -> None:
    body = _recommend(client)
    rid = body["request_id"]
    first, second = (item["product_id"] for item in body["items"][:2])
    before = dt.datetime.now(dt.UTC).replace(tzinfo=None)

    status = _send(
        client,
        # The browser's time, in Singapore time: stored as UTC without a time zone.
        _event(rid, first, "click", ts="2026-12-18T19:30:04.250+08:00"),
        _event(rid, second, "add_to_cart"),  # no time: the server's time is used
    )

    assert status == 202
    rows = _written(state, sink)
    assert rows[0] == {
        "request_id": rid,
        "product_id": first,
        "type": "click",
        "ts": dt.datetime(2026, 12, 18, 11, 30, 4, 250000),
    }
    assert rows[1]["type"] == "add_to_cart" and rows[1]["product_id"] == second
    assert rows[1]["ts"].tzinfo is None and rows[1]["ts"] >= before


def test_the_answer_is_202_with_no_body(client: TestClient) -> None:
    body = _recommend(client)
    response = client.post(
        "/v1/events",
        json={"events": [_event(body["request_id"], body["items"][0]["product_id"])]},
    )
    assert response.status_code == 202
    assert response.content == b""


def test_events_work_without_a_log_writer(client: TestClient, state: ServingState) -> None:
    state.log_writer = None
    body = _recommend(client)
    assert _send(client, _event(body["request_id"], body["items"][0]["product_id"])) == 202
    assert state.event_outcomes == {"learned": 1}


RID = "7d9e2c1b-4a3f-4e8d-9b6a-1c2d3e4f5a6b"


@pytest.mark.parametrize(
    "body",
    [
        {"events": []},  # at least one
        {"events": [_event(RID, "p1")] * 51},  # at most 50
        {"events": [_event(RID, "p1", "purchase")]},  # click or add_to_cart only
        {"events": [_event("not-a-uuid", "p1")]},
        {"events": [_event(RID, "p 1")]},  # product ids are letters, digits, - and _
        {"events": [_event(RID, "p1", ts="2026-12-18T09:30:00")]},  # time without zone
        {"events": [_event(RID, "p1", reward=1.0)]},  # unknown field
        {"event": [_event(RID, "p1")]},
    ],
)
def test_bad_batches_are_422_and_nothing_is_stored(
    client: TestClient, state: ServingState, sink: Sink, body: dict[str, Any]
) -> None:
    assert client.post("/v1/events", json=body).status_code == 422
    assert _written(state, sink) == []
    assert state.event_outcomes == {}
