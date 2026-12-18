"""`POST /v1/feedback` and the live bandit behind it.

Redis is fakeredis (an in-memory Redis written in Python). Every test gets its own
``Recommender`` (so its own copy of the bandit): feedback changes the bandit, and other
tests must not see that.
"""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

import fakeredis
import numpy as np
import pytest
from fastapi.testclient import TestClient

from shelfsense.bandit.policies import Candidates, make_policy, outer_dim
from shelfsense.serving.app import create_app, restore_bandit, save_once
from shelfsense.serving.catalogue import Catalogue
from shelfsense.serving.feature_store import StoreData
from shelfsense.serving.live_bandit import (
    REWARD_PREFIX,
    LiveBandit,
    ShownItem,
    bandit_key,
    impression_key,
)
from shelfsense.serving.models import (
    FeedbackSettings,
    LoadedModels,
    ModelLoadError,
    RecommendSettings,
    load_serving_config,
)
from shelfsense.serving.pipeline import FALLBACK_POLICY, Recommender
from shelfsense.serving.reward_log import RewardLog, read_rewards
from shelfsense.serving.state import ModelStatus, ServingState

from .conftest import API_HEADERS, N_CANDIDATES

CONTEXT = {"ts": "2026-12-11T09:30:00Z", "channel": "web"}
SETTINGS = RecommendSettings(n_candidates=N_CANDIDATES, timeout_ms=5000, redis_timeout_ms=1000)


@pytest.fixture
def server() -> fakeredis.FakeServer:
    """An empty Redis of this test's own (new visitors need no customer features)."""
    return fakeredis.FakeServer()


@pytest.fixture
def state(
    server: fakeredis.FakeServer,
    models: LoadedModels,
    store: StoreData,
    catalogue: Catalogue,
    tmp_path: Path,
) -> ServingState:
    """A started API with a fresh recommender (its own bandit) and a reward log."""
    return ServingState(
        model_status=ModelStatus.LOADED,
        models=models,
        settings=SETTINGS,
        redis=fakeredis.FakeAsyncRedis(server=server),
        store=store,
        catalogue=catalogue,
        recommender=Recommender(models, store, catalogue, N_CANDIDATES),
        reward_log=RewardLog(tmp_path / "rewards"),
    )


@pytest.fixture
def client(state: ServingState) -> TestClient:
    # No `with`: the startup code doesn't run, so the state is used exactly as given.
    # Background tasks (remembering the list) still run before each call returns.
    return TestClient(create_app(state), headers=API_HEADERS)


def _recommend(client: TestClient, k: int = 5) -> dict[str, Any]:
    response = client.post("/v1/recommend", json={"context": CONTEXT, "k": k})
    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    return body


def _feedback(client: TestClient, request_id: str, product_id: str, reward: float) -> int:
    body = {"request_id": request_id, "product_id": product_id, "reward": reward}
    return client.post("/v1/feedback", json=body).status_code


def _bandit(state: ServingState) -> LiveBandit:
    assert state.recommender is not None
    return state.recommender.bandit


# ------------------------------------------------------------------ the acceptance test


def _bandit_picks(
    client: TestClient, state: ServingState, rounds: int, click: str | None
) -> list[list[str]]:
    """Serve ``rounds`` lists to a new visitor; ``click`` (if given) is clicked every time
    it is shown. Returns the items the bandit put in its slots, per list."""
    slate_size = _bandit(state).policy.slate_size
    picks = []
    for _ in range(rounds):
        body = _recommend(client)
        shown = [i["product_id"] for i in body["items"]]
        picks.append(shown[:slate_size])
        if click is not None and click in shown:
            assert _feedback(client, body["request_id"], click, 1.0) == 204
    return picks


def test_repeated_positive_feedback_raises_the_items_selection_probability(
    models: LoadedModels, store: StoreData, catalogue: Catalogue
) -> None:
    """The same 20 lists twice, from the same starting bandit: once with no feedback, once
    with a click on one item every time it is shown.

    The item is the last one of the list that the bandit could have chosen (the one it
    likes least). Clicked, its reward guess rises above every other item's and the
    bandit puts it in slot 1 of each of the last 10 lists. Not clicked, the bandit never
    picks it in those lists. A list with no feedback counts as reward 0, so the bandit's
    picks also move without any clicks: that is why the test compares the two runs.
    """
    runs = {}
    target = ""
    for name in ("no feedback", "clicked"):
        own = ServingState(
            model_status=ModelStatus.LOADED,
            models=models,
            settings=SETTINGS,
            redis=fakeredis.FakeAsyncRedis(server=fakeredis.FakeServer()),
            store=store,
            catalogue=catalogue,
            recommender=Recommender(models, store, catalogue, N_CANDIDATES),
        )
        assert own.recommender is not None
        slate_size = _bandit(own).policy.slate_size
        listed = own.recommender.recommend(None, 5)
        items = list(listed.learnable)
        target = target or items[-1].product_id
        assert target not in [s.product_id for s in listed.slots[:slate_size]]
        index = [i.product_id for i in items].index(target)
        before = _bandit(own).guess(items)[index]
        picks = _bandit_picks(
            TestClient(create_app(own), headers=API_HEADERS),
            own,
            20,
            target if name == "clicked" else None,
        )
        guesses = _bandit(own).guess(items)
        runs[name] = (picks, guesses[index] - before, int(np.argmax(guesses)) == index)

    clicked_picks, clicked_change, clicked_best = runs["clicked"]
    plain_picks, plain_change, plain_best = runs["no feedback"]
    assert clicked_change > 0 > plain_change  # clicks raise the guess, silence lowers it
    assert clicked_best and not plain_best
    assert all(p[0] == target for p in clicked_picks[-10:])  # slot 1, every time
    assert not any(target in p for p in plain_picks[-10:])  # never picked


# ------------------------------------------------------------------ the route


def test_feedback_is_learnt_once_and_logged(
    client: TestClient, state: ServingState, server: fakeredis.FakeServer
) -> None:
    body = _recommend(client)
    request_id, product = body["request_id"], body["items"][0]["product_id"]
    bandit = _bandit(state)
    b_before = bandit.policy.model.b.copy()

    assert _feedback(client, request_id, product, 0.2) == 204  # a click
    b_click = bandit.policy.model.b.copy()
    assert not np.allclose(b_click, b_before)
    assert _feedback(client, request_id, product, 0.2) == 204  # the same click again
    np.testing.assert_allclose(bandit.policy.model.b, b_click)
    assert _feedback(client, request_id, product, 1.0) == 204  # then an add-to-cart
    assert bandit.rewards == 2

    redis = fakeredis.FakeRedis(server=server)
    key = impression_key(request_id)
    assert float(redis.hget(key, REWARD_PREFIX + product)) == 1.0  # type: ignore[arg-type]
    assert 0 < redis.ttl(key) <= 24 * 3600

    assert state.reward_log is not None
    state.reward_log.flush()
    log = read_rewards(state.reward_log.directory)
    assert log["reward"].to_list() == [0.2, 0.2, 1.0]
    assert log["added"].to_list() == pytest.approx([0.2, 0.0, 0.8])
    assert log["learned"].to_list() == [True, False, True]
    assert set(log["policy"]) == {state.recommender.policy_name}  # type: ignore[union-attr]
    assert set(log["policy_version"]) == {"1"}
    assert set(log["request_id"]) == {request_id}


def test_a_zero_reward_is_logged_but_changes_nothing(
    client: TestClient, state: ServingState
) -> None:
    body = _recommend(client)
    b_before = _bandit(state).policy.model.b.copy()
    assert _feedback(client, body["request_id"], body["items"][1]["product_id"], 0.0) == 204
    np.testing.assert_allclose(_bandit(state).policy.model.b, b_before)
    assert state.reward_log is not None and state.reward_log.pending == 1


def test_serving_a_list_teaches_the_bandit_reward_zero(
    client: TestClient, state: ServingState
) -> None:
    n_before = _bandit(state).policy.model.n_updates
    body = _recommend(client, k=5)
    # Every shown item the bandit could have chosen (its top n_candidates) is learnt.
    learnt = _bandit(state).policy.model.n_updates - n_before
    n_choosable = int(state.models.policy_state["n_candidates"])  # type: ignore[union-attr]
    assert learnt == min(5, n_choosable, len(body["items"]))
    assert _bandit(state).dirty


@pytest.mark.parametrize("which", ["unknown list", "product not in the list"])
def test_unknown_impressions_are_404(client: TestClient, which: str) -> None:
    body = _recommend(client, k=3)
    if which == "unknown list":
        request_id, product = str(uuid.uuid4()), body["items"][0]["product_id"]
    else:
        shown = {i["product_id"] for i in body["items"]}
        request_id = body["request_id"]
        product = next(p for p in ("0000000001", "0000000002") if p not in shown)
    response = client.post(
        "/v1/feedback", json={"request_id": request_id, "product_id": product, "reward": 1.0}
    )
    assert response.status_code == 404
    assert response.json() == {"detail": "Impression not found"}


@pytest.mark.parametrize(
    "body",
    [
        {"product_id": "0706016001", "reward": 1.0},  # no request_id
        {"request_id": "not-a-uuid", "product_id": "0706016001", "reward": 1.0},
        {"request_id": str(uuid.uuid4()), "product_id": "0706016001", "reward": 1.5},
        {"request_id": str(uuid.uuid4()), "product_id": "0706016001", "reward": -0.1},
        {"request_id": str(uuid.uuid4()), "product_id": "has space", "reward": 1.0},
        {"request_id": str(uuid.uuid4()), "product_id": "0706016001", "reward": 1, "x": 1},
    ],
)
def test_bad_feedback_is_422(client: TestClient, body: dict[str, Any]) -> None:
    assert client.post("/v1/feedback", json=body).status_code == 422


def test_feedback_on_the_popular_fallback_is_logged_not_learnt(
    client: TestClient, state: ServingState
) -> None:
    recommender, state.recommender = state.recommender, None  # models unavailable
    body = _recommend(client)
    assert body["policy"] == FALLBACK_POLICY
    state.recommender = recommender
    b_before = _bandit(state).policy.model.b.copy()
    assert _feedback(client, body["request_id"], body["items"][0]["product_id"], 1.0) == 204
    np.testing.assert_allclose(_bandit(state).policy.model.b, b_before)
    assert state.reward_log is not None
    state.reward_log.flush()
    row = read_rewards(state.reward_log.directory).row(0, named=True)
    assert row["policy"] == FALLBACK_POLICY and row["policy_version"] is None
    assert row["learned"] is False and row["added"] == 1.0


def test_lists_from_another_policy_version_are_not_learnt(
    client: TestClient, state: ServingState
) -> None:
    body = _recommend(client)
    _bandit(state).version = "2"  # as if the API restarted with a newer policy
    b_before = _bandit(state).policy.model.b.copy()
    assert _feedback(client, body["request_id"], body["items"][0]["product_id"], 1.0) == 204
    np.testing.assert_allclose(_bandit(state).policy.model.b, b_before)


def test_redis_down_is_503_and_nothing_is_learnt(
    client: TestClient, state: ServingState, server: fakeredis.FakeServer
) -> None:
    body = _recommend(client)
    server.connected = False
    b_before = _bandit(state).policy.model.b.copy()
    response = client.post(
        "/v1/feedback",
        json={
            "request_id": body["request_id"],
            "product_id": body["items"][0]["product_id"],
            "reward": 1.0,
        },
    )
    assert response.status_code == 503
    assert "Redis" in response.json()["detail"]
    np.testing.assert_allclose(_bandit(state).policy.model.b, b_before)


def test_a_list_redis_could_not_store_is_counted(
    client: TestClient, state: ServingState, server: fakeredis.FakeServer
) -> None:
    server.connected = False
    body = _recommend(client)  # a new visitor still gets a list without Redis
    assert body["policy"] != FALLBACK_POLICY
    assert state.lost_lists == 1


def test_the_bandit_is_not_shared_with_the_loaded_model(
    client: TestClient, state: ServingState, models: LoadedModels
) -> None:
    a_before = models.policy.model.a.copy()
    body = _recommend(client)
    _feedback(client, body["request_id"], body["items"][0]["product_id"], 1.0)
    np.testing.assert_array_equal(models.policy.model.a, a_before)


# ------------------------------------------------------------------ the Redis copy


def test_the_live_bandit_is_saved_to_redis_and_restored(
    client: TestClient,
    state: ServingState,
    server: fakeredis.FakeServer,
    models: LoadedModels,
    store: StoreData,
    catalogue: Catalogue,
) -> None:
    body = _recommend(client)
    _feedback(client, body["request_id"], body["items"][0]["product_id"], 1.0)
    asyncio.run(save_once(state))
    assert not _bandit(state).dirty
    assert fakeredis.FakeRedis(server=server).exists(bandit_key("1"))
    assert state.reward_log is not None and state.reward_log.rows_written == 1

    # A restarted API: a fresh recommender starts from MLflow, then reads the copy.
    restarted = ServingState(
        redis=fakeredis.FakeAsyncRedis(server=server),
        recommender=Recommender(models, store, catalogue, N_CANDIDATES),
    )
    fresh_b = _bandit(restarted).policy.model.b.copy()
    asyncio.run(restore_bandit(restarted))
    live = _bandit(state).policy.model
    restored = _bandit(restarted).policy.model
    assert not np.allclose(fresh_b, restored.b)
    np.testing.assert_allclose(restored.a, live.a)
    np.testing.assert_allclose(restored.theta, live.theta, atol=1e-10)
    assert restored.n_updates == live.n_updates
    assert _bandit(restarted).rewards == 1


def test_a_saved_bandit_of_another_size_is_ignored() -> None:
    policy = make_policy("linucb", outer_dim(1, 1), alpha=0.1)
    small = LiveBandit(make_policy("linucb", outer_dim(1, 0), alpha=0.1), "1")
    assert not LiveBandit(policy, "1").restore(small.snapshot())
    assert not LiveBandit(policy, "1").restore({})
    assert not LiveBandit(policy, "1").restore({b"dim": b"4", b"a": b"broken"})


def test_several_api_processes_share_what_they_learn() -> None:
    # Three "processes" (three LiveBandits on one Redis), each learning its own items,
    # must end up exactly where one process learning everything would be.
    dim = outer_dim(2, 2)
    policy = make_policy("linucb", dim, alpha=0.1, seed=0)
    rng = np.random.default_rng(0)
    items = [ShownItem(f"p{i}", rng.normal(size=dim), 0.1) for i in range(9)]
    redis = fakeredis.FakeAsyncRedis(server=fakeredis.FakeServer())
    workers = [LiveBandit(policy, "1") for _ in range(3)]
    one = LiveBandit(policy, "1")
    for n, worker in enumerate(workers):
        asyncio.run(worker.load(redis))  # startup
        worker.observe(items[3 * n : 3 * n + 3])
        worker.add_reward(items[3 * n].x, 1.0)
    one.observe(items)
    for i in (0, 3, 6):
        one.add_reward(items[i].x, 1.0)
    for worker in workers:
        asyncio.run(worker.save(redis))
    asyncio.run(workers[0].save(redis))  # the first one also picks up the others' share
    for worker in (workers[0], workers[2]):
        np.testing.assert_allclose(worker.policy.model.a, one.policy.model.a)
        np.testing.assert_allclose(worker.policy.model.b, one.policy.model.b)
        assert worker.policy.model.n_updates == one.policy.model.n_updates
        assert worker.rewards == 3
    # Learnt between two syncs is kept, and only added once.
    workers[1].observe(items[:1])
    asyncio.run(workers[1].save(redis))
    asyncio.run(workers[1].save(redis))
    one.observe(items[:1])
    np.testing.assert_allclose(workers[1].policy.model.a, one.policy.model.a)
    # A restarted process starts from everything learnt so far.
    restarted = LiveBandit(policy, "1")
    assert asyncio.run(restarted.load(redis))
    np.testing.assert_allclose(restarted.policy.model.b, one.policy.model.b)


def test_saving_while_redis_is_down_tries_again_later(
    state: ServingState, server: fakeredis.FakeServer
) -> None:
    item = ShownItem("a", np.ones(_bandit(state).policy.model.dim), 0.1)
    _bandit(state).observe([item])
    server.connected = False
    asyncio.run(save_once(state))  # logged, not raised
    assert _bandit(state).dirty
    server.connected = True
    asyncio.run(save_once(state))
    assert not _bandit(state).dirty


# ------------------------------------------------------------------ the maths, on its own


def test_learning_in_two_steps_equals_learning_the_final_reward() -> None:
    """observe (reward 0) + add_reward = one update with the real reward."""
    rng = np.random.default_rng(0)
    dim = outer_dim(2, 2)
    policy = make_policy("linucb", dim, alpha=0.1, seed=0)
    live, direct = LiveBandit(policy, "1"), make_policy("linucb", dim, alpha=0.1, seed=0)
    items = [ShownItem(f"a{i}", rng.standard_normal(dim), 0.05) for i in range(4)]
    rewards = [0.0, 1.0, 0.2, 0.0]
    live.observe(items)
    for item, reward in zip(items, rewards, strict=True):
        if reward:
            live.add_reward(item.x, reward)
        direct.model.update(item.x, reward - item.prior)
    np.testing.assert_allclose(live.policy.model.theta, direct.model.theta, atol=1e-12)
    np.testing.assert_array_equal(policy.model.b, np.zeros(dim))  # the original is untouched


def test_positive_feedback_raises_the_thompson_sampling_selection_probability() -> None:
    """With Linear TS the chance of being picked is a real probability between 0 and 1:
    it rises step by step as an item keeps getting clicked.

    Five items, each with a feature of its own (one-hot), all shown every round and only
    the target clicked. At the start each has the same chance (about 1 in 5).
    """
    context = np.array([1.0])
    candidates = Candidates(tuple(f"a{i}" for i in range(5)), np.eye(5))
    policy = make_policy(
        "linear_ts", outer_dim(1, 5), v=0.5, slate_size=1, propensity_samples=2000, seed=0
    )
    live = LiveBandit(policy, "1")
    target = 4
    rows = live.policy.features(context, candidates.features)
    shown = [ShownItem(item, row, 0.0) for item, row in zip(candidates.item_ids, rows, strict=True)]

    def chance() -> float:
        with live.lock:
            return float(live.policy.select(context, candidates).slot_probabilities[0, target])

    chances = [chance()]
    for _ in range(3):
        for _ in range(3):
            live.observe(shown)
            live.add_reward(rows[target], 1.0)
        chances.append(chance())
    assert 0.1 < chances[0] < 0.3
    assert chances == sorted(chances) and chances[-1] > 0.9, chances


# ------------------------------------------------------------------ settings


def test_feedback_settings_are_read_from_the_config_file() -> None:
    settings = load_serving_config(Path("configs/serving.yaml")).feedback
    assert settings == FeedbackSettings(
        impression_ttl_hours=24,
        save_seconds=5,
        reward_log_dir="data/logs/rewards",
        flush_rows=1000,
        click_reward=0.2,
        add_to_cart_reward=1.0,
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"impression_ttl_hours": 0},
        {"save_seconds": -1},
        {"flush_rows": 0},
        {"flush_rows": 1.5},
        {"reward_log_dir": ""},
        {"click_reward": 1.5},
        {"add_to_cart_reward": True},
    ],
)
def test_bad_feedback_settings_are_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(ModelLoadError, match="feedback"):
        FeedbackSettings(**bad)
