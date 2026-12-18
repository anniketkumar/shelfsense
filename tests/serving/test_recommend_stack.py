"""The recommend endpoint against a **real** Redis and a **real** MySQL.

CI starts both with ``docker compose up`` (job ``api-stack``) and sets::

    SHELFSENSE_TEST_REDIS_URL=redis://127.0.0.1:6379/15
    SHELFSENSE_TEST_DATABASE_URL=mysql+pymysql://root:<password>@127.0.0.1:3306

(the MySQL URL without a database name: the test creates its own database and drops it
afterwards; Redis database 15 is emptied first). Without them these tests are skipped;
``SHELFSENSE_REQUIRE_STACK=1`` turns that skip into a failure, so CI can't pass quietly.

The same steps you would run by hand: migrate, ``seed-db``, ``load-redis``, start the
API, ask for recommendations, then make Redis stop answering and check the fallback,
then send feedback and check what the API saved to Redis and the reward log, and
that every served list was written to the MySQL ``impressions`` table. The second test
walks the storefront's path: demo customers, a category page, a product page with its
similar items, a recommendation, then a click and an add-to-cart sent as events.
"""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import redis
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, make_url, select, text
from typer.testing import CliRunner

from shelfsense.cli import app as cli_app
from shelfsense.db.models import Customer, Event, Impression, Product
from shelfsense.serving.app import create_app
from shelfsense.serving.models import FeedbackSettings, RecommendSettings, ServingConfig
from shelfsense.serving.pipeline import FALLBACK_POLICY
from shelfsense.serving.reward_log import read_rewards
from shelfsense.serving.state import ServingState

from .conftest import API_HEADERS

pytestmark = pytest.mark.stack

REPO_ROOT = Path(__file__).resolve().parents[2]
REDIS_ENV = "SHELFSENSE_TEST_REDIS_URL"
MYSQL_ENV = "SHELFSENSE_TEST_DATABASE_URL"
REQUIRE_ENV = "SHELFSENSE_REQUIRE_STACK"
CONTEXT = {"ts": "2026-12-11T09:30:00Z", "channel": "web"}


@pytest.fixture(scope="module")
def urls() -> tuple[str, str]:
    redis_url, mysql_url = os.environ.get(REDIS_ENV), os.environ.get(MYSQL_ENV)
    if not redis_url or not mysql_url:
        if os.environ.get(REQUIRE_ENV):
            pytest.fail(f"{REQUIRE_ENV} is set, but {REDIS_ENV} or {MYSQL_ENV} is not")
        pytest.skip(f"{REDIS_ENV} and {MYSQL_ENV} are not set: no Redis + MySQL to test against")
    return redis_url, mysql_url


@pytest.fixture(scope="module")
def stack(urls: tuple[str, str], registry: str, processed_dir: Path) -> Iterator[dict[str, str]]:
    """A migrated + seeded MySQL database and a loaded Redis; yields their URLs."""
    redis_url, server_url = urls
    name = f"shelfsense_test_{uuid.uuid4().hex[:12]}"
    admin = create_engine(server_url)
    with admin.begin() as connection:
        connection.execute(text(f"CREATE DATABASE `{name}`"))
    db_url = make_url(server_url).set(database=name).render_as_string(hide_password=False)
    client = redis.Redis.from_url(redis_url)
    client.flushdb()
    mp = pytest.MonkeyPatch()
    mp.setenv("SHELFSENSE_DATABASE_URL", db_url)
    mp.setenv("SHELFSENSE_REDIS_URL", redis_url)
    mp.setenv("MLFLOW_TRACKING_URI", registry)
    mp.chdir(REPO_ROOT)
    try:
        alembic = Config(str(REPO_ROOT / "alembic.ini"))
        command.upgrade(alembic, "head")  # make db-migrate
        runner = CliRunner()
        for step in ("seed-db", "load-redis"):  # make seed-db, make load-redis
            result = runner.invoke(cli_app, [step, "--processed-dir", str(processed_dir)])
            assert result.exit_code == 0, (step, result.output)
        yield {"redis": redis_url, "db": db_url}
    finally:
        mp.undo()
        client.flushdb()
        client.close()
        with admin.begin() as connection:
            connection.execute(text(f"DROP DATABASE IF EXISTS `{name}`"))
        admin.dispose()


def _wait(condition: Any, seconds: float = 60) -> None:
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.05)


def test_the_whole_stack_recommends_and_falls_back(
    stack: dict[str, str], registry: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SHELFSENSE_DATABASE_URL", stack["db"])
    monkeypatch.setenv("SHELFSENSE_REDIS_URL", stack["redis"])
    monkeypatch.setenv("MLFLOW_TRACKING_URI", registry)
    monkeypatch.chdir(REPO_ROOT)
    engine = create_engine(stack["db"])
    with engine.connect() as connection:
        demo = connection.execute(select(Customer.id).where(Customer.is_demo)).scalars().first()
        names = {pid: name for pid, name in connection.execute(select(Product.id, Product.name))}
    engine.dispose()
    assert demo is not None

    # The real startup: models from MLflow, features from Redis, cards from MySQL.
    config = ServingConfig(
        recommend=RecommendSettings(n_candidates=10, timeout_ms=5000, redis_timeout_ms=200),
        feedback=FeedbackSettings(reward_log_dir=str(tmp_path / "rewards")),
    )
    state = ServingState()
    with TestClient(create_app(state, config=config), headers=API_HEADERS) as client:
        _wait(lambda: state.recommender is not None or state.load_error is not None)
        assert state.load_error is None
        ready = client.get("/ready").json()
        assert ready["ready"] and ready["checks"] == {"models": True, "redis": True, "mysql": True}

        body = {"customer_id": demo, "k": 5, "context": CONTEXT}
        known = client.post("/v1/recommend", json=body).json()
        assert known["policy"] != FALLBACK_POLICY and len(known["items"]) == 5
        assert known["model_versions"]["ranker"] == "1"
        for item in known["items"]:
            assert item["product"]["name"] == names[item["product_id"]]  # card from MySQL

        visitor = client.post("/v1/recommend", json={"k": 5, "context": CONTEXT}).json()
        assert visitor["policy"] != FALLBACK_POLICY

        # Redis stops answering (CLIENT PAUSE: it holds every command for 2 s).
        admin = redis.Redis.from_url(stack["redis"])
        admin.client_pause(2000, all=True)
        try:
            down = client.post("/v1/recommend", json=body).json()
        finally:
            admin.client_unpause()
            admin.close()
        assert down["policy"] == FALLBACK_POLICY and len(down["items"]) == 5
        assert state.fallbacks["redis_unavailable"] == 1

        # Once Redis is back, the next request is personal again.
        again = client.post("/v1/recommend", json=body).json()
        assert again["policy"] == known["policy"]

        # Feedback on that list is learnt; on a list that was never served it is 404.
        shown = again["items"][0]["product_id"]
        feedback = {"request_id": again["request_id"], "product_id": shown, "reward": 1.0}
        assert client.post("/v1/feedback", json=feedback).status_code == 204
        assert state.recommender is not None and state.recommender.bandit.rewards == 1
        unknown = {**feedback, "request_id": str(uuid.uuid4())}
        assert client.post("/v1/feedback", json=unknown).status_code == 404

    # At shutdown the live bandit was copied to Redis and the reward log written.
    check = redis.Redis.from_url(stack["redis"])
    try:
        assert check.hget(f"bandit:{known['model_versions']['bandit_policy']}", "rewards") == b"1"
        assert 0 < check.ttl(f"imp:{again['request_id']}") <= 24 * 3600
    finally:
        check.close()
    log = read_rewards(tmp_path / "rewards")
    assert log.height == 1 and log["learned"].to_list() == [True]

    # Every served list is in MySQL: one impressions row per item, nothing more or less.
    answers = [known, visitor, down, again]
    engine = create_engine(stack["db"])
    try:
        with engine.connect() as connection:
            logged = connection.execute(
                select(Impression.request_id, func.count()).group_by(Impression.request_id)
            ).all()
            customers = set(connection.execute(select(Impression.customer_id)).scalars())
    finally:
        engine.dispose()
    assert dict(logged) == {a["request_id"]: len(a["items"]) for a in answers}
    assert customers == {demo, None}
    assert state.log_writer is not None and state.log_writer.dropped_rows == 0


def test_the_storefront_path_through_the_whole_stack(
    stack: dict[str, str], registry: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SHELFSENSE_DATABASE_URL", stack["db"])
    monkeypatch.setenv("SHELFSENSE_REDIS_URL", stack["redis"])
    monkeypatch.setenv("MLFLOW_TRACKING_URI", registry)
    monkeypatch.chdir(REPO_ROOT)
    config = ServingConfig(
        recommend=RecommendSettings(n_candidates=10, timeout_ms=5000, redis_timeout_ms=200),
        feedback=FeedbackSettings(reward_log_dir=str(tmp_path / "rewards")),
    )
    state = ServingState()
    with TestClient(create_app(state, config=config), headers=API_HEADERS) as client:
        _wait(lambda: state.recommender is not None or state.load_error is not None)

        demo = client.get("/v1/customers/demo").json()["customers"]
        assert demo and all(c["display_name"] for c in demo)

        everything = client.get("/v1/products", params={"page_size": 5}).json()
        category = everything["items"][0]["category"]
        page = client.get("/v1/products", params={"category": category}).json()
        assert 0 < page["total"] <= everything["total"]
        assert {p["category"] for p in page["items"]} == {category}

        product = page["items"][0]
        assert client.get(f"/v1/products/{product['id']}").json() == product
        similar = client.get(f"/v1/products/{product['id']}/similar", params={"k": 3}).json()
        assert similar["product_id"] == product["id"]
        assert product["id"] not in [s["product"]["id"] for s in similar["items"]]

        body = {"customer_id": demo[0]["id"], "k": 5, "context": CONTEXT}
        served = client.post("/v1/recommend", json=body).json()
        rid, shown = served["request_id"], served["items"][0]["product_id"]
        events = [
            {"request_id": rid, "product_id": shown, "type": "click"},
            {"request_id": rid, "product_id": shown, "type": "add_to_cart"},
        ]
        assert client.post("/v1/events", json={"events": events}).status_code == 202
        assert state.event_outcomes["learned"] == 2

    # The log writer wrote both events at shutdown (or before).
    engine = create_engine(stack["db"])
    try:
        with engine.connect() as connection:
            rows = connection.execute(
                select(Event.product_id, Event.type)
                .where(Event.request_id == rid)
                .order_by(Event.id)
            ).all()
    finally:
        engine.dispose()
    assert [(r.product_id, str(r.type)) for r in rows] == [(shown, "click"), (shown, "add_to_cart")]
