"""A shopper's click in a real browser reaches MySQL and teaches the bandit (issue #55).

Everything is real except the models' size: MySQL and Redis (from ``stack``), the API
with the tiny models from ``registry`` (run in this process, so the test can look at
its live bandit), the built Next.js app (``npm run build`` in ``web/``) and Chromium
driven by Playwright (``web/e2e-stack/``). The browser:

1. opens the home page as a demo customer,
2. clicks the first "Recommended for you" item,
3. presses "Add to cart" on its product page.

Then this test checks that MySQL's ``events`` table has that click and add-to-cart,
linked by ``request_id`` to the list the browser was shown (``impressions``), and that
the bandit learnt both rewards, also in the copy it saves to Redis.

It needs the ``stack`` environment variables (see test_recommend_stack.py), Node.js and
a web build with Playwright's Chromium. Without the web build it is skipped;
``SHELFSENSE_REQUIRE_WEB_E2E=1`` (set in CI) turns that skip into a failure.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import redis
import uvicorn
from sqlalchemy import create_engine, select

from shelfsense.db.models import Event, Impression
from shelfsense.serving.app import create_app
from shelfsense.serving.models import FeedbackSettings, RecommendSettings, ServingConfig
from shelfsense.serving.state import ServingState

from .conftest import REPO_ROOT, TEST_API_KEY

pytestmark = pytest.mark.stack

WEB_DIR = REPO_ROOT / "web"
REQUIRE_WEB_ENV = "SHELFSENSE_REQUIRE_WEB_E2E"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port


def _wait(condition: Any, seconds: float = 60) -> None:
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.1)


def _get(url: str) -> Any:
    request = urllib.request.Request(url, headers={"X-API-Key": TEST_API_KEY})
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.load(response)


def _answers(url: str) -> bool:
    try:
        _get(url)
    except (urllib.error.URLError, OSError):
        return False
    return True


@pytest.fixture(scope="module")
def web_build() -> Path:
    """The built web app; skips (or fails in CI) without Node.js or a build."""
    if shutil.which("npx") is None or not (WEB_DIR / ".next/standalone/server.js").exists():
        message = "no Node.js or no web build (run `npm run build` in web/)"
        if os.environ.get(REQUIRE_WEB_ENV):
            pytest.fail(f"{REQUIRE_WEB_ENV} is set, but there is {message}")
        pytest.skip(message)
    return WEB_DIR


@pytest.fixture
def api(
    stack: dict[str, str], registry: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[tuple[str, ServingState]]:
    """The API on a free port, in a thread of this process; yields its URL and state."""
    monkeypatch.setenv("SHELFSENSE_DATABASE_URL", stack["db"])
    monkeypatch.setenv("SHELFSENSE_REDIS_URL", stack["redis"])
    monkeypatch.setenv("MLFLOW_TRACKING_URI", registry)
    monkeypatch.chdir(REPO_ROOT)
    config = ServingConfig(
        recommend=RecommendSettings(n_candidates=10, timeout_ms=5000, redis_timeout_ms=200),
        feedback=FeedbackSettings(reward_log_dir=str(tmp_path / "rewards")),
    )
    state = ServingState()
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(create_app(state, config=config), port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        _wait(lambda: state.recommender is not None or state.load_error is not None)
        assert state.recommender is not None, state.load_error
        yield f"http://127.0.0.1:{port}", state
    finally:
        server.should_exit = True  # runs the API's shutdown: logs written, bandit saved
        thread.join(30)


@pytest.fixture
def web(web_build: Path, api: tuple[str, ServingState]) -> Iterator[str]:
    """The built web app (the standalone server, as in Docker), talking to the API."""
    port = _free_port()
    env = {
        **os.environ,
        "PORT": str(port),
        "HOSTNAME": "127.0.0.1",
        "SHELFSENSE_API_URL": api[0],
        "SHELFSENSE_API_KEY": TEST_API_KEY,
    }
    process = subprocess.Popen(["node", "e2e/start-web.mjs"], cwd=web_build, env=env)
    try:
        url = f"http://127.0.0.1:{port}"
        _wait(lambda: _answers(f"{url}/api/health"), seconds=30)
        yield url
    finally:
        process.terminate()
        process.wait(10)


def test_a_browser_click_reaches_mysql_and_the_bandit(
    stack: dict[str, str], api: tuple[str, ServingState], web: str, tmp_path: Path
) -> None:
    api_url, state = api
    demo = _get(f"{api_url}/v1/customers/demo")["customers"][0]["id"]
    result_file = tmp_path / "clicked.json"

    browser = subprocess.run(
        ["npx", "playwright", "test", "--config", "e2e-stack/playwright.config.ts"],
        cwd=WEB_DIR,
        env={
            **os.environ,
            "STACK_WEB_URL": web,
            "STACK_CUSTOMER_ID": demo,
            "STACK_RESULT_FILE": str(result_file),
        },
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert browser.returncode == 0, browser.stdout + browser.stderr
    clicked = json.loads(result_file.read_text())["productId"]

    # The bandit learnt both: a click (reward 0.2) then the rest of an add-to-cart (0.8).
    _wait(lambda: sum(state.event_outcomes.values()) >= 2, seconds=10)
    assert state.event_outcomes["learned"] == 2, state.event_outcomes
    recommender = state.recommender
    assert recommender is not None and recommender.bandit.rewards == 2

    # Both events are in MySQL, linked to the list the browser was shown.
    engine = create_engine(stack["db"])
    try:

        def stored() -> list[Any]:
            with engine.connect() as connection:
                return list(
                    connection.execute(
                        select(Event.request_id, Event.product_id, Event.type).order_by(Event.id)
                    ).all()
                )

        _wait(lambda: len(stored()) >= 2, seconds=10)
        events = stored()
        assert [(e.product_id, str(e.type)) for e in events] == [
            (clicked, "click"),
            (clicked, "add_to_cart"),
        ]
        request_id = events[0].request_id
        assert events[1].request_id == request_id
        with engine.connect() as connection:
            shown = connection.execute(
                select(Impression.product_id, Impression.customer_id).where(
                    Impression.request_id == request_id
                )
            ).all()
    finally:
        engine.dispose()
    assert clicked in {row[0] for row in shown}
    assert {row[1] for row in shown} == {demo}

    # The bandit's saved copy in Redis has the two rewards too (the API copies it there
    # every few seconds).
    _wait(lambda: not recommender.bandit.dirty, seconds=15)
    client = redis.Redis.from_url(stack["redis"])
    try:
        assert client.hget(recommender.bandit.key, "rewards") == b"2"
    finally:
        client.close()
