"""Locust load test for `POST /v1/recommend` (`make load-test` runs it, see
src/shelfsense/perf/loadtest.py).

Each simulated shopper asks for a home page of 12 recommendations **about once per
second**, so ``--users 50`` means about 50 requests per second. The pause between two
requests is random (an exponential wait with a mean of 1 s), so requests arrive at random
moments, like real shoppers (a "Poisson" arrival process). A fixed 1 s pause would make
every shopper fire at the same moment each second: bursts of 50 requests at once, which
no real shop sees and which made the first measurements look 4x too slow. Most
requests are for a known customer, picked at random from a file of customer ids; the rest
are new visitors (no ``customer_id``), who take the popular-list path.

Settings (environment variables, so `make load-test` and Colab can set them):

====================================  ===============================================
``SHELFSENSE_API_KEY``                the key the API expects (X-API-Key header)
``LOADTEST_CUSTOMERS``                text file, one customer id per line (written by
                                      ``shelfsense load-test``); empty = only new visitors
``LOADTEST_NEW_VISITOR_SHARE``        share of requests without a customer_id (0.2)
====================================  ===============================================

Run by hand (API already running on port 8000)::

    uv run --group loadtest locust -f loadtest/locustfile.py --host http://localhost:8000

then open http://localhost:8089, or add ``--headless --users 50 --spawn-rate 50
--run-time 60s`` to run without the web page.
"""

from __future__ import annotations

import datetime as dt
import os
import random
from pathlib import Path

import gevent
from locust import FastHttpUser, task

API_KEY = os.environ.get("SHELFSENSE_API_KEY", "")
NEW_VISITOR_SHARE = float(os.environ.get("LOADTEST_NEW_VISITOR_SHARE", "0.2"))
_customers_file = os.environ.get("LOADTEST_CUSTOMERS", "")
CUSTOMERS = (
    [line.strip() for line in Path(_customers_file).read_text().splitlines() if line.strip()]
    if _customers_file
    else []
)


class Shopper(FastHttpUser):
    """One shopper opening the home page about once a second."""

    def on_start(self) -> None:
        # Shoppers arrive one by one, not all in the same instant.
        gevent.sleep(random.expovariate(1.0))

    def wait_time(self) -> float:
        # Seconds until this shopper's next request: random, 1 s on average.
        return random.expovariate(1.0)

    @task
    def home_page(self) -> None:
        body: dict[str, object] = {
            "k": 12,
            "context": {"ts": dt.datetime.now(dt.UTC).isoformat(), "channel": "web"},
        }
        if CUSTOMERS and random.random() >= NEW_VISITOR_SHARE:
            body["customer_id"] = random.choice(CUSTOMERS)
            name = "/v1/recommend (known customer)"
        else:
            name = "/v1/recommend (new visitor)"
        with self.client.post(
            "/v1/recommend",
            json=body,
            headers={"X-API-Key": API_KEY},
            name=name,
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
            elif response.json()["policy"] == "fallback:popular":
                # Answered in time, but with the popular list: count it separately so the
                # report can say how often the pipeline gave up (timeout, Redis, error).
                response.failure("fallback:popular")
            else:
                response.success()
