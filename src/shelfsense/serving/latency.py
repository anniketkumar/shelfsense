"""How long recent ``POST /v1/recommend`` requests took, for the admin console's p95.

``GET /v1/admin/kpis`` reports ``latency_p95_ms``: the time within which 95% of the
recommend requests in the chosen window were answered. The API is the only place that
knows these times (MySQL only stores what was shown, not how long it took), so each
recommend request adds its time here, in memory.

What that means in practice:

* The numbers start again from nothing when the API restarts. A "30d" window really
  means "the last 30 days, or since the API started, whichever is shorter".
* Only the newest ``max_samples`` times are kept (``admin.latency_samples`` in
  ``configs/serving.yaml``), so memory stays small. At high traffic, a long window
  only covers the newest ``max_samples`` requests.
* With more than one API process, each one only knows its own requests.

Prometheus keeps the proper latency history, which survives restarts
(``shelfsense_http_request_duration_seconds``, see ``metrics.py``). This log stays so the
admin page shows a p95 even when Prometheus is not running.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable


class LatencyLog:
    """The newest ``max_samples`` request times, each with when it was recorded.

    Args:
        max_samples: how many times to keep. Older ones are forgotten first.
        clock: seconds that only ever go forward (tests pass a fake clock).
    """

    def __init__(
        self, max_samples: int = 100_000, clock: Callable[[], float] = time.monotonic
    ) -> None:
        if max_samples < 1:
            raise ValueError("max_samples must be at least 1")
        self._clock = clock
        self._samples: deque[tuple[float, float]] = deque(maxlen=max_samples)
        # add() runs on the event loop and p95() in a worker thread, at the same time.
        self._lock = threading.Lock()

    def add(self, milliseconds: float) -> None:
        """Record one request that took ``milliseconds``."""
        with self._lock:
            self._samples.append((self._clock(), milliseconds))

    def p95(self, within_seconds: float) -> float | None:
        """The 95th percentile of the times recorded in the last ``within_seconds``.

        ``None`` when there were no requests in that time. Uses the "nearest rank"
        rule: sort the times and take the one 95% of the way along (rounding up), so
        the answer is always a time a real request took.
        """
        since = self._clock() - within_seconds
        with self._lock:
            times = sorted(ms for at, ms in self._samples if at >= since)
        if not times:
            return None
        return times[math.ceil(0.95 * len(times)) - 1]

    def __len__(self) -> int:
        return len(self._samples)
