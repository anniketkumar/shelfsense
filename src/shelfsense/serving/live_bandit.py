"""The bandit that keeps learning while the API runs, and the lists it remembers.

Until now the bandit policy was **frozen**: ``make bandit-replay`` learnt its ``A`` and
``b`` offline and the API only used them. Here it starts learning from the storefront.

How one shown item is learnt
----------------------------
The linear model behind every policy (``bandit/policies.py``) learns from pairs
``(x, reward)``: ``A += x xᵀ`` and ``b += (reward - prior) · x``. Online, the reward of a
shown item is not known when the list is sent; it arrives later through
``POST /v1/feedback``, or never (the customer ignored it). So it is learnt in two steps:

1. **When the list is served** (:meth:`LiveBandit.observe`): every shown item the bandit
   could have chosen is learnt with reward 0, "no feedback yet". ``A`` grows, so the
   bandit becomes surer about items like it, and its guess drops a little.
2. **When feedback arrives** (:meth:`LiveBandit.add_reward`): only ``b`` changes, by
   ``reward · x``. After both steps the model is exactly as if it had learnt the item
   once with its real reward, so an item with no feedback needs no extra work.

A shown item is learnt at most once: if the same item of the same list gets feedback
twice (a click, then an add-to-cart, or the browser sending a click twice), only the
increase over the best reward so far is added. The route keeps that "best so far" in
Redis next to the remembered list.

Which items are learnt: every shown item that was among the bandit's candidates (the
ranker's top ``n_candidates`` of the policy, 20 in production), not just the slots the
bandit filled itself. Items further down were never the bandit's to choose, so they are
shown but not learnt.

Where it lives
--------------
The live ``A`` and ``b`` are in each API process's memory, and the shared copy is Redis
key ``bandit:{policy_version}``. The API can run as several processes
(``WEB_CONCURRENCY``, #44), each learning from the requests it happens to get. They
stay in step because learning only ever **adds** to ``A`` and ``b``: every
``feedback.save_seconds`` (and at shutdown) a process adds what it learnt since its last
sync to the shared copy, in one Redis transaction, and takes the result (everything all
processes learnt) as its new starting point (:meth:`LiveBandit.save`). So no process
overwrites another's learning, and each sees the others' within a few seconds.

At startup the API continues from the shared copy if there is one for the loaded policy
version, otherwise from the frozen policy in MLflow. A new policy version starts a new
key, so a new policy never inherits the old one's learning.

The remembered lists are Redis hashes ``imp:{request_id}`` (one field per shown product)
that expire after ``feedback.impression_ttl_hours``.
"""

from __future__ import annotations

import copy
import json
import logging
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    import redis.asyncio as aioredis

    from shelfsense.bandit.policies import BanditPolicy

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]

BANDIT_PREFIX: Final = "bandit:"
IMPRESSION_PREFIX: Final = "imp:"
#: Fields of an ``imp:`` hash that are not products.
POLICY_FIELD: Final = "_policy"
VERSION_FIELD: Final = "_version"
#: Prefix of the field holding the best reward so far of one product.
REWARD_PREFIX: Final = "_reward:"


def bandit_key(version: str) -> str:
    """Redis key of the live parameters of bandit policy ``version``."""
    return f"{BANDIT_PREFIX}{version}"


def impression_key(request_id: str) -> str:
    """Redis key of the list served for ``request_id``."""
    return f"{IMPRESSION_PREFIX}{request_id}"


@dataclass(frozen=True)
class ShownItem:
    """One item of a served list that the bandit can learn from.

    Attributes:
        product_id: the article.
        x: the bandit's feature row for it (already through the policy's featurizer).
        prior: the ranker's calibrated probability, the reward guess before the bandit.
    """

    product_id: str
    x: FloatArray
    prior: float


#: Tries of one sync while other processes keep writing the shared copy.
_SYNC_ATTEMPTS: Final = 10


@dataclass(frozen=True)
class _State:
    """What the bandit has learnt: the ridge model's ``A``, ``b``, update count and the
    number of feedback rewards. Learning only adds to all four, so states from
    different processes can be added and subtracted."""

    a: FloatArray
    b: FloatArray
    n_updates: int
    rewards: int

    def plus(self, other: _State) -> _State:
        return _State(
            self.a + other.a,
            self.b + other.b,
            self.n_updates + other.n_updates,
            self.rewards + other.rewards,
        )

    def minus(self, other: _State) -> _State:
        return _State(
            self.a - other.a,
            self.b - other.b,
            self.n_updates - other.n_updates,
            self.rewards - other.rewards,
        )

    def fields(self) -> dict[str, bytes | str]:
        """The Redis hash of the shared copy."""
        return {
            "a": self.a.astype("<f8").tobytes(),
            "b": self.b.astype("<f8").tobytes(),
            "dim": str(len(self.b)),
            "n_updates": str(self.n_updates),
            "rewards": str(self.rewards),
            "saved_at": f"{time.time():.3f}",
        }


class LiveBandit:
    """A private copy of the loaded policy that learns from feedback.

    It is a copy so that the loaded model (and other ``Recommender`` objects, as in the
    tests) never change. Every read and write of the policy goes through :attr:`lock`,
    because requests run in worker threads.

    Args:
        policy: the frozen policy loaded from MLflow.
        version: its registry version (names the Redis key).
    """

    def __init__(self, policy: BanditPolicy, version: str) -> None:
        self.policy = copy.deepcopy(policy)
        self.version = version
        self.lock = threading.Lock()
        self.rewards = 0
        self.dirty = False
        # What every process starts from (the frozen policy), and the shared state this
        # process last synced with: what it learnt itself = live state - base.
        self._initial = self._state()
        self._base = self._initial

    @property
    def key(self) -> str:
        return bandit_key(self.version)

    def observe(self, items: Sequence[ShownItem]) -> None:
        """Learn the items of a served list with reward 0 (step 1 in the module doc)."""
        with self.lock:
            for item in items:
                self.policy.model.update(item.x, -item.prior)
            self.dirty = self.dirty or bool(items)

    def add_reward(self, x: FloatArray, amount: float) -> None:
        """Add ``amount`` to the reward of an item already observed (step 2)."""
        with self.lock:
            self.policy.model.add_reward(x, amount)
            self.rewards += 1
            self.dirty = True

    def guess(self, items: Sequence[ShownItem]) -> FloatArray:
        """The current reward guess (``prior + θ · x``) of each item."""
        with self.lock:
            x = np.vstack([item.x for item in items])
            priors = np.array([item.prior for item in items])
            out: FloatArray = priors + self.policy.model.mean(x)
            return out

    # ------------------------------------------------------------ Redis copy

    def snapshot(self) -> dict[str, bytes | str]:
        """The live state as Redis hash fields; marks it saved."""
        with self.lock:
            model = self.policy.model
            fields: dict[str, bytes | str] = {
                "a": model.a.astype("<f8").tobytes(),
                "b": model.b.astype("<f8").tobytes(),
                "dim": str(model.dim),
                "n_updates": str(model.n_updates),
                "rewards": str(self.rewards),
                "saved_at": f"{time.time():.3f}",
            }
            self.dirty = False
            return fields

    def restore(self, raw: Mapping[Any, Any]) -> bool:
        """Continue from a :meth:`snapshot` read back from Redis.

        Returns False (and changes nothing) if there is none or it does not fit.
        """
        if not raw:
            return False
        saved = {_bytes(k): _bytes(v) for k, v in raw.items()}
        try:
            dim = int(saved[b"dim"])
            if dim != self.policy.model.dim:
                logger.warning(
                    "%s holds a bandit with %d features, but the loaded policy has %d. "
                    "Starting from the policy in MLflow instead.",
                    self.key,
                    dim,
                    self.policy.model.dim,
                )
                return False
            a = np.frombuffer(saved[b"a"], dtype="<f8").reshape(dim, dim)
            b = np.frombuffer(saved[b"b"], dtype="<f8")
            with self.lock:
                self.policy.model.load(a, b, int(saved[b"n_updates"]))
                self.rewards = int(saved.get(b"rewards", b"0"))
                self.dirty = False
        except Exception as error:
            logger.warning("Could not read %s (%s); starting from MLflow.", self.key, error)
            return False
        return True

    def _state(self) -> _State:
        model = self.policy.model
        return _State(model.a.copy(), model.b.copy(), model.n_updates, self.rewards)

    def _parse(self, raw: Mapping[Any, Any]) -> _State | None:
        """A shared copy read from Redis, or None if there is none or it does not fit."""
        if not raw:
            return None
        saved = {_bytes(k): _bytes(v) for k, v in raw.items()}
        try:
            dim = int(saved[b"dim"])
            if dim != self.policy.model.dim:
                logger.warning(
                    "%s holds a bandit with %d features, but the loaded policy has %d. "
                    "Replacing it with the policy from MLflow.",
                    self.key, dim, self.policy.model.dim,
                )  # fmt: skip
                return None
            a = np.frombuffer(saved[b"a"], dtype="<f8").reshape(dim, dim).copy()
            b = np.frombuffer(saved[b"b"], dtype="<f8").copy()
            return _State(a, b, int(saved[b"n_updates"]), int(saved.get(b"rewards", b"0")))
        except Exception as error:
            logger.warning("Could not read %s (%s); replacing it.", self.key, error)
            return None

    async def save(self, client: aioredis.Redis) -> bool:
        """Sync with the shared copy in Redis (see the module doc).

        Adds what this process learnt since its last sync to the shared copy (in one
        transaction: if another process writes in between, it is read again and
        retried), then continues from the result plus anything learnt meanwhile.

        Returns True if Redis already held a shared copy. Raises if Redis can't be
        reached; nothing is lost then, the next sync adds it.
        """
        from redis.exceptions import WatchError

        with self.lock:
            at_start = self._state()
            base = self._base
            had_changes = self.dirty
            self.dirty = False
        mine = at_start.minus(base)
        try:
            for _ in range(_SYNC_ATTEMPTS):
                async with client.pipeline(transaction=True) as pipe:
                    try:
                        await pipe.watch(self.key)
                        found = self._parse(await pipe.hgetall(self.key))
                        shared = (found or self._initial).plus(mine)
                        if had_changes or found is None:
                            pipe.multi()  # type: ignore[no-untyped-call]
                            pipe.hset(self.key, mapping=shared.fields())  # type: ignore[arg-type]
                            await pipe.execute()
                        break
                    except WatchError:
                        continue  # another process wrote first: read again
            else:
                raise RuntimeError(f"{self.key} kept changing; will try again")
        except Exception:
            with self.lock:
                self.dirty = self.dirty or had_changes
            raise
        with self.lock:
            # Learnt while Redis was being asked: keep it on top of the new shared copy.
            meanwhile = self._state().minus(at_start)
            live = shared.plus(meanwhile)
            self.policy.model.load(live.a, live.b, live.n_updates)
            self.rewards = live.rewards
            self._base = shared
        return found is not None

    async def load(self, client: aioredis.Redis) -> bool:
        """At startup: continue from the shared copy; True if there was one."""
        restored = await self.save(client)
        if restored:
            logger.info(
                "Continuing the bandit from %s (%d feedback rewards learnt so far).",
                self.key,
                self.rewards,
            )
        return restored


# ------------------------------------------------------------------ remembered lists


def impression_fields(
    policy: str, version: str | None, shown: Sequence[str], learnable: Sequence[ShownItem]
) -> dict[str, str]:
    """The ``imp:{request_id}`` hash of one served list.

    Every shown product gets a field (so feedback on it is found); the ones the bandit
    can learn from hold their feature row and prior as JSON, the others ``{}``.
    """
    fields = {POLICY_FIELD: policy, VERSION_FIELD: version or ""}
    fields.update({product: "{}" for product in shown})
    for item in learnable:
        fields[item.product_id] = json.dumps({"x": item.x.tolist(), "prior": item.prior})
    return fields


def parse_item(raw: bytes | str) -> dict[str, Any]:
    """One product field of an ``imp:`` hash, back from JSON."""
    out: dict[str, Any] = json.loads(raw)
    return out


def text(value: bytes | str | None) -> str | None:
    """A Redis value as text (``None`` stays ``None``)."""
    return value.decode() if isinstance(value, bytes) else value


def _bytes(value: bytes | str) -> bytes:
    return value.encode() if isinstance(value, str) else value
