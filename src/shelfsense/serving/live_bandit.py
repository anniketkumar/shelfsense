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
The live ``A`` and ``b`` are in this process's memory (one API process; more than one
would each learn on their own) and are copied to Redis key ``bandit:{policy_version}``
every ``feedback.save_seconds`` and at shutdown. At startup the API continues from that
copy if there is one for the loaded policy version, otherwise it starts from the frozen
policy in MLflow. A new policy version starts a new key, so a new policy never inherits
the old one's learning.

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

    async def save(self, client: aioredis.Redis) -> None:
        """Copy the live state to Redis (if it changed since the last copy)."""
        if not self.dirty:
            return
        fields = self.snapshot()
        try:
            await client.hset(self.key, mapping=fields)  # type: ignore[arg-type]
        except Exception:
            self.dirty = True  # try again next time
            raise

    async def load(self, client: aioredis.Redis) -> bool:
        """:meth:`restore` from Redis; True if the API continues from a saved copy."""
        restored = self.restore(await client.hgetall(self.key))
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
