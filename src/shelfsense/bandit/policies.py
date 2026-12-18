"""Bandit policies that fill the first slots of a list: ε-greedy, LinUCB and Linear TS.

The problem
-----------
The ranker already orders a customer's candidates by how likely they are to be bought.
If we always showed its top 12, we would only ever learn about items it already likes:
new and long-tail items would never be shown, so we could never find out that some of
them are good. A **bandit** policy trades the two goals off:

* **exploit**: show what currently looks best, to get clicks now;
* **explore**: sometimes show something we are unsure about, to learn for later.

All three policies here share one **linear model** of the reward (a click is 1, no click
0). Each candidate is described by a feature vector ``x`` (built from the request's
context and the item's own features, see :func:`outer_features`), and the model guesses
``expected reward = θ · x``. θ is learnt with ridge regression from every
``(x, reward)`` pair seen so far::

    A = l2 · I + Σ x xᵀ        (d x d; grows with every update)
    b = Σ reward · x           (d)
    θ = A⁻¹ b                  (the best guess so far)

``A⁻¹`` also says how *unsure* the model is in each direction: the **width**
``√(xᵀ A⁻¹ x)`` is large for an ``x`` unlike anything seen before and shrinks as similar
items get feedback. The policies differ only in how they use the guess and the width:

* **ε-greedy**: with probability ``1 - ε`` take the item with the best guess, otherwise
  a uniformly random one. Simple, but it keeps exploring at the same rate forever, even
  once it knows the answer, so its regret (clicks lost compared with always picking the
  truly best item) keeps growing in a straight line.
* **LinUCB** (Upper Confidence Bound): score = guess + ``alpha`` x width, take the best
  score. "Optimism in the face of uncertainty": an item gets a bonus for being unknown,
  and the bonus fades as it is learnt, so exploration slows down by itself.
* **Linear Thompson Sampling**: draw one plausible θ from the model's uncertainty
  (a normal distribution around the guess with spread ``v² A⁻¹``) and take the best item
  *under that draw*. Items the model is unsure about sometimes win a draw; as the model
  becomes sure, the draws agree and it stops exploring.

Slots and propensities
----------------------
:meth:`BanditPolicy.select` fills ``slate_size`` slots one at a time. For every slot the
policy works out the probability of each remaining candidate being put there, then draws
one. The probability of the item it really picked is its **propensity**. Off-policy
evaluation (OPE) needs it later: to ask "what would another policy have scored on the
traffic this one served?", each logged click is weighted by 1 / propensity.

* ε-greedy: exact, ``(1 - ε) · [is the best guess] + ε / (candidates left)``.
* LinUCB: picks the best score for sure, so 1 (or 1 / t when t items tie exactly).
  A propensity of 1 means OPE can only judge other policies on items LinUCB would have
  picked anyway: one reason ADR-004 (#33) compares it with LinTS.
* Linear TS: there is no formula for "the chance this item wins a random draw", so it
  is **estimated** by drawing ``propensity_samples`` more θs and counting how often each
  item wins (the real draw counts too, so the picked item is never given 0).
  With 200 samples the estimate is off by up to about ±3.5 percentage points
  (one standard deviation, worst case at 50 %).

Every slot's full distribution is kept in :attr:`Slate.slot_probabilities`, so tests (and
the impression log in #29) can check that each slot's probabilities add up to 1.

An item counts as **exploration** (``Slate.explored``) when its guessed reward is below
the best guess among the candidates still left for that slot, i.e. the policy did *not*
simply take what currently looks best.

Starting from a prior guess
---------------------------
A candidate may come with a **prior**: a reward guess made by someone else before the
bandit has learnt anything (on ShelfSense, the calibrated ranker's "will buy"
probability, see :mod:`shelfsense.bandit.replay`). The guess then becomes
``prior + θ · x`` and θ learns only the **correction** (``reward - prior``). With no
feedback yet θ = 0, so the bandit starts out ranking exactly like the ranker instead of
at random. Without a prior (the default) the prior is 0 and nothing changes.

Nothing here touches ShelfSense data: the features and the reward come from the caller.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Final

import numpy as np
import numpy.typing as npt

from shelfsense.bandit import BanditError

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

#: Turns (context, item features) into one feature row per candidate.
Featurizer = Callable[[FloatArray, FloatArray], FloatArray]

#: Two scores closer than this count as a tie (they differ only by rounding).
TIE_TOLERANCE: Final = 1e-12

#: After this many cheap updates of A⁻¹, it is recomputed from A to wipe out rounding drift.
REFRESH_EVERY: Final = 1_000


def outer_features(context: FloatArray, items: FloatArray) -> FloatArray:
    """Every (context feature x item feature) product, plus both lists on their own.

    A 1 is put in front of both vectors first, so the result holds a constant, each
    context feature, each item feature and every product of the two. The products are
    what make the model personal: with only ``[context, item]`` side by side, the context
    part would add the same amount to every candidate of a request and could never change
    their order. Size: ``(len(context) + 1) x (item features + 1)``.

    Args:
        context: the request's features, shape ``(d_context,)``.
        items: one row per candidate, shape ``(n, d_item)``.

    Returns:
        Shape ``(n, (d_context + 1) * (d_item + 1))``.
    """
    c = np.concatenate([[1.0], np.asarray(context, dtype=np.float64).ravel()])
    rows = np.asarray(items, dtype=np.float64)
    i = np.hstack([np.ones((rows.shape[0], 1)), rows])
    out: FloatArray = (i[:, :, None] * c[None, None, :]).reshape(rows.shape[0], -1)
    return out


def outer_dim(context_dim: int, item_dim: int) -> int:
    """Length of an :func:`outer_features` row."""
    return (context_dim + 1) * (item_dim + 1)


@dataclass(frozen=True)
class Candidates:
    """The items a policy may choose from for one request, best ranker score first.

    Attributes:
        item_ids: one id per candidate (no repeats).
        features: one row of item features per candidate, shape ``(n, d_item)``.
        prior: optional reward guess per candidate made before any bandit feedback,
            shape ``(n,)``; the policy learns only the correction to it. ``None`` = 0.
    """

    item_ids: tuple[str, ...]
    features: FloatArray
    prior: FloatArray | None = None

    def __post_init__(self) -> None:
        features = np.asarray(self.features, dtype=np.float64)
        if features.ndim == 1:
            features = features[:, None]
        object.__setattr__(self, "item_ids", tuple(self.item_ids))
        object.__setattr__(self, "features", features)
        if not self.item_ids:
            raise BanditError("Candidates need at least one item")
        if features.ndim != 2 or features.shape[0] != len(self.item_ids):
            raise BanditError(
                f"{len(self.item_ids)} item ids but features of shape {features.shape}; "
                "expected one row per item"
            )
        if len(set(self.item_ids)) != len(self.item_ids):
            raise BanditError("Candidate item ids must be unique")
        if not np.all(np.isfinite(features)):
            raise BanditError("Candidate features contain NaN or infinity")
        if self.prior is not None:
            prior = np.asarray(self.prior, dtype=np.float64).ravel()
            if prior.shape != (len(self.item_ids),) or not np.all(np.isfinite(prior)):
                raise BanditError(
                    f"prior must hold one finite number per candidate ({len(self.item_ids)}), "
                    f"got shape {prior.shape}"
                )
            object.__setattr__(self, "prior", prior)

    def __len__(self) -> int:
        return len(self.item_ids)

    def prior_or_zero(self) -> FloatArray:
        """:attr:`prior`, or zeros when there is none."""
        if self.prior is None:
            return np.zeros(len(self.item_ids))
        return self.prior


@dataclass(frozen=True)
class Slate:
    """What :meth:`BanditPolicy.select` returns: the filled slots, best slot first.

    Attributes:
        items: the chosen item ids, slot 1 first.
        indices: where each chosen item sits in :attr:`Candidates.item_ids`.
        propensities: chance the policy had of putting that item in that slot, given the
            slots before it.
        explored: True where the item's guessed reward was below the best guess left.
        expected_rewards: the model's guessed reward for each chosen item.
        slot_probabilities: shape ``(slots, candidates)``; row s is the chance of every
            candidate for slot s (0 for items already placed). Each row adds up to 1.
    """

    items: tuple[str, ...]
    indices: tuple[int, ...]
    propensities: FloatArray
    explored: BoolArray
    expected_rewards: FloatArray
    slot_probabilities: FloatArray = field(repr=False)

    def __len__(self) -> int:
        return len(self.items)


class RidgeRegression:
    """The shared linear reward model: ``reward ≈ θ · x``, learnt one example at a time.

    Keeps ``A`` and ``b`` (see the module docstring) and a copy of ``A⁻¹`` that is
    updated cheaply after every example with the Sherman-Morrison formula
    (``O(d²)`` instead of inverting a d x d matrix, ``O(d³)``).
    """

    def __init__(self, dim: int, l2: float = 1.0) -> None:
        if dim < 1:
            raise BanditError(f"dim must be at least 1, got {dim}")
        if not l2 > 0:
            raise BanditError(f"l2 must be above 0, got {l2}")
        self.dim = dim
        self.l2 = float(l2)
        self.a: FloatArray = self.l2 * np.eye(dim)
        self.b: FloatArray = np.zeros(dim)
        self.a_inv: FloatArray = np.eye(dim) / self.l2
        self.theta: FloatArray = np.zeros(dim)
        self.n_updates = 0

    def mean(self, x: FloatArray) -> FloatArray:
        """Guessed reward of each row of ``x``."""
        out: FloatArray = x @ self.theta
        return out

    def width(self, x: FloatArray) -> FloatArray:
        """``√(xᵀ A⁻¹ x)`` for each row: how unsure the model is about it."""
        quad = np.einsum("ij,jk,ik->i", x, self.a_inv, x)
        out: FloatArray = np.sqrt(np.maximum(quad, 0.0))
        return out

    def update(self, x: FloatArray, reward: float) -> None:
        """Learn from one shown item ``x`` and the reward it got."""
        x = np.asarray(x, dtype=np.float64).ravel()
        if x.shape != (self.dim,):
            raise BanditError(f"Expected a feature row of length {self.dim}, got {x.shape}")
        if not np.isfinite(reward) or not np.all(np.isfinite(x)):
            raise BanditError("Reward and features must be finite numbers")
        self.a += np.outer(x, x)
        self.b += reward * x
        self.n_updates += 1
        if self.n_updates % REFRESH_EVERY == 0:
            self.a_inv = np.asarray(np.linalg.inv(self.a), dtype=np.float64)
        else:
            ax = self.a_inv @ x
            self.a_inv -= np.outer(ax, ax) / (1.0 + x @ ax)
        self.theta = self.a_inv @ self.b

    def add_reward(self, x: FloatArray, amount: float) -> None:
        """Raise the reward of an example that was already learnt by ``amount``.

        Only ``b`` changes (``b += amount · x``): ``A`` already counts the example. This
        is how a reward that arrives *after* the item was shown is learnt: the item was
        first learnt with reward 0 (no feedback yet), and a click later adds the
        difference. The result is exactly what :meth:`update` with the final reward would
        have given.
        """
        x = np.asarray(x, dtype=np.float64).ravel()
        if x.shape != (self.dim,):
            raise BanditError(f"Expected a feature row of length {self.dim}, got {x.shape}")
        if not np.isfinite(amount) or not np.all(np.isfinite(x)):
            raise BanditError("Reward and features must be finite numbers")
        self.b += amount * x
        self.theta = self.a_inv @ self.b

    def load(self, a: FloatArray, b: FloatArray, n_updates: int) -> None:
        """Replace the learnt state with a saved ``A``, ``b`` (and recompute ``A⁻¹``, θ)."""
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64).ravel()
        if a.shape != (self.dim, self.dim) or b.shape != (self.dim,):
            raise BanditError(
                f"Saved state has A {a.shape} and b {b.shape}; this model needs "
                f"A ({self.dim}, {self.dim}) and b ({self.dim},)"
            )
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            raise BanditError("Saved state contains NaN or infinity")
        self.a = a.copy()
        self.b = b.copy()
        self.a_inv = np.asarray(np.linalg.inv(self.a), dtype=np.float64)
        self.theta = self.a_inv @ self.b
        self.n_updates = int(n_updates)


def _best(scores: FloatArray) -> FloatArray:
    """Probabilities that put all weight on the highest score, shared equally on ties."""
    top = scores >= scores.max() - TIE_TOLERANCE
    out: FloatArray = top / top.sum()
    return out


class BanditPolicy(ABC):
    """Common interface: :meth:`select` a slate, then :meth:`update` with the rewards.

    Args:
        dim: length of one feature row (after the featurizer); for the default
            :func:`outer_features` use :func:`outer_dim`.
        slate_size: how many slots to fill (fewer if there are fewer candidates).
        l2: ridge strength; also how unsure the model is before any feedback.
        featurizer: builds the feature rows from (context, item features).
        seed: seed of the policy's random numbers, for repeatable runs.
    """

    name: ClassVar[str]

    def __init__(
        self,
        dim: int,
        *,
        slate_size: int = 12,
        l2: float = 1.0,
        featurizer: Featurizer = outer_features,
        seed: int | None = None,
    ) -> None:
        if slate_size < 1:
            raise BanditError(f"slate_size must be at least 1, got {slate_size}")
        self.model = RidgeRegression(dim, l2)
        self.slate_size = slate_size
        self.featurizer = featurizer
        self.rng = np.random.default_rng(seed)

    @property
    def dim(self) -> int:
        """Length of one feature row."""
        return self.model.dim

    def features(self, context: FloatArray, item_features: FloatArray) -> FloatArray:
        """Feature rows for the given items, checked against :attr:`dim`."""
        x = np.asarray(
            self.featurizer(np.asarray(context, dtype=np.float64), item_features),
            dtype=np.float64,
        )
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise BanditError(
                f"The featurizer made rows of shape {x.shape[1:]}, but the policy was built "
                f"for {self.dim} features"
            )
        return x

    def select(self, context: FloatArray, candidates: Candidates) -> Slate:
        """Fill the slots one by one; see the module docstring for the propensities."""
        x = self.features(context, candidates.features)
        n = len(candidates)
        prior = candidates.prior_or_zero()
        mean = prior + self.model.mean(x)
        self._start_request(x)
        left = np.ones(n, dtype=bool)
        chosen: list[int] = []
        rows: list[FloatArray] = []
        explored: list[bool] = []
        for _ in range(min(self.slate_size, n)):
            idx = np.flatnonzero(left)
            probs, pick = self._choose(x[idx], mean[idx], prior[idx])
            j = int(idx[pick])
            full = np.zeros(n)
            full[idx] = probs
            rows.append(full)
            chosen.append(j)
            explored.append(bool(mean[j] < mean[idx].max() - TIE_TOLERANCE))
            left[j] = False
        slot_probabilities = np.vstack(rows)
        return Slate(
            items=tuple(candidates.item_ids[j] for j in chosen),
            indices=tuple(chosen),
            propensities=slot_probabilities[np.arange(len(chosen)), chosen],
            explored=np.array(explored, dtype=bool),
            expected_rewards=mean[chosen],
            slot_probabilities=slot_probabilities,
        )

    def update(
        self,
        context: FloatArray,
        item_features: FloatArray,
        reward: float,
        prior: float = 0.0,
    ) -> None:
        """Learn from one shown item: its features and the reward it got (e.g. click = 1).

        ``prior`` is the item's prior guess (see :class:`Candidates`); only the part of the
        reward it did not predict is learnt.
        """
        row = np.asarray(item_features, dtype=np.float64).reshape(1, -1)
        self.model.update(self.features(context, row)[0], float(reward) - float(prior))

    def update_slate(
        self,
        context: FloatArray,
        candidates: Candidates,
        slate: Slate,
        rewards: Sequence[float],
    ) -> None:
        """:meth:`update` once for every slot of ``slate``, in slot order."""
        if len(rewards) != len(slate):
            raise BanditError(f"{len(slate)} slots but {len(rewards)} rewards")
        prior = candidates.prior_or_zero()
        for j, reward in zip(slate.indices, rewards, strict=True):
            self.update(context, candidates.features[j], reward, float(prior[j]))

    def _start_request(self, x: FloatArray) -> None:  # noqa: B027 (optional hook)
        """Work done once per request before the slots are filled (default: none)."""

    @abstractmethod
    def _choose(self, x: FloatArray, mean: FloatArray, prior: FloatArray) -> tuple[FloatArray, int]:
        """Chance of each remaining candidate for this slot, and the one drawn.

        ``mean`` already includes ``prior``; LinTS needs the prior on its own because it
        adds it to every random draw.
        """


class EpsilonGreedy(BanditPolicy):
    """Best guess with probability ``1 - epsilon``, otherwise a uniformly random item."""

    name = "epsilon_greedy"

    def __init__(self, dim: int, *, epsilon: float = 0.1, **common: Any) -> None:
        if not 0.0 <= epsilon <= 1.0:
            raise BanditError(f"epsilon must be between 0 and 1, got {epsilon}")
        super().__init__(dim, **common)
        self.epsilon = float(epsilon)

    def _choose(self, x: FloatArray, mean: FloatArray, prior: FloatArray) -> tuple[FloatArray, int]:
        probs = (1.0 - self.epsilon) * _best(mean) + self.epsilon / len(mean)
        probs /= probs.sum()
        return probs, int(self.rng.choice(len(probs), p=probs))


class LinUCB(BanditPolicy):
    """Best ``guess + alpha x width``: unknown items get an optimism bonus."""

    name = "linucb"

    def __init__(self, dim: int, *, alpha: float = 1.0, **common: Any) -> None:
        if not alpha >= 0:
            raise BanditError(f"alpha must be 0 or more, got {alpha}")
        super().__init__(dim, **common)
        self.alpha = float(alpha)

    def _choose(self, x: FloatArray, mean: FloatArray, prior: FloatArray) -> tuple[FloatArray, int]:
        probs = _best(mean + self.alpha * self.model.width(x))
        return probs, int(self.rng.choice(len(probs), p=probs))


class LinearThompsonSampling(BanditPolicy):
    """Best item under one random draw of θ from the model's uncertainty.

    A new θ is drawn for every slot, so each slot's propensity is simply "the chance
    this item wins one draw among the items still left", which can be estimated by
    counting wins over ``propensity_samples`` extra draws.
    """

    name = "linear_ts"

    def __init__(
        self,
        dim: int,
        *,
        v: float = 1.0,
        propensity_samples: int = 200,
        **common: Any,
    ) -> None:
        if not v >= 0:
            raise BanditError(f"v must be 0 or more, got {v}")
        if propensity_samples < 1:
            raise BanditError(f"propensity_samples must be at least 1, got {propensity_samples}")
        super().__init__(dim, **common)
        self.v = float(v)
        self.propensity_samples = propensity_samples
        self._root: FloatArray = np.eye(dim)

    def _start_request(self, x: FloatArray) -> None:
        # A matrix L with L Lᵀ = A⁻¹, so θ + v · L z (z standard normal) has spread v² A⁻¹.
        try:
            self._root = np.asarray(np.linalg.cholesky(self.model.a_inv), dtype=np.float64)
        except np.linalg.LinAlgError:
            # Rounding made A⁻¹ very slightly not positive definite: use its eigenvalues.
            values, vectors = np.linalg.eigh(self.model.a_inv)
            self._root = vectors * np.sqrt(np.maximum(values, 0.0))

    def _choose(self, x: FloatArray, mean: FloatArray, prior: FloatArray) -> tuple[FloatArray, int]:
        draws = self.propensity_samples + 1  # column 0 is the real draw
        z = self.rng.standard_normal((self.dim, draws))
        thetas = self.model.theta[:, None] + self.v * (self._root @ z)
        winners = np.argmax(prior[:, None] + x @ thetas, axis=0)
        counts = np.bincount(winners, minlength=len(mean)).astype(np.float64)
        return counts / draws, int(winners[0])


POLICIES: Final[dict[str, type[BanditPolicy]]] = {
    cls.name: cls for cls in (EpsilonGreedy, LinUCB, LinearThompsonSampling)
}


def make_policy(name: str, dim: int, **settings: Any) -> BanditPolicy:
    """Build a policy by its name (``epsilon_greedy``, ``linucb``, ``linear_ts``)."""
    if name not in POLICIES:
        raise BanditError(f"Unknown policy {name!r}; choose from {sorted(POLICIES)}")
    return POLICIES[name](dim, **settings)
