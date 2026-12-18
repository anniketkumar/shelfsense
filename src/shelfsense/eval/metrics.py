"""Offline ranking metrics: how good is a list of recommendations?

Every model and baseline is scored with these functions on the same time split
(ADR-006), so their numbers can be compared fairly.

The setting
-----------
For each customer we have:

* ``recommended``: the ranked list the model produced, best first.
* ``relevant``: the articles the customer really bought in the target week.

``k`` is how many recommendations we look at (12 for the final list, 200 for
retrieval candidates).

Per-customer metrics (each returns a number from 0 to 1)
--------------------------------------------------------
``hits`` = how many of the top ``k`` recommendations were bought.

* **recall@k** = hits / number of relevant items.
  "Of what they bought, how much did we find?"
* **precision@k** = hits / k.
  "Of the k slots we had, how many were right?" A list shorter than k still
  divides by k, so empty slots count as misses.
* **AP@k** (average precision) = for every hit, the precision at that position,
  summed and divided by ``min(number relevant, k)``. Rewards putting hits near
  the top. This is the H&M Kaggle competition's definition. **MAP@k** is the
  mean of AP@k over customers.
* **NDCG@k** = DCG / IDCG. DCG adds ``1 / log2(position + 1)`` for every hit
  (position 1 is the top). IDCG is the best possible DCG: all relevant items
  at the top, ``min(number relevant, k)`` of them. Relevance is 0 or 1.

Catalogue-level metrics
-----------------------
* **coverage@k** = share of the catalogue that appears in at least one
  customer's top k. Low coverage means the model shows the same few items to
  everyone.
* **novelty@k** = average "surprise" of the recommended items, in bits:
  ``-log2(p(item))``, where ``p(item)`` is the share of training customers who
  bought the item. Popular items have low novelty, rare ones high. To keep
  items nobody bought finite, we pretend one extra customer bought every item:
  ``p = (buyers + 1) / (customers + 1)``. An item everyone bought scores 0.

Rules for edge cases (the same in every function)
-------------------------------------------------
* ``k`` must be 1 or more, else ``ValueError``.
* Repeated items in a recommendation list only count the first time.
* No relevant items: the per-customer metric is 0.0. :func:`evaluate` leaves
  such customers out instead, because they can't be scored (ADR-006).
* Empty recommendation list: 0.0 hits, so recall, precision, AP and NDCG are 0.0.
* ``k`` larger than the list: only the items that exist are used.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Hashable, Iterable, Mapping, Sequence
from typing import TypeVar

__all__ = [
    "average_precision_at_k",
    "catalogue_coverage",
    "evaluate",
    "ndcg_at_k",
    "novelty",
    "precision_at_k",
    "recall_at_k",
]

# Item and customer ids can be any hashable type (H&M uses strings).
Item = TypeVar("Item", bound=Hashable)
Customer = TypeVar("Customer", bound=Hashable)


def _check_k(k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be 1 or more, got {k}")


def _top_k(recommended: Sequence[Item], k: int) -> list[Item]:
    """The first ``k`` distinct items, in order. Repeats are skipped."""
    _check_k(k)
    # Fast path: the first k items have no repeats (the normal case).
    head = list(dict.fromkeys(recommended[:k]))
    if len(head) == k or len(recommended) <= k:
        return head
    seen: set[Item] = set()
    top: list[Item] = []
    for item in recommended:
        if item in seen:
            continue
        seen.add(item)
        top.append(item)
        if len(top) == k:
            break
    return top


def _accuracy(top: Sequence[Item], relevant: Collection[Item], k: int) -> tuple[float, ...]:
    """recall, precision, AP and NDCG of an already cut and de-duplicated list.

    One pass over the list gives all four, so :func:`evaluate` stays fast at k=200.
    """
    if not relevant:
        return (0.0, 0.0, 0.0, 0.0)
    hits = 0
    ap_total = 0.0
    dcg = 0.0
    for position, item in enumerate(top, start=1):
        if item in relevant:
            hits += 1
            ap_total += hits / position  # precision at this position
            dcg += 1.0 / math.log2(position + 1)
    ideal_hits = min(len(relevant), k)
    idcg = _ideal_dcg(ideal_hits)
    return (hits / len(relevant), hits / k, ap_total / ideal_hits, dcg / idcg)


def _ideal_dcg(n_hits: int) -> float:
    """DCG of a list whose first ``n_hits`` items are all relevant."""
    return sum(1.0 / math.log2(position + 1) for position in range(1, n_hits + 1))


def recall_at_k(recommended: Sequence[Item], relevant: Collection[Item], k: int) -> float:
    """Share of the relevant items found in the top ``k`` recommendations."""
    return _accuracy(_top_k(recommended, k), set(relevant), k)[0]


def precision_at_k(recommended: Sequence[Item], relevant: Collection[Item], k: int) -> float:
    """Share of the ``k`` slots filled with a relevant item."""
    return _accuracy(_top_k(recommended, k), set(relevant), k)[1]


def average_precision_at_k(
    recommended: Sequence[Item], relevant: Collection[Item], k: int
) -> float:
    """AP@k as in the H&M Kaggle competition (see the module docstring)."""
    return _accuracy(_top_k(recommended, k), set(relevant), k)[2]


def ndcg_at_k(recommended: Sequence[Item], relevant: Collection[Item], k: int) -> float:
    """Normalised discounted cumulative gain with 0/1 relevance."""
    return _accuracy(_top_k(recommended, k), set(relevant), k)[3]


def catalogue_coverage(
    recommendations: Iterable[Sequence[Item]], catalogue: Collection[Item], k: int
) -> float:
    """Share of ``catalogue`` that appears in at least one top-``k`` list.

    Items that are not in the catalogue are ignored.
    """
    _check_k(k)
    return _coverage([_top_k(recommended, k) for recommended in recommendations], catalogue)


def _coverage(tops: Iterable[Sequence[Item]], catalogue: Collection[Item]) -> float:
    if not catalogue:
        raise ValueError("catalogue is empty")
    shown: set[Item] = set()
    for top in tops:
        shown.update(top)
    return len(shown.intersection(catalogue)) / len(catalogue)


def novelty(
    recommendations: Iterable[Sequence[Item]],
    buyers: Mapping[Item, int],
    n_customers: int,
    k: int,
) -> float:
    """Mean self-information, in bits, of the top-``k`` recommended items.

    Args:
        recommendations: one ranked list per customer.
        buyers: for each item, how many distinct training customers bought it.
            Items missing from the mapping count as bought by nobody.
        n_customers: number of distinct customers in the training data.
        k: how many items of each list to use.

    Each list's novelty is the mean over its items; the result is the mean over
    lists. Empty lists are skipped. Returns 0.0 if every list is empty.
    """
    _check_k(k)
    tops = [_top_k(recommended, k) for recommended in recommendations]
    return _novelty(tops, buyers, n_customers)


def _novelty(tops: Iterable[Sequence[Item]], buyers: Mapping[Item, int], n_customers: int) -> float:
    if n_customers < 1:
        raise ValueError(f"n_customers must be 1 or more, got {n_customers}")
    bits: dict[Item, float] = {}  # each item's bits, worked out once

    def item_bits(item: Item) -> float:
        if item not in bits:
            count = buyers.get(item, 0)
            if not 0 <= count <= n_customers:
                raise ValueError(
                    f"buyers[{item!r}] = {count} is outside 0..n_customers ({n_customers})"
                )
            bits[item] = -math.log2((count + 1) / (n_customers + 1))
        return bits[item]

    per_list = [sum(map(item_bits, top)) / len(top) for top in tops if top]
    if not per_list:
        return 0.0
    return sum(per_list) / len(per_list)


def evaluate(
    recommendations: Mapping[Customer, Sequence[Item]],
    relevant: Mapping[Customer, Collection[Item]],
    ks: Iterable[int] = (12,),
    *,
    catalogue: Collection[Item] | None = None,
    buyers: Mapping[Item, int] | None = None,
    n_customers: int | None = None,
) -> dict[str, float]:
    """Score a whole recommender at once, for every ``k`` in ``ks``.

    Args:
        recommendations: customer id -> ranked list of item ids.
        relevant: customer id -> items they bought in the target week.
        ks: cut-offs, for example ``(12, 200)``.
        catalogue: all item ids; if given, adds ``coverage@k``.
        buyers, n_customers: training popularity (see :func:`novelty`); if both
            are given, adds ``novelty@k``.

    Which customers are scored: those in ``relevant`` with at least one
    relevant item. A scored customer with no recommendations gets 0 on every
    metric. Customers who only appear in ``recommendations`` are ignored.
    Coverage and novelty use the same scored customers' lists.

    Returns:
        A flat dict ready for MLflow, for example ``{"n_customers": 3.0,
        "recall@12": 0.4, "precision@12": 0.1, "map@12": 0.2, "ndcg@12": 0.3,
        "coverage@12": 0.05, "novelty@12": 9.1}``. With no scored customers
        every metric is 0.0.
    """
    if (buyers is None) != (n_customers is None):
        raise ValueError("give both buyers and n_customers for novelty, or neither")
    scored = [customer for customer, items in relevant.items() if items]
    lists: list[list[Item]] = [list(recommendations.get(customer, ())) for customer in scored]
    n = len(scored)
    results: dict[str, float] = {"n_customers": float(n)}
    relevant_sets = [set(relevant[customer]) for customer in scored]
    for k in ks:
        _check_k(k)
        tops = [_top_k(recs, k) for recs in lists]
        totals = [0.0, 0.0, 0.0, 0.0]
        for top, bought in zip(tops, relevant_sets, strict=True):
            for i, value in enumerate(_accuracy(top, bought, k)):
                totals[i] += value
        for name, total in zip(("recall", "precision", "map", "ndcg"), totals, strict=True):
            results[f"{name}@{k}"] = total / n if n else 0.0
        if catalogue is not None:
            results[f"coverage@{k}"] = _coverage(tops, catalogue)
        if buyers is not None and n_customers is not None:
            results[f"novelty@{k}"] = _novelty(tops, buyers, n_customers)
    return results
