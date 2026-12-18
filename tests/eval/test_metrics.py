"""Unit tests for shelfsense.eval.metrics.

Every expected number is worked out by hand in the comment next to it, so a
reader can check the maths without running anything.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Collection, Sequence

import pytest

from shelfsense.eval.metrics import (
    average_precision_at_k,
    catalogue_coverage,
    evaluate,
    ndcg_at_k,
    novelty,
    precision_at_k,
    recall_at_k,
)

# Shared example: the customer bought b, d and f. The model ranked a..e.
# Hits are b (position 2) and d (position 4). f was never recommended.
RECS = ["a", "b", "c", "d", "e"]
BOUGHT = {"b", "d", "f"}

LOG2_3 = math.log2(3)  # discount at position 2
LOG2_5 = math.log2(5)  # discount at position 4

Metric = Callable[[Sequence[str], Collection[str], int], float]

PER_CUSTOMER: list[Metric] = [recall_at_k, precision_at_k, average_precision_at_k, ndcg_at_k]


# ---------------------------------------------------------------- hand examples


def test_recall_hand_example() -> None:
    assert recall_at_k(RECS, BOUGHT, 5) == pytest.approx(2 / 3)  # 2 hits / 3 bought
    assert recall_at_k(RECS, BOUGHT, 3) == pytest.approx(1 / 3)  # only b in top 3


def test_precision_hand_example() -> None:
    assert precision_at_k(RECS, BOUGHT, 5) == pytest.approx(2 / 5)  # 2 hits / 5 slots
    assert precision_at_k(RECS, BOUGHT, 3) == pytest.approx(1 / 3)  # 1 hit / 3 slots


def test_average_precision_hand_example() -> None:
    # Precision at each hit: b at 2 -> 1/2, d at 4 -> 2/4. Sum = 1.0.
    # Divide by min(3 bought, k=5) = 3.
    assert average_precision_at_k(RECS, BOUGHT, 5) == pytest.approx(1.0 / 3)
    # k=3: only b at 2 -> 1/2. Divide by min(3, 3) = 3.
    assert average_precision_at_k(RECS, BOUGHT, 3) == pytest.approx(0.5 / 3)


def test_ndcg_hand_example() -> None:
    # DCG = 1/log2(3) + 1/log2(5); IDCG = 3 hits at the top = 1 + 1/log2(3) + 1/log2(4).
    dcg = 1 / LOG2_3 + 1 / LOG2_5
    idcg = 1 + 1 / LOG2_3 + 1 / 2
    assert ndcg_at_k(RECS, BOUGHT, 5) == pytest.approx(dcg / idcg)  # ~0.4982
    # k=3: DCG = 1/log2(3); IDCG is still 3 items (min(3, 3)).
    assert ndcg_at_k(RECS, BOUGHT, 3) == pytest.approx((1 / LOG2_3) / idcg)  # ~0.2961


def test_perfect_list_scores_one() -> None:
    recs, bought = ["x", "y", "z"], {"x", "y", "z"}
    for metric in PER_CUSTOMER:
        assert metric(recs, bought, 3) == pytest.approx(1.0)


def test_hit_lower_down_scores_less() -> None:
    # The same single hit is worth more at the top than at the bottom.
    for metric in (average_precision_at_k, ndcg_at_k):
        assert metric(["x", "a", "b"], {"x"}, 3) > metric(["a", "b", "x"], {"x"}, 3)


def test_ndcg_single_hit_at_position_two() -> None:
    # DCG = 1/log2(3); IDCG = 1 (one relevant item at the top).
    assert ndcg_at_k(["a", "x"], {"x"}, 2) == pytest.approx(1 / LOG2_3)


# ---------------------------------------------------------------- edge cases


@pytest.mark.parametrize("metric", PER_CUSTOMER)
def test_empty_recommendations_score_zero(metric: Metric) -> None:
    assert metric([], BOUGHT, 12) == 0.0


@pytest.mark.parametrize("metric", PER_CUSTOMER)
def test_no_relevant_items_score_zero(metric: Metric) -> None:
    assert metric(RECS, set(), 12) == 0.0
    assert metric([], set(), 12) == 0.0


@pytest.mark.parametrize("metric", PER_CUSTOMER)
def test_no_hits_score_zero(metric: Metric) -> None:
    assert metric(["p", "q"], {"x"}, 2) == 0.0


def test_k_larger_than_list() -> None:
    # 2 recommendations, both bought, k = 12.
    recs, bought = ["x", "y"], {"x", "y"}
    assert recall_at_k(recs, bought, 12) == pytest.approx(1.0)  # found both
    assert precision_at_k(recs, bought, 12) == pytest.approx(2 / 12)  # empty slots are misses
    # AP: (1/1 + 2/2) / min(2, 12) = 1. NDCG: DCG equals IDCG (2 items).
    assert average_precision_at_k(recs, bought, 12) == pytest.approx(1.0)
    assert ndcg_at_k(recs, bought, 12) == pytest.approx(1.0)


def test_more_relevant_than_k() -> None:
    # 5 bought, k=2, both slots right: AP and NDCG are perfect, recall is 2/5.
    bought = {"a", "b", "c", "d", "e"}
    assert average_precision_at_k(["a", "b"], bought, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["a", "b"], bought, 2) == pytest.approx(1.0)
    assert recall_at_k(["a", "b"], bought, 2) == pytest.approx(2 / 5)


def test_repeated_recommendations_count_once() -> None:
    # ["x", "x", "y"] is treated as ["x", "y"]; repeating a hit can't inflate scores.
    assert recall_at_k(["x", "x", "y"], {"x", "y"}, 2) == pytest.approx(1.0)
    assert precision_at_k(["x", "x"], {"x"}, 2) == pytest.approx(1 / 2)
    assert average_precision_at_k(["x", "x", "x"], {"x", "y"}, 3) == pytest.approx(1 / 2)


@pytest.mark.parametrize("metric", PER_CUSTOMER)
@pytest.mark.parametrize("k", [0, -1])
def test_bad_k_raises(metric: Metric, k: int) -> None:
    with pytest.raises(ValueError, match="k must be 1 or more"):
        metric(RECS, BOUGHT, k)


def test_metrics_stay_between_zero_and_one() -> None:
    cases = [(RECS, BOUGHT), (["f"], BOUGHT), (["a"] * 20, {"a"}), (list("abcdefgh"), {"h"})]
    for recs, bought in cases:
        for k in (1, 3, 12):
            for metric in PER_CUSTOMER:
                assert 0.0 <= metric(recs, bought, k) <= 1.0


# ---------------------------------------------------------------- coverage


def test_coverage_hand_example() -> None:
    lists = [["a", "b"], ["b", "c"], []]
    catalogue = {"a", "b", "c", "d", "e"}
    assert catalogue_coverage(lists, catalogue, 1) == pytest.approx(2 / 5)  # {a, b}
    assert catalogue_coverage(lists, catalogue, 2) == pytest.approx(3 / 5)  # {a, b, c}


def test_coverage_ignores_items_outside_catalogue() -> None:
    assert catalogue_coverage([["a", "zzz"]], {"a", "b"}, 2) == pytest.approx(1 / 2)


def test_coverage_with_no_lists_is_zero() -> None:
    assert catalogue_coverage([], {"a"}, 12) == 0.0
    assert catalogue_coverage([[]], {"a"}, 12) == 0.0


def test_coverage_bad_input_raises() -> None:
    with pytest.raises(ValueError, match="catalogue is empty"):
        catalogue_coverage([["a"]], set(), 12)
    with pytest.raises(ValueError, match="k must be 1 or more"):
        catalogue_coverage([["a"]], {"a"}, 0)


# ---------------------------------------------------------------- novelty

# 3 training customers. a: bought by all 3, b: by 1, c: by nobody (missing).
# p = (buyers + 1) / (3 + 1)  ->  a: 4/4, b: 2/4, c: 1/4
# bits = -log2(p)             ->  a: 0,   b: 1,   c: 2
BUYERS = {"a": 3, "b": 1}


def test_novelty_hand_example() -> None:
    # List 1 = mean(0, 1) = 0.5; list 2 = 2. Mean over lists = 1.25.
    assert novelty([["a", "b"], ["c"]], BUYERS, 3, 2) == pytest.approx(1.25)
    # k=1 keeps a and c: mean(0, 2) = 1.
    assert novelty([["a", "b"], ["c"]], BUYERS, 3, 1) == pytest.approx(1.0)


def test_novelty_same_item_in_many_lists() -> None:
    assert novelty([["b"], ["b", "c"]], BUYERS, 3, 12) == pytest.approx((1 + 1.5) / 2)


def test_novelty_skips_empty_lists() -> None:
    assert novelty([["b"], []], BUYERS, 3, 12) == pytest.approx(1.0)
    assert novelty([[], []], BUYERS, 3, 12) == 0.0
    assert novelty([], BUYERS, 3, 12) == 0.0


def test_novelty_bad_input_raises() -> None:
    with pytest.raises(ValueError, match="n_customers"):
        novelty([["a"]], BUYERS, 0, 12)
    with pytest.raises(ValueError, match="outside"):
        novelty([["a"]], {"a": 5}, 3, 12)  # 5 buyers out of 3 customers
    with pytest.raises(ValueError, match="k must be 1 or more"):
        novelty([["a"]], BUYERS, 3, 0)


# ---------------------------------------------------------------- evaluate


def test_evaluate_hand_example() -> None:
    recommendations = {
        "c1": ["a", "b"],  # bought a -> every metric 1.0 except precision 1/2
        "c2": ["c", "d"],  # bought e -> 0 everywhere
        "c3": ["a"],  # bought nothing -> left out
        "c4": ["e"],  # not in `relevant` -> ignored
        # "c5" has no recommendations but bought b -> scores 0
    }
    relevant = {"c1": {"a"}, "c2": {"e"}, "c3": set(), "c5": {"b"}}
    result = evaluate(
        recommendations,
        relevant,
        ks=(2,),
        catalogue={"a", "b", "c", "d", "e"},
        buyers={"a": 1, "b": 1, "c": 1, "d": 1},
        n_customers=1,
    )
    # Scored customers: c1, c2, c5.
    assert result["n_customers"] == 3
    assert result["recall@2"] == pytest.approx((1 + 0 + 0) / 3)
    assert result["precision@2"] == pytest.approx((0.5 + 0 + 0) / 3)
    assert result["map@2"] == pytest.approx((1 + 0 + 0) / 3)
    assert result["ndcg@2"] == pytest.approx((1 + 0 + 0) / 3)
    # Shown to scored customers: a, b, c, d (c4's "e" doesn't count) -> 4/5.
    assert result["coverage@2"] == pytest.approx(4 / 5)
    # Everyone (1 of 1) bought a..d, so every item has 0 bits.
    assert result["novelty@2"] == pytest.approx(0.0)


def test_evaluate_several_k_and_optional_metrics() -> None:
    result = evaluate({"c1": RECS}, {"c1": BOUGHT}, ks=(3, 5))
    assert set(result) == {
        "n_customers",
        *(f"{m}@{k}" for m in ("recall", "precision", "map", "ndcg") for k in (3, 5)),
    }
    assert result["map@5"] == pytest.approx(1.0 / 3)
    assert result["map@3"] == pytest.approx(0.5 / 3)


def test_evaluate_with_nobody_to_score() -> None:
    result = evaluate({"c1": ["a"]}, {"c1": set()})
    assert result == {
        "n_customers": 0.0,
        "recall@12": 0.0,
        "precision@12": 0.0,
        "map@12": 0.0,
        "ndcg@12": 0.0,
    }


def test_evaluate_needs_both_popularity_arguments() -> None:
    with pytest.raises(ValueError, match="both buyers and n_customers"):
        evaluate({}, {}, buyers={"a": 1})
    with pytest.raises(ValueError, match="k must be 1 or more"):
        evaluate({}, {}, ks=(0,))


# ---------------------------------------------------------------- cross-check


def _kaggle_apk(actual: set[str], predicted: list[str], k: int) -> float:
    """The widely used ``ml_metrics.apk`` reference code, copied for comparison."""
    predicted = predicted[:k]
    score, num_hits = 0.0, 0.0
    for i, p in enumerate(predicted):
        if p in actual and p not in predicted[:i]:
            num_hits += 1.0
            score += num_hits / (i + 1.0)
    if not actual:
        return 0.0
    return score / min(len(actual), k)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_average_precision_matches_reference_code(seed: int) -> None:
    rng = random.Random(seed)
    items = [f"i{n}" for n in range(30)]
    for _ in range(200):
        predicted = rng.sample(items, rng.randint(0, 20))  # no repeats
        actual = set(rng.sample(items, rng.randint(0, 8)))
        k = rng.randint(1, 15)
        assert average_precision_at_k(predicted, actual, k) == pytest.approx(
            _kaggle_apk(actual, predicted, k)
        )
