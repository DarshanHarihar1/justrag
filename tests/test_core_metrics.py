from __future__ import annotations

import math

from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from justrag.core.metrics import (
    aggregate,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_metrics_basic_values() -> None:
    retrieved = ["a", "b", "c"]
    relevant = {"b", "x"}
    assert precision_at_k(retrieved, relevant, 2) == 0.5
    assert recall_at_k(retrieved, relevant, 2) == 0.5
    assert hit_at_k(retrieved, relevant, 1) == 0.0
    assert hit_at_k(retrieved, relevant, 2) == 1.0
    assert reciprocal_rank(retrieved, relevant) == 0.5


def test_precision_uses_k_denominator_when_short_retrieval() -> None:
    retrieved = ["a"]
    relevant = {"a"}
    assert precision_at_k(retrieved, relevant, 10) == 0.1


def test_ndcg_binary_and_graded() -> None:
    retrieved = ["a", "b", "c"]
    binary = {"a", "c"}
    graded = {"a": 3, "b": 1, "c": 2}
    ndcg_binary = ndcg_at_k(retrieved, binary, 3)
    ndcg_graded = ndcg_at_k(retrieved, graded, 3)
    assert 0.0 <= ndcg_binary <= 1.0
    assert 0.0 <= ndcg_graded <= 1.0


def test_metric_invariants() -> None:
    for retrieved in ([], ["a"], ["a", "b", "c"]):
        for relevant in (set(), {"a"}, {"x", "y"}):
            for k in (0, 1, 2, 10):
                p = precision_at_k(retrieved, relevant, k)
                r = recall_at_k(retrieved, relevant, k)
                h = hit_at_k(retrieved, relevant, k)
                n = ndcg_at_k(retrieved, relevant, k)
                assert 0.0 <= p <= 1.0
                assert 0.0 <= r <= 1.0
                assert 0.0 <= h <= 1.0
                assert 0.0 <= n <= 1.0


@given(
    retrieved=st.lists(
        st.text(alphabet=st.characters(min_codepoint=48, max_codepoint=122), min_size=1, max_size=6),
        max_size=30,
    ),
    relevant_values=st.lists(
        st.text(alphabet=st.characters(min_codepoint=48, max_codepoint=122), min_size=1, max_size=6),
        max_size=30,
    ),
    k=st.integers(min_value=0, max_value=30),
)
def test_metric_invariants_property_based(retrieved: list[str], relevant_values: list[str], k: int) -> None:
    relevant = set(relevant_values)
    p = precision_at_k(retrieved, relevant, k)
    r = recall_at_k(retrieved, relevant, k)
    h = hit_at_k(retrieved, relevant, k)
    n_binary = ndcg_at_k(retrieved, relevant, k)
    rr = reciprocal_rank(retrieved, relevant)

    assert not math.isnan(p)
    assert not math.isnan(r)
    assert not math.isnan(h)
    assert not math.isnan(n_binary)
    assert not math.isnan(rr)
    assert 0.0 <= p <= 1.0
    assert 0.0 <= r <= 1.0
    assert 0.0 <= h <= 1.0
    assert 0.0 <= n_binary <= 1.0 + 1e-12
    assert 0.0 <= rr <= 1.0

    if not retrieved:
        assert p == 0.0
        assert h == 0.0
        assert n_binary == 0.0
    if not relevant:
        assert r == 0.0
        assert rr == 0.0


@settings(deadline=None)
@given(
    retrieved=st.lists(
        st.text(alphabet=st.characters(min_codepoint=48, max_codepoint=122), min_size=1, max_size=6),
        max_size=20,
    ),
    graded_pairs=st.dictionaries(
        keys=st.text(alphabet=st.characters(min_codepoint=48, max_codepoint=122), min_size=1, max_size=6),
        values=st.integers(min_value=0, max_value=3),
        max_size=20,
    ),
    k=st.integers(min_value=0, max_value=20),
)
def test_ndcg_graded_property_based(
    retrieved: list[str],
    graded_pairs: dict[str, int],
    k: int,
) -> None:
    score = ndcg_at_k(retrieved, graded_pairs, k)
    assert not math.isnan(score)
    assert 0.0 <= score <= 1.0 + 1e-12


def test_aggregate_metrics() -> None:
    rows = [
        {"precision_at_5": 0.4, "recall_at_5": 0.5, "hit_at_5": 1.0, "ndcg_at_5": 0.6, "mrr": 0.5},
        {"precision_at_5": 0.6, "recall_at_5": 0.7, "hit_at_5": 1.0, "ndcg_at_5": 0.8, "mrr": 1.0},
    ]
    bundle = aggregate(rows, [5])
    assert bundle.precision_at_k[5] == 0.5
    assert bundle.recall_at_k[5] == 0.6
    assert bundle.hit_at_k[5] == 1.0
    assert bundle.ndcg_at_k[5] == 0.7
    assert bundle.mrr == 0.75
