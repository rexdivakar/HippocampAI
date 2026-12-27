"""Offline evaluation scoring regression tests."""

import pytest

from bench.eval.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank

pytestmark = pytest.mark.unit


def test_duplicate_evidence_is_not_counted_twice():
    assert recall_at_k(["a", "a"], {"a", "b"}, 2) == 0.5
    assert precision_at_k(["a", "a"], {"a"}, 2) == 0.5
    assert ndcg_at_k(["a", "a"], {"a"}, 2) == 1.0
    assert reciprocal_rank(["x", "a"], {"a"}) == 0.5


@pytest.mark.parametrize("k", [0, -1])
def test_nonpositive_k(k):
    assert recall_at_k(["a", "b"], {"a"}, k) == 0
    assert precision_at_k(["a", "b"], {"a"}, k) == 0
    assert ndcg_at_k(["a", "b"], {"a"}, k) == 0


def test_graded_ndcg_and_duplicate_handling():
    from bench.eval.metrics import ndcg_at_k_graded

    assert ndcg_at_k_graded(["a", "b"], {"a": 3.0, "b": 1.0}, 2) == 1.0
    assert ndcg_at_k_graded(["b", "a"], {"a": 3.0, "b": 1.0}, 2) < 1.0
    assert ndcg_at_k_graded(["a", "a"], {"a": 1.0}, 2) == 1.0
    assert ndcg_at_k_graded(["x"], {}, 5) == 0.0
