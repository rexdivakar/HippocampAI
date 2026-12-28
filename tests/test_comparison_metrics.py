"""Pure scoring and protocol tests; no competitor packages or network required."""

import pytest

from bench.compare_memory import locomo, percentile, score, synthetic


def test_multiple_evidence_with_duplicates():
    assert score({"a", "b"}, ["b", "b", "x", None, "a"]) == {
        "hit_at_5": 1.0,
        "recall_at_5": 1.0,
        "mrr_at_5": 1.0,
    }


def test_top_five_budget_and_missing_results():
    assert score({"a"}, ["x", "y", None, "z", "q", "a"])["hit_at_5"] == 0
    assert score({"a", "b"}, ["wrong", "a"])["mrr_at_5"] == 0.5
    assert score({"a"}, [])["recall_at_5"] == 0
    with pytest.raises(ValueError):
        score(set(), [])


def test_latency_interpolation():
    assert percentile([10, 20, 30], 0.5) == 20
    assert percentile([10, 20], 0.95) == pytest.approx(19.5)


def test_synthetic_is_reproducible_and_has_no_missing_gold():
    first = synthetic("smoke")
    second = synthetic("smoke")
    assert first == second
    for _, rows, questions in synthetic("research"):
        ids = {key for key, _ in rows}
        assert len(rows) == len(ids)
        assert len(questions) == 96
        assert all(gold <= ids for _, gold, _ in questions)


def test_locomo_uses_annotated_dialog_ids():
    sample = {
        "sample_id": "one",
        "conversation": {"session_1": [{"speaker": "A", "text": "I like tea.", "dia_id": "D1:1"}]},
        "qa": [{"question": f"Q{i}", "evidence": ["D1:1"], "category": 1} for i in range(20)],
    }
    groups = locomo([sample, dict(sample, sample_id="two")])
    assert len(groups) == 2
    assert all(len(queries) == 20 for _, _, queries in groups)
    assert groups[0][2][0][1] == {"D1:1"}
