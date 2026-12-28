"""Phase 48 query planning/recovery tests for aggregation and collection fusion."""

from __future__ import annotations

from typing import Any

import pytest

from hippocampai.retrieval.query_plan import analyze_query
from hippocampai.retrieval.retriever import HybridRetriever

pytestmark = pytest.mark.unit


def test_possessive_entities_are_normalized_and_facet_queries_bounded():
    plan = analyze_query("What activities does Melanie's family partake in?")
    assert "Melanie" in plan.entities
    assert all("'s" not in entity for entity in plan.entities)
    assert plan.aggregation is True
    assert plan.multi_hop is False  # facet expansion remains opt-in
    # Bounded facet query retains the entity and focus terms.
    assert plan.facet_queries
    assert len(plan.facet_queries) <= 2
    assert "melanie" in plan.facet_queries[0].casefold()
    assert len(plan.summary()["facet_queries"]) <= 2

    # Plain single-target questions keep their non-aggregative contract.
    simple = analyze_query("Where does Alice live?")
    assert simple.multi_hop is False
    assert simple.aggregation is False
    assert simple.facet_queries == []
    assert simple.requires_deeper_rerank is False


def test_aggregation_cues_cover_plural_and_comparison_queries():
    for text in (
        "What books has Melanie read?",
        "Where has Melanie camped?",
        "What do Jon and Gina both have in common?",
        "What are Melanie's pets' names?",
    ):
        plan = analyze_query(text)
        assert plan.aggregation is True, text
    # Possessive plural entity normalization.
    assert "Melanie" in analyze_query("What are Melanie's pets' names?").entities


class _DummyQdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"


class _Embedder:
    def encode_single(self, text: str) -> list[float]:
        return [1.0, 0.0]


class _Reranker:
    def rerank(self, query: str, candidates: list[Any], top_k: int) -> list[Any]:
        return [(item[0], item[1], 0.0) for item in candidates[:top_k]]


def test_collection_score_weight_changes_candidate_ranking():
    retriever = HybridRetriever(
        qdrant_store=_DummyQdrant(),  # type: ignore[arg-type]
        embedder=_Embedder(),  # type: ignore[arg-type]
        reranker=_Reranker(),  # type: ignore[arg-type]
        facts_collection_weight=1.5,
        prefs_collection_weight=1.0,
        calibration_path="/nonexistent-calibration.json",
    )
    facts = [("facts-1", {"score": 0.8, "payload": {}})]
    prefs = [("prefs-1", {"score": 0.9, "payload": {}})]
    retriever._apply_collection_weights([facts, prefs], ["facts", "prefs"])
    assert facts[0][1]["score"] == pytest.approx(1.2)
    assert prefs[0][1]["score"] == pytest.approx(0.9)
    # Clamping is preserved separately in final scoring, not the candidate merge.
    assert retriever._collection_score_weight("facts") == 1.5
    retriever.close_lexical_store()
