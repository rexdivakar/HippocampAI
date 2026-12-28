"""Phase 64: adaptive multi-hop retrieval intelligence and bounded rerank escalation."""

from __future__ import annotations

import numpy as np
import pytest

from hippocampai.models.search import SearchMode
from hippocampai.retrieval.query_plan import (
    analyze_query,
    resolve_entity_aliases,
    temporal_match_score,
)
from hippocampai.retrieval.retriever import HybridRetriever

pytestmark = pytest.mark.unit


class _Qdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self, points):
        self.points = points
        self.search_calls: list[tuple[str, int]] = []

    def search(self, collection_name, vector, limit=100, filters=None, with_payload=True):
        self.search_calls.append((collection_name, limit))
        user_id = (filters or {}).get("user_id")
        rows = [
            {"id": point["id"], "score": 0.9, "payload": point["payload"]}
            for point in self.points
            if point["collection"] == collection_name
            and point["payload"].get("user_id") == user_id
        ]
        return rows[:limit]

    def get_many(self, collection_name, ids):
        wanted = set(ids)
        return [
            {"id": point["id"], "payload": point["payload"]}
            for point in self.points
            if point["collection"] == collection_name and point["id"] in wanted
        ]

    def scroll_all(self, collection_name, filters=None, page_size=1000, max_points=None):
        return []

    def is_collection_empty(self, collection_name):
        return False

    def count_filtered(self, collection_name, filters=None, *, exact=True):
        return len(self.points)


class _Embedder:
    def __init__(self):
        self.query_texts: list[str] = []

    def encode_single(self, text):
        self.query_texts.append(text)
        return np.array([0.1, 0.2], dtype=np.float32)


class _TiedReranker:
    """Always-tied scores exercise uncertainty-gated rerank escalation."""

    def __init__(self):
        self.calls: list[list[tuple[str, str, float]]] = []

    def rerank(self, query, candidates, top_k=20):
        batch = list(candidates)
        self.calls.append(batch)
        return [(doc_id, text, score, 1.0) for doc_id, text, score in batch][:top_k]


def _payload(doc_id: str, user_id: str, text: str) -> dict:
    return {
        "id": doc_id,
        "user_id": user_id,
        "text": text,
        "type": "fact",
        "session_id": "s1",
        "importance": 5.0,
        "confidence": 0.9,
        "tags": [],
        "created_at": "2025-05-01T00:00:00+00:00",
        "updated_at": "2025-05-01T00:00:00+00:00",
        "metadata": {},
        "is_deleted": False,
        "is_archived": False,
    }


def test_entity_alias_fuzzy_normalization_and_iso_date_matching():
    assert resolve_entity_aliases(["John"], ["Jon went to the harbor."]) == {
        "John": "Jon"
    }
    assert resolve_entity_aliases(["Andew"], ["Andrew planned a hike."]) == {
        "Andew": "Andrew"
    }
    # Month names are temporal tokens, not fuzzy aliases for other names.
    assert resolve_entity_aliases(["Mary"], ["May went to the harbor."]) == {}
    assert resolve_entity_aliases(["Caroline"], ["Caroline-Smith arrived."]) == {
        "Caroline": "Caroline-Smith"
    }
    assert temporal_match_score(["2023-05-03"], "On 3 May 2023 at the harbor") == 1.0
    assert temporal_match_score(["2023-05"], "8 May, 2023") == 1.0
    assert temporal_match_score(["2023-05-03"], "8 June, 2023") == 0.0


def test_adaptive_rerank_escalation_is_uncertainty_gated_and_budget_bounded():
    points = [
        {
            "id": f"m{i}",
            "collection": "facts",
            "payload": _payload(f"m{i}", "alice", f"family activity memory document {i}"),
        }
        for i in range(40)
    ]
    reranker = _TiedReranker()
    retriever = HybridRetriever(
        qdrant_store=_Qdrant(points),
        embedder=_Embedder(),
        reranker=reranker,
        top_k_qdrant=30,
        calibration_path="/nonexistent-calibration.json",
        rerank_gating=False,
        rerank_escalation_candidates=12,
        rerank_escalation_max_candidates=32,
    )
    results = retriever.retrieve(
        "What activities has Melanie done with her family?",
        "alice",
        k=5,
        search_mode=SearchMode.HYBRID,
        enable_reranking=True,
    )
    assert len(results) == 5
    assert [len(batch) for batch in reranker.calls] == [15, 12]
    assert results[0].breakdown["rerank_calls"] == 2
    assert results[0].breakdown["rerank_pairs"] == 27
    assert results[0].breakdown["rerank_escalated"] is True

    # Respect an explicit maximum rerank-pair cap across both passes.
    capped_reranker = _TiedReranker()
    capped = HybridRetriever(
        qdrant_store=_Qdrant(points),
        embedder=_Embedder(),
        reranker=capped_reranker,
        top_k_qdrant=30,
        calibration_path="/nonexistent-calibration.json",
        rerank_gating=False,
        rerank_escalation_candidates=30,
        rerank_escalation_max_candidates=24,
    )
    results = capped.retrieve(
        "What activities has Melanie done with her family?",
        "alice",
        k=5,
        search_mode=SearchMode.HYBRID,
        enable_reranking=True,
    )
    assert [len(batch) for batch in capped_reranker.calls] == [15, 9]
    assert results[0].breakdown["rerank_pairs"] == 24

    # Plain lowercase query without an entity/multi-evidence plan stays single-pass.
    simple_reranker = _TiedReranker()
    simple = HybridRetriever(
        qdrant_store=_Qdrant(points),
        embedder=_Embedder(),
        reranker=simple_reranker,
        top_k_qdrant=30,
        calibration_path="/nonexistent-calibration.json",
        rerank_gating=False,
    )
    simple.retrieve(
        "hello world", "alice", k=5, search_mode=SearchMode.HYBRID, enable_reranking=True
    )
    assert len(simple_reranker.calls) == 1
    assert simple_reranker.calls[0] and len(simple_reranker.calls[0]) == 15


def test_comparison_queries_add_bounded_entity_focus_variants():
    plan = analyze_query("What subject have Caroline and Melanie both painted?")
    assert plan.comparison is True and plan.multi_hop is True
    assert plan.facet_queries
    points = [
        {
            "id": "p1",
            "collection": "facts",
            "payload": _payload(
                "p1", "alice", "Caroline painted a sunset over the lake."
            ),
        },
        {
            "id": "p2",
            "collection": "facts",
            "payload": _payload(
                "p2", "alice", "Melanie painted a sunrise in the mountains."
            ),
        },
    ]
    embedder = _Embedder()
    retriever = HybridRetriever(
        qdrant_store=_Qdrant(points),
        embedder=embedder,
        reranker=_TiedReranker(),
        calibration_path="/nonexistent-calibration.json",
        rerank_gating=False,
    )
    results = retriever.retrieve(
        "What subject have Caroline and Melanie both painted?",
        "alice",
        k=2,
        search_mode=SearchMode.HYBRID,
        enable_reranking=False,
    )
    assert len(results) == 2
    variants = retriever.last_subquery_fusion["variants"]
    assert variants and all(label.startswith("compare_entity:") for label in variants)
    assert len(variants) <= 2
    assert len(embedder.query_texts) >= 1 + len(variants)
