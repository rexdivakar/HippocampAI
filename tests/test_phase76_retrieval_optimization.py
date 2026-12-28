"""Phase 76 regressions: temporal parsing, adaptive depth, pruning and batching."""

from __future__ import annotations

import numpy as np
import pytest

from hippocampai.models.search import SearchMode
from hippocampai.retrieval.query_plan import analyze_query, temporal_match_score
from hippocampai.retrieval.retriever import HybridRetriever

pytestmark = pytest.mark.unit


class _Qdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self, points: list[dict]):
        self.points = points
        self.search_calls = 0
        self.get_many_calls = 0

    def is_collection_empty(self, collection: str) -> bool:
        return False

    def search(self, collection_name, vector, limit=100, filters=None, with_payload=True):
        self.search_calls += 1
        user_id = (filters or {}).get("user_id")
        rows = []
        for point in self.points:
            if point.get("collection", "facts") != collection_name:
                continue
            if point["payload"].get("user_id") != user_id:
                continue
            row = {"id": point["id"], "score": point.get("score", 0.9)}
            if with_payload:
                row["payload"] = point["payload"]
            rows.append(row)
        return rows[:limit]

    def get_many(self, collection_name, ids):
        self.get_many_calls += 1
        wanted = set(ids)
        return [
            {"id": point["id"], "payload": point["payload"]}
            for point in self.points
            if point.get("collection", "facts") == collection_name and point["id"] in wanted
        ]

    def scroll_all(self, collection_name, filters=None, page_size=1000, max_points=None):
        return []


class _Embedder:
    def encode_single(self, text):
        return np.array([0.1, 0.2], dtype=np.float32)


class _Reranker:
    def rerank(self, query, candidates, top_k=20):
        return [
            (doc_id, text, score, float(1.0 - rank / max(1, len(candidates) + 1)))
            for rank, (doc_id, text, score) in enumerate(candidates)
        ][:top_k]


def _payload(doc_id: str, text: str, session_id: str = "s1", user_id: str = "alice") -> dict:
    return {
        "id": doc_id,
        "user_id": user_id,
        "text": text,
        "type": "fact",
        "session_id": session_id,
        "importance": 5.0,
        "confidence": 0.9,
        "tags": [],
        "created_at": "2025-05-01T00:00:00+00:00",
        "updated_at": "2025-05-01T00:00:00+00:00",
        "metadata": {},
        "is_deleted": False,
        "is_archived": False,
    }


def test_temporal_matching_normalizes_us_and_iso_dates():
    assert temporal_match_score(["5/8/2023"], "The meeting happened on 8 May 2023.") == 1.0
    assert temporal_match_score(["5/8/2023"], "Recorded on 2023-05-08") == 1.0
    assert temporal_match_score(["2023-05-08"], "Meeting on 5/8/2023") == 1.0
    assert temporal_match_score(["5/8/2023"], "Meeting on 5/9/2023") == 0.0
    plan = analyze_query("When did Alice visit on 5/8/2023?")
    assert "5/8/2023" in plan.temporal_terms


def _retriever(points: list[dict], **kwargs) -> HybridRetriever:
    return HybridRetriever(
        qdrant_store=_Qdrant(points),
        embedder=_Embedder(),
        reranker=_Reranker(),
        calibration_path="/nonexistent-calibration.json",
        rerank_gating=False,
        **kwargs,
    )


def test_automatic_profile_uses_query_plan_for_comparison_and_multi_hop():
    points = [
        {
            "id": f"m{i}",
            "collection": "facts" if i % 2 == 0 else "prefs",
            "payload": _payload(f"m{i}", f"memory {i} about Alice and Bob"),
        }
        for i in range(10)
    ]
    retriever = _retriever(points, profile="automatic")
    comparison = retriever.retrieve(
        "Compare Alice and Bob's favorite projects",
        "alice",
        k=3,
        search_mode=SearchMode.HYBRID,
        enable_reranking=True,
    )
    assert comparison and comparison[0].breakdown["profile"] == "deep"
    simple = retriever.retrieve(
        "What does Alice like?",
        "alice",
        k=3,
        search_mode=SearchMode.HYBRID,
        enable_reranking=True,
    )
    assert simple and simple[0].breakdown["profile"] == "balanced"
    exact = retriever.retrieve(
        "Look up memory_id: m3",
        "alice",
        k=3,
        search_mode=SearchMode.HYBRID,
        enable_reranking=True,
    )
    assert exact and exact[0].breakdown["profile"] == "fast"


def test_candidate_pruning_bounds_tail_work_and_preserves_topk():
    points = [
        {
            "id": f"m{index}",
            "collection": "facts" if index % 2 == 0 else "prefs",
            "payload": _payload(f"m{index}", f"Alice harbor telescope note number {index}"),
            "score": 1.0 - index / 500.0,
        }
        for index in range(200)
    ]
    unpruned_retriever = _retriever(points, candidate_prune_limit=0)
    unpruned = unpruned_retriever.retrieve(
        "Alice harbor telescope", "alice", k=5, search_mode=SearchMode.HYBRID, enable_reranking=True
    )
    pruned_retriever = _retriever(points, candidate_prune_limit=20)
    pruned = pruned_retriever.retrieve(
        "Alice harbor telescope", "alice", k=5, search_mode=SearchMode.HYBRID, enable_reranking=True
    )
    assert pruned
    assert pruned[0].breakdown["candidate_prune_limit"] == 20
    assert pruned[0].breakdown["candidate_prune_dropped"] > 0
    assert [item.memory.id for item in pruned] == [item.memory.id for item in unpruned]
    assert unpruned_retriever.qdrant.search_calls <= 20
    assert pruned_retriever.qdrant.search_calls <= 20


def test_lexical_batch_writes_and_snapshot_hydration_avoid_round_trips(tmp_path):
    class _LexicalStore:
        def __init__(self):
            self.upsert_many_calls: list[int] = []
            self.docs: dict[str, tuple[str, dict]] = {}

        def upsert_many(self, user_id, collection, docs):
            self.upsert_many_calls.append(len(docs))
            for doc_id, text, payload in docs:
                self.docs[doc_id] = (text, payload or {})

        def get_payload_many(self, user_id, collection, ids):
            return {
                doc_id: self.docs[doc_id][1]
                for doc_id in ids
                if doc_id in self.docs and self.docs[doc_id][1]
            }

        def search(self, user_id, collection, query, top_k=10, identifiers=None):
            return [
                {"doc_id": doc_id, "score": 0.8, "payload": payload}
                for doc_id, (_text, payload) in list(self.docs.items())[:top_k]
            ]

        def close(self):
            return None

    lexical = _LexicalStore()
    qdrant = _Qdrant([])
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_Embedder(),
        reranker=_Reranker(),
        lexical_db_path=str(tmp_path / "lexical.db"),
        calibration_path="/nonexistent-calibration.json",
        rerank_gating=False,
        search_workers=1,
    )
    # Force the fake persistent store for isolated batching/hydration behavior.
    retriever._lexical_store = lexical
    docs = [
        (
            f"d{i}",
            f"Alice note {i}",
            "facts",
            "alice",
            _payload(f"d{i}", f"Alice note {i}"),
        )
        for i in range(1200)
    ]
    retriever.add_many_to_corpus(docs)
    # Bounded 500-doc transactions: 1200 -> 500 + 500 + 200.
    assert lexical.upsert_many_calls == [500, 500, 200]
    # Vector candidates without payloads hydrate from lexical snapshots without
    # a Qdrant get_many backend round trip.
    qdrant.points = [
        {"id": f"d{i}", "collection": "facts", "payload": _payload(f"d{i}", f"Alice note {i}")}
        for i in range(5)
    ]
    qdrant.points[0]["payload"] = _payload("d0", "Alice note 0")
    retriever._sync_persistent_lexical = lambda user_id: None  # type: ignore[method-assign]
    results = retriever.retrieve(
        "Alice note",
        "alice",
        k=3,
        search_mode=SearchMode.HYBRID,
        enable_reranking=False,
    )
    assert results
    assert qdrant.get_many_calls == 0
    retriever.close_lexical_store()
