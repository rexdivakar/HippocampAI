"""Phase 40 retrieval-intelligence tests: independent subqueries, entity hops,
alias boost, evidence-aware diversity and multi-span context packing.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from hippocampai.context.assembler import ContextAssembler
from hippocampai.hierarchy import build_hierarchy_metadata, select_hierarchy_excerpt
from hippocampai.models.memory import Memory, MemoryType
from hippocampai.models.search import SearchMode
from hippocampai.retrieval.retriever import HybridRetriever

pytestmark = pytest.mark.unit


class _VectorQdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self, points, *, score_scale: float = 1.0):
        self.points = points
        self.score_scale = score_scale
        self.search_calls: list[tuple[str, int]] = []

    def search(self, collection_name, vector, limit=100, filters=None, with_payload=True):
        self.search_calls.append((collection_name, limit))
        user_id = (filters or {}).get("user_id")
        rows = []
        query = np.asarray(vector, dtype=float)
        for point in self.points:
            if point["collection"] != collection_name:
                continue
            payload = point["payload"]
            if user_id is not None and payload.get("user_id") != user_id:
                continue
            point_vector = np.asarray(point["vector"], dtype=float)
            dot = float(np.dot(query, point_vector))
            if dot <= 0.05:
                continue
            rows.append(
                {
                    "id": point["id"],
                    "score": min(1.0, dot * self.score_scale),
                    "payload": payload,
                }
            )
        rows.sort(key=lambda row: row["score"], reverse=True)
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


class _MappingEmbedder:
    def __init__(self, mapper):
        self.mapper = mapper
        self.query_texts: list[str] = []

    def encode_single(self, text):
        self.query_texts.append(text)
        return np.asarray(self.mapper(text), dtype=np.float32)

    def encode(self, texts):
        return [self.encode_single(text) for text in texts]


class _Reranker:
    def rerank(self, query, candidates, top_k=20):
        return [(doc_id, text, score, 0.0) for doc_id, text, score in candidates][:top_k]


def _payload(doc_id, user_id, text, *, session_id="s1", created_at=None):
    now = created_at or datetime.now(timezone.utc).isoformat()
    return {
        "id": doc_id,
        "user_id": user_id,
        "text": text,
        "type": "fact",
        "session_id": session_id,
        "importance": 5.0,
        "confidence": 0.9,
        "tags": [],
        "created_at": now,
        "updated_at": now,
        "metadata": {},
        "is_deleted": False,
        "is_archived": False,
    }


def _retriever(qdrant, embedder, **kwargs):
    return HybridRetriever(
        qdrant_store=qdrant,
        embedder=embedder,
        reranker=_Reranker(),
        calibration_path="/nonexistent-calibration.json",
        rerank_gating=False,
        lexical_db_path=None,
        **kwargs,
    )


def test_independent_subquery_searches_add_evidence_and_fuse_rrf():
    points = [
        {
            "id": "a1",
            "collection": "facts",
            "vector": [1.0, 0.0],
            "payload": _payload("a1", "alice", "Alice bought a brass telescope in May 2023."),
        },
        {
            "id": "b1",
            "collection": "facts",
            "vector": [0.0, 1.0],
            "payload": _payload("b1", "alice", "Bob traveled to Lisbon and stayed near the harbor."),
        },
    ]
    embedder = _MappingEmbedder(
        lambda text: [0.0, 1.0]
        if ("bob" in text.casefold() and "alice" not in text.casefold())
        else [1.0, 0.0]
    )
    retriever = _retriever(_VectorQdrant(points), embedder, top_k_qdrant=10)
    results = retriever.retrieve(
        "What did Alice buy and where did Bob travel?",
        "alice",
        k=2,
        search_mode=SearchMode.VECTOR_ONLY,
        enable_reranking=False,
    )
    ids = [result.memory.id for result in results]
    assert "a1" in ids
    # b1 is only discoverable through the independent Bob sub-query vector.
    assert "b1" in ids
    assert len(embedder.query_texts) >= 2
    assert any("Bob" in text and "Alice" not in text for text in embedder.query_texts)
    bob = next(result for result in results if result.memory.id == "b1")
    assert bob.breakdown["subquery_matches"]
    assert "subquery:2" in bob.breakdown["subquery_matches"]
    assert retriever.last_subquery_fusion["arms"] >= 2
    assert retriever.last_subquery_fusion["new_candidates"] >= 1


def test_entity_conditioned_second_hop_resolves_candidate_alias():
    points = [
        {
            "id": "e1",
            "collection": "facts",
            "vector": [1.0, 0.0],
            "payload": _payload("e1", "alice", "Alice Smith traveled to Lisbon last spring."),
        },
        {
            "id": "e2",
            "collection": "facts",
            "vector": [0.0, 1.0],
            "payload": _payload("e2", "alice", "Lisbon harbor ferry schedule for Alice Smith."),
        },
    ]
    embedder = _MappingEmbedder(
        lambda text: [0.0, 1.0] if "alice smith" in text.casefold() else [1.0, 0.0]
    )
    retriever = _retriever(_VectorQdrant(points), embedder, top_k_qdrant=10)
    results = retriever.retrieve(
        "Compare both: where did she travel and what did Alice write?",
        "alice",
        k=2,
        search_mode=SearchMode.VECTOR_ONLY,
        enable_reranking=False,
    )
    assert any("alice smith" in text.casefold() for text in embedder.query_texts)
    assert retriever.last_subquery_fusion["second_hop_aliases"]
    ids = {result.memory.id for result in results}
    assert "e1" in ids and "e2" in ids
    alias_hits = [
        result
        for result in results
        if "alias:Alice Smith" in (result.breakdown.get("subquery_matches") or [])
    ]
    assert alias_hits


def test_alias_boost_and_evidence_aware_diversity_in_production_results():
    long_a = "Alice bought a bright blue kite in the central park today!"
    long_b = long_a[:-1]  # near-duplicate prefix (len ratio >= 0.98)
    points = [
        {
            "id": "d1",
            "collection": "facts",
            "vector": [0.5, 0.0],
            "payload": _payload("d1", "alice", "Alice Smith works in Raleigh."),
        },
        {
            "id": "d2",
            "collection": "facts",
            "vector": [0.5, 0.0],
            "payload": _payload("d2", "alice", "Alice works in Boston."),
        },
        {
            "id": "dup1",
            "collection": "facts",
            "vector": [0.8, 0.0],
            "payload": _payload("dup1", "alice", long_a, session_id="s1"),
        },
        {
            "id": "dup2",
            "collection": "facts",
            "vector": [0.8, 0.0],
            "payload": _payload("dup2", "alice", long_b, session_id="s2"),
        },
        {
            "id": "other",
            "collection": "facts",
            "vector": [0.8, 0.0],
            "payload": _payload("other", "alice", "Alice visited the science museum on Sunday.", session_id="s3"),
        },
    ]
    embedder = _MappingEmbedder(lambda _text: [1.0, 0.0])
    qdrant = _VectorQdrant(points, score_scale=0.8)
    retriever = _retriever(
        qdrant,
        embedder,
        top_k_qdrant=10,
        evidence_diversity_threshold=0.98,
    )
    results = retriever.retrieve(
        "Compare both sessions: where is Alice job?",
        "alice",
        k=4,
        search_mode=SearchMode.VECTOR_ONLY,
        enable_reranking=False,
    )
    by_id = {result.memory.id: result for result in results}
    # Alias-resolved evidence gets a bounded boost and audit fields.
    assert "d1" in by_id and "d2" in by_id
    assert by_id["d1"].breakdown["entity_alias_bonus"] > 0
    assert by_id["d2"].breakdown["entity_alias_bonus"] == 0
    assert by_id["d1"].breakdown["entity_aliases"]["Alice"] == "Alice Smith"
    assert by_id["d1"].score > by_id["d2"].score

    # Near-duplicate evidence across sessions is suppressed by production
    # evidence-aware diversity while distinct evidence remains.
    assert "dup1" in by_id or "dup2" in by_id
    assert not ({"dup1", "dup2"} <= set(by_id))
    assert "other" in by_id


def test_packaged_calibration_artifact_is_actual_held_out_scifact():
    import json
    from pathlib import Path

    from hippocampai.retrieval.calibration import (
        FEATURE_NAMES,
        default_pre_rerank_calibrator,
    )

    artifact = default_pre_rerank_calibrator().artifact
    assert artifact is not None
    assert artifact.feature_names == FEATURE_NAMES
    assert 0.0 < artifact.threshold < 1.0
    provenance = artifact.provenance
    assert "SciFact" in str(provenance.get("dataset"))
    assert "actual" in str(provenance.get("dataset"))
    assert "held_out" in (provenance.get("split") or {})
    assert "threshold_selection" in provenance
    assert provenance.get("threshold_selection", {}).get("precision", 0.0) >= 0.95
    assert artifact.validation.get("count", 0) >= 4
    assert artifact.validation.get("brier", 1.0) < 0.2
    assert artifact.validation.get("ece", 1.0) <= 1.0
    # Packaged bench copy matches the runtime artifact byte-for-byte.
    bench_path = (
        Path(__file__).resolve().parents[1]
        / "bench/calibration/pre_rerank_calibration.json"
    )
    assert json.loads(bench_path.read_text()) == artifact.to_dict()


def test_multi_span_preferred_ranges_and_context_assembler_packing():
    text = "\n".join(
        [
            "alice: ordinary garden notes about tomatoes.",
            "alice: the lighthouse launch code North-Star-42 is for the harbor.",
            "alice: harbor ferry schedule changed on Monday.",
            "bob: unrelated grocery list for Tuesday.",
        ]
    )
    hierarchy = build_hierarchy_metadata("mem-multi", text, "alice", "s1")
    nodes = hierarchy["nodes"]
    spans = [
        {"span_id": "span-a", "char_start": nodes[0]["char_start"], "char_end": nodes[0]["char_end"]},
        {"span_id": "span-b", "char_start": nodes[1]["char_start"], "char_end": nodes[1]["char_end"]},
        {"span_id": "span-d", "char_start": nodes[3]["char_start"], "char_end": nodes[3]["char_end"]},
    ]
    # Deliberately mismatched hierarchy node ids: exact ranges are authoritative.
    selection = select_hierarchy_excerpt(
        {"text": text, "hierarchy": hierarchy},
        "lighthouse harbor launch code",
        240,
        preferred_span_ids=["not-a-real-node"],
        preferred_span_ranges=spans,
    )
    assert selection is not None
    excerpt, provenance = selection
    assert "lighthouse" in excerpt and "North-Star-42" in excerpt
    assert "grocery list" in excerpt
    assert "\n...\n" in excerpt
    assert provenance["span_count"] == 3
    assert provenance["multi_span_joined"] is True
    assert len(provenance["char_ranges"]) == 3
    for start, end in provenance["char_ranges"]:
        assert text[start:end] in excerpt

    memory = Memory(
        id="mem-multi",
        text=text,
        user_id="alice",
        session_id="s1",
        type=MemoryType.FACT,
        hierarchy=hierarchy,
        created_at=datetime.now(timezone.utc),
    )
    assembler = ContextAssembler(client=object())
    item = assembler._try_span_excerpt(
        memory,
        available_tokens=70,
        query="Where is the lighthouse harbor launch code?",
        relevance_score=0.9,
        score_breakdown={"span_evidence": spans},
    )
    assert item is not None
    assert item.excerpted is True
    assert item.token_count <= 70
    assert item.metadata["span_count"] >= 2
    assert item.metadata["multi_span_joined"] is True
    assert item.provenance["char_ranges"]
    assert "North-Star-42" in item.text
