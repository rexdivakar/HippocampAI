"""Phase 37 P1 retrieval intelligence: decomposition, temporal/update/selective budgets."""

from __future__ import annotations

import numpy as np
import pytest

from hippocampai.models.search import SearchMode
from hippocampai.retrieval.query_plan import (
    analyze_query,
    choose_evidence_aware_order,
    resolve_entity_aliases,
    temporal_match_score,
)
from hippocampai.retrieval.retriever import HybridRetriever

pytestmark = pytest.mark.unit


class _Qdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self, points=None):
        self.points = points or []
        self.search_calls = []

    def search(self, collection_name, vector, limit=100, filters=None, with_payload=True):
        self.search_calls.append((collection_name, limit))
        user_id = (filters or {}).get("user_id")
        rows = [
            {"id": p["id"], "score": 0.9, "payload": p["payload"]}
            for p in self.points
            if p["collection"] == collection_name and p["payload"].get("user_id") == user_id
        ]
        return rows[:limit]

    def get_many(self, collection_name, ids):
        wanted = set(ids)
        return [
            {"id": p["id"], "payload": p["payload"]}
            for p in self.points
            if p["collection"] == collection_name and p["id"] in wanted
        ]

    def scroll_all(self, collection_name, filters=None, page_size=1000, max_points=None):
        return []

    def is_collection_empty(self, collection_name):
        return False


class _Embedder:
    def __init__(self):
        self.query_texts = []

    def encode_single(self, text):
        self.query_texts.append(text)
        return np.array([0.1, 0.2], dtype=np.float32)


class _Reranker:
    def rerank(self, query, candidates, top_k=20):
        return [(doc_id, text, score, 0.0) for doc_id, text, score in candidates][:top_k]


def _payload(doc_id, user_id, text, **overrides):
    payload = {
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
    payload.update(overrides)
    return payload


def _retriever(qdrant=None, reranker=None, embedder=None):
    return HybridRetriever(
        qdrant_store=qdrant or _Qdrant(),
        embedder=embedder or _Embedder(),
        reranker=reranker or _Reranker(),
        calibration_path="/nonexistent-calibration.json",
        rerank_gating=False,
    )


def test_query_plan_decomposes_multi_hop_entities_and_temporal_cues():
    plan = analyze_query(
        "Compare both sessions: what did Alice buy and then where did Bob travel yesterday?"
    )
    assert plan.comparison is True and plan.multi_hop is True
    assert len(plan.subqueries) >= 2
    assert "Alice" in plan.entities and "Bob" in plan.entities
    assert "yesterday" in plan.temporal_terms
    assert plan.requires_deeper_rerank is True
    assert "Alice" in plan.lexical_query

    simple = analyze_query("Where does Alice live?")
    assert simple.subqueries == ["Where does Alice live?"]
    assert simple.multi_hop is False
    assert simple.requires_deeper_rerank is False

    update = analyze_query("Where does Alice currently work?")
    assert update.knowledge_update is True
    assert update.temporal_terms
    # Update queries use recency weighting rather than global deeper reranking.
    assert update.requires_deeper_rerank is False

    # Conjunctive decomposition expands lexical search but keeps balanced depth
    # so non-comparison queries cannot inflate the P95 rerank tail.
    conjunctive = analyze_query("What did Alice buy and where did Bob travel?")
    assert conjunctive.multi_hop is True
    assert len(conjunctive.subqueries) > 1
    assert conjunctive.comparison is False
    assert conjunctive.requires_deeper_rerank is False


def test_alias_resolution_temporal_score_and_evidence_diversity():
    resolved = resolve_entity_aliases(
        ["Caroline", "Bob"],
        ["Caroline Smith went to the harbor.", "Bob Jones painted a mural."],
    )
    assert resolved["Caroline"] == "Caroline Smith"
    assert resolved["Bob"] == "Bob Jones"
    assert temporal_match_score(["yesterday", "May 2023"], "Alice left yesterday in May 2023") == 1.0
    assert temporal_match_score(["yesterday"], "unrelated note") == 0.0
    ranked = [
        ("a1", "same fact text", 1.0),
        ("a2", "same fact text", 0.9),  # exact duplicate dropped
        ("b1", "different fact", 0.8),
        ("c1", "another session fact", 0.7),
    ]
    ordered = choose_evidence_aware_order(
        ranked,
        max_per_session=1,
        session_by_id={"a1": "s1", "a2": "s1", "b1": "s1", "c1": "s2"},
    )
    assert [doc_id for doc_id, _text, _score in ordered] == ["a1", "c1", "b1"]


def test_selective_profile_budget_only_expands_conjunctive_multi_entity_queries():
    retriever = _retriever()
    simple = analyze_query("Where does Alice live?")
    assert retriever._profile_budget(20, "balanced", simple) == (80, 20, 0)
    multi = analyze_query(
        "Compare both sessions: what did Alice buy and then where did Bob travel?"
    )
    candidate_limit, pairs, escalation = retriever._profile_budget(20, "balanced", multi)
    assert candidate_limit == 80
    assert pairs == 60
    assert escalation == 0
    # Explicit lower configured cap still bounds selective depth.
    capped = HybridRetriever(
        qdrant_store=_Qdrant(),
        embedder=_Embedder(),
        reranker=_Reranker(),
        rerank_max_candidates=25,
        calibration_path="/nonexistent-calibration.json",
    )
    assert capped._profile_budget(20, "balanced", multi)[1] == min(25, 60)


def test_retriever_exposes_query_plan_lexical_expansion_and_temporal_bonus():
    points = [
        {
            "id": "d1",
            "collection": "facts",
            "payload": _payload("d1", "alice", "Alice went to the harbor in May 2023."),
        },
        {
            "id": "d2",
            "collection": "facts",
            "payload": _payload("d2", "alice", "Alice discussed an old garden plan."),
        },
    ]
    embedder = _Embedder()
    retriever = _retriever(qdrant=_Qdrant(points), embedder=embedder)
    results = retriever.retrieve(
        "What did Alice do in May 2023 and where did Bob travel in May 2023?",
        "alice",
        k=2,
        enable_reranking=False,
    )
    assert results
    breakdown = results[0].breakdown
    assert breakdown["query_plan"]["multi_hop"] is True
    assert len(breakdown["query_plan"]["subqueries"]) >= 2
    # Multi-hop dense query embedding uses the decomposed lexical plan.
    assert embedder.query_texts and len(embedder.query_texts[0]) >= len(
        "What did Alice do in May 2023 and where did Bob travel in May 2023?"
    )
    temporal = [r for r in results if r.memory.id == "d1"][0]
    non_temporal = [r for r in results if r.memory.id == "d2"][0]
    assert temporal.breakdown["temporal_bonus"] > 0
    assert non_temporal.breakdown["temporal_bonus"] == 0

    # Knowledge-update query carries the update flag/recency weight path.
    retriever2 = _retriever(qdrant=_Qdrant(points[:1]), embedder=_Embedder())
    updated = retriever2.retrieve("Where does Alice work currently?", "alice", k=1)
    assert updated[0].breakdown["query_plan"]["knowledge_update"] is True


def test_search_collection_passes_expanded_lexical_query_to_persistent_store():
    class _Lexical:
        def __init__(self):
            self.queries = []

        def search(self, user_id, collection, query, *, top_k=100, identifiers=None):
            self.queries.append(query)
            return []

    retriever = _retriever()
    lexical = _Lexical()
    retriever._lexical_store = lexical  # type: ignore[assignment]
    rows = retriever._search_collection(
        "facts",
        "original query",
        None,
        {"user_id": "alice"},
        SearchMode.KEYWORD_ONLY,
        candidate_limit=5,
        identifiers=[],
        lexical_query="original query and extra entity clause",
    )
    assert rows == []
    assert lexical.queries == ["original query and extra entity clause"]


def test_span_vector_index_searches_child_spans_with_tenant_offsets_multi_span_and_delete(
    tmp_path,
):
    from hippocampai.hierarchy import build_hierarchy_metadata
    from hippocampai.hierarchy.span_index import SpanVectorIndex

    text = "\n".join(
        [
            "alice: ordinary garden notes about tomatoes.",
            "alice: the lighthouse launch code North-Star-42 is for the harbor.",
            "bob: harbor ferry schedule changed on Monday.",
        ]
    )
    hierarchy = build_hierarchy_metadata("mem-1", text, "alice", "s9")

    def embed(piece: str) -> np.ndarray:
        lowered = piece.casefold()
        if "lighthouse" in lowered or "harbor" in lowered:
            return np.array([1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0], dtype=np.float32)

    index = SpanVectorIndex(str(tmp_path / "spans.db"))
    written = index.upsert_memory_spans(
        "alice", "facts", "mem-1", text, hierarchy, embed
    )
    assert written == 3
    assert index.search("bob", "facts", [1.0, 0.0]) == []
    parents = index.search_parent_spans(
        "alice", "facts", [1.0, 0.0], top_k_parents=3, max_spans_per_parent=2
    )
    assert len(parents) == 1
    parent = parents[0]
    assert parent["memory_id"] == "mem-1"
    assert parent["root_node_id"] == "memory:mem-1"
    assert len(parent["spans"]) == 2  # multi-span evidence, not only top-1
    assert parent["spans"][0]["span_index"] == 1
    assert parent["spans"][1]["span_index"] == 2
    for span in parent["spans"]:
        piece = text[span["char_start"] : span["char_end"]]
        assert span["offset_unit"] == "character"
        assert span["text_sha256"] == __import__("hashlib").sha256(
            piece.encode("utf-8")
        ).hexdigest()
        assert "harbor" in piece
    assert parent["spans"][0]["span_id"] == hierarchy["nodes"][1]["node_id"]

    # Stale hierarchy cannot write mismatched offsets.
    stale = dict(hierarchy)
    assert (
        index.upsert_memory_spans(
            "alice", "facts", "mem-1", text + " changed", stale, embed
        )
        == 0
    )
    assert index.search("alice", "facts", [1.0, 0.0])[0].memory_id == "mem-1"

    # Update replaces spans; deletion removes all derived child vectors.
    short_text = "alice: only one lighthouse note."
    short_hierarchy = build_hierarchy_metadata("mem-1", short_text, "alice", "s9")
    assert index.upsert_memory_spans("alice", "facts", "mem-1", short_text, short_hierarchy, embed) == 1
    hits = index.search("alice", "facts", [1.0, 0.0])
    assert len(hits) == 1 and hits[0].char_end == len(short_text)
    assert index.delete_memory("alice", "mem-1", "facts") == 1
    assert index.search("alice", "facts", [1.0, 0.0]) == []
    index.close()


def test_lexical_fusion_prefers_stemmed_rare_term_over_common_token_double_count(
    tmp_path,
):
    from hippocampai.retrieval.lexical_store import PersistentLexicalStore

    store = PersistentLexicalStore(str(tmp_path / "lexical.db"))
    store.upsert("alice", "facts", "stem", "Caroline: Researching adoption agencies.", {"id": "stem"})
    for index in range(8):
        store.upsert(
            "alice",
            "facts",
            f"common-{index}",
            f"Caroline: casual hello number {index} about lunch.",
            {"id": f"common-{index}"},
        )
    results = store.search("alice", "facts", "What did Caroline research?", top_k=5)
    ids = [row["doc_id"] for row in results]
    assert "stem" in ids
    # Morphologically matched rare term ranks above common-token-only docs.
    assert ids.index("stem") <= 1
    # Exact identifiers still dominate through the explicit exact-match boost.
    store.upsert(
        "alice",
        "facts",
        "identifier",
        "Reference code is ZX-9182-Alpha for this note.",
        {"id": "identifier"},
    )
    identifier_results = store.search(
        "alice", "facts", "What is ZX-9182-Alpha?", top_k=3
    )
    assert identifier_results[0]["doc_id"] == "identifier"
    store.close()


def test_retriever_span_vectors_add_missing_parent_and_preferred_multi_span_excerpt(tmp_path):
    from hippocampai.hierarchy import build_hierarchy_metadata
    from hippocampai.hierarchy.span_index import SpanVectorIndex

    text = "\n".join(
        [
            "alice: ordinary garden notes about tomatoes.",
            "alice: the lighthouse launch code North-Star-42 is for the harbor.",
            "alice: harbor ferry schedule changed on Monday.",
        ]
    )
    hierarchy = build_hierarchy_metadata("mem-span", text, "alice", "s1")
    payload = _payload("mem-span", "alice", text, session_id="s1", hierarchy=hierarchy)

    class _SpanQdrant:
        collection_facts = "facts"
        collection_prefs = "prefs"

        def __init__(self):
            self.get_many_calls = 0

        def search(self, collection_name, vector, limit=100, filters=None, with_payload=True):
            return []

        def get_many(self, collection_name, ids):
            self.get_many_calls += 1
            if collection_name == "facts" and "mem-span" in ids:
                return [{"id": "mem-span", "payload": payload}]
            return []

        def scroll_all(self, collection_name, filters=None, page_size=1000, max_points=None):
            return []

        def is_collection_empty(self, collection_name):
            return False

    class _SpanEmbedder:
        def encode(self, texts):
            return [
                np.array(
                    [1.0, 0.0] if ("lighthouse" in text.casefold() or "harbor" in text.casefold()) else [0.0, 1.0],
                    dtype=np.float32,
                )
                for text in texts
            ]

        def encode_single(self, text):
            return np.array([1.0, 0.0], dtype=np.float32)

    span_index = SpanVectorIndex(str(tmp_path / "spans.db"))
    qdrant = _SpanQdrant()
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_SpanEmbedder(),
        reranker=_Reranker(),
        calibration_path="/nonexistent-calibration.json",
        excerpt_max_chars=70,
        span_index=span_index,
    )
    retriever.add_to_corpus(
        "mem-span", text, "facts", user_id="alice", payload=payload
    )
    indexed = span_index.search("alice", "facts", [1.0, 0.0], top_k=5)
    assert len(indexed) == 3
    results = retriever.retrieve(
        "Where is the lighthouse harbor launch code?",
        "alice",
        k=1,
        search_mode=SearchMode.VECTOR_ONLY,
        enable_reranking=False,
    )
    assert qdrant.get_many_calls == 1
    assert len(results) == 1
    result = results[0]
    assert result.memory.id == "mem-span"
    # The returned excerpt selects the independently indexed child spans and
    # preserves exact source text (multi-span joined with a provenance gap).
    assert "lighthouse" in result.memory.text and "North-Star-42" in result.memory.text
    assert result.breakdown["span_evidence"]
    excerpt_meta = result.breakdown["hierarchy_excerpt"]
    assert excerpt_meta["selected_span_ids"]
    assert result.breakdown["excerpted"] is True
    assert len(result.memory.text) <= 70

    # Deleting the memory removes its derived span vectors.
    retriever.remove_from_corpus(["mem-span"], "facts", user_id="alice")
    assert span_index.search("alice", "facts", [1.0, 0.0], top_k=5) == []
    retriever.close_lexical_store()
