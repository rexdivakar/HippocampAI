"""Phase 89 multi-hop retrieval, decomposition and entity-grounding tests."""

from __future__ import annotations

import numpy as np
import pytest

from hippocampai.config import Config
from hippocampai.models.search import SearchMode
from hippocampai.retrieval.lexical_store import PersistentLexicalStore
from hippocampai.retrieval.query_plan import analyze_query
from hippocampai.retrieval.rerank import RerankTimeoutError
from hippocampai.retrieval.retriever import HybridRetriever

pytestmark = pytest.mark.unit


def _payload(doc_id: str, user_id: str, text: str, session_id: str = "s1"):
    return {
        "id": doc_id,
        "user_id": user_id,
        "text": text,
        "type": "fact",
        "session_id": session_id,
        "importance": 5.0,
        "confidence": 0.9,
        "tags": [],
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
        "metadata": {},
        "is_deleted": False,
        "is_archived": False,
    }


class _FakeQdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self, rows):
        self.rows = rows

    def search(self, collection_name, vector, limit=100, filters=None, with_payload=True):
        vec = np.asarray(vector, dtype=np.float32)
        return [
            {"id": row["id"], "score": row["score"], "payload": row["payload"]}
            for row in self.rows
            if row["collection"] == collection_name
            and (row.get("vector") is None or np.allclose(vec, row["vector"]))
        ][:limit]

    def get_many(self, collection_name, ids):
        wanted = set(ids)
        return [
            {"id": row["id"], "payload": row["payload"]}
            for row in self.rows
            if row["collection"] == collection_name and row["id"] in wanted
        ]

    def scroll_all(self, collection_name, filters=None, page_size=1000, max_points=None):
        return []

    def is_collection_empty(self, collection_name):
        return False


class _Embedder:
    def __init__(self, mapping=None):
        self.query_texts: list[str] = []
        self.batch_texts: list[str] = []
        self.batch_calls = 0
        self.single_calls = 0
        self.mapping = mapping or {}

    def _vector(self, text):
        if text in self.mapping:
            return np.asarray(self.mapping[text], dtype=np.float32)
        return np.array([0.5, 0.5], dtype=np.float32)

    def encode_single(self, text):
        self.single_calls += 1
        self.query_texts.append(text)
        return self._vector(text)

    def encode(self, texts):
        self.batch_calls += 1
        self.query_texts.extend(texts)
        self.batch_texts.extend(texts)
        return np.stack([self._vector(text) for text in texts])


class _Reranker:
    def __init__(self, score: float = 1.0):
        self.score = score
        self.calls: list[int] = []
        self.candidate_ids: list[list[str]] = []

    def rerank_with_budget(self, query, candidates, top_k=20, **kwargs):
        self.calls.append(len(candidates))
        self.candidate_ids.append([item[0] for item in candidates[:top_k]])
        return [
            (doc_id, text, score, self.score) for doc_id, text, score in candidates[:top_k]
        ]

    def rerank(self, query, candidates, top_k=20):
        self.calls.append(len(candidates))
        self.candidate_ids.append([item[0] for item in candidates[:top_k]])
        return [
            (doc_id, text, score, self.score) for doc_id, text, score in candidates[:top_k]
        ]


def test_temporal_chain_query_decomposes_generically_without_harming_simple_queries():
    chained = analyze_query(
        "What did Alice do after she moved to Lisbon?", include_temporal_chain=True
    )
    assert chained.multi_hop is True
    assert chained.temporal_chain is True
    assert chained.subqueries[0] == "What did Alice do after she moved to Lisbon?"
    joined = " | ".join(chained.subqueries)
    assert "What did Alice do" in joined
    assert "she moved to Lisbon" in joined
    assert "Alice" in chained.entities
    assert chained.has_pronouns is True

    simple = analyze_query("Where does Alice live?")
    assert simple.multi_hop is False
    assert simple.temporal_chain is False
    assert simple.subqueries == ["Where does Alice live?"]

    # Leading "when" is a question word, not a chain connector.
    single_when = analyze_query("When did Alice move to Lisbon?")
    assert single_when.subqueries == ["When did Alice move to Lisbon?"]
    assert single_when.temporal_chain is False


def test_pronoun_subquery_variants_are_grounded_with_query_entity():
    qdrant = _FakeQdrant([])
    embedder = _Embedder()
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=embedder,
        reranker=_Reranker(),
        lexical_db_path=None,
        calibration_path="/nonexistent.json",
        rerank_gating=False,
        multi_hop_temporal_expansion=True,
    )
    retriever.retrieve(
        "What did Alice do after she moved to Lisbon?",
        "alice",
        k=2,
        search_mode=SearchMode.HYBRID,
        enable_reranking=False,
    )
    assert "Alice moved to Lisbon" in embedder.batch_texts
    assert "she moved to Lisbon" not in embedder.batch_texts


def test_temporal_aspect_variant_retrieves_complementary_second_hop_evidence():
    main_vector = [1.0, 0.0]
    second_vector = [0.0, 1.0]
    rows = [
        {
            "id": "move",
            "collection": "facts",
            "score": 0.9,
            "vector": main_vector,
            "payload": _payload("move", "alice", "Alice moved to Lisbon."),
        },
        {
            "id": "bakery",
            "collection": "facts",
            "score": 0.9,
            "vector": second_vector,
            "payload": _payload("bakery", "alice", "Alice opened a bakery."),
        },
    ]
    embedder = _Embedder(
        mapping={
            "What did Alice do after she moved to Lisbon?": main_vector,
            "What did Alice do": main_vector,
            "Alice moved to Lisbon": second_vector,
        }
    )
    retriever = HybridRetriever(
        qdrant_store=_FakeQdrant(rows),
        embedder=embedder,
        reranker=_Reranker(score=2.0),
        lexical_db_path=None,
        calibration_path="/nonexistent.json",
        rerank_gating=False,
        multi_hop_temporal_expansion=True,
    )
    results = retriever.retrieve(
        "What did Alice do after she moved to Lisbon?",
        "alice",
        k=2,
        search_mode=SearchMode.VECTOR_ONLY,
        enable_reranking=True,
    )
    ids = {result.memory.id for result in results}
    assert "move" in ids and "bakery" in ids
    assert retriever.last_subquery_fusion["new_candidates"] >= 1
    assert any("subquery:" in label for label in retriever.last_subquery_fusion["variants"])


def test_multi_hop_beam_neighbor_expansion_pulls_adjacent_turn_evidence(tmp_path):
    db_path = str(tmp_path / "lexical.db")
    store = PersistentLexicalStore(db_path, cache_kib=256)
    docs = [
        ("t1", "Alice moved to Lisbon in May 2023.", _payload("t1", "alice", "Alice moved", "s1")),
        (
            "t2",
            "Alice opened a bakery after arriving in Lisbon.",
            _payload("t2", "alice", "Alice opened bakery", "s1"),
        ),
        ("t3", "Unrelated turn about weather.", _payload("t3", "alice", "weather", "s1")),
    ]
    store.upsert_many("alice", "facts", docs)
    store.mark_synced("alice", applied_version=1, initialized=True)
    rows = [
        {
            "id": "t1",
            "collection": "facts",
            "score": 0.95,
            "payload": _payload("t1", "alice", "Alice moved to Lisbon in May 2023.", "s1"),
        }
    ]
    retriever = HybridRetriever(
        qdrant_store=_FakeQdrant(rows),
        embedder=_Embedder(),
        reranker=_Reranker(),
        lexical_db_path=None,
        calibration_path="/nonexistent.json",
        rerank_gating=False,
        session_neighbor_candidates=True,
        multi_hop_temporal_expansion=True,
    )
    retriever._lexical_store = store
    expanded = []
    original = retriever._expand_session_neighbor_candidates

    def spy(all_candidates, filters, collections, **kwargs):
        expanded.append(kwargs.get("anchor_limit"))
        return original(all_candidates, filters, collections, **kwargs)

    retriever._expand_session_neighbor_candidates = spy  # type: ignore[method-assign]
    results = retriever.retrieve(
        "What did Alice do after she moved to Lisbon?",
        "alice",
        k=3,
        search_mode=SearchMode.HYBRID,
        enable_reranking=False,
    )
    assert expanded == [4]
    ids = {result.memory.id for result in results}
    assert "t1" in ids and "t2" in ids


def test_multihop_expansion_config_defaults_are_opt_in(monkeypatch):
    default = Config(_env_file=None)
    assert default.multi_hop_temporal_expansion is False
    assert default.retrieval_session_neighbor_candidates is False
    monkeypatch.setenv("MULTI_HOP_TEMPORAL_EXPANSION", "true")
    monkeypatch.setenv("RETRIEVAL_SESSION_NEIGHBOR_CANDIDATES", "true")
    enabled = Config(_env_file=None)
    assert enabled.multi_hop_temporal_expansion is True
    assert enabled.retrieval_session_neighbor_candidates is True


def test_rerank_timeout_falls_back_to_fused_order_without_dropping_evidence():
    rows = [
        {
            "id": f"m{i}",
            "collection": "facts",
            "score": 0.9 - i * 0.01,
            "payload": _payload(f"m{i}", "alice", f"fact number {i} about Alice"),
        }
        for i in range(20)
    ]

    class _TimeoutReranker:
        def rerank_with_budget(self, *args, **kwargs):
            raise RerankTimeoutError("deadline exceeded")

        def rerank(self, *args, **kwargs):
            raise RerankTimeoutError("deadline exceeded")

    retriever = HybridRetriever(
        qdrant_store=_FakeQdrant(rows),
        embedder=_Embedder(),
        reranker=_TimeoutReranker(),
        lexical_db_path=None,
        calibration_path="/nonexistent.json",
        rerank_gating=False,
    )
    results = retriever.retrieve(
        "What does Alice know?", "alice", k=5, search_mode=SearchMode.HYBRID
    )
    assert len(results) == 5
    assert results[0].breakdown["rerank_skipped"] == "deadline_timeout"
    assert results[0].memory.id == "m0"
