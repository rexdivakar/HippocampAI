"""Phase 31 retrieval quality, token efficiency and ingestion-speed regressions."""

from __future__ import annotations

import sqlite3
import threading
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest

from bench.eval.harness import EvalHarness
from hippocampai.config import Config
from hippocampai.models.search import SearchMode
from hippocampai.retrieval.lexical_store import PersistentLexicalStore
from hippocampai.retrieval.rerank import Reranker
from hippocampai.retrieval.retriever import HybridRetriever

pytestmark = pytest.mark.unit


def _payload(mid: str, text: str, session_id: str = "s1", **extra):
    created = extra.pop("created_at", "2025-05-01T00:00:00+00:00")
    return {
        "id": mid,
        "user_id": "alice",
        "text": text,
        "type": "fact",
        "session_id": session_id,
        "importance": 5.0,
        "confidence": 0.9,
        "tags": [],
        "created_at": created,
        "updated_at": created,
        "metadata": extra.pop("metadata", {}),
        "is_deleted": False,
        "is_archived": False,
        **extra,
    }


class _Qdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self, points: list[dict]) -> None:
        self.points = points
        self.by_id = {point["id"]: point for point in points}

    def search(self, collection_name, vector, limit=100, filters=None):
        return [
            {"id": p["id"], "score": float(p.get("score", 0.5)), "payload": p["payload"]}
            for p in self.points
            if p.get("collection", "facts") == collection_name
        ][:limit]

    def get_many(self, collection_name, ids):
        return [
            {"id": mid, "payload": self.by_id[mid]["payload"]}
            for mid in ids
            if mid in self.by_id and self.by_id[mid].get("collection", "facts") == collection_name
        ]

    def is_collection_empty(self, collection_name):
        return not any(p.get("collection", "facts") == collection_name for p in self.points)

    def scroll_all(self, collection_name, filters=None, page_size=1000):
        return [{"id": p["id"], "payload": p["payload"]} for p in self.points]


class _Embedder:
    def encode_single(self, text):
        return np.array([0.1, 0.2], dtype=np.float32)


class _NegativeTopReranker:
    """Return only the first two input candidates with very low rerank scores."""

    def __init__(self) -> None:
        self.candidates: list[tuple[str, str, float]] = []

    def rerank(self, query, candidates, top_k=20):
        self.candidates = list(candidates)
        return [
            (doc_id, text, score, -10.0) for doc_id, text, score in candidates[:2]
        ]


def test_preserved_rerank_tail_never_outranks_model_reranked_candidates():
    qdrant = _Qdrant(
        [
            {
                "id": "m1",
                "score": 0.999,
                "payload": _payload("m1", "alpha first candidate"),
            },
            {
                "id": "m2",
                "score": 0.998,
                "payload": _payload("m2", "alpha second candidate"),
            },
            {
                "id": "m3",
                "score": 0.997,
                "payload": _payload("m3", "alpha tail candidate"),
            },
            {
                "id": "m4",
                "score": 0.996,
                "payload": _payload("m4", "alpha tail four"),
            },
            {
                "id": "m5",
                "score": 0.995,
                "payload": _payload("m5", "alpha tail five"),
            },
        ]
    )
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_Embedder(),
        reranker=_NegativeTopReranker(),
        top_k_qdrant=10,
        top_k_final=10,
        rerank_gating=False,
    )
    results = retriever.retrieve(
        "alpha", "alice", k=5, search_mode=SearchMode.HYBRID, enable_reranking=True
    )
    assert len(results) == 5
    # Model-scored candidates stay ahead of the preserved fused tail even when
    # the cross-encoder logits are strongly negative; the tail only backfills.
    assert {r.memory.id for r in results[:2]} == {"m1", "m2"}
    assert all(results[i].breakdown["reranked"] for i in range(2))
    assert all(not results[i].breakdown["reranked"] for i in range(2, 5))
    assert all(results[i].breakdown["rerank"] == 0.0 for i in range(2, 5))


def test_non_multi_session_query_keeps_multiple_turns_from_same_session():
    qdrant = _Qdrant(
        [
            {
                "id": "a1",
                "score": 1.0,
                "payload": _payload("a1", "I moved from Sweden.", session_id="s1"),
            },
            {
                "id": "a2",
                "score": 0.95,
                "payload": _payload("a2", "Four years ago I left home.", session_id="s1"),
            },
            {
                "id": "b1",
                "score": 0.9,
                "payload": _payload("b1", "Unrelated session note.", session_id="s2"),
            },
        ]
    )
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_Embedder(),
        reranker=None,  # type: ignore[arg-type]
        top_k_qdrant=10,
        top_k_final=10,
    )
    results = retriever.retrieve(
        "Where did I move from?",
        "alice",
        k=2,
        search_mode=SearchMode.HYBRID,
        enable_reranking=False,
    )
    assert [r.memory.id for r in results] == ["a1", "a2"]


def test_dual_fts_tokenizers_support_exact_and_stemmed_terms(tmp_path):
    db = tmp_path / "lexical.db"
    store = PersistentLexicalStore(str(db), max_documents=20)
    store.upsert("alice", "facts", "m1", "Caroline is researching adoption agencies")
    store.upsert("alice", "facts", "m2", "Reference code INV-2026-0042", None)

    schema = {
        row[0]: row[1]
        for row in sqlite3.connect(db).execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' "
            "AND name IN ('lexical_fts', 'lexical_fts_stem')"
        )
    }
    assert "unicode61" in schema["lexical_fts"]
    assert "porter" in schema["lexical_fts_stem"]

    hits = store.search("alice", "facts", "research", top_k=5)
    assert hits and hits[0]["doc_id"] == "m1"
    stem_hits = store.search("alice", "facts", "researched", top_k=5)
    assert stem_hits and stem_hits[0]["doc_id"] == "m1"
    exact = store.search("alice", "facts", "INV-2026-0042", top_k=5)
    assert exact and exact[0]["doc_id"] == "m2"
    store.close()


def test_legacy_lexical_schema_self_heals_stemmed_index(tmp_path):
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE lexical_docs (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL, collection TEXT NOT NULL, doc_id TEXT NOT NULL,
            text TEXT NOT NULL, payload TEXT, updated_at TEXT NOT NULL,
            UNIQUE(user_id, collection, doc_id)
        );
        CREATE VIRTUAL TABLE lexical_fts USING fts5(
            text, content='lexical_docs', content_rowid='rowid', tokenize='unicode61'
        );
        CREATE TABLE lexical_identifiers (
            identifier TEXT NOT NULL, user_id TEXT NOT NULL, collection TEXT NOT NULL,
            doc_id TEXT NOT NULL, PRIMARY KEY(identifier, user_id, collection, doc_id)
        );
        CREATE TABLE lexical_sync_state (
            user_id TEXT PRIMARY KEY, applied_version INTEGER NOT NULL DEFAULT 0,
            initialized INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL
        );
        INSERT INTO lexical_docs(user_id, collection, doc_id, text, payload, updated_at)
            VALUES ('alice', 'facts', 'legacy1', 'Alice is researching telescopes', NULL,
                    '2026-01-01T00:00:00+00:00');
        INSERT INTO lexical_fts(rowid, text) VALUES (1, 'Alice is researching telescopes');
        """
    )
    conn.commit()
    conn.close()

    store = PersistentLexicalStore(str(db), max_documents=20)
    schema = {
        row[0]
        for row in sqlite3.connect(db).execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name='lexical_fts_stem'"
        )
    }
    assert schema == {"lexical_fts_stem"}
    hits = store.search("alice", "facts", "researched", top_k=5)
    assert hits and hits[0]["doc_id"] == "legacy1"
    store.close()


def test_query_aware_rerank_truncation_selects_late_answer_window():
    long_text = "\n".join(
        ["user: unrelated chatter " * 30]
        + ["user: Alice studied astronomy and astrophysics at Oxford."]
        + ["user: more unrelated chatter " * 30]
    )
    window = Reranker._truncate_for_query(
        "What did Alice study at Oxford?", long_text, max_chars=200
    )
    assert len(window) <= 200
    assert "astronomy" in window


def test_session_neighbor_boost_marks_adjacent_turn():
    qdrant = _Qdrant(
        [
            {
                "id": "t1",
                "score": 1.0,
                "payload": _payload(
                    "t1",
                    "Melanie ran a charity race last week.",
                    session_id="s1",
                    created_at="2025-05-01T00:00:00+00:00",
                ),
            },
            {
                "id": "t2",
                "score": 0.5,
                "payload": _payload(
                    "t2",
                    "I realized self-care matters after that.",
                    session_id="s1",
                    created_at="2025-05-01T00:00:01+00:00",
                ),
            },
            {
                "id": "t3",
                "score": 0.4,
                "payload": _payload(
                    "t3",
                    "Different session unrelated.",
                    session_id="s2",
                    created_at="2025-05-01T00:00:02+00:00",
                ),
            },
        ]
    )
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_Embedder(),
        reranker=None,  # type: ignore[arg-type]
        top_k_qdrant=10,
        top_k_final=10,
        session_neighbor_boost=0.2,
    )
    results = retriever.retrieve(
        "charity race", "alice", k=3, search_mode=SearchMode.HYBRID, enable_reranking=False
    )
    boosted = {r.memory.id: r.breakdown.get("neighbor_boost") for r in results}
    assert boosted.get("t2", 0) > 0


def test_long_memory_recall_returns_bounded_query_relevant_excerpt():
    relevant = "Alice studied astronomy at Oxford."
    filler = "This is unrelated conversation filler about the weather. " * 120
    text = filler + relevant
    qdrant = _Qdrant(
        [
            {
                "id": "long1",
                "score": 1.0,
                "payload": _payload("long1", text),
            }
        ]
    )
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_Embedder(),
        reranker=None,  # type: ignore[arg-type]
        top_k_qdrant=10,
        top_k_final=10,
        excerpt_max_chars=300,
    )
    results = retriever.retrieve(
        "What did Alice study at Oxford?",
        "alice",
        k=1,
        search_mode=SearchMode.HYBRID,
        enable_reranking=False,
    )
    assert results
    result = results[0]
    assert result.memory.id == "long1"
    assert len(result.memory.text) <= 300
    assert "astronomy" in result.memory.text
    assert result.breakdown["excerpted"] is True
    assert result.breakdown["original_text_chars"] == len(text)


def test_harness_context_token_count_prefers_actual_tokenizer():
    class _Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return [1] * len(text.split())

    class _Client:
        embedder = SimpleNamespace(model=SimpleNamespace(tokenizer=_Tokenizer()))

    harness = EvalHarness(_Client(), judge=None, engine_name="fake")
    assert harness._count_context_tokens("one two three") == 3
    fallback = EvalHarness(object(), judge=None, engine_name="fake")
    assert fallback._count_context_tokens("abcdefgh") == 2


def test_config_quality_defaults_prioritize_reranking_and_efficient_ingest():
    config = Config(_env_file=None)
    assert config.weight_rerank > config.weight_sim
    assert config.rerank_gating is False
    assert config.embed_batch_size == 128
    assert config.embed_max_seq_length == 128
    assert config.retrieval_search_workers == 2
    assert config.retrieval_excerpt_max_chars == 1800
    assert config.graph_extraction_max_chars == 1000
    # Existing graph/feedback defaults remain intact for compatibility.
    assert config.weight_graph == pytest.approx(0.15)
    assert config.weight_feedback == pytest.approx(0.1)


def test_qdrant_search_filter_cache_reuses_filter_for_same_tenant_scope():
    from hippocampai.vector.qdrant_store import QdrantStore

    captured = []

    class _FakeClient:
        def query_points(self, **kwargs):
            captured.append(kwargs["query_filter"])
            return SimpleNamespace(points=[])

    store = QdrantStore.__new__(QdrantStore)
    store.client = _FakeClient()
    store.ef_search = 0
    store._search_filter_cache = OrderedDict()
    store._search_filter_lock = threading.RLock()
    store.search("facts", np.array([0.1, 0.2], dtype=np.float32), filters={"user_id": "alice"})
    store.search("facts", np.array([0.1, 0.2], dtype=np.float32), filters={"user_id": "alice"})
    store.search("facts", np.array([0.1, 0.2], dtype=np.float32), filters={"user_id": "bob"})
    assert captured[0] is captured[1]
    assert captured[2] is not captured[0]
