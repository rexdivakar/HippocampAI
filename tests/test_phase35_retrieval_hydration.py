"""Phase 35: payload hydration, lexical snapshot stripping and lazy hierarchy excerpts."""

from __future__ import annotations

import json
import sqlite3

import numpy as np
import pytest

from hippocampai.hierarchy import attach_hierarchy_metadata, build_hierarchy_metadata
from hippocampai.models.memory import Memory, MemoryType
from hippocampai.models.search import SearchMode
from hippocampai.retrieval.lexical_store import PersistentLexicalStore
from hippocampai.retrieval.retriever import HybridRetriever

pytestmark = pytest.mark.unit


def _payload(doc_id: str, user_id: str, text: str, **overrides) -> dict:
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
        "metadata": {"source": "test"},
        "is_deleted": False,
        "is_archived": False,
    }
    payload.update(overrides)
    return payload


def test_lexical_snapshot_strips_hierarchy_and_migrates_existing_rows(tmp_path):
    store = PersistentLexicalStore(str(tmp_path / "lexical.db"))
    text = "alice: the lighthouse launch code is North-Star-42.\nbob: noted."
    hierarchy = build_hierarchy_metadata("m1", text, "alice", "s1")
    payload = _payload("m1", "alice", text, hierarchy=hierarchy, metadata={"keep": True})
    store.upsert("alice", "facts", "m1", text, payload)

    hits = store.search("alice", "facts", "lighthouse", top_k=5)
    assert hits and hits[0]["doc_id"] == "m1"
    assert "hierarchy" not in hits[0]["payload"]
    assert hits[0]["payload"]["metadata"] == {"keep": True}
    stored = store.get_payload_many("alice", "facts", ["m1"])
    assert "hierarchy" not in stored["m1"]
    assert stored["m1"]["text"] == text

    # Simulate a legacy lexical snapshot row that still embeds the descriptor.
    raw = dict(payload)
    with store._lock:
        store._conn.execute(
            "UPDATE lexical_docs SET payload = ? WHERE doc_id = ?",
            (json.dumps(raw), "m1"),
        )
        store._conn.commit()
    assert store.migrate_snapshot_payloads() == 1
    assert store.migrate_snapshot_payloads() == 0
    with store._lock:
        row = store._conn.execute(
            "SELECT payload FROM lexical_docs WHERE doc_id = ?", ("m1",)
        ).fetchone()
    assert row is not None
    parsed = json.loads(row["payload"])
    assert "hierarchy" not in parsed
    assert parsed["metadata"] == {"keep": True}
    compacted = store.compact()
    assert compacted["payloads_migrated"] == 0
    store.close()


class _HydratingQdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self, points: dict[str, dict]) -> None:
        self.points = points
        self.search_with_payload: list[object] = []
        self.get_many_calls: list[tuple[str, list[str]]] = []

    def search(self, collection_name, vector, limit=100, filters=None, with_payload=True):
        self.search_with_payload.append(with_payload)
        if collection_name != self.collection_facts:
            return []
        rows = [
            {
                "id": doc_id,
                "score": 1.0,
                "payload": payload if with_payload else None,
            }
            for doc_id, payload in self.points.items()
        ]
        return rows[:limit]

    def get_many(self, collection_name, ids):
        self.get_many_calls.append((collection_name, list(ids)))
        if collection_name != self.collection_facts:
            return []
        return [
            {"id": doc_id, "payload": dict(payload)}
            for doc_id, payload in self.points.items()
            if doc_id in set(ids)
        ]

    def scroll_all(self, collection_name, filters=None, page_size=1000, max_points=None):
        return []


class _Embedder:
    def encode_single(self, text):
        return np.array([0.1, 0.2], dtype=np.float32)


class _RecordingReranker:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def rerank(self, query, candidates, top_k=20):
        return [
            (doc_id, text, score, float(len(candidates) - index))
            for index, (doc_id, text, score) in enumerate(candidates)
        ][:top_k]

    def rerank_with_budget(
        self,
        query,
        candidates,
        top_k=20,
        *,
        deadline=None,
        max_pairs=None,
        max_pair_tokens=None,
        queue_timeout_ms=None,
    ):
        self.calls.append({"ids": [item[0] for item in candidates], "max_pairs": max_pairs})
        return [
            (doc_id, text, score, float(len(candidates) - index))
            for index, (doc_id, text, score) in enumerate(candidates)
        ][:top_k]


def test_retriever_skips_vector_payloads_and_uses_deterministic_span_excerpts(
    tmp_path,
):
    lines = [
        "alice: We talked about the weather and gardening all afternoon.",
        "bob: The tomatoes in the backyard are growing quickly this year.",
        "alice: I also fixed the old wooden fence beside the kitchen.",
        "alice: The lighthouse launch code is North-Star-42 for the harbor.",
        "bob: Let us meet at the library tomorrow morning to review notes.",
    ]
    long_text = "\n".join(lines)
    memory = Memory(
        id="long-mem",
        text=long_text,
        user_id="alice",
        type=MemoryType.FACT,
        session_id="s9",
        created_at="2025-05-01T00:00:00+00:00",
        updated_at="2025-05-01T00:00:00+00:00",
    )
    attach_hierarchy_metadata(memory)
    long_payload = memory.model_dump(mode="json")
    short_payload = _payload("short-mem", "alice", "alice: short unrelated note")
    qdrant = _HydratingQdrant({"long-mem": long_payload, "short-mem": short_payload})
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_Embedder(),
        reranker=_RecordingReranker(),
        top_k_qdrant=10,
        top_k_final=10,
        excerpt_max_chars=220,
        lexical_db_path=str(tmp_path / "lexical.db"),
        bm25_backend="fts5",
        calibration_path=str(tmp_path / "missing.json"),
        rerank_gating=False,
    )
    store = retriever._lexical_store
    assert store is not None
    # Seed the lexical snapshot store in its normal stripped form.
    store.upsert_many(
        "alice",
        "facts",
        [
            ("long-mem", long_text, long_payload),
            ("short-mem", short_payload["text"], short_payload),
        ],
    )
    store.mark_synced("alice", applied_version=0, initialized=True)

    results = retriever.retrieve(
        "What is the lighthouse launch code?",
        "alice",
        k=2,
        search_mode=SearchMode.HYBRID,
        enable_reranking=True,
    )
    assert results
    # Vector ANN must not transport payload JSON when the lexical snapshot can
    # hydrate candidates.
    assert qdrant.search_with_payload and all(value is False for value in qdrant.search_with_payload)
    long_result = next(result for result in results if result.memory.id == "long-mem")
    assert "North-Star-42" in long_result.memory.text
    assert len(long_result.memory.text) <= 220
    assert long_result.breakdown["excerpted"] is True
    assert long_result.breakdown["original_text_chars"] == len(long_text)
    excerpt = long_result.breakdown["hierarchy_excerpt"]
    assert excerpt["root_node_id"] == "memory:long-mem"
    assert excerpt["selected_span_ids"]
    assert excerpt["hierarchy_source"] == "deterministic_text_spans"
    assert long_result.memory.hierarchy is None  # stored descriptor not hydrated
    expected_node_ids = {node["node_id"] for node in memory.hierarchy["nodes"]}
    assert set(excerpt["selected_span_ids"]).issubset(expected_node_ids)
    assert "span:long-mem:003" in excerpt["selected_span_ids"]
    # Deterministic span excerpts avoid any lazy hierarchy network round trip.
    assert qdrant.get_many_calls == []
    short_result = next(result for result in results if result.memory.id == "short-mem")
    assert short_result.breakdown.get("excerpted") is None
    assert short_result.memory.text == short_payload["text"]


def test_excerpt_selection_is_bounded_to_final_results_without_lazy_fetch(tmp_path):
    points: dict[str, dict] = {}
    for index in range(8):
        text = "\n".join(
            [
                f"alice: filler turn {index}-{step} about ordinary events and weather."
                for step in range(8)
            ]
            + [f"alice: The final marker code is SECRET-{index} in the harbor."]
        )
        memory = Memory(
            id=f"long-{index}",
            text=text,
            user_id="alice",
            type=MemoryType.FACT,
            session_id="s1",
            created_at="2025-05-01T00:00:00+00:00",
            updated_at="2025-05-01T00:00:00+00:00",
        )
        attach_hierarchy_metadata(memory)
        points[memory.id] = memory.model_dump(mode="json")
    qdrant = _HydratingQdrant(points)
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_Embedder(),
        reranker=_RecordingReranker(),
        top_k_qdrant=10,
        top_k_final=2,
        excerpt_max_chars=120,
        lexical_db_path=str(tmp_path / "lexical.db"),
        bm25_backend="fts5",
        calibration_path=str(tmp_path / "missing.json"),
        rerank_gating=False,
    )
    store = retriever._lexical_store
    assert store is not None
    store.upsert_many(
        "alice",
        "facts",
        [(doc_id, payload["text"], payload) for doc_id, payload in points.items()],
    )
    store.mark_synced("alice", applied_version=0, initialized=True)
    results = retriever.retrieve(
        "What is the final marker code?",
        "alice",
        k=2,
        search_mode=SearchMode.HYBRID,
        enable_reranking=True,
    )
    assert len(results) == 2
    assert all(result.breakdown["excerpted"] is True for result in results)
    assert all("SECRET-" in result.memory.text for result in results)
    assert qdrant.get_many_calls == []
    # Snapshot hydration still carries the full raw text offsets verified by
    # select_hierarchy_excerpt; no stale hierarchy offsets were stored in SQLite.
    with sqlite3.connect(tmp_path / "lexical.db") as conn:
        rows = conn.execute("SELECT payload FROM lexical_docs").fetchall()
    assert rows and all('"hierarchy"' not in row[0] for row in rows)


def test_lexical_store_tenant_token_isolates_tenants_after_migration(tmp_path):
    db = tmp_path / "tenant.db"
    store = PersistentLexicalStore(str(db))
    store.upsert("alice", "facts", "a1", "alice: violet telescope notes")
    store.upsert("bob", "facts", "b1", "bob: violet telescope notes")
    store.upsert("alice", "prefs", "a2", "alice: violet telescope preference")
    alice_hits = store.search("alice", "facts", "violet telescope", top_k=10)
    assert [hit["doc_id"] for hit in alice_hits] == ["a1"]
    bob_hits = store.search("bob", "facts", "violet telescope", top_k=10)
    assert [hit["doc_id"] for hit in bob_hits] == ["b1"]
    pref_hits = store.search("alice", "prefs", "violet telescope", top_k=10)
    assert [hit["doc_id"] for hit in pref_hits] == ["a2"]
    with store._lock:
        rows = store._conn.execute(
            "SELECT doc_id, tenant_token FROM lexical_docs ORDER BY doc_id"
        ).fetchall()
    assert all(row["tenant_token"].startswith("t") for row in rows)
    assert len({row["tenant_token"] for row in rows}) == 3
    store.close()


def test_balanced_profile_budget_caps_default_and_respects_overrides(monkeypatch):
    from hippocampai.config import Config

    monkeypatch.delenv("ENABLE_TELEMETRY", raising=False)

    budget = HybridRetriever(
        qdrant_store=_HydratingQdrant({}),
        embedder=_Embedder(),
        reranker=_RecordingReranker(),
        calibration_path="/nonexistent.json",
    )._profile_budget(20, "balanced")
    assert budget == (80, 20, 0)
    lower = HybridRetriever(
        qdrant_store=_HydratingQdrant({}),
        embedder=_Embedder(),
        reranker=_RecordingReranker(),
        rerank_max_candidates=12,
        calibration_path="/nonexistent.json",
    )._profile_budget(20, "balanced")
    assert lower[1] == 12
    higher = HybridRetriever(
        qdrant_store=_HydratingQdrant({}),
        embedder=_Embedder(),
        reranker=_RecordingReranker(),
        balanced_rerank_max_candidates=60,
        calibration_path="/nonexistent.json",
    )._profile_budget(20, "balanced")
    assert higher[1] == 60

    config = Config(_env_file=None)
    assert config.top_k_qdrant == 80
    assert config.rerank_balanced_max_candidates == 20
    assert config.rerank_max_pair_tokens == 64
    assert config.rerank_max_query_chars == 160
    assert config.enable_telemetry is True


def test_reranker_enforces_query_and_document_preview_budgets(monkeypatch):
    import hippocampai.retrieval.rerank as rerank_module
    from hippocampai.retrieval.rerank import Reranker

    captured: list[list[list[str]]] = []

    class FakeModel:
        def predict(self, pairs, batch_size=None, show_progress_bar=False, convert_to_numpy=False):
            captured.append(pairs)
            return [0.8 for _ in pairs]

    monkeypatch.setattr(rerank_module, "load_model_local_first", lambda *a, **k: FakeModel())
    monkeypatch.setattr(rerank_module, "get_cache", lambda ttl=0: _NoCache())
    reranker = Reranker(
        model_name="fake-budgeted",
        cache_ttl=0,
        max_pair_tokens=16,
        max_query_chars=20,
    )
    rows = reranker.rerank(
        "Q" * 100,
        [("m1", "word " * 100, 0.5)],
        top_k=1,
    )
    assert len(rows) == 1
    assert captured and len(captured[0][0][0]) == 20
    assert len(captured[0][0][1]) <= 16 * 4
    assert reranker.stats()["max_query_chars"] == 20


class _NoCache:
    def get(self, key):
        return None

    def set(self, key, value):
        return None


def test_write_path_lexical_checkpoint_skips_bootstrap_scroll(tmp_path):
    text = "alice: violet telescope notes for the harbor expedition"
    memory = Memory(
        id="doc-1",
        text=text,
        user_id="alice",
        type=MemoryType.FACT,
        session_id="s1",
        created_at="2025-05-01T00:00:00+00:00",
        updated_at="2025-05-01T00:00:00+00:00",
    )
    attach_hierarchy_metadata(memory)
    payload = memory.model_dump(mode="json")

    class _ScrollQdrant(_HydratingQdrant):
        def __init__(self) -> None:
            super().__init__({"doc-1": payload})
            self.scroll_calls = 0

        def scroll_all(self, collection_name, filters=None, page_size=1000, max_points=None):
            self.scroll_calls += 1
            return []

        def count_filtered(self, collection_name, filters=None, *, exact=True):
            return len(self.points) if collection_name == self.collection_facts else 0

    qdrant = _ScrollQdrant()
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_Embedder(),
        reranker=_RecordingReranker(),
        lexical_db_path=str(tmp_path / "lexical.db"),
        bm25_backend="fts5",
    )
    store = retriever._lexical_store
    assert store is not None
    retriever.add_many_to_corpus([("doc-1", text, "facts", "alice", payload)])
    snapshot = store.get_payload_many("alice", "facts", ["doc-1"])["doc-1"]
    assert snapshot["text"] == text
    assert "hierarchy" not in snapshot

    class _Mutation:
        def get_user_write_version(self, user_id):
            return 1

        def get_change_events_since(self, user_id, applied, limit=1000):
            return [
                {
                    "version": 1,
                    "memory_id": "doc-1",
                    "collection": "facts",
                    "operation": "create",
                    "deleted": False,
                }
            ]

    retriever.configure_lexical_sync(_Mutation())
    # Safe fresh-tenant verification initializes only after matching full event
    # history with local docs and Qdrant active counts.
    assert retriever.finalize_lexical_write("alice") is True
    assert store.get_sync_state("alice") == {"applied_version": 1, "initialized": True}
    retriever._sync_persistent_lexical("alice")
    assert qdrant.scroll_calls == 0
    hits = store.search("alice", "facts", "violet telescope", top_k=5)
    assert [hit["doc_id"] for hit in hits] == ["doc-1"]

    # Existing initialized tenant local writes never advance the checkpoint
    # directly; unapplied mutation events must be applied contiguously on recall.
    retriever.add_to_corpus("doc-2", "alice: cobalt compass", "facts", user_id="alice", payload=None)
    assert retriever.finalize_lexical_write("alice") is False
    assert store.get_sync_state("alice") == {"applied_version": 1, "initialized": True}


def test_recreated_qdrant_collection_clears_stale_lexical_rows(tmp_path):
    store = PersistentLexicalStore(str(tmp_path / "lexical.db"))
    store.upsert("alice", "facts", "m1", "alice: stale python note")
    store.upsert("bob", "facts", "m2", "bob: other stale note")
    store.upsert("alice", "prefs", "p1", "alice: preference note")
    assert store.delete_collection("facts") == 2
    assert store.search("alice", "facts", "python", top_k=5) == []
    assert [hit["doc_id"] for hit in store.search("alice", "prefs", "preference", top_k=5)] == ["p1"]

    qdrant = _HydratingQdrant({})
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_Embedder(),
        reranker=_RecordingReranker(),
        lexical_db_path=str(tmp_path / "lexical2.db"),
        bm25_backend="fts5",
    )
    lexical = retriever._lexical_store
    assert lexical is not None
    retriever.add_many_to_corpus(
        [("m1", "alice: stale python note", "facts", "alice", None)]
    )
    assert retriever.clear_recreated_collections(["facts"]) == 1
    assert lexical.search("alice", "facts", "python", top_k=5) == []
    store.close()
