"""Phase C tests: persistent lexical index, change tracking and recovery."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from hippocampai.consistency.store import MutationStore
from hippocampai.models.search import SearchMode
from hippocampai.retrieval.lexical_store import PersistentLexicalStore
from hippocampai.retrieval.retriever import HybridRetriever

pytestmark = pytest.mark.unit


class _FakeQdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self) -> None:
        self.points: dict[str, dict] = {}
        self.scroll_calls = 0
        self.get_many_calls = 0
        self.search_calls = 0

    def add(self, doc_id: str, user_id: str, text: str, collection: str = "facts") -> None:
        now = datetime.now(timezone.utc).isoformat()
        self.points[doc_id] = {
            "id": doc_id,
            "payload": {
                "id": doc_id,
                "user_id": user_id,
                "text": text,
                "type": "fact",
                "session_id": "s1",
                "importance": 5.0,
                "confidence": 0.9,
                "tags": [],
                "created_at": now,
                "updated_at": now,
                "metadata": {},
                "is_deleted": False,
                "is_archived": False,
            },
            "collection": collection,
        }

    def scroll_all(self, collection_name, filters=None, page_size=1000):
        self.scroll_calls += 1
        user_id = (filters or {}).get("user_id")
        return [
            {"id": p["id"], "payload": p["payload"]}
            for p in self.points.values()
            if p["collection"] == collection_name and p["payload"].get("user_id") == user_id
        ]

    def scroll(self, collection_name, filters=None, limit=10000):
        return self.scroll_all(collection_name, filters=filters)[:limit]

    def get_many(self, collection_name, ids):
        self.get_many_calls += 1
        wanted = set(ids)
        return [
            {"id": p["id"], "payload": p["payload"]}
            for p in self.points.values()
            if p["collection"] == collection_name and p["id"] in wanted
        ]

    def get(self, collection_name, doc_id):
        point = self.points.get(doc_id)
        if point and point["collection"] == collection_name:
            return {"id": point["id"], "payload": point["payload"]}
        return None

    def search(self, collection_name, vector, limit=100, filters=None):
        self.search_calls += 1
        user_id = (filters or {}).get("user_id")
        docs = [
            {"id": p["id"], "score": 1.0, "payload": p["payload"]}
            for p in self.points.values()
            if p["collection"] == collection_name and p["payload"].get("user_id") == user_id
        ]
        return docs[:limit]


class _StubEmbedder:
    def encode_single(self, text):
        return np.array([0.1, 0.2], dtype=np.float32)


class _StubReranker:
    def rerank(self, query, candidates, top_k=20):
        return [
            (doc_id, text, score, 5.0) for doc_id, text, score in candidates
        ][:top_k]


def test_persistent_lexical_store_incremental_exact_index_bounds_and_compaction(tmp_path):
    store = PersistentLexicalStore(str(tmp_path / "lexical.db"), max_documents=3)
    assert store.upsert_many(
        "alice",
        "facts",
        [
            ("m1", "Person-039 prefers using VS Code for programming.", {"id": "m1"}),
            ("m2", "Person-030 prefers using VS Code for programming.", {"id": "m2"}),
        ],
    ) is None
    hits = store.search(
        "alice", "facts", "Which code editor does Person-039 like best?", top_k=5
    )
    assert [hit["doc_id"] for hit in hits][0] == "m1"
    assert hits[0]["exact"] == 1.0
    assert hits[0]["payload"] == {"id": "m1"}

    store.upsert("alice", "facts", "m1", "Person-039 prefers Neovim.", {"id": "m1"})
    assert store.search("alice", "facts", "Person-039 Neovim", top_k=5)[0]["doc_id"] == "m1"
    assert all(
        hit["doc_id"] != "m1" or "Neovim" in hit["text"]
        for hit in store.search("alice", "facts", "VS Code Person-039", top_k=5)
    )

    store.upsert("alice", "facts", "m3", "Unique copper lighthouse note.", {"id": "m3"})
    store.upsert("alice", "facts", "m4", "Unique silver lighthouse note.", {"id": "m4"})
    stats = store.stats()
    assert stats["documents"] <= 3
    assert stats["size_bytes"] >= 0
    compacted = store.compact()
    assert compacted["documents"] <= 3
    assert compacted["elapsed_ms"] >= 0

    assert store.delete("alice", "m3", "facts") == 1
    assert all(hit["doc_id"] != "m3" for hit in store.search("alice", "facts", "copper", top_k=5))
    assert store.delete_user("alice") >= 1
    assert store.search("alice", "facts", "lighthouse", top_k=5) == []
    store.close()


def test_persistent_terms_use_change_events_and_never_scroll_in_steady_state(tmp_path):
    qdrant = _FakeQdrant()
    qdrant.collection_facts = "facts"
    qdrant.collection_prefs = "prefs"
    mutation_store = MutationStore(str(tmp_path / "mutations.db"))
    qdrant.add("m1", "alice", "Alice stores a violet telescope in Raleigh.")
    record, _ = mutation_store.begin_operation(
        user_id="alice", memory_id="m1", operation="create", payload={"collection": "facts"}
    )
    mutation_store.complete_operation(
        record.operation_id,
        result={"id": "m1"},
        mark_version={
            "memory_id": "m1",
            "user_id": "alice",
            "collection": "facts",
            "create": True,
            "deleted": False,
        },
    )
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=_StubReranker(),
        top_k_qdrant=20,
        top_k_final=20,
        lexical_db_path=str(tmp_path / "lexical.db"),
        bm25_backend="fts5",
    )
    retriever.configure_lexical_sync(mutation_store)

    first = retriever.retrieve(
        "violet telescope", "alice", k=5, search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )
    assert [hit.memory.id for hit in first] == ["m1"]
    assert qdrant.scroll_calls == 2  # one initial bootstrap per collection only
    assert retriever.search_lexical_stats("alice")["applied_version"] == 1

    # Steady-state recall: zero scrolls and zero hydration round trips.
    qdrant.scroll_calls = 0
    qdrant.get_many_calls = 0
    again = retriever.retrieve(
        "violet telescope", "alice", k=5, search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )
    assert [hit.memory.id for hit in again] == ["m1"]
    assert qdrant.scroll_calls == 0
    assert qdrant.get_many_calls == 0

    # Another process creates a memory (durable event + Qdrant write).
    qdrant.add("m2", "alice", "Bob stores a cobalt compass in Lisbon.")
    record, _ = mutation_store.begin_operation(
        user_id="alice", memory_id="m2", operation="create", payload={"collection": "facts"}
    )
    mutation_store.complete_operation(
        record.operation_id,
        result={"id": "m2"},
        mark_version={
            "memory_id": "m2",
            "user_id": "alice",
            "collection": "facts",
            "create": True,
            "deleted": False,
        },
    )
    qdrant.scroll_calls = 0
    qdrant.get_many_calls = 0
    cross_process = retriever.retrieve(
        "cobalt compass", "alice", k=5, search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )
    assert [hit.memory.id for hit in cross_process] == ["m2"]
    assert qdrant.scroll_calls == 0
    assert qdrant.get_many_calls == 1  # only the changed collection/doc IDs fetched
    assert retriever.search_lexical_stats("alice")["applied_version"] == 2

    # Update event refreshes text; revision is visible without scrolling corpus.
    qdrant.add("m2", "alice", "Bob stores an emerald compass in Lisbon.")
    record, _ = mutation_store.begin_operation(
        user_id="alice", memory_id="m2", operation="update", payload={"collection": "facts"}
    )
    mutation_store.complete_operation(
        record.operation_id,
        result={"id": "m2"},
        mark_version={
            "memory_id": "m2",
            "user_id": "alice",
            "collection": "facts",
            "create": False,
            "deleted": False,
        },
    )
    qdrant.scroll_calls = 0
    qdrant.get_many_calls = 0
    updated = retriever.retrieve(
        "emerald compass", "alice", k=5, search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )
    assert [hit.memory.id for hit in updated] == ["m2"]
    assert qdrant.scroll_calls == 0
    assert qdrant.get_many_calls == 1
    assert (
        retriever.retrieve(
            "cobalt",
            "alice",
            k=5,
            search_mode=SearchMode.KEYWORD_ONLY,
            enable_reranking=False,
        )
        == []
    )

    # Delete event removes the lexical row with no Qdrant scan/fetch.
    qdrant.points.pop("m2")
    record, _ = mutation_store.begin_operation(
        user_id="alice", memory_id="m2", operation="delete", payload={"collection": "facts"}
    )
    mutation_store.complete_operation(
        record.operation_id,
        result={"deleted": True},
        mark_version={
            "memory_id": "m2",
            "user_id": "alice",
            "collection": "facts",
            "create": False,
            "deleted": True,
        },
    )
    qdrant.scroll_calls = 0
    qdrant.get_many_calls = 0
    deleted = retriever.retrieve(
        "emerald compass", "alice", k=5, search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )
    assert deleted == []
    assert qdrant.scroll_calls == 0
    assert qdrant.get_many_calls == 0
    assert retriever.search_lexical_stats("alice")["applied_version"] == 4
    retriever.close_lexical_store()


def test_missing_event_gap_falls_back_to_bounded_bootstrap(tmp_path):
    qdrant = _FakeQdrant()
    qdrant.add("m1", "alice", "Alice stores a violet telescope.")
    mutation_store = MutationStore(str(tmp_path / "mutations.db"))
    record, _ = mutation_store.begin_operation(
        user_id="alice", memory_id="m1", operation="create", payload={"collection": "facts"}
    )
    mutation_store.complete_operation(
        record.operation_id,
        result={"id": "m1"},
        mark_version={
            "memory_id": "m1",
            "user_id": "alice",
            "collection": "facts",
            "create": True,
            "deleted": False,
        },
    )
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=_StubReranker(),
        lexical_db_path=str(tmp_path / "lexical.db"),
        bm25_backend="fts5",
    )
    retriever.configure_lexical_sync(mutation_store)
    first = retriever.retrieve(
        "violet telescope", "alice", k=5, search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )
    assert first
    # Simulate a pruned event gap: bump tenant version without intermediate events.
    with mutation_store._connect() as conn:
        conn.execute(
            "UPDATE memory_tenant_versions SET version = 5 WHERE user_id = 'alice'"
        )
    qdrant.scroll_calls = 0
    recovered = retriever.retrieve(
        "violet telescope", "alice", k=5, search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )
    assert [hit.memory.id for hit in recovered] == ["m1"]
    assert qdrant.scroll_calls == 2  # recovery bootstrap, not a per-query rebuild
    retriever.close_lexical_store()


def test_tenant_versions_events_are_monotonic_and_duplicate_complete_is_idempotent(tmp_path):
    store = MutationStore(str(tmp_path / "versions.db"))
    record, _ = store.begin_operation(
        user_id="alice", memory_id="m1", operation="create", payload={"x": 1}
    )
    completed = store.complete_operation(
        record.operation_id,
        result={"id": "m1"},
        mark_version={
            "memory_id": "m1",
            "user_id": "alice",
            "collection": "facts",
            "create": True,
            "deleted": False,
        },
    )
    assert completed is not None
    assert completed.tenant_version == 1
    assert completed.change_seq is not None
    duplicate = store.complete_operation(
        record.operation_id,
        result={"id": "m1"},
        mark_version={
            "memory_id": "m1",
            "user_id": "alice",
            "collection": "facts",
            "create": True,
            "deleted": False,
        },
    )
    assert duplicate is not None and duplicate.status == "completed"
    assert store.get_user_write_version("alice") == 1.0
    events = store.get_change_events_since("alice", 0)
    assert len(events) == 1
    assert events[0]["version"] == 1
    assert events[0]["collection"] == "facts"
    assert events[0]["deleted"] is False
    assert store.get_max_change_version("alice") == 1
    assert store.get_change_events_since("alice", 1) == []

    update, _ = store.begin_operation(
        user_id="alice", memory_id="m1", operation="update", payload={"x": 2}
    )
    store.complete_operation(
        update.operation_id,
        result={"id": "m1"},
        mark_version={
            "memory_id": "m1",
            "user_id": "alice",
            "collection": "facts",
            "create": False,
            "deleted": False,
        },
    )
    delete, _ = store.begin_operation(
        user_id="alice", memory_id="m1", operation="delete", payload={"x": 3}
    )
    store.complete_operation(
        delete.operation_id,
        result={"deleted": True},
        mark_version={
            "memory_id": "m1",
            "user_id": "alice",
            "collection": "facts",
            "create": False,
            "deleted": True,
        },
    )
    assert store.get_user_write_version("alice") == 3.0
    events = store.get_change_events_since("alice", 1)
    assert [event["version"] for event in events] == [2, 3]
    assert events[-1]["deleted"] is True


def test_failed_point_fetch_does_not_advance_checkpoint_or_delete_memory(tmp_path):
    qdrant = _FakeQdrant()
    qdrant.add("m1", "alice", "Alice stores a violet telescope.")
    mutation_store = MutationStore(str(tmp_path / "mutations.db"))
    record, _ = mutation_store.begin_operation(
        user_id="alice", memory_id="m1", operation="create", payload={"collection": "facts"}
    )
    mutation_store.complete_operation(
        record.operation_id,
        result={"id": "m1"},
        mark_version={
            "memory_id": "m1",
            "user_id": "alice",
            "collection": "facts",
            "create": True,
            "deleted": False,
        },
    )
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=_StubReranker(),
        lexical_db_path=str(tmp_path / "lexical.db"),
        bm25_backend="fts5",
    )
    retriever.configure_lexical_sync(mutation_store)
    assert retriever.retrieve(
        "violet telescope", "alice", k=5, search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )
    assert retriever.search_lexical_stats("alice")["applied_version"] == 1

    qdrant.add("m2", "alice", "Bob stores a cobalt compass.")
    record, _ = mutation_store.begin_operation(
        user_id="alice", memory_id="m2", operation="create", payload={"collection": "facts"}
    )
    mutation_store.complete_operation(
        record.operation_id,
        result={"id": "m2"},
        mark_version={
            "memory_id": "m2",
            "user_id": "alice",
            "collection": "facts",
            "create": True,
            "deleted": False,
        },
    )
    original_get_many = qdrant.get_many

    def failing_get_many(collection_name, ids):
        raise RuntimeError("transient Qdrant outage")

    qdrant.get_many = failing_get_many
    failed = retriever.retrieve(
        "cobalt compass", "alice", k=5, search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )
    # Existing lexical evidence survives and the failed event is not checkpointed.
    assert retriever.search_lexical_stats("alice")["applied_version"] == 1
    assert failed == [] or failed[0].memory.id == "m1"
    assert retriever.retrieve(
        "violet telescope", "alice", k=5, search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )[0].memory.id == "m1"
    assert retriever.last_lexical_sync["fetch_failures"] >= 1

    qdrant.get_many = original_get_many
    recovered = retriever.retrieve(
        "cobalt compass", "alice", k=5, search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )
    assert [hit.memory.id for hit in recovered] == ["m2"]
    assert retriever.search_lexical_stats("alice")["applied_version"] == 2
    retriever.close_lexical_store()


def test_non_contiguous_duplicate_mutation_versions_fall_back_without_partial_checkpoint(tmp_path):
    qdrant = _FakeQdrant()
    qdrant.add("m1", "alice", "Alice stores a violet telescope.")
    mutation_store = MutationStore(str(tmp_path / "mutations.db"))
    record, _ = mutation_store.begin_operation(
        user_id="alice", memory_id="m1", operation="create", payload={"collection": "facts"}
    )
    mutation_store.complete_operation(
        record.operation_id,
        result={"id": "m1"},
        mark_version={
            "memory_id": "m1",
            "user_id": "alice",
            "collection": "facts",
            "create": True,
            "deleted": False,
        },
    )
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=_StubReranker(),
        lexical_db_path=str(tmp_path / "lexical.db"),
        bm25_backend="fts5",
    )
    retriever.configure_lexical_sync(mutation_store)
    assert retriever.retrieve(
        "violet telescope", "alice", k=5, search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )
    # Corrupt the change log with a duplicate version / missing intermediate version.
    with mutation_store._connect() as conn:
        row = conn.execute(
            "SELECT user_id, memory_id, collection, operation, deleted, version, created_at "
            "FROM memory_change_log WHERE user_id = 'alice' ORDER BY version LIMIT 1"
        ).fetchone()
        conn.execute(
            "INSERT INTO memory_change_log "
            "(user_id, memory_id, collection, operation, deleted, version, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                row["user_id"],
                row["memory_id"],
                row["collection"],
                row["operation"],
                row["deleted"],
                row["version"],
                row["created_at"],
            ),
        )
        conn.execute(
            "UPDATE memory_tenant_versions SET version = 3 WHERE user_id = 'alice'"
        )
    qdrant.scroll_calls = 0
    results = retriever.retrieve(
        "violet telescope", "alice", k=5, search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )
    assert [hit.memory.id for hit in results] == ["m1"]
    # Duplicate/gap triggered explicit bootstrap; checkpoint reaches current version only after snapshot.
    assert qdrant.scroll_calls == 2
    assert retriever.search_lexical_stats("alice")["applied_version"] == 3
    retriever.close_lexical_store()
