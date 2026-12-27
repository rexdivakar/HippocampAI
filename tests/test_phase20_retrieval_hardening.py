"""Phase 20 retrieval hardening tests: tenant BM25 cache, pagination, bounds."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pytest

from hippocampai.models.search import SearchMode
from hippocampai.retrieval.retriever import HybridRetriever
from hippocampai.services.memory_service import MemoryManagementService
from hippocampai.storage.local_store import LocalRedisKVStore
from hippocampai.vector.qdrant_store import QdrantStore

pytestmark = pytest.mark.unit


def _payload(
    doc_id: str,
    user_id: str,
    text: str,
    *,
    type_: str = "fact",
    session_id: str = "s1",
) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    return {
        "id": doc_id,
        "user_id": user_id,
        "text": text,
        "type": type_,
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


class _FakeQdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self, points: Optional[list[dict[str, Any]]] = None) -> None:
        self.points = points or []
        self.scroll_all_calls: list[dict[str, Any]] = []
        self.get_many_calls: list[tuple[str, list[str]]] = []
        self.search_results: list[dict[str, Any]] = []
        self.search_by_collection: dict[str, list[dict[str, Any]]] = {}

    def add(self, doc_id: str, payload: dict[str, Any], collection: str = "facts") -> None:
        self.points.append({"id": doc_id, "payload": payload, "collection": collection})

    def scroll_all(
        self,
        collection_name: str,
        filters: Optional[dict[str, Any]] = None,
        page_size: int = 1000,
    ) -> list[dict[str, Any]]:
        self.scroll_all_calls.append(
            {"collection": collection_name, "filters": filters, "page_size": page_size}
        )
        user_id = (filters or {}).get("user_id")
        return [
            {"id": p["id"], "payload": p["payload"]}
            for p in self.points
            if p["collection"] == collection_name and p["payload"].get("user_id") == user_id
        ]

    def scroll(
        self,
        collection_name: str,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 10000,
    ) -> list[dict[str, Any]]:
        return self.scroll_all(collection_name, filters=filters)[:limit]

    def get_many(self, collection_name: str, ids: list[str]) -> list[dict[str, Any]]:
        self.get_many_calls.append((collection_name, list(ids)))
        wanted = set(ids)
        return [
            {"id": p["id"], "payload": p["payload"]}
            for p in self.points
            if p["collection"] == collection_name and p["id"] in wanted
        ]

    def search(
        self,
        collection_name: str,
        vector: Any,
        limit: int,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        if collection_name in self.search_by_collection:
            return self.search_by_collection[collection_name][:limit]
        return self.search_results[:limit]


class _StubEmbedder:
    def encode_single(self, text: str) -> np.ndarray:
        return np.array([0.1, 0.2], dtype=np.float32)


class _RecordingReranker:
    def __init__(self) -> None:
        self.seen_ids: list[str] = []
        self.top_k: Optional[int] = None

    def rerank(
        self, query: str, candidates: list[tuple[str, str, float]], top_k: int = 20
    ) -> list[tuple[str, str, float, float]]:
        self.seen_ids = [doc_id for doc_id, _, _ in candidates]
        self.top_k = top_k
        return [(doc_id, text, score, 1.0) for doc_id, text, score in candidates][:top_k]


def _keyword_retriever(qdrant: _FakeQdrant, **kwargs: Any) -> HybridRetriever:
    return HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=_RecordingReranker(),
        **kwargs,
    )


@pytest.mark.asyncio
async def test_bm25_cache_is_per_tenant_and_updates_inactive_cached_owner() -> None:
    qdrant = _FakeQdrant()
    qdrant.add("a1", _payload("a1", "alice", "orchidalpha quartz"))
    qdrant.add("b1", _payload("b1", "bob", "cobaltbeta silver"))
    retriever = _keyword_retriever(qdrant)

    alice_hits = retriever.retrieve(
        "orchidalpha", "alice", search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )
    assert [hit.memory.id for hit in alice_hits] == ["a1"]
    bob_hits = retriever.retrieve(
        "cobaltbeta", "bob", search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )
    assert [hit.memory.id for hit in bob_hits] == ["b1"]
    calls_after_two_tenants = len(qdrant.scroll_all_calls)

    alice_again = retriever.retrieve(
        "orchidalpha", "alice", search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )
    assert [hit.memory.id for hit in alice_again] == ["a1"]
    assert len(qdrant.scroll_all_calls) == calls_after_two_tenants
    assert retriever._bm25_owner == "alice"
    assert {mid for mid, _ in retriever.corpus_facts} == {"a1"}

    # A write for the cached but currently inactive owner updates that tenant
    # without corrupting the active legacy view or requiring a Qdrant rebuild.
    qdrant.add("b2", _payload("b2", "bob", "neonbeta glow"))
    retriever.add_to_corpus("b2", "neonbeta glow", "facts", user_id="bob")
    assert {mid for mid, _ in retriever.corpus_facts} == {"a1"}
    assert {mid for mid, _ in retriever._bm25_cache["bob"].corpus_facts} == {"b1", "b2"}

    updated_bob = retriever.retrieve(
        "neonbeta", "bob", search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )
    assert [hit.memory.id for hit in updated_bob] == ["b2"]
    assert len(qdrant.scroll_all_calls) == calls_after_two_tenants


@pytest.mark.asyncio
async def test_bm25_cache_eviction_is_bounded_and_rebuildable() -> None:
    qdrant = _FakeQdrant()
    qdrant.add("u1m", _payload("u1m", "u1", "amberone"))
    qdrant.add("u2m", _payload("u2m", "u2", "beryltwo"))
    qdrant.add("u3m", _payload("u3m", "u3", "cobalttree"))
    retriever = _keyword_retriever(qdrant, bm25_max_tenants=2)
    for user in ("u1", "u2", "u3"):
        retriever.retrieve(
            "amberone beryltwo cobalttree",
            user,
            search_mode=SearchMode.KEYWORD_ONLY,
            enable_reranking=False,
        )
    assert list(retriever._bm25_cache) == ["u2", "u3"]
    before = len(qdrant.scroll_all_calls)
    retriever.retrieve(
        "amberone", "u1", search_mode=SearchMode.KEYWORD_ONLY, enable_reranking=False
    )
    assert len(qdrant.scroll_all_calls) == before + 2
    assert len(retriever._bm25_cache) == 2


def test_write_version_check_is_monotonic() -> None:
    qdrant = _FakeQdrant()
    qdrant.add("a1", _payload("a1", "alice", "orchidalpha quartz"))
    retriever = _keyword_retriever(qdrant)
    assert retriever.needs_bm25_rebuild("alice", 3.0) is True
    retriever.rebuild_bm25("alice", write_version=3.0)
    assert retriever.needs_bm25_rebuild("alice", 3.0) is False
    assert retriever.needs_bm25_rebuild("alice", 4.0) is True


@pytest.mark.asyncio
async def test_local_cache_incr_is_monotonic() -> None:
    store = LocalRedisKVStore()
    assert await store.incr("hippocampai:bm25_write_version:alice") == 1
    assert await store.incr("hippocampai:bm25_write_version:alice") == 2
    assert await store.get("hippocampai:bm25_write_version:alice") == 2


def test_qdrant_scroll_all_paginates_every_page() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def scroll(self, **kwargs: Any) -> tuple[list[Any], Optional[str]]:
            self.calls.append(kwargs)
            offset = kwargs["offset"]
            if offset is None:
                return (
                    [
                        SimpleNamespace(id="1", payload={"text": "one"}),
                        SimpleNamespace(id="2", payload={"text": "two"}),
                    ],
                    "page-2",
                )
            return [SimpleNamespace(id="3", payload={"text": "three"})], None

    store = QdrantStore.__new__(QdrantStore)
    client = FakeClient()
    store.client = client  # type: ignore[assignment]
    points = store.scroll_all("facts", filters={"user_id": "alice"}, page_size=2)
    assert [point["id"] for point in points] == ["1", "2", "3"]
    assert [call["offset"] for call in client.calls] == [None, "page-2"]
    assert [call["limit"] for call in client.calls] == [2, 2]

    client.calls.clear()
    bounded = store.scroll_all("facts", filters={"user_id": "alice"}, page_size=2, max_points=3)
    assert len(bounded) == 3
    assert [call["limit"] for call in client.calls] == [2, 1]


def test_rerank_is_bounded_to_top_scored_candidates() -> None:
    qdrant = _FakeQdrant()
    qdrant.search_by_collection["facts"] = [
        {"id": f"m{i}", "score": 1.0 - i / 10, "payload": _payload(f"m{i}", "alice", f"t{i}")}
        for i in range(1, 6)
    ]
    reranker = _RecordingReranker()
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=reranker,
        rerank_max_candidates=2,
    )
    results = retriever.retrieve(
        "query",
        "alice",
        k=5,
        search_mode=SearchMode.VECTOR_ONLY,
        enable_reranking=True,
    )
    assert reranker.seen_ids == ["m1", "m2"]
    assert reranker.top_k == 2
    # Bounded rerank only selects top candidates, but non-reranked candidates
    # must be preserved as backfill so requested top-k is still returned.
    assert len(results) == 5
    assert {result.memory.id for result in results} == {"m1", "m2", "m3", "m4", "m5"}
    assert sum(1 for result in results if result.breakdown.get("reranked")) == 2


def test_graph_only_hits_are_hydrated_independently() -> None:
    qdrant = _FakeQdrant()
    qdrant.add("g1", _payload("g1", "alice", "graph discovered memory"))
    qdrant.search_by_collection["facts"] = []
    qdrant.search_by_collection["prefs"] = []

    class GraphStub:
        def search(self, *, query: str, user_id: str, top_k: int) -> list[tuple[str, float]]:
            assert user_id == "alice"
            return [("g1", 0.9), ("foreign", 0.8)]

    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedder=_StubEmbedder(),
        reranker=_RecordingReranker(),
        graph_retriever=GraphStub(),
    )
    hits = retriever.retrieve(
        "graph query",
        "alice",
        k=5,
        search_mode=SearchMode.GRAPH_HYBRID,
        enable_reranking=False,
    )
    assert [hit.memory.id for hit in hits] == ["g1"]
    assert hits[0].breakdown["graph"] == pytest.approx(0.9)
    assert any("g1" in ids for _, ids in qdrant.get_many_calls)


@pytest.mark.asyncio
async def test_recall_memories_offloads_sync_retrieval_and_uses_version() -> None:
    main_thread = threading.get_ident()
    observed: dict[str, Any] = {}

    class Retriever:
        top_k_qdrant = 10

        def needs_bm25_rebuild(self, user_id: str, write_version: float = 0.0) -> bool:
            observed["needs"] = (user_id, write_version)
            return True

        def rebuild_bm25(self, user_id: str, write_version: Optional[float] = None) -> None:
            observed["rebuild"] = (user_id, write_version, threading.get_ident())

        def retrieve(self, **kwargs: Any) -> list[Any]:
            observed["retrieve_thread"] = threading.get_ident()
            observed["retrieve_kwargs"] = kwargs
            return []

    class Store:
        async def get(self, key: str) -> Any:
            if "version" in key:
                return 7
            return None

        async def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
            observed["cache_key"] = key

    service = MemoryManagementService.__new__(MemoryManagementService)
    service.retriever = Retriever()
    service.redis = SimpleNamespace(store=Store())
    service.query_cache_ttl = 60
    service.mutation_coordinator = None
    service.truth_maintenance = None

    results = await service.recall_memories("query", "alice", k=3)
    assert results == []
    assert observed["needs"] == ("alice", 7.0)
    assert observed["rebuild"][:2] == ("alice", 7)
    assert observed["rebuild"][2] != main_thread
    assert observed["retrieve_thread"] != main_thread
    assert observed["retrieve_kwargs"]["user_id"] == "alice"
