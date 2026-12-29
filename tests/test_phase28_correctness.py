"""Phase 28 correctness regressions: strict locks, retirement of placeholders, candidate preservation."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from hippocampai.jobs.scheduler import JobScheduler
from hippocampai.models.search import SearchMode
from hippocampai.retrieval.retriever import HybridRetriever
from hippocampai.vector.qdrant_store import QdrantStore
from hippocampai.vector.write_lock import (
    WriteLock,
    WriteLockError,
    ensure_lock_collection,
    validate_server_compatibility,
)

pytestmark = pytest.mark.unit


class _StrictQdrant:
    def __init__(self, version: str = "1.20.4") -> None:
        self.version = version
        self.collections: set[str] = set()
        self.indexes: dict[str, set[str]] = {}
        self.points: dict[str, dict] = {}
        self.create_calls = 0
        self.index_calls: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def info(self):
        return SimpleNamespace(version=self.version)

    def create_collection(self, name, vectors_config=None):
        with self._lock:
            self.create_calls += 1
            if name in self.collections:
                raise RuntimeError("collection already exists")
            self.collections.add(name)
            self.indexes[name] = set()

    def collection_exists(self, name):
        return name in self.collections

    def create_payload_index(
        self, *, collection_name, field_name, field_schema, wait=None
    ):
        with self._lock:
            if collection_name not in self.collections:
                raise RuntimeError("missing collection")
            self.index_calls.append((collection_name, field_name))
            self.indexes[collection_name].add(field_name)

    def get_collection(self, name):
        return SimpleNamespace(payload_schema={field: object() for field in self.indexes.get(name, set())})

    def _require_indexes(self, flt):
        collection = self._active_collection
        for condition in getattr(flt, "must", []) or []:
            # HasIdCondition has no key; FieldCondition has key
            key = getattr(condition, "key", None)
            if key and key not in self.indexes.get(collection, set()):
                raise RuntimeError(f"Index required but not found for {key}")

    def upsert(self, *, collection_name, points, update_filter=None, wait=True, ordering=None):
        self._active_collection = collection_name
        point = points[0]
        pid = str(point.id)
        if pid in self.points:
            return  # insert-only update_filter matches no existing point
        self.points[pid] = dict(point.payload)

    def retrieve(self, *, collection_name, ids, with_payload=True, consistency=None):
        results = []
        for pid in ids:
            if str(pid) in self.points:
                results.append(SimpleNamespace(payload=dict(self.points[str(pid)])))
        return results

    def set_payload(self, *, collection_name, payload, points, wait=True, ordering=None):
        self._active_collection = collection_name
        self._require_indexes(points)
        # apply to all stored points whose ids are in HasIdCondition
        ids = {
            str(i)
            for cond in getattr(points, "must", []) or []
            for i in getattr(cond, "has_id", []) or []
        }
        for pid in ids:
            if pid in self.points:
                self.points[pid].update(payload)


def test_lock_collection_ensures_holder_keyword_and_beat_integer_indexes():
    client = _StrictQdrant()
    ensure_lock_collection(client, "locks")
    ensure_lock_collection(client, "locks")  # idempotent on existing collection
    assert client.collections == {"locks"}
    assert {"holder", "beat"}.issubset(client.indexes["locks"])
    # Existing indexed fields are detected and not re-created on repeat calls.
    assert len(client.index_calls) == 2

    lock = WriteLock(client, "locks", "alice")
    with lock:
        # Strict-mode filtered set_payload now succeeds only because indexes exist.
        lock.ensure_held()


def test_lock_compatibility_rejects_old_server_version():
    old = _StrictQdrant(version="1.15.4")
    with pytest.raises(WriteLockError, match="1.16"):
        validate_server_compatibility(old)
    lock = WriteLock(old, "locks", "alice")
    with pytest.raises(WriteLockError, match="1.16"):
        lock.__enter__()


def test_qdrant_store_concurrent_lock_collection_initialization():
    client = _StrictQdrant()
    store = object.__new__(QdrantStore)
    store.client = client
    store.collection_locks = "locks"
    store._locks_ready = False
    store._locks_init_lock = threading.Lock()
    locks = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        locks = list(pool.map(lambda i: store.write_lock(f"user-{i}"), range(16)))
    assert all(isinstance(lock, WriteLock) for lock in locks)
    assert store._locks_ready is True
    assert client.collections == {"locks"}
    # One winning collection create; both required indexes exist.
    assert client.create_calls == 1
    assert {"holder", "beat"}.issubset(client.indexes["locks"])


class _Qdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self, count: int = 12) -> None:
        now = "2025-05-01T00:00:00+00:00"
        self.points = [
            {
                "id": f"m{i}",
                "collection": "facts",
                "payload": {
                    "id": f"m{i}",
                    "user_id": "alice",
                    "text": f"alpha beta memory {i}",
                    "type": "fact",
                    "session_id": f"s{i}",
                    "importance": 5.0,
                    "confidence": 0.9,
                    "tags": [],
                    "created_at": now,
                    "updated_at": now,
                    "metadata": {},
                    "is_deleted": False,
                    "is_archived": False,
                },
                "score": 1.0 - i * 0.01,
            }
            for i in range(count)
        ]

    def scroll_all(self, collection_name, filters=None, page_size=1000):
        return [{"id": p["id"], "payload": p["payload"]} for p in self.points if p["collection"] == collection_name]

    def search(self, collection_name, vector, limit=100, filters=None):
        return [
            {"id": p["id"], "score": p["score"], "payload": p["payload"]}
            for p in self.points
            if p["collection"] == collection_name
        ][:limit]

    def get_many(self, collection_name, ids):
        wanted = set(ids)
        return [{"id": p["id"], "payload": p["payload"]} for p in self.points if p["id"] in wanted]

    def is_collection_empty(self, collection_name):
        return False


class _Embedder:
    def encode_single(self, text):
        return np.array([0.1, 0.2], dtype=np.float32)


class _PartialReranker:
    """Reranker that returns only a bounded subset of supplied candidates."""

    def rerank(self, query, candidates, top_k=20):
        return [(doc_id, text, score, 5.0) for doc_id, text, score in candidates[:2]]


def test_non_reranked_candidates_are_preserved_to_fill_top_k():
    retriever = HybridRetriever(
        qdrant_store=_Qdrant(),
        embedder=_Embedder(),
        reranker=_PartialReranker(),
        top_k_qdrant=20,
        top_k_final=20,
        profile="deep",
        rerank_max_candidates=100,
        calibration_path="/nonexistent.json",
    )
    results = retriever.retrieve(
        "alpha beta memory",
        "alice",
        k=5,
        search_mode=SearchMode.HYBRID,
        enable_reranking=True,
    )
    assert len(results) == 5
    assert all(result.memory.id.startswith("m") for result in results)
    assert sum(1 for result in results if result.breakdown.get("reranked")) == 2
    assert any(not result.breakdown.get("reranked") for result in results)


def test_scheduler_lifecycle_placeholders_use_canonical_client_methods():
    calls = []

    class Client:
        def apply_importance_decay(self):
            calls.append("decay")
            return 4

        def consolidate_all_memories(self, *, dry_run=False):
            calls.append(("consolidate", dry_run))
            return 2

    scheduler = JobScheduler(Client())  # type: ignore[arg-type]
    assert scheduler.decay_importance() == 4
    assert scheduler.consolidate_memories() == 2
    assert calls == ["decay", ("consolidate", False)]


def test_expired_cleanup_task_uses_coordinated_service_operation(monkeypatch):
    from hippocampai import tasks

    calls = []

    class Service:
        async def expire_memories(self):
            calls.append("expire_memories")
            return 7

    monkeypatch.setattr(tasks, "get_service", lambda: Service())
    result = tasks.cleanup_expired_memories.run()
    assert result == {"deleted": 7}
    assert calls == ["expire_memories"]
