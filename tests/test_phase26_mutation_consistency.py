"""Phase 26 tests: mutation consistency, leases/fencing, batch coordination and access stats."""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import re
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager

import numpy as np
import pytest
from qdrant_client import QdrantClient

from hippocampai.consistency import MutationStore
from hippocampai.consistency.errors import (
    BatchPartialFailureError,
    OperationLeaseError,
    StaleOperationError,
    VersionConflictError,
)
from hippocampai.consistency.lifecycle_store import LifecycleStateStore
from hippocampai.services.memory_service import MemoryManagementService
from hippocampai.storage.local_store import LocalMemoryKVStore
from hippocampai.vector.qdrant_store import QdrantStore

pytestmark = pytest.mark.unit


def _reserve_worker(db_path: str, barrier, queue, worker_name: str) -> None:
    """Top-level worker for cross-process SQLite reservation test."""
    store = MutationStore(db_path)
    barrier.wait()
    try:
        record, created = store.begin_operation(
            user_id="alice",
            memory_id="race-memory",
            operation="update",
            payload={"text": worker_name},
            expected_version=1,
            claim_owner=worker_name,
            lease_seconds=30,
        )
        if not created:
            raise RuntimeError(f"Reservation was not newly created for {worker_name}")
        completed = store.complete_operation(
            record.operation_id,
            result={"id": "race-memory", "user_id": "alice", "text": worker_name},
            mark_version={
                "memory_id": "race-memory",
                "user_id": "alice",
                "create": False,
                "deleted": False,
            },
            fencing_token=record.fencing_token,
            owner=worker_name,
        )
        queue.put(
            (
                worker_name,
                "ok",
                completed.status if completed else None,
                store.get_current_version("race-memory"),
            )
        )
    except Exception as exc:  # noqa: BLE001
        queue.put(
            (worker_name, type(exc).__name__, str(exc), store.get_current_version("race-memory"))
        )


class TestVersionReservationAndLeases:
    def test_begin_expected_version_conflict_and_duplicate_complete_idempotent(self, tmp_path):
        store = MutationStore(str(tmp_path / "mutations.db"))
        assert store.set_created_version("m1", "alice") == 1
        with pytest.raises(VersionConflictError) as exc:
            store.begin_operation(
                user_id="alice",
                memory_id="m1",
                operation="update",
                payload={"text": "x"},
                expected_version=0,
            )
        assert exc.value.expected == 0 and exc.value.actual == 1

        record, created = store.begin_operation(
            user_id="alice",
            memory_id="m1",
            operation="update",
            payload={"text": "first"},
            expected_version=1,
            claim_owner="worker-a",
            lease_seconds=10,
        )
        assert created is True
        assert record.expected_version == 1 and record.reserved_version == 2
        assert record.fencing_token == 1 and record.lease_owner == "worker-a"

        completed = store.complete_operation(
            record.operation_id,
            result={"id": "m1", "user_id": "alice", "text": "first"},
            mark_version={
                "memory_id": "m1",
                "user_id": "alice",
                "create": False,
                "deleted": False,
            },
            fencing_token=record.fencing_token,
            owner="worker-a",
        )
        assert completed is not None and completed.status == "completed"
        assert store.get_current_version("m1") == 2
        assert store.get_committed_result("m1")["text"] == "first"

        # Replaying complete must be idempotent and must not bump the entity again.
        again = store.complete_operation(
            record.operation_id,
            result={"id": "m1", "user_id": "alice", "text": "first"},
            mark_version={
                "memory_id": "m1",
                "user_id": "alice",
                "create": False,
                "deleted": False,
            },
            fencing_token=record.fencing_token,
            owner="worker-a",
        )
        assert again is not None and again.status == "completed"
        assert store.get_current_version("m1") == 2

    def test_active_lease_conflict_and_fencing_rejects_old_owner(self, tmp_path):
        db_path = tmp_path / "mutations.db"
        store = MutationStore(str(db_path))
        store.set_created_version("m1", "alice")
        record, _ = store.begin_operation(
            user_id="alice",
            memory_id="m1",
            operation="update",
            payload={"text": "a"},
            expected_version=1,
            claim_owner="worker-a",
            lease_seconds=60,
        )
        with pytest.raises(OperationLeaseError):
            store.claim_operation(record.operation_id, owner="worker-b", lease_seconds=5)
        # Expire the lease deterministically instead of racing a short real-time sleep
        # that can elapse before the conflict assertion on slow CI runners.
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE memory_mutations SET lease_expires_at = ? WHERE operation_id = ?",
                ("2000-01-01T00:00:00+00:00", record.operation_id),
            )
            conn.commit()
        claimed = store.claim_operation(record.operation_id, owner="worker-b", lease_seconds=5)
        assert claimed is not None
        assert claimed.fencing_token == 2 and claimed.lease_owner == "worker-b"
        # Old worker's fencing token is rejected and cannot advance the generation.
        with pytest.raises(StaleOperationError):
            store.complete_operation(
                record.operation_id,
                result={"id": "m1", "user_id": "alice", "text": "stale"},
                mark_version={
                    "memory_id": "m1",
                    "user_id": "alice",
                    "create": False,
                    "deleted": False,
                },
                fencing_token=1,
                owner="worker-a",
            )
        assert store.get_current_version("m1") == 1
        completed = store.complete_operation(
            record.operation_id,
            result={"id": "m1", "user_id": "alice", "text": "fresh"},
            mark_version={
                "memory_id": "m1",
                "user_id": "alice",
                "create": False,
                "deleted": False,
            },
            fencing_token=claimed.fencing_token,
            owner="worker-b",
        )
        assert completed is not None
        assert store.get_current_version("m1") == 2
        assert store.get_committed_result("m1")["text"] == "fresh"

    def test_newer_reservation_supersedes_pending_and_stale_completion_rejected(self, tmp_path):
        store = MutationStore(str(tmp_path / "mutations.db"))
        store.set_created_version("m1", "alice")
        old, _ = store.begin_operation(
            user_id="alice",
            memory_id="m1",
            operation="update",
            payload={"text": "old"},
            expected_version=1,
            lease_seconds=0.01,
        )
        time.sleep(0.02)
        new, _ = store.begin_operation(
            user_id="alice",
            memory_id="m1",
            operation="update",
            payload={"text": "new"},
            expected_version=1,
            claim_owner="new-worker",
            lease_seconds=10,
        )
        stale_old = store.get_operation(old.operation_id)
        assert stale_old is not None and stale_old.status == "stale"
        store.complete_operation(
            new.operation_id,
            result={"id": "m1", "user_id": "alice", "text": "new"},
            mark_version={
                "memory_id": "m1",
                "user_id": "alice",
                "create": False,
                "deleted": False,
            },
            fencing_token=new.fencing_token,
            owner="new-worker",
        )
        # A late completion of the older operation can never overwrite the newer version.
        with pytest.raises(StaleOperationError):
            store.complete_operation(
                old.operation_id,
                result={"id": "m1", "user_id": "alice", "text": "old"},
                mark_version={
                    "memory_id": "m1",
                    "user_id": "alice",
                    "create": False,
                    "deleted": False,
                },
            )
        assert store.get_current_version("m1") == 2
        assert store.get_committed_result("m1")["text"] == "new"

    def test_completion_against_newer_committed_version_is_rejected(self, tmp_path):
        store = MutationStore(str(tmp_path / "mutations.db"))
        store.set_created_version("m1", "alice")
        old, _ = store.begin_operation(
            user_id="alice",
            memory_id="m1",
            operation="update",
            payload={"text": "old"},
            claim_owner="worker-old",
            lease_seconds=10,
        )
        store.bump_version("m1", "alice")  # direct/newer committed version = 2
        with pytest.raises(StaleOperationError):
            store.complete_operation(
                old.operation_id,
                result={"id": "m1", "user_id": "alice", "text": "old"},
                mark_version={
                    "memory_id": "m1",
                    "user_id": "alice",
                    "create": False,
                    "deleted": False,
                },
                fencing_token=old.fencing_token,
                owner="worker-old",
            )
        assert store.get_current_version("m1") == 2
        assert store.get_operation(old.operation_id).status == "stale"

    def test_multiprocess_sqlite_same_expected_version_only_one_wins(self, tmp_path):
        db_path = str(tmp_path / "shared.db")
        store = MutationStore(db_path)
        store.set_created_version("race-memory", "alice")
        ctx = mp.get_context("spawn")
        barrier = ctx.Barrier(2)
        queue = ctx.Queue()
        workers = [
            ctx.Process(target=_reserve_worker, args=(db_path, barrier, queue, "worker-a")),
            ctx.Process(target=_reserve_worker, args=(db_path, barrier, queue, "worker-b")),
        ]
        for proc in workers:
            proc.start()
        results = [queue.get(timeout=30) for _ in workers]
        for proc in workers:
            proc.join(timeout=30)
            assert proc.exitcode == 0
        success = [r for r in results if r[1] == "ok"]
        conflicts = [r for r in results if r[1] == "VersionConflictError"]
        assert len(success) == 1
        assert len(conflicts) == 1
        winner = success[0]
        assert winner[3] == 2
        reopened = MutationStore(db_path)
        assert reopened.get_current_version("race-memory") == 2
        assert reopened.get_committed_result("race-memory")["text"] == winner[0]

    def test_reconcile_claims_operation_and_never_replays_stale_version(self, tmp_path):
        from hippocampai.consistency import MemoryMutationCoordinator

        store = MutationStore(str(tmp_path / "mutations.db"))
        coordinator = MemoryMutationCoordinator(store)
        store.set_created_version("m1", "alice")
        stale, _ = store.begin_operation(
            user_id="alice", memory_id="m1", operation="update", payload={"text": "old"}
        )
        store.bump_version("m1", "alice")  # newer committed version 2 => stale is reserved 2
        called: list[str] = []

        def handler(record):
            called.append(record.operation_id)
            return {
                "result": {"ok": True},
                "_mark_version": {"memory_id": "m1", "user_id": "alice", "create": False},
            }

        outcome = coordinator.reconcile_pending(handler)
        assert outcome["stale"] == 1
        assert outcome["completed"] == 0
        assert called == []
        assert store.get_operation(stale.operation_id).status == "stale"
        assert store.get_current_version("m1") == 2


@asynccontextmanager
async def _dummy_write_lock():
    class _Held:
        def ensure_held(self):
            return None

    yield _Held()


class WordEmbedder:
    dimension = 32

    def __init__(self):
        self.encode_calls = 0
        self.single_calls = 0

    def encode(self, texts):
        self.encode_calls += 1
        vectors = []
        for text in texts:
            vec = np.zeros(self.dimension, dtype=np.float32)
            for word in re.findall(r"\w+", text.lower()):
                vec[int.from_bytes(word.encode()[:2], "little") % self.dimension] += 1.0
            norm = np.linalg.norm(vec)
            vectors.append(vec / norm if norm else vec)
        return np.array(vectors)

    def encode_single(self, text):
        self.single_calls += 1
        return self.encode([text])[0]


class NoopReranker:
    def rerank(self, query, candidates, top_k=20):
        return [(doc_id, text, score, 0.0) for doc_id, text, score in candidates][:top_k]


@pytest.fixture
def service_harness(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "hippocampai.vector.qdrant_store.QdrantClient", lambda **kwargs: QdrantClient(":memory:")
    )
    token = uuid.uuid4().hex[:10]
    qdrant = QdrantStore(
        url="http://127.0.0.1:6333",
        api_key="unused",
        collection_facts=f"phase26_facts_{token}",
        collection_prefs=f"phase26_prefs_{token}",
        dimension=32,
    )
    qdrant.write_lock = lambda user_id: _dummy_write_lock()
    embedder = WordEmbedder()
    store = MutationStore(str(tmp_path / "mutations.db"))
    lifecycle = LifecycleStateStore(str(tmp_path / "lifecycle.db"))
    redis_store = LocalMemoryKVStore(cache_ttl=60)
    service = MemoryManagementService(
        qdrant_store=qdrant,
        embedder=embedder,
        reranker=NoopReranker(),
        redis_store=redis_store,
        mutation_store=store,
        lifecycle_store=lifecycle,
        enable_conflict_resolution=False,
    )
    return service, qdrant, store, lifecycle, embedder, redis_store


class TestCoordinatedBatch:
    @pytest.mark.asyncio
    async def test_batch_reuses_precomputed_embeddings_and_coordinates_versions(
        self, service_harness
    ):
        service, qdrant, store, lifecycle, embedder, redis_store = service_harness
        items = [
            {"text": "alpha unique memory", "user_id": "alice", "type": "fact"},
            {"text": "beta unique memory", "user_id": "alice", "type": "fact"},
            {"text": "gamma preference memory", "user_id": "alice", "type": "preference"},
        ]
        detailed = await service.batch_create_memories_detailed(
            items,
            idempotency_keys=["b-key-1", "b-key-2", "b-key-3"],
            batch_id="batch-idem-test",
        )
        assert detailed["created"] == 3 and detailed["failed"] == 0
        assert embedder.encode_calls == 1 and embedder.single_calls == 0
        for memory in detailed["memories"]:
            assert store.get_current_version(memory.id) == 1
            op = store.get_operation_by_idempotency(
                "alice", f"b-key-{detailed['memories'].index(memory) + 1}"
            )
            assert op is not None and op.status == "completed"
        status = service.get_batch_status("batch-idem-test")
        assert status is not None
        assert status["status"] == "completed"
        assert status["completed"] == 3 and status["total"] == 3

        # Idempotent retry returns the same records without writing them again.
        upsert_calls = []
        original_bulk = qdrant.bulk_upsert
        original_upsert = qdrant.upsert

        def counting_bulk(*args, **kwargs):
            upsert_calls.append("bulk")
            return original_bulk(*args, **kwargs)

        def counting_upsert(*args, **kwargs):
            upsert_calls.append("single")
            return original_upsert(*args, **kwargs)

        qdrant.bulk_upsert = counting_bulk
        qdrant.upsert = counting_upsert
        retry = await service.batch_create_memories_detailed(
            items,
            idempotency_keys=["b-key-1", "b-key-2", "b-key-3"],
            batch_id="batch-idem-test",
        )
        assert {m.id for m in retry["memories"]} == {m.id for m in detailed["memories"]}
        assert retry["failed"] == 0
        assert upsert_calls == []

    @pytest.mark.asyncio
    async def test_batch_detects_in_batch_and_persisted_duplicates(self, service_harness):
        service, qdrant, store, lifecycle, embedder, redis_store = service_harness
        first = {
            "text": "Alice keeps a violet telescope",
            "user_id": "alice",
            "type": "fact",
        }
        batch = [
            dict(first),
            dict(first),
            {"text": "Unrelated fact about trains", "user_id": "alice"},
        ]
        detailed = await service.batch_create_memories_detailed(
            batch, check_duplicates=True, continue_on_error=True
        )
        assert detailed["created"] == 2
        assert detailed["skipped"] == 1
        assert detailed["failed"] == 0

        # Second batch persisted duplicate is skipped as well.
        again = await service.batch_create_memories_detailed(
            [dict(first)], check_duplicates=True, continue_on_error=True
        )
        assert again["created"] == 0 and again["skipped"] == 1

    @pytest.mark.asyncio
    async def test_batch_explicit_partial_failure_and_durable_progress(self, service_harness):
        service, qdrant, store, lifecycle, embedder, redis_store = service_harness
        items = [
            {"text": "good batch memory one", "user_id": "alice", "type": "fact"},
            {"text": "bad batch memory two", "user_id": "alice", "type": "fact"},
        ]

        # Bulk path fails, then per-item fallback fails only the second record.
        def failing_bulk(**kwargs):
            raise RuntimeError("bulk unavailable")

        original_upsert = qdrant.upsert

        def selective_upsert(collection_name, id, vector, payload):
            if payload.get("text") == "bad batch memory two":
                raise RuntimeError("poison record")
            return original_upsert(
                collection_name=collection_name, id=id, vector=vector, payload=payload
            )

        qdrant.bulk_upsert = failing_bulk
        qdrant.upsert = selective_upsert
        with pytest.raises(BatchPartialFailureError) as exc:
            await service.batch_create_memories(items, batch_id="partial-batch")
        error = exc.value
        assert error.batch_id == "partial-batch"
        assert len(error.created) == 1
        assert len(error.errors) == 1
        assert error.errors[0]["error_type"] == "RuntimeError"

        status = service.get_batch_status("partial-batch")
        assert status is not None
        assert status["status"] == "partial"
        assert status["completed"] == 1 and status["failed"] == 1
        # Good item is durably committed at generation 1; failed item's pending op has attempts recorded.
        good = error.created[0]
        assert store.get_current_version(good.id) == 1
        failed_id = error.errors[0]["memory_id"]
        failed_op = store.list_operations(memory_id=failed_id)
        assert failed_op and failed_op[0].attempts == 1

        # Restore a working Qdrant path and verify continue_on_error success path.
        qdrant.bulk_upsert = QdrantStore.bulk_upsert.__get__(qdrant, QdrantStore)
        qdrant.upsert = original_upsert
        result = await service.batch_create_memories_detailed(
            [{"text": "good batch memory three", "user_id": "alice"}],
            continue_on_error=True,
        )
        assert result["created"] == 1 and result["failed"] == 0


class TestAccessTrackingConsistency:
    @pytest.mark.asyncio
    async def test_access_tracking_never_overwrites_concurrent_update_or_delete(
        self, service_harness
    ):
        service, qdrant, store, lifecycle, embedder, redis_store = service_harness
        memory = await service.create_memory(
            text="original text",
            user_id="alice",
            memory_type="fact",
            metadata={"trust": {"score": 0.9}, "keep": "yes"},
        )
        # Access tracking tasks carry stale snapshots.
        stale = memory.model_copy(deep=True)
        stale.access_count += 1
        tasks = [
            asyncio.create_task(service._update_memory_access(stale.model_copy(deep=True)))
            for _ in range(20)
        ]
        update = await service.update_memory(
            memory.id, text="newer text", metadata={"new_field": 7}
        )
        assert update is not None and update.text == "newer text"
        await asyncio.gather(*tasks)

        current = await service.get_memory(memory.id, track_access=False)
        assert current is not None
        assert current.text == "newer text"
        assert current.metadata["keep"] == "yes"
        assert current.metadata["new_field"] == 7
        assert current.metadata["trust"] == {"score": 0.9}
        persisted = lifecycle.get("memory_access", memory.id)
        assert persisted is not None and persisted["access_count"] == 20
        temperature = await service.get_memory_temperature(memory.id, user_id="alice")
        assert temperature is not None and temperature["access_count"] == 20

        # Concurrent delete and stale read tracking: deleted memory stays deleted and
        # access stats for the forgotten memory are cleaned up.
        deleted = await service.delete_memory(memory.id)
        assert deleted is True
        await service._update_memory_access(stale.model_copy(deep=True))
        assert await service.get_memory(memory.id, track_access=False) is None
        assert lifecycle.get("memory_access", memory.id) is None
        assert (
            qdrant.get(
                memory.collection_name(qdrant.collection_facts, qdrant.collection_prefs), memory.id
            )
            is None
        )
