"""Unit tests for bounded local cache limits and durable job leases/dead-letter."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio

from hippocampai.jobs.queue import JobStatus, SQLiteJobQueue
from hippocampai.storage.local_store import (
    LocalMemoryKVStore,
    LocalRedisKVStore,
    create_memory_kv_store,
)

pytestmark = pytest.mark.unit


class TestBoundedLocalCache:
    def test_entry_limit_evicts_lru_and_get_refreshes(self):
        store = LocalRedisKVStore(max_entries=2)
        store._set_raw("a", "one")
        store._set_raw("b", "two")
        assert store._get_raw("a") == "one"  # refresh a
        store._set_raw("c", "three")
        assert store._get_raw("b") is None
        assert store._get_raw("a") == "one"
        assert store._get_raw("c") == "three"
        assert store.stats()["entries"] == 2

    def test_memory_limit_and_oversized_entry(self):
        store = LocalRedisKVStore(max_entries=100, max_bytes=9)
        store._set_raw("a", "12345")
        assert store._get_raw("a") == "12345"
        store._set_raw("b", "67890")
        # Adding b exceeds 9 bytes and evicts the oldest key a.
        assert store._get_raw("a") is None
        assert store._get_raw("b") == "67890"
        assert store.stats()["bytes"] <= 9
        store._set_raw("huge", "x" * 100)
        assert store._get_raw("huge") is None
        assert store.stats()["bytes"] <= 9

    def test_ttl_expiry_and_set_accounting(self):
        store = LocalRedisKVStore(max_entries=2, max_bytes=100)
        store._set_raw("ttl", "value", ttl_seconds=0.001)
        import time

        time.sleep(0.01)
        assert store._get_raw("ttl") is None
        assert store._sadd("members", "a", "b") == 2
        assert store._srem("members", "a") == 1
        assert store._srem("members", "b") == 1
        assert store.stats()["bytes"] == 0

    @pytest.mark.asyncio
    async def test_kv_store_factory_passes_limits_and_evicts(self):
        kv = await create_memory_kv_store(
            redis_url="redis://unused",
            cache_ttl=60,
            backend="local",
            max_entries=2,
            max_bytes=1000,
        )
        try:
            assert isinstance(kv, LocalMemoryKVStore)
            await kv.store.set("k1", {"v": 1})
            await kv.store.set("k2", {"v": 2})
            await kv.store.set("k3", {"v": 3})
            assert await kv.store.size() == 2
            assert await kv.store.get("k1") is None
            assert kv.store.stats()["max_entries"] == 2
        finally:
            await kv.close()


@pytest_asyncio.fixture
async def queue(tmp_path):
    q = SQLiteJobQueue(str(tmp_path / "jobs.db"), default_max_retries=2)
    await q.connect()
    yield q
    await q.close()


class TestJobLeasesAndDeadLetter:
    @pytest.mark.asyncio
    async def test_claim_heartbeat_fencing_and_stale_worker_rejection(self, queue):
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        job = await queue.enqueue("work", {"n": 1}, run_at=base)
        claimed = await queue.claim_next(now=base, worker_id="worker-1", lease_seconds=30)
        assert claimed is not None
        assert claimed.lease_owner == "worker-1"
        assert claimed.fencing_token == 1
        assert claimed.lease_expires_at == base + timedelta(seconds=30)

        extended = await queue.heartbeat(
            job.id,
            worker_id="worker-1",
            fencing_token=1,
            lease_seconds=60,
            now=base + timedelta(seconds=10),
        )
        assert extended is not None
        assert extended.lease_expires_at == base + timedelta(seconds=70)

        # Stale fencing token or wrong worker cannot complete/heartbeat.
        assert (
            await queue.heartbeat(job.id, worker_id="worker-2", fencing_token=1, now=base) is None
        )
        assert await queue.heartbeat(job.id, worker_id="worker-1", fencing_token=0) is None
        assert (
            await queue.complete(
                job.id,
                {"ok": True},
                now=base + timedelta(seconds=20),
                worker_id="worker-1",
                fencing_token=0,
            )
            is None
        )
        assert (await queue.get_job(job.id)).status == JobStatus.RUNNING
        completed = await queue.complete(
            job.id,
            {"ok": True},
            now=base + timedelta(seconds=20),
            worker_id="worker-1",
            fencing_token=1,
        )
        assert completed is not None and completed.status == JobStatus.COMPLETED
        assert completed.lease_owner is None and completed.lease_expires_at is None

    @pytest.mark.asyncio
    async def test_expired_lease_recovery_only_requeues_expired(self, queue):
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        await queue.enqueue("expired", run_at=base)
        await queue.enqueue("live", run_at=base)
        first = await queue.claim_next(now=base, worker_id="w1", lease_seconds=10)
        second = await queue.claim_next(now=base, worker_id="w2", lease_seconds=100)
        assert first is not None and second is not None

        assert await queue.recover_expired_leases(now=base + timedelta(seconds=5)) == 0
        assert await queue.recover_expired_leases(now=base + timedelta(seconds=11)) == 1
        recovered = await queue.get_job(first.id)
        assert recovered is not None and recovered.status == JobStatus.PENDING
        assert recovered.lease_owner is None and recovered.attempts == 0
        still_running = await queue.get_job(second.id)
        assert still_running is not None and still_running.status == JobStatus.RUNNING

    @pytest.mark.asyncio
    async def test_dead_letter_move_list_and_requeue(self, queue):
        job = await queue.enqueue("failing", run_at=datetime.now(timezone.utc))
        claimed = await queue.claim_next(
            now=datetime.now(timezone.utc), worker_id="w1", lease_seconds=5
        )
        failed = await queue.fail(claimed.id, "permanent error")
        assert failed is not None and failed.status == JobStatus.PENDING  # retryable

        dead = await queue.move_to_dead_letter(job.id, "operator quarantine")
        assert dead is not None and dead.status == JobStatus.DEAD_LETTER
        assert dead.last_error == "operator quarantine"
        assert [j.id for j in await queue.list_dead_letters()] == [job.id]

        requeued = await queue.requeue_dead_letter(job.id)
        assert requeued is not None and requeued.status == JobStatus.PENDING
        assert requeued.attempts == 0 and requeued.last_error is None
        assert await queue.requeue_dead_letter(job.id) is None
        assert await queue.list_dead_letters() == []
