"""Tests for durable SQLite jobs and durable background task integration."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio

from hippocampai.jobs.queue import JobStatus, SQLiteJobQueue
from hippocampai.services.background_tasks import BackgroundTaskManager

pytestmark = pytest.mark.unit


@pytest_asyncio.fixture
async def queue(tmp_path):
    q = SQLiteJobQueue(
        str(tmp_path / "jobs.db"),
        default_max_retries=2,
        retry_backoff_seconds=1.0,
    )
    await q.connect()
    yield q
    await q.close()


class TestSQLiteJobQueue:
    @pytest.mark.asyncio
    async def test_enqueue_priority_claim_complete_and_stats(self, queue):
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        low = await queue.enqueue("low", {"n": 1}, priority=0, run_at=base)
        high = await queue.enqueue("high", {"n": 2}, priority=10, run_at=base)
        future = await queue.enqueue("future", run_at=base + timedelta(hours=1), priority=100)

        first = await queue.claim_next(now=base)
        assert first is not None and first.id == high.id
        assert first.status == JobStatus.RUNNING
        assert first.attempts == 1
        completed = await queue.complete(first.id, {"ok": True}, now=base)
        assert completed is not None
        assert completed.status == JobStatus.COMPLETED
        assert completed.result == {"ok": True}

        second = await queue.claim_next(now=base)
        assert second is not None and second.id == low.id
        assert await queue.claim_next(now=base) is None
        assert (await queue.get_job(future.id)).status == JobStatus.PENDING

        stats = await queue.stats()
        assert stats["total"] == 3
        assert stats["by_status"] == {"pending": 1, "completed": 1, "running": 1}

    @pytest.mark.asyncio
    async def test_job_key_dedupe_replace_cancel_and_persistence(self, tmp_path):
        path = str(tmp_path / "persist.db")
        q = SQLiteJobQueue(path)
        await q.connect()
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        job = await q.enqueue("type", {"v": 1}, job_key="unique", run_at=base)
        duplicate = await q.enqueue("type", {"v": 2}, job_key="unique", run_at=base)
        assert duplicate.id == job.id
        assert duplicate.payload == {"v": 1}

        replaced = await q.enqueue("type2", {"v": 3}, job_key="unique", run_at=base, replace=True)
        assert replaced.id == job.id
        assert replaced.job_type == "type2"
        assert replaced.payload == {"v": 3}

        assert await q.cancel_job(job.id, now=base) is True
        assert (await q.get_job(job.id)).status == JobStatus.CANCELLED
        assert await q.claim_next(now=base) is None

        pending = await q.enqueue("persist", run_at=base)
        await q.close()

        reopened = SQLiteJobQueue(path)
        await reopened.connect()
        loaded = await reopened.get_job(pending.id)
        assert loaded is not None
        assert loaded.job_key is None
        assert loaded.payload == {}
        await reopened.close()

    @pytest.mark.asyncio
    async def test_failure_retry_backoff_and_exhaustion(self, queue):
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        await queue.enqueue("fail", run_at=base)
        claim1 = await queue.claim_next(now=base)
        assert claim1.attempts == 1
        failed1 = await queue.fail(claim1.id, "boom", now=base)
        assert failed1.status == JobStatus.PENDING
        assert failed1.last_error == "boom"
        assert failed1.run_at == base + timedelta(seconds=1)

        assert await queue.claim_next(now=base) is None
        claim2 = await queue.claim_next(now=base + timedelta(seconds=1))
        assert claim2.attempts == 2
        failed2 = await queue.fail(claim2.id, "boom2", now=base + timedelta(seconds=1))
        assert failed2.status == JobStatus.PENDING
        assert failed2.run_at == base + timedelta(seconds=3)

        claim3 = await queue.claim_next(now=base + timedelta(seconds=3))
        assert claim3.attempts == 3
        failed3 = await queue.fail(claim3.id, "boom3", now=base + timedelta(seconds=3))
        assert failed3.status == JobStatus.FAILED
        assert failed3.attempts == 3
        assert await queue.claim_next(now=base + timedelta(hours=1)) is None

    @pytest.mark.asyncio
    async def test_recurring_schedule_disable_and_recovery(self, queue):
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        rec = await queue.upsert_recurring(
            "maintenance:test",
            "expire_memories",
            interval_seconds=60,
            scheduled_at=base,
        )
        again = await queue.upsert_recurring(
            "maintenance:test",
            "expire_memories",
            interval_seconds=60,
            scheduled_at=base + timedelta(hours=1),
        )
        assert again.id == rec.id
        assert again.run_at == base  # existing schedule preserved

        claim = await queue.claim_next(now=base)
        assert claim.id == rec.id
        completed = await queue.complete(claim.id, {"expired": 1}, now=base)
        assert completed.status == JobStatus.PENDING
        assert completed.run_at == base + timedelta(seconds=60)
        assert completed.attempts == 0
        assert completed.result == {"expired": 1}
        assert await queue.claim_next(now=base + timedelta(seconds=59)) is None

        await queue.deactivate_recurring("maintenance:test")
        assert await queue.claim_next(now=base + timedelta(seconds=60)) is None
        reactivated = await queue.upsert_recurring(
            "maintenance:test", "expire_memories", interval_seconds=60
        )
        assert reactivated.enabled is True
        reactivated_claim = await queue.claim_next(
            now=datetime.now(timezone.utc) + timedelta(minutes=2)
        )
        assert reactivated_claim is not None
        await queue.complete(reactivated_claim.id, {"expired": 0})

        # Recover a job left running by a crashed process.
        base2 = datetime(2026, 2, 1, tzinfo=timezone.utc)
        stale = await queue.enqueue("crash", run_at=base2)
        await queue.claim_next(now=base2)
        assert await queue.recover_stale_running(now=base2) == 1
        recovered = await queue.get_job(stale.id)
        assert recovered.status == JobStatus.PENDING
        assert recovered.attempts == 0
        assert recovered.started_at is None


class FakeService:
    def __init__(self):
        self.expired_calls = 0

    async def expire_memories(self):
        self.expired_calls += 1
        return 2


class TestDurableBackgroundTasks:
    @pytest.mark.asyncio
    async def test_register_recurring_and_run_due_job(self, tmp_path):
        queue = SQLiteJobQueue(str(tmp_path / "bg.db"))
        await queue.connect()
        service = FakeService()
        manager = BackgroundTaskManager(
            service=service,
            auto_dedup_enabled=False,
            auto_consolidation_enabled=False,
            job_queue=queue,
            job_poll_seconds=60,
        )
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        job = await queue.enqueue("expire_memories", {}, run_at=base)
        processed = await manager.run_due_jobs(now=base)
        assert len(processed) == 1
        assert processed[0]["status"] == "completed"
        assert processed[0]["result"] == {"expired": 2}
        assert (await queue.get_job(job.id)).status == JobStatus.COMPLETED
        assert service.expired_calls == 1

        await manager.start()
        try:
            expiration = await queue.get_job_by_key("maintenance:expiration")
            assert expiration is not None and expiration.status == JobStatus.PENDING
            assert expiration.interval_seconds == int(manager.expiration_interval_hours * 3600)
            assert await queue.get_job_by_key("maintenance:deduplication") is None
            status = await manager.get_status_async()
            assert status["durable_jobs"] is True
            assert status["jobs"]["total"] >= 1
        finally:
            await manager.stop()
            await queue.close()

    @pytest.mark.asyncio
    async def test_worker_loop_executes_due_job(self, tmp_path):
        queue = SQLiteJobQueue(str(tmp_path / "worker.db"))
        await queue.connect()
        service = FakeService()
        manager = BackgroundTaskManager(
            service=service,
            auto_dedup_enabled=False,
            auto_consolidation_enabled=False,
            job_queue=queue,
            job_poll_seconds=0.05,
        )
        await manager.start()
        try:
            job = await queue.enqueue(
                "expire_memories",
                {},
                run_at=datetime.now(timezone.utc) - timedelta(seconds=1),
            )
            deadline = asyncio.get_running_loop().time() + 3.0
            while asyncio.get_running_loop().time() < deadline:
                current = await queue.get_job(job.id)
                if current is not None and current.status == JobStatus.COMPLETED:
                    break
                await asyncio.sleep(0.02)
            current = await queue.get_job(job.id)
            assert current is not None and current.status == JobStatus.COMPLETED
            assert current.result == {"expired": 2}
            assert service.expired_calls == 1
        finally:
            await manager.stop()
            await queue.close()
