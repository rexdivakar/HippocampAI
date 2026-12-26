"""Unit tests for lease-fenced background worker wiring and dead-letter admin routes."""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from fastapi import HTTPException
from fastapi.testclient import TestClient

from hippocampai.api import async_app
from hippocampai.jobs.queue import JobStatus, SQLiteJobQueue
from hippocampai.services.background_tasks import BackgroundTaskManager

pytestmark = pytest.mark.unit


@pytest_asyncio.fixture
async def queue(tmp_path):
    q = SQLiteJobQueue(str(tmp_path / "jobs.db"))
    await q.connect()
    yield q
    await q.close()


class QuickService:
    def __init__(self):
        self.expired_calls = 0

    async def expire_memories(self):
        self.expired_calls += 1
        return 3


class HeartbeatService:
    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def expire_memories(self):
        self.started.set()
        await self.release.wait()
        return {"expired": 1}


class CancellableService:
    def __init__(self):
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def expire_memories(self):
        self.started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        return {"expired": 0}


class ConcurrencyService:
    def __init__(self):
        self.active = 0
        self.max_active = 0
        self.started = 0
        self.two_started = asyncio.Event()
        self.release = asyncio.Event()

    async def expire_memories(self):
        self.started += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        if self.started >= 2:
            self.two_started.set()
        await self.release.wait()
        self.active -= 1
        return {"expired": 1}


async def _wait_until(predicate, timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if await predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition was not met before timeout")


class TestLeaseFencedWorker:
    @pytest.mark.asyncio
    async def test_run_due_jobs_completes_with_fencing_token(self, queue):
        service = QuickService()
        manager = BackgroundTaskManager(
            service=service,
            auto_dedup_enabled=False,
            auto_consolidation_enabled=False,
            job_queue=queue,
            worker_id="worker-test",
            lease_seconds=30,
        )
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        job = await queue.enqueue("expire_memories", {}, run_at=base)
        processed = await manager.run_due_jobs(now=base, limit=1)
        assert len(processed) == 1
        assert processed[0]["status"] == "completed"
        stored = await queue.get_job(job.id)
        assert stored is not None
        assert stored.status == JobStatus.COMPLETED
        assert stored.lease_owner is None
        assert stored.fencing_token == 1
        assert service.expired_calls == 1

    @pytest.mark.asyncio
    async def test_heartbeat_extends_lease_during_long_job(self, queue):
        service = HeartbeatService()
        manager = BackgroundTaskManager(
            service=service,
            auto_dedup_enabled=False,
            auto_consolidation_enabled=False,
            job_queue=queue,
            job_poll_seconds=0.05,
            lease_seconds=1.0,
            heartbeat_interval_seconds=0.05,
        )
        await manager.start()
        try:
            job = await queue.enqueue(
                "expire_memories", {}, run_at=datetime.now(timezone.utc) - timedelta(seconds=1)
            )
            await asyncio.wait_for(service.started.wait(), timeout=2.0)
            initial = await queue.get_job(job.id)
            assert initial is not None and initial.lease_owner == manager.worker_id
            assert initial.lease_expires_at is not None
            await asyncio.sleep(0.18)
            extended = await queue.get_job(job.id)
            assert extended is not None
            assert extended.lease_expires_at is not None
            assert extended.lease_expires_at > initial.lease_expires_at
            service.release.set()
            await _wait_until(
                lambda: _job_is_completed(queue, job.id),
                timeout=3.0,
            )
            stored = await queue.get_job(job.id)
            assert stored is not None and stored.status == JobStatus.COMPLETED
            assert stored.lease_owner is None
        finally:
            service.release.set()
            await manager.stop()

    @pytest.mark.asyncio
    async def test_lease_loss_cancels_execution_without_overwriting(self, queue):
        service = CancellableService()
        manager = BackgroundTaskManager(
            service=service,
            auto_dedup_enabled=False,
            auto_consolidation_enabled=False,
            job_queue=queue,
            job_poll_seconds=0.05,
            lease_seconds=1.0,
            heartbeat_interval_seconds=0.05,
        )
        await manager.start()
        try:
            job = await queue.enqueue(
                "expire_memories", {}, run_at=datetime.now(timezone.utc) - timedelta(seconds=1)
            )
            await asyncio.wait_for(service.started.wait(), timeout=2.0)
            requeued = await queue.recover_expired_leases(
                now=datetime.now(timezone.utc) + timedelta(hours=1)
            )
            assert requeued == 1
            await asyncio.wait_for(service.cancelled.wait(), timeout=2.0)
            stored = await queue.get_job(job.id)
            assert stored is not None
            assert stored.status == JobStatus.PENDING
            assert stored.lease_owner is None
            assert stored.attempts == 0
        finally:
            await manager.stop()

    @pytest.mark.asyncio
    async def test_worker_respects_max_concurrency_backpressure(self, queue):
        service = ConcurrencyService()
        manager = BackgroundTaskManager(
            service=service,
            auto_dedup_enabled=False,
            auto_consolidation_enabled=False,
            job_queue=queue,
            job_poll_seconds=0.05,
            lease_seconds=10.0,
            max_concurrent_jobs=2,
        )
        await manager.start()
        try:
            base = datetime.now(timezone.utc) - timedelta(seconds=1)
            jobs = [await queue.enqueue("expire_memories", {}, run_at=base) for _ in range(3)]
            await asyncio.wait_for(service.two_started.wait(), timeout=3.0)
            assert service.max_active == 2
            pending = [await queue.get_job(job.id) for job in jobs]
            assert any(job is not None and job.status == JobStatus.PENDING for job in pending)
            service.release.set()
            await _wait_until(lambda: _all_completed(queue, jobs), timeout=3.0)
            assert service.max_active <= 2
            status = await manager.get_status_async()
            assert status["config"]["max_concurrent_jobs"] == 2
            assert status["config"]["active_jobs"] == 0
        finally:
            service.release.set()
            await manager.stop()

    @pytest.mark.asyncio
    async def test_graceful_stop_releases_lease_for_requeue(self, queue):
        service = CancellableService()
        manager = BackgroundTaskManager(
            service=service,
            auto_dedup_enabled=False,
            auto_consolidation_enabled=False,
            job_queue=queue,
            job_poll_seconds=0.05,
            lease_seconds=30.0,
        )
        await manager.start()
        job = await queue.enqueue(
            "expire_memories", {}, run_at=datetime.now(timezone.utc) - timedelta(seconds=1)
        )
        await asyncio.wait_for(service.started.wait(), timeout=2.0)
        await manager.stop()
        await asyncio.wait_for(service.cancelled.wait(), timeout=2.0)
        stored = await queue.get_job(job.id)
        assert stored is not None
        assert stored.status == JobStatus.PENDING
        assert stored.lease_owner is None
        assert stored.attempts == 0


async def _job_is_completed(queue: SQLiteJobQueue, job_id: str) -> bool:
    current = await queue.get_job(job_id)
    return current is not None and current.status == JobStatus.COMPLETED


async def _all_completed(queue: SQLiteJobQueue, jobs: list) -> bool:
    for job in jobs:
        current = await queue.get_job(job.id)
        if current is None or current.status != JobStatus.COMPLETED:
            return False
    return True


class TestDeadLetterAdminRoutes:
    @pytest.mark.asyncio
    async def test_dead_letter_list_move_and_requeue_functions(self, queue, monkeypatch):
        monkeypatch.setattr(async_app, "_job_queue", queue)
        job = await queue.enqueue("work", {}, run_at=datetime.now(timezone.utc))
        moved = await async_app.move_background_job_to_dead_letter(
            job.id, reason="operator quarantine"
        )
        assert moved["status"] == "dead_letter"
        assert moved["last_error"] == "operator quarantine"

        listed = await async_app.list_background_dead_letters(limit=10)
        assert listed["durable_jobs"] is True
        assert [item["id"] for item in listed["jobs"]] == [job.id]

        requeued = await async_app.requeue_background_dead_letter(job.id)
        assert requeued["status"] == "pending"
        assert requeued["attempts"] == 0

        with pytest.raises(HTTPException) as exc:
            await async_app.requeue_background_dead_letter(job.id)
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_dead_letter_rejects_completed_job_and_disabled_queue(self, queue, monkeypatch):
        monkeypatch.setattr(async_app, "_job_queue", queue)
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        job = await queue.enqueue("work", {}, run_at=base)
        claimed = await queue.claim_next(now=base, worker_id="w1")
        assert claimed is not None
        await queue.complete(job.id, {"ok": True}, now=base)
        with pytest.raises(HTTPException) as exc:
            await async_app.move_background_job_to_dead_letter(job.id)
        assert exc.value.status_code == 409

        monkeypatch.setattr(async_app, "_job_queue", None)
        with pytest.raises(HTTPException) as disabled:
            await async_app.move_background_job_to_dead_letter("missing")
        assert disabled.value.status_code == 503
        assert (await async_app.list_background_dead_letters()) == {
            "durable_jobs": False,
            "jobs": [],
        }

    def test_admin_route_requires_admin_via_http(self, queue, monkeypatch):
        user_id = str(uuid.uuid4())
        auth = MagicMock()
        auth.validate_api_key = AsyncMock(
            return_value={
                "user_id": user_id,
                "api_key_id": "key",
                "tier": "admin",
                "scopes": ["memories:read", "memories:write"],
            }
        )
        auth.get_user = AsyncMock(return_value=SimpleNamespace(is_admin=True))
        auth.log_api_usage = AsyncMock()
        monkeypatch.setenv("USER_AUTH_ENABLED", "true")
        monkeypatch.setattr(async_app.app.state, "user_auth_enabled", True, raising=False)
        monkeypatch.setattr(async_app.app.state, "auth_service", auth, raising=False)
        monkeypatch.setattr(async_app.app.state, "rate_limiter", None, raising=False)
        monkeypatch.setattr(async_app.app.state, "audit_logger", None, raising=False)
        monkeypatch.setattr(async_app, "_job_queue", queue)
        client = TestClient(async_app.app, headers={"Authorization": "Bearer test-key"})
        response = client.get("/v1/background/jobs/dead-letter")
        assert response.status_code == 200
        assert response.json() == {"durable_jobs": True, "jobs": []}

        auth.get_user = AsyncMock(return_value=SimpleNamespace(is_admin=False))
        forbidden = client.get("/v1/background/jobs/dead-letter")
        assert forbidden.status_code == 403
