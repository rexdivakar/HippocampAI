"""Tests for Phase 14 scheduled reconciliation/retention maintenance jobs."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient

from hippocampai.jobs.queue import JobStatus, SQLiteJobQueue
from hippocampai.services.background_tasks import BackgroundTaskManager

pytestmark = pytest.mark.unit


@pytest_asyncio.fixture
async def queue(tmp_path):
    q = SQLiteJobQueue(str(tmp_path / "jobs.db"))
    await q.connect()
    yield q
    await q.close()


class MaintenanceService:
    def __init__(self):
        self.reconcile_calls: list[int] = []
        self.orphan_calls: list[dict] = []
        self.retention_calls: list[dict] = []
        self.expired_calls = 0

    async def expire_memories(self):
        self.expired_calls += 1
        return 0

    def consistency_status(self):
        return {"enabled": True, "pending_operations": 0}

    async def reconcile_pending_mutations(self, limit: int = 100):
        self.reconcile_calls.append(limit)
        return {
            "enabled": True,
            "checked": 2,
            "completed": 2,
            "compensated": 0,
            "failed": 0,
        }

    def reconcile_orphan_memories(self, user_id=None, limit=10000):
        self.orphan_calls.append({"user_id": user_id, "limit": limit})
        return {"enabled": True, "orphans_found": 1, "orphans_deleted": 1}

    async def apply_retention_policies(self, user_id=None, dry_run=False):
        self.retention_calls.append({"user_id": user_id, "dry_run": dry_run})
        return {"deleted": 0, "policies_applied": 1, "decisions": []}


class DisabledService(MaintenanceService):
    def consistency_status(self):
        return {"enabled": False}


class LegacyService:
    async def expire_memories(self):
        return 0


class TestScheduledMaintenance:
    @pytest.mark.asyncio
    async def test_execute_reconciliation_job_with_orphan_purge(self, queue):
        service = MaintenanceService()
        manager = BackgroundTaskManager(
            service=service,
            auto_dedup_enabled=False,
            auto_consolidation_enabled=False,
            job_queue=queue,
            worker_id="maintenance-worker",
            lease_seconds=30,
        )
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        job = await queue.enqueue(
            "reconcile_mutations",
            {"limit": 25, "purge_orphans": True, "user_id": "alice", "orphan_limit": 50},
            run_at=base,
        )
        processed = await manager.run_due_jobs(now=base, limit=1)
        assert len(processed) == 1
        assert processed[0]["status"] == "completed"
        assert service.reconcile_calls == [25]
        assert service.orphan_calls == [{"user_id": "alice", "limit": 50}]
        assert processed[0]["result"]["orphans"]["orphans_deleted"] == 1
        stored = await queue.get_job(job.id)
        assert stored is not None and stored.status == JobStatus.COMPLETED
        assert stored.fencing_token == 1

    @pytest.mark.asyncio
    async def test_execute_retention_job_payload_controls(self, queue):
        service = MaintenanceService()
        manager = BackgroundTaskManager(
            service=service,
            auto_dedup_enabled=False,
            auto_consolidation_enabled=False,
            job_queue=queue,
        )
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        await queue.enqueue(
            "retention_policies",
            {"user_id": "alice", "dry_run": True},
            run_at=base,
        )
        processed = await manager.run_due_jobs(now=base, limit=1)
        assert processed[0]["status"] == "completed"
        assert service.retention_calls == [{"user_id": "alice", "dry_run": True}]

    @pytest.mark.asyncio
    async def test_start_registers_enabled_maintenance_schedules(self, queue):
        service = MaintenanceService()
        manager = BackgroundTaskManager(
            service=service,
            auto_dedup_enabled=False,
            auto_consolidation_enabled=False,
            job_queue=queue,
            job_poll_seconds=60,
            reconciliation_interval_seconds=123,
            retention_policy_interval_seconds=456,
        )
        await manager.start()
        try:
            reconciliation = await queue.get_job_by_key("maintenance:reconciliation")
            retention = await queue.get_job_by_key("maintenance:retention")
            assert reconciliation is not None and reconciliation.status == JobStatus.PENDING
            assert reconciliation.interval_seconds == 123
            assert retention is not None and retention.status == JobStatus.PENDING
            assert retention.interval_seconds == 456
            status = await manager.get_status_async()
            assert status["config"]["reconciliation_interval_seconds"] == 123
            assert status["config"]["retention_policy_interval_seconds"] == 456
        finally:
            await manager.stop()

    @pytest.mark.asyncio
    async def test_start_skips_disabled_and_unavailable_maintenance_jobs(self, queue):
        disabled = BackgroundTaskManager(
            service=DisabledService(),
            auto_dedup_enabled=False,
            auto_consolidation_enabled=False,
            job_queue=queue,
            job_poll_seconds=60,
        )
        await disabled.start()
        try:
            assert await queue.get_job_by_key("maintenance:reconciliation") is None
            # Retention remains available even when mutation coordination is disabled.
            retention = await queue.get_job_by_key("maintenance:retention")
            assert retention is not None
        finally:
            await disabled.stop()

        legacy = BackgroundTaskManager(
            service=LegacyService(),
            auto_dedup_enabled=False,
            auto_consolidation_enabled=False,
            job_queue=queue,
            job_poll_seconds=60,
        )
        await legacy.start()
        try:
            assert await queue.get_job_by_key("maintenance:reconciliation") is None
            legacy_retention = await queue.get_job_by_key("maintenance:retention")
            assert legacy_retention is None or legacy_retention.enabled is False
        finally:
            await legacy.stop()

    @pytest.mark.asyncio
    async def test_worker_loop_runs_due_maintenance_jobs(self, queue):
        service = MaintenanceService()
        manager = BackgroundTaskManager(
            service=service,
            auto_dedup_enabled=False,
            auto_consolidation_enabled=False,
            job_queue=queue,
            job_poll_seconds=0.05,
            lease_seconds=10,
        )
        await manager.start()
        try:
            base = datetime.now(timezone.utc) - timedelta(seconds=1)
            reconcile_job = await queue.enqueue("reconcile_mutations", {"limit": 10}, run_at=base)
            retention_job = await queue.enqueue(
                "retention_policies", {"dry_run": False}, run_at=base
            )
            deadline = asyncio.get_running_loop().time() + 3.0
            while asyncio.get_running_loop().time() < deadline:
                current = [await queue.get_job(j.id) for j in (reconcile_job, retention_job)]
                if all(j is not None and j.status == JobStatus.COMPLETED for j in current):
                    break
                await asyncio.sleep(0.02)
            assert service.reconcile_calls == [10]
            assert service.retention_calls == [{"user_id": None, "dry_run": False}]
        finally:
            await manager.stop()

    @pytest.mark.asyncio
    async def test_unknown_or_unavailable_job_types_fail_cleanly(self, queue):
        service = LegacyService()
        manager = BackgroundTaskManager(
            service=service,
            auto_dedup_enabled=False,
            auto_consolidation_enabled=False,
            job_queue=queue,
        )
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        reconcile_job = await queue.enqueue("reconcile_mutations", {}, run_at=base)
        retention_job = await queue.enqueue("retention_policies", {}, run_at=base)
        processed = await manager.run_due_jobs(now=base, limit=2)
        assert all(item["status"] in {"pending", "failed"} for item in processed)
        # max_retries=3 default leaves retryable jobs pending, not completed.
        assert (await queue.get_job(reconcile_job.id)).status == JobStatus.PENDING
        assert (await queue.get_job(retention_job.id)).status == JobStatus.PENDING


class TestMaintenanceConfigAndRoute:
    def test_config_env_overrides_and_status_endpoint(self, monkeypatch):
        from hippocampai.config import Config

        monkeypatch.setenv("RECONCILIATION_INTERVAL_SECONDS", "45")
        monkeypatch.setenv("RETENTION_POLICY_INTERVAL_SECONDS", "90")
        config = Config(_env_file=None)
        assert config.reconciliation_interval_seconds == 45
        assert config.retention_policy_interval_seconds == 90

        from hippocampai.api import async_app

        manager = BackgroundTaskManager(
            service=MaintenanceService(),
            auto_dedup_enabled=False,
            auto_consolidation_enabled=False,
            reconciliation_interval_seconds=45,
            retention_policy_interval_seconds=90,
        )
        monkeypatch.setattr(async_app, "_background_tasks", manager)
        client = TestClient(async_app.app)
        response = client.get("/v1/background/status")
        assert response.status_code == 200
        body = response.json()
        assert body["config"]["reconciliation_interval_seconds"] == 45
        assert body["config"]["retention_policy_interval_seconds"] == 90
