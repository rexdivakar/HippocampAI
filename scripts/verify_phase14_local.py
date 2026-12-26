#!/usr/bin/env python3
"""Local Phase 14 verification: scheduled reconciliation/retention maintenance jobs."""

import asyncio
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

checks: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    checks.append(message)


class MaintenanceService:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.reconcile_calls: list[int] = []
        self.orphan_calls: list[dict] = []
        self.retention_calls: list[dict] = []

    async def expire_memories(self):
        return 0

    def consistency_status(self):
        return {"enabled": self.enabled}

    async def reconcile_pending_mutations(self, limit: int = 100):
        self.reconcile_calls.append(limit)
        return {"enabled": True, "checked": 2, "completed": 2}

    def reconcile_orphan_memories(self, user_id=None, limit=10000):
        self.orphan_calls.append({"user_id": user_id, "limit": limit})
        return {"orphans_found": 1, "orphans_deleted": 1}

    async def apply_retention_policies(self, user_id=None, dry_run=False):
        self.retention_calls.append({"user_id": user_id, "dry_run": dry_run})
        return {"deleted": 0, "policies_applied": 1}


async def main() -> int:
    os.environ["RECONCILIATION_INTERVAL_SECONDS"] = "45"
    os.environ["RETENTION_POLICY_INTERVAL_SECONDS"] = "90"
    from hippocampai.config import Config
    from hippocampai.jobs.queue import JobStatus, SQLiteJobQueue
    from hippocampai.services.background_tasks import BackgroundTaskManager

    config = Config(_env_file=None)
    check(
        config.reconciliation_interval_seconds == 45
        and config.retention_policy_interval_seconds == 90,
        "config parses maintenance interval environment overrides",
    )

    with tempfile.TemporaryDirectory(prefix="hippocampai-phase14-") as tmp:
        queue = SQLiteJobQueue(str(Path(tmp) / "jobs.db"))
        await queue.connect()
        try:
            service = MaintenanceService()
            manager = BackgroundTaskManager(
                service=service,
                auto_dedup_enabled=False,
                auto_consolidation_enabled=False,
                job_queue=queue,
                worker_id="phase14-worker",
                lease_seconds=30,
                reconciliation_interval_seconds=45,
                retention_policy_interval_seconds=90,
            )
            base = datetime(2026, 1, 1, tzinfo=timezone.utc)
            reconcile_job = await queue.enqueue(
                "reconcile_mutations",
                {"limit": 25, "purge_orphans": True, "user_id": "alice", "orphan_limit": 50},
                run_at=base,
            )
            processed = await manager.run_due_jobs(now=base, limit=1)
            stored = await queue.get_job(reconcile_job.id)
            check(
                len(processed) == 1
                and processed[0]["status"] == "completed"
                and service.reconcile_calls == [25]
                and service.orphan_calls == [{"user_id": "alice", "limit": 50}]
                and stored is not None
                and stored.status == JobStatus.COMPLETED
                and stored.fencing_token == 1,
                "lease-fenced reconciliation job replays mutations and purges orphans",
            )
            retention_job = await queue.enqueue(
                "retention_policies",
                {"user_id": "alice", "dry_run": True},
                run_at=base,
            )
            processed = await manager.run_due_jobs(now=base, limit=1)
            stored_retention = await queue.get_job(retention_job.id)
            check(
                processed[0]["status"] == "completed"
                and service.retention_calls == [{"user_id": "alice", "dry_run": True}]
                and stored_retention.status == JobStatus.COMPLETED,
                "retention maintenance job passes user_id/dry_run payload",
            )

            await manager.start()
            try:
                reconciliation = await queue.get_job_by_key("maintenance:reconciliation")
                retention = await queue.get_job_by_key("maintenance:retention")
                check(
                    reconciliation is not None
                    and reconciliation.interval_seconds == 45
                    and reconciliation.status == JobStatus.PENDING
                    and retention is not None
                    and retention.interval_seconds == 90
                    and retention.status == JobStatus.PENDING,
                    "start registers recurring reconciliation and retention schedules",
                )
                status = await manager.get_status_async()
                check(
                    status["config"]["reconciliation_interval_seconds"] == 45
                    and status["config"]["retention_policy_interval_seconds"] == 90
                    and status["config"]["worker_id"] == "phase14-worker",
                    "status exposes maintenance intervals and worker identity",
                )
            finally:
                await manager.stop()

            disabled_queue = SQLiteJobQueue(str(Path(tmp) / "disabled.db"))
            await disabled_queue.connect()
            try:
                disabled_manager = BackgroundTaskManager(
                    service=MaintenanceService(enabled=False),
                    auto_dedup_enabled=False,
                    auto_consolidation_enabled=False,
                    job_queue=disabled_queue,
                    job_poll_seconds=60,
                )
                await disabled_manager.start()
                try:
                    check(
                        await disabled_queue.get_job_by_key("maintenance:reconciliation") is None
                        and await disabled_queue.get_job_by_key("maintenance:retention")
                        is not None,
                        "disabled mutation coordination skips reconciliation but keeps retention",
                    )
                finally:
                    await disabled_manager.stop()
            finally:
                await disabled_queue.close()
        finally:
            await queue.close()

    print("Phase 14 local verification checks passed:")
    for item in checks:
        print(f"  [ok] {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
