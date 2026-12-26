#!/usr/bin/env python3
"""Local Phase 11 verification: lease-fenced background worker behavior."""

from __future__ import annotations

import asyncio
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

checks: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    checks.append(message)


class BlockingService:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    async def expire_memories(self) -> int:
        self.calls += 1
        self.started.set()
        await self.release.wait()
        return 2


async def main() -> int:
    from hippocampai.jobs.queue import JobStatus, SQLiteJobQueue
    from hippocampai.services.background_tasks import BackgroundTaskManager

    with tempfile.TemporaryDirectory(prefix="hippocampai-phase11-") as tmp:
        db_path = str(Path(tmp) / "jobs.db")
        queue = SQLiteJobQueue(db_path)
        await queue.connect()
        try:
            base = datetime(2026, 1, 1, tzinfo=timezone.utc)
            job = await queue.enqueue("work", {}, run_at=base)
            claimed = await queue.claim_next(now=base, worker_id="w1", lease_seconds=10)
            check(
                claimed is not None and claimed.lease_owner == "w1" and claimed.fencing_token == 1,
                "claim assigns worker lease and fencing token",
            )
            released = await queue.release_lease(
                job.id, worker_id="w1", fencing_token=1, now=base + timedelta(seconds=1)
            )
            check(
                released is not None
                and released.status == JobStatus.PENDING
                and released.lease_owner is None
                and released.attempts == 0,
                "release_lease requeues job with reset attempts",
            )
            check(
                await queue.release_lease(job.id, worker_id="w2", fencing_token=1) is None,
                "release_lease rejects non-running/non-matching job",
            )
            check(
                await queue.cancel_job(job.id, now=base + timedelta(seconds=2)),
                "released pending job can be cancelled before worker start",
            )
        finally:
            await queue.close()

        queue = SQLiteJobQueue(db_path)
        await queue.connect()
        service = BlockingService()
        manager = BackgroundTaskManager(
            service=service,
            auto_dedup_enabled=False,
            auto_consolidation_enabled=False,
            job_queue=queue,
            job_poll_seconds=0.05,
            worker_id="phase11-worker",
            lease_seconds=1.0,
            heartbeat_interval_seconds=0.05,
        )
        await manager.start()
        try:
            running = await queue.enqueue(
                "expire_memories", {}, run_at=datetime.now(timezone.utc) - timedelta(seconds=1)
            )
            await asyncio.wait_for(service.started.wait(), timeout=2.0)
            first = await queue.get_job(running.id)
            check(
                first is not None
                and first.status == JobStatus.RUNNING
                and first.lease_owner == "phase11-worker"
                and first.fencing_token == 1,
                "worker claims due job with configured worker identity",
            )
            await asyncio.sleep(0.18)
            extended = await queue.get_job(running.id)
            check(
                extended is not None
                and first is not None
                and extended.lease_expires_at is not None
                and first.lease_expires_at is not None
                and extended.lease_expires_at > first.lease_expires_at,
                "worker heartbeat extends active job lease",
            )
            service.release.set()
            deadline = asyncio.get_running_loop().time() + 3.0
            while asyncio.get_running_loop().time() < deadline:
                current = await queue.get_job(running.id)
                if current is not None and current.status == JobStatus.COMPLETED:
                    break
                await asyncio.sleep(0.02)
            done = await queue.get_job(running.id)
            check(
                done is not None
                and done.status == JobStatus.COMPLETED
                and done.lease_owner is None
                and done.result == {"expired": 2},
                "worker completes job with matching fencing token and clears lease",
            )
            status = await manager.get_status_async()
            check(
                status["config"]["worker_id"] == "phase11-worker"
                and status["config"]["max_concurrent_jobs"] == 1
                and status["config"]["active_jobs"] == 0,
                "status exposes worker identity and concurrency configuration",
            )
        finally:
            service.release.set()
            await manager.stop()
            await queue.close()

    print("Phase 11 local verification checks passed:")
    for item in checks:
        print(f"  [ok] {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
