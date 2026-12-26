#!/usr/bin/env python3
"""Local Phase 10 verification: bounded local cache and durable job leases."""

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


async def main() -> int:
    from hippocampai.jobs.queue import JobStatus, SQLiteJobQueue
    from hippocampai.storage.local_store import LocalRedisKVStore, create_memory_kv_store

    cache = LocalRedisKVStore(max_entries=2, max_bytes=100)
    cache._set_raw("a", "1")
    cache._set_raw("b", "2")
    cache._get_raw("a")
    cache._set_raw("c", "3")
    check(
        cache._get_raw("b") is None
        and cache._get_raw("a") == "1"
        and cache._get_raw("c") == "3"
        and cache.stats()["entries"] == 2,
        "local cache enforces entry limit with LRU refresh",
    )
    small = LocalRedisKVStore(max_entries=10, max_bytes=5)
    small._set_raw("huge", "123456")
    check(small._get_raw("huge") is None, "oversized cache value skipped")
    kv = await create_memory_kv_store(
        redis_url="redis://unused",
        cache_ttl=30,
        backend="local",
        max_entries=1,
        max_bytes=1000,
    )
    await kv.store.set("one", "1")
    await kv.store.set("two", "2")
    check(
        await kv.store.size() == 1 and await kv.store.get("one") is None,
        "kv store factory passes bounded entry limit",
    )
    await kv.close()

    with tempfile.TemporaryDirectory(prefix="hippocampai-phase10-") as tmp:
        queue = SQLiteJobQueue(str(Path(tmp) / "jobs.db"))
        await queue.connect()
        try:
            base = datetime(2026, 1, 1, tzinfo=timezone.utc)
            job = await queue.enqueue("work", {}, run_at=base)
            claimed = await queue.claim_next(now=base, worker_id="w1", lease_seconds=10)
            check(
                claimed is not None
                and claimed.lease_owner == "w1"
                and claimed.fencing_token == 1
                and claimed.lease_expires_at == base + timedelta(seconds=10),
                "claim assigns worker lease and fencing token",
            )
            extended = await queue.heartbeat(
                job.id,
                worker_id="w1",
                fencing_token=1,
                lease_seconds=60,
                now=base + timedelta(seconds=5),
            )
            check(
                extended is not None and extended.lease_expires_at == base + timedelta(seconds=65),
                "heartbeat extends lease for matching owner/token",
            )
            check(
                await queue.complete(job.id, {"ok": True}, worker_id="w1", fencing_token=2) is None,
                "stale fencing token cannot complete job",
            )
            done = await queue.complete(job.id, {"ok": True}, worker_id="w1", fencing_token=1)
            check(
                done is not None and done.status == JobStatus.COMPLETED, "matching token completes"
            )

            await queue.enqueue("expire", {}, run_at=base)
            first = await queue.claim_next(now=base, worker_id="w2", lease_seconds=10)
            await queue.enqueue("live", {}, run_at=base)
            second = await queue.claim_next(now=base, worker_id="w3", lease_seconds=100)
            check(
                first is not None
                and second is not None
                and await queue.recover_expired_leases(now=base + timedelta(seconds=11)) == 1
                and (await queue.get_job(first.id)).status == JobStatus.PENDING
                and (await queue.get_job(second.id)).status == JobStatus.RUNNING,
                "expired lease recovery only requeues expired jobs",
            )
            dead = await queue.move_to_dead_letter(first.id, "operator")
            check(dead is not None and dead.status == JobStatus.DEAD_LETTER, "dead-letter move")
            requeued = await queue.requeue_dead_letter(first.id)
            check(
                requeued is not None
                and requeued.status == JobStatus.PENDING
                and requeued.attempts == 0,
                "dead-letter requeue resets attempts",
            )
        finally:
            await queue.close()

    print("Phase 10 local verification checks passed:")
    for item in checks:
        print(f"  [ok] {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
