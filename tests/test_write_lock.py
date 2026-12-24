"""Tests for the lock that keeps concurrent writers from storing duplicates.

They use an in-memory Qdrant, where one process plays all writers. Its updates are not
atomic between threads, so the tests interleave writers at fixed points instead. The last
test needs a Qdrant server and is marked as an integration test.
"""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient

from hippocampai.vector import write_lock
from hippocampai.vector.write_lock import WriteLock, WriteLockError

LOCKS = "locks"


@pytest.fixture(autouse=True)
def fast_timing(monkeypatch):
    monkeypatch.setattr(write_lock, "LEASE_SECONDS", 0.5)
    monkeypatch.setattr(write_lock, "HEARTBEAT_SECONDS", 0.05)
    monkeypatch.setattr(write_lock, "ACQUIRE_TIMEOUT_SECONDS", 1.5)
    monkeypatch.setattr(write_lock, "POLL_SECONDS", 0.01)


@pytest.fixture
def qdrant():
    client = QdrantClient(":memory:")
    client.create_collection(LOCKS, vectors_config={})
    return client


def try_once(lock):
    lock._start_waiting()
    lock._try_acquire()  # creates the lock point if there is none yet
    return lock._try_acquire() is None


@pytest.mark.unit
def test_only_one_writer_per_user(qdrant):
    with WriteLock(qdrant, LOCKS, "alice"):
        assert not try_once(WriteLock(qdrant, LOCKS, "alice"))
        with WriteLock(qdrant, LOCKS, "bob"):
            pass
    with WriteLock(qdrant, LOCKS, "alice"):
        pass


@pytest.mark.unit
def test_a_slow_writer_keeps_the_lock(qdrant):
    """The holder outlives the lease, but its heartbeat shows that it is alive."""
    with WriteLock(qdrant, LOCKS, "alice") as slow:
        with pytest.raises(WriteLockError, match="Timed out"):
            with WriteLock(qdrant, LOCKS, "alice"):
                pass
        slow.ensure_held()


@pytest.mark.unit
def test_a_crashed_writer_is_replaced_and_cannot_write_or_unlock(qdrant):
    crashed = WriteLock(qdrant, LOCKS, "alice")
    crashed.__enter__()
    crashed._released.set()  # stops the heartbeat, as a crash or a suspended laptop would

    with WriteLock(qdrant, LOCKS, "alice") as successor:
        with pytest.raises(WriteLockError, match="Lost"):
            crashed.ensure_held()
        crashed.release()
        successor.ensure_held()


@pytest.mark.unit
def test_two_writers_seeing_a_free_lock_do_not_both_get_it(qdrant, monkeypatch):
    with WriteLock(qdrant, LOCKS, "alice"):
        pass
    slow, fast = WriteLock(qdrant, LOCKS, "alice"), WriteLock(qdrant, LOCKS, "alice")
    replace = slow._replace

    def overtaken(expected, new):
        """Let the other writer in between reading that the lock is free and taking it."""
        monkeypatch.setattr(slow, "_replace", replace)
        fast.__enter__()
        replace(expected, new)

    monkeypatch.setattr(slow, "_replace", overtaken)
    slow._start_waiting()
    assert slow._try_acquire() is not None
    fast.ensure_held()
    fast.release()


@pytest.mark.unit
def test_creating_the_lock_does_not_reset_it(qdrant):
    with WriteLock(qdrant, LOCKS, "alice") as holder:
        WriteLock(qdrant, LOCKS, "alice")._create()
        holder.ensure_held()


@pytest.mark.unit
def test_a_cancelled_async_waiter_does_not_keep_the_lock(qdrant):
    async def run():
        async with WriteLock(qdrant, LOCKS, "alice"):
            waiter = asyncio.create_task(WriteLock(qdrant, LOCKS, "alice").__aenter__())
            await asyncio.sleep(0.05)
            assert not waiter.done()
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
        async with WriteLock(qdrant, LOCKS, "alice"):
            pass

    asyncio.run(run())


@pytest.mark.integration
def test_competing_writers_on_a_server(monkeypatch):
    url, api_key = os.getenv("QDRANT_URL", "http://localhost:6333"), os.getenv("QDRANT_API_KEY")
    clients = [QdrantClient(url=url, api_key=api_key or None) for _ in range(8)]
    collection = f"test_write_lock_{uuid4().hex}"
    clients[0].create_collection(collection, vectors_config={})
    inside = 0

    def write(client):
        nonlocal inside
        with WriteLock(client, collection, "alice"):
            inside += 1
            overlapping = inside > 1
            client.get_collections()  # give other threads a chance to run
            inside -= 1
        return overlapping

    monkeypatch.setattr(write_lock, "LEASE_SECONDS", 30.0)
    monkeypatch.setattr(write_lock, "ACQUIRE_TIMEOUT_SECONDS", 60.0)
    try:
        with ThreadPoolExecutor(len(clients)) as pool:
            assert not any(pool.map(write, clients))
    finally:
        clients[0].delete_collection(collection)
