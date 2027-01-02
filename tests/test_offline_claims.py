"""Offline queue claims: per-memory order across workers, claim tokens, leases.

Several SyncManagers share one SQLite queue file, the way two processes would,
with a controlled fake backend. The crash and expiry cases also run against a
real MemoryClient on a local Qdrant.
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
import zlib
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import numpy as np
import pytest
from qdrant_client import QdrantClient

from hippocampai.offline.queue import OfflineQueue, OperationType, StaleClaimError
from hippocampai.offline.sync import SyncManager

pytestmark = pytest.mark.unit


class Backend:
    """A fake backend that records the order updates arrive in."""

    def __init__(self) -> None:
        self.applied: list[tuple[str, str]] = []
        self.fail_next: dict[str, int] = {}
        self.lock = threading.Lock()
        self.delay = 0.0

    def update_memory(self, **kwargs: Any) -> Any:
        if self.delay:
            time.sleep(self.delay)
        text = kwargs["text"]
        with self.lock:
            if self.fail_next.get(text, 0) > 0:
                self.fail_next[text] -= 1
                raise ConnectionError(f"blip on {text}")
            self.applied.append((kwargs["memory_id"], text))
        return object()

    def delete_memory(self, memory_id: str, user_id: Optional[str] = None, **kwargs: Any) -> bool:
        with self.lock:
            self.applied.append((memory_id, "<deleted>"))
        return True

    def remember(self, **kwargs: Any) -> Any:
        return kwargs


def _queue(tmp_path: Any) -> OfflineQueue:
    return OfflineQueue(str(tmp_path / "queue.db"))


def _drain(managers: list[SyncManager], rounds: int = 20) -> None:
    for _ in range(rounds):
        for manager in managers:
            manager.sync(batch_size=1)


def test_two_managers_batch_size_one_reversed_priorities_keep_queue_order(
    tmp_path: Any,
) -> None:
    backend = Backend()
    # Two managers on one file, as two processes would be.
    first = SyncManager(backend, _queue(tmp_path))  # type: ignore[arg-type]
    second = SyncManager(backend, _queue(tmp_path))  # type: ignore[arg-type]
    queue = first.queue
    # Later operations get higher priority, the opposite of the queue order.
    for priority, text in enumerate(["v1", "v2", "v3"]):
        queue.enqueue(
            OperationType.UPDATE, "alice", {"memory_id": "m1", "text": text}, priority=priority
        )
    queue.enqueue(OperationType.DELETE, "alice", {"memory_id": "m1"}, priority=9)

    _drain([second, first])

    assert backend.applied == [("m1", "v1"), ("m1", "v2"), ("m1", "v3"), ("m1", "<deleted>")]


def test_two_managers_in_threads_never_run_one_memory_out_of_order(tmp_path: Any) -> None:
    backend = Backend()
    backend.delay = 0.01
    managers = [SyncManager(backend, _queue(tmp_path)) for _ in range(3)]  # type: ignore[arg-type]
    queue = managers[0].queue
    for i in range(6):
        for memory in ("m1", "m2"):
            queue.enqueue(
                OperationType.UPDATE,
                "alice",
                {"memory_id": memory, "text": f"{memory}-{i}"},
                priority=6 - i,
            )
    start = threading.Barrier(len(managers))

    def run(manager: SyncManager) -> None:
        start.wait(5)
        for _ in range(20):
            manager.sync(batch_size=1)

    threads = [threading.Thread(target=run, args=(m,)) for m in managers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    for memory in ("m1", "m2"):
        texts = [text for mid, text in backend.applied if mid == memory]
        assert texts == [f"{memory}-{i}" for i in range(6)]


def test_an_earlier_retry_blocks_the_later_operation_in_another_manager(tmp_path: Any) -> None:
    backend = Backend()
    backend.fail_next["old"] = 1
    first = SyncManager(backend, _queue(tmp_path))  # type: ignore[arg-type]
    second = SyncManager(backend, _queue(tmp_path))  # type: ignore[arg-type]
    first.queue.enqueue(OperationType.UPDATE, "alice", {"memory_id": "m1", "text": "old"})
    first.queue.enqueue(OperationType.UPDATE, "alice", {"memory_id": "m1", "text": "new"})

    assert first.sync(batch_size=1).retried == 1
    blocked = second.sync(batch_size=10)

    assert blocked.total_operations == 1  # only the retried "old" is handed out
    assert backend.applied == [("m1", "old")]
    second.sync(batch_size=10)
    assert backend.applied == [("m1", "old"), ("m1", "new")]


def test_other_users_and_other_memories_are_not_held_up(tmp_path: Any) -> None:
    backend = Backend()
    backend.fail_next["a-1"] = 5
    queue = _queue(tmp_path)
    queue.enqueue(OperationType.UPDATE, "alice", {"memory_id": "m1", "text": "a-1"})
    queue.enqueue(OperationType.UPDATE, "bob", {"memory_id": "m1", "text": "b-1"})
    queue.enqueue(OperationType.UPDATE, "alice", {"memory_id": "m2", "text": "a-2"})

    SyncManager(backend, queue).sync()  # type: ignore[arg-type]

    assert sorted(backend.applied) == [("m1", "b-1"), ("m2", "a-2")]


def test_a_stale_worker_cannot_complete_fail_or_release_a_reclaimed_row(tmp_path: Any) -> None:
    queue = _queue(tmp_path)
    op_id = queue.enqueue(OperationType.UPDATE, "alice", {"memory_id": "m1", "text": "x"})
    (old,) = queue.claim_pending(lease_seconds=0.05)
    time.sleep(0.1)  # the old worker stalls past its lease
    (new,) = OfflineQueue(queue.db_path).claim_pending(lease_seconds=0.05)

    assert new.id == old.id == op_id
    assert new.claim_token != old.claim_token
    assert old.claim_token is not None and new.claim_token is not None
    with pytest.raises(StaleClaimError):
        queue.mark_completed(op_id, claim_token=old.claim_token)
    with pytest.raises(StaleClaimError):
        queue.mark_failed(op_id, "late failure", claim_token=old.claim_token)
    assert queue.release(op_id, claim_token=old.claim_token) is False
    assert queue.renew_claim(op_id, old.claim_token) is False
    assert queue.get_stats()["in_progress"] == 1  # still the new worker's

    queue.mark_completed(op_id, claim_token=new.claim_token)
    assert queue.get_stats()["completed"] == 1


def test_a_slow_operation_keeps_its_claim_by_renewing(tmp_path: Any) -> None:
    backend = Backend()
    backend.delay = 0.4
    slow = SyncManager(backend, _queue(tmp_path), lease_seconds=0.15)  # type: ignore[arg-type]
    other = SyncManager(backend, _queue(tmp_path), lease_seconds=0.15)  # type: ignore[arg-type]
    slow.queue.enqueue(OperationType.UPDATE, "alice", {"memory_id": "m1", "text": "once"})

    thread = threading.Thread(target=slow.sync)
    thread.start()
    time.sleep(0.25)  # past one lease, while the update still runs
    stolen = other.sync()
    thread.join(5)

    assert stolen.total_operations == 0
    assert backend.applied == [("m1", "once")]


# -- a real MemoryClient ------------------------------------------------------------


class _Embedder:
    dimension = 64

    def encode_single(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % self.dimension] += 1
        return vector / (np.linalg.norm(vector) or 1)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([self.encode_single(text) for text in texts])


class _Reranker:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def rerank(self, query: str, candidates: Any, top_k: int) -> Any:
        return [(doc_id, text, score, 0.0) for doc_id, text, score in candidates[:top_k]]


@pytest.fixture
def real_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Any:
    from hippocampai.client import MemoryClient
    from hippocampai.config import Config

    shared = QdrantClient(":memory:")
    monkeypatch.setattr("hippocampai.vector.qdrant_store.QdrantClient", lambda **kwargs: shared)
    monkeypatch.setattr("hippocampai.client.get_embedder", lambda **kwargs: _Embedder())
    monkeypatch.setattr("hippocampai.client.Reranker", _Reranker)
    config = Config(_env_file=None)
    config.llm_provider = "none"
    config.embed_dimension = 64
    config.graph_persistence_path = str(tmp_path / "graph.json")
    config.sqlite_path = str(tmp_path / "metadata.db")
    return MemoryClient(config=config)


def _crash_after_backend_success(queue: OfflineQueue, monkeypatch: pytest.MonkeyPatch) -> None:
    """The backend stores the memory, then the process dies before the row is marked done."""
    real = queue.mark_completed
    state = {"crashed": False}

    def mark_completed(op_id: str, claim_token: Optional[str] = None) -> None:
        if not state["crashed"]:
            state["crashed"] = True
            raise KeyboardInterrupt  # not an ordinary failure: nothing else runs
        real(op_id, claim_token=claim_token)

    monkeypatch.setattr(queue, "mark_completed", mark_completed)


def _memories(client: Any, user_id: str, include_deleted: bool = False) -> list[Any]:
    points, _ = client.qdrant.client.scroll(
        client.config.collection_facts, limit=100, with_payload=True
    )
    rows = [p.payload for p in points if (p.payload or {}).get("user_id") == user_id]
    return [r for r in rows if include_deleted or not r.get("is_deleted")]


def test_a_crash_after_the_backend_stored_a_remember_does_not_store_it_twice(
    real_client: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _queue(tmp_path)
    queue.enqueue(OperationType.REMEMBER, "alice", {"text": "alice likes tea", "type": "fact"})
    crashed = SyncManager(real_client, queue, lease_seconds=0.05)
    _crash_after_backend_success(queue, monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        crashed.sync()
    time.sleep(0.1)  # its claim runs out

    stats = SyncManager(real_client, OfflineQueue(queue.db_path), lease_seconds=0.05).sync()

    assert stats.successful == 1
    assert len(_memories(real_client, "alice")) == 1


def test_a_crash_then_a_delete_is_not_undone_by_the_retried_remember(
    real_client: Any, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = _queue(tmp_path)
    queue.enqueue(OperationType.REMEMBER, "alice", {"text": "alice's secret plan", "type": "fact"})
    crashed = SyncManager(real_client, queue, lease_seconds=0.05)
    _crash_after_backend_success(queue, monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        crashed.sync()
    (stored,) = _memories(real_client, "alice")
    assert real_client.soft_delete_memory(stored["id"], "alice")
    time.sleep(0.1)

    stats = SyncManager(real_client, OfflineQueue(queue.db_path), lease_seconds=0.05).sync()

    assert stats.skipped == 1 and stats.successful == 0
    assert _memories(real_client, "alice") == []  # still deleted
    assert len(_memories(real_client, "alice", include_deleted=True)) == 1
    assert OfflineQueue(queue.db_path).get_stats()["completed"] == 1


def _age(queue: OfflineQueue, days: float) -> None:
    queued_at = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    with sqlite3.connect(queue.db_path) as conn:
        conn.execute("UPDATE operations SET created_at = ?", (queued_at,))


def test_a_memory_whose_ttl_ran_out_while_queued_is_not_stored(
    real_client: Any, tmp_path: Any
) -> None:
    queue = _queue(tmp_path)
    queue.enqueue(OperationType.REMEMBER, "alice", {"text": "one-day note", "ttl_days": 1})
    _age(queue, 2)

    stats = SyncManager(real_client, queue).sync()

    assert stats.skipped == 1
    assert _memories(real_client, "alice", include_deleted=True) == []
    assert queue.get_stats()["completed"] == 1


def test_a_queued_memory_keeps_its_original_expiry(real_client: Any, tmp_path: Any) -> None:
    queue = _queue(tmp_path)
    queue.enqueue(OperationType.REMEMBER, "alice", {"text": "three-day note", "ttl_days": 3})
    _age(queue, 1)

    SyncManager(real_client, queue).sync()

    (stored,) = _memories(real_client, "alice")
    expires = datetime.fromisoformat(stored["expires_at"])
    left = expires - datetime.now(timezone.utc)
    assert timedelta(days=1, hours=23) < left <= timedelta(days=2)


def test_session_and_visibility_survive_the_replay(real_client: Any, tmp_path: Any) -> None:
    queue = _queue(tmp_path)
    queue.enqueue(
        OperationType.REMEMBER,
        "alice",
        {"text": "private note", "visibility": "private", "agent_id": "agent-7"},
        session_id="s1",
    )

    SyncManager(real_client, queue).sync()

    (stored,) = _memories(real_client, "alice")
    assert stored["session_id"] == "s1"
    assert stored["agent_id"] == "agent-7"
    assert stored["visibility"] == "private"


def test_mixed_failures_eventually_replay_in_order(tmp_path: Any) -> None:
    backend = Backend()
    backend.fail_next.update({"m1-0": 2, "m2-1": 1})
    managers = [SyncManager(backend, _queue(tmp_path)) for _ in range(2)]  # type: ignore[arg-type]
    queue = managers[0].queue
    for i in range(3):
        for memory in ("m1", "m2"):
            queue.enqueue(
                OperationType.UPDATE,
                "alice",
                {"memory_id": memory, "text": f"{memory}-{i}"},
                priority=i,
            )

    _drain(managers)

    for memory in ("m1", "m2"):
        texts = [text for mid, text in backend.applied if mid == memory]
        assert texts == [f"{memory}-{i}" for i in range(3)]
    assert queue.get_stats()["pending"] == 0 and queue.get_stats()["in_progress"] == 0
