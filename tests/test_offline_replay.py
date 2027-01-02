"""Queued offline operations must replay the same way the online call would."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any, Optional

from hippocampai.offline.client import OfflineClient
from hippocampai.offline.queue import OfflineQueue, OperationType
from hippocampai.offline.sync import SyncManager


class FakeClient:
    def __init__(self) -> None:
        self.remembered: list[dict[str, Any]] = []
        self.updated: list[dict[str, Any]] = []
        self.deleted: list[tuple[str, Optional[str], bool]] = []
        self.update_result: Any = object()
        self.delete_result = True
        self.remember_delay = 0.0

    def remember(self, **kwargs: Any) -> dict[str, Any]:
        if self.remember_delay:
            time.sleep(self.remember_delay)
        self.remembered.append(kwargs)
        return kwargs

    def update_memory(self, **kwargs: Any) -> Any:
        self.updated.append(kwargs)
        return self.update_result

    def delete_memory(
        self, memory_id: str, user_id: Optional[str] = None, raise_on_error: bool = False
    ) -> bool:
        self.deleted.append((memory_id, user_id, raise_on_error))
        return self.delete_result


def _setup(tmp_path: Any) -> tuple[FakeClient, OfflineQueue, SyncManager]:
    client = FakeClient()
    queue = OfflineQueue(str(tmp_path / "queue.db"))
    return client, queue, SyncManager(client, queue)  # type: ignore[arg-type]


def test_remember_replay_keeps_ttl_agent_and_visibility(tmp_path: Any) -> None:
    client, queue, sync = _setup(tmp_path)
    queue.enqueue(
        OperationType.REMEMBER,
        "alice",
        {
            "text": "temp note",
            "type": "fact",
            "tags": [],
            "ttl_days": 1,
            "agent_id": "agent-7",
            "run_id": "run-1",
            "visibility": "private",
        },
    )

    stats = sync.sync()

    assert stats.successful == 1
    call = client.remembered[0]
    assert call["ttl_days"] == 1
    assert call["agent_id"] == "agent-7"
    assert call["run_id"] == "run-1"
    assert call["visibility"] == "private"


def test_update_replay_keeps_metadata_confidence_and_expiry(tmp_path: Any) -> None:
    client, queue, sync = _setup(tmp_path)
    expires = datetime(2027, 3, 1, tzinfo=timezone.utc)
    queue.enqueue(
        OperationType.UPDATE,
        "alice",
        {
            "memory_id": "m1",
            "text": "new",
            "metadata": {"source": "app"},
            "confidence": 0.4,
            "expires_at": expires.isoformat(),
        },
    )

    sync.sync()

    call = client.updated[0]
    assert call["metadata"] == {"source": "app"}
    assert call["confidence"] == 0.4
    assert call["expires_at"] == expires
    assert call["raise_on_error"] is True


def test_failed_update_is_retried_not_marked_done(tmp_path: Any) -> None:
    client, queue, sync = _setup(tmp_path)
    client.update_result = None  # memory missing or update failed
    queue.enqueue(OperationType.UPDATE, "alice", {"memory_id": "m1", "text": "x"})

    stats = sync.sync()

    assert stats.successful == 0
    assert stats.retried == 1
    assert queue.get_stats()["completed"] == 0
    assert len(queue.get_pending()) == 1


def test_failed_delete_is_retried_not_marked_done(tmp_path: Any) -> None:
    client, queue, sync = _setup(tmp_path)
    client.delete_result = False
    queue.enqueue(OperationType.DELETE, "alice", {"memory_id": "m1"})

    stats = sync.sync()

    assert stats.successful == 0
    assert stats.retried == 1
    assert client.deleted == [("m1", "alice", True)]
    assert queue.get_stats()["completed"] == 0
    assert [op.data["memory_id"] for op in queue.get_pending()] == ["m1"]


def test_successful_update_and_delete_are_completed(tmp_path: Any) -> None:
    client, queue, sync = _setup(tmp_path)
    queue.enqueue(OperationType.UPDATE, "alice", {"memory_id": "m1", "text": "x"})
    queue.enqueue(OperationType.DELETE, "alice", {"memory_id": "m2"})

    stats = sync.sync()

    assert stats.successful == 2
    assert queue.get_stats()["completed"] == 2
    assert [call["memory_id"] for call in client.updated] == ["m1"]
    assert client.updated[0]["text"] == "x"
    assert client.deleted == [("m2", "alice", True)]


def test_two_syncs_at_once_replay_each_operation_once(tmp_path: Any) -> None:
    client, queue, sync = _setup(tmp_path)
    client.remember_delay = 0.05
    for i in range(5):
        queue.enqueue(OperationType.REMEMBER, "alice", {"text": f"note {i}"})

    start = threading.Barrier(2)

    def run() -> None:
        start.wait()
        sync.sync()

    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    texts = sorted(call["text"] for call in client.remembered)
    assert texts == [f"note {i}" for i in range(5)]


def test_two_sync_managers_on_one_queue_replay_each_operation_once(tmp_path: Any) -> None:
    client = FakeClient()
    client.remember_delay = 0.05
    db = str(tmp_path / "shared.db")
    first = SyncManager(client, OfflineQueue(db))  # type: ignore[arg-type]
    second = SyncManager(client, OfflineQueue(db))  # type: ignore[arg-type]
    for i in range(5):
        first.queue.enqueue(OperationType.REMEMBER, "alice", {"text": f"note {i}"})

    start = threading.Barrier(2)

    def run(manager: SyncManager) -> None:
        start.wait()
        manager.sync()

    threads = [threading.Thread(target=run, args=(m,)) for m in (first, second)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    texts = sorted(call["text"] for call in client.remembered)
    assert texts == [f"note {i}" for i in range(5)]
    assert first.queue.get_stats()["completed"] == 5


def test_later_update_waits_while_an_earlier_one_is_retried(tmp_path: Any) -> None:
    client, queue, sync = _setup(tmp_path)
    calls = {"n": 0}

    def flaky_update(**kwargs: Any) -> Any:
        calls["n"] += 1
        client.updated.append(kwargs)
        if calls["n"] == 1:
            raise ConnectionError("blip")
        return object()

    client.update_memory = flaky_update  # type: ignore[method-assign]
    queue.enqueue(OperationType.UPDATE, "alice", {"memory_id": "m1", "text": "old"})
    queue.enqueue(OperationType.UPDATE, "alice", {"memory_id": "m1", "text": "new"})

    first = sync.sync()
    assert first.retried == 1
    assert first.skipped == 1
    assert [call["text"] for call in client.updated] == ["old"]

    sync.sync()
    # The old text is applied before the new one, so "new" wins.
    assert [call["text"] for call in client.updated] == ["old", "old", "new"]


def test_abandoned_claim_is_picked_up_again(tmp_path: Any) -> None:
    client, queue, sync = _setup(tmp_path)
    queue.enqueue(OperationType.REMEMBER, "alice", {"text": "note"})
    # A process claimed the row and then stopped before finishing.
    assert len(queue.claim_pending(limit=10)) == 1
    assert queue.claim_pending(limit=10) == []

    reclaimed = queue.claim_pending(limit=10, lease_seconds=0)

    assert [op.data["text"] for op in reclaimed] == ["note"]


def test_queue_made_before_claims_gets_the_new_column(tmp_path: Any) -> None:
    import sqlite3

    db = tmp_path / "old.db"
    with sqlite3.connect(db) as conn:
        conn.execute(
            """
            CREATE TABLE operations (
                id TEXT PRIMARY KEY, operation TEXT NOT NULL, user_id TEXT NOT NULL,
                session_id TEXT, data TEXT NOT NULL, created_at TEXT NOT NULL,
                retry_count INTEGER DEFAULT 0, max_retries INTEGER DEFAULT 3,
                priority INTEGER DEFAULT 0, status TEXT DEFAULT 'pending',
                error TEXT, completed_at TEXT
            )
            """
        )
    queue = OfflineQueue(str(db))
    queue.enqueue(OperationType.REMEMBER, "alice", {"text": "note"})

    assert [op.data["text"] for op in queue.claim_pending()] == ["note"]


def test_offline_update_with_datetime_expiry_can_be_queued(tmp_path: Any) -> None:
    class DownClient(FakeClient):
        class qdrant:  # noqa: N801
            class client:  # noqa: N801
                @staticmethod
                def get_collections() -> None:
                    raise ConnectionError("down")

    down = DownClient()
    offline = OfflineClient(down, queue_path=str(tmp_path / "q.db"), auto_sync=False)  # type: ignore[arg-type]
    expires = datetime(2027, 3, 1, tzinfo=timezone.utc)

    assert offline.update_memory("m1", "alice", text="x", expires_at=expires) is False

    pending = offline.queue.get_pending()
    assert pending[0].data["expires_at"] == expires.isoformat()
