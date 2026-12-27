"""Phase 34: durable resumable checkpoints for global lifecycle maintenance tasks."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from hippocampai.consistency.lifecycle_store import LifecycleStateStore
from hippocampai.jobs.checkpoints import JOB_CHECKPOINT_NAMESPACE, GlobalJobCheckpoint

pytestmark = pytest.mark.unit


class _Qdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self, users: list[str], points_by_user=None) -> None:
        self.users = users
        self.points_by_user = points_by_user or {}

    def scroll_all(self, collection_name, filters=None, page_size=1000, max_points=None):
        if collection_name == self.collection_facts:
            users = self.users[:-1] if len(self.users) > 1 else self.users
        else:
            users = self.users[-1:]
        selected = [user for user in users if not filters or user == filters.get("user_id")]
        rows = []
        for user in selected:
            source = self.points_by_user.get((user, collection_name), [])
            if source:
                rows.extend(source)
            elif filters is None:
                rows.append({"id": f"p-{user}-{collection_name}", "payload": {"user_id": user}})
        return rows


def _service(store, users, *, fail_user=None, collections=None):
    points = collections or {}

    class Service:
        lifecycle_store = store

        def __init__(self) -> None:
            self.qdrant = _Qdrant(users, points)
            self.retriever = {"half_lives": {"fact": 30}}
            self.calls = []
            self.update_calls = []

        async def deduplicate_user_memories(self, user_id, dry_run=False):
            self.calls.append(("dedup", user_id))
            if user_id == fail_user:
                raise RuntimeError("simulated crash")
            return {"memories_removed": 1, "total_memories": 3}

        async def consolidate_memories(self, user_id, dry_run=False):
            self.calls.append(("consolidate", user_id))
            if user_id == fail_user:
                raise RuntimeError("simulated crash")
            return {"memories_consolidated": 1, "deleted_originals": 1}

        async def expire_memories(self, user_id=None):
            self.calls.append(("expire", user_id))
            if user_id == fail_user:
                raise RuntimeError("simulated crash")
            return 2

        async def update_memory(self, memory_id, **kwargs):
            self.update_calls.append((memory_id, kwargs))
            return object()

    return Service()


def test_dedup_checkpoint_resumes_completed_users_and_resets_after_completion(
    tmp_path, monkeypatch
):
    from hippocampai import tasks

    store = LifecycleStateStore(str(tmp_path / "checkpoints.db"))
    svc = _service(store, ["u1", "u2", "u3"], fail_user="u2")
    monkeypatch.setattr(tasks, "get_service", lambda: svc)
    first = tasks.deduplicate_all_memories.run()
    assert first["users"] == 2
    assert first["deduplicated"] == 2
    assert first["errors"] == 1
    assert [call[1] for call in svc.calls] == ["u1", "u2", "u3"]
    saved = store.get(JOB_CHECKPOINT_NAMESPACE, "deduplicate_all_memories")
    assert saved is not None
    assert saved["status"] == "running"
    assert saved["completed_users"] == ["u1", "u3"]

    svc2 = _service(store, ["u1", "u2", "u3"])
    monkeypatch.setattr(tasks, "get_service", lambda: svc2)
    second = tasks.deduplicate_all_memories.run()
    assert [call[1] for call in svc2.calls] == ["u2"]  # u1/u3 skipped
    assert second["resumed"] is True
    assert second["users"] == 3
    assert second["deduplicated"] == 3
    assert second["errors"] == 1
    completed = store.get(JOB_CHECKPOINT_NAMESPACE, "deduplicate_all_memories")
    assert completed is not None and completed["status"] == "completed"

    # Next invocation after completion starts a fresh run for all users.
    svc3 = _service(store, ["u1", "u2", "u3"])
    monkeypatch.setattr(tasks, "get_service", lambda: svc3)
    third = tasks.deduplicate_all_memories.run()
    assert [call[1] for call in svc3.calls] == ["u1", "u2", "u3"]
    assert third["resumed"] is False
    assert third["users"] == 3
    assert third["errors"] == 0


def test_expiration_checkpoint_per_user_and_compat_return_shape(tmp_path, monkeypatch):
    from hippocampai import tasks

    store = LifecycleStateStore(str(tmp_path / "expire.db"))
    svc = _service(store, ["u1", "u2"], fail_user="u1")
    monkeypatch.setattr(tasks, "get_service", lambda: svc)
    first = tasks.cleanup_expired_memories.run()
    assert first == {"deleted": 2}  # u2 deleted 2, u1 failed
    saved = store.get(JOB_CHECKPOINT_NAMESPACE, "cleanup_expired_memories")
    assert saved is not None and saved["completed_users"] == ["u2"]

    svc2 = _service(store, ["u1", "u2"])
    monkeypatch.setattr(tasks, "get_service", lambda: svc2)
    second = tasks.cleanup_expired_memories.run()
    assert [call[1] for call in svc2.calls] == ["u1"]  # only retry failed user
    assert second == {"deleted": 4}


def test_decay_checkpoint_processes_users_and_skips_protected_memories(tmp_path, monkeypatch):
    from hippocampai import tasks
    from hippocampai.models.memory import Memory, MemoryType

    store = LifecycleStateStore(str(tmp_path / "decay.db"))
    old = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()
    normal = Memory(
        id="m-normal",
        text="old fact",
        user_id="u1",
        type=MemoryType.FACT,
        created_at=old,
        updated_at=old,
    ).model_dump(mode="json")
    protected = Memory(
        id="m-protected",
        text="pinned fact",
        user_id="u1",
        type=MemoryType.FACT,
        created_at=old,
        updated_at=old,
        metadata={"pinned": True},
    ).model_dump(mode="json")
    normal["payload"] = None
    protected["payload"] = None
    svc = _service(
        store,
        ["u1"],
        collections={
            ("u1", "facts"): [
                {"id": "m-normal", "payload": normal},
                {"id": "m-protected", "payload": protected},
            ]
        },
    )
    monkeypatch.setattr(tasks, "get_service", lambda: svc)
    result = tasks.decay_memory_importance.run()
    assert result["scanned"] == 2
    assert result["protected"] == 1
    assert result["decayed"] == 1
    assert len(svc.update_calls) == 1
    assert svc.update_calls[0][0] == "m-normal"
    saved = store.get(JOB_CHECKPOINT_NAMESPACE, "decay_memory_importance")
    assert saved is not None and saved["status"] == "completed"
    assert saved["completed_users"] == ["u1"]


def test_checkpoint_store_corrupt_or_completed_state_is_safe():
    class BadStore:
        def get(self, namespace, key):
            return ["not", "a", "dict"]

        def put(self, namespace, key, payload):
            self.payload = payload

    checkpoint = GlobalJobCheckpoint("job-a", BadStore())
    assert checkpoint.state["status"] == "running"
    checkpoint.mark_user_complete("u1", {"n": 1})
    assert checkpoint.is_completed("u1")
    checkpoint.finish({"n": 2})
    # A new checkpoint after completion starts fresh.
    fresh = GlobalJobCheckpoint("job-a", BadStore())
    assert fresh.state["status"] == "running"
    assert fresh.state.get("completed_users") == []


def test_global_job_checkpoint_survives_hard_abort_and_resumes_remaining_users(
    tmp_path, monkeypatch
):
    """A worker dying mid-job keeps the durable checkpoint and resumes later."""
    from hippocampai import tasks

    store = LifecycleStateStore(str(tmp_path / "abort.db"))
    qdrant = _Qdrant(["u1", "u2"])

    class Service:
        lifecycle_store = store

        def __init__(self, abort_on=None) -> None:
            self.qdrant = qdrant
            self.calls: list[str] = []
            self.abort_on = abort_on

        async def deduplicate_user_memories(self, user_id, dry_run=False):
            self.calls.append(user_id)
            if user_id == self.abort_on:
                raise SystemExit("simulated hard worker abort")
            return {"memories_removed": 0, "total_memories": 1}

    first = Service(abort_on="u2")
    monkeypatch.setattr(tasks, "get_service", lambda: first)
    with pytest.raises(SystemExit):
        tasks.deduplicate_all_memories.run()
    assert first.calls == ["u1", "u2"]
    saved = store.get(JOB_CHECKPOINT_NAMESPACE, "deduplicate_all_memories")
    assert saved is not None
    assert saved["status"] == "running"
    assert saved["completed_users"] == ["u1"]

    # Fresh process/store instance sees the persisted state and only resumes u2.
    fresh_store = LifecycleStateStore(str(tmp_path / "abort.db"))

    class FreshService:
        def __init__(self) -> None:
            self.lifecycle_store = fresh_store
            self.qdrant = qdrant
            self.calls: list[str] = []

        async def deduplicate_user_memories(self, user_id, dry_run=False):
            self.calls.append(user_id)
            return {"memories_removed": 0, "total_memories": 1}

    resumed = FreshService()
    monkeypatch.setattr(tasks, "get_service", lambda: resumed)
    stats = tasks.deduplicate_all_memories.run()
    assert resumed.calls == ["u2"]
    assert stats["resumed"] is True
    assert stats["users"] == 2
    completed = fresh_store.get(JOB_CHECKPOINT_NAMESPACE, "deduplicate_all_memories")
    assert completed is not None
    assert completed["status"] == "completed"
    assert completed["completed_users"] == ["u1", "u2"]
