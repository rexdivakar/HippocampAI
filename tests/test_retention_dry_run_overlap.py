"""A dry run should report what a real run would delete, even when policies overlap."""

import asyncio
from datetime import datetime, timedelta, timezone

from hippocampai.retention.policies import RetentionPolicyManager


class _FakeStore:
    """Tiny stand-in for QdrantStore that really forgets deleted points."""

    collection_facts = "facts"
    collection_prefs = "prefs"
    scroll_all = None

    def __init__(self, memories, prefs=None):
        self.points = {"facts": list(memories), "prefs": list(prefs or [])}

    def scroll(self, collection_name, filters=None, limit=10000):
        return list(self.points[collection_name])

    def delete(self, collection_name, ids):
        self.points[collection_name] = [
            m for m in self.points[collection_name] if m["id"] not in set(ids)
        ]


def _old_memory(mem_id="old", age_days=40, text=None, mem_type="fact"):
    created = datetime.now(timezone.utc) - timedelta(days=age_days)
    return {
        "id": mem_id,
        "payload": {
            "text": text or f"memory {mem_id}",
            "user_id": "alice",
            "type": mem_type,
            "importance": 2.0,
            "created_at": created.isoformat(),
        },
    }


def _manager(memories, callback=None):
    store = _FakeStore(memories)
    manager = RetentionPolicyManager(qdrant_store=store, delete_callback=callback)
    manager.create_policy(name="30d", retention_days=30, user_id="alice", memory_type="fact")
    manager.create_policy(name="20d", retention_days=20, user_id="alice", memory_type="fact")
    return manager, store


def test_dry_run_counts_a_memory_once_when_two_policies_match():
    manager, store = _manager([_old_memory()])

    dry = manager.apply_policies(user_id="alice", dry_run=True)

    assert dry["deleted"] == 1
    assert dry["deleted_by_policy"] == {"30d": 1, "20d": 0}
    assert [d["policy_name"] for d in dry["decisions"]] == ["30d"]
    assert [m["id"] for m in store.points["facts"]] == ["old"]  # nothing removed


def test_dry_run_matches_the_real_run():
    memories = [_old_memory("a"), _old_memory("b", age_days=25), _old_memory("c", age_days=5)]
    dry_manager, _ = _manager(memories)
    real_manager, store = _manager(memories)

    dry = dry_manager.apply_policies(user_id="alice", dry_run=True)
    real = real_manager.apply_policies(user_id="alice", dry_run=False)

    assert dry["deleted"] == real["deleted"] == 2
    assert dry["deleted_by_policy"] == real["deleted_by_policy"]
    assert [m["id"] for m in store.points["facts"]] == ["c"]


def test_async_dry_run_with_callback_counts_a_memory_once():
    async def delete(memory_id):
        return True

    manager, _ = _manager([_old_memory()], callback=delete)

    dry = asyncio.run(manager.apply_policies_async(user_id="alice", dry_run=True))

    assert dry["deleted"] == 1
    assert dry["deleted_by_policy"] == {"30d": 1, "20d": 0}


def test_dry_run_keeps_same_id_in_both_collections_apart():
    # Deletes are per collection, so a fact and a preference that happen to
    # share a point id are two memories and both should be counted.
    def make():
        store = _FakeStore(
            [_old_memory("same")], prefs=[_old_memory("same", mem_type="preference")]
        )
        manager = RetentionPolicyManager(qdrant_store=store)
        manager.create_policy(name="30d", retention_days=30, user_id="alice")
        manager.create_policy(name="20d", retention_days=20, user_id="alice")
        return manager, store

    dry_manager, _ = make()
    real_manager, store = make()

    dry = dry_manager.apply_policies(user_id="alice", dry_run=True)
    real = real_manager.apply_policies(user_id="alice", dry_run=False)

    assert real["deleted"] == 2
    assert dry["deleted"] == real["deleted"]
    assert dry["deleted_by_policy"] == real["deleted_by_policy"]
    assert store.points == {"facts": [], "prefs": []}


def test_dry_run_scores_novelty_without_memories_an_earlier_policy_removes():
    # "x" goes under the 30-day policy. In a real run it is gone before the
    # 20-day policy scores novelty, so "y" (same text) looks new and is kept.
    def make():
        memories = [
            _old_memory("x", age_days=40, text="alice likes green tea in the morning"),
            _old_memory("y", age_days=25, text="alice likes green tea in the morning"),
        ]
        store = _FakeStore(memories)
        manager = RetentionPolicyManager(qdrant_store=store)
        manager.create_policy(name="30d", retention_days=30, user_id="alice", memory_type="fact")
        manager.create_policy(
            name="20d",
            retention_days=20,
            user_id="alice",
            memory_type="fact",
            min_novelty_score=0.5,
        )
        return manager, store

    dry_manager, _ = make()
    real_manager, store = make()

    dry = dry_manager.apply_policies(user_id="alice", dry_run=True)
    real = real_manager.apply_policies(user_id="alice", dry_run=False)

    assert [m["id"] for m in store.points["facts"]] == ["y"]
    assert dry["deleted"] == real["deleted"] == 1
    assert dry["deleted_by_policy"] == real["deleted_by_policy"]
