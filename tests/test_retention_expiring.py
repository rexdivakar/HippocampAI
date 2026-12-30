"""get_expiring_memories should list memories the policy will delete once they age out."""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

from hippocampai.retention.policies import RetentionPolicyManager


def _manager(memories):
    qdrant = MagicMock()
    qdrant.collection_facts = "facts"
    qdrant.collection_prefs = "prefs"
    qdrant.scroll_all = None  # use the plain scroll path
    qdrant.scroll.return_value = memories
    return RetentionPolicyManager(qdrant_store=qdrant)


def _mem(mem_id, age_days, **payload):
    created = datetime.now(timezone.utc) - timedelta(days=age_days, hours=1)
    return {
        "id": mem_id,
        "payload": {
            "text": f"memory {mem_id}",
            "user_id": "alice",
            "type": "fact",
            "created_at": created.isoformat(),
            **payload,
        },
    }


def test_memory_close_to_its_retention_limit_is_reported_as_expiring():
    manager = _manager([_mem("soon", 25, importance=2.0)])
    manager.create_policy(name="30d", retention_days=30, user_id="alice", memory_type="fact")

    expiring = manager.get_expiring_memories(user_id="alice", days_threshold=7)

    assert [m["memory_id"] for m in expiring] == ["soon"]
    assert expiring[0]["days_until_expiration"] == 5


def test_memories_the_policy_will_keep_are_not_reported():
    memories = [
        _mem("important", 25, importance=9.0),
        _mem("pinned", 25, importance=2.0, metadata={"pinned": True}),
        _mem("far", 5, importance=2.0),
    ]
    manager = _manager(memories)
    manager.create_policy(
        name="30d", retention_days=30, user_id="alice", memory_type="fact", min_importance=7.0
    )

    assert manager.get_expiring_memories(user_id="alice", days_threshold=7) == []


def test_naive_created_at_datetime_does_not_crash():
    created = (datetime.now(timezone.utc) - timedelta(days=26)).replace(tzinfo=None)
    mem = {
        "id": "naive",
        "payload": {"text": "x", "user_id": "alice", "type": "fact", "created_at": created},
    }
    manager = _manager([mem])
    manager.create_policy(name="30d", retention_days=30, user_id="alice", memory_type="fact")

    expiring = manager.get_expiring_memories(user_id="alice", days_threshold=7)

    assert [m["memory_id"] for m in expiring] == ["naive"]
