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


def test_memory_matched_by_two_policies_is_reported_once_with_the_earliest_expiry():
    manager = _manager([_mem("both", 25, importance=2.0)])
    manager.create_policy(name="30d", retention_days=30, user_id="alice", memory_type="fact")
    manager.create_policy(name="28d", retention_days=28, user_id="alice", memory_type="fact")

    expiring = manager.get_expiring_memories(user_id="alice", days_threshold=7)

    assert len(expiring) == 1
    assert expiring[0]["policy_name"] == "28d"
    assert expiring[0]["days_until_expiration"] == 3


def test_memory_already_eligible_under_another_policy_is_not_reported():
    manager = _manager([_mem("old", 25, importance=2.0)])
    manager.create_policy(name="30d", retention_days=30, user_id="alice", memory_type="fact")
    manager.create_policy(name="20d", retention_days=20, user_id="alice", memory_type="fact")

    # The 20-day policy deletes it on the next run, so it never reaches 30 days.
    assert manager.get_expiring_memories(user_id="alice", days_threshold=7) == []


def test_policy_subclass_with_the_older_signatures_still_works():
    from hippocampai.models.search import RetentionPolicy

    class LegacyPolicy(RetentionPolicy):
        def explain(self, memory_data):  # older one-argument signature
            return super().explain(memory_data)

        def should_delete(self, memory_data):  # older one-argument signature
            return super().should_delete(memory_data)

    manager = _manager([_mem("legacy", 25, importance=2.0)])
    policy = manager.create_policy(
        name="30d", retention_days=30, user_id="alice", memory_type="fact"
    )
    manager._policies[policy.id] = LegacyPolicy(**policy.model_dump())

    # No TypeError; an older override can only answer for today, so nothing is due yet.
    assert manager.get_expiring_memories(user_id="alice", days_threshold=7) == []


def test_base_should_delete_works_with_an_older_explain_override():
    from hippocampai.models.search import RetentionPolicy

    class LegacyExplain(RetentionPolicy):
        def explain(self, memory_data):  # older one-argument signature
            return super().explain(memory_data)

    policy = LegacyExplain(name="30d", retention_days=30)
    old_payload = _mem("x", 40, importance=2.0)["payload"]

    assert policy.should_delete(old_payload, as_of=datetime.now(timezone.utc))
