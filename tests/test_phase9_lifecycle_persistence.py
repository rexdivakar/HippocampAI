"""Unit tests for durable feedback, TMS beliefs and retention policy persistence."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import BaseModel

from hippocampai.consistency import LifecycleStateStore
from hippocampai.feedback.feedback_manager import FeedbackManager, FeedbackType
from hippocampai.models.search import RetentionPolicy
from hippocampai.pipeline.truth_maintenance import (
    BeliefRecord,
    BeliefState,
    TruthMaintenanceSystem,
)
from hippocampai.retention.policies import RetentionPolicyManager

pytestmark = pytest.mark.unit


class StubResolver:
    def detect_conflicts(self, new_memory, existing_memories, check_llm=False):
        return []


class StubConfig(BaseModel):
    tms_retraction_confidence_threshold: float = 0.3
    tms_contradiction_penalty: float = 0.5


@pytest.fixture
def store(tmp_path):
    return LifecycleStateStore(str(tmp_path / "lifecycle.db"))


class TestLifecycleStateStore:
    def test_put_get_list_user_delete_and_restart(self, tmp_path):
        path = str(tmp_path / "state.db")
        store = LifecycleStateStore(path)
        store.put("ns", "k1", {"v": 1}, user_id="alice")
        store.put("ns", "k2", {"v": 2}, user_id="bob")
        assert store.get("ns", "k1") == {"v": 1}
        assert store.list("ns", user_id="alice") == {"k1": {"v": 1}}
        assert set(store.list("ns")) == {"k1", "k2"}
        assert store.stats()["ns"] == 2

        reopened = LifecycleStateStore(path)
        assert reopened.get("ns", "k2") == {"v": 2}
        assert reopened.delete_user("ns", "alice") == 1
        assert reopened.get("ns", "k1") is None
        assert reopened.delete("ns", "k2") is True
        assert reopened.delete("ns", "missing") is False


class TestFeedbackPersistence:
    def test_feedback_survives_restart_and_removal_is_durable(self, tmp_path):
        path = str(tmp_path / "feedback.db")
        store = LifecycleStateStore(path)
        manager = FeedbackManager(state_store=store)
        manager.record_feedback("m1", "alice", FeedbackType.RELEVANT, "q")
        manager.record_feedback("m1", "bob", FeedbackType.OUTDATED, "q")
        manager.record_feedback("m2", "alice", FeedbackType.PARTIALLY_RELEVANT, "q")

        reloaded = FeedbackManager(state_store=LifecycleStateStore(path))
        assert reloaded.get_memory_feedback_score("m1", user_id="alice") == pytest.approx(1.0)
        assert reloaded.get_memory_feedback_score("m1", user_id="bob") == pytest.approx(0.1)
        assert reloaded.get_memory_feedback_score("m2", user_id="alice") == pytest.approx(0.6)
        assert reloaded.remove_memory("m1") is True

        after_remove = FeedbackManager(state_store=LifecycleStateStore(path))
        assert after_remove.get_memory_feedback_score("m1", user_id="alice") == 0.5
        assert after_remove.get_memory_feedback_score("m2", user_id="alice") == pytest.approx(0.6)


class _FakeQdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self, items):
        self.items = items
        self.deleted = []

    def scroll(self, *, collection_name, filters=None, limit=10000):
        return self.items if collection_name == "facts" else []

    def delete(self, *, collection_name, ids):
        self.deleted.extend(ids)


class TestRetentionPolicyPersistence:
    def _payload(self):
        return {
            "text": "old",
            "user_id": "alice",
            "importance": 2.0,
            "confidence": 0.1,
            "access_count": 0,
            "tags": ["normal"],
            "metadata": {},
            "created_at": (datetime.now(timezone.utc) - timedelta(days=90)).isoformat(),
        }

    def test_policy_create_update_apply_and_delete_survive_restart(self, tmp_path):
        path = str(tmp_path / "policies.db")
        qdrant = _FakeQdrant([{"id": "old", "payload": self._payload()}])
        deleted_ids: list[str] = []
        manager = RetentionPolicyManager(
            qdrant,
            delete_callback=lambda mid: deleted_ids.append(mid) or True,
            state_store=LifecycleStateStore(path),
        )
        policy = manager.create_policy(
            name="cleanup", retention_days=30, user_id="alice", min_importance=8.0
        )
        manager.update_policy(policy.id, name="cleanup-v2", min_confidence=0.5)
        outcome = manager.apply_policies(user_id="alice")
        assert outcome["deleted"] == 1
        assert deleted_ids == ["old"]

        reloaded_manager = RetentionPolicyManager(qdrant, state_store=LifecycleStateStore(path))
        reloaded = reloaded_manager.get_policy(policy.id)
        assert reloaded is not None
        assert reloaded.name == "cleanup-v2"
        assert reloaded.min_confidence == 0.5
        assert reloaded.deleted_count == 1
        assert reloaded.last_run_at is not None
        assert [p.id for p in reloaded_manager.get_policies(user_id="alice")] == [policy.id]

        assert reloaded_manager.delete_policy(policy.id) is True
        final_manager = RetentionPolicyManager(qdrant, state_store=LifecycleStateStore(path))
        assert final_manager.get_policy(policy.id) is None
        assert final_manager.get_policies() == []

    def test_default_in_memory_manager_remains_backward_compatible(self):
        manager = RetentionPolicyManager(_FakeQdrant([]))
        policy = manager.create_policy(name="memory", retention_days=10)
        assert isinstance(policy, RetentionPolicy)
        assert manager.get_policy(policy.id) is policy


class TestTmsPersistence:
    def test_belief_revision_forget_and_state_survive_restart(self, tmp_path):
        path = str(tmp_path / "tms.db")
        store = LifecycleStateStore(path)
        tms = TruthMaintenanceSystem(StubResolver(), StubConfig(), state_store=store)
        active = tms.evaluate_belief("m1", "Alice likes tea", "alice", confidence=0.9)
        corrected = tms.evaluate_belief("m2", "Alice likes coffee", "alice", confidence=0.8)
        tms.revise_belief(corrected.belief_id, "retracted", reason="user corrected")
        tms.update_memory_belief("m1", text="Alice prefers green tea", confidence=0.7)

        reloaded = TruthMaintenanceSystem(
            StubResolver(), StubConfig(), state_store=LifecycleStateStore(path)
        )
        loaded_active = reloaded.get_belief_by_memory("m1")
        assert isinstance(loaded_active, BeliefRecord)
        assert loaded_active.belief_id == active.belief_id
        assert loaded_active.text == "Alice prefers green tea"
        assert loaded_active.confidence == pytest.approx(0.7)
        assert loaded_active.revisions[-1].reason == "memory_updated"
        assert reloaded.get_inactive_memory_ids("alice") == {"m2"}
        loaded_corrected = reloaded.get_belief_by_memory("m2")
        assert loaded_corrected.state == BeliefState.RETRACTED
        assert loaded_corrected.revisions[-1].reason == "user corrected"

        assert reloaded.forget_memory("m1", "test_forget") is True
        after_forget = TruthMaintenanceSystem(
            StubResolver(), StubConfig(), state_store=LifecycleStateStore(path)
        )
        assert after_forget.get_belief_by_memory("m1") is None
        assert after_forget.get_belief_by_memory("m2") is not None
