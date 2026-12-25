"""Unit tests for verifiable forgetting, truth maintenance and retention decisions."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from hippocampai.feedback.feedback_manager import FeedbackManager, FeedbackType
from hippocampai.graph.knowledge_graph import KnowledgeGraph
from hippocampai.models.memory import Memory, MemoryType
from hippocampai.models.search import RetentionPolicy
from hippocampai.models.session import Session
from hippocampai.pipeline.entity_recognition import Entity, EntityType
from hippocampai.pipeline.truth_maintenance import (
    BeliefState,
    ContradictionLink,
    TruthMaintenanceSystem,
)
from hippocampai.prospective.prospective_memory import (
    ProspectiveIntent,
    ProspectiveMemoryManager,
    ProspectiveStatus,
    ProspectiveTriggerType,
)
from hippocampai.retention.policies import RetentionPolicyManager
from hippocampai.session.session_manager import SessionManager
from hippocampai.versioning.memory_versioning import MemoryVersionControl

pytestmark = pytest.mark.unit


class StubResolver:
    def detect_conflicts(self, new_memory, existing_memories, check_llm=False):
        return []


class StubConfig:
    tms_retraction_confidence_threshold = 0.3
    tms_contradiction_penalty = 0.5


class TestTruthMaintenanceForgottenRetrievalControls:
    def setup_method(self):
        self.tms = TruthMaintenanceSystem(StubResolver(), StubConfig())

    def test_inactive_ids_and_update_belief(self):
        b1 = self.tms.evaluate_belief("m1", "old text", "alice", confidence=0.9)
        self.tms.evaluate_belief("m2", "active text", "alice", confidence=0.8)
        assert self.tms.get_inactive_memory_ids("alice") == set()
        self.tms.revise_belief(b1.belief_id, "retracted", reason="corrected")
        assert self.tms.get_inactive_memory_ids("alice") == {"m1"}
        assert {b.memory_id for b in self.tms.get_user_beliefs("alice", BeliefState.ACTIVE)} == {
            "m2"
        }

        updated = self.tms.update_memory_belief(
            "m2", text="active text edited", confidence=0.6, user_id="alice"
        )
        assert updated is not None
        assert updated.text == "active text edited"
        assert updated.confidence == 0.6
        assert updated.revisions[-1].reason == "memory_updated"
        assert self.tms.update_memory_belief("missing", text="x") is None
        assert self.tms.update_memory_belief("m2", text="nope", user_id="bob") is None

    def test_forget_memory_purges_record_links_and_support(self):
        support = self.tms.evaluate_belief("m1", "Source fact", "alice", confidence=0.9)
        dependent = self.tms.evaluate_belief("m2", "Derived fact", "alice", confidence=0.4)
        dependent.supported_by.append(support.belief_id)
        link = ContradictionLink(
            belief_a_id=support.belief_id,
            belief_b_id=dependent.belief_id,
            conflict_type="contradiction",
        )
        self.tms._contradictions[link.link_id] = link

        assert self.tms.forget_memory("m1", reason="deleted") is True
        assert self.tms.get_belief_by_memory("m1") is None
        assert self.tms.get_belief(support.belief_id) is None
        assert link.link_id not in self.tms._contradictions
        assert support.belief_id not in dependent.supported_by
        assert dependent.belief_id not in support.contradicts
        assert dependent.confidence < 0.4
        assert self.tms.forget_memory("m1") is False
        assert self.tms.get_user_beliefs("alice") == [dependent]


class TestGraphForgetting:
    def test_remove_memory_prunes_only_orphaned_derived_nodes(self):
        graph = KnowledgeGraph()
        dirty = MagicMock()
        graph.register_dirty_callback(dirty)
        graph.add_memory("m1", "alice", {})
        graph.add_memory("m2", "alice", {})

        shared = Entity(text="Alice", type=EntityType.PERSON, confidence=0.9, entity_id="alice")
        unique = Entity(text="Acme", type=EntityType.ORGANIZATION, confidence=0.8, entity_id="acme")
        graph.add_entity(shared)
        graph.add_entity(unique)
        graph.link_memory_to_entity("m1", "alice")
        graph.link_memory_to_entity("m2", "alice")
        graph.link_memory_to_entity("m1", "acme")
        graph.link_memory_to_topic("m1", "OnlyTopic")
        graph.link_memory_to_topic("m2", "SharedTopic")
        graph.link_memory_to_topic("m1", "SharedTopic")
        dirty.reset_mock()

        graph.remove_memory("m1")

        assert "m1" not in graph.graph
        assert "m2" in graph.graph
        assert "m1" not in graph._memory_index
        assert "m1" not in graph._user_graphs["alice"]
        assert "acme" not in graph._entity_index
        assert "alice" in graph._entity_index
        assert "OnlyTopic" not in graph._topic_index
        assert "SharedTopic" in graph._topic_index
        assert dirty.call_count == 1

        graph.remove_memory("missing")
        assert dirty.call_count == 1
        graph.remove_memory("m2")
        assert "m2" not in graph._user_graphs
        assert "alice" not in graph._entity_index
        assert "SharedTopic" not in graph._topic_index


class TestSessionDerivedInvalidation:
    def test_invalidate_derived_clears_summary_facts_entities_and_stats(self):
        manager = SessionManager.__new__(SessionManager)
        manager.active_sessions = {}
        remaining = Memory(
            text="remaining", user_id="alice", type=MemoryType.FACT, token_count=9, text_length=9
        )
        manager._get_session_memories = MagicMock(return_value=[remaining])
        manager._save_session = MagicMock()
        session = Session(user_id="alice", title="Session")
        session.summary = "derived summary with secret"
        session.add_fact("derived fact", sources=["m1"])
        session.add_entity("SecretEntity", "person")
        session.memory_count = 2
        manager.active_sessions[session.id] = session

        assert manager.invalidate_derived_for_memory(session.id, "m1", user_id="bob") is False
        assert manager.invalidate_derived_for_memory(session.id, "m1", user_id="alice") is True
        assert session.summary is None
        assert session.facts == []
        assert session.entities == {}
        assert session.memory_count == 1
        assert session.total_tokens == 9
        assert session.total_characters == 9
        assert session.metadata["invalidated_memory_ids"] == ["m1"]
        manager._save_session.assert_called_once_with(session)
        assert manager.invalidate_derived_for_memory("missing", "m1") is False


class TestOtherDerivedCleanup:
    def test_feedback_and_prospective_and_versions_cleanup(self):
        feedback = FeedbackManager()
        feedback.record_feedback("m1", "alice", FeedbackType.RELEVANT)
        assert feedback.get_memory_feedback_score("m1") != 0.5
        assert feedback.remove_memory("m1") is True
        assert feedback.get_memory_feedback_score("m1") == 0.5
        assert feedback.remove_memory("m1") is False

        prospective = ProspectiveMemoryManager()
        intent = ProspectiveIntent(
            user_id="alice",
            memory_id="m1",
            intent_text="remind me",
            trigger_type=ProspectiveTriggerType.EVENT_BASED,
            context_embedding=[0.1, 0.2],
            source_conversation="secret source",
        )
        prospective._intents["alice"] = [intent]
        assert prospective.forget_memory("m1") == 1
        assert intent.memory_id is None
        assert intent.context_embedding is None
        assert intent.source_conversation is None
        assert intent.status == ProspectiveStatus.CANCELLED
        assert prospective.forget_memory("m1") == 0

        versions = MemoryVersionControl()
        versions.create_version("m1", {"text": "secret"})
        versions.create_version("m1", {"text": "secret2"})
        versions.add_audit_entry("m1", version_change_type())
        assert versions.purge_memory("m1") == 2
        assert versions.get_version_history("m1") == []
        assert len(versions.get_audit_trail(memory_id="m1")) == 1


def version_change_type():
    from hippocampai.versioning.memory_versioning import ChangeType

    return ChangeType.CREATED


class TestRetentionPolicies:
    def _old_payload(self, **overrides):
        payload = {
            "text": "old memory",
            "user_id": "alice",
            "importance": 3.0,
            "confidence": 0.2,
            "access_count": 0,
            "tags": ["normal"],
            "metadata": {},
            "created_at": (datetime.now(timezone.utc) - timedelta(days=60)).isoformat(),
        }
        payload.update(overrides)
        return payload

    def test_explain_protects_pinned_protected_and_thresholds(self):
        policy = RetentionPolicy(
            name="cleanup",
            retention_days=30,
            min_importance=8.0,
            min_access_count=5,
            min_confidence=0.5,
            tags_to_preserve=["keep"],
        )
        assert policy.explain(self._old_payload())["decision"] == "delete"
        cases = [
            self._old_payload(metadata={"pinned": True}),
            self._old_payload(metadata={"protected": True}),
            self._old_payload(tags=["pinned"]),
            self._old_payload(tags=["PROTECTED"]),
            self._old_payload(importance=8.0),
            self._old_payload(access_count=5),
            self._old_payload(tags=["keep"]),
            self._old_payload(confidence=0.9),
            self._old_payload(
                created_at=(datetime.now(timezone.utc) - timedelta(days=5)).isoformat()
            ),
            self._old_payload(created_at=None),
        ]
        for payload in cases:
            explanation = policy.explain(payload)
            assert explanation["decision"] == "keep", explanation
            assert policy.should_delete(payload) is False
        assert policy.should_delete(self._old_payload()) is True
        assert policy.explain({"created_at": None})["reason"] == "missing_created_at"
        assert (
            policy.explain({**self._old_payload(), "metadata": {"protected": True}})["reason"]
            == "pinned_or_protected"
        )
        disabled = RetentionPolicy(name="off", retention_days=1, enabled=False)
        assert disabled.should_delete(self._old_payload()) is False

    def test_apply_policies_dry_run_callback_and_protected_reporting(self):
        class FakeQdrant:
            collection_facts = "facts"
            collection_prefs = "prefs"

            def __init__(self, items):
                self.items = items
                self.deleted = []

            def scroll(self, collection_name, filters=None, limit=10000):
                return self.items if collection_name == "facts" else []

            def delete(self, collection_name, ids):
                self.deleted.extend(ids)

        deleted_ids: list[str] = []
        qdrant = FakeQdrant(
            [
                {"id": "old", "payload": self._old_payload()},
                {"id": "pinned", "payload": self._old_payload(metadata={"pinned": True})},
                {
                    "id": "young",
                    "payload": self._old_payload(
                        created_at=(datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
                    ),
                },
            ]
        )

        def callback(memory_id):
            deleted_ids.append(memory_id)
            return True

        manager = RetentionPolicyManager(qdrant, delete_callback=callback)
        policy = manager.create_policy(name="cleanup", retention_days=30)
        dry = manager.apply_policies(dry_run=True)
        assert dry["dry_run"] is True
        assert dry["deleted"] == 1
        assert deleted_ids == []
        assert qdrant.deleted == []
        reasons = {d["memory_id"]: d["reason"] for d in dry["decisions"]}
        assert reasons == {
            "old": "eligible",
            "pinned": "pinned_or_protected",
            "young": "within_retention_window",
        }
        assert dry["protected_count"] == 1

        applied = manager.apply_policies(dry_run=False)
        assert applied["deleted"] == 1
        assert deleted_ids == ["old"]
        assert qdrant.deleted == []
        assert policy.deleted_count == 1
        assert manager.get_statistics()["total_memories_deleted"] == 1

        # Without a callback, direct Qdrant deletion remains supported.
        qdrant_direct = FakeQdrant([{"id": "old2", "payload": self._old_payload()}])
        direct = RetentionPolicyManager(qdrant_direct)
        direct.create_policy(name="direct", retention_days=30)
        result = direct.apply_policies(dry_run=False)
        assert result["deleted"] == 1
        assert qdrant_direct.deleted == ["old2"]
