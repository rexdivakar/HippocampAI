"""Tests for Phase 13 service lifecycle wiring and lifecycle REST routes."""

from __future__ import annotations

import re
import zlib
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
import pytest_asyncio
from qdrant_client import QdrantClient

from hippocampai.api import lifecycle_routes
from hippocampai.consistency import MutationStore
from hippocampai.consistency.lifecycle_store import LifecycleStateStore
from hippocampai.feedback.feedback_manager import FeedbackType
from hippocampai.models.memory import Memory, MemoryType
from hippocampai.retention.policies import RetentionPolicyManager
from hippocampai.services.memory_service import MemoryManagementService
from hippocampai.storage.local_store import LocalMemoryKVStore
from hippocampai.vector.qdrant_store import QdrantStore

pytestmark = pytest.mark.unit

DIMENSION = 384


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class WordEmbedder:
    dimension = DIMENSION

    def encode_single(self, text: str) -> np.ndarray:
        vector = np.zeros(DIMENSION, dtype=np.float32)
        for word in _words(text):
            vector[zlib.crc32(word.encode()) % DIMENSION] += 1
        return vector / (np.linalg.norm(vector) or 1)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([self.encode_single(text) for text in texts])


class WordReranker:
    def __init__(self, *args, **kwargs):
        pass

    def rerank(self, query, candidates, top_k):
        scored = [
            (
                doc_id,
                text,
                score,
                float(len(set(_words(query)) & set(_words(text)))),
            )
            for doc_id, text, score in candidates
        ]
        return sorted(scored, key=lambda item: item[3], reverse=True)[:top_k]


def _make_service(
    monkeypatch,
    db_path: str,
    qdrant_client: QdrantClient,
    kv: LocalMemoryKVStore,
) -> MemoryManagementService:
    monkeypatch.setattr(
        "hippocampai.vector.qdrant_store.QdrantClient",
        lambda **kwargs: qdrant_client,
    )
    store = QdrantStore(
        collection_facts="phase13_facts",
        collection_prefs="phase13_prefs",
        dimension=DIMENSION,
    )
    return MemoryManagementService(
        qdrant_store=store,
        embedder=WordEmbedder(),
        reranker=WordReranker(),
        redis_store=kv,
        mutation_store=MutationStore(db_path),
        lifecycle_store=LifecycleStateStore(db_path),
    )


@pytest_asyncio.fixture
async def service(tmp_path, monkeypatch):
    kv = LocalMemoryKVStore(cache_ttl=60)
    await kv.connect()
    service = _make_service(
        monkeypatch,
        str(tmp_path / "lifecycle.db"),
        QdrantClient(":memory:"),
        kv,
    )
    yield service
    await kv.close()


class TestServiceLifecycleIntegration:
    @pytest.mark.asyncio
    async def test_create_update_delete_wire_tms_feedback_and_versions(self, service):
        created = await service.create_memory(
            text="Alice likes tea", user_id="alice", importance=8.0
        )
        belief = service.get_belief_state(created.id)
        assert belief is not None and belief.state.value == "active"

        updated = await service.update_memory(created.id, text="Alice likes green tea")
        assert updated is not None
        belief = service.get_belief_state(created.id)
        assert belief is not None
        assert belief.text == "Alice likes green tea"
        assert belief.revisions
        assert belief.revisions[-1].reason == "memory_updated"

        service.revise_belief(belief.belief_id, "retracted", reason="user correction")
        recalled = await service.recall_memories("green tea", user_id="alice", k=5)
        assert all(result.memory.id != created.id for result in recalled)
        assert all(memory.id != created.id for memory in await service.get_memories("alice"))

        event = service.record_feedback(created.id, "alice", FeedbackType.RELEVANT, query="tea")
        assert event.score == 1.0
        assert service.get_feedback_stats("alice")["relevant"] == 1

        deleted = await service.delete_memory(created.id, reason="deleted")
        assert deleted is True
        assert service.get_belief_state(created.id) is None
        assert service.get_memory_feedback(created.id, user_id="alice") is None

    @pytest.mark.asyncio
    async def test_retention_async_apply_invalidates_lifecycle_state(self, service):
        memory = await service.create_memory(
            text="Old temporary memory", user_id="alice", importance=2.0
        )
        service.record_feedback(memory.id, "alice", FeedbackType.OUTDATED)
        policy = service.create_retention_policy(
            name="short", retention_days=1, user_id="alice", min_importance=8.0
        )
        collection = memory.collection_name(
            service.qdrant.collection_facts, service.qdrant.collection_prefs
        )
        service.qdrant.client.set_payload(
            collection_name=collection,
            payload={"created_at": (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()},
            points=[memory.id],
        )

        dry = await service.apply_retention_policies(user_id="alice", dry_run=True)
        assert dry["deleted"] == 1 and dry["decisions"][0]["decision"] == "delete"
        assert (await service.get_memory(memory.id)) is not None

        applied = await service.apply_retention_policies(user_id="alice", dry_run=False)
        assert applied["deleted"] == 1
        assert (await service.get_memory(memory.id)) is None
        assert service.get_belief_state(memory.id) is None
        assert service.get_memory_feedback(memory.id, user_id="alice") is None
        assert service.get_retention_policy(policy.id).deleted_count == 1

    @pytest.mark.asyncio
    async def test_lifecycle_state_survives_service_restart(self, tmp_path, monkeypatch):
        db_path = str(tmp_path / "restart.db")
        kv1 = LocalMemoryKVStore(cache_ttl=60)
        await kv1.connect()
        first = _make_service(monkeypatch, db_path, QdrantClient(":memory:"), kv1)
        memory = await first.create_memory(text="Persist belief", user_id="alice")
        first.record_feedback(memory.id, "alice", FeedbackType.PARTIALLY_RELEVANT)
        policy = first.create_retention_policy(name="persisted", retention_days=30, user_id="alice")
        await kv1.close()

        kv2 = LocalMemoryKVStore(cache_ttl=60)
        await kv2.connect()
        second = _make_service(monkeypatch, db_path, QdrantClient(":memory:"), kv2)
        belief = second.get_belief_state(memory.id)
        assert belief is not None and belief.user_id == "alice"
        assert second.get_feedback_stats("alice")["partially_relevant"] == 1
        assert second.get_retention_policy(policy.id).name == "persisted"
        await kv2.close()


class TestRetentionAsyncAndSyncCallbacks:
    @pytest.mark.asyncio
    async def test_async_apply_awaits_callback_and_counts_failures(self):
        deleted: list[str] = []

        class FakeQdrant:
            collection_facts = "facts"
            collection_prefs = "prefs"

            def scroll(self, collection_name, filters=None, limit=10000):
                return [
                    {
                        "id": "m1" if collection_name == "facts" else "m2",
                        "payload": {
                            "user_id": "alice",
                            "created_at": (
                                datetime.now(timezone.utc) - timedelta(days=5)
                            ).isoformat(),
                            "importance": 1.0,
                        },
                    }
                ]

        async def callback(memory_id: str) -> bool:
            deleted.append(memory_id)
            return memory_id != "m2"

        manager = RetentionPolicyManager(qdrant_store=FakeQdrant(), delete_callback=callback)
        manager.create_policy(name="p", retention_days=1, user_id="alice")
        result = await manager.apply_policies_async(user_id="alice")
        assert deleted == ["m1", "m2"]
        assert result["deleted"] == 1
        assert result["failed_count"] == 1

        sync_result = manager.apply_policies(user_id="alice")
        assert sync_result["deleted"] == 0
        assert sync_result["failed_count"] == 2


def _request(
    *,
    actor: str | None = "alice",
    local: bool = False,
    admin: bool = False,
    scopes: list[str] | None = None,
):
    state = SimpleNamespace(
        is_local_mode=local,
        user_id=None if local else actor,
        scopes=scopes or ["memories:read", "memories:write"],
        is_admin=admin,
    )
    return SimpleNamespace(
        state=state,
        app=SimpleNamespace(state=SimpleNamespace(user_auth_enabled=not local)),
    )


def _fake_lifecycle_service():
    memory = Memory(id="m1", text="Alice likes tea", user_id="alice", type=MemoryType.FACT)
    service = SimpleNamespace(
        get_memory=AsyncMock(return_value=memory),
        record_feedback=MagicMock(
            return_value=SimpleNamespace(feedback_type=FeedbackType.RELEVANT, score=1.0)
        ),
        get_memory_feedback=MagicMock(return_value={"score": 0.9, "event_count": 1}),
        get_feedback_stats=MagicMock(return_value={"relevant": 1}),
        evaluate_belief=MagicMock(
            return_value=MagicMock(model_dump=lambda mode=None: {"belief_id": "b1"})
        ),
        get_belief_state=MagicMock(
            return_value=SimpleNamespace(
                user_id="alice", model_dump=lambda mode=None: {"belief_id": "b1"}
            )
        ),
        get_belief=MagicMock(
            return_value=SimpleNamespace(
                user_id="alice", model_dump=lambda mode=None: {"belief_id": "b1"}
            )
        ),
        get_belief_history=MagicMock(return_value=[]),
        revise_belief=MagicMock(
            return_value=MagicMock(model_dump=lambda mode=None: {"revision_id": "r1"})
        ),
        get_contradictions=MagicMock(return_value=[]),
        get_contradiction=MagicMock(
            return_value=SimpleNamespace(belief_a_id="b1", belief_b_id="b2")
        ),
        resolve_contradiction=MagicMock(
            return_value=MagicMock(model_dump=lambda mode=None: {"link_id": "l1"})
        ),
        create_retention_policy=MagicMock(
            return_value=MagicMock(model_dump=lambda mode=None: {"id": "p1", "user_id": "alice"})
        ),
        list_retention_policies=MagicMock(
            return_value=[MagicMock(model_dump=lambda mode=None: {"id": "p1", "user_id": "alice"})]
        ),
        get_retention_policy=MagicMock(
            return_value=SimpleNamespace(user_id="alice", model_dump=lambda mode=None: {"id": "p1"})
        ),
        update_retention_policy=MagicMock(
            return_value=MagicMock(model_dump=lambda mode=None: {"id": "p1"})
        ),
        delete_retention_policy=MagicMock(return_value=True),
        apply_retention_policies=AsyncMock(return_value={"deleted": 0}),
        get_retention_statistics=MagicMock(return_value={"total_policies": 1}),
    )
    return service, memory


class TestLifecycleRoutes:
    @pytest.mark.asyncio
    async def test_feedback_routes_and_ownership(self):
        service, _ = _fake_lifecycle_service()
        actor_request = _request()
        payload = lifecycle_routes.LifecycleFeedbackRequest(
            user_id="alice", feedback_type="relevant", query="tea"
        )
        submitted = await lifecycle_routes.submit_lifecycle_feedback(
            "m1", payload, actor_request, service
        )
        assert submitted["score"] == 1.0
        service.record_feedback.assert_called_once()

        got = await lifecycle_routes.get_lifecycle_feedback(
            "m1", actor_request, user_id="alice", service=service
        )
        assert got["score"] == 0.9
        stats = await lifecycle_routes.get_lifecycle_feedback_stats(
            actor_request, user_id="alice", service=service
        )
        assert stats["stats"] == {"relevant": 1}

        local_request = _request(local=True)
        local_payload = lifecycle_routes.LifecycleFeedbackRequest(feedback_type="relevant")
        with pytest.raises(Exception):
            await lifecycle_routes.submit_lifecycle_feedback(
                "m1", local_payload, local_request, service
            )

    @pytest.mark.asyncio
    async def test_tms_routes_ownership_and_errors(self):
        service, _ = _fake_lifecycle_service()
        actor_request = _request()
        evaluate_payload = lifecycle_routes.BeliefEvaluateRequest(
            memory_id="m1", text="Alice likes tea", user_id="alice"
        )
        evaluated = await lifecycle_routes.evaluate_lifecycle_belief(
            evaluate_payload, actor_request, service
        )
        assert evaluated["belief_id"] == "b1"

        service.get_memory = AsyncMock(return_value=None)
        with pytest.raises(Exception) as missing:
            await lifecycle_routes.evaluate_lifecycle_belief(
                evaluate_payload, actor_request, service
            )
        assert getattr(missing.value, "status_code", None) == 404
        service.get_memory = AsyncMock(
            return_value=Memory(
                id="m1", text="Alice likes tea", user_id="alice", type=MemoryType.FACT
            )
        )

        revised = await lifecycle_routes.revise_lifecycle_belief(
            "b1",
            lifecycle_routes.BeliefReviseRequest(new_state="retracted", reason="fix"),
            actor_request,
            service,
        )
        assert revised["revision_id"] == "r1"
        history = await lifecycle_routes.get_lifecycle_belief_history("b1", actor_request, service)
        assert history == []

        contradictions = await lifecycle_routes.get_lifecycle_contradictions(
            actor_request, user_id="alice", include_resolved=False, service=service
        )
        assert contradictions == []

        resolved = await lifecycle_routes.resolve_lifecycle_contradiction(
            "l1",
            lifecycle_routes.ContradictionResolveRequest(winning_belief_id="b1"),
            actor_request,
            service,
        )
        assert resolved["link_id"] == "l1"

        other_request = _request(actor="bob")
        with pytest.raises(Exception) as foreign:
            await lifecycle_routes.get_lifecycle_belief("m1", other_request, service)
        assert getattr(foreign.value, "status_code", None) == 404

    @pytest.mark.asyncio
    async def test_retention_routes_user_scope_and_admin(self):
        service, _ = _fake_lifecycle_service()
        actor_request = _request()
        created = await lifecycle_routes.create_lifecycle_retention_policy(
            lifecycle_routes.RetentionPolicyCreateRequest(
                name="p", retention_days=30, user_id="alice"
            ),
            actor_request,
            service,
        )
        assert created["id"] == "p1"
        listed = await lifecycle_routes.list_lifecycle_retention_policies(
            actor_request, user_id="alice", enabled_only=True, service=service
        )
        assert listed[0]["id"] == "p1"

        updated = await lifecycle_routes.update_lifecycle_retention_policy(
            "p1",
            lifecycle_routes.RetentionPolicyUpdateRequest(retention_days=60),
            actor_request,
            service,
        )
        assert updated["id"] == "p1"
        deleted = await lifecycle_routes.delete_lifecycle_retention_policy(
            "p1", actor_request, service
        )
        assert deleted == {"deleted": True}

        applied = await lifecycle_routes.apply_lifecycle_retention_policies(
            actor_request, user_id="alice", dry_run=True, service=service
        )
        assert applied == {"deleted": 0}

        with pytest.raises(Exception) as global_denied:
            await lifecycle_routes.create_lifecycle_retention_policy(
                lifecycle_routes.RetentionPolicyCreateRequest(name="global", retention_days=30),
                actor_request,
                service,
            )
        assert getattr(global_denied.value, "status_code", None) == 403

        admin_request = _request(admin=True)
        service.get_retention_policy.return_value = SimpleNamespace(
            user_id=None, model_dump=lambda mode=None: {"id": "global"}
        )
        assert (
            await lifecycle_routes.get_lifecycle_retention_policy("global", admin_request, service)
        )["id"] == "global"
        stats = await lifecycle_routes.get_lifecycle_retention_stats(service=service)
        assert stats == {"total_policies": 1}

        other_request = _request(actor="bob")
        service.get_retention_policy.return_value = SimpleNamespace(
            user_id="alice", model_dump=lambda mode=None: {"id": "p1"}
        )
        with pytest.raises(Exception) as foreign:
            await lifecycle_routes.get_lifecycle_retention_policy("p1", other_request, service)
        assert getattr(foreign.value, "status_code", None) == 404


class TestServiceArtifactCleanupCallbacks:
    @pytest.mark.asyncio
    async def test_delete_notifies_registered_cleanup_hooks_best_effort(self, service):
        created = await service.create_memory(
            text="Alice stores a forgettable artifact", user_id="alice", importance=5.0
        )
        calls: list[tuple[str, str | None, str | None]] = []

        def failing_hook(memory_id, memory, user_id):
            raise RuntimeError("injected cleanup failure")

        service.register_artifact_cleanup(
            lambda memory_id, memory, user_id: calls.append(
                (memory_id, getattr(memory, "user_id", None), user_id)
            )
        )
        service.register_artifact_cleanup(
            lambda memory_id, memory, user_id: calls.append(
                (memory_id, getattr(memory, "user_id", None), user_id)
            )
        )
        service.register_artifact_cleanup(failing_hook)
        service.register_artifact_cleanup(
            lambda memory_id, memory, user_id: calls.append(
                ("after-failure", getattr(memory, "user_id", None), user_id)
            )
        )

        assert await service.delete_memory(created.id, reason="deleted") is True
        assert calls[:2] == [(created.id, "alice", "alice"), (created.id, "alice", "alice")]
        assert calls[-1] == ("after-failure", "alice", "alice")
        # Duplicate registration is idempotent.
        hook_calls = [0]
        hook = lambda *_: hook_calls.__setitem__(0, hook_calls[0] + 1)  # noqa: E731
        service.register_artifact_cleanup(hook)
        service.register_artifact_cleanup(hook)
        assert service._artifact_cleanup_callbacks.count(hook) == 1
