"""Unit tests for durable mutation outbox, tombstones, versions and API handling."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from hippocampai.api import async_app, consistency_routes
from hippocampai.api.async_app import get_service
from hippocampai.consistency import (
    IdempotencyConflictError,
    MemoryMutationCoordinator,
    MutationStore,
    TombstonedMemoryError,
    VersionConflictError,
)
from hippocampai.models.memory import Memory, MemoryType

pytestmark = pytest.mark.unit


@pytest.fixture
def store(tmp_path):
    return MutationStore(str(tmp_path / "mutations.db"))


@pytest.fixture
def coordinator(store):
    return MemoryMutationCoordinator(store)


class TestMutationStore:
    def test_idempotent_begin_duplicate_and_conflict(self, store):
        record, created = store.begin_operation(
            user_id="alice",
            memory_id="m1",
            operation="create",
            payload={"text": "hello"},
            idempotency_key="key-1",
        )
        assert created is True
        assert record.status == "pending"
        again, created_again = store.begin_operation(
            user_id="alice",
            memory_id="m1",
            operation="create",
            payload={"text": "hello"},
            idempotency_key="key-1",
        )
        assert created_again is False
        assert again.operation_id == record.operation_id

        with pytest.raises(IdempotencyConflictError):
            store.begin_operation(
                user_id="alice",
                memory_id="m1",
                operation="create",
                payload={"text": "different"},
                idempotency_key="key-1",
            )

        # The same key is scoped per user.
        other, other_created = store.begin_operation(
            user_id="bob",
            memory_id="m2",
            operation="create",
            payload={"text": "other"},
            idempotency_key="key-1",
        )
        assert other_created is True and other.user_id == "bob"

    def test_operation_lifecycle_retry_failure_and_compensation(self, store):
        record, _ = store.begin_operation(
            user_id="alice", memory_id="m1", operation="update", payload={"v": 1}
        )
        failed = store.fail_operation(record.operation_id, "temporary", retryable=True)
        assert failed is not None
        assert failed.status == "pending"
        assert failed.attempts == 1
        assert failed.last_error == "temporary"
        assert [op.operation_id for op in store.list_pending_operations()] == [record.operation_id]

        completed = store.complete_operation(
            record.operation_id,
            result={"ok": True},
            mark_version={
                "memory_id": "m1",
                "user_id": "alice",
                "create": False,
                "deleted": False,
            },
        )
        assert completed is not None and completed.status == "completed"
        assert completed.result == {"ok": True}
        assert store.get_current_version("m1") == 1
        assert store.list_pending_operations() == []

        record2, _ = store.begin_operation(
            user_id="alice", memory_id="m2", operation="create", payload={}
        )
        permanent = store.fail_operation(record2.operation_id, "bad", retryable=False)
        assert permanent is not None and permanent.status == "failed"
        retried = store.retry_operation(record2.operation_id)
        assert retried is not None and retried.status == "pending"
        compensated = store.compensate_operation(record2.operation_id)
        assert compensated is not None and compensated.status == "compensated"

    def test_tombstone_delete_durability_idempotency_and_listing(self, store):
        record, created = store.begin_operation(
            user_id="alice",
            memory_id="m1",
            operation="delete",
            payload={"collection": "facts"},
            tombstone_reason="user_requested",
            tombstone_metadata={"reason": "user_requested"},
        )
        assert created is True
        assert store.is_tombstoned("m1") is True
        tomb = store.get_tombstone("m1")
        assert tomb is not None
        assert tomb.reason == "user_requested"
        assert tomb.operation_id == record.operation_id
        assert store.get_tombstone_ids("alice") == {"m1"}
        assert store.get_tombstone_ids("bob") == set()

        # Repeating a tombstone keeps the original deletion record.
        tomb2 = store.add_tombstone("m1", "alice", "other")
        assert tomb2.reason == "user_requested"
        assert len(store.list_tombstones("alice")) == 1

    def test_entity_versions_optimistic_conflict_and_delete_marker(self, store):
        assert store.get_current_version("m1") == 0
        assert store.set_created_version("m1", "alice") == 1
        assert store.bump_version("m1", "alice", expected_version=1) == 2
        with pytest.raises(VersionConflictError) as exc:
            store.bump_version("m1", "alice", expected_version=1)
        assert exc.value.expected == 1 and exc.value.actual == 2
        assert store.bump_version("m1", "alice", expected_version=2, deleted=True) == 3
        version = store.get_entity_version("m1")
        assert version is not None and version.version == 3 and version.deleted is True

    def test_persistence_across_restart(self, tmp_path):
        path = str(tmp_path / "persist.db")
        store = MutationStore(path)
        record, _ = store.begin_operation(
            user_id="alice", memory_id="m1", operation="delete", payload={}, tombstone_reason="x"
        )
        store = MutationStore(path)
        assert store.is_tombstoned("m1") is True
        loaded = store.get_operation(record.operation_id)
        assert loaded is not None and loaded.status == "pending"
        assert len(store.list_pending_operations()) == 1


class TestCoordinator:
    def test_reconcile_completes_retries_and_compensates_tombstoned(self, coordinator):
        store = coordinator.store
        first, _ = store.begin_operation(
            user_id="alice", memory_id="m1", operation="update", payload={"memory": {"id": "m1"}}
        )
        second, _ = store.begin_operation(
            user_id="alice", memory_id="m2", operation="update", payload={"memory": {"id": "m2"}}
        )
        third, _ = store.begin_operation(
            user_id="alice", memory_id="m3", operation="create", payload={"memory": {"id": "m3"}}
        )
        # m2 is tombstoned after its update was queued -> must be compensated, not replayed.
        store.add_tombstone("m2", "alice", "deleted")
        calls: list[str] = []

        def handler(record):
            calls.append(record.memory_id)
            if record.memory_id == "m3":
                raise RuntimeError("temporary outage")
            return {
                "result": {"updated": record.memory_id},
                "_mark_version": {
                    "memory_id": record.memory_id,
                    "user_id": "alice",
                    "create": False,
                    "deleted": False,
                },
            }

        result = coordinator.reconcile_pending(handler)
        assert result["checked"] == 3
        assert result["completed"] == 1
        assert result["compensated"] == 1
        assert result["failed"] == 1
        assert calls == ["m1", "m3"]
        assert store.get_operation(first.operation_id).status == "completed"
        assert store.get_operation(second.operation_id).status == "compensated"
        retry = store.get_operation(third.operation_id)
        assert retry.status == "pending" and retry.attempts == 1
        assert store.get_current_version("m1") == 1

        # Retry succeeds after recovery.
        result2 = coordinator.reconcile_pending(
            lambda record: {
                "result": {"created": record.memory_id},
                "_mark_version": {
                    "memory_id": record.memory_id,
                    "user_id": "alice",
                    "create": True,
                    "deleted": False,
                },
            }
        )
        assert result2["completed"] == 1
        assert store.get_operation(third.operation_id).status == "completed"
        assert store.get_current_version("m3") == 1

    def test_orphan_detection_and_purge_only_tombstoned(self, coordinator):
        class FakeQdrant:
            collection_facts = "facts"
            collection_prefs = "prefs"

            def __init__(self):
                self.data = {
                    "facts": [
                        {"id": "alive", "payload": {"user_id": "alice"}},
                        {"id": "ghost", "payload": {"user_id": "alice"}},
                    ],
                    "prefs": [{"id": "pref-ghost", "payload": {"user_id": "alice"}}],
                }
                self.deleted: dict[str, list[str]] = {}

            def scroll(self, *, collection_name, filters=None, limit=10000):
                return self.data[collection_name]

            def delete(self, *, collection_name, ids):
                self.deleted[collection_name] = list(ids)

        qdrant = FakeQdrant()
        coordinator.tombstone("ghost", "alice", "deleted")
        coordinator.tombstone("pref-ghost", "alice", "deleted")

        orphans = coordinator.detect_orphans(qdrant)
        assert {(o["collection"], o["memory_id"]) for o in orphans} == {
            ("facts", "ghost"),
            ("prefs", "pref-ghost"),
        }
        outcome = coordinator.purge_orphans(qdrant)
        assert outcome["orphans_found"] == 2
        assert outcome["orphans_deleted"] == 2
        assert qdrant.deleted == {"facts": ["ghost"], "prefs": ["pref-ghost"]}


class TestConsistencyApi:
    def _auth_client(self, monkeypatch, service):
        auth = MagicMock()
        auth.validate_api_key = AsyncMock(
            return_value={
                "user_id": "alice",
                "api_key_id": "key",
                "tier": "admin",
                "scopes": ["memories:read", "memories:write"],
            }
        )
        auth.get_user = AsyncMock(return_value=SimpleNamespace(is_admin=True))
        auth.log_api_usage = AsyncMock()
        monkeypatch.setenv("USER_AUTH_ENABLED", "true")
        monkeypatch.setattr(async_app.app.state, "user_auth_enabled", True, raising=False)
        monkeypatch.setattr(async_app.app.state, "auth_service", auth, raising=False)
        monkeypatch.setattr(async_app.app.state, "rate_limiter", None, raising=False)
        monkeypatch.setattr(async_app.app.state, "audit_logger", None, raising=False)
        monkeypatch.setitem(async_app.app.dependency_overrides, get_service, lambda: service)
        return TestClient(async_app.app, headers={"Authorization": "Bearer test-key"})

    def test_create_update_delete_idempotency_and_version_headers(self, monkeypatch):
        memory = Memory(id="m1", text="hello", user_id="alice", type=MemoryType.FACT)
        service = MagicMock()
        service.get_memory = AsyncMock(return_value=memory)
        service.create_memory = AsyncMock(return_value=memory)
        service.update_memory = AsyncMock(return_value=memory)
        service.delete_memory = AsyncMock(return_value=True)
        service.mutation_coordinator = SimpleNamespace(
            store=SimpleNamespace(get_current_version=lambda mid: 3)
        )
        client = self._auth_client(monkeypatch, service)
        try:
            created = client.post(
                "/v1/memories",
                json={"text": "hello", "user_id": "alice"},
                headers={"Idempotency-Key": "create-1"},
            )
            assert created.status_code == 201
            assert service.create_memory.await_args.kwargs["idempotency_key"] == "create-1"

            updated = client.patch(
                "/v1/memories/m1",
                json={"text": "changed"},
                headers={"If-Match": '"2"', "Idempotency-Key": "update-1"},
            )
            assert updated.status_code == 200
            assert updated.headers["ETag"] == '"3"'
            assert service.update_memory.await_args.kwargs["expected_version"] == 2
            assert service.update_memory.await_args.kwargs["idempotency_key"] == "update-1"

            deleted = client.delete(
                "/v1/memories/m1",
                headers={"If-Match": '"3"', "Idempotency-Key": "delete-1"},
            )
            assert deleted.status_code == 200
            assert service.delete_memory.await_args.kwargs["expected_version"] == 3
            assert service.delete_memory.await_args.kwargs["idempotency_key"] == "delete-1"

            invalid = client.patch(
                "/v1/memories/m1", json={"text": "x"}, headers={"If-Match": "not-an-int"}
            )
            assert invalid.status_code == 400
        finally:
            async_app.app.dependency_overrides.pop(get_service, None)

    def test_conflict_and_tombstone_errors_map_to_http_codes(self, monkeypatch):
        memory = Memory(id="m1", text="hello", user_id="alice", type=MemoryType.FACT)
        service = MagicMock()
        service.get_memory = AsyncMock(return_value=memory)
        service.mutation_coordinator = SimpleNamespace(
            store=SimpleNamespace(get_current_version=lambda mid: 1)
        )
        service.update_memory = AsyncMock(
            side_effect=VersionConflictError("m1", expected=1, actual=2)
        )
        service.create_memory = AsyncMock(side_effect=TombstonedMemoryError("gone"))
        service.delete_memory = AsyncMock(side_effect=IdempotencyConflictError("different"))
        client = self._auth_client(monkeypatch, service)
        try:
            conflict = client.patch(
                "/v1/memories/m1", json={"text": "x"}, headers={"If-Match": '"1"'}
            )
            assert conflict.status_code == 409
            assert "expected 1, actual 2" in conflict.text
            tomb = client.post("/v1/memories", json={"text": "x", "user_id": "alice"})
            assert tomb.status_code == 410
            idem = client.delete("/v1/memories/m1")
            assert idem.status_code == 409
        finally:
            async_app.app.dependency_overrides.pop(get_service, None)

    def test_admin_consistency_route_functions(self):
        service = SimpleNamespace(
            consistency_status=lambda: {"enabled": True, "pending_operations": 1},
            list_consistency_operations=lambda **kwargs: [
                {"operation_id": "op1", "payload": {"secret": "memory text"}}
            ],
            list_tombstones=lambda **kwargs: [{"memory_id": "m1"}],
            reconcile_pending_mutations=AsyncMock(return_value={"enabled": True, "checked": 1}),
            reconcile_orphan_memories=lambda **kwargs: {"enabled": True, "orphans_deleted": 0},
        )
        import asyncio

        assert (
            asyncio.run(consistency_routes.consistency_status(service=service))[
                "pending_operations"
            ]
            == 1
        )
        ops = asyncio.run(consistency_routes.list_operations(service=service))
        assert ops == [{"operation_id": "op1"}]
        assert asyncio.run(consistency_routes.list_tombstones(service=service)) == [
            {"memory_id": "m1"}
        ]
        rec = asyncio.run(
            consistency_routes.reconcile_consistency(
                limit=10, purge_orphans=True, user_id="alice", service=service
            )
        )
        assert rec["orphans"]["orphans_deleted"] == 0
        service.reconcile_pending_mutations.assert_awaited_once_with(limit=10)
