"""Verify core HTTP authorization with an authenticated principal and fake storage."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from hippocampai.api.async_app import app, get_service
from hippocampai.models.memory import Memory, MemoryType

pytestmark = pytest.mark.unit


@pytest.fixture
def guarded_client(monkeypatch):
    auth = MagicMock()
    auth.validate_api_key = AsyncMock(
        return_value={
            "user_id": "alice",
            "api_key_id": "test-key",
            "tier": "admin",
            "scopes": ["memories:read", "memories:write"],
        }
    )
    auth.log_api_usage = AsyncMock()
    monkeypatch.setenv("USER_AUTH_ENABLED", "true")
    monkeypatch.setattr(app.state, "user_auth_enabled", True, raising=False)
    monkeypatch.setattr(app.state, "auth_service", auth, raising=False)
    monkeypatch.setattr(app.state, "rate_limiter", None, raising=False)
    alice = Memory(id="alice-id", text="Alice record", user_id="alice", type=MemoryType.FACT)
    bob = Memory(id="bob-id", text="Bob record", user_id="bob", type=MemoryType.FACT)
    service = MagicMock()
    service.get_memory = AsyncMock(
        side_effect=lambda mid, **kwargs: {"alice-id": alice, "bob-id": bob}.get(mid)
    )
    service.create_memory = AsyncMock(return_value=alice)
    service.get_memories = AsyncMock(return_value=[alice])
    service.update_memory = AsyncMock(return_value=alice)
    service.delete_memory = AsyncMock(return_value=True)
    service.batch_update_memories = AsyncMock(return_value=[alice])
    service.batch_delete_memories = AsyncMock(return_value={"alice-id": True})
    monkeypatch.setitem(app.dependency_overrides, get_service, lambda: service)
    # Deliberately do not run the production lifespan: only the gateway and fake
    # service participate. No real PostgreSQL, Redis, Qdrant, or model.
    client = TestClient(app, headers={"Authorization": "Bearer test-key"})
    yield client, service, auth
    client.close()


def test_owner_and_filter_mismatch_denied_before_storage(guarded_client):
    client, service, _ = guarded_client
    assert client.post("/v1/memories", json={"text": "X", "user_id": "bob"}).status_code == 403
    assert client.post(
        "/v1/memories/query", json={"user_id": "alice", "filters": {"user_id": "bob"}}
    ).status_code == 403
    assert client.post(
        "/v1/memories:remember", json={"text": "X", "user_id": "bob"}
    ).status_code == 403
    service.create_memory.assert_not_awaited()
    service.get_memories.assert_not_awaited()
    assert client.post("/v1/memories", json={"text": "X", "user_id": "alice"}).status_code == 201


def test_id_access_is_non_disclosing_and_does_not_mutate(guarded_client):
    client, service, _ = guarded_client
    assert client.get("/v1/memories/bob-id").status_code == 404
    assert client.get("/v1/memories/missing").status_code == 404
    assert client.patch("/v1/memories/bob-id", json={"text": "changed"}).status_code == 404
    assert client.delete("/v1/memories/bob-id").status_code == 404
    service.update_memory.assert_not_awaited()
    service.delete_memory.assert_not_awaited()
    assert all(call.kwargs["track_access"] is False for call in service.get_memory.await_args_list)
    assert client.get("/v1/memories/alice-id").status_code == 200


def test_batch_checks_all_owners_before_any_mutation(guarded_client):
    client, service, _ = guarded_client
    assert client.patch(
        "/v1/memories/batch",
        json={"updates": [{"memory_id": "alice-id"}, {"memory_id": "bob-id"}]},
    ).status_code == 404
    assert client.request(
        "DELETE", "/v1/memories/batch", json={"memory_ids": ["alice-id", "bob-id"]}
    ).status_code == 404
    service.batch_update_memories.assert_not_awaited()
    service.batch_delete_memories.assert_not_awaited()
    assert client.patch(
        "/v1/memories/batch", json={"updates": [{"memory_id": "alice-id"}]}
    ).status_code == 200


def test_read_only_key_cannot_write_and_global_cleanup_is_blocked(guarded_client):
    client, service, auth = guarded_client
    auth.validate_api_key.return_value["scopes"] = ["memories:read"]
    assert client.get("/v1/memories/alice-id").status_code == 200
    assert client.post("/v1/memories", json={"text": "X", "user_id": "alice"}).status_code == 403
    auth.validate_api_key.return_value["scopes"] = ["memories:write"]
    assert client.post("/v1/memories/cleanup").status_code == 403
    assert client.post("/v1/memories/expire", json={}).status_code == 403
    service.create_memory.assert_not_awaited()
