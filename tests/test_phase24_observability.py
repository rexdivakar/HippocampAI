"""Tests for the safe observability overview API route."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from hippocampai.api.async_app import app, get_service

pytestmark = pytest.mark.unit


class _FakeQdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self, points: list[dict]) -> None:
        self.points = points

    def scroll_all(self, collection_name, filters=None, page_size=1000):
        user_id = (filters or {}).get("user_id")
        return [
            point
            for point in self.points
            if point["collection"] == collection_name and point["payload"]["user_id"] == user_id
        ]


def _payload(user_id="alice", **overrides):
    now = datetime.now(timezone.utc)
    payload = {
        "id": f"{user_id}-1",
        "user_id": user_id,
        "text": f"{user_id} memory text",
        "type": "fact",
        "created_at": now.isoformat(),
        "updated_at": now.isoformat(),
        "metadata": {},
    }
    payload.update(overrides)
    return payload


@pytest.fixture
def overview_client(monkeypatch):
    auth = MagicMock()
    auth.validate_api_key = AsyncMock(
        return_value={
            "user_id": "alice",
            "api_key_id": "key-1",
            "tier": "free",
            "scopes": ["memories:read"],
        }
    )
    auth.log_api_usage = AsyncMock()
    monkeypatch.setenv("USER_AUTH_ENABLED", "true")
    monkeypatch.setattr(app.state, "user_auth_enabled", True, raising=False)
    monkeypatch.setattr(app.state, "auth_service", auth, raising=False)
    monkeypatch.setattr(app.state, "rate_limiter", None, raising=False)
    monkeypatch.setattr(app.state, "deployment_profile", "standalone", raising=False)
    monkeypatch.setattr(app.state, "cache_backend", "local", raising=False)
    monkeypatch.setattr(app.state, "lifecycle_store", object(), raising=False)
    monkeypatch.setattr(app.state, "background_tasks", None, raising=False)

    points = [
        {
            "id": "a1",
            "collection": "facts",
            "payload": _payload("alice", id="a1", metadata={"quarantined": True}),
        },
        {
            "id": "a2",
            "collection": "prefs",
            "payload": _payload("alice", id="a2", type="preference"),
        },
        {
            "id": "a3",
            "collection": "facts",
            "payload": _payload("alice", id="a3", is_archived=True),
        },
        {
            "id": "a4",
            "collection": "facts",
            "payload": _payload("alice", id="a4", is_deleted=True),
        },
        {"id": "b1", "collection": "facts", "payload": _payload("bob", id="b1")},
    ]
    service = SimpleNamespace(
        qdrant=_FakeQdrant(points),
        consistency_status=lambda: {
            "enabled": True,
            "backend": "sqlite",
            "path": "/private/secret/hippocampai_auth.db",
            "operations_by_status": {"completed": 2},
            "pending_operations": 1,
            "tombstones": 3,
            "entity_versions": 4,
        },
    )
    monkeypatch.setitem(app.dependency_overrides, get_service, lambda: service)
    client = TestClient(app, headers={"Authorization": "Bearer test-key"})
    yield client
    client.close()


def test_overview_is_tenant_scoped_and_omits_secrets_and_paths(overview_client):
    response = overview_client.get("/api/observability/overview", params={"user_id": "alice"})
    assert response.status_code == 200
    data = response.json()
    assert data["user_id"] == "alice"
    assert data["deployment_profile"] == "standalone"
    assert data["database"]["type"]
    assert data["cache"]["backend"] == "local"
    assert "model" in data["llm"]
    assert "circuit_breaker_enabled" in data["llm"]

    tenant = data["tenant"]
    assert tenant["total_memories"] == 4
    assert tenant["active_memories"] == 2
    assert tenant["archived_memories"] == 1
    assert tenant["deleted_memories"] == 1
    assert tenant["quarantined_memories"] == 1
    assert tenant["total_characters"] > 0
    assert tenant["total_estimated_tokens"] > 0
    assert tenant["storage_bytes"] > 0
    assert tenant["by_type"]["fact"]["count"] == 3
    assert tenant["by_type"]["preference"]["count"] == 1
    assert len(tenant["created_by_day"]) == 30
    assert tenant["created_by_day"][-1]["count"] == 4
    assert tenant["errors"] == []

    assert data["consistency"] == {
        "enabled": True,
        "backend": "sqlite",
        "operations_by_status": {"completed": 2},
        "pending_operations": 1,
        "tombstones": 3,
        "entity_versions": 4,
    }
    body = response.text
    assert "/private/secret" not in body
    assert "test-key" not in body
    assert "password" not in body.lower()

    forbidden = overview_client.get("/api/observability/overview", params={"user_id": "bob"})
    assert forbidden.status_code == 403


def test_overview_reports_partial_data_when_collection_scan_fails():
    class PartialQdrant(_FakeQdrant):
        def scroll_all(self, collection_name, filters=None, page_size=1000):
            if collection_name == "prefs":
                raise RuntimeError("qdrant unavailable")
            return super().scroll_all(collection_name, filters, page_size)

    service = SimpleNamespace(
        qdrant=PartialQdrant(
            [{"id": "a1", "collection": "facts", "payload": _payload("alice", id="a1")}]
        ),
        consistency_status=lambda: {"enabled": False},
    )
    from hippocampai.api.observability_routes import _tenant_memory_overview

    overview = _tenant_memory_overview(service, "alice")  # type: ignore[arg-type]
    assert overview["total_memories"] == 1
    assert overview["errors"] == ["scan_failed:prefs"]
