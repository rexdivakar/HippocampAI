"""The tenant check must read every JSON body FastAPI would parse.

FastAPI parses ``application/*+json`` bodies (and, in older releases, bodies
with no Content-Type) as JSON, so the middleware must check their user ids too.
"""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from hippocampai.api.async_app import app, get_service

pytestmark = pytest.mark.unit

JSON_LIKE_CONTENT_TYPES = [
    "application/merge-patch+json",
    "application/vnd.api+json",
    "application/json-patch+json",
    "APPLICATION/JSON",
    "text/plain",
    None,
]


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
    service = MagicMock()
    service.detect_memory_conflicts = AsyncMock(return_value=[])
    monkeypatch.setitem(app.dependency_overrides, get_service, lambda: service)
    client = TestClient(app, headers={"Authorization": "Bearer test-key"})
    yield client, service
    client.close()


def _post(client, path, payload, content_type):
    headers = {} if content_type is None else {"Content-Type": content_type}
    return client.post(path, content=json.dumps(payload).encode(), headers=headers)


@pytest.mark.parametrize("content_type", JSON_LIKE_CONTENT_TYPES)
def test_other_users_id_is_refused_whatever_the_content_type(guarded_client, content_type):
    client, service = guarded_client
    response = _post(
        client,
        "/v1/conflicts/resolve",
        {"user_id": "bob", "conflict_id": "c1", "strategy": "keep_newer"},
        content_type,
    )
    assert response.status_code == 403
    service.detect_memory_conflicts.assert_not_awaited()


@pytest.mark.parametrize("content_type", JSON_LIKE_CONTENT_TYPES)
def test_nested_user_ids_are_refused_whatever_the_content_type(guarded_client, content_type):
    client, _ = guarded_client
    response = _post(
        client,
        "/api/compaction/compact",
        {"user_id": "alice", "items": [{"user_id": "bob"}]},
        content_type,
    )
    assert response.status_code == 403


def test_merge_patch_body_for_another_user_never_reaches_a_route_without_its_own_check(
    guarded_client,
):
    # /api/compaction/compact rewrites the named user's memories and relies on
    # the middleware alone.
    client, _ = guarded_client
    response = _post(
        client, "/api/compaction/compact", {"user_id": "bob"}, "application/merge-patch+json"
    )
    assert response.status_code == 403


def test_own_user_id_is_still_accepted_with_a_json_suffix_type(guarded_client):
    client, service = guarded_client
    response = _post(
        client,
        "/v1/conflicts/resolve",
        {"user_id": "alice", "conflict_id": "c1", "strategy": "keep_newer"},
        "application/merge-patch+json",
    )
    # The request reached the route and looked up alice's own conflicts
    assert response.status_code != 403
    service.detect_memory_conflicts.assert_awaited_once_with(user_id="alice")


def test_bodies_that_are_not_json_are_left_to_the_route(guarded_client):
    client, service = guarded_client
    response = client.post(
        "/v1/conflicts/resolve",
        content=b"user_id=bob",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert response.status_code == 422
    service.detect_memory_conflicts.assert_not_awaited()
