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


def test_deeply_nested_body_is_refused_cleanly_not_500(guarded_client):
    client, service = guarded_client
    depth = 200_000
    body = ("[" * depth + "]" * depth).encode()
    response = client.post(
        "/v1/conflicts/resolve",
        content=body,
        headers={"Content-Type": "application/merge-patch+json"},
    )
    assert response.status_code == 400
    assert "nested too deeply" in response.json()["detail"]
    service.detect_memory_conflicts.assert_not_called()


def test_user_id_walk_handles_nesting_deeper_than_the_recursion_limit():
    from hippocampai.api.middleware import AuthMiddleware

    payload: dict = {"user_id": "bob"}
    for _ in range(50_000):
        payload = {"items": [payload]}
    payload["user_id"] = "alice"

    assert sorted(AuthMiddleware._declared_user_ids(payload)) == ["alice", "bob"]


def test_user_id_walk_skips_excluded_keys_and_none():
    from hippocampai.api.middleware import AuthMiddleware

    excluded = next(iter(AuthMiddleware._TENANT_SCAN_EXCLUDED_KEYS), None)
    payload = {"user_id": None, "a": [{"user_id": "carol"}, 3, "x"]}
    if excluded is not None:
        payload[excluded] = {"user_id": "mallory"}
    assert list(AuthMiddleware._declared_user_ids(payload)) == ["carol"]


def test_sync_app_caps_request_bodies_before_auth():
    import importlib

    pytest.importorskip("socketio")
    sync_app_module = importlib.import_module("hippocampai.api.app")
    from hippocampai.api.middleware import AuthMiddleware, BodySizeLimitMiddleware

    classes = [m.cls for m in sync_app_module.app.user_middleware]
    assert BodySizeLimitMiddleware in classes
    # user_middleware is outermost first: the size cap must wrap the auth check.
    assert classes.index(BodySizeLimitMiddleware) < classes.index(AuthMiddleware)
