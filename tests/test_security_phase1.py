"""Security regression tests for Phase 1 authorization hardening."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
import socketio
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient
from pydantic import BaseModel
from starlette.requests import Request as StarletteRequest

from hippocampai.api import (
    feedback_routes,
    procedural_routes,
    prospective_routes,
    session_routes,
    trigger_routes,
)
from hippocampai.api.deps import get_current_user
from hippocampai.api.middleware import AuthMiddleware, require_admin, require_scope

pytestmark = pytest.mark.unit


def _auth(actor="alice", scopes=None, is_admin=False):
    auth = MagicMock()
    auth.validate_api_key = AsyncMock(
        return_value={
            "user_id": actor,
            "api_key_id": "test-key",
            "tier": "admin" if is_admin else "free",
            "scopes": scopes or ["memories:read", "memories:write"],
        }
    )
    auth.get_user = AsyncMock(return_value=SimpleNamespace(is_admin=is_admin))
    auth.log_api_usage = AsyncMock()
    return auth


def _guarded_app(auth, *, actor="alice", env_enabled=True):
    app = FastAPI()
    app.state.auth_service = auth
    app.state.rate_limiter = None
    app.add_middleware(AuthMiddleware)

    class Payload(BaseModel):
        user_id: str
        text: str = ""

    calls: list[str] = []

    @app.post("/secondary")
    def secondary(payload: Payload) -> dict[str, str]:
        calls.append(payload.user_id)
        return {"user_id": payload.user_id, "text": payload.text}

    @app.get("/secondary-query")
    def secondary_query(user_id: str) -> dict[str, str]:
        calls.append(user_id)
        return {"user_id": user_id}

    @app.post("/admin-action", dependencies=[Depends(require_admin)])
    def admin_action() -> dict[str, bool]:
        return {"ok": True}

    @app.post("/scoped-action", dependencies=[Depends(require_scope)])
    async def scoped_action() -> dict[str, bool]:
        return {"ok": True}

    @app.post("/v1/admin/example")
    def v1_admin() -> dict[str, bool]:
        return {"ok": True}

    return app, calls


def _request_for(actor="alice", scopes=None):
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [],
        "query_string": b"",
        "app": SimpleNamespace(state=SimpleNamespace(user_auth_enabled=True)),
    }
    request = StarletteRequest(scope)
    request.state.user_id = actor
    request.state.is_local_mode = False
    request.state.scopes = scopes or ["memories:read", "memories:write"]
    return request


def test_local_mode_without_auth_service_marks_trusted_request(monkeypatch):
    monkeypatch.setenv("USER_AUTH_ENABLED", "false")
    app = FastAPI()

    @app.get("/state")
    def state(request: Request):
        return {
            "local": getattr(request.state, "is_local_mode", False),
            "admin": getattr(request.state, "is_admin", False),
        }

    app.add_middleware(AuthMiddleware)
    response = TestClient(app).get("/state")
    assert response.status_code == 200
    assert response.json() == {"local": True, "admin": True}


def test_auth_required_without_backend_fails_closed(monkeypatch):
    monkeypatch.setenv("USER_AUTH_ENABLED", "true")
    app = FastAPI()

    @app.get("/anything")
    def anything():
        return {"ok": True}

    app.state.auth_service = None
    app.add_middleware(AuthMiddleware)
    response = TestClient(app).get("/anything")
    assert response.status_code == 503


def test_secondary_route_rejects_cross_tenant_body_and_query(monkeypatch):
    monkeypatch.setenv("USER_AUTH_ENABLED", "true")
    app, calls = _guarded_app(_auth("alice"))
    client = TestClient(app, headers={"Authorization": "Bearer test-key"})

    assert client.post("/secondary", json={"user_id": "bob", "text": "x"}).status_code == 403
    assert client.get("/secondary-query", params={"user_id": "bob"}).status_code == 403
    assert calls == []

    response = client.post("/secondary", json={"user_id": "alice", "text": "preserved"})
    assert response.status_code == 200
    assert response.json() == {"user_id": "alice", "text": "preserved"}


def test_secondary_route_rejects_missing_scope(monkeypatch):
    monkeypatch.setenv("USER_AUTH_ENABLED", "true")
    app, calls = _guarded_app(_auth("alice", scopes=["memories:read"]))
    client = TestClient(app, headers={"Authorization": "Bearer test-key"})

    assert client.post("/secondary", json={"user_id": "alice"}).status_code == 403
    assert calls == []


def test_admin_dependency_checks_real_admin_role(monkeypatch):
    monkeypatch.setenv("USER_AUTH_ENABLED", "true")
    non_admin, _ = _guarded_app(_auth("alice", is_admin=False))
    admin_actor = str(uuid4())
    admin, _ = _guarded_app(_auth(admin_actor, is_admin=True))

    client = TestClient(non_admin, headers={"Authorization": "Bearer test-key"})
    assert client.post("/admin-action").status_code == 403

    admin_client = TestClient(admin, headers={"Authorization": "Bearer test-key"})
    assert admin_client.post("/admin-action").status_code == 200
    assert admin_client.post("/v1/admin/example").status_code == 200


def test_v1_admin_path_denied_for_non_admin(monkeypatch):
    monkeypatch.setenv("USER_AUTH_ENABLED", "true")
    app, _ = _guarded_app(_auth(str(uuid4()), is_admin=False))
    client = TestClient(app, headers={"Authorization": "Bearer test-key"})
    assert client.post("/v1/admin/example").status_code == 403


def test_legacy_get_current_user_respects_authenticated_principal(monkeypatch):
    monkeypatch.setenv("USER_AUTH_ENABLED", "true")
    app = FastAPI()
    app.state.auth_service = _auth("alice")
    app.state.rate_limiter = None
    app.add_middleware(AuthMiddleware)

    @app.get("/whoami")
    def whoami(user_id: str = Depends(get_current_user)):
        return {"user_id": user_id}

    client = TestClient(app, headers={"Authorization": "Bearer test-key", "X-User-Id": "bob"})
    assert client.get("/whoami").json() == {"user_id": "alice"}


def test_legacy_get_current_user_local_header_fallback(monkeypatch):
    monkeypatch.setenv("AUTH_ENABLED", "false")
    monkeypatch.setenv("USER_AUTH_ENABLED", "false")
    app = FastAPI()

    @app.get("/whoami")
    def whoami(user_id: str = Depends(get_current_user)):
        return {"user_id": user_id}

    client = TestClient(app)
    assert client.get("/whoami", headers={"X-User-Id": "local-user"}).json() == {
        "user_id": "local-user"
    }


def test_session_destructive_route_requires_admin(monkeypatch):
    monkeypatch.setenv("USER_AUTH_ENABLED", "true")
    app = FastAPI()
    app.state.auth_service = _auth("alice", is_admin=False)
    app.state.rate_limiter = None
    app.add_middleware(AuthMiddleware)
    app.include_router(session_routes.router)
    client = TestClient(app, headers={"Authorization": "Bearer test-key"})
    response = client.post(
        "/api/sessions/wipe-user-data",
        json={
            "user_id": "alice",
            "admin_user_id": "alice",
            "confirm": True,
        },
    )
    assert response.status_code == 403


def test_prospective_intent_owner_check():
    request = _request_for("alice")
    client = SimpleNamespace(
        config=SimpleNamespace(enable_prospective_memory=True),
        prospective=SimpleNamespace(
            get_intent=lambda intent_id: SimpleNamespace(user_id="bob"),
        ),
    )
    with pytest.raises(Exception) as exc:
        prospective_routes.get_intent("intent-1", request, client=client)
    assert getattr(exc.value, "status_code", None) == 404


def test_trigger_history_owner_check():
    request = _request_for("alice")
    client = SimpleNamespace(
        trigger_manager=SimpleNamespace(
            get_trigger=lambda trigger_id: SimpleNamespace(user_id="bob"),
            get_fire_history=lambda trigger_id: [],
        )
    )
    with pytest.raises(Exception) as exc:
        trigger_routes.get_trigger_history("trigger-1", request, client=client)
    assert getattr(exc.value, "status_code", None) == 404


def test_feedback_route_hides_foreign_memory():
    request = _request_for("alice")
    client = SimpleNamespace(
        get_memory=lambda memory_id, raise_on_error=False: SimpleNamespace(user_id="bob"),
        feedback_manager=SimpleNamespace(get_aggregated_score=lambda memory_id: None),
    )
    with pytest.raises(Exception) as exc:
        feedback_routes.get_memory_feedback("memory-1", request, client=client)
    assert getattr(exc.value, "status_code", None) == 404


def test_procedural_rule_feedback_owner_check():
    request = _request_for("alice")
    client = SimpleNamespace(
        config=SimpleNamespace(enable_procedural_memory=True),
        procedural=SimpleNamespace(
            get_rule=lambda rule_id: SimpleNamespace(user_id="bob"),
            update_rule_effectiveness=lambda rule_id, ok: None,
        ),
    )
    with pytest.raises(Exception) as exc:
        procedural_routes.update_rule_effectiveness(
            "rule-1", request, SimpleNamespace(was_successful=True), client=client
        )
    assert getattr(exc.value, "status_code", None) == 404


@pytest.fixture
def websocket_state(monkeypatch):
    from hippocampai.api import websocket as ws

    old_service = ws._auth_service
    old_enabled = ws._user_auth_enabled
    old_clients = dict(ws.connected_clients)
    ws.connected_clients.clear()
    emit = AsyncMock()
    enter_room = AsyncMock()
    leave_room = AsyncMock()
    monkeypatch.setattr(ws.sio, "emit", emit)
    monkeypatch.setattr(ws.sio, "enter_room", enter_room)
    monkeypatch.setattr(ws.sio, "leave_room", leave_room)
    try:
        yield ws, emit, enter_room, leave_room
    finally:
        ws.connected_clients.clear()
        ws.connected_clients.update(old_clients)
        ws._auth_service = old_service
        ws._user_auth_enabled = old_enabled


@pytest.mark.asyncio
async def test_websocket_requires_api_key_and_binds_user_room(websocket_state):
    ws, emit, enter_room, leave_room = websocket_state
    auth = _auth("alice")
    ws.configure_websocket_auth(auth, user_auth_enabled=True)

    await ws.connect("sid-1", {}, {"api_key": "good-key", "user_id": "alice"})
    assert ws.connected_clients["sid-1"]["authenticated"] is True
    assert ws.connected_clients["sid-1"]["user_id"] == "alice"

    await ws.subscribe_user("sid-1", {"user_id": "alice"})
    enter_room.assert_awaited_with("sid-1", "user:alice")

    await ws.subscribe_user("sid-1", {"user_id": "bob"})
    leave_room.assert_not_awaited()
    assert any(call.args[0] == "error" for call in emit.await_args_list)
    assert not any(call.args == ("sid-1", "user:bob") for call in enter_room.await_args_list)


@pytest.mark.asyncio
async def test_websocket_rejects_invalid_or_unconfigured_auth(websocket_state):
    ws, _, _, _ = websocket_state
    auth = _auth("alice")
    auth.validate_api_key = AsyncMock(return_value=None)
    ws.configure_websocket_auth(auth, user_auth_enabled=True)

    with pytest.raises(socketio.exceptions.ConnectionRefusedError):
        await ws.connect("sid-invalid", {}, {"api_key": "bad"})
    with pytest.raises(socketio.exceptions.ConnectionRefusedError):
        await ws.connect("sid-missing", {}, None)

    ws.configure_websocket_auth(None, user_auth_enabled=True)
    with pytest.raises(socketio.exceptions.ConnectionRefusedError):
        await ws.connect("sid-unavailable", {}, {"api_key": "good"})


@pytest.mark.asyncio
async def test_websocket_local_mode_preserves_legacy_subscription(websocket_state):
    ws, _, enter_room, _ = websocket_state
    ws.configure_websocket_auth(None, user_auth_enabled=False)

    await ws.connect("sid-local", {}, {"user_id": "local-user"})
    assert ws.connected_clients["sid-local"]["authenticated"] is False
    await ws.subscribe_user("sid-local", {"user_id": "any-room"})
    enter_room.assert_awaited_with("sid-local", "user:any-room")


@pytest.mark.asyncio
async def test_websocket_resubscribe_leaves_previous_room(websocket_state):
    ws, _, enter_room, leave_room = websocket_state
    ws.configure_websocket_auth(None, user_auth_enabled=False)

    await ws.connect("sid-resub", {}, {"user_id": "first"})
    await ws.subscribe_user("sid-resub", {"user_id": "first"})
    await ws.subscribe_user("sid-resub", {"user_id": "second"})
    leave_room.assert_awaited_with("sid-resub", "user:first")
    enter_room.assert_awaited_with("sid-resub", "user:second")
