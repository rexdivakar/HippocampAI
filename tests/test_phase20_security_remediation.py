"""Security remediation tests for Phase 20 review findings."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from hippocampai.api import auth_routes, websocket
from hippocampai.api.async_app import (
    AccessPatternRequest,
    AccessPatternsRequest,
    HealthHistoryRequest,
    MemoryStatsRequest,
    TierMigrationRequest,
    TierStatsRequest,
    get_access_pattern,
    get_all_access_patterns,
    get_health_history,
    get_memory_events,
    get_memory_stats,
    get_memory_temperature,
    get_tier_statistics,
    migrate_memory_tier,
)
from hippocampai.api.middleware import AuthMiddleware
from hippocampai.models.memory import Memory, MemoryType
from hippocampai.pipeline.memory_lifecycle import MemoryLifecycleManager, MemoryTier

pytestmark = pytest.mark.unit


def _request(
    actor="alice",
    *,
    local=False,
    admin=False,
    scopes=None,
    auth_service=None,
    login_limiter=None,
):
    state = SimpleNamespace(
        is_local_mode=local,
        user_id=None if local else actor,
        scopes=scopes or ["memories:read", "memories:write"],
        is_admin=admin,
    )
    app_state = SimpleNamespace(
        user_auth_enabled=not local,
        auth_service=auth_service,
        login_limiter=login_limiter,
        audit_logger=None,
    )
    return SimpleNamespace(
        state=state,
        app=SimpleNamespace(state=app_state),
        client=SimpleNamespace(host="127.0.0.1"),
        headers={"user-agent": "pytest"},
    )


class TestLifecycleOwnership:
    @pytest.mark.asyncio
    async def test_service_requires_matching_tenant_identity(self):
        from hippocampai.services.memory_service import MemoryManagementService

        memory = Memory(id="m1", text="x", user_id="alice", type=MemoryType.FACT)
        service = MemoryManagementService.__new__(MemoryManagementService)
        service.get_memory = AsyncMock(return_value=memory)
        service.lifecycle_manager = MemoryLifecycleManager()

        assert await service.get_memory_temperature("m1", user_id="bob") is None
        result = await service.get_memory_temperature("m1", user_id="alice")
        assert result is not None
        assert await service.migrate_memory_tier("m1", MemoryTier.HOT, user_id="bob") is False

    @pytest.mark.asyncio
    async def test_temperature_and_migration_routes_reject_cross_tenant(self):
        memory = Memory(id="m1", text="x", user_id="alice", type=MemoryType.FACT)
        service = SimpleNamespace(
            get_memory=AsyncMock(return_value=memory),
            get_memory_temperature=AsyncMock(return_value={"tier": "warm"}),
            migrate_memory_tier=AsyncMock(return_value=True),
        )
        alice = _request("alice")
        bob = _request("bob")

        ok = await get_memory_temperature("m1", alice, service=service)
        assert ok == {"tier": "warm"}
        with pytest.raises(HTTPException) as foreign:
            await get_memory_temperature("m1", bob, service=service)
        assert foreign.value.status_code == 404
        assert service.get_memory_temperature.await_args.kwargs["user_id"] == "alice"

        allowed = await migrate_memory_tier(
            TierMigrationRequest(memory_id="m1", target_tier="hot"), alice, service=service
        )
        assert allowed["migrated"] is True
        assert service.migrate_memory_tier.await_args.kwargs["user_id"] == "alice"
        with pytest.raises(HTTPException) as foreign_migrate:
            await migrate_memory_tier(
                TierMigrationRequest(memory_id="m1", target_tier="hot"), bob, service=service
            )
        assert foreign_migrate.value.status_code == 404

        service.get_tier_statistics = AsyncMock(return_value={"total_memories": 1})
        with pytest.raises(HTTPException) as foreign_stats:
            await get_tier_statistics(TierStatsRequest(user_id="alice"), bob, service=service)
        assert foreign_stats.value.status_code == 403

    @pytest.mark.asyncio
    async def test_temperature_route_returns_404_for_missing_memory(self):
        service = SimpleNamespace(get_memory=AsyncMock(return_value=None))
        with pytest.raises(HTTPException) as missing:
            await get_memory_temperature("missing", _request("alice"), service=service)
        assert missing.value.status_code == 404


class TestMonitoringTenantScope:
    @pytest.mark.asyncio
    async def test_events_force_actor_scope_and_admin_global(self, monkeypatch):
        calls = []

        class FakeTracker:
            def get_memory_events(self, **kwargs):
                calls.append(kwargs)
                return []

        monkeypatch.setattr(
            "hippocampai.monitoring.memory_tracker.get_tracker", lambda: FakeTracker()
        )
        service = SimpleNamespace(get_memory=AsyncMock(return_value=None))

        await get_memory_events(http_request=_request("alice"), service=service)
        assert calls[-1]["user_id"] == "alice"
        await get_memory_events(user_id="alice", http_request=_request("alice"), service=service)
        assert calls[-1]["user_id"] == "alice"
        with pytest.raises(HTTPException) as foreign:
            await get_memory_events(user_id="bob", http_request=_request("alice"), service=service)
        assert foreign.value.status_code == 403
        await get_memory_events(
            user_id=None, http_request=_request("admin", admin=True), service=service
        )
        assert calls[-1]["user_id"] is None

    @pytest.mark.asyncio
    async def test_monitoring_post_routes_reject_foreign_user_and_memory(self, monkeypatch):
        tracker = SimpleNamespace(
            get_memory_stats=lambda user_id: {"user_id": user_id},
            get_access_pattern=lambda **kwargs: None,
            get_all_access_patterns=lambda user_id: [],
        )
        monkeypatch.setattr("hippocampai.monitoring.memory_tracker.get_tracker", lambda: tracker)
        service = SimpleNamespace(
            get_memory=AsyncMock(
                return_value=Memory(id="m1", text="x", user_id="alice", type=MemoryType.FACT)
            )
        )
        alice = _request("alice")
        assert (await get_memory_stats(MemoryStatsRequest(user_id="alice"), alice))[
            "user_id"
        ] == "alice"
        with pytest.raises(HTTPException) as foreign_stats:
            await get_memory_stats(MemoryStatsRequest(user_id="bob"), alice)
        assert foreign_stats.value.status_code == 403
        with pytest.raises(HTTPException) as foreign_patterns:
            await get_all_access_patterns(AccessPatternsRequest(user_id="bob"), alice)
        assert foreign_patterns.value.status_code == 403
        with pytest.raises(HTTPException) as foreign_access:
            await get_access_pattern(
                AccessPatternRequest(memory_id="m1", user_id="alice"),
                _request("bob"),
                service=service,
            )
        assert foreign_access.value.status_code in {403, 404}
        with pytest.raises(HTTPException) as foreign_health:
            await get_health_history(
                HealthHistoryRequest(memory_id="m1", user_id="alice"),
                _request("bob"),
                service=service,
            )
        assert foreign_health.value.status_code in {403, 404}


class TestScopeMappingAndPublicAuth:
    def test_read_only_post_recall_accepts_read_only_key(self, monkeypatch):
        pytest.importorskip("socketio")
        app = FastAPI()
        auth = MagicMock()
        auth.validate_api_key = AsyncMock(
            return_value={
                "user_id": "alice",
                "api_key_id": "key-1",
                "tier": "free",
                "scopes": ["memories:read"],
            }
        )
        auth.get_user = AsyncMock(return_value=SimpleNamespace(is_admin=False))
        auth.log_api_usage = AsyncMock()
        app.state.auth_service = auth
        app.state.rate_limiter = None
        app.state.user_auth_enabled = True
        app.add_middleware(AuthMiddleware)

        @app.post("/v1/memories/recall")
        def recall_route(payload: dict) -> dict:
            return {"user_id": payload["user_id"]}

        @app.post("/v1/predictions/patterns")
        def prediction_route(payload: dict) -> dict:
            return {"user_id": payload["user_id"]}

        @app.post("/v1/memories")
        def write_route(payload: dict) -> dict:
            return payload

        @app.post("/auth/validate")
        def public_validate() -> dict:
            return {"valid": True}

        client = TestClient(app, headers={"Authorization": "Bearer read-key"})
        ok = client.post("/v1/memories/recall", json={"user_id": "alice"})
        assert ok.status_code == 200
        cross = client.post("/v1/memories/recall", json={"user_id": "bob"})
        assert cross.status_code == 403
        prediction = client.post("/v1/predictions/patterns", json={"user_id": "alice"})
        assert prediction.status_code == 200
        cross_prediction = client.post("/v1/predictions/patterns", json={"user_id": "bob"})
        assert cross_prediction.status_code == 403
        denied = client.post("/v1/memories", json={"user_id": "alice"})
        assert denied.status_code == 403
        public = client.post("/auth/validate", json={})
        assert public.status_code == 200


class TestAuthContract:
    @pytest.mark.asyncio
    async def test_validate_requires_matching_api_key_when_auth_service_enabled(self):
        auth_service = MagicMock()
        auth_service.validate_api_key = AsyncMock(
            return_value={
                "user_id": "alice",
                "api_key_id": "k1",
                "tier": "free",
                "scopes": ["memories:read"],
            }
        )
        request = _request("alice", auth_service=auth_service)
        payload = auth_routes.ValidateSessionRequest(unique_id="session-x", api_key="real-key")
        original_lookup = auth_routes._get_user_id_from_session
        auth_routes._get_user_id_from_session = lambda uid: "alice"
        try:
            valid = await auth_routes.validate_session(payload, request)
            assert valid.valid is True and valid.user_id == "alice"
            missing_key = await auth_routes.validate_session(
                auth_routes.ValidateSessionRequest(unique_id="session-x"), request
            )
            assert missing_key.valid is False
            auth_service.validate_api_key = AsyncMock(return_value=None)
            bad_key = await auth_routes.validate_session(payload, request)
            assert bad_key.valid is False
        finally:
            auth_routes._get_user_id_from_session = original_lookup

    @pytest.mark.asyncio
    async def test_signup_disabled_when_auth_enabled(self):
        request = _request("alice")
        with pytest.raises(HTTPException) as exc:
            await auth_routes.signup(auth_routes.SignupRequest(), request)
        assert exc.value.status_code == 403

    def test_frontend_auth_does_not_synthesize_placeholder_tokens(self):
        login = Path("frontend/src/pages/LoginPage.tsx").read_text()
        api_ts = Path("frontend/src/services/api.ts").read_text()
        assert "'session_' +" not in login
        assert "demo_token_" not in login
        assert "localStorage.setItem('auth_token'" not in api_ts
        assert "localStorage.getItem('auth_token')" not in api_ts
        assert "this.authToken = token" in api_ts
        app_ts = Path("frontend/src/App.tsx").read_text()
        assert "localStorage.setItem('auth_token'" not in app_ts
        assert "auth_mode" in app_ts
        ws_ts = Path("frontend/src/hooks/useWebSocket.ts").read_text()
        assert "apiClient.getAuthToken()" in ws_ts
        assert "localStorage.getItem('auth_token')" not in ws_ts


class TestSocketAuthorizationAndRevocation:
    @pytest.fixture
    def ws_state(self, monkeypatch):
        old_service = websocket._auth_service
        old_enabled = websocket._user_auth_enabled
        old_clients = dict(websocket.connected_clients)
        websocket.connected_clients.clear()
        emit = AsyncMock()
        enter_room = AsyncMock()
        leave_room = AsyncMock()
        disconnect = AsyncMock()
        monkeypatch.setattr(websocket.sio, "emit", emit)
        monkeypatch.setattr(websocket.sio, "enter_room", enter_room)
        monkeypatch.setattr(websocket.sio, "leave_room", leave_room)
        monkeypatch.setattr(websocket.sio, "disconnect", disconnect)
        yield websocket, emit, enter_room, disconnect
        websocket.connected_clients.clear()
        websocket.connected_clients.update(old_clients)
        websocket._auth_service = old_service
        websocket._user_auth_enabled = old_enabled

    @pytest.mark.asyncio
    async def test_space_and_agent_require_ownership_or_membership(self, ws_state, monkeypatch):
        ws, emit, enter_room, _ = ws_state
        auth = MagicMock()
        auth.validate_api_key = AsyncMock(
            return_value={
                "user_id": "alice",
                "api_key_id": "key-1",
                "tier": "free",
                "scopes": ["memories:read"],
            }
        )
        ws.configure_websocket_auth(auth, user_auth_enabled=True)
        await ws.connect("sid-a", {}, {"api_key": "good", "user_id": "alice"})
        space = SimpleNamespace(
            owner_agent_id="agent-owned", collaborator_agent_ids=[], is_active=True
        )
        monkeypatch.setattr(ws, "_lookup_space", lambda sid: space)
        monkeypatch.setattr(
            ws,
            "_lookup_agent_owner",
            lambda aid: "alice" if aid == "agent-owned" else "bob",
        )
        await ws.subscribe_space("sid-a", {"space_id": "space-1"})
        enter_room.assert_awaited_with("sid-a", "space:space-1")

        foreign_space = SimpleNamespace(
            owner_agent_id="agent-bob", collaborator_agent_ids=[], is_active=True
        )
        monkeypatch.setattr(ws, "_lookup_space", lambda sid: foreign_space)
        await ws.subscribe_space("sid-a", {"space_id": "space-2"})
        assert not any(
            call.args == ("sid-a", "space:space-2") for call in enter_room.await_args_list
        )

        await ws.subscribe_agent("sid-a", {"agent_id": "agent-owned"})
        enter_room.assert_awaited_with("sid-a", "agent:agent-owned")
        await ws.subscribe_agent("sid-a", {"agent_id": "agent-bob"})
        assert not any(
            call.args == ("sid-a", "agent:agent-bob") for call in enter_room.await_args_list
        )
        errors = [call for call in emit.await_args_list if call.args[0] == "error"]
        assert len(errors) >= 2

    @pytest.mark.asyncio
    async def test_revoked_key_disconnects_active_socket_and_blocks_events(self, ws_state):
        ws, emit, _, disconnect = ws_state
        auth = MagicMock()
        auth.validate_api_key = AsyncMock(
            return_value={
                "user_id": "alice",
                "api_key_id": "key-1",
                "tier": "free",
                "scopes": ["memories:read"],
            }
        )
        ws.configure_websocket_auth(auth, user_auth_enabled=True)
        await ws.connect("sid-1", {}, {"api_key": "good", "user_id": "alice"})
        removed = await ws.disconnect_api_key_connections("key-1")
        assert removed == 1
        disconnect.assert_awaited_with("sid-1")
        assert "sid-1" not in ws.connected_clients

        await ws.connect("sid-2", {}, {"api_key": "good", "user_id": "alice"})
        # Existing connection is invalidated on the next event once the key is revoked.
        auth.validate_api_key = AsyncMock(return_value=None)
        await ws.subscribe_user("sid-2", {"user_id": "alice"})
        disconnect.assert_awaited_with("sid-2")
        assert "sid-2" not in ws.connected_clients


class TestDockerAndRepoHygiene:
    def test_compose_secure_defaults(self):
        text = Path("docker-compose.yml").read_text()
        assert "${USER_AUTH_ENABLED:-true}" in text
        assert "${ALLOW_CLOUD:-false}" in text
        assert "qdrant/qdrant:v1.20.4" in text
        assert "QDRANT__SERVICE__API_KEY: ${QDRANT_API_KEY:?set QDRANT_API_KEY}" in text
        assert "${POSTGRES_PASSWORD:?set POSTGRES_PASSWORD}" in text
        assert "hippocampai_secret" not in text
        assert "requirepass ${REDIS_PASSWORD:?set REDIS_PASSWORD}" in text
        assert "127.0.0.1:${API_PORT:-8000}:8000" in text
        assert "127.0.0.1:${FRONTEND_PORT:-81}:8080" in text
        # Internal databases must not publish host ports in main compose.
        assert '"${POSTGRES_PORT:-5432}:5432"' not in text
        assert '"${QDRANT_PORT:-6333}:6333"' not in text
        assert '"${REDIS_PORT:-6379}:6379"' not in text
        assert "${GRAFANA_ADMIN_PASSWORD:?set GRAFANA_ADMIN_PASSWORD}" in text
        core = Path("compose.core.yml").read_text()
        assert "${CORE_REDIS_PASSWORD:?set CORE_REDIS_PASSWORD}" in core
        assert "requirepass" in core
        core_workflow = Path(".github/workflows/core-compose.yml").read_text()
        assert "CORE_REDIS_PASSWORD" in core_workflow
        env_example = Path(".env.example").read_text()
        assert "USER_AUTH_ENABLED=true" in env_example
        assert "hippocampai_secret" not in env_example
        assert "changeme_in_production" not in env_example
        assert "QDRANT_API_KEY=" in env_example
        assert "POSTGRES_PASSWORD=" in env_example
        assert "REDIS_PASSWORD=" in env_example

    def test_dependency_security_baseline_and_allowlists(self):
        pyproject = Path("pyproject.toml").read_text()
        ci = Path(".github/workflows/ci.yml").read_text()
        assert 'requires-python = ">=3.11"' in pyproject
        assert '"sentence-transformers>=5.6,<6.0"' in pyproject
        assert '"transformers>=5.25,<6.0"' in pyproject
        assert '"3.10"' not in ci
        lock = Path("uv.lock").read_text()
        assert 'name = "sentence-transformers"\nversion = "5.7.0"' in lock
        assert 'name = "transformers"\nversion = "5.27.1"' in lock
        assert 'name = "pillow"' not in lock
        trivy_ignore = Path(".trivyignore").read_text()
        pip_ignore = Path(".pip-audit-ignore").read_text()
        assert "CVE-2026-68770" not in trivy_ignore
        assert "CVE-2026-112393" not in trivy_ignore
        assert "CVE-2026-145808" not in pip_ignore
        assert "PYSEC-2026-4164" not in pip_ignore
        mypy_ini = Path("mypy.ini").read_text()
        assert "warn_return_any = False" in mypy_ini
        assert "disallow_untyped_defs = False" in mypy_ini

    def test_frontend_production_dockerfile_and_nginx_proxy(self):
        dockerfile = Path("frontend/Dockerfile").read_text()
        nginx = Path("frontend/nginx.conf").read_text()
        assert "FROM node:22-alpine AS build" in dockerfile
        assert "FROM nginx:1.27-alpine AS runtime" in dockerfile
        assert "USER app" in dockerfile
        assert 'CMD ["nginx", "-g", "daemon off;"]' in dockerfile
        assert "npm run dev" not in dockerfile
        assert "location /v1/" in nginx
        assert "location /auth/" in nginx
        assert "location /socket.io/" in nginx
        assert "proxy_pass http://hippocampai:8000;" in nginx
        route_auth = Path("src/hippocampai/api/middleware.py").read_text()
        assert '"/auth/validate"' in route_auth
        assert '"/auth/signup"' in route_auth
        assert "PUBLIC_PATH_PREFIXES" not in route_auth

    def test_duckdb_artifacts_removed_and_ignored(self):
        assert not Path("data/users.duckdb").exists()
        assert not Path("data/users.duckdb.wal").exists()
        ignore = Path(".gitignore").read_text()
        assert "*.duckdb" in ignore and "*.duckdb.wal" in ignore

    def test_security_workflow_has_blocking_gates(self):
        security = Path(".github/workflows/security.yml").read_text()
        ci = Path(".github/workflows/ci.yml").read_text()
        assert "continue-on-error: true" not in security
        assert "zizmor --offline .github/workflows" in security
        assert "exit-code: '1'" in security
        assert "continue-on-error: true" not in ci.split("Mypy", 1)[1]
        assert Path(".trivyignore").exists()
        assert Path(".pip-audit-ignore").exists()
        # Optional report-only Sonar workflow is retained after workflow restoration.
        sonar = Path(".github/workflows/sonar_scan.yml")
        assert sonar.exists()
        assert "qualitygate.wait=false" in sonar.read_text()
        assert (
            "persist-credentials: false"
            in Path(".github/workflows/memory-comparison.yml").read_text()
        )
