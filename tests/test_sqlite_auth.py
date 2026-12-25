"""Unit/functional tests for SQLite auth, audit and tenant metadata backend."""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
import pytest_asyncio

from hippocampai.api import admin_routes, usage_routes
from hippocampai.audit import AuditAction, AuditLogger, AuditQuery, RetentionManager
from hippocampai.auth.auth_service import AuthService
from hippocampai.auth.db import (
    _bind_sqlite_query,
    _pg_to_sqlite_sql,
    _row_to_dict,
    _sqlite_adapt,
    create_db_pool,
)
from hippocampai.auth.models import APIKeyCreate, UserCreate, UserLogin, UserTier, UserUpdate
from hippocampai.config import Config

pytestmark = pytest.mark.unit


class TestSQLTranslation:
    def test_positional_params_and_casts(self):
        sql = "INSERT INTO api_keys (user_id, scopes) VALUES ($1, $2::jsonb) RETURNING *"
        translated = _pg_to_sqlite_sql(sql)
        assert translated.count("?") == 2
        assert "::jsonb" not in translated
        assert "$" not in translated

    def test_now_and_intervals(self):
        sql = (
            "INSERT INTO sessions (expires_at) "
            "VALUES (NOW() + INTERVAL '7 days'); "
            "UPDATE users SET last_login_at = NOW() - INTERVAL '1 hour'"
        )
        translated = _pg_to_sqlite_sql(sql)
        assert "NOW()" not in translated
        assert "INTERVAL" not in translated
        assert "'+7 days'" in translated
        assert "'-1 hours'" in translated
        assert translated.count("strftime") == 2

    def test_ilike_and_current_date(self):
        translated = _pg_to_sqlite_sql(
            "SELECT * FROM audit_logs WHERE description ILIKE $1 AND DATE(created_at) = CURRENT_DATE"
        )
        assert "ILIKE" not in translated
        assert "LIKE ?" in translated
        assert "date('now')" in translated

    def test_bind_reorders_and_reuses_parameters(self):
        sql, params = _bind_sqlite_query(
            "UPDATE users SET last_login_at = NOW(), last_login_ip = $2 WHERE id = $1",
            ("user-id", "127.0.0.1"),
        )
        assert "NOW()" not in sql
        assert params == ("127.0.0.1", "user-id")

        sql, params = _bind_sqlite_query("SELECT $2, $1, $2", ("a", "b"))
        assert sql == "SELECT ?, ?, ?"
        assert params == ("b", "a", "b")

        with pytest.raises(ValueError, match="out of range"):
            _bind_sqlite_query("SELECT $2", ("only-one",))
        with pytest.raises(ValueError, match="no \\$N"):
            _bind_sqlite_query("SELECT 1", ("unused",))


class TestSQLiteHelpers:
    def test_adapt_types(self):
        assert _sqlite_adapt(True) == 1
        assert _sqlite_adapt(False) == 0
        uid = uuid4()
        assert _sqlite_adapt(uid) == str(uid)
        assert _sqlite_adapt({"a": 1}) == '{"a": 1}'
        assert _sqlite_adapt(["x"]) == '["x"]'
        dt = datetime(2026, 1, 2, 3, 4, 5, 123456, tzinfo=timezone.utc)
        assert _sqlite_adapt(dt) == "2026-01-02T03:04:05.123Z"

    def test_row_to_dict_converts_bool_json_and_date(self):
        columns = ["is_active", "scopes", "metadata", "success", "date", "plain"]
        row = (
            1,
            '["memories:read"]',
            '{"source": "test"}',
            0,
            "2026-12-25",
            '{"not-json": true}',
        )
        record = _row_to_dict(
            [(name,) for name in columns],
            row,
        )
        assert record["is_active"] is True
        assert record["scopes"] == ["memories:read"]
        assert record["metadata"] == {"source": "test"}
        assert record["success"] is False
        assert record["date"].isoformat() == "2026-12-25"
        # Only explicitly parsed JSON columns are decoded; arbitrary text stays intact.
        assert record["plain"] == '{"not-json": true}'


@pytest_asyncio.fixture
async def sqlite_pool(tmp_path):
    pool = await create_db_pool(db_type="sqlite", sqlite_path=str(tmp_path / "auth.db"))
    yield pool
    await pool.close()


@pytest_asyncio.fixture
async def auth_service(sqlite_pool):
    return AuthService(sqlite_pool)


class TestSQLitePool:
    @pytest.mark.asyncio
    async def test_schema_tables_and_views(self, sqlite_pool):
        async with sqlite_pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT name, type FROM sqlite_master "
                "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'"
            )
            objects = {row["name"]: row["type"] for row in rows}
        for table in (
            "users",
            "api_keys",
            "api_key_usage",
            "organizations",
            "rate_limit_buckets",
            "sessions",
            "audit_log",
            "audit_logs",
            "audit_retention_policies",
        ):
            assert objects[table] == "table"
        assert objects["user_statistics"] == "view"
        assert objects["api_key_statistics"] == "view"

    @pytest.mark.asyncio
    async def test_insert_returning_update_delete_and_transaction(self, sqlite_pool):
        async with sqlite_pool.acquire() as conn:
            created = await conn.fetchrow(
                """
                INSERT INTO users (id, email, hashed_password, full_name, tier, is_admin)
                VALUES ($1, $2, $3, $4, $5, $6)
                RETURNING *
                """,
                uuid4(),
                "tx@test.com",
                "hash",
                "Original",
                "free",
                False,
            )
            assert created is not None
            assert created["tier"] == "free"
            assert created["is_admin"] is False

            updated = await conn.fetchrow(
                "UPDATE users SET full_name = $1 WHERE id = $2 RETURNING *",
                "Updated",
                created["id"],
            )
            assert updated["full_name"] == "Updated"

            tag = await conn.execute("DELETE FROM users WHERE id = $1", created["id"])
            assert tag == "DELETE 1"
            assert await conn.fetchrow("SELECT * FROM users WHERE id = $1", created["id"]) is None

        async with sqlite_pool.acquire() as conn:
            try:
                async with conn.transaction():
                    await conn.fetchrow(
                        """
                        INSERT INTO users (id, email, hashed_password, tier, is_admin)
                        VALUES ($1, $2, $3, $4, $5) RETURNING *
                        """,
                        uuid4(),
                        "rollback@test.com",
                        "hash",
                        "free",
                        False,
                    )
                    raise RuntimeError("force rollback")
            except RuntimeError:
                pass
            assert (
                await conn.fetchrow("SELECT * FROM users WHERE email = $1", "rollback@test.com")
                is None
            )

        # Reordered $N parameters work through the admin-login style update.
        async with sqlite_pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO users (id, email, hashed_password, tier, is_admin) "
                "VALUES ($1, $2, $3, $4, $5)",
                uuid4(),
                "reorder@test.com",
                "hash",
                "free",
                False,
            )
            user = await conn.fetchrow("SELECT * FROM users WHERE email = $1", "reorder@test.com")
            await conn.execute(
                """
                UPDATE users
                SET last_login_at = NOW(), last_login_ip = $2
                WHERE id = $1
                """,
                user["id"],
                "127.0.0.1",
            )
            after = await conn.fetchrow("SELECT * FROM users WHERE id = $1", user["id"])
            assert after["last_login_at"] is not None
            assert after["last_login_ip"] == "127.0.0.1"

    @pytest.mark.asyncio
    async def test_interval_and_date_queries(self, sqlite_pool):
        async with sqlite_pool.acquire() as conn:
            user = await conn.fetchrow(
                "INSERT INTO users (id, email, hashed_password, tier, is_admin) "
                "VALUES ($1, $2, $3, $4, $5) RETURNING *",
                uuid4(),
                "interval@test.com",
                "hash",
                "free",
                False,
            )
            await conn.execute(
                """
                INSERT INTO sessions (id, user_id, session_token, expires_at)
                VALUES ($1, $2, $3, NOW() + INTERVAL '7 days')
                """,
                uuid4(),
                user["id"],
                "session-token",
            )
            session = await conn.fetchrow(
                "SELECT * FROM sessions WHERE session_token = $1", "session-token"
            )
            expires_at = datetime.fromisoformat(session["expires_at"].replace("Z", "+00:00"))
            assert expires_at > datetime.now(timezone.utc) + timedelta(days=6)
            assert expires_at < datetime.now(timezone.utc) + timedelta(days=8)

            date_row = await conn.fetchrow(
                "SELECT DATE(created_at) as date, COUNT(*) as count "
                "FROM sessions GROUP BY DATE(created_at)"
            )
            assert isinstance(date_row["date"], date)
            assert date_row["count"] == 1

    @pytest.mark.asyncio
    async def test_serialized_concurrent_access(self, sqlite_pool):
        async def insert(i: int) -> None:
            async with sqlite_pool.acquire() as conn:
                await conn.execute(
                    "INSERT INTO users (id, email, hashed_password, tier, is_admin) "
                    "VALUES ($1, $2, $3, $4, $5)",
                    uuid4(),
                    f"concurrent{i}@test.com",
                    "hash",
                    "free",
                    False,
                )
                await asyncio.sleep(0)

        await asyncio.gather(*(insert(i) for i in range(10)))
        async with sqlite_pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT COUNT(*) as count FROM users WHERE email LIKE 'concurrent%'"
            )
            assert row["count"] == 10


class TestAuthServiceSQLite:
    @pytest.mark.asyncio
    async def test_user_lifecycle_and_login(self, auth_service):
        created = await auth_service.create_user(
            UserCreate(email="alice@example.com", password="password123", full_name="Alice")
        )
        assert created.email == "alice@example.com"
        assert created.tier == UserTier.FREE
        assert created.is_active is True

        with pytest.raises(ValueError, match="already exists"):
            await auth_service.create_user(
                UserCreate(email="alice@example.com", password="password123")
            )

        assert (
            await auth_service.authenticate_user(
                UserLogin(email="alice@example.com", password="wrong-password")
            )
            is None
        )
        logged_in = await auth_service.authenticate_user(
            UserLogin(email="alice@example.com", password="password123")
        )
        assert logged_in is not None
        assert logged_in.id == created.id

        updated = await auth_service.update_user(
            created.id, UserUpdate(full_name="Alice Updated", tier=UserTier.PRO)
        )
        assert updated is not None
        assert updated.full_name == "Alice Updated"
        assert updated.tier == UserTier.PRO

        users = await auth_service.list_users()
        assert [user.id for user in users] == [created.id]
        assert await auth_service.get_user_by_email("alice@example.com") is not None
        assert await auth_service.get_user(UUID(str(uuid4()))) is None

        assert await auth_service.delete_user(created.id) is True
        assert await auth_service.delete_user(created.id) is False
        assert await auth_service.get_user(created.id) is None

    @pytest.mark.asyncio
    async def test_api_key_lifecycle_usage_and_views(self, auth_service, sqlite_pool):
        user = await auth_service.create_user(
            UserCreate(email="keys@example.com", password="password123")
        )
        response = await auth_service.create_api_key(
            user.id,
            APIKeyCreate(name="My Key", scopes=["memories:read", "memories:write"]),
        )
        assert response.secret_key.startswith("hc_live_")
        assert response.api_key.user_id == user.id
        assert response.api_key.scopes == ["memories:read", "memories:write"]

        validated = await auth_service.validate_api_key(response.secret_key)
        assert validated is not None
        assert validated["user_id"] == str(user.id)
        assert validated["scopes"] == ["memories:read", "memories:write"]
        assert await auth_service.validate_api_key("hc_live_invalid") is None

        keys = await auth_service.list_user_api_keys(user.id)
        assert len(keys) == 1
        assert await auth_service.get_api_key(response.api_key.id) is not None

        await auth_service.log_api_usage(
            response.api_key.id,
            "/v1/memories",
            "POST",
            status_code=201,
            tokens_used=42,
            response_time_ms=12.5,
        )

        async with sqlite_pool.acquire() as conn:
            user_stats = await conn.fetch("SELECT * FROM user_statistics")
            key_stats = await conn.fetch("SELECT * FROM api_key_statistics")
        assert user_stats[0]["total_requests"] == 1
        assert user_stats[0]["total_tokens_used"] == 42
        assert key_stats[0]["total_requests"] == 1
        assert key_stats[0]["avg_response_time"] == 12.5

        rotated = await auth_service.rotate_api_key(response.api_key.id)
        assert rotated is not None
        assert rotated.api_key.id == response.api_key.id
        assert rotated.secret_key != response.secret_key
        assert await auth_service.validate_api_key(response.secret_key) is None
        assert await auth_service.validate_api_key(rotated.secret_key) is not None

        assert await auth_service.revoke_api_key(response.api_key.id) is True
        key = await auth_service.get_api_key(response.api_key.id)
        assert key is not None and key.is_active is False

        assert await auth_service.delete_api_key(response.api_key.id) is True
        assert await auth_service.get_api_key(response.api_key.id) is None


class TestAuditSQLite:
    @pytest.mark.asyncio
    async def test_audit_log_persists_queries_and_retention(self, sqlite_pool):
        logger = AuditLogger(db_pool=sqlite_pool)
        user_id = uuid4()
        async with sqlite_pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO users (id, email, hashed_password, tier, is_admin) "
                "VALUES ($1, $2, $3, $4, $5)",
                user_id,
                "audit@example.com",
                "hash",
                "free",
                False,
            )
        event = await logger.log(
            AuditAction.USER_CREATE,
            "Created a user account",
            user_id=user_id,
            user_email="audit@example.com",
            metadata={"source": "test"},
            old_value={"state": "none"},
            new_value={"state": "active"},
        )
        found = await logger.query(AuditQuery(search_text="created"))
        assert found.total_count == 1
        assert found.events[0].id == event.id
        assert found.events[0].metadata == {"source": "test"}
        assert found.events[0].old_value == {"state": "none"}

        # New logger instance reads the persisted row, not in-memory state.
        reopened = AuditLogger(db_pool=sqlite_pool)
        reloaded = await reopened.query(AuditQuery(action=AuditAction.USER_CREATE))
        assert reloaded.total_count == 1

        old_timestamp = datetime.now(timezone.utc) - timedelta(days=60)
        async with sqlite_pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO audit_logs (
                    id, timestamp, action, severity, description, metadata, success
                ) VALUES ($1, $2, $3, $4, $5, $6, $7)
                """,
                uuid4(),
                old_timestamp,
                "login",
                "debug",
                "Old debug event",
                json.dumps({}),
                True,
            )
        manager = RetentionManager(db_pool=sqlite_pool)
        cleanup = await manager.cleanup(dry_run=True)
        assert cleanup["deleted_count"] >= 1
        assert cleanup["by_severity"]["debug"] == 1


class TestAPIRoutesWithSQLite:
    def _request(self, pool, auth_service) -> SimpleNamespace:
        return SimpleNamespace(
            client=SimpleNamespace(host="127.0.0.1"),
            headers={"user-agent": "pytest"},
            app=SimpleNamespace(
                state=SimpleNamespace(db_pool=pool, auth_service=auth_service, memory_client=None)
            ),
        )

    @pytest.mark.asyncio
    async def test_admin_login_creates_session_and_statistics_routes(self, sqlite_pool):
        auth_service = AuthService(sqlite_pool)
        admin = await auth_service.create_user(
            UserCreate(
                email="admin@example.com",
                password="adminpassword123",
                full_name="Admin",
                is_admin=True,
            )
        )
        key = await auth_service.create_api_key(admin.id, APIKeyCreate(name="Admin Key"))
        request = self._request(sqlite_pool, auth_service)

        login = await admin_routes.admin_login(
            UserLogin(email="admin@example.com", password="adminpassword123"),
            request,
            auth_service,
        )
        assert login["user"].id == admin.id
        assert login["session_token"]

        async with sqlite_pool.acquire() as conn:
            session = await conn.fetchrow(
                "SELECT * FROM sessions WHERE session_token = $1", login["session_token"]
            )
            user_row = await conn.fetchrow("SELECT * FROM users WHERE id = $1", admin.id)
        assert session is not None
        assert user_row["last_login_at"] is not None
        assert user_row["last_login_ip"] == "127.0.0.1"

        await auth_service.log_api_usage(
            key.api_key.id, "/v1/memories", "GET", 200, tokens_used=5, response_time_ms=2.0
        )
        user_stats = await admin_routes.get_user_statistics(request)
        key_stats = await admin_routes.get_api_key_statistics(request)
        assert user_stats[0].id == admin.id
        assert key_stats[0].total_requests == 1

        platform = await usage_routes.get_platform_usage(request)
        assert platform.total_users == 1
        assert platform.total_api_calls_today == 1

        key_usage = await usage_routes.get_api_key_usage(key.api_key.id, request, days=30)
        assert key_usage.total_calls == 1
        assert key_usage.calls_today == 1

        my_usage = await usage_routes.get_my_usage(request, user_id=admin.id)
        assert my_usage.email == "admin@example.com"
        assert my_usage.total_api_calls == 1


class TestConfigAndFactory:
    def test_defaults_and_env_overrides(self, monkeypatch):
        for var in (
            "DB_TYPE",
            "SQLITE_PATH",
            "CACHE_BACKEND",
            "JOBS_BACKEND",
            "JOBS_SQLITE_PATH",
            "JOBS_POLL_SECONDS",
        ):
            monkeypatch.delenv(var, raising=False)
        config = Config(_env_file=None)
        assert config.db_type == "sqlite"
        assert config.sqlite_path == "data/hippocampai_auth.db"
        assert config.cache_backend == "auto"
        assert config.jobs_backend == "sqlite"
        assert config.jobs_sqlite_path == "data/hippocampai_jobs.db"

        monkeypatch.setenv("DB_TYPE", "postgres")
        monkeypatch.setenv("SQLITE_PATH", "/tmp/custom.db")
        monkeypatch.setenv("CACHE_BACKEND", "local")
        monkeypatch.setenv("JOBS_BACKEND", "memory")
        updated = Config(_env_file=None)
        assert updated.db_type == "postgres"
        assert updated.sqlite_path == "/tmp/custom.db"
        assert updated.cache_backend == "local"
        assert updated.jobs_backend == "memory"

    @pytest.mark.asyncio
    async def test_factory_sqlite_and_invalid(self, tmp_path):
        db_path = tmp_path / "factory.db"
        pool = await create_db_pool(db_type="sqlite", sqlite_path=str(db_path))
        assert db_path.exists()
        await pool.close()
        with pytest.raises(ValueError, match="Unsupported DB_TYPE"):
            await create_db_pool(db_type="mysql")
