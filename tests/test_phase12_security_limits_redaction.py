"""Unit tests for Phase 12 request limits, login throttling and log redaction."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from hippocampai.api import admin_routes, auth_routes
from hippocampai.api.middleware import BodySizeLimitMiddleware
from hippocampai.audit import AuditAction, AuditLogger
from hippocampai.auth.models import UserLogin
from hippocampai.auth.rate_limiter import LoginAttemptLimiter
from hippocampai.config import Config
from hippocampai.deployment import validate_deployment_profile
from hippocampai.utils.redaction import REDACTED, redact_secrets, redact_value
from hippocampai.utils.structured_logging import CustomJsonFormatter

pytestmark = pytest.mark.unit


def _body_limited_app(limit: int) -> FastAPI:
    app = FastAPI()
    app.add_middleware(BodySizeLimitMiddleware, max_body_bytes=limit)

    @app.post("/echo")
    async def echo(request: Request) -> dict[str, int]:
        return {"size": len(await request.body())}

    return app


class TestRequestBodySizeLimit:
    def test_allows_small_body_and_rejects_declared_oversize(self):
        client = TestClient(_body_limited_app(16))
        ok = client.post("/echo", content=b"small")
        assert ok.status_code == 200
        assert ok.json() == {"size": 5}

        exact = client.post("/echo", content=b"x" * 16)
        assert exact.status_code == 200

        too_large = client.post("/echo", content=b"x" * 17)
        assert too_large.status_code == 413
        assert too_large.json()["error"] == "Payload Too Large"
        assert too_large.json()["max_bytes"] == 16

    def test_rejects_streamed_chunked_body_without_content_length(self):
        client = TestClient(_body_limited_app(16))

        def stream():
            yield b"x" * 8
            yield b"y" * 9

        response = client.post("/echo", content=stream())
        assert response.status_code == 413
        assert response.json()["error"] == "Payload Too Large"

    def test_middleware_is_registered_on_async_app_with_config(self):
        from hippocampai.api import async_app

        middleware_classes = [entry.cls for entry in async_app.app.user_middleware]
        assert BodySizeLimitMiddleware in middleware_classes
        assert _body_limited_app(1).user_middleware


class FakeRedisLogin:
    def __init__(self):
        self.values: dict[str, int] = {}
        self.ttls: dict[str, int] = {}

    async def get(self, key):
        return self.values.get(key)

    async def incr(self, key):
        self.values[key] = self.values.get(key, 0) + 1
        return self.values[key]

    async def expire(self, key, seconds):
        self.ttls[key] = seconds
        return True

    async def ttl(self, key):
        return self.ttls.get(key, -1)

    async def delete(self, key):
        self.values.pop(key, None)
        self.ttls.pop(key, None)


class TestLoginAttemptLimiter:
    @pytest.mark.asyncio
    async def test_local_threshold_reset_and_key_hashing(self):
        limiter = LoginAttemptLimiter(max_attempts=2, window_seconds=60)
        key = LoginAttemptLimiter.make_key(ip_address="127.0.0.1", identifier="A@B.com")
        key_again = LoginAttemptLimiter.make_key(ip_address="127.0.0.1", identifier="a@b.com")
        assert key == key_again
        assert "a@b.com" not in key

        assert await limiter.check(key) == (False, 0)
        await limiter.record_failure(key)
        assert await limiter.check(key) == (False, 0)
        await limiter.record_failure(key)
        blocked, retry_after = await limiter.check(key)
        assert blocked is True and 0 < retry_after <= 60
        await limiter.reset(key)
        assert await limiter.check(key) == (False, 0)

    @pytest.mark.asyncio
    async def test_redis_backend_uses_shared_counter(self):
        redis = FakeRedisLogin()
        limiter = LoginAttemptLimiter(max_attempts=2, window_seconds=90, redis=redis)
        key = "hashed-key"
        assert await limiter.check(key) == (False, 0)
        await limiter.record_failure(key)
        assert redis.ttls["login_attempt:hashed-key"] == 90
        await limiter.record_failure(key)
        blocked, retry_after = await limiter.check(key)
        assert blocked is True and retry_after == 90
        await limiter.reset(key)
        assert await limiter.check(key) == (False, 0)
        assert "login_attempt:hashed-key" not in redis.values


class _FakeAcquire:
    def __init__(self):
        self.conn = SimpleNamespace(execute=AsyncMock())

    async def __aenter__(self):
        return self.conn

    async def __aexit__(self, *args):
        return False


def _login_request(limiter: LoginAttemptLimiter, audit_logger=None):
    return SimpleNamespace(
        client=SimpleNamespace(host="127.0.0.1"),
        headers={"user-agent": "pytest"},
        app=SimpleNamespace(
            state=SimpleNamespace(
                login_limiter=limiter,
                audit_logger=audit_logger,
            )
        ),
    )


class TestAuthRouteThrottling:
    @pytest.mark.asyncio
    async def test_admin_login_throttles_failures_and_audits(self):
        limiter = LoginAttemptLimiter(max_attempts=2, window_seconds=60)
        audit = AuditLogger()
        request = _login_request(limiter, audit)
        auth = SimpleNamespace(authenticate_user=AsyncMock(return_value=None))
        credentials = UserLogin(email="admin@example.com", password="wrong-password")

        for _ in range(2):
            with pytest.raises(HTTPException) as exc:
                await admin_routes.admin_login(credentials, request, auth)
            assert exc.value.status_code == 401

        with pytest.raises(HTTPException) as throttled:
            await admin_routes.admin_login(credentials, request, auth)
        assert throttled.value.status_code == 429
        assert int(throttled.value.headers["Retry-After"]) > 0

        actions = [event.action for event in audit._events]
        assert actions.count(AuditAction.LOGIN_FAILED) == 2
        assert AuditAction.RATE_LIMIT_EXCEEDED in actions
        assert all("wrong-password" not in event.description for event in audit._events)

    @pytest.mark.asyncio
    async def test_successful_admin_login_resets_attempts_and_non_admin_counts(self):
        limiter = LoginAttemptLimiter(max_attempts=2, window_seconds=60)
        request = _login_request(limiter)
        key = LoginAttemptLimiter.make_key(ip_address="127.0.0.1", identifier="admin@example.com")
        admin = SimpleNamespace(id=uuid4(), is_admin=True, email="admin@example.com")
        auth = SimpleNamespace(
            authenticate_user=AsyncMock(return_value=admin),
            db_pool=SimpleNamespace(acquire=lambda: _FakeAcquire()),
        )
        non_admin = SimpleNamespace(id=uuid4(), is_admin=False, email="user@example.com")
        await limiter.record_failure(key)
        login = await admin_routes.admin_login(
            UserLogin(email="admin@example.com", password="correct"), request, auth
        )
        assert login["session_token"] and login["user"].id == admin.id
        assert await limiter.check(key) == (False, 0)

        auth.authenticate_user = AsyncMock(return_value=non_admin)
        with pytest.raises(HTTPException) as exc:
            await admin_routes.admin_login(
                UserLogin(email="user@example.com", password="correct"), request, auth
            )
        assert exc.value.status_code == 401

    @pytest.mark.asyncio
    async def test_validate_session_throttles_failed_lookups(self, monkeypatch):
        limiter = LoginAttemptLimiter(max_attempts=2, window_seconds=60)
        request = _login_request(limiter)
        monkeypatch.setattr(auth_routes, "_get_user_id_from_session", lambda uid: None)
        payload = auth_routes.ValidateSessionRequest(unique_id="missing-session")
        for _ in range(2):
            result = await auth_routes.validate_session(payload, request)
            assert result.valid is False
        with pytest.raises(HTTPException) as throttled:
            await auth_routes.validate_session(payload, request)
        assert throttled.value.status_code == 429
        assert int(throttled.value.headers["Retry-After"]) > 0

        # Successful validation resets prior failures for that key.
        limiter2 = LoginAttemptLimiter(max_attempts=2, window_seconds=60)
        request2 = _login_request(limiter2)
        invalid = await auth_routes.validate_session(payload, request2)
        assert invalid.valid is False
        monkeypatch.setattr(auth_routes, "_get_user_id_from_session", lambda uid: "user_1")
        valid = await auth_routes.validate_session(payload, request2)
        assert valid.valid is True and valid.user_id == "user_1"
        key = LoginAttemptLimiter.make_key(ip_address="127.0.0.1", identifier="missing-session")
        assert await limiter2.check(key) == (False, 0)


class TestLogRedaction:
    def test_string_and_provider_token_redaction(self):
        fake_bearer = "abc" + ".def." + "ghi"
        fake_key = "sk-" + "secret1234567890"
        fake_key2 = "sk-" + "abcdef1234567890"
        fake_key3 = "sk-" + "live-abcdef1234567890"
        text = (
            f"Authorization: Bearer {fake_bearer} api_key={fake_key} "
            f'{{"password": "hunter2"}} {fake_key2} {fake_key3} keep-normal text'
        )
        redacted = redact_secrets(text)
        for secret in (fake_bearer, fake_key, "hunter2", fake_key2, fake_key3):
            assert secret not in redacted
        assert REDACTED in redacted
        assert "keep-normal text" in redacted

    def test_recursive_mapping_redaction_preserves_non_sensitive_fields(self):
        data = {
            "email": "alice@example.com",
            "password": "pw",
            "api_key": "key",
            "tokens_used": 12,
            "nested": {"session_token": "tok", "safe": "Bearer leaked-token"},
            "items": [{"secret": "s"}, "Bearer another-token"],
        }
        safe = redact_value(data)
        assert safe["email"] == "alice@example.com"
        assert safe["password"] == REDACTED
        assert safe["api_key"] == REDACTED
        assert safe["tokens_used"] == 12
        assert safe["nested"]["session_token"] == REDACTED
        assert "leaked-token" not in safe["nested"]["safe"]
        assert safe["items"][0]["secret"] == REDACTED
        assert "another-token" not in safe["items"][1]
        assert data["password"] == "pw"  # caller mapping not mutated

    @pytest.mark.asyncio
    async def test_audit_logger_redacts_description_metadata_and_errors(self):
        audit = AuditLogger()
        event = await audit.log(
            action=AuditAction.SYSTEM_ERROR,
            description="failed with Bearer abc.def and api_key=secret-key",
            metadata={
                "password": "hunter2",
                "safe": "visible",
                "nested": {"authorization": "Bearer nested-token"},
            },
            old_value={"session_token": "old-token"},
            new_value={"text": "password=changed"},
            error_message="Authorization: Bearer error-token",
            success=False,
        )
        assert "abc.def" not in event.description
        assert "secret-key" not in event.description
        assert event.metadata["password"] == REDACTED
        assert event.metadata["safe"] == "visible"
        assert event.metadata["nested"]["authorization"] == REDACTED
        assert event.old_value["session_token"] == REDACTED
        assert "changed" not in event.new_value["text"]
        assert "error-token" not in event.error_message

    @pytest.mark.asyncio
    async def test_audit_logger_never_writes_freeform_description_to_standard_logs(self, caplog):
        audit = AuditLogger()
        secret_marker = "plain-" + "secret-marker-value"
        with caplog.at_level(logging.INFO, logger="hippocampai.audit.logger"):
            event = await audit.log(
                action=AuditAction.LOGIN_FAILED,
                description=f"login failed for {secret_marker}",
                metadata={"password": secret_marker},
                success=False,
            )
        assert secret_marker not in caplog.text
        assert event.id  # event is still persisted in the audit store
        assert secret_marker not in event.metadata["password"]
        assert "AUDIT: login_failed" in caplog.text

    def test_structured_json_formatter_redacts_messages_and_extras(self):
        record = logging.LogRecord(
            name="test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="call failed with Bearer header-token",
            args=(),
            exc_info=None,
        )
        record.api_key = "secret-api-key"
        record.safe = "ok"
        formatter = CustomJsonFormatter("%(message)s %(api_key)s %(safe)s")
        payload = json.loads(formatter.format(record))
        assert "header-token" not in payload["message"]
        assert payload["api_key"] == REDACTED
        assert payload["safe"] == "ok"


class TestSecurityConfigAndProfile:
    def test_security_config_env_overrides(self, monkeypatch):
        monkeypatch.setenv("MAX_REQUEST_BODY_BYTES", "2048")
        monkeypatch.setenv("AUTH_LOGIN_MAX_ATTEMPTS", "3")
        monkeypatch.setenv("AUTH_LOGIN_WINDOW_SECONDS", "120")
        config = Config(_env_file=None)
        assert config.max_request_body_bytes == 2048
        assert config.auth_login_max_attempts == 3
        assert config.auth_login_window_seconds == 120

    def test_distributed_profile_rejects_default_postgres_password(self):
        config = SimpleNamespace(
            deployment_profile="distributed",
            db_type="postgres",
            cache_backend="redis",
            jobs_backend="sqlite",
            postgres_password="hippocampai_secret",
            sqlite_path="data/auth.db",
            jobs_sqlite_path="data/jobs.db",
        )
        report = validate_deployment_profile(config)
        assert report.valid is False
        assert any("default PostgreSQL password" in error for error in report.errors)
