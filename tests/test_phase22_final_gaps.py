"""Phase 22 final gap closure tests: fallback telemetry, legacy lifespan, key expiry."""

from __future__ import annotations

import importlib
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from pydantic import ValidationError

import hippocampai.config as config_module
import hippocampai.telemetry as telemetry_module
from hippocampai.adapters.fallback import FallbackLLM
from hippocampai.adapters.llm_base import BaseLLM
from hippocampai.auth.auth_service import AuthService
from hippocampai.auth.db import create_db_pool
from hippocampai.auth.models import APIKeyCreate, UserCreate
from hippocampai.telemetry import (
    get_telemetry,
    llm_attempt,
    llm_invocation,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def fresh_telemetry() -> Iterator[Any]:
    telemetry_module._global_telemetry = None
    instance = get_telemetry()
    yield instance
    telemetry_module._global_telemetry = None


class TracedStubLLM(BaseLLM):
    """Minimal provider adapter that records logical invocation/upstream attempts."""

    def __init__(
        self,
        provider: str,
        *,
        result: str = "",
        fail: bool = False,
        stream_chunks: list[str] | None = None,
        fail_stream: bool = False,
        input_tokens: int = 4,
        output_tokens: int = 2,
    ) -> None:
        self.provider = provider
        self.model = f"{provider}-model"
        self.result = result
        self.fail = fail
        self.stream_chunks = stream_chunks or []
        self.fail_stream = fail_stream
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens

    def _record_attempt(self, attempt: Any) -> None:
        attempt.selected_model = self.model
        attempt.input_tokens = self.input_tokens
        attempt.output_tokens = self.output_tokens

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        with llm_invocation(
            provider=self.provider, requested_model=self.model, operation="generate"
        ):
            with llm_attempt(provider=self.provider, requested_model=self.model) as attempt:
                if self.fail:
                    raise ConnectionError(f"{self.provider} down")
                self._record_attempt(attempt)
                return self.result

    def chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        with llm_invocation(provider=self.provider, requested_model=self.model, operation="chat"):
            with llm_attempt(provider=self.provider, requested_model=self.model) as attempt:
                if self.fail:
                    raise ConnectionError(f"{self.provider} down")
                self._record_attempt(attempt)
                return self.result

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> Iterator[str]:
        with llm_invocation(
            provider=self.provider,
            requested_model=self.model,
            operation="chat",
            streaming=True,
        ):
            with llm_attempt(provider=self.provider, requested_model=self.model) as attempt:
                if self.fail_stream:
                    raise ConnectionError(f"{self.provider} stream down")
                self._record_attempt(attempt)
                yield from self.stream_chunks


class TestFallbackTelemetryStitching:
    def test_primary_error_and_fallback_success_share_one_invocation(self, fresh_telemetry):
        primary = TracedStubLLM("openai", fail=True, input_tokens=9, output_tokens=0)
        fallback = TracedStubLLM(
            "anthropic", result="fallback answer", input_tokens=12, output_tokens=6
        )
        llm = FallbackLLM(
            primary,
            fallback,
            primary_name="openai",
            fallback_name="anthropic",
            primary_model="gpt-primary",
            fallback_model="claude-fallback",
        )

        assert llm.chat([{"role": "user", "content": "hi"}]) == "fallback answer"
        assert llm.last_provider_used == "fallback"
        invocations = list(fresh_telemetry.llm_invocations.values())
        assert len(invocations) == 1
        invocation = invocations[0]
        assert invocation.provider == "openai"
        assert invocation.requested_model == "gpt-primary"
        assert invocation.total_attempts == 2
        assert invocation.total_retries == 0
        assert invocation.total_fallbacks == 1
        assert [attempt.provider for attempt in invocation.attempts] == ["openai", "anthropic"]
        assert invocation.attempts[0].status == "error"
        assert invocation.attempts[0].error_type == "connection_error"
        assert invocation.attempts[1].status == "success"
        assert invocation.attempts[1].fallback_reason == "primary_error"
        assert invocation.selected_provider == "anthropic"
        assert invocation.input_tokens == 12
        assert invocation.output_tokens == 6
        assert invocation.status == "success"

    def test_primary_empty_and_fallback_success_labels_primary_empty(self, fresh_telemetry):
        primary = TracedStubLLM("openai", result="")
        fallback = TracedStubLLM("groq", result="ok")
        llm = FallbackLLM(primary, fallback, primary_name="openai", fallback_name="groq")

        assert llm.generate("prompt") == "ok"
        invocation = list(fresh_telemetry.llm_invocations.values())[0]
        assert invocation.operation == "generate"
        assert invocation.total_attempts == 2
        assert invocation.attempts[0].status == "success"
        assert invocation.attempts[1].fallback_reason == "primary_empty"
        assert invocation.attempts[1].is_final is True

    def test_both_provider_failures_finalize_one_error_invocation(self, fresh_telemetry):
        llm = FallbackLLM(
            TracedStubLLM("openai", fail=True),
            TracedStubLLM("anthropic", fail=True),
            primary_name="openai",
            fallback_name="anthropic",
        )

        assert llm.chat([{"role": "user", "content": "hi"}]) == ""
        assert llm.last_provider_used == "none"
        invocations = list(fresh_telemetry.llm_invocations.values())
        assert len(invocations) == 1
        invocation = invocations[0]
        assert invocation.status == "error"
        assert invocation.error_type == "all_providers_failed"
        assert invocation.total_attempts == 2
        assert [attempt.status for attempt in invocation.attempts] == ["error", "error"]
        assert invocation.attempts[1].fallback_reason == "primary_error"

    def test_streaming_fallback_reroutes_to_shared_streaming_invocation(self, fresh_telemetry):
        primary = TracedStubLLM("openai", stream_chunks=[])
        fallback = TracedStubLLM("anthropic", stream_chunks=["fall", "back"])
        llm = FallbackLLM(primary, fallback, primary_name="openai", fallback_name="anthropic")

        assert list(llm.stream_chat([{"role": "user", "content": "hi"}])) == ["fall", "back"]
        assert llm.last_provider_used == "fallback"
        invocation = list(fresh_telemetry.llm_invocations.values())[0]
        assert invocation.streaming is True
        assert invocation.status == "success"
        assert invocation.total_attempts == 2
        assert invocation.attempts[1].fallback_reason == "primary_empty"
        assert invocation.selected_provider == "anthropic"


class TestLegacyLifespanBridge:
    def test_legacy_app_lifespan_bootstraps_sqlite_auth_and_profile(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DEPLOYMENT_PROFILE", "standalone")
        monkeypatch.setenv("DB_TYPE", "sqlite")
        monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "legacy_auth.db"))
        monkeypatch.setenv("CACHE_BACKEND", "local")
        monkeypatch.setenv("JOBS_BACKEND", "sqlite")
        monkeypatch.setenv("USER_AUTH_ENABLED", "false")
        monkeypatch.setenv("AUTH_ENABLED", "false")
        monkeypatch.setattr(config_module, "_config", None)

        legacy_app = importlib.import_module("hippocampai.api.app").app
        with TestClient(legacy_app) as client:
            assert legacy_app.state.deployment_profile == "standalone"
            assert legacy_app.state.auth_service is not None
            assert legacy_app.state.audit_logger is not None
            assert legacy_app.state.db_type == "sqlite"
            assert legacy_app.state.cache_backend == "local"
            assert legacy_app.state.cache_store is not None
            health = client.get("/admin/health")
            assert health.status_code == 200
        assert getattr(legacy_app.state, "db_pool", None) is None


@pytest_asyncio.fixture
async def sqlite_pool(tmp_path):
    pool = await create_db_pool(db_type="sqlite", sqlite_path=str(tmp_path / "auth.db"))
    yield pool
    await pool.close()


@pytest.mark.asyncio
async def test_api_key_expiry_and_rotation_renewal(sqlite_pool):
    auth_service = AuthService(sqlite_pool)
    user = await auth_service.create_user(
        UserCreate(email="expiry@example.com", password="password123")
    )
    key = await auth_service.create_api_key(
        user.id,
        APIKeyCreate(name="Expiring Key", expires_in_days=1),
    )
    assert key.api_key.expires_at is not None
    assert await auth_service.validate_api_key(key.secret_key) is not None

    async with sqlite_pool.acquire() as conn:
        await conn.execute(
            "UPDATE api_keys SET expires_at = $1 WHERE id = $2",
            datetime.now(timezone.utc) - timedelta(days=1),
            key.api_key.id,
        )
    assert await auth_service.validate_api_key(key.secret_key) is None

    rotated = await auth_service.rotate_api_key(key.api_key.id, expires_in_days=30)
    assert rotated is not None
    assert rotated.secret_key != key.secret_key
    assert rotated.api_key.expires_at is not None
    assert rotated.api_key.expires_at > datetime.now(timezone.utc)
    assert await auth_service.validate_api_key(key.secret_key) is None
    assert await auth_service.validate_api_key(rotated.secret_key) is not None

    with pytest.raises(ValueError, match="expires_in_days"):
        await auth_service.rotate_api_key(key.api_key.id, expires_in_days=0)
    with pytest.raises(ValidationError):
        APIKeyCreate(expires_in_days=0)
    with pytest.raises(ValidationError):
        APIKeyCreate(expires_in_days=9999)
