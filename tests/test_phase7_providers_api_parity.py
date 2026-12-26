"""Unit tests for Phase 7 provider presets, backend/async parity and API mounting."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from hippocampai.adapters import factory
from hippocampai.api import (
    async_app,
    bitemporal_routes,
    context_routes,
    dashboard_routes,
    procedural_routes,
    prospective_routes,
    trigger_routes,
)
from hippocampai.api.deps import get_memory_client
from hippocampai.async_client import AsyncMemoryClient
from hippocampai.backends.local import LocalBackend
from hippocampai.backends.remote import RemoteBackend
from hippocampai.config import Config
from hippocampai.context.models import ContextPack
from hippocampai.models.memory import Memory, MemoryType
from hippocampai.triggers.trigger_manager import (
    Trigger,
    TriggerAction,
    TriggerEvent,
    TriggerManager,
    validate_webhook_url,
)

pytestmark = pytest.mark.unit


def _clear_compatible_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for suffix in ("API_KEY", "BASE_URL"):
        for prefix in (
            "OPENAI_COMPATIBLE",
            "VLLM",
            "SGLANG",
            "OPENROUTER",
            "DEEPSEEK",
            "QWEN",
            "LMSTUDIO",
            "LITELM",
            "LITELLM",
        ):
            monkeypatch.delenv(f"{prefix}_{suffix}", raising=False)


class TestProviderPresets:
    def test_loopback_vllm_and_sglang_allow_missing_api_key(self, monkeypatch):
        _clear_compatible_env(monkeypatch)
        adapter = MagicMock()
        monkeypatch.setattr(factory, "OpenAILLM", adapter)
        monkeypatch.setenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
        for provider in ("vllm", "sglang"):
            config = Config()
            config.llm_provider = provider
            config.allow_cloud = True
            config.llm_model = "local-model"
            if provider == "sglang":
                monkeypatch.setenv("SGLANG_BASE_URL", "http://localhost:30000/v1")
            result = factory.create_llm(config)
            assert result is adapter.return_value
        assert adapter.call_args.kwargs["api_key"] == "local-no-key"

    def test_cloud_presets_use_default_base_urls_and_own_keys(self, monkeypatch):
        _clear_compatible_env(monkeypatch)
        adapter = MagicMock()
        monkeypatch.setattr(factory, "OpenAILLM", adapter)
        monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
        monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-key")

        config = Config()
        config.allow_cloud = True
        config.llm_model = "openrouter/model"
        config.llm_provider = "openrouter"
        factory.create_llm(config)
        adapter.assert_called_once_with(
            api_key="or-key",
            model="openrouter/model",
            base_url="https://openrouter.ai/api/v1",
        )

        adapter.reset_mock()
        config.llm_provider = "deepseek"
        config.llm_model = "deepseek-chat"
        factory.create_llm(config)
        adapter.assert_called_once_with(
            api_key="ds-key",
            model="deepseek-chat",
            base_url="https://api.deepseek.com/v1",
        )

    def test_qwen_requires_explicit_endpoint_and_remote_requires_key(self, monkeypatch):
        _clear_compatible_env(monkeypatch)
        monkeypatch.setattr(factory, "OpenAILLM", MagicMock())
        config = Config()
        config.allow_cloud = True
        config.llm_provider = "qwen"
        with pytest.raises(ValueError, match="OPENAI_COMPATIBLE_BASE_URL"):
            factory.create_llm(config)

        monkeypatch.setenv("QWEN_BASE_URL", "https://dashscope.example.invalid/v1")
        with pytest.raises(ValueError, match="API_KEY"):
            factory.create_llm(config)

        monkeypatch.setenv("QWEN_API_KEY", "qwen-key")
        assert factory.create_llm(config) is factory.OpenAILLM.return_value

    def test_alias_disabled_cloud_never_constructs_adapter_or_validates_url(self, monkeypatch):
        _clear_compatible_env(monkeypatch)
        adapter = MagicMock()
        monkeypatch.setattr(factory, "OpenAILLM", adapter)
        config = Config()
        config.allow_cloud = False
        config.llm_provider = "openrouter"
        assert factory.create_llm(config) is None
        adapter.assert_not_called()

    def test_invalid_compatible_url_rejected(self, monkeypatch):
        _clear_compatible_env(monkeypatch)
        monkeypatch.setattr(factory, "OpenAILLM", MagicMock())
        config = Config()
        config.allow_cloud = True
        config.llm_provider = "vllm"
        config.openai_compatible_base_url = "http://user:pass@localhost:8000/v1?x=1"
        with pytest.raises(ValueError, match="explicit HTTP"):
            factory.create_llm(config)


class TestBackendParity:
    def test_local_backend_get_memory_and_remember_metadata_expiry(self):
        backend = LocalBackend.__new__(LocalBackend)
        backend._client = MagicMock()
        memory = Memory(id="m1", text="likes tea", user_id="alice", type=MemoryType.PREFERENCE)
        backend._client.remember.return_value = memory
        backend._client.update_memory.return_value = memory
        expires = datetime.now(timezone.utc) + timedelta(days=2)

        result = backend.remember(
            "likes tea",
            "alice",
            metadata={"type": "preference", "source": "unit-test"},
            tags=["drink"],
            expires_at=expires,
        )
        assert result is memory
        backend._client.update_memory.assert_called_once_with(
            "m1", metadata={"source": "unit-test"}, expires_at=expires
        )
        backend._client.get_memory.return_value = memory
        assert backend.get_memory("m1") is memory

    @patch("hippocampai.backends.remote.httpx.Client")
    def test_remote_batch_delete_uses_batch_endpoint(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value.__enter__ = MagicMock(return_value=mock_client)
        mock_client_cls.return_value.__exit__ = MagicMock(return_value=False)
        response = MagicMock()
        response.json.return_value = {"success": True, "deleted_count": 2}
        response.raise_for_status = MagicMock()
        mock_client.request.return_value = response

        backend = RemoteBackend(api_url="http://testserver:8000")
        assert backend.batch_delete_memories(["m1", "m2"]) is True
        args, kwargs = mock_client.request.call_args
        assert args[0] == "DELETE"
        assert args[1].endswith("/v1/memories/batch")
        assert kwargs["json"] == {"memory_ids": ["m1", "m2"]}


class TestAsyncClientParity:
    def _fake_async_client(self):
        client = AsyncMemoryClient.__new__(AsyncMemoryClient)
        for name in (
            "get_memory",
            "forget_memory",
            "assemble_context",
            "rate_recall",
            "get_memory_history",
            "rollback_memory",
            "preview_consolidation",
            "consolidate_all_memories",
            "create_retention_policy",
            "list_retention_policies",
            "delete_retention_policy",
            "apply_retention_policies",
            "get_retention_statistics",
            "evaluate_belief",
            "get_belief_state",
            "revise_belief",
        ):
            setattr(client, name, MagicMock(return_value=f"{name}-result"))
        return client

    def test_new_async_wrappers_delegate_with_arguments(self):
        client = self._fake_async_client()

        assert (
            asyncio.run(client.get_memory_async("m1", raise_on_error=True)) == "get_memory-result"
        )
        client.get_memory.assert_called_once_with("m1", raise_on_error=True)

        assert (
            asyncio.run(client.forget_memory_async("m1", user_id="alice", raise_on_error=True))
            == "forget_memory-result"
        )
        client.forget_memory.assert_called_once_with("m1", user_id="alice", raise_on_error=True)

        assert (
            asyncio.run(client.assemble_context_async("q", "alice", token_budget=100, max_items=2))
            == "assemble_context-result"
        )
        client.assemble_context.assert_called_once_with(
            query="q", user_id="alice", session_id=None, token_budget=100, max_items=2
        )

        assert (
            asyncio.run(client.rate_recall_async("m1", "alice", "relevant", "q"))
            == "rate_recall-result"
        )
        client.rate_recall.assert_called_once_with(
            memory_id="m1", user_id="alice", feedback_type="relevant", query="q"
        )

        assert asyncio.run(client.preview_consolidation_async(0.5, "alice")) == (
            "preview_consolidation-result"
        )
        client.preview_consolidation.assert_called_once_with(
            similarity_threshold=0.5, user_id="alice"
        )
        assert (
            asyncio.run(client.consolidate_all_memories_async(0.5, dry_run=True, user_id="alice"))
            == "consolidate_all_memories-result"
        )

        assert asyncio.run(client.apply_retention_policies_async("alice", dry_run=True)) == (
            "apply_retention_policies-result"
        )
        client.apply_retention_policies.assert_called_once_with(user_id="alice", dry_run=True)
        assert asyncio.run(client.get_retention_statistics_async()) == (
            "get_retention_statistics-result"
        )

        assert asyncio.run(client.get_belief_state_async("m1")) == "get_belief_state-result"
        assert (
            asyncio.run(client.revise_belief_async("b1", "retracted", reason="corrected"))
            == "revise_belief-result"
        )

    def test_async_surface_methods_exist(self):
        for name in (
            "get_memory_async",
            "forget_memory_async",
            "assemble_context_async",
            "rate_recall_async",
            "preview_consolidation_async",
            "consolidate_all_memories_async",
            "create_retention_policy_async",
            "list_retention_policies_async",
            "delete_retention_policy_async",
            "apply_retention_policies_async",
            "get_retention_statistics_async",
            "evaluate_belief_async",
            "get_belief_state_async",
            "revise_belief_async",
        ):
            assert callable(getattr(AsyncMemoryClient, name))


class TestMountedApiParity:
    def test_async_app_mounts_feature_and_compatibility_routes(self):
        paths = async_app.app.openapi()["paths"]
        for path in (
            "/v1/context:assemble",
            "/v1/memories/{memory_id}/feedback",
            "/v1/feedback/stats",
            "/v1/bitemporal/facts:store",
            "/v1/prospective/intents",
            "/v1/procedural/rules",
            "/v1/triggers",
            "/api/consolidation/status",
            "/api/compaction/compact",
            "/api/dashboard/stats",
            "/api/sessions/list",
            "/v1/admin/embeddings/migrate",
            "/v1/memories:get",
            "/v1/memories:update",
            "/v1/memories:delete",
            "/v1/memories/batch/delete",
        ):
            assert path in paths, f"missing mounted path: {path}"

    def test_mounted_context_route_respects_authenticated_owner(self, monkeypatch):
        fake_client = SimpleNamespace(
            assemble_context=MagicMock(
                return_value=ContextPack(final_context_text="ok", query="q", user_id="alice")
            )
        )
        auth = MagicMock()
        auth.validate_api_key = AsyncMock(
            return_value={
                "user_id": "alice",
                "api_key_id": "key",
                "tier": "free",
                "scopes": ["memories:read", "memories:write"],
            }
        )
        auth.log_api_usage = AsyncMock()
        monkeypatch.setenv("USER_AUTH_ENABLED", "true")
        monkeypatch.setattr(async_app.app.state, "user_auth_enabled", True, raising=False)
        monkeypatch.setattr(async_app.app.state, "auth_service", auth, raising=False)
        monkeypatch.setattr(async_app.app.state, "rate_limiter", None, raising=False)
        monkeypatch.setitem(
            async_app.app.dependency_overrides, get_memory_client, lambda: fake_client
        )
        try:
            client = TestClient(async_app.app, headers={"Authorization": "Bearer test-key"})
            denied = client.post("/v1/context:assemble", json={"query": "q", "user_id": "bob"})
            assert denied.status_code == 403
            fake_client.assemble_context.assert_not_called()
            allowed = client.post("/v1/context:assemble", json={"query": "q", "user_id": "alice"})
            assert allowed.status_code == 200
            assert allowed.json()["user_id"] == "alice"
        finally:
            async_app.app.dependency_overrides.pop(get_memory_client, None)
            client = None

    def test_mounted_legacy_sdk_routes_route_to_service(self, monkeypatch):
        memory = Memory(id="m1", text="updated", user_id="alice", type=MemoryType.FACT)
        service = MagicMock()
        service.get_memory = AsyncMock(return_value=memory)
        service.get_memories = AsyncMock(return_value=[memory])
        service.update_memory = AsyncMock(return_value=memory)
        service.delete_memory = AsyncMock(return_value=True)
        service.batch_delete_memories = AsyncMock(return_value={"m1": True})
        auth = MagicMock()
        auth.validate_api_key = AsyncMock(
            return_value={
                "user_id": "alice",
                "api_key_id": "key",
                "tier": "free",
                "scopes": ["memories:read", "memories:write"],
            }
        )
        auth.log_api_usage = AsyncMock()
        monkeypatch.setenv("USER_AUTH_ENABLED", "true")
        monkeypatch.setattr(async_app.app.state, "user_auth_enabled", True, raising=False)
        monkeypatch.setattr(async_app.app.state, "auth_service", auth, raising=False)
        monkeypatch.setattr(async_app.app.state, "rate_limiter", None, raising=False)
        monkeypatch.setattr(async_app.app.state, "audit_logger", None, raising=False)
        monkeypatch.setitem(
            async_app.app.dependency_overrides, async_app.get_service, lambda: service
        )
        try:
            client = TestClient(async_app.app, headers={"Authorization": "Bearer test-key"})
            got = client.post("/v1/memories:get", json={"user_id": "alice", "limit": 5})
            assert got.status_code == 200
            service.get_memories.assert_awaited()
            assert service.get_memories.await_args.kwargs["user_id"] == "alice"

            updated = client.patch(
                "/v1/memories:update",
                json={"memory_id": "m1", "text": "updated"},
            )
            assert updated.status_code == 200
            service.update_memory.assert_awaited()
            assert service.update_memory.await_args.kwargs["memory_id"] == "m1"

            deleted = client.request(
                "DELETE",
                "/v1/memories:delete",
                json={"memory_id": "m1", "user_id": "alice"},
            )
            assert deleted.status_code == 200
            assert deleted.json()["success"] is True
            service.delete_memory.assert_awaited()

            batch = client.post(
                "/v1/memories/batch/delete",
                json={"memory_ids": ["m1"], "user_id": "alice"},
            )
            assert batch.status_code == 200
            assert batch.json()["success"] is True
            service.batch_delete_memories.assert_awaited()
        finally:
            async_app.app.dependency_overrides.pop(async_app.get_service, None)


def _request(actor: str = "alice", *, write: bool = True) -> Request:
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [],
        "query_string": b"",
        "app": SimpleNamespace(state=SimpleNamespace(user_auth_enabled=True)),
    }
    request = Request(scope)
    request.state.user_id = actor
    request.state.is_local_mode = False
    request.state.scopes = [
        "memories:read",
        "memories:write",
    ]
    return request


class TestMountedRouteSecurity:
    def test_bitemporal_path_operations_hide_foreign_facts(self):
        client = SimpleNamespace(
            get_bitemporal_fact=lambda fact_id: SimpleNamespace(user_id="bob"),
            retract_bitemporal_fact=MagicMock(return_value=True),
            get_bitemporal_fact_history=lambda fact_id: [SimpleNamespace(user_id="bob")],
            get_latest_valid_fact=MagicMock(),
        )
        with pytest.raises(Exception) as exc:
            bitemporal_routes.retract_bitemporal_fact(
                bitemporal_routes.RetractFactRequest(fact_id="f1"),
                _request("alice"),
                client=client,
            )
        assert exc.value.status_code == 404  # type: ignore[attr-defined]
        client.retract_bitemporal_fact.assert_not_called()

        with pytest.raises(Exception) as exc:
            bitemporal_routes.get_fact_history(
                bitemporal_routes.GetFactHistoryRequest(fact_id="logical-1"),
                _request("alice"),
                client=client,
            )
        assert exc.value.status_code == 404  # type: ignore[attr-defined]

        with pytest.raises(Exception) as exc:
            bitemporal_routes.revise_bitemporal_fact(
                bitemporal_routes.ReviseFactRequest(
                    original_fact_id="f1", new_text="x", user_id="alice"
                ),
                _request("alice"),
                client=client,
            )
        assert exc.value.status_code == 404  # type: ignore[attr-defined]

        with pytest.raises(Exception) as exc:
            bitemporal_routes.get_latest_valid_fact(
                bitemporal_routes.GetLatestValidFactRequest(user_id="bob"),
                _request("alice"),
                client=client,
            )
        assert exc.value.status_code == 403  # type: ignore[attr-defined]

    def test_context_dashboard_procedural_prospective_and_trigger_owner_checks(self):
        with pytest.raises(Exception) as exc:
            context_routes.assemble_context(
                context_routes.AssembleContextRequest(query="q", user_id="bob"),
                _request("alice", write=False),
                client=SimpleNamespace(),
            )
        assert exc.value.status_code == 403  # type: ignore[attr-defined]

        with pytest.raises(Exception) as exc:
            asyncio.run(
                dashboard_routes.get_dashboard_stats(
                    "bob",
                    _request("alice", write=False),
                    client=SimpleNamespace(),
                )
            )
        assert exc.value.status_code == 403  # type: ignore[attr-defined]

        client = SimpleNamespace(
            config=SimpleNamespace(enable_procedural_memory=True, enable_prospective_memory=True),
            procedural=SimpleNamespace(get_active_rules=MagicMock()),
            prospective=SimpleNamespace(list_intents=MagicMock()),
            trigger_manager=MagicMock(),
        )
        with pytest.raises(Exception) as exc:
            procedural_routes.list_rules(
                _request("alice", write=False), user_id="bob", client=client
            )
        assert exc.value.status_code == 403  # type: ignore[attr-defined]
        client.procedural.get_active_rules.assert_not_called()

        with pytest.raises(Exception) as exc:
            prospective_routes.list_intents(
                _request("alice", write=False), user_id="bob", client=client
            )
        assert exc.value.status_code == 403  # type: ignore[attr-defined]
        client.prospective.list_intents.assert_not_called()

        with pytest.raises(Exception) as exc:
            trigger_routes.list_triggers(
                _request("alice", write=False), user_id="bob", client=client
            )
        assert exc.value.status_code == 403  # type: ignore[attr-defined]
        client.trigger_manager.list_triggers.assert_not_called()

    def test_trigger_route_rejects_private_webhook_with_400(self):
        manager = TriggerManager()
        client = SimpleNamespace(trigger_manager=manager)
        payload = trigger_routes.TriggerCreateRequest(
            name="hook",
            user_id="alice",
            event="on_remember",
            action="webhook",
            action_config={"url": "http://127.0.0.1:9000/hook"},
        )
        with pytest.raises(Exception) as exc:
            trigger_routes.register_trigger(payload, _request("alice"), client=client)
        assert exc.value.status_code == 400  # type: ignore[attr-defined]
        assert manager.list_triggers("alice") == []


class TestWebhookSSRF:
    @pytest.mark.parametrize(
        "url",
        [
            "ftp://example.com/hook",
            "http://user:pass@example.com/hook",
            "http://localhost/hook",
            "http://127.0.0.1/hook",
            "http://[::1]/hook",
            "http://10.0.0.5/hook",
            "http://169.254.169.254/latest/meta-data",
            "http://0.0.0.0/hook",
        ],
    )
    def test_forbidden_webhook_targets(self, url, monkeypatch):
        monkeypatch.delenv("TRIGGER_WEBHOOK_ALLOW_PRIVATE", raising=False)
        with pytest.raises(ValueError):
            validate_webhook_url(url)

    def test_hostname_resolving_private_is_rejected(self, monkeypatch):
        monkeypatch.delenv("TRIGGER_WEBHOOK_ALLOW_PRIVATE", raising=False)
        monkeypatch.setattr(
            "hippocampai.triggers.trigger_manager.socket.getaddrinfo",
            lambda *args, **kwargs: [
                (2, 1, 6, "", ("10.1.2.3", 443)),
            ],
        )
        with pytest.raises(ValueError, match="private"):
            validate_webhook_url("https://internal.example.com/hook")

    def test_public_hostname_allowed_and_private_opt_in_supported(self, monkeypatch):
        monkeypatch.delenv("TRIGGER_WEBHOOK_ALLOW_PRIVATE", raising=False)
        monkeypatch.setattr(
            "hippocampai.triggers.trigger_manager.socket.getaddrinfo",
            lambda *args, **kwargs: [
                (2, 1, 6, "", ("93.184.216.34", 443)),
            ],
        )
        assert validate_webhook_url("https://example.com/hook") == "https://example.com/hook"

        monkeypatch.setenv("TRIGGER_WEBHOOK_ALLOW_PRIVATE", "true")
        assert validate_webhook_url("http://127.0.0.1:9000/hook") == "http://127.0.0.1:9000/hook"

    def test_trigger_manager_validates_registration_and_disables_redirects(self, monkeypatch):
        monkeypatch.delenv("TRIGGER_WEBHOOK_ALLOW_PRIVATE", raising=False)
        manager = TriggerManager()
        trigger = Trigger(
            name="private",
            user_id="alice",
            event=TriggerEvent.ON_REMEMBER,
            action=TriggerAction.WEBHOOK,
            action_config={"url": "http://127.0.0.1/hook"},
        )
        with pytest.raises(ValueError):
            manager.register_trigger(trigger)

        log_trigger = Trigger(
            name="log-only",
            user_id="alice",
            event=TriggerEvent.ON_REMEMBER,
            action=TriggerAction.LOG,
        )
        assert manager.register_trigger(log_trigger) is log_trigger

        with patch("hippocampai.triggers.trigger_manager.validate_webhook_url"):
            with patch("httpx.Client") as client_cls:
                http_client = MagicMock()
                client_cls.return_value.__enter__ = MagicMock(return_value=http_client)
                client_cls.return_value.__exit__ = MagicMock(return_value=False)
                response = MagicMock(status_code=200)
                http_client.post.return_value = response
                webhook = Trigger(
                    name="public",
                    user_id="alice",
                    event=TriggerEvent.ON_REMEMBER,
                    action=TriggerAction.WEBHOOK,
                    action_config={"url": "https://example.com/hook"},
                )
                manager._fire_webhook(webhook, TriggerEvent.ON_REMEMBER, {"id": "m1"})
                assert client_cls.call_args.kwargs["follow_redirects"] is False
                assert client_cls.call_args.kwargs["trust_env"] is False
