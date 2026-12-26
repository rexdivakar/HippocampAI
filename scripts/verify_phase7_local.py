#!/usr/bin/env python3
"""Local Phase 7 verification: provider presets, API parity, async SDK and SSRF guards.

Runs without network/Qdrant/Redis: uses the real FastAPI app/TestClient with
dependency overrides for service storage, real provider factory with a stub
adapter, and the real webhook URL validator with patched DNS resolution.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("USER_AUTH_ENABLED", "false")

checks: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    checks.append(message)


def main() -> int:
    from fastapi.testclient import TestClient

    from hippocampai.adapters import factory
    from hippocampai.api import async_app
    from hippocampai.api.deps import get_memory_client
    from hippocampai.async_client import AsyncMemoryClient
    from hippocampai.config import Config
    from hippocampai.context.models import ContextPack
    from hippocampai.models.memory import Memory, MemoryType
    from hippocampai.triggers import Trigger, TriggerAction, TriggerEvent, TriggerManager
    from hippocampai.triggers.trigger_manager import validate_webhook_url

    # --- Provider aliases / presets / explicit endpoint validation ---
    with patch.object(factory, "OpenAILLM") as adapter:
        for key in (
            "OPENAI_COMPATIBLE_API_KEY",
            "OPENAI_COMPATIBLE_BASE_URL",
            "VLLM_API_KEY",
            "VLLM_BASE_URL",
            "SGLANG_API_KEY",
            "SGLANG_BASE_URL",
            "OPENROUTER_API_KEY",
            "OPENROUTER_BASE_URL",
            "DEEPSEEK_API_KEY",
            "QWEN_API_KEY",
            "QWEN_BASE_URL",
        ):
            os.environ.pop(key, None)
        os.environ["VLLM_BASE_URL"] = "http://127.0.0.1:8000/v1"
        config = Config()
        config.allow_cloud = True
        config.llm_provider = "vllm"
        config.llm_model = "local-model"
        assert factory.create_llm(config) is adapter.return_value
        check(
            adapter.call_args.kwargs["api_key"] == "local-no-key",
            "vLLM loopback preset accepted without an API key",
        )
        adapter.reset_mock()
        config.llm_provider = "openrouter"
        config.llm_model = "openrouter/model"
        os.environ["OPENROUTER_API_KEY"] = "or-test"
        factory.create_llm(config)
        check(
            adapter.call_args.kwargs["base_url"] == "https://openrouter.ai/api/v1"
            and adapter.call_args.kwargs["api_key"] == "or-test",
            "OpenRouter preset uses default base URL and its own env key",
        )
        adapter.reset_mock()
        config.allow_cloud = False
        assert factory.create_llm(config) is None
        check(not adapter.called, "cloud aliases never construct adapters without consent")
        config.allow_cloud = True
        config.llm_provider = "qwen"
        os.environ.pop("QWEN_BASE_URL", None)
        try:
            factory.create_llm(config)
            raise AssertionError("qwen without endpoint should fail")
        except ValueError as exc:
            check("OPENAI_COMPATIBLE_BASE_URL" in str(exc), "qwen requires explicit endpoint")

    # --- Webhook SSRF guards ---
    for url in (
        "http://127.0.0.1/hook",
        "http://localhost/hook",
        "http://169.254.169.254/latest/meta-data",
        "http://10.0.0.5/hook",
        "ftp://example.com/hook",
    ):
        try:
            validate_webhook_url(url)
            raise AssertionError(f"expected rejection for {url}")
        except ValueError:
            pass
    check(True, "private/loopback/metadata/webhook schemes rejected")
    with patch(
        "hippocampai.triggers.trigger_manager.socket.getaddrinfo",
        return_value=[(2, 1, 6, "", ("93.184.216.34", 443))],
    ):
        check(
            validate_webhook_url("https://example.com/hook") == "https://example.com/hook",
            "public webhook hostname accepted after DNS validation",
        )
    manager = TriggerManager()
    try:
        manager.register_trigger(
            Trigger(
                name="bad",
                user_id="alice",
                event=TriggerEvent.ON_REMEMBER,
                action=TriggerAction.WEBHOOK,
                action_config={"url": "http://127.0.0.1/internal"},
            )
        )
        raise AssertionError("private webhook registration should fail")
    except ValueError:
        check(True, "trigger registration rejects private webhook URLs")

    # --- AsyncMemoryClient new surface delegation ---
    async_client = AsyncMemoryClient.__new__(AsyncMemoryClient)
    async_client.preview_consolidation = MagicMock(return_value={"dry_run": True})
    async_client.assemble_context = MagicMock(return_value="context-pack")
    async_client.rate_recall = MagicMock(return_value={"score": 1.0})
    check(
        asyncio.run(async_client.preview_consolidation_async(0.4, "alice")) == {"dry_run": True}
        and asyncio.run(async_client.assemble_context_async("q", "alice", token_budget=200))
        == "context-pack"
        and asyncio.run(async_client.rate_recall_async("m1", "alice", "relevant", "q"))
        == {"score": 1.0},
        "async SDK wrappers delegate new retention/context/feedback operations",
    )

    # --- Mounted async API parity and compatibility routes with auth ---
    paths = async_app.app.openapi()["paths"]
    required_paths = {
        "/v1/context:assemble": "post",
        "/v1/memories/{memory_id}/feedback": "post",
        "/v1/feedback/stats": "get",
        "/v1/bitemporal/facts:store": "post",
        "/v1/prospective/intents": "post",
        "/v1/procedural/rules": "get",
        "/v1/triggers": "post",
        "/api/consolidation/status": "get",
        "/api/compaction/compact": "post",
        "/api/dashboard/stats": "get",
        "/api/sessions/list": "get",
        "/v1/admin/embeddings/migrate": "post",
        "/v1/memories:get": "post",
        "/v1/memories:update": "patch",
        "/v1/memories:delete": "delete",
        "/v1/memories/batch/delete": "post",
    }
    missing = [path for path, method in required_paths.items() if method not in paths.get(path, {})]
    check(not missing, f"all Phase 7 feature/compatibility routes mounted ({len(required_paths)})")

    memory = Memory(id="m1", text="updated", user_id="alice", type=MemoryType.FACT)
    service = MagicMock()
    service.get_memory = AsyncMock(return_value=memory)
    service.get_memories = AsyncMock(return_value=[memory])
    service.update_memory = AsyncMock(return_value=memory)
    service.delete_memory = AsyncMock(return_value=True)
    service.batch_delete_memories = AsyncMock(return_value={"m1": True})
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
    old_env = os.environ.get("USER_AUTH_ENABLED")
    os.environ["USER_AUTH_ENABLED"] = "true"
    old_state = {
        key: getattr(async_app.app.state, key, None)
        for key in ("user_auth_enabled", "auth_service", "rate_limiter", "audit_logger")
    }
    async_app.app.state.user_auth_enabled = True
    async_app.app.state.auth_service = auth
    async_app.app.state.rate_limiter = None
    async_app.app.state.audit_logger = None
    async_app.app.dependency_overrides[async_app.get_service] = lambda: service
    async_app.app.dependency_overrides[get_memory_client] = lambda: fake_client
    try:
        client = TestClient(async_app.app, headers={"Authorization": "Bearer test-key"})
        denied = client.post("/v1/context:assemble", json={"query": "q", "user_id": "bob"})
        check(denied.status_code == 403, "mounted context route rejects cross-tenant body")
        allowed = client.post("/v1/context:assemble", json={"query": "q", "user_id": "alice"})
        check(allowed.status_code == 200, "mounted context route succeeds for owner")

        got = client.post("/v1/memories:get", json={"user_id": "alice", "limit": 5})
        check(got.status_code == 200, "compatibility /v1/memories:get route works")
        updated = client.patch("/v1/memories:update", json={"memory_id": "m1", "text": "updated"})
        check(updated.status_code == 200, "compatibility /v1/memories:update route works")
        deleted = client.request(
            "DELETE",
            "/v1/memories:delete",
            json={"memory_id": "m1", "user_id": "alice"},
        )
        check(deleted.status_code == 200, "compatibility /v1/memories:delete route works")
        batch = client.post(
            "/v1/memories/batch/delete",
            json={"memory_ids": ["m1"], "user_id": "alice"},
        )
        check(batch.status_code == 200, "compatibility batch/delete route works")
    finally:
        async_app.app.dependency_overrides.pop(async_app.get_service, None)
        async_app.app.dependency_overrides.pop(get_memory_client, None)
        for key, value in old_state.items():
            setattr(async_app.app.state, key, value)
        if old_env is None:
            os.environ.pop("USER_AUTH_ENABLED", None)
        else:
            os.environ["USER_AUTH_ENABLED"] = old_env

    print("Phase 7 local verification checks passed:")
    for item in checks:
        print(f"  [ok] {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
