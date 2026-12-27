"""Phase 28 cross-interface contract matrix: SDK, Async, backends, REST, MCP, TMS/feedback/retention."""

from __future__ import annotations

import re
import uuid
import zlib
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import numpy as np
import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from hippocampai.api import async_app
from hippocampai.api import deps as api_deps
from hippocampai.async_client import AsyncMemoryClient
from hippocampai.backends.local import LocalBackend
from hippocampai.backends.remote import RemoteBackend
from hippocampai.client import MemoryClient
from hippocampai.config import Config
from hippocampai.consistency import LifecycleStateStore, MutationStore
from hippocampai.consistency.errors import IdempotencyConflictError, VersionConflictError
from hippocampai.core.contracts import EngineSettings
from hippocampai.feedback.feedback_manager import FeedbackType
from hippocampai.mcp_server import build_server
from hippocampai.services.memory_service import MemoryManagementService
from hippocampai.storage.local_store import LocalMemoryKVStore
from hippocampai.vector.qdrant_store import QdrantStore

pytestmark = pytest.mark.unit
DIMENSION = 384


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class WordEmbedder:
    dimension = DIMENSION

    def encode_single(self, text: str) -> np.ndarray:
        vector = np.zeros(DIMENSION, dtype=np.float32)
        for word in _words(text):
            vector[zlib.crc32(word.encode()) % DIMENSION] += 1
        return vector / (np.linalg.norm(vector) or 1)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([self.encode_single(text) for text in texts])


class WordReranker:
    def __init__(self, *args, **kwargs):
        pass

    def rerank(self, query, candidates, top_k):
        scored = [
            (doc_id, text, score, float(len(set(_words(query)) & set(_words(text)))))
            for doc_id, text, score in candidates
        ]
        return sorted(scored, key=lambda item: item[3], reverse=True)[:top_k]


class _HTTPTransport:
    """Run RemoteBackend's synchronous HTTP calls against the in-process ASGI app."""

    def __init__(self, client: TestClient):
        self.client = client

    def _response(self, method: str, endpoint: str, **kwargs) -> Any:
        response = self.client.request(method, endpoint, **kwargs)
        if response.status_code >= 400:
            request = httpx.Request(method, "http://testserver" + endpoint)
            http_response = httpx.Response(
                response.status_code, request=request, content=response.content
            )
            raise httpx.HTTPStatusError(
                f"HTTP {response.status_code}", request=request, response=http_response
            )
        return response.json()

    def get(self, endpoint: str, params=None):
        return self._response("GET", endpoint, params=params)

    def post(self, endpoint: str, data=None):
        return self._response("POST", endpoint, json=data)

    def patch(self, endpoint: str, data=None):
        return self._response("PATCH", endpoint, json=data)

    def delete(self, endpoint: str, data=None):
        return self._response("DELETE", endpoint, json=data)


@pytest_asyncio.fixture
async def contract_env(tmp_path, monkeypatch):
    shared_qdrant = QdrantClient(":memory:")
    monkeypatch.setattr(
        "hippocampai.vector.qdrant_store.QdrantClient", lambda **kwargs: shared_qdrant
    )
    monkeypatch.setattr("hippocampai.client.get_embedder", lambda **kwargs: WordEmbedder())
    monkeypatch.setattr("hippocampai.client.Reranker", WordReranker)
    monkeypatch.setenv("AUTH_ENABLED", "false")
    monkeypatch.setenv("USER_AUTH_ENABLED", "true")
    token = uuid.uuid4().hex[:8]
    db_path = str(tmp_path / "matrix.db")
    config = Config(_env_file=None)
    config.llm_provider = "none"
    config.allow_cloud = False
    config.embed_dimension = DIMENSION
    config.collection_facts = f"matrix_facts_{token}"
    config.collection_prefs = f"matrix_prefs_{token}"
    config.collection_sessions = f"matrix_sessions_{token}"
    config.top_k_qdrant = 37
    config.top_k_final = 13
    config.rrf_k = 19
    config.enable_truth_maintenance = True
    config.enable_graph_retrieval = True
    config.sqlite_path = db_path
    config.jobs_sqlite_path = str(tmp_path / "matrix_jobs.db")
    config.graph_persistence_path = str(tmp_path / "matrix_graph.json")
    config.enable_scheduler = False
    config.enable_triggers = False
    config.enable_conflict_resolution = False

    client = MemoryClient(config=config, enable_telemetry=False)
    qdrant = QdrantStore(
        url="http://127.0.0.1:6333",
        api_key="local-test-key",
        collection_facts=config.collection_facts,
        collection_prefs=config.collection_prefs,
        dimension=DIMENSION,
    )
    redis_store = LocalMemoryKVStore(cache_ttl=60)
    await redis_store.connect()
    service = MemoryManagementService(
        qdrant_store=qdrant,
        embedder=WordEmbedder(),
        reranker=WordReranker(),
        redis_store=redis_store,
        llm=None,
        mutation_store=MutationStore(db_path),
        lifecycle_store=LifecycleStateStore(db_path),
        enable_conflict_resolution=False,
        **EngineSettings.from_config(config).service_kwargs(),
    )

    auth = MagicMock()
    auth.validate_api_key = AsyncMock(
        return_value={
            "user_id": "alice",
            "api_key_id": "matrix-key",
            "tier": "admin",
            "scopes": ["memories:read", "memories:write"],
        }
    )
    auth.log_api_usage = AsyncMock()
    auth.get_user = AsyncMock(return_value=SimpleNamespace(is_admin=True))
    monkeypatch.setattr(async_app.app.state, "user_auth_enabled", True, raising=False)
    monkeypatch.setattr(async_app.app.state, "auth_service", auth, raising=False)
    monkeypatch.setattr(async_app.app.state, "rate_limiter", None, raising=False)
    monkeypatch.setattr(async_app.app.state, "audit_logger", None, raising=False)
    monkeypatch.setattr(async_app.app.state, "login_limiter", None, raising=False)
    monkeypatch.setitem(async_app.app.dependency_overrides, async_app.get_service, lambda: service)
    monkeypatch.setitem(
        async_app.app.dependency_overrides, api_deps.get_memory_client, lambda: client
    )
    http = TestClient(async_app.app, headers={"Authorization": "Bearer matrix-key"})
    try:
        yield SimpleNamespace(
            config=config,
            client=client,
            async_client=None,
            service=service,
            qdrant=qdrant,
            redis_store=redis_store,
            http=http,
            shared_qdrant=shared_qdrant,
        )
    finally:
        http.close()
        await redis_store.close()
        async_app.app.dependency_overrides.clear()


class TestCrossInterfaceMatrix:
    @pytest.mark.asyncio
    async def test_crud_and_tenant_isolation_across_rest_sdk_async_backends_and_mcp(
        self, contract_env
    ):
        env = contract_env
        client, service, http = env.client, env.service, env.http

        # REST create -> SDK read.
        created = http.post(
            "/v1/memories",
            json={
                "text": "REST created memory about telescopes",
                "user_id": "alice",
                "type": "fact",
                "importance": 7.0,
            },
        )
        assert created.status_code == 201, created.text
        rest_id = created.json()["id"]
        sdk_seen = client.get_memory(rest_id)
        assert sdk_seen is not None and sdk_seen.user_id == "alice"

        # SDK create -> REST read + query.
        sdk_memory = client.remember(
            "SDK created memory about bicycles", user_id="alice", type="fact"
        )
        fetched = http.get(f"/v1/memories/{sdk_memory.id}")
        assert fetched.status_code == 200 and fetched.json()["user_id"] == "alice"
        queried = http.post("/v1/memories/query", json={"user_id": "alice", "limit": 100})
        assert queried.status_code == 200
        assert {item["id"] for item in queried.json()} >= {rest_id, sdk_memory.id}

        # AsyncMemoryClient shares the canonical engine contract.
        async_client = AsyncMemoryClient(config=env.config, enable_telemetry=False)
        env.async_client = async_client
        async_seen = await async_client.recall_async("telescopes", user_id="alice", k=5)
        assert any(result.memory.id == rest_id for result in async_seen)
        async_created = await async_client.remember_async(
            "Async created memory about kayaks", user_id="alice", type="fact"
        )
        assert http.get(f"/v1/memories/{async_created.id}").status_code == 200

        # LocalBackend thin adapter delegates to SDK behavior.
        local_backend = LocalBackend.__new__(LocalBackend)
        local_backend._client = client
        local_backend._qdrant_url = env.config.qdrant_url
        local_created = local_backend.remember(
            "Local backend memory about lanterns", "alice", type="fact"
        )
        assert http.get(f"/v1/memories/{local_created.id}").status_code == 200
        assert any(
            result.memory.id == local_created.id
            for result in local_backend.recall("lanterns", user_id="alice", limit=5)
        )
        updated_local = local_backend.update_memory(local_created.id, text="Local backend update")
        assert updated_local is not None
        assert http.get(f"/v1/memories/{local_created.id}").json()["text"] == "Local backend update"
        assert local_backend.delete_memory(local_created.id) is True
        assert http.get(f"/v1/memories/{local_created.id}").status_code == 404

        # RemoteBackend drives the same REST contract over HTTP.
        remote = RemoteBackend(api_url="http://testserver")
        transport = _HTTPTransport(http)
        remote._get = transport.get
        remote._post = transport.post
        remote._patch = transport.patch
        remote._delete = transport.delete
        remote_created = remote.remember(
            text="Remote backend memory about violins",
            user_id="alice",
            type="fact",
            importance=6.0,
        )
        assert client.get_memory(remote_created.id) is not None
        remote_results = remote.recall("violins", user_id="alice", limit=5)
        assert any(result.memory.id == remote_created.id for result in remote_results)
        assert any(m.id == remote_created.id for m in remote.get_memories("alice", limit=20))
        remote_updated = remote.update_memory(remote_created.id, text="Remote backend update")
        assert remote_updated is not None and remote_updated.text == "Remote backend update"
        assert remote.delete_memory(remote_created.id) is True
        assert client.get_memory(remote_created.id) is None

        # MCP server exposes the same SDK engine to alice.
        pytest.importorskip("mcp.server.mcpserver")
        from mcp.client import Client as MCPClient

        async with MCPClient(build_server("alice", client_factory=lambda: client)) as mcp_client:
            remember_result = await mcp_client.call_tool(
                "remember", {"text": "MCP created memory about compasses", "type": "fact"}
            )
            assert not remember_result.is_error
            mcp_id = remember_result.structured_content["memory"]["id"]
            assert http.get(f"/v1/memories/{mcp_id}").status_code == 200
            recall_result = await mcp_client.call_tool("recall", {"query": "compasses"})
            assert any(
                item["id"] == mcp_id for item in recall_result.structured_content["memories"]
            )
            listed = await mcp_client.call_tool("get_memories", {"limit": 100})
            assert any(item["id"] == mcp_id for item in listed.structured_content["result"])
            deleted = await mcp_client.call_tool("delete_memory", {"memory_id": mcp_id})
            assert deleted.structured_content == {"deleted_id": mcp_id}
            assert http.get(f"/v1/memories/{mcp_id}").status_code == 404

        # Tenant isolation across interfaces.
        bob_memory = client.remember("Bob private memory", user_id="bob", type="fact")
        assert http.get(f"/v1/memories/{bob_memory.id}").status_code == 404
        denied_query = http.post("/v1/memories/query", json={"user_id": "bob", "limit": 10})
        assert denied_query.status_code == 403
        assert all(
            result.memory.user_id == "alice"
            for result in client.recall("private memory", user_id="alice", k=10)
        )
        bob_results = await service.get_memories("bob")
        assert [m.id for m in bob_results] == [bob_memory.id]

    @pytest.mark.asyncio
    async def test_optimistic_concurrency_idempotency_and_errors_are_consistent(self, contract_env):
        env = contract_env
        client, service, http = env.client, env.service, env.http
        created = http.post(
            "/v1/memories",
            json={"text": "Concurrency target memory", "user_id": "alice", "type": "fact"},
            headers={"Idempotency-Key": "create-key-1"},
        )
        assert created.status_code == 201
        memory_id = created.json()["id"]
        replay = http.post(
            "/v1/memories",
            json={"text": "Concurrency target memory", "user_id": "alice", "type": "fact"},
            headers={"Idempotency-Key": "create-key-1"},
        )
        assert replay.status_code == 201 and replay.json()["id"] == memory_id
        assert env.service.mutation_coordinator.store.get_current_version(memory_id) == 1

        first_update = http.patch(
            f"/v1/memories/{memory_id}",
            json={"text": "Updated once"},
            headers={"If-Match": '"1"', "Idempotency-Key": "update-key-1"},
        )
        assert first_update.status_code == 200
        assert first_update.headers["ETag"] == '"2"'
        stale_update = http.patch(
            f"/v1/memories/{memory_id}",
            json={"text": "Stale overwrite"},
            headers={"If-Match": '"1"'},
        )
        assert stale_update.status_code == 409
        with pytest.raises(VersionConflictError):
            await service.update_memory(memory_id, text="Stale direct", expected_version=1)
        with pytest.raises(IdempotencyConflictError):
            await service.update_memory(
                memory_id,
                text="Different payload",
                expected_version=2,
                idempotency_key="update-key-1",
            )
        assert client.get_memory(memory_id).text == "Updated once"
        assert env.service.mutation_coordinator.store.get_current_version(memory_id) == 2

        # Cross-interface delete uses the same tombstone/error contract.
        deleted = http.delete(
            f"/v1/memories/{memory_id}",
            headers={"If-Match": '"2"', "Idempotency-Key": "delete-key-1"},
        )
        assert deleted.status_code == 200
        assert env.service.mutation_coordinator.store.is_tombstoned(memory_id)
        second = http.delete(
            f"/v1/memories/{memory_id}",
            params={"user_id": "alice"},
            headers={"If-Match": '"2"', "Idempotency-Key": "delete-key-1"},
        )
        assert second.status_code == 200

    @pytest.mark.asyncio
    async def test_feedback_tms_and_retention_state_is_shared_transactionally(self, contract_env):
        env = contract_env
        client, service, http = env.client, env.service, env.http
        memory = client.remember(
            "Alice likes jasmine tea every morning", user_id="alice", type="preference"
        )

        # Feedback written through REST (client manager) is immediately visible to service and vice versa.
        response = http.post(
            f"/v1/memories/{memory.id}/feedback",
            json={"user_id": "alice", "feedback_type": "relevant", "query": "tea"},
        )
        assert response.status_code == 200, response.text
        service.record_feedback(memory.id, "alice", FeedbackType.NOT_RELEVANT, query="tea")
        client_agg = client.feedback_manager.get_aggregated_score(memory.id, user_id="alice")
        service_agg = service.get_memory_feedback(memory.id, user_id="alice")
        assert client_agg is not None and service_agg is not None
        assert client_agg["event_count"] == 2.0 and service_agg["event_count"] == 2.0
        assert client_agg["score"] == pytest.approx(0.5)
        assert service.get_feedback_stats("alice")["total"] == 2
        assert client.feedback_manager.get_user_feedback_stats("alice")["total"] == 2

        # TMS state persists across service/client processes with generation refresh.
        belief = service.get_belief_state(memory.id)
        assert belief is not None
        client_belief = client.get_belief_state(memory.id)
        assert client_belief is not None and client_belief.belief_id == belief.belief_id
        client.revise_belief(belief.belief_id, "retracted", reason="contract matrix")
        service_belief = service.get_belief_state(memory.id)
        assert service_belief is not None and service_belief.state.value == "retracted"
        rest_belief = http.get(f"/api/lifecycle/tms/beliefs/{memory.id}")
        assert rest_belief.status_code == 200
        assert rest_belief.json()["state"] == "retracted"
        recall_after = http.post(
            "/v1/memories/recall",
            json={"query": "jasmine tea", "user_id": "alice", "k": 5},
        )
        assert recall_after.status_code == 200
        assert all(item["memory"]["id"] != memory.id for item in recall_after.json())

        # Retention policies persisted by one entrypoint are visible to the other.
        policy = client.create_retention_policy(
            name="matrix-retention", retention_days=30, user_id="alice"
        )
        assert service.get_retention_policy(policy.id) is not None
        service_policy = service.create_retention_policy(
            name="service-retention", retention_days=45, user_id="alice"
        )
        assert client.get_retention_policy(service_policy.id) is not None
        assert {p.id for p in client.list_retention_policies("alice")} >= {
            policy.id,
            service_policy.id,
        }
        assert {p.id for p in service.list_retention_policies("alice")} >= {
            policy.id,
            service_policy.id,
        }
