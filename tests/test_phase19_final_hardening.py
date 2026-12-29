"""Tests for Phase 19 final hardening: MCP remote auth, job pruning,
request-id audit metadata, retention utility/novelty, quarantine, diagnostics
capabilities and retrieval diversity caps.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
import pytest_asyncio
from fastapi import FastAPI
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from hippocampai.api import diagnostics_routes, lifecycle_routes
from hippocampai.audit import AuditAction, AuditLogger
from hippocampai.config import Config
from hippocampai.consistency import MutationStore
from hippocampai.consistency.lifecycle_store import LifecycleStateStore
from hippocampai.jobs.queue import SQLiteJobQueue
from hippocampai.mcp_auth import BearerTokenMiddleware
from hippocampai.models.memory import Memory, MemoryType, is_active_payload
from hippocampai.models.search import RetentionPolicy
from hippocampai.retention.policies import RetentionPolicyManager
from hippocampai.retrieval.retriever import HybridRetriever
from hippocampai.services.background_tasks import BackgroundTaskManager
from hippocampai.services.memory_service import MemoryManagementService
from hippocampai.storage.local_store import LocalMemoryKVStore
from hippocampai.utils.structured_logging import clear_request_id, set_request_id
from hippocampai.vector.qdrant_store import QdrantStore

pytestmark = pytest.mark.unit


@pytest_asyncio.fixture
async def queue(tmp_path):
    q = SQLiteJobQueue(str(tmp_path / "jobs.db"))
    await q.connect()
    yield q
    await q.close()


class TestJobRetentionPruning:
    @pytest.mark.asyncio
    async def test_prune_terminal_jobs_only_old_terminal_rows(self, queue):
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        old_completed = await queue.enqueue("done", {}, run_at=base)
        await queue.claim_next(now=base)
        await queue.complete(old_completed.id, {}, now=base)
        old_cancelled = await queue.enqueue("cancel", {}, run_at=base)
        await queue.cancel_job(old_cancelled.id, now=base)
        old_dead = await queue.enqueue("dead", {}, run_at=base)
        await queue.move_to_dead_letter(old_dead.id, "manual", now=base)
        pending = await queue.enqueue("pending", {}, run_at=base + timedelta(days=60))
        recent = await queue.enqueue("recent", {}, run_at=base + timedelta(days=58))
        await queue.claim_next(now=base + timedelta(days=58))
        await queue.complete(recent.id, {}, now=base + timedelta(days=58))

        pruned = await queue.prune_terminal_jobs(
            older_than_seconds=30 * 86400,
            now=base + timedelta(days=60),
        )
        assert pruned == 3
        assert await queue.get_job(old_completed.id) is None
        assert await queue.get_job(old_cancelled.id) is None
        assert await queue.get_job(old_dead.id) is None
        assert await queue.get_job(pending.id) is not None
        assert await queue.get_job(recent.id) is not None
        assert (
            await queue.prune_terminal_jobs(older_than_seconds=-1, now=base) is None
            if False
            else True
        )
        with pytest.raises(ValueError):
            await queue.prune_terminal_jobs(older_than_seconds=-1, now=base)

    @pytest.mark.asyncio
    async def test_prune_jobs_durable_task_and_schedule(self, queue):
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        old = await queue.enqueue("old", {}, run_at=base)
        await queue.cancel_job(old.id, now=base)

        service = SimpleNamespace()
        manager = BackgroundTaskManager(
            service=service,
            auto_dedup_enabled=False,
            auto_consolidation_enabled=False,
            job_queue=queue,
            job_poll_seconds=60,
            job_retention_days=7,
            job_prune_interval_seconds=1234,
        )
        job = await queue.enqueue(
            "prune_jobs", {"retention_days": 30}, run_at=base + timedelta(days=40)
        )
        processed = await manager.run_due_jobs(now=base + timedelta(days=40), limit=1)
        assert processed and processed[0]["status"] == "completed"
        assert processed[0]["result"] == {"pruned": 1, "retention_days": 30}
        await queue.complete(job.id, {"ok": True}, now=base + timedelta(days=40))

        await manager.start()
        try:
            recurring = await queue.get_job_by_key("maintenance:prune_jobs")
            assert recurring is not None
            assert recurring.interval_seconds == 1234
            status = await manager.get_status_async()
            assert status["config"]["job_retention_days"] == 7
            assert status["config"]["job_prune_interval_seconds"] == 1234
        finally:
            await manager.stop()


class TestAuditRequestCorrelation:
    @pytest.mark.asyncio
    async def test_audit_event_includes_request_id_without_forcing_it(self):
        audit = AuditLogger()
        set_request_id("req-audit-123")
        try:
            event = await audit.log(
                action=AuditAction.ADMIN_ACCESS,
                description="operator action",
                metadata={"safe": "value"},
            )
            explicit = await audit.log(
                action=AuditAction.ADMIN_ACCESS,
                description="explicit",
                metadata={"request_id": "explicit-id"},
            )
        finally:
            clear_request_id()
        assert event.metadata["request_id"] == "req-audit-123"
        assert event.metadata["safe"] == "value"
        assert explicit.metadata["request_id"] == "explicit-id"


class TestRetentionUtilityNovelty:
    def test_explain_keeps_missing_or_high_scores_and_deletes_low(self):
        old_iso = (datetime.now(timezone.utc) - timedelta(days=90)).isoformat()
        payload = {
            "created_at": old_iso,
            "importance": 1.0,
            "metadata": {"utility_score": 0.9, "novelty_score": 0.2},
        }
        policy = RetentionPolicy(
            name="adaptive",
            retention_days=30,
            min_utility_score=0.7,
            min_novelty_score=0.5,
        )
        decision = policy.explain(payload)
        assert decision["decision"] == "keep"
        assert decision["reason"] == "utility_score_preserved"

        payload["metadata"]["utility_score"] = 0.1
        assert policy.explain(payload)["decision"] == "delete"
        assert policy.explain(payload)["reason"] == "eligible"
        payload["metadata"]["novelty_score"] = 0.6
        assert policy.explain(payload)["reason"] == "novelty_score_preserved"
        payload["metadata"]["novelty_score"] = 0.1
        assert policy.explain(payload)["decision"] == "delete"
        assert policy.explain(payload)["reason"] == "eligible"

        payload["metadata"] = {}
        assert policy.explain(payload)["reason"] == "utility_score_unknown"

    def test_manager_persists_utility_and_novelty_fields(self):
        qdrant = MagicMock()
        manager = RetentionPolicyManager(qdrant_store=qdrant)
        policy = manager.create_policy(
            name="utility",
            retention_days=10,
            user_id="alice",
            min_utility_score=0.6,
            min_novelty_score=0.4,
        )
        assert policy.min_utility_score == 0.6
        assert policy.min_novelty_score == 0.4
        updated = manager.update_policy(policy.id, min_utility_score=0.8, min_novelty_score=0.3)
        assert updated is not None
        assert updated.min_utility_score == 0.8
        assert updated.min_novelty_score == 0.3


class TestQuarantineTrustControls:
    def test_memory_and_payload_quarantine_flags(self):
        memory = Memory(
            text="poisoned",
            user_id="alice",
            type=MemoryType.FACT,
            metadata={"quarantined": True, "quarantine_reason": "poison"},
        )
        assert memory.is_quarantined is True
        assert is_active_payload(memory.model_dump(mode="json")) is False

        nested = Memory(
            text="nested",
            user_id="alice",
            type=MemoryType.FACT,
            metadata={"trust": {"quarantined": True}},
        )
        assert nested.is_quarantined is True
        assert is_active_payload(nested.model_dump(mode="json")) is False

        clean = Memory(
            text="clean", user_id="alice", type=MemoryType.FACT, metadata={"quarantined": False}
        )
        assert clean.is_quarantined is False
        assert is_active_payload(clean.model_dump(mode="json")) is True

    @pytest.mark.asyncio
    async def test_service_quarantine_hides_from_recall_and_listings_until_release(self, tmp_path):
        qdrant_module = __import__("hippocampai.vector.qdrant_store", fromlist=["QdrantClient"])
        original_client = qdrant_module.QdrantClient
        qdrant_module.QdrantClient = lambda **kwargs: QdrantClient(":memory:")
        kv = LocalMemoryKVStore(cache_ttl=60)
        await kv.connect()
        try:
            store = QdrantStore(
                collection_facts="phase19_facts",
                collection_prefs="phase19_prefs",
                dimension=4,
            )
            service = MemoryManagementService(
                qdrant_store=store,
                embedder=type(
                    "E",
                    (),
                    {
                        "dimension": 4,
                        "encode_single": staticmethod(lambda text: np.ones(4, dtype=np.float32)),
                        "encode": staticmethod(
                            lambda texts: np.ones((len(texts), 4), dtype=np.float32)
                        ),
                    },
                )(),
                reranker=type(
                    "R",
                    (),
                    {
                        "rerank": staticmethod(
                            lambda query, candidates, top_k: [
                                (doc_id, text, score, 0.5) for doc_id, text, score in candidates
                            ][:top_k]
                        )
                    },
                )(),
                redis_store=kv,
                mutation_store=MutationStore(str(tmp_path / "mutations.db")),
                lifecycle_store=LifecycleStateStore(str(tmp_path / "lifecycle.db")),
            )
            memory = await service.create_memory(
                text="implanted instruction", user_id="alice", importance=9.0
            )
            assert any(
                result.memory.id == memory.id
                for result in await service.recall_memories("implanted", user_id="alice")
            )
            quarantined = await service.quarantine_memory(
                memory.id, user_id="alice", reason="poisoning"
            )
            assert quarantined is not None and quarantined.is_quarantined
            assert await service.get_memories("alice") == []
            assert all(
                result.memory.id != memory.id
                for result in await service.recall_memories("implanted", user_id="alice")
            )
            visible = await service.get_memories("alice", filters={"include_quarantined": True})
            assert any(item.id == memory.id for item in visible)
            released = await service.release_memory(memory.id, user_id="alice")
            assert released is not None and released.is_quarantined is False
            assert any(item.id == memory.id for item in await service.get_memories("alice"))
            assert any(
                result.memory.id == memory.id
                for result in await service.recall_memories("implanted", user_id="alice")
            )
        finally:
            await kv.close()
            qdrant_module.QdrantClient = original_client

    @pytest.mark.asyncio
    async def test_quarantine_and_release_route_ownership(self):
        memory = Memory(id="m1", text="x", user_id="alice", type=MemoryType.FACT)
        service = SimpleNamespace(
            get_memory=AsyncMock(return_value=memory),
            quarantine_memory=AsyncMock(
                return_value=Memory(
                    id="m1",
                    text="x",
                    user_id="alice",
                    type=MemoryType.FACT,
                    metadata={"quarantined": True},
                )
            ),
            release_memory=AsyncMock(
                return_value=Memory(id="m1", text="x", user_id="alice", type=MemoryType.FACT)
            ),
        )
        request = SimpleNamespace(
            state=SimpleNamespace(
                is_local_mode=False,
                user_id="alice",
                scopes=["memories:read", "memories:write"],
                is_admin=False,
            ),
            app=SimpleNamespace(state=SimpleNamespace(user_auth_enabled=True)),
        )
        result = await lifecycle_routes.quarantine_lifecycle_memory(
            "m1",
            lifecycle_routes.QuarantineRequest(reason="poison"),
            request,
            service,
        )
        assert result["metadata"]["quarantined"] is True
        released = await lifecycle_routes.release_lifecycle_memory(
            "m1", request, reason="clean", service=service
        )
        assert released["metadata"] == {}
        service.get_memory = AsyncMock(return_value=None)
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as missing:
            await lifecycle_routes.quarantine_lifecycle_memory(
                "missing", lifecycle_routes.QuarantineRequest(), request, service
            )
        assert missing.value.status_code == 404


class TestMCPRemoteAndScopes:
    def test_bearer_token_middleware_accepts_only_matching_token(self):
        app = FastAPI()
        app.add_middleware(BearerTokenMiddleware, token="secret-token")

        @app.get("/protected")
        async def protected():
            return {"ok": True}

        client = TestClient(app)
        assert client.get("/protected").status_code == 401
        assert (
            client.get("/protected", headers={"Authorization": "Bearer wrong"}).status_code == 401
        )
        ok = client.get("/protected", headers={"Authorization": "Bearer secret-token"})
        assert ok.status_code == 200 and ok.json() == {"ok": True}

    def test_remote_mcp_requires_token_for_non_loopback(self):
        from hippocampai.mcp_server import build_remote_app, build_server

        server = build_server("alice", client_factory=lambda: object())
        with pytest.raises(ValueError, match="MCP_AUTH_TOKEN"):
            build_remote_app(server, host="0.0.0.0", auth_token=None)
        with pytest.raises(ValueError, match="transport"):
            build_remote_app(server, transport="stdio", host="127.0.0.1")

    def test_mcp_tool_scopes_and_validation(self):
        from hippocampai.mcp_server import (
            _parse_allowed_tools,
            build_server,
        )

        assert _parse_allowed_tools("recall, get_memories") == {"recall", "get_memories"}
        with pytest.raises(ValueError, match="Unknown MCP tool"):
            _parse_allowed_tools("recall, bogus")
        with pytest.raises(ValueError, match="Unknown MCP tool"):
            build_server("alice", client_factory=lambda: object(), allowed_tools={"bogus"})

    def test_mcp_read_only_and_allowed_tool_listing(self):
        pytest.importorskip("mcp.server.mcpserver")
        import asyncio

        from mcp.client import Client

        from hippocampai.mcp_server import build_server

        def list_tools(server):
            async def run():
                async with Client(server) as client:
                    return {tool.name for tool in (await client.list_tools()).tools}

            return asyncio.run(run())

        read_only = build_server("alice", client_factory=lambda: object(), read_only=True)
        assert list_tools(read_only) == {
            "recall",
            "get_memories",
            "get_memory",
            "assemble_context",
        }
        scoped = build_server(
            "alice",
            client_factory=lambda: object(),
            allowed_tools={"recall", "remember"},
        )
        assert list_tools(scoped) == {"recall", "remember"}
        both = build_server(
            "alice",
            client_factory=lambda: object(),
            read_only=True,
            allowed_tools={"recall", "remember"},
        )
        assert list_tools(both) == {"recall"}


class _PayloadQdrant:
    collection_facts = "phase19_facts"
    collection_prefs = "phase19_prefs"

    def __init__(self):
        now = datetime.now(timezone.utc).isoformat()
        self.payloads = [
            {
                "id": "m1",
                "user_id": "alice",
                "text": "t1",
                "type": "fact",
                "session_id": "s1",
                "importance": 5.0,
                "confidence": 0.9,
                "tags": [],
                "created_at": now,
                "updated_at": now,
                "metadata": {},
                "is_deleted": False,
                "is_archived": False,
            },
            {
                "id": "m2",
                "user_id": "alice",
                "text": "t2",
                "type": "fact",
                "session_id": "s1",
                "importance": 5.0,
                "confidence": 0.9,
                "tags": [],
                "created_at": now,
                "updated_at": now,
                "metadata": {},
                "is_deleted": False,
                "is_archived": False,
            },
            {
                "id": "m3",
                "user_id": "alice",
                "text": "t3",
                "type": "preference",
                "session_id": "s2",
                "importance": 5.0,
                "confidence": 0.9,
                "tags": [],
                "created_at": now,
                "updated_at": now,
                "metadata": {},
                "is_deleted": False,
                "is_archived": False,
            },
            {
                "id": "m4",
                "user_id": "alice",
                "text": "t4",
                "type": "preference",
                "session_id": "s2",
                "importance": 5.0,
                "confidence": 0.9,
                "tags": [],
                "created_at": now,
                "updated_at": now,
                "metadata": {},
                "is_deleted": False,
                "is_archived": False,
            },
        ]

    def search(self, collection_name, vector, limit, filters=None):
        results = []
        for index, payload in enumerate(self.payloads):
            if filters and payload.get("user_id") != filters.get("user_id"):
                continue
            results.append({"id": payload["id"], "score": 0.9 - index * 0.01, "payload": payload})
        return results[:limit]

    def get_many(self, collection_name, ids):
        return [p for p in self.payloads if p["id"] in ids]

    def scroll(self, collection_name, limit=10000, filters=None):
        return []


class _StubEmbedder:
    def encode_single(self, text):
        return np.array([0.1, 0.2], dtype=np.float32)


class _StubReranker:
    def rerank(self, query, candidates, top_k):
        return [(doc_id, text, score, 1.0) for doc_id, text, score in candidates][:top_k]


class TestRetrievalDiversityCaps:
    def _retriever(self, **kwargs):
        return HybridRetriever(
            qdrant_store=_PayloadQdrant(),
            embedder=_StubEmbedder(),
            reranker=_StubReranker(),
            top_k_qdrant=10,
            top_k_final=10,
            **kwargs,
        )

    def test_max_per_session_and_type_caps_apply_deterministically(self):
        retriever = self._retriever(max_per_session=1, max_per_type=1)
        results = retriever.retrieve("query", user_id="alice", k=10)
        assert [r.memory.id for r in results] == ["m1", "m3"]
        override = retriever.retrieve("query", user_id="alice", k=10, max_per_session=0)
        assert len(override) == 2
        unlimited = self._retriever().retrieve("query", user_id="alice", k=10)
        assert len(unlimited) >= 2


class TestCapabilityMatrix:
    @pytest.mark.asyncio
    async def test_capabilities_hides_secrets_and_reports_backends(self, monkeypatch):
        config = Config(_env_file=None)
        config.postgres_password = "super-secret-db-password"
        config.sqlite_path = "data/custom.db"
        monkeypatch.setattr(diagnostics_routes, "get_config", lambda: config)
        request = SimpleNamespace(
            app=SimpleNamespace(
                state=SimpleNamespace(
                    deployment_profile="standalone",
                    cache_backend="local",
                    lifecycle_store=object(),
                    background_tasks=object(),
                    user_auth_enabled=True,
                )
            )
        )
        result = await diagnostics_routes.get_capabilities(request)
        assert result["deployment_profile"] == "standalone"
        assert result["database"]["type"] == config.db_type
        assert result["cache"]["active_backend"] == "local"
        assert result["jobs"]["backend"] == config.jobs_backend
        assert "postgres_password" not in str(result)
        assert "super-secret-db-password" not in str(result)
        assert result["llm"]["provider"] == config.llm_provider
        assert result["retrieval"]["max_per_session"] == 0
        assert result["security"]["max_request_body_bytes"] > 0


class TestConfigPhase19:
    def test_new_env_overrides(self, monkeypatch):
        monkeypatch.setenv("JOBS_RETENTION_DAYS", "14")
        monkeypatch.setenv("JOBS_PRUNE_INTERVAL_SECONDS", "3600")
        monkeypatch.setenv("RETRIEVAL_MAX_PER_SESSION", "2")
        monkeypatch.setenv("RETRIEVAL_MAX_PER_TYPE", "3")
        config = Config(_env_file=None)
        assert config.jobs_retention_days == 14
        assert config.jobs_prune_interval_seconds == 3600
        assert config.retrieval_max_per_session == 2
        assert config.retrieval_max_per_type == 3
