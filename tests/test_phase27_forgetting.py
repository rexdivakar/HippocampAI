"""Phase 27 tests: verifiable forgetting, staged deletion, modes, provenance index and retention safety."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import uuid
import zlib
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import pytest_asyncio
from qdrant_client import QdrantClient

from hippocampai.api import consistency_routes
from hippocampai.client import MemoryClient
from hippocampai.config import Config
from hippocampai.consistency import (
    DeletionMode,
    DeletionWorkflowError,
    DeletionWorkflowStore,
    LifecycleStateStore,
    MemoryMutationCoordinator,
    MutationStore,
)
from hippocampai.feedback.feedback_manager import FeedbackType
from hippocampai.portability.exporter import MemoryExporter
from hippocampai.portability.formats import ExportFormat, ExportOptions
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


@asynccontextmanager
async def _dummy_lock():
    class _Held:
        def ensure_held(self):
            return None

    yield _Held()


@pytest.fixture
def client(tmp_path, monkeypatch):
    from hippocampai.telemetry import get_telemetry

    monkeypatch.setattr(
        "hippocampai.vector.qdrant_store.QdrantClient",
        lambda **kwargs: QdrantClient(":memory:"),
    )
    monkeypatch.setattr("hippocampai.client.get_embedder", lambda **kwargs: WordEmbedder())
    monkeypatch.setattr("hippocampai.client.Reranker", WordReranker)
    token = uuid.uuid4().hex[:8]
    config = Config(_env_file=None)
    config.llm_provider = "none"
    config.allow_cloud = False
    config.embed_dimension = DIMENSION
    config.collection_facts = f"phase27_facts_{token}"
    config.collection_prefs = f"phase27_prefs_{token}"
    config.collection_sessions = f"phase27_sessions_{token}"
    config.graph_persistence_path = str(tmp_path / "graph.json")
    config.sqlite_path = str(tmp_path / "auth.db")
    config.jobs_sqlite_path = str(tmp_path / "jobs.db")
    config.enable_truth_maintenance = True
    config.enable_scheduler = False
    config.enable_background_tasks = False
    config.enable_triggers = False
    config.enable_conflict_resolution = False
    telemetry = get_telemetry(enabled=True)
    telemetry.traces.clear()
    telemetry.llm_invocations.clear()
    memory_client = MemoryClient(config=config, enable_telemetry=True)
    yield memory_client
    telemetry.traces.clear()


@pytest_asyncio.fixture
async def service_harness(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "hippocampai.vector.qdrant_store.QdrantClient",
        lambda **kwargs: QdrantClient(":memory:"),
    )
    token = uuid.uuid4().hex[:10]
    qdrant = QdrantStore(
        url="http://127.0.0.1:6333",
        api_key="unused",
        collection_facts=f"phase27_service_facts_{token}",
        collection_prefs=f"phase27_service_prefs_{token}",
        dimension=DIMENSION,
    )
    qdrant.write_lock = lambda user_id: _dummy_lock()
    db_path = str(tmp_path / "service_auth.db")
    mutation_store = MutationStore(db_path)
    lifecycle_store = LifecycleStateStore(db_path)
    kv = LocalMemoryKVStore(cache_ttl=60)
    await kv.connect()
    service = MemoryManagementService(
        qdrant_store=qdrant,
        embedder=WordEmbedder(),
        reranker=WordReranker(),
        redis_store=kv,
        mutation_store=mutation_store,
        lifecycle_store=lifecycle_store,
        enable_conflict_resolution=False,
    )
    yield service, qdrant, mutation_store, lifecycle_store, kv, db_path
    await kv.close()


def _sqlite_contains(path: str, needle: str) -> list[tuple[str, str]]:
    conn = sqlite3.connect(path)
    found: list[tuple[str, str]] = []
    try:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        ]
        for table in tables:
            columns = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
            for column in columns:
                try:
                    count = conn.execute(
                        f"SELECT COUNT(*) FROM {table} WHERE CAST({column} AS TEXT) LIKE ? ESCAPE '\\'",
                        (f"%{needle}%",),
                    ).fetchone()[0]
                except sqlite3.Error:
                    continue
                if count:
                    found.append((table, column))
    finally:
        conn.close()
    return found


class TestHardForgettingCanary:
    def test_client_hard_forget_scrubs_all_live_layers_and_preserves_audit(self, client, tmp_path):
        canary = f"CANARY-{uuid.uuid4().hex}"
        session = client.session_manager.create_session(user_id="alice", title="Secret session")
        parent = client.remember(
            f"Alice stores secret {canary} alpha",
            user_id="alice",
            session_id=session.id,
            type="fact",
            importance=7.0,
        )
        updated = client.update_memory(
            parent.id, text=f"Alice stores secret {canary} beta", metadata={"secret": canary}
        )
        assert updated is not None
        client.feedback_manager.record_feedback(parent.id, "alice", FeedbackType.RELEVANT, "tea")
        assert client.truth_maintenance is not None
        child = client.remember("Derived summary memory", user_id="alice", type="summary")
        client.track_memory_provenance(child, source="inference", parent_ids=[parent.id])
        assert client._get_provenance_index().children_of("alice", parent.id) == [child.id]

        # Create an external export and a queued job containing the canary.
        export_path = tmp_path / "export.json"
        export_stats = MemoryExporter(client).export_json(
            str(export_path),
            user_id="alice",
            options=ExportOptions(format=ExportFormat.JSON, compress=False),
        )
        assert export_stats.exported_memories >= 1, export_stats.errors
        assert canary in export_path.read_text()

        conn = sqlite3.connect(str(client.config.jobs_sqlite_path))
        conn.execute(
            """
            CREATE TABLE background_jobs (
                id TEXT PRIMARY KEY, job_key TEXT, job_type TEXT, payload TEXT,
                status TEXT, priority INTEGER, run_at TEXT, interval_seconds INTEGER,
                attempts INTEGER, max_retries INTEGER, enabled INTEGER, result TEXT,
                last_error TEXT, created_at TEXT, updated_at TEXT, started_at TEXT,
                completed_at TEXT, lease_owner TEXT, lease_expires_at TEXT,
                fencing_token INTEGER DEFAULT 0
            )
            """
        )
        conn.execute(
            "INSERT INTO background_jobs (id, job_type, payload, status, priority, run_at, "
            "interval_seconds, attempts, max_retries, enabled, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, 0, ?, 0, 0, 3, 1, ?, ?)",
            (
                "job-1",
                "consolidate",
                json.dumps({"memory_id": parent.id, "text": f"job {canary}"}),
                "pending",
                datetime.now(timezone.utc).isoformat(),
                datetime.now(timezone.utc).isoformat(),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()
        conn.close()

        # Telemetry recall trace references query text.
        client.recall(f"Alice secret {canary}", user_id="alice", k=5)
        session_update = client.session_manager.update_session(
            session.id, summary=f"summary {canary}"
        )
        assert session_update is not None

        deleted = client.forget_memory(parent.id, user_id="alice", purge_snapshots=False)
        assert deleted is True

        status = client.get_deletion_status(parent.id)
        assert status is not None
        assert status["status"] == "completed" and status["verified"] is True
        assert all(stage["status"] == "completed" for stage in status["stages"].values())
        assert status["backup_implications"]["immutable_backup_limitation"] is True
        assert status["backup_implications"]["external_export_limitation"] is True

        tombstone = client.mutation_coordinator.get_tombstone(parent.id)
        assert tombstone is not None and tombstone.metadata.get("content_scrubbed") is True
        assert "secret" not in json.dumps(tombstone.metadata)
        assert client.get_memory(parent.id) is None
        remaining_memories = client.get_memories("alice")
        assert [m.id for m in remaining_memories] == [child.id]
        assert client.kv_store.get_memory(parent.id) is None

        child_now = client.get_memory(child.id)
        assert child_now is not None
        assert parent.id not in json.dumps(child_now.metadata)
        assert client._get_provenance_index().children_of("alice", parent.id) == []
        assert client.feedback_manager.get_feedback_events(parent.id, user_id="alice") == []
        assert client.truth_maintenance.get_belief_by_memory(parent.id) is None
        assert client.version_control.get_version_history(parent.id) == []
        assert parent.id not in client.graph.graph
        refreshed_session = client.session_manager.get_session(session.id)
        assert refreshed_session is not None and refreshed_session.summary is None
        assert canary not in json.dumps(
            {
                "traces": client.telemetry.traces,
                "invocations": client.telemetry.llm_invocations,
            },
            default=str,
        )

        # Durable storage layers: mutation/batch/tombstone, committed snapshots, lifecycle state.
        store = client.mutation_coordinator.store
        assert not any(store.find_content_references(canary, user_id="alice").values())
        assert client.lifecycle_store.find_content_references(canary, user_id="alice") == 0
        assert _sqlite_contains(str(client.config.sqlite_path), canary) == []
        assert _sqlite_contains(str(client.config.jobs_sqlite_path), canary) == []

        # Qdrant payloads (all collections) and graph no longer contain the canary.
        for collection in (
            client.config.collection_facts,
            client.config.collection_prefs,
            client.config.collection_sessions,
        ):
            points = client.qdrant.scroll_all(collection, page_size=100)
            assert canary not in json.dumps(points, default=str)
        graph_blob = json.dumps(
            {
                "nodes": list(client.graph.graph.nodes(data=True)),
                "edges": list(client.graph.graph.edges(data=True)),
            },
            default=str,
        )
        assert canary not in graph_blob

        # Registered external export was scrubbed too.
        assert canary not in export_path.read_text()
        assert not any(store.find_content_references(canary).values())

    @pytest.mark.asyncio
    async def test_service_hard_forget_scrubs_cache_query_keys_and_durable_state(
        self, service_harness
    ):
        service, qdrant, mutation_store, lifecycle_store, kv, db_path = service_harness
        canary = f"SERVICE-CANARY-{uuid.uuid4().hex}"
        memory = await service.create_memory(
            text=f"User private token {canary}", user_id="alice", memory_type="fact"
        )
        await service.update_memory(memory.id, text=f"User private token {canary} revised")
        recalled = await service.recall_memories(f"private token {canary}", user_id="alice", k=5)
        assert recalled
        assert any(
            str(key).startswith("hippocampai:query_cache_keys:alice")
            for key in await kv.store.keys("*")
        )
        assert await kv.get_memory(memory.id) is not None

        deleted = await service.forget_memory(memory.id, user_id="alice", purge_snapshots=False)
        assert deleted is True
        status = service.get_deletion_status(memory.id)
        assert status is not None and status["status"] == "completed" and status["verified"]
        assert await service.get_memory(memory.id, track_access=False) is None
        assert await kv.get_memory(memory.id) is None
        remaining_keys = await kv.store.keys("*")
        assert not any(
            key.startswith("hippocampai:query_cache_keys:alice") for key in remaining_keys
        )
        for key in remaining_keys:
            value = await kv.store.get(key)
            assert canary not in json.dumps(value, default=str)
        assert not any(mutation_store.find_content_references(canary, user_id="alice").values())
        assert lifecycle_store.find_content_references(canary, user_id="alice") == 0
        assert _sqlite_contains(db_path, canary) == []
        tombstone = service.mutation_coordinator.get_tombstone(memory.id)
        assert tombstone is not None and tombstone.metadata.get("content_scrubbed") is True


class TestDeletionModesAndWorkflow:
    @pytest.mark.asyncio
    async def test_modes_are_separate_and_soft_delete_is_restorable(self, service_harness):
        service, qdrant, mutation_store, lifecycle_store, kv, _ = service_harness
        memory = await service.create_memory(
            text="Alice mode separation fact", user_id="alice", memory_type="fact"
        )
        assert await service.soft_delete_memory(memory.id, "alice") is True
        assert mutation_store.is_tombstoned(memory.id) is False
        assert await service.get_memory(memory.id, track_access=False) is None
        assert await service.get_memories("alice") == []
        assert await service.restore_soft_deleted_memory(memory.id, "alice") is True
        restored = await service.get_memory(memory.id, track_access=False)
        assert restored is not None and restored.text == "Alice mode separation fact"
        assert mutation_store.is_tombstoned(memory.id) is False

        assert await service.retract_memory(memory.id, "alice", "user_retraction") is True
        assert mutation_store.is_tombstoned(memory.id) is False
        assert await service.get_memory(memory.id, track_access=False) is None
        assert await service.get_memories("alice") == []
        point = qdrant.get(
            memory.collection_name(qdrant.collection_facts, qdrant.collection_prefs),
            memory.id,
        )
        assert point is not None and point["payload"]["metadata"]["retracted"] is True
        assert await service.restore_soft_deleted_memory(memory.id, "alice") is False

        quarantine_memory = await service.create_memory(
            text="Unverified quarantined claim", user_id="alice", memory_type="fact"
        )
        await service.quarantine_memory(quarantine_memory.id, user_id="alice", reason="untrusted")
        assert mutation_store.is_tombstoned(quarantine_memory.id) is False
        assert await service.get_memories("alice") == []

        expired = await service.create_memory(
            text="Expired memory record", user_id="alice", memory_type="fact"
        )
        assert await service.delete_memory(expired.id, reason="expired") is True
        tomb = mutation_store.get_tombstone(expired.id)
        assert tomb is not None and tomb.reason == "expired"
        expired_status = service.get_deletion_status(expired.id)
        assert (
            expired_status is not None and expired_status["mode"] == DeletionMode.EXPIRATION.value
        )

        forgotten = await service.create_memory(
            text="Hard forgotten record", user_id="alice", memory_type="fact"
        )
        assert await service.forget_memory(forgotten.id, user_id="alice", purge_snapshots=False)
        assert mutation_store.is_tombstoned(forgotten.id)
        assert await service.restore_soft_deleted_memory(forgotten.id, "alice") is False

    def _workflow_handlers(self, fail_vector: bool, calls: list[str]):
        def stage(name: str):
            def handler():
                calls.append(name)
                if name == "vector_deleted" and fail_vector:
                    raise RuntimeError("injected qdrant outage")
                return {"stage": name, "ok": True}

            return handler

        return {
            "visibility_revoked": stage("visibility_revoked"),
            "vector_deleted": stage("vector_deleted"),
            "lexical_index_deleted": stage("lexical_index_deleted"),
            "lifecycle_artifacts_cleaned": stage("lifecycle_artifacts_cleaned"),
            "mutation_snapshots_scrubbed": stage("mutation_snapshots_scrubbed"),
            "cache_invalidated": stage("cache_invalidated"),
            "backup_implications_recorded": stage("backup_implications_recorded"),
            "verified": stage("verified"),
        }

    def test_staged_workflow_is_retryable_idempotent_and_restart_safe(self, tmp_path):
        db_path = str(tmp_path / "workflow.db")
        workflows = DeletionWorkflowStore(LifecycleStateStore(db_path))
        calls: list[str] = []
        with pytest.raises(DeletionWorkflowError) as exc:
            workflows.run(
                "m1",
                user_id="alice",
                mode=DeletionMode.HARD_FORGET,
                handlers=self._workflow_handlers(True, calls),
                backup_implications={"immutable_backup_limitation": True},
            )
        assert exc.value.stage == "vector_deleted"
        failed_state = workflows.status("m1")
        assert failed_state is not None
        assert failed_state["stages"]["visibility_revoked"]["status"] == "completed"
        assert failed_state["stages"]["vector_deleted"]["status"] == "failed"
        assert failed_state["stages"]["vector_deleted"]["attempts"] == 1
        assert failed_state["backup_implications"]["immutable_backup_limitation"] is True
        assert calls == ["visibility_revoked", "vector_deleted"]

        # Restart: a fresh store instance resumes from the failed stage only.
        resumed_calls: list[str] = []
        resumed = DeletionWorkflowStore(LifecycleStateStore(db_path)).run(
            "m1",
            user_id="alice",
            mode=DeletionMode.HARD_FORGET,
            handlers=self._workflow_handlers(False, resumed_calls),
        )
        assert resumed["status"] == "completed" and resumed["verified"] is True
        assert "visibility_revoked" not in resumed_calls
        assert resumed_calls[0] == "vector_deleted"
        assert len(resumed_calls) == 7
        assert all(stage["status"] == "completed" for stage in resumed["stages"].values())

    @pytest.mark.asyncio
    async def test_indexed_reverse_provenance_scrub_avoids_corpus_scan(self, service_harness):
        service, qdrant, mutation_store, lifecycle_store, kv, _ = service_harness
        parent = await service.create_memory(
            text="Parent source memory", user_id="alice", memory_type="fact"
        )
        child = await service.create_memory(
            text="Child derived memory",
            user_id="alice",
            memory_type="summary",
            metadata={"parent_memory_ids": [parent.id]},
        )
        assert service._get_provenance_index().children_of("alice", parent.id) == [child.id]

        def forbidden_scan(*args, **kwargs):
            raise AssertionError("full-corpus provenance scan must not run when indexed")

        service.qdrant.scroll_all = forbidden_scan
        updated = service.scrub_provenance_references("alice", parent.id)
        assert updated == 1
        child_collection = child.collection_name(qdrant.collection_facts, qdrant.collection_prefs)
        child_point = qdrant.get(child_collection, child.id)
        assert child_point is not None
        assert parent.id not in json.dumps(child_point["payload"].get("metadata", {}))


class TestOrphanPaginationPrivacyAndRetention:
    def test_complete_paginated_orphan_reconciliation(self):
        class PagedQdrant:
            collection_facts = "facts"
            collection_prefs = "prefs"

            def __init__(self):
                self.calls: list[tuple[str, int]] = []
                self.deleted: dict[str, list[str]] = {}
                self.facts = [
                    {"id": f"f-{i}", "payload": {"user_id": "alice"}} for i in range(1500)
                ]
                self.prefs = [
                    {"id": f"p-{i}", "payload": {"user_id": "alice"}} for i in range(1200)
                ]

            def scroll_all(self, collection_name, filters=None, page_size=1000):
                self.calls.append((collection_name, page_size))
                return self.facts if collection_name == "facts" else self.prefs

            def scroll(self, *args, **kwargs):
                raise AssertionError("single-page scroll must not be used for real stores")

            def delete(self, collection_name, ids):
                self.deleted[collection_name] = list(ids)

        store = MutationStore.__new__(MutationStore)
        # Use a lightweight coordinator-like wrapper over an in-memory tombstone set.
        store.get_tombstone_ids = lambda user_id=None: {
            *(f"f-{i}" for i in range(0, 1500, 2)),
            *(f"p-{i}" for i in range(0, 1200, 3)),
        }
        coordinator = MemoryMutationCoordinator(store)
        qdrant = PagedQdrant()
        orphans = coordinator.detect_orphans(qdrant, user_id="alice")
        assert len(orphans) == 750 + 400
        assert ("facts", 1000) in qdrant.calls and ("prefs", 1000) in qdrant.calls
        result = coordinator.purge_orphans(qdrant, user_id="alice")
        assert result["orphans_found"] == 1150 and result["orphans_deleted"] == 1150

    def test_admin_diagnostics_never_expose_operation_results(self):
        service = type(
            "FakeService",
            (),
            {
                "list_consistency_operations": lambda self, **kwargs: [
                    {
                        "operation_id": "op-1",
                        "status": "completed",
                        "payload": {"memory": {"text": "TOP-SECRET"}},
                        "result": {"text": "TOP-SECRET-RESULT"},
                    }
                ]
            },
        )()
        rows = asyncio.run(consistency_routes.list_operations(service=service))
        assert rows == [{"operation_id": "op-1", "status": "completed"}]
        assert "TOP-SECRET" not in json.dumps(rows)

    def test_tombstone_pruning_requires_scrubbed_content_and_no_pending_replay(self, tmp_path):
        store = MutationStore(str(tmp_path / "retention.db"))
        now = datetime.now(timezone.utc)
        old = (now - timedelta(days=45)).isoformat()
        store.add_tombstone("m1", "alice", "deleted")
        record, _ = store.begin_operation(
            user_id="alice", memory_id="m2", operation="delete", payload={"collection": "facts"}
        )
        store.add_tombstone("m2", "alice", "deleted")
        store.set_tombstone_metadata("m1", {"content_scrubbed": True})
        store.set_tombstone_metadata("m2", {"content_scrubbed": True})
        conn = sqlite3.connect(str(tmp_path / "retention.db"))
        conn.execute(
            "UPDATE memory_tombstones SET deleted_at = ? WHERE memory_id IN ('m1','m2')",
            (old,),
        )
        conn.commit()
        conn.close()
        # m1 has no durable mutation rows -> safe to prune explicitly. m2 has a pending
        # delete operation reserved for replay -> must be retained.
        assert store.prune_tombstones(older_than_days=30, now=now) == 1
        assert store.get_tombstone("m1") is None
        assert store.get_tombstone("m2") is not None
        assert record.status == "pending"
