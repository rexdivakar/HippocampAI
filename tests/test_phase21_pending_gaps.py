"""Phase 21 pending-gap tests: forgetting completeness, API contracts and retrieval."""

from __future__ import annotations

import csv
import gzip
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hippocampai.api import async_app
from hippocampai.api.middleware import AuthMiddleware
from hippocampai.api.tenant_scope import require_query_user
from hippocampai.audit import AuditAction, AuditLogger
from hippocampai.client import MemoryClient
from hippocampai.config import Config
from hippocampai.deployment import cleanup_metadata_backups
from hippocampai.deployment import cli as deployment_cli
from hippocampai.models.search import SearchMode
from hippocampai.pipeline.provenance_tracker import ProvenanceTracker
from hippocampai.portability.exporter import MemoryExporter
from hippocampai.portability.formats import ExportFormat, ImportOptions
from hippocampai.portability.importer import MemoryImporter
from hippocampai.retrieval.retriever import HybridRetriever
from hippocampai.services.memory_service import MemoryManagementService
from hippocampai.storage.bitemporal_store import BiTemporalStore
from hippocampai.telemetry import LLMInvocation, MemoryTelemetry, OperationType
from hippocampai.vector.qdrant_store import QdrantStore

pytestmark = pytest.mark.unit


class TestTelemetryForgetting:
    def test_forget_memory_removes_and_scrubs_nested_trace_and_invocation_refs(self):
        telemetry = MemoryTelemetry()
        t1 = telemetry.start_trace(OperationType.REMEMBER, "alice", memory_id="mem-1")
        telemetry.add_event(t1, "write", memory_id="mem-1")
        t2 = telemetry.start_trace(OperationType.REMEMBER, "alice")
        telemetry.add_event(t2, "write", nested={"ref": "prefix mem-1 suffix"})
        t3 = telemetry.start_trace(OperationType.REMEMBER, "alice", memory_id="mem-2")
        telemetry.end_trace(t3, result={"memory_id": "mem-2"})

        v1 = LLMInvocation(
            invocation_id="inv-1",
            trace_id="trace-1",
            request_id="req-1",
            provider="test",
            requested_model="model",
            operation="extract",
            start_time=datetime.now(timezone.utc),
            metadata={"memory": {"id": "mem-1"}},
        )
        v2 = LLMInvocation(
            invocation_id="inv-2",
            trace_id="trace-2",
            request_id="req-2",
            provider="test",
            requested_model="model",
            operation="extract",
            start_time=datetime.now(timezone.utc),
            metadata={"memory_id": "mem-2"},
        )
        telemetry.llm_invocations = {"inv-1": v1, "inv-2": v2}

        result = telemetry.forget_memory("mem-1")

        assert result == {"traces_removed": 2, "invocations_removed": 1}
        assert set(telemetry.traces) == {t3}
        assert set(telemetry.llm_invocations) == {"inv-2"}

    def test_forget_user_removes_attributed_traces_and_invocations_only(self):
        telemetry = MemoryTelemetry()
        telemetry.start_trace(OperationType.REMEMBER, "alice")
        t_bob = telemetry.start_trace(OperationType.REMEMBER, "bob")
        inv_alice = LLMInvocation(
            invocation_id="i-alice",
            trace_id="t",
            request_id="r1",
            provider="p",
            requested_model="m",
            operation="op",
            start_time=datetime.now(timezone.utc),
            user_id="alice",
        )
        inv_bob = LLMInvocation(
            invocation_id="i-bob",
            trace_id="t",
            request_id="r2",
            provider="p",
            requested_model="m",
            operation="op",
            start_time=datetime.now(timezone.utc),
            user_id="bob",
        )
        telemetry.llm_invocations = {"i-alice": inv_alice, "i-bob": inv_bob}

        result = telemetry.forget_user("alice")

        assert result == {"traces_removed": 1, "invocations_removed": 1}
        assert set(telemetry.traces) == {t_bob}
        assert set(telemetry.llm_invocations) == {"i-bob"}
        assert telemetry.traces[t_bob].user_id == "bob"


class TestProvenanceForgetting:
    def test_scrub_forgotten_references_removes_lineage_and_transform_links(self):
        metadata = {
            "parent_memory_ids": ["m1", "m2"],
            "ancestor_memory_ids": ["m1", "m3"],
            "child_memory_ids": ["m4", "m1"],
            "lineage": {
                "memory_id": "m2",
                "parent_memory_ids": ["m1", "m2"],
                "ancestor_memory_ids": ["m1", "m5"],
                "child_memory_ids": ["m1"],
                "citations": [
                    {"source_id": "m1", "source_text": "secret"},
                    {"source_id": "doc-1", "source_text": "keep"},
                ],
                "transformations": [
                    {
                        "parent_memory_ids": ["m1", "m2"],
                        "parent_ids": ["m1"],
                        "description": "derived",
                    }
                ],
            },
        }

        changed = ProvenanceTracker.scrub_forgotten_references(metadata, ["m1"])

        assert changed is True
        assert metadata["parent_memory_ids"] == ["m2"]
        assert metadata["ancestor_memory_ids"] == ["m3"]
        assert metadata["child_memory_ids"] == ["m4"]
        lineage = metadata["lineage"]
        assert lineage["parent_memory_ids"] == ["m2"]
        assert lineage["ancestor_memory_ids"] == ["m5"]
        assert lineage["child_memory_ids"] == []
        assert lineage["citations"] == [{"source_id": "doc-1", "source_text": "keep"}]
        assert lineage["transformations"][0]["parent_memory_ids"] == ["m2"]
        assert lineage["transformations"][0]["parent_ids"] == []

    def test_client_and_service_scrub_provenance_references_in_qdrant(self):
        class FakeQdrant:
            collection_facts = "facts"
            collection_prefs = "prefs"

            def __init__(self):
                self.updates: list[tuple[str, str, dict]] = []
                self.points = {
                    "facts": [
                        {
                            "id": "m2",
                            "payload": {
                                "metadata": {
                                    "parent_memory_ids": ["m1", "m3"],
                                    "lineage": {"parent_memory_ids": ["m1"]},
                                }
                            },
                        },
                        {
                            "id": "m4",
                            "payload": {"metadata": {"parent_memory_ids": ["m3"]}},
                        },
                    ],
                    "prefs": [],
                }

            def scroll_all(self, collection_name, filters=None, page_size=1000):
                return list(self.points[collection_name])

            def update(self, collection_name, id, payload):
                self.updates.append((collection_name, id, payload))
                return True

        qdrant = FakeQdrant()
        service = object.__new__(MemoryManagementService)
        service.qdrant = qdrant
        assert service.scrub_provenance_references("alice", "m1") == 1
        assert qdrant.updates[0][1] == "m2"
        assert qdrant.updates[0][2]["metadata"]["parent_memory_ids"] == ["m3"]
        assert qdrant.updates[0][2]["metadata"]["lineage"]["parent_memory_ids"] == []

        qdrant2 = FakeQdrant()
        client = object.__new__(MemoryClient)
        client.qdrant = qdrant2
        client.provenance_tracker = ProvenanceTracker()
        client.config = SimpleNamespace(collection_facts="facts", collection_prefs="prefs")
        client.kv_store = SimpleNamespace(set_memory=lambda memory_id, payload: None)
        assert client._scrub_provenance_references("alice", "m1") == 1
        assert qdrant2.updates[0][1] == "m2"


class TestBiTemporalForgetting:
    def test_forget_memory_and_forget_user_delete_linked_facts_only(self):
        class FakeQdrant:
            def __init__(self):
                self.points = [
                    {
                        "id": "f1",
                        "payload": {
                            "user_id": "alice",
                            "metadata": {"memory_id": "m1"},
                            "source": "api",
                        },
                    },
                    {
                        "id": "f2",
                        "payload": {
                            "user_id": "alice",
                            "metadata": {"memory_ids": ["m2", "m1"]},
                            "source": "api",
                        },
                    },
                    {
                        "id": "f3",
                        "payload": {
                            "user_id": "alice",
                            "metadata": {"source_memory_id": "m1"},
                            "source": "api",
                        },
                    },
                    {
                        "id": "f4",
                        "payload": {
                            "user_id": "alice",
                            "metadata": {"source_memory_id": "m2"},
                            "source": "api",
                        },
                    },
                    {
                        "id": "f5",
                        "payload": {"user_id": "bob", "metadata": {}, "source": "api"},
                    },
                ]
                self.deleted: list[tuple[str, list[str]]] = []

            def scroll_all(self, collection_name, filters=None, page_size=1000):
                user_id = (filters or {}).get("user_id")
                return [
                    p
                    for p in self.points
                    if p["payload"].get("user_id") == user_id or user_id is None
                ]

            def delete(self, collection_name, ids):
                self.deleted.append((collection_name, list(ids)))
                return True

        qdrant = FakeQdrant()
        store = object.__new__(BiTemporalStore)
        store.qdrant = qdrant
        store.collection_name = "facts_bi"

        assert store.forget_memory("m1", user_id="alice") == 3
        assert qdrant.deleted[-1] == ("facts_bi", ["f1", "f2", "f3"])
        assert store.forget_user("bob") == 1
        assert qdrant.deleted[-1] == ("facts_bi", ["f5"])


class TestPortabilityForgettingAndRollback:
    def test_forget_from_export_redacts_json_jsonl_csv_and_parquet(self, tmp_path):
        exporter = MemoryExporter(None)  # type: ignore[arg-type]
        records = [
            {"id": "m1", "user_id": "alice", "text": "secret one"},
            {"id": "m2", "user_id": "bob", "text": "keep bob"},
            {"id": "m3", "user_id": "alice", "text": "secret two"},
        ]

        json_path = tmp_path / "export.json"
        json_path.write_text(
            json.dumps({"schema": exporter.EXPORT_SCHEMA, "total_records": 3, "memories": records}),
            encoding="utf-8",
        )
        assert exporter.forget_from_export(str(json_path), user_id="alice") == 2
        data = json.loads(json_path.read_text(encoding="utf-8"))
        assert data["total_records"] == 1
        assert data["memories"] == [records[1]]

        gz_path = tmp_path / "export.json.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8") as handle:
            json.dump(
                {
                    "schema": exporter.EXPORT_SCHEMA,
                    "total_records": 3,
                    "memories": records,
                },
                handle,
            )
        assert exporter.forget_from_export(str(gz_path), memory_ids=["m2"]) == 1
        with gzip.open(gz_path, "rt", encoding="utf-8") as handle:
            assert [m["id"] for m in json.load(handle)["memories"]] == ["m1", "m3"]

        jsonl_path = tmp_path / "export.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps({"schema": exporter.EXPORT_SCHEMA}) + "\n")
            for record in records:
                handle.write(json.dumps(record) + "\n")
        assert exporter.forget_from_export(str(jsonl_path), memory_ids=["m1", "m2"]) == 2
        lines = jsonl_path.read_text(encoding="utf-8").splitlines()
        assert "schema" in json.loads(lines[0])
        assert [json.loads(line)["id"] for line in lines[1:]] == ["m3"]

        csv_path = tmp_path / "export.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["id", "user_id", "text"])
            writer.writeheader()
            writer.writerows(records)
        assert exporter.forget_from_export(str(csv_path), user_id="alice") == 2
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            assert list(csv.DictReader(handle)) == [records[1]]

    def test_forget_from_export_redacts_parquet_when_available(self, tmp_path):
        pytest.importorskip("pyarrow")
        import pyarrow as pa
        import pyarrow.parquet as pq

        exporter = MemoryExporter(None)  # type: ignore[arg-type]
        records = [
            {"id": "m1", "user_id": "alice", "text": "secret one"},
            {"id": "m2", "user_id": "bob", "text": "keep bob"},
            {"id": "m3", "user_id": "alice", "text": "secret two"},
        ]
        parquet_path = tmp_path / "export.parquet"
        pq.write_table(pa.Table.from_pylist(records), parquet_path)
        assert exporter.forget_from_export(str(parquet_path), memory_ids=["m3"]) == 1
        assert pq.read_table(parquet_path).to_pylist() == [records[0], records[1]]

    def test_forget_from_export_rejects_bad_arguments(self, tmp_path):
        exporter = MemoryExporter(None)  # type: ignore[arg-type]
        path = tmp_path / "export.json"
        path.write_text(json.dumps({"memories": []}), encoding="utf-8")
        with pytest.raises(ValueError):
            exporter.forget_from_export(str(path))
        with pytest.raises(FileNotFoundError):
            exporter.forget_from_export(str(tmp_path / "missing.json"), user_id="alice")

    def test_importer_rollback_removes_records_created_before_failure(self, tmp_path):
        class FakeClient:
            def __init__(self):
                self.memories: dict[str, str] = {}
                self.deleted: list[tuple[str, Optional[str]]] = []

            def recall(self, *args, **kwargs):
                return []

            def remember(self, **kwargs):
                if kwargs["text"] == "boom":
                    raise RuntimeError("injected failure")
                memory_id = f"created-{len(self.memories) + 1}"
                self.memories[memory_id] = kwargs["text"]
                return SimpleNamespace(id=memory_id)

            def delete_memory(self, memory_id, user_id=None):
                self.memories.pop(memory_id, None)
                self.deleted.append((memory_id, user_id))
                return True

        path = tmp_path / "import.json"
        path.write_text(
            json.dumps(
                {
                    "schema": "hippocampai-memory-export",
                    "total_records": 2,
                    "memories": [
                        {
                            "id": "a",
                            "text": "first",
                            "user_id": "alice",
                            "type": "fact",
                            "importance": 5.0,
                            "confidence": 0.9,
                            "tags": [],
                            "created_at": datetime.now(timezone.utc).isoformat(),
                            "updated_at": datetime.now(timezone.utc).isoformat(),
                            "metadata": {},
                        },
                        {
                            "id": "b",
                            "text": "boom",
                            "user_id": "alice",
                            "type": "fact",
                            "importance": 5.0,
                            "confidence": 0.9,
                            "tags": [],
                            "created_at": datetime.now(timezone.utc).isoformat(),
                            "updated_at": datetime.now(timezone.utc).isoformat(),
                            "metadata": {},
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        client = FakeClient()
        importer = MemoryImporter(client)  # type: ignore[arg-type]
        stats = importer.import_json(
            str(path),
            options=ImportOptions(
                format=ExportFormat.JSON,
                preserve_ids=False,
                skip_duplicates=False,
                batch_size=1,
                rollback_on_error=True,
            ),
        )
        assert client.memories == {}
        assert len(client.deleted) == 1
        assert stats.imported_memories == 0
        assert stats.failed_memories == 1
        assert any("Rolled back 1 records" in error for error in stats.errors)

        client_partial = FakeClient()
        importer_partial = MemoryImporter(client_partial)  # type: ignore[arg-type]
        partial = importer_partial.import_json(
            str(path),
            options=ImportOptions(
                format=ExportFormat.JSON,
                preserve_ids=False,
                skip_duplicates=False,
                batch_size=1,
                rollback_on_error=False,
            ),
        )
        assert len(client_partial.memories) == 1
        assert partial.imported_memories == 1
        assert partial.failed_memories == 1


class TestSnapshotAndAuditCleanup:
    def test_purge_snapshots_and_forget_memory_snapshot_policy(self):
        class FakeSnapshots:
            collection_facts = "facts_coll"
            collection_prefs = "prefs_coll"

            def __init__(self):
                self.snapshots = {"facts_coll": ["s1", "s2"], "prefs_coll": []}
                self.deleted: list[tuple[str, str]] = []

            def list_snapshots(self, collection_name):
                return list(self.snapshots[collection_name])

            def delete_snapshot(self, collection_name, snapshot_name):
                self.deleted.append((collection_name, snapshot_name))
                return True

        client = object.__new__(MemoryClient)
        client.qdrant = FakeSnapshots()
        client.config = SimpleNamespace(
            collection_facts="facts_coll", collection_prefs="prefs_coll"
        )
        result = client.purge_snapshots()
        assert len(result["deleted"]) == 2
        assert client.qdrant.deleted == [("facts_coll", "s1"), ("facts_coll", "s2")]
        assert result["errors"] == []
        with pytest.raises(ValueError):
            client.purge_snapshots("invalid")

        calls: list[str] = []
        client.delete_memory = lambda memory_id, **kwargs: (
            calls.append(f"delete:{memory_id}") or True
        )
        client.purge_snapshots = lambda **kwargs: (
            calls.append("purge") or {"deleted": [], "errors": []}
        )
        assert client.forget_memory("m1") is True
        assert calls == ["delete:m1", "purge"]
        calls.clear()
        assert client.forget_memory("m2", purge_snapshots=False) is True
        assert calls == ["delete:m2"]

    def test_qdrant_store_snapshot_listing_and_delete(self):
        class FakeClient:
            def __init__(self):
                self.deleted: list[tuple[str, str]] = []

            def collection_exists(self, collection_name):
                return collection_name == "facts"

            def list_snapshots(self, collection_name):
                return [SimpleNamespace(name="snap-1"), {"name": "snap-2"}]

            def delete_snapshot(self, collection_name, snapshot_name):
                self.deleted.append((collection_name, snapshot_name))

        store = object.__new__(QdrantStore)
        store.client = FakeClient()
        assert store.list_snapshots("facts") == ["snap-1", "snap-2"]
        assert store.list_snapshots("missing") == []
        assert store.delete_snapshot("facts", "snap-1") is True
        assert store.client.deleted == [("facts", "snap-1")]
        assert store.delete_snapshot("facts", "") is False

    @pytest.mark.asyncio
    async def test_audit_logger_redacts_resource_content_in_memory_and_redis(self):
        audit = AuditLogger()
        await audit.log(
            action=AuditAction.MEMORY_CREATE,
            description="created secret text",
            resource_type="memory",
            resource_id="m1",
            old_value={"text": "old secret"},
            new_value={"text": "new secret"},
            metadata={"note": "secret"},
        )
        await audit.log(
            action=AuditAction.MEMORY_UPDATE,
            description="other resource",
            resource_type="memory",
            resource_id="m2",
            new_value={"text": "other"},
        )
        assert await audit.forget_resource("m1") == 1
        redacted, other = audit._events
        assert redacted.description == "[forgotten]"
        assert redacted.old_value is None
        assert redacted.new_value is None
        assert redacted.metadata == {"forgotten": True}
        assert redacted.action == AuditAction.MEMORY_CREATE
        assert other.description == "other resource"

        class FakeRedis:
            def __init__(self):
                self.data: dict[str, str] = {}
                self.zsets: dict[str, Any] = {}

            async def setex(self, key, ttl, value):
                self.data[key] = value

            async def zadd(self, key, mapping):
                self.zsets.setdefault(key, []).append(mapping)

            async def keys(self, pattern):
                return [key for key in self.data if key.startswith("audit:")]

            async def get(self, key):
                return self.data.get(key)

            async def ttl(self, key):
                return 3600

            async def set(self, key, value):
                self.data[key] = value

        redis = FakeRedis()
        redis_audit = AuditLogger(redis_client=redis)
        await redis_audit.log(
            action=AuditAction.MEMORY_CREATE,
            description="redis secret",
            resource_id="m1",
            new_value={"text": "secret"},
        )
        assert await redis_audit.forget_resource("m1") == 1
        stored = json.loads(next(iter(redis.data.values())))
        assert stored["description"] == "[forgotten]"
        assert stored["new_value"] is None
        assert stored["metadata"] == {"forgotten": True}


class TestBackupRetention:
    def test_cleanup_metadata_backups_keeps_newest_and_skips_unrelated_paths(self, tmp_path):
        root = tmp_path / "backups"
        root.mkdir()
        now = datetime.now(timezone.utc)
        ages = {"b0": 1, "b1": 3, "b2": 10, "b3": 40}
        for name, age in ages.items():
            backup = root / name
            backup.mkdir()
            (backup / "manifest.json").write_text(
                json.dumps(
                    {
                        "kind": "hippocampai-metadata-backup",
                        "created_at": (now - timedelta(days=age)).isoformat(),
                    }
                ),
                encoding="utf-8",
            )
        unrelated = root / "unrelated"
        unrelated.mkdir()
        (unrelated / "manifest.json").write_text(json.dumps({"kind": "other"}), encoding="utf-8")
        outside = tmp_path / "outside"
        outside.mkdir()
        link = root / "linked"
        link.symlink_to(outside)

        dry = cleanup_metadata_backups(root, max_backups=2, older_than_days=20, dry_run=True)
        assert sorted(Path(p).name for p in dry["deleted"]) == ["b2", "b3"]
        assert all((root / name).exists() for name in ages)

        result = cleanup_metadata_backups(root, max_backups=2, older_than_days=20)
        assert sorted(Path(p).name for p in result["deleted"]) == ["b2", "b3"]
        assert sorted(Path(p).name for p in result["kept"]) == ["b0", "b1"]
        assert (root / "b0").exists() and (root / "b1").exists()
        assert unrelated.exists() and link.exists() and outside.exists()
        with pytest.raises(ValueError):
            cleanup_metadata_backups(root, max_backups=-1)

        cli_root = tmp_path / "cli_backups"
        cli_root.mkdir()
        for name, age in {"old": 30, "new": 1}.items():
            backup = cli_root / name
            backup.mkdir()
            (backup / "manifest.json").write_text(
                json.dumps(
                    {
                        "kind": "hippocampai-metadata-backup",
                        "created_at": (now - timedelta(days=age)).isoformat(),
                    }
                ),
                encoding="utf-8",
            )
        assert (
            deployment_cli.main(["--json", "cleanup-backups", str(cli_root), "--max-backups", "1"])
            == 0
        )
        assert (cli_root / "new").exists() and not (cli_root / "old").exists()


class TestApiContractsAndRouteOwnership:
    def test_error_envelope_preserves_detail_and_pagination_offset(self, monkeypatch):
        monkeypatch.setenv("USER_AUTH_ENABLED", "false")
        monkeypatch.setenv("AUTH_ENABLED", "false")
        monkeypatch.setattr(async_app.app.state, "user_auth_enabled", False, raising=False)

        class FakeService:
            def __init__(self):
                self.kwargs: dict[str, Any] = {}

            async def get_memories(self, **kwargs):
                self.kwargs = kwargs
                return []

        fake = FakeService()
        async_app.app.dependency_overrides[async_app.get_service] = lambda: fake
        try:
            client = TestClient(async_app.app)
            missing = client.get("/definitely-not-a-route", headers={"X-Request-ID": "req-404"})
            assert missing.status_code == 404
            payload = missing.json()
            assert payload["detail"] == "Not Found"
            assert payload["error"] == "Not Found"
            assert payload["message"] == "Not Found"
            assert payload["request_id"] == "req-404"
            assert missing.headers["X-Request-ID"] == "req-404"

            invalid = client.post(
                "/v1/memories/query",
                json={"user_id": "alice", "limit": 0},
                headers={"X-Request-ID": "req-422"},
            )
            assert invalid.status_code == 422
            invalid_payload = invalid.json()
            assert invalid_payload["error"] == "Validation Error"
            assert invalid_payload["message"] == "Request validation failed"
            assert isinstance(invalid_payload["detail"], list)
            assert invalid_payload["request_id"] == "req-422"

            query = client.post(
                "/v1/memories/query",
                json={"user_id": "alice", "limit": 2, "offset": 3},
            )
            assert query.status_code == 200
            assert fake.kwargs["limit"] == 2
            assert fake.kwargs["offset"] == 3
        finally:
            async_app.app.dependency_overrides.pop(async_app.get_service, None)

    @pytest.mark.asyncio
    async def test_background_job_pagination_slices_and_reports_page(self, monkeypatch):
        class FakeQueue:
            def __init__(self):
                self.kwargs: dict[str, Any] = {}
                self.jobs = [SimpleNamespace(to_dict=lambda i=i: {"id": i}) for i in range(5)]

            async def list_jobs(self, status=None, limit=100):
                self.kwargs = {"status": status, "limit": limit}
                return self.jobs[:limit]

            async def stats(self):
                return {"total": 5}

        queue = FakeQueue()
        monkeypatch.setattr(async_app, "_job_queue", queue)
        result = await async_app.list_background_jobs(status=None, limit=2, offset=1)
        assert queue.kwargs == {"status": None, "limit": 3}
        assert [job["id"] for job in result["jobs"]] == [1, 2]
        assert result["limit"] == 2 and result["offset"] == 1

    def test_legacy_healing_prediction_and_collaboration_routes_enforce_ownership(self):
        from hippocampai.api.collaboration_routes import router as collaboration_router
        from hippocampai.api.healing_routes import router as healing_router
        from hippocampai.api.prediction_routes import router as prediction_router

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
        app.include_router(healing_router)
        app.include_router(prediction_router)
        app.include_router(collaboration_router)

        client = TestClient(app, headers={"Authorization": "Bearer read-key"})
        assert client.post("/v1/healing/health", json={"user_id": "bob"}).status_code == 403
        assert client.post("/v1/predictions/patterns", json={"user_id": "bob"}).status_code == 403
        # full-check can mutate when dry_run=false, so read-only keys cannot invoke it.
        assert (
            client.post(
                "/v1/healing/full-check", params={"user_id": "alice", "dry_run": True}
            ).status_code
            == 403
        )
        # Collaboration management has no per-user ownership model; require admin.
        assert client.get("/v1/collaboration/spaces").status_code == 403

    def test_path_query_scope_dependency_checks_user_id_in_path(self):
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
        auth.get_user = AsyncMock(return_value=SimpleNamespace(is_admin=True))
        auth.log_api_usage = AsyncMock()
        app.state.auth_service = auth
        app.state.rate_limiter = None
        app.state.user_auth_enabled = True

        @app.get(
            "/scoped/{user_id}", dependencies=[__import__("fastapi").Depends(require_query_user)]
        )
        async def scoped(user_id: str):
            return {"user_id": user_id}

        app.add_middleware(AuthMiddleware)
        client = TestClient(app, headers={"Authorization": "Bearer read-key"})
        assert client.get("/scoped/alice").status_code == 200
        assert client.get("/scoped/bob").status_code == 403


class TestRetrievalConcurrency:
    def test_parallel_collection_search_matches_serial_order(self):
        class FakeQdrant:
            collection_facts = "facts"
            collection_prefs = "prefs"

            def __init__(self):
                now = datetime.now(timezone.utc).isoformat()
                self.points = [
                    {
                        "id": "f1",
                        "payload": {
                            "id": "f1",
                            "user_id": "alice",
                            "text": "orchid alpha",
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
                    },
                    {
                        "id": "p1",
                        "payload": {
                            "id": "p1",
                            "user_id": "alice",
                            "text": "orchid beta",
                            "type": "preference",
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
                    },
                ]

            def scroll_all(self, collection_name, filters=None, page_size=1000):
                suffix = "f" if collection_name == "facts" else "p"
                return [
                    {"id": p["id"], "payload": p["payload"]}
                    for p in self.points
                    if p["id"].startswith(suffix)
                ]

            def scroll(self, *args, **kwargs):
                return []

            def get_many(self, collection_name, ids):
                suffix = "f" if collection_name == "facts" else "p"
                wanted = set(ids)
                return [
                    {"id": p["id"], "payload": p["payload"]}
                    for p in self.points
                    if p["id"].startswith(suffix) and p["id"] in wanted
                ]

            def search(self, collection_name, vector, limit, filters=None):
                return []

        class StubEmbedder:
            def encode_single(self, text):
                return np.array([0.1, 0.2], dtype=np.float32)

        class StubReranker:
            def rerank(self, query, candidates, top_k=20):
                return [(doc_id, text, score, 1.0) for doc_id, text, score in candidates]

        def make(workers: int):
            return HybridRetriever(
                qdrant_store=FakeQdrant(),  # type: ignore[arg-type]
                embedder=StubEmbedder(),  # type: ignore[arg-type]
                reranker=StubReranker(),  # type: ignore[arg-type]
                search_workers=workers,
            )

        serial = make(1).retrieve(
            "orchid",
            "alice",
            search_mode=SearchMode.KEYWORD_ONLY,
            enable_reranking=False,
        )
        parallel = make(4).retrieve(
            "orchid",
            "alice",
            search_mode=SearchMode.KEYWORD_ONLY,
            enable_reranking=False,
        )
        assert [hit.memory.id for hit in parallel] == [hit.memory.id for hit in serial]
        assert {hit.memory.id for hit in parallel} == {"f1", "p1"}

    def test_retrieval_search_workers_config_defaults_and_env(self, monkeypatch):
        monkeypatch.delenv("RETRIEVAL_SEARCH_WORKERS", raising=False)
        assert Config(_env_file=None).retrieval_search_workers == 2
        monkeypatch.setenv("RETRIEVAL_SEARCH_WORKERS", "4")
        assert Config(_env_file=None).retrieval_search_workers == 4
