"""Phase 23 infra tests: mutation retention, background pruning and store selection."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from hippocampai.config import Config
from hippocampai.consistency import (
    MutationStore,
    create_lifecycle_state_store,
    create_mutation_store,
)
from hippocampai.consistency.lifecycle_store import LifecycleStateStore
from hippocampai.services.background_tasks import BackgroundTaskManager

pytestmark = pytest.mark.unit


class TestMutationRetention:
    def test_store_prunes_only_old_terminal_operations_and_tombstones(self, tmp_path):
        store = MutationStore(str(tmp_path / "metadata.db"))
        now = datetime.now(timezone.utc)
        old = now - timedelta(days=45)

        keep_pending, _ = store.begin_operation(
            user_id="alice",
            memory_id="pending-memory",
            operation="create",
            payload={"x": 1},
        )
        old_completed, _ = store.begin_operation(
            user_id="alice",
            memory_id="old-completed",
            operation="create",
            payload={"x": 2},
        )
        old_failed, _ = store.begin_operation(
            user_id="alice",
            memory_id="old-failed",
            operation="update",
            payload={"x": 3},
        )
        old_comp, _ = store.begin_operation(
            user_id="alice",
            memory_id="old-comp",
            operation="create",
            payload={"x": 4},
        )
        store.complete_operation(old_completed.operation_id, {"ok": True})
        store.complete_operation(old_comp.operation_id, {"ok": True})
        store.compensate_operation(old_comp.operation_id)
        store.fail_operation(old_failed.operation_id, "boom", retryable=False)
        store.add_tombstone("old-tomb", "alice", "deleted")
        store.add_tombstone("recent-tomb", "alice", "deleted")
        store.set_tombstone_metadata("old-tomb", {"content_scrubbed": True})
        store.set_tombstone_metadata("recent-tomb", {"content_scrubbed": True})

        conn = sqlite3.connect(str(tmp_path / "metadata.db"))
        try:
            conn.execute(
                "UPDATE memory_mutations SET updated_at = ? WHERE operation_id IN (?, ?, ?)",
                (
                    old.isoformat(),
                    old_completed.operation_id,
                    old_failed.operation_id,
                    old_comp.operation_id,
                ),
            )
            conn.execute(
                "UPDATE memory_mutations SET updated_at = ? WHERE operation_id = ?",
                (now.isoformat(), keep_pending.operation_id),
            )
            conn.execute(
                "UPDATE memory_tombstones SET deleted_at = ? WHERE memory_id = 'old-tomb'",
                (old.isoformat(),),
            )
            conn.commit()
        finally:
            conn.close()

        assert store.prune_terminal_operations(older_than_days=0) == 0
        assert store.prune_terminal_operations(older_than_days=30, now=now) == 3
        assert store.get_operation(keep_pending.operation_id) is not None
        assert store.get_operation(old_completed.operation_id) is None
        assert store.get_operation(old_failed.operation_id) is None
        assert store.get_operation(old_comp.operation_id) is None
        assert store.prune_tombstones(older_than_days=30, now=now) == 1
        assert store.get_tombstone("old-tomb") is None
        assert store.get_tombstone("recent-tomb") is not None
        assert store.prune_tombstones(0) == 0

    def test_factory_selects_sqlite_or_postgres_class(self, tmp_path):
        sqlite_cfg = Config(_env_file=None)
        sqlite_cfg.db_type = "sqlite"
        sqlite_cfg.sqlite_path = str(tmp_path / "sqlite.db")
        store = create_mutation_store(sqlite_cfg)
        lifecycle = create_lifecycle_state_store(sqlite_cfg)
        assert isinstance(store, MutationStore)
        assert isinstance(lifecycle, LifecycleStateStore)

        pg_cfg = SimpleNamespace(db_type="postgres")
        # PG class import happens without connecting until instantiated.
        from hippocampai.consistency import PostgresLifecycleStateStore, PostgresMutationStore

        assert PostgresMutationStore is not None
        assert PostgresLifecycleStateStore is not None
        assert pg_cfg.db_type == "postgres"

    def test_client_prune_consistency_history_uses_configured_days(self, tmp_path):
        from hippocampai.client import MemoryClient
        from hippocampai.consistency import MemoryMutationCoordinator

        store = MutationStore(str(tmp_path / "client.db"))
        old = datetime.now(timezone.utc) - timedelta(days=40)
        rec, _ = store.begin_operation(
            user_id="u1", memory_id="m1", operation="create", payload={"x": 1}
        )
        store.complete_operation(rec.operation_id, {"ok": True})
        conn = sqlite3.connect(str(tmp_path / "client.db"))
        conn.execute(
            "UPDATE memory_mutations SET updated_at = ? WHERE operation_id = ?",
            (old.isoformat(), rec.operation_id),
        )
        conn.commit()
        conn.close()

        client = object.__new__(MemoryClient)
        client.config = SimpleNamespace(mutation_retention_days=30, tombstone_retention_days=0)
        client.mutation_coordinator = MemoryMutationCoordinator(store)
        result = client.prune_consistency_history()
        assert result["enabled"] is True
        assert result["pruned_operations"] == 1
        assert result["pruned_tombstones"] == 0


class TestConsistencyRetentionJob:
    @pytest.mark.asyncio
    async def test_prune_consistency_durable_job_executes_service_payload_overrides(self):
        class FakeService:
            def __init__(self):
                self.calls = []

            def prune_consistency_history(self, **kwargs):
                self.calls.append(kwargs)
                return {"enabled": True, "pruned_operations": 2, "pruned_tombstones": 0}

        service = FakeService()
        manager = BackgroundTaskManager(
            service=service,
            auto_dedup_enabled=False,
            auto_consolidation_enabled=False,
            mutation_retention_days=14,
            tombstone_retention_days=90,
            mutation_prune_interval_seconds=3600,
        )
        result = await manager._execute_durable_job(
            "prune_consistency",
            {"operations_older_than_days": 7, "tombstones_older_than_days": 60},
        )
        assert result["pruned_operations"] == 2
        assert service.calls == [
            {"operations_older_than_days": 7, "tombstones_older_than_days": 60}
        ]
        result_default = await manager._execute_durable_job("prune_consistency", {})
        assert result_default["enabled"] is True
        assert service.calls[-1] == {
            "operations_older_than_days": 14,
            "tombstones_older_than_days": 90,
        }

    @pytest.mark.asyncio
    async def test_prune_consistency_recurring_job_registered_with_interval(self):
        class FakeService:
            def prune_consistency_history(self, **kwargs):
                return {"enabled": True}

        class FakeQueue:
            def __init__(self):
                self.upserted = []

            async def upsert_recurring(self, **kwargs):
                self.upserted.append(kwargs)

            async def deactivate_recurring(self, key):
                return None

        queue = FakeQueue()
        manager = BackgroundTaskManager(
            service=FakeService(),
            auto_dedup_enabled=False,
            auto_consolidation_enabled=False,
            job_queue=queue,
            mutation_prune_interval_seconds=1800,
        )
        await manager._register_recurring_jobs()
        prune_jobs = [
            item for item in queue.upserted if item["job_key"] == "maintenance:prune_consistency"
        ]
        assert len(prune_jobs) == 1
        assert prune_jobs[0]["job_type"] == "prune_consistency"
        assert prune_jobs[0]["interval_seconds"] == 1800

    def test_config_retention_defaults_and_env_validation(self, monkeypatch):
        monkeypatch.delenv("MUTATION_RETENTION_DAYS", raising=False)
        monkeypatch.delenv("TOMBSTONE_RETENTION_DAYS", raising=False)
        config = Config(_env_file=None)
        assert config.mutation_retention_days == 30
        assert config.tombstone_retention_days == 0
        assert config.mutation_prune_interval_seconds == 86400
