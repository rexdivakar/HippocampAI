"""Phase 94: real PostgreSQL + Qdrant deletion-ledger and write-barrier integration."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hippocampai.consistency.control_store import ControlStore
from hippocampai.consistency.coordinator import MemoryMutationCoordinator
from hippocampai.consistency.postgres_store import PostgresMutationStore
from hippocampai.deployment.metadata import migrate_metadata
from hippocampai.deployment.store_backup import backup_all_stores, restore_all_stores
from hippocampai.vector.qdrant_store import QdrantStore
from tests.test_phase87_backup_infrastructure import (
    ROOT,
    _connect_pg,
    _new_collection,
    _pg_config,
    _qdrant_env,
    _reset_pg,
    _seed_collection,
)

pytestmark = pytest.mark.integration


def test_real_postgres_qdrant_deletion_ledger_and_cross_worker_write_barrier(tmp_path):
    pg_config = _pg_config(tmp_path)
    _reset_pg(pg_config)
    migrate_metadata(pg_config)
    conn = _connect_pg(pg_config)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO users (email, hashed_password, tier, is_admin, is_active, updated_at) "
                "VALUES ('p94-backup@example.com', 'hash', 'free', false, true, "
                "'2026-01-01T00:00:00+00:00') RETURNING id"
            )
            user_id = str(cur.fetchone()[0])
    finally:
        conn.close()
    url, api_key = _qdrant_env()
    qdrant = QdrantStore(
        url=url,
        api_key=api_key or None,
        dimension=4,
        ensure_collections=False,
    )
    collection = _new_collection(qdrant, "p94")
    try:
        ids = _seed_collection(qdrant.client, collection)
        config = SimpleNamespace(
            db_type="postgres",
            postgres_host=pg_config.postgres_host,
            postgres_port=pg_config.postgres_port,
            postgres_db=pg_config.postgres_db,
            postgres_user=pg_config.postgres_user,
            postgres_password=pg_config.postgres_password,
            sqlite_path=str(tmp_path / "unused-control.sqlite"),
            jobs_sqlite_path=None,
            graph_persistence_path=None,
            collection_facts=collection,
            collection_prefs=f"{collection}_prefs",
            enable_span_vectors=False,
        )
        backup_dir = tmp_path / "p94-bundle"
        backup_all_stores(
            config,
            backup_dir,
            qdrant_store=qdrant,
            collections=[collection],
            extra_sqlite={},
            graph_path=None,
        )
        manifest = json.loads((backup_dir / "manifest.json").read_text())
        assert manifest["consistency"]["write_barrier"]["enforced"] is True

        # Hard-delete one memory after the backup through the real PostgreSQL
        # mutation store + independent control ledger.
        store = PostgresMutationStore(config)
        coordinator = MemoryMutationCoordinator(store)
        coordinator.begin(
            user_id="u1",
            memory_id=ids[0],
            operation="delete",
            payload={"reason": "hard_forgotten"},
            tombstone_reason="hard_forgotten",
            tombstone_metadata={"mode": "hard_forget", "content_scrubbed": True},
        )
        assert coordinator.control_store.is_deleted(ids[0])
        # Mutate live metadata after backup to prove restore rolls it back.
        conn = _connect_pg(pg_config)
        conn.autocommit = True
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE users SET email = 'p94-live@example.com' WHERE id = %s",
                    (user_id,),
                )
        finally:
            conn.close()

        # Cross-worker barrier: hold the barrier in this process and verify a
        # separate Python process/production write path fails closed, then
        # succeeds after release.
        control = ControlStore.for_config(config)
        barrier = control.acquire_write_barrier(
            "restore", owner="p94-main", ttl_seconds=120.0
        )
        child_script = tmp_path / "writer_child.py"
        child_script.write_text(
            """
import json, sys
from types import SimpleNamespace
from hippocampai.consistency.coordinator import MemoryMutationCoordinator
from hippocampai.consistency.errors import WriteBarrierError
from hippocampai.consistency.postgres_store import PostgresMutationStore

config = SimpleNamespace(**json.loads(sys.argv[1]))
store = PostgresMutationStore(config)
coordinator = MemoryMutationCoordinator(store)
try:
    coordinator.begin(
        user_id="u1", memory_id="concurrent-child-write", operation="create",
        payload={"text": "should be blocked"},
    )
except WriteBarrierError:
    raise SystemExit(42)
raise SystemExit(0)
""",
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
        child = subprocess.run(
            [sys.executable, str(child_script), json.dumps(vars(config))],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert child.returncode == 42, child.stderr
        assert control.release_write_barrier(barrier["barrier_id"], barrier["owner"])
        child_retry = subprocess.run(
            [sys.executable, str(child_script), json.dumps(vars(config))],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert child_retry.returncode == 0, child_retry.stderr

        # Restore predating backup: control schema survives pg_restore, ledger
        # is replayed into restored metadata and Qdrant point is scrubbed.
        result = restore_all_stores(
            backup_dir,
            config,
            qdrant_store=qdrant,
            force=True,
            extra_sqlite={},
            graph_path=None,
        )
        assert result["post_restore_verification"]["verified"] is True
        assert result["deletion_ledger"]["ledger_entries"] >= 1
        remaining_ids = {point["id"] for point in qdrant.scroll_all(collection)}
        assert ids[0] not in remaining_ids
        conn = _connect_pg(pg_config)
        conn.autocommit = True
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT 1 FROM memory_tombstones WHERE memory_id = %s", (ids[0],)
                )
                assert cur.fetchone() is not None
                cur.execute("SELECT email FROM users WHERE id = %s", (user_id,))
                assert cur.fetchone()[0] == "p94-backup@example.com"
        finally:
            conn.close()
        assert ControlStore.for_config(config).is_deleted(ids[0])
    finally:
        try:
            qdrant.delete_collection(collection)
        except Exception:  # noqa: BLE001
            pass
