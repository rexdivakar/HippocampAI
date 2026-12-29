"""Phase 87: cross-store backup consistency, destination-bound journal and restore verification."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from hippocampai.deployment import metadata, store_backup
from hippocampai.deployment.metadata import BackupError, RestoreError
from hippocampai.deployment.store_backup import (
    backup_all_stores,
    restore_all_stores,
    rollback_restore_staging,
)
from tests.test_phase82_backup_disaster_recovery import (
    _assert_live_state,
    _make_backup,
    _mutate_live_state,
    _restore_fixture,
    _seed_fixture,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("mutation", ["same_count_payload", "delete_insert_same_count"])
def test_backup_fails_closed_on_same_count_qdrant_mutations(tmp_path, mutation):
    config, auth, jobs, lexical, span, graph, extra, qdrant = _seed_fixture(tmp_path)

    def mutate_on_download(collection: str) -> None:
        if collection != "facts":
            return
        points = qdrant.collections[collection]
        if mutation == "same_count_payload":
            points[0] = {"id": "backup-fact", "text": "same-count-updated-payload"}
        else:
            removed = points.pop(0)
            assert removed["id"] == "backup-fact"
            points.append({"id": "replacement-fact", "text": "delete-insert-same-count"})

    qdrant.on_download = mutate_on_download
    out = tmp_path / f"torn-{mutation}"
    with pytest.raises(BackupError, match="changed during snapshot"):
        backup_all_stores(
            config,
            out,
            qdrant_store=qdrant,
            collections=["facts", "prefs"],
            extra_sqlite=extra,
            graph_path=graph,
        )
    assert not out.exists()


def test_backup_detects_qdrant_write_during_metadata_stage(tmp_path, monkeypatch):
    config, auth, jobs, lexical, span, graph, extra, qdrant = _seed_fixture(tmp_path)
    original = store_backup._stage_backup_metadata

    def mutate_qdrant_after_metadata(*args, **kwargs):
        result = original(*args, **kwargs)
        qdrant.collections["facts"][0] = {
            "id": "backup-fact",
            "text": "mutated-between-stages-same-count",
        }
        return result

    monkeypatch.setattr(store_backup, "_stage_backup_metadata", mutate_qdrant_after_metadata)
    out = tmp_path / "torn-between-stages"
    with pytest.raises(BackupError, match="changed during metadata backup"):
        backup_all_stores(
            config,
            out,
            qdrant_store=qdrant,
            collections=["facts", "prefs"],
            extra_sqlite=extra,
            graph_path=graph,
        )
    assert not out.exists()


def test_backup_detects_graph_write_between_stages(tmp_path, monkeypatch):
    config, auth, jobs, lexical, span, graph, extra, qdrant = _seed_fixture(tmp_path)
    original = store_backup._stage_backup_metadata

    def mutate_graph_after_metadata(*args, **kwargs):
        result = original(*args, **kwargs)
        graph.write_text(json.dumps({"graph": {"nodes": [{"id": "changed-mid-backup"}]}}))
        return result

    monkeypatch.setattr(store_backup, "_stage_backup_metadata", mutate_graph_after_metadata)
    out = tmp_path / "torn-graph"
    with pytest.raises(BackupError, match="Graph persistence file changed during backup"):
        backup_all_stores(
            config,
            out,
            qdrant_store=qdrant,
            collections=["facts", "prefs"],
            extra_sqlite=extra,
            graph_path=graph,
        )
    assert not out.exists()


def test_backup_fails_closed_without_verifiable_qdrant_or_metadata_state(tmp_path, monkeypatch):
    config, auth, jobs, lexical, span, graph, extra, qdrant = _seed_fixture(tmp_path)

    class NoDigestQdrant:
        def collection_exists(self, name: str) -> bool:
            return True

    out = tmp_path / "no-digest"
    with pytest.raises(BackupError, match="does not expose collection_consistency_state"):
        backup_all_stores(
            config,
            out,
            qdrant_store=NoDigestQdrant(),
            collections=["facts"],
            extra_sqlite=extra,
        )
    assert not out.exists()

    # Unreadable SQLite metadata must fail closed instead of publishing a bundle
    # with an error marker that compares equal before and after.
    corrupt_auth = tmp_path / "corrupt-auth.db"
    corrupt_auth.write_bytes(b"not a sqlite database")
    corrupt_config = SimpleNamespace(
        db_type="sqlite",
        sqlite_path=str(corrupt_auth),
        jobs_sqlite_path=None,
        enable_span_vectors=False,
    )
    with pytest.raises(BackupError, match="Cannot verify live metadata store consistency"):
        backup_all_stores(corrupt_config, tmp_path / "corrupt-backup")

    # PostgreSQL logical-state errors fail closed in the strict watermark guard.
    import sys
    import types

    class _Conn:
        autocommit = True

        def close(self):
            return None

    monkeypatch.setitem(
        sys.modules,
        "psycopg2",
        types.SimpleNamespace(connect=lambda **kwargs: _Conn()),
    )
    monkeypatch.setattr(
        store_backup,
        "_postgres_logical_state",
        lambda conn: {"tables": {}, "errors": {"memory_mutations": "locked"}},
    )
    pg_config = SimpleNamespace(
        db_type="postgres",
        postgres_host="localhost",
        postgres_port=5432,
        postgres_db="db",
        postgres_user="user",
        postgres_password="pw",
    )
    guard = store_backup._StoreWatermarkGuard(pg_config, {})
    with pytest.raises(BackupError, match="Cannot verify live metadata store consistency"):
        with guard:
            pass


def test_restore_rejects_legacy_unverified_backups_and_missing_force(tmp_path):
    config, auth, jobs, lexical, span, graph, extra, qdrant, backup_dir, manifest = (
        _make_backup(tmp_path, with_derived=False, name="force-bundle")
    )
    _mutate_live_state(config, auth, jobs, lexical, span, graph, extra, qdrant)
    live_before = copy.deepcopy(qdrant.collections)
    with pytest.raises(RestoreError, match="force authorization"):
        restore_all_stores(
            backup_dir,
            config,
            qdrant_store=qdrant,
            force=False,
            extra_sqlite=extra,
            graph_path=graph,
        )
    assert qdrant.collections == live_before
    assert qdrant.uploads == []

    # Old count-only consistency metadata must fail closed.
    manifest_path = backup_dir / "manifest.json"
    tampered = copy.deepcopy(manifest)
    tampered["consistency"] = {
        "method": "verified_logical_watermarks",
        "quiescent": True,
        "metadata_watermark_sha256": "a" * 64,
        "qdrant_point_counts": {"facts": 1},
    }
    manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RestoreError, match="consistency cannot be verified"):
        restore_all_stores(
            backup_dir,
            config,
            qdrant_store=qdrant,
            force=True,
            extra_sqlite=extra,
            graph_path=graph,
        )


def test_restore_requires_force_for_existing_derived_metadata_targets(tmp_path):
    config, auth, jobs, lexical, span, graph, extra, qdrant = _seed_fixture(tmp_path)
    backup_dir = tmp_path / "derived-only-force"
    metadata.backup_metadata(auth, None, backup_dir, extra_sqlite={"lexical": str(lexical)})
    # Backup contains derived lexical state and target exists -> destructive overwrite.
    with pytest.raises(RestoreError, match="without force"):
        metadata.restore_metadata(
            backup_dir,
            auth,
            None,
            force=False,
            extra_sqlite={"lexical": str(lexical)},
        )


def test_postgres_backup_detects_same_timestamp_mutation_during_pg_dump(tmp_path, monkeypatch):
    cfg = SimpleNamespace(
        db_type="postgres",
        postgres_host="localhost",
        postgres_port=5432,
        postgres_db="db",
        postgres_user="user",
        postgres_password="pw",
        sqlite_path=str(tmp_path / "unused.db"),
    )
    states = [
        {
            "dialect": "postgres",
            "tables": {
                "users": {"row_count": 1, "content_sha256": "a" * 32},
            },
            "state_sha256": "1" * 64,
        },
        {
            "dialect": "postgres",
            "tables": {
                "users": {"row_count": 1, "content_sha256": "b" * 32},
            },
            "state_sha256": "2" * 64,
        },
    ]
    calls = {"n": 0}

    def logical_state(config):
        value = states[min(calls["n"], len(states) - 1)]
        calls["n"] += 1
        return value

    monkeypatch.setattr(metadata, "postgres_metadata_logical_state", logical_state)
    monkeypatch.setattr(metadata, "_resolve_pg_tool", lambda name: "pg_dump")
    monkeypatch.setattr(metadata, "migration_status", lambda config: {"current": "0005"})

    def fake_pg_dump(command, **kwargs):
        Path(command[command.index("--file") + 1]).write_bytes(b"PGDMP")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(metadata.subprocess, "run", fake_pg_dump)
    out = tmp_path / "pg-torn"
    with pytest.raises(BackupError, match="PostgreSQL metadata changed during pg_dump"):
        metadata.backup_postgres_metadata(cfg, out)
    assert not out.exists()


def test_postgres_logical_state_hashes_every_public_table(tmp_path):
    class FakeCursor:
        def __init__(self):
            self.one = None
            self.all = []
            self.query = ""
            self.closed = False

        def execute(self, query, params=()):
            self.query = query
            if query.startswith("SELECT to_regclass"):
                self.one = ("users",) if params[0] == "memory_mutations" else (None,)
            elif query.startswith("SELECT table_name FROM information_schema.tables"):
                self.all = [("users",), ("memory_mutations",)]
            elif "string_agg" in query:
                if '"users"' in query:
                    self.one = (2, "a" * 32)
                else:
                    self.one = (1, "b" * 32)
            elif "COALESCE(MAX(updated_at)" in query:
                self.one = (1, "2026-01-01")
            elif query.startswith("SELECT COUNT(*) FROM memory_mutations"):
                self.one = (1,)
            elif query.startswith("SELECT COUNT(*)"):
                self.one = (2,)
            else:
                self.one = None

        def fetchone(self):
            return self.one

        def fetchall(self):
            return self.all

        def close(self):
            self.closed = True

    class FakeConn:
        def __init__(self):
            self.cur = FakeCursor()
            self.rollbacks = 0

        def cursor(self):
            return self.cur

        def rollback(self):
            self.rollbacks += 1

    conn = FakeConn()
    state = store_backup._postgres_logical_state(conn)
    assert state["tables"]["users"] == {"row_count": 2, "content_sha256": "a" * 32}
    assert state["tables"]["memory_mutations"]["content_sha256"] == "b" * 32
    assert len(state["state_sha256"]) == 64
    assert state["errors"] == {}


def test_restore_journal_binding_resume_validation_and_rollback_destinations(tmp_path, monkeypatch):
    f = _restore_fixture(tmp_path, name="binding-bundle")
    staging = tmp_path / "binding-staging"
    calls = {"n": 0}
    original_graph = store_backup._stage_restore_graph

    def fail_graph_once(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("injected graph failure before resume")
        return original_graph(*args, **kwargs)

    monkeypatch.setattr(store_backup, "_stage_restore_graph", fail_graph_once)
    with pytest.raises(RestoreError, match="injected graph failure"):
        restore_all_stores(
            f["backup_dir"],
            f["config"],
            qdrant_store=f["qdrant"],
            force=True,
            extra_sqlite=f["extra"],
            graph_path=f["graph"],
            auto_rollback=False,
            staging_dir=staging,
        )
    journal = json.loads((staging / "restore_journal.json").read_text())
    assert journal["version"] == store_backup.JOURNAL_VERSION
    binding = journal["destination_binding"]
    assert binding["database"]["dialect"] == "sqlite"
    assert binding["metadata_targets"]["auth"]
    assert binding["graph_target"] == str(f["graph"].resolve())
    assert {"facts", "prefs", "facts__span_vectors"} <= set(binding["qdrant"]["collections"])
    assert binding["sha256"] == journal["destination_binding_sha256"]

    # Resume against a destination with changed collection topology fails closed.
    changed_config = SimpleNamespace(**vars(f["config"]))
    changed_config.collection_facts = "other_facts"
    with pytest.raises(RestoreError, match="destination binding mismatch"):
        restore_all_stores(
            f["backup_dir"],
            changed_config,
            qdrant_store=f["qdrant"],
            force=True,
            extra_sqlite=f["extra"],
            graph_path=f["graph"],
            auto_rollback=False,
            staging_dir=staging,
            resume=True,
        )

    # Tamper a completed stage's Qdrant state destination -> resume rejects it.
    f["qdrant"].collections["facts"] = []
    with pytest.raises(RestoreError, match="no longer matches the restored destination state"):
        restore_all_stores(
            f["backup_dir"],
            f["config"],
            qdrant_store=f["qdrant"],
            force=True,
            extra_sqlite=f["extra"],
            graph_path=f["graph"],
            auto_rollback=False,
            staging_dir=staging,
            resume=True,
        )

    # Rollback requires explicit force and validates destination/bound infrastructure.
    with pytest.raises(RestoreError, match="force authorization"):
        rollback_restore_staging(
            staging,
            qdrant_store=f["qdrant"],
            config=f["config"],
        )
    other_config = SimpleNamespace(**vars(f["config"]))
    other_config.sqlite_path = str(tmp_path / "other-auth.db")
    with pytest.raises(RestoreError, match="destination path mismatch"):
        rollback_restore_staging(
            staging,
            qdrant_store=f["qdrant"],
            config=other_config,
            force=True,
        )

    # Tampering with the staged capture checksum is rejected before mutation.
    capture = journal["rollback"]["qdrant"]
    capture_info = next(info for info in capture.values() if info.get("existed"))
    capture_file = staging / capture_info["file"]
    capture_file.write_bytes(b"tampered")
    with pytest.raises(RestoreError, match="checksum mismatch"):
        rollback_restore_staging(
            staging,
            qdrant_store=f["qdrant"],
            config=f["config"],
            force=True,
        )


def test_restore_scrubs_tombstoned_memory_stale_spans_and_invalidates_caches(tmp_path):
    config, auth, jobs, lexical, span, graph, extra, qdrant = _seed_fixture(
        tmp_path, with_derived=True
    )
    qdrant.collections["facts"].append(
        {"id": "tombstoned-memory", "text": "stale parent point"}
    )
    qdrant.collections["facts__span_vectors"].append(
        {
            "id": "stale-span-tombstoned",
            "source_memory_id": "tombstoned-memory",
            "text": "stale child span",
        }
    )
    backup_dir = tmp_path / "tombstone-bundle"
    backup_all_stores(
        config,
        backup_dir,
        qdrant_store=qdrant,
        collections=["facts", "prefs"],
        extra_sqlite=extra,
        graph_path=graph,
    )
    _mutate_live_state(config, auth, jobs, lexical, span, graph, extra, qdrant)

    class FakeCacheStore:
        def __init__(self):
            self.entries = {"memory:m1": {"text": "stale cached"}}
            self.clear_calls = 0

        def clear(self):
            self.clear_calls += 1
            self.entries.clear()

    cache = FakeCacheStore()
    result = restore_all_stores(
        backup_dir,
        config,
        qdrant_store=qdrant,
        force=True,
        extra_sqlite=extra,
        graph_path=graph,
        cache_store=cache,
    )
    assert cache.clear_calls == 1 and cache.entries == {}
    assert result["cache_invalidated"] is True
    assert result["cache_invalidation"]["cache_store_invalidated"] is True
    assert result["cache_invalidation"]["qdrant_caches_cleared"] is True
    assert qdrant.invalidate_calls >= 1
    verification = result["post_restore_verification"]
    assert verification["verified"] is True
    scrub = verification["tombstone_scrub"]
    assert scrub["non_resurrection_verified"] is True
    removed = {(item["collection"], item["point_id"]) for item in scrub["removed"]}
    assert ("facts", "tombstoned-memory") in removed
    assert ("facts__span_vectors", "stale-span-tombstoned") in removed
    for points in qdrant.collections.values():
        for point in points:
            assert point.get("id") != "tombstoned-memory"
            assert point.get("source_memory_id") != "tombstoned-memory"
    assert verification["derived_state"]["span_state_verified"] is True
    assert verification["derived_state"]["lexical_verified"] is True


def test_restore_cache_invalidation_failure_rolls_back_live_state(tmp_path):
    f = _restore_fixture(tmp_path, name="cache-fail")

    class FailingCache:
        def clear(self):
            raise RuntimeError("cache backend offline")

    with pytest.raises(RestoreError, match="Cache store invalidation failed.*rollback=ok"):
        restore_all_stores(
            f["backup_dir"],
            f["config"],
            qdrant_store=f["qdrant"],
            force=True,
            extra_sqlite=f["extra"],
            graph_path=f["graph"],
            cache_store=FailingCache(),
        )
    _assert_live_state(
        f["live_expected"],
        f["auth"],
        f["jobs"],
        f["lexical"],
        f["span"],
        f["graph"],
        f["qdrant"],
    )


def test_qdrant_restore_detects_same_count_payload_drift_from_snapshot(tmp_path, monkeypatch):
    f = _restore_fixture(tmp_path, with_derived=False, name="digest-restore")
    qdrant = f["qdrant"]
    original_upload = qdrant.upload_snapshot

    mutated = {"done": False}

    def upload_then_mutate(name: str, path) -> bool:
        result = original_upload(name, path)
        if name == "facts" and not mutated["done"] and qdrant.collections.get("facts"):
            mutated["done"] = True
            qdrant.collections["facts"][0] = {
                "id": "backup-fact",
                "text": "post-restore-same-count-drift",
            }
        return result

    with pytest.raises(RestoreError, match="logical state digest mismatch"):
        monkeypatch.setattr(qdrant, "upload_snapshot", upload_then_mutate)
        restore_all_stores(
            f["backup_dir"],
            f["config"],
            qdrant_store=qdrant,
            force=True,
            extra_sqlite=f["extra"],
            graph_path=f["graph"],
        )
    monkeypatch.undo()
    _assert_live_state(
        f["live_expected"],
        f["auth"],
        f["jobs"],
        f["lexical"],
        f["span"],
        f["graph"],
        f["qdrant"],
    )
