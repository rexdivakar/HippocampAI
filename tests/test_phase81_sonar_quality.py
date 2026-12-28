"""Phase 81: Sonar new-code quality gate regressions for backup helpers."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from hippocampai.deployment import store_backup
from hippocampai.deployment.metadata import BackupError, RestoreError

pytestmark = pytest.mark.unit


def test_json_atomic_tolerates_chmod_oserror(tmp_path: Path, monkeypatch):
    target = tmp_path / "state.json"

    def _fail_chmod(path, mode):
        raise OSError("read-only filesystem")

    monkeypatch.setattr(store_backup.os, "chmod", _fail_chmod)
    store_backup._write_json_atomic(target, {"ok": True})
    assert json.loads(target.read_text()) == {"ok": True}


@pytest.mark.parametrize(
    "raw",
    ["", "/etc/passwd", "..\\escape", "../escape", "nested/../../escape"],
)
def test_safe_relative_path_rejects_unsafe_values(tmp_path: Path, raw: str):
    with pytest.raises(RestoreError):
        store_backup._safe_relative_path(tmp_path, raw, label="fixture")


def test_safe_relative_path_missing_file_and_optional_file(tmp_path: Path):
    with pytest.raises(RestoreError, match="Backup file missing"):
        store_backup._safe_relative_path(tmp_path, "missing.txt", label="fixture")
    optional = store_backup._safe_relative_path(
        tmp_path, "missing.txt", label="fixture", require_file=False
    )
    assert optional == (tmp_path / "missing.txt").resolve()


def test_safe_relative_path_rejects_symlink_escape(tmp_path: Path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    link = root / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlink unavailable")
    with pytest.raises(RestoreError, match="escapes directory"):
        store_backup._safe_relative_path(root, "link/file.txt", label="fixture")


def test_resolve_derived_sqlite_paths_handles_values_and_errors(tmp_path: Path, monkeypatch):
    config = SimpleNamespace()
    monkeypatch.setattr(
        "hippocampai.core.contracts.resolve_lexical_db_path",
        lambda cfg: tmp_path / "lexical.db",
    )
    monkeypatch.setattr(
        "hippocampai.hierarchy.span_index.resolve_span_index_state_path",
        lambda cfg: tmp_path / "span.db",
    )
    paths = store_backup.resolve_derived_sqlite_paths(config)
    assert paths == {
        "lexical": str(tmp_path / "lexical.db"),
        "span_state": str(tmp_path / "span.db"),
    }

    def _boom(cfg):
        raise RuntimeError("unavailable")

    monkeypatch.setattr("hippocampai.core.contracts.resolve_lexical_db_path", _boom)
    monkeypatch.setattr(
        "hippocampai.hierarchy.span_index.resolve_span_index_state_path", _boom
    )
    assert store_backup.resolve_derived_sqlite_paths(config) == {}


def test_validate_sqlite_backup_unreadable_and_corrupt(tmp_path: Path):
    directory = tmp_path / "directory.db"
    directory.mkdir()
    with pytest.raises(RestoreError, match="SQLite backup unreadable"):
        store_backup._validate_sqlite_backup(directory, label="auth")

    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"not a sqlite database")
    with pytest.raises(RestoreError, match="unreadable"):
        store_backup._validate_sqlite_backup(corrupt, label="auth")


def test_validate_metadata_manifest_rejects_each_invalid_shape(tmp_path: Path):
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()
    manifest_path = metadata_dir / "manifest.json"
    with pytest.raises(RestoreError, match="manifest missing"):
        store_backup._validate_metadata_manifest(metadata_dir)

    manifest_path.write_text("{broken", encoding="utf-8")
    with pytest.raises(RestoreError, match="Invalid metadata backup manifest"):
        store_backup._validate_metadata_manifest(metadata_dir)

    manifest_path.write_text(
        json.dumps({"kind": "wrong", "format": 1, "files": []}), encoding="utf-8"
    )
    with pytest.raises(RestoreError, match="Unsupported metadata backup manifest"):
        store_backup._validate_metadata_manifest(metadata_dir)

    manifest_path.write_text(
        json.dumps({"kind": "hippocampai-metadata-backup", "format": 1, "files": []}),
        encoding="utf-8",
    )
    with pytest.raises(RestoreError, match="has no files"):
        store_backup._validate_metadata_manifest(metadata_dir)

    manifest_path.write_text(
        json.dumps(
            {
                "kind": "hippocampai-metadata-backup",
                "format": 1,
                "files": [{"file": "../escape.db", "kind": "auth", "sha256": "x"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RestoreError, match="Unsafe backup filename"):
        store_backup._validate_metadata_manifest(metadata_dir)

    manifest_path.write_text(
        json.dumps(
            {
                "kind": "hippocampai-metadata-backup",
                "format": 1,
                "files": [{"file": "auth.db", "kind": "auth", "sha256": "bad"}],
            }
        ),
        encoding="utf-8",
    )
    db = metadata_dir / "auth.db"
    sqlite3.connect(db).close()
    with pytest.raises(RestoreError, match="Checksum mismatch"):
        store_backup._validate_metadata_manifest(metadata_dir)


def test_validate_metadata_manifest_accepts_postgres_entry_without_sqlite_check(
    tmp_path: Path,
):
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()
    pg_file = metadata_dir / "postgres.json"
    pg_file.write_text("{}", encoding="utf-8")
    manifest_path = metadata_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "kind": "hippocampai-metadata-backup",
                "format": 1,
                "files": [
                    {
                        "file": "postgres.json",
                        "kind": "postgres",
                        "sha256": store_backup._sha256(pg_file),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded = store_backup._validate_metadata_manifest(metadata_dir)
    assert loaded["files"][0]["kind"] == "postgres"


def test_sqlite_logical_state_collects_timestamps_versions_and_seq(tmp_path: Path):
    db = tmp_path / "state.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE memory_entity_versions (
            id INTEGER PRIMARY KEY,
            updated_at TEXT,
            version INTEGER
        );
        CREATE TABLE memory_change_log (
            id INTEGER PRIMARY KEY,
            created_at TEXT,
            deleted_at TEXT,
            completed_at TEXT,
            timestamp TEXT,
            seq INTEGER
        );
        INSERT INTO memory_entity_versions (id, updated_at, version)
        VALUES (1, '2026-01-01', 3), (2, NULL, 4);
        INSERT INTO memory_change_log (id, created_at, deleted_at, completed_at, timestamp, seq)
        VALUES (1, '2026-01-02', '', NULL, '2026-01-03', 9);
        """
    )
    conn.commit()
    state = store_backup._sqlite_logical_state(conn)
    conn.close()
    versions = state["tables"]["memory_entity_versions"]
    assert versions["row_count"] == 2
    assert versions["max_updated_at"] == "2026-01-01"
    assert versions["sum_version"] == 7
    change_log = state["tables"]["memory_change_log"]
    assert change_log["max_seq"] == 9
    assert change_log["max_created_at"] == "2026-01-02"
    assert change_log["max_timestamp"] == "2026-01-03"


def test_postgres_logical_state_handles_optional_and_fallback_tables():
    class _Cursor:
        def __init__(self):
            self.last_table = None
            self.mode = None

        def execute(self, query, params=()):
            if query.startswith("SELECT to_regclass"):
                self.last_table = params[0] if params else None
                self.mode = "exists"
            elif query.startswith("SELECT COUNT(*) FROM lifecycle_state"):
                raise RuntimeError("table disappeared")
            elif (
                "COALESCE(MAX(updated_at)" in query and self.mode == "exists"
            ):
                if self.last_table in {"memory_mutations", "lifecycle_state"}:
                    raise RuntimeError("updated_at missing")
                self.mode = "countmax"
            elif query.startswith("SELECT COUNT(*) FROM memory_mutations"):
                self.mode = "count"
            else:
                self.mode = "countmax"

        def fetchone(self):
            if self.mode == "exists":
                if self.last_table in {
                    "memory_mutations",
                    "memory_tombstones",
                    "lifecycle_state",
                }:
                    return (self.last_table,)
                return (None,)
            if self.mode == "count":
                return (4,)
            if self.mode == "countmax":
                return (3, "2026-01-01")
            return (None,)

        def close(self):
            return None

    class _Conn:
        def __init__(self):
            self.cur = _Cursor()
            self.rolled_back = 0

        def cursor(self):
            return self.cur

        def rollback(self):
            self.rolled_back += 1

    conn = _Conn()
    state = store_backup._postgres_logical_state(conn)
    assert state["tables"]["memory_mutations"]["row_count"] == 4
    assert state["tables"]["memory_tombstones"]["max_timestamp"] == "2026-01-01"
    assert conn.rolled_back >= 1


def test_store_watermark_guard_sqlite_missing_changed_and_error(tmp_path: Path, monkeypatch):
    missing = tmp_path / "missing.db"
    config = SimpleNamespace(db_type="sqlite", sqlite_path=str(missing), jobs_sqlite_path=None)
    guard = store_backup._StoreWatermarkGuard(config, {})
    with guard:
        assert guard.initial["files"]["auth"] == {"exists": False}
        missing.write_text("db")
        unchanged, changed = guard.verify_unchanged()
    assert unchanged is False
    assert "auth" in changed
    assert guard._conns == {}

    # sqlite errors are captured as explicit error entries
    db = tmp_path / "capture.db"
    sqlite3.connect(db).close()
    bad_config = SimpleNamespace(db_type="sqlite", sqlite_path=str(db), jobs_sqlite_path=None)
    guard2 = store_backup._StoreWatermarkGuard(bad_config, {})

    def _sqlite_error(conn):
        raise sqlite3.OperationalError("locked")

    monkeypatch.setattr(store_backup, "_sqlite_logical_state", _sqlite_error)
    guard2.initial = guard2._capture()
    assert "locked" in guard2.initial["files"]["auth"]["error"]
    guard2.close()


def test_store_watermark_guard_postgres_capture_and_change(monkeypatch):
    calls = {"state": 0}

    class _Pg:
        def __init__(self):
            self.closed = False
            self.autocommit = True

        def close(self):
            self.closed = True

    def _postgres_state(conn):
        calls["state"] += 1
        return {"count": calls["state"]}

    import sys
    import types

    fake_psycopg2 = types.SimpleNamespace(connect=lambda **kwargs: _Pg())
    monkeypatch.setitem(sys.modules, "psycopg2", fake_psycopg2)
    monkeypatch.setattr(store_backup, "_postgres_logical_state", _postgres_state)
    config = SimpleNamespace(
        db_type="postgres",
        postgres_host="localhost",
        postgres_port=5432,
        postgres_db="db",
        postgres_user="user",
        postgres_password="pw",
    )
    guard = store_backup._StoreWatermarkGuard(config, {})
    with guard:
        unchanged, changed = guard.verify_unchanged()
    assert unchanged is False
    assert changed["postgres"]["before"]["state"]["count"] == 1
    assert changed["postgres"]["after"]["state"]["count"] == 2


def test_derived_span_candidates_cover_variants_and_invalid_entries():
    config = SimpleNamespace(
        span_vector_collection="custom_spans",
        collection_facts="facts",
        collection_prefs="prefs",
    )
    candidates = store_backup._derived_span_candidates(
        config, ["facts", "prefs"]
    )
    assert "facts__span_vectors" in candidates
    assert "prefs__span_vectors" in candidates
    assert "custom_spans" in candidates


def test_backup_validation_errors_and_cleanup(tmp_path: Path, monkeypatch):
    non_empty = tmp_path / "backup"
    non_empty.mkdir()
    (non_empty / "x").write_text("x")
    config = SimpleNamespace(db_type="sqlite", sqlite_path=str(tmp_path / "auth.db"))
    with pytest.raises(BackupError, match="already exists and is not empty"):
        store_backup.backup_all_stores(config, non_empty)

    out = tmp_path / "graph-backup"
    graph = tmp_path / "graph.json"
    graph.write_text("{bad", encoding="utf-8")
    auth2 = tmp_path / "auth2.db"
    sqlite3.connect(auth2).close()
    with pytest.raises(BackupError, match="Graph persistence JSON is unreadable"):
        store_backup.backup_all_stores(
            SimpleNamespace(
                db_type="sqlite",
                sqlite_path=str(auth2),
                jobs_sqlite_path=None,
                enable_span_vectors=False,
            ),
            out,
            graph_path=graph,
        )
    assert not out.exists() or not any(out.iterdir())

    # backup of an existing empty output dir preserves it on failure
    existing = tmp_path / "empty-existing"
    existing.mkdir()
    auth3 = tmp_path / "auth3.db"
    sqlite3.connect(auth3).close()
    with pytest.raises(BackupError):
        store_backup.backup_all_stores(
            SimpleNamespace(
                db_type="sqlite",
                sqlite_path=str(auth3),
                jobs_sqlite_path=None,
                enable_span_vectors=False,
            ),
            existing,
            graph_path=graph,
        )
    assert existing.is_dir()


def test_restore_journal_validation_and_stage_status(tmp_path: Path):
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "restore_journal.json").write_text(
        json.dumps({"kind": "wrong", "version": 1}), encoding="utf-8"
    )
    with pytest.raises(RestoreError, match="Unsupported restore journal format"):
        store_backup._read_journal(staging)
    (staging / "restore_journal.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(RestoreError, match="Invalid restore journal"):
        store_backup._read_journal(staging)

    journal = {"kind": store_backup.JOURNAL_KIND, "version": store_backup.JOURNAL_VERSION}
    assert store_backup._stage_status(journal, "restore_metadata") == "pending"
    store_backup._set_stage(journal, staging, "restore_metadata", "running")
    assert store_backup._stage_status(journal, "restore_metadata") == "running"
    store_backup._set_stage(
        journal, staging, "restore_metadata", "failed", error="boom"
    )
    loaded = store_backup._read_journal(staging)
    assert loaded["stages"][0]["error"] == "boom"


def test_metadata_targets_and_sqlite_online_copy_errors(tmp_path: Path):
    config = SimpleNamespace(
        sqlite_path=str(tmp_path / "auth.db"),
        jobs_sqlite_path=str(tmp_path / "jobs.db"),
    )
    targets = store_backup._metadata_targets(
        config,
        extra_sqlite={"custom": str(tmp_path / "custom.db")},
        auth_path=None,
        jobs_path=None,
    )
    assert set(targets) == {"auth", "jobs", "custom"}

    missing = tmp_path / "missing.db"
    with pytest.raises(RestoreError, match="Live SQLite file missing"):
        store_backup._sqlite_online_copy(missing, tmp_path / "out.db")

    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"corrupt")
    with pytest.raises(RestoreError, match="Live SQLite unreadable"):
        store_backup._sqlite_online_copy(corrupt, tmp_path / "out2.db")


def test_preflight_restore_rejects_invalid_manifest_and_dialects(tmp_path: Path):
    backup = tmp_path / "bundle"
    backup.mkdir()
    config = SimpleNamespace(db_type="sqlite")
    kwargs = dict(
        qdrant_store=None,
        force=False,
        extra_sqlite=None,
        auth_path=None,
        jobs_path=None,
        graph_path=None,
        skip_existing_guard=True,
    )
    with pytest.raises(RestoreError, match="manifest missing"):
        store_backup._preflight_restore(backup, config, **kwargs)

    (backup / "manifest.json").write_text("{bad", encoding="utf-8")
    with pytest.raises(RestoreError, match="Invalid multi-store backup manifest"):
        store_backup._preflight_restore(backup, config, **kwargs)

    (backup / "manifest.json").write_text(
        json.dumps({"kind": "wrong", "format": store_backup.BUNDLE_FORMAT}),
        encoding="utf-8",
    )
    with pytest.raises(RestoreError, match="Unsupported multi-store backup manifest"):
        store_backup._preflight_restore(backup, config, **kwargs)

    (backup / "manifest.json").write_text(
        json.dumps({"kind": store_backup.BUNDLE_KIND, "format": store_backup.BUNDLE_FORMAT}),
        encoding="utf-8",
    )
    with pytest.raises(RestoreError, match="missing metadata component"):
        store_backup._preflight_restore(backup, config, **kwargs)


def test_preflight_restore_postgres_force_and_existing_targets(tmp_path: Path):
    backup = tmp_path / "bundle"
    backup.mkdir()
    metadata_dir = backup / "metadata"
    metadata_dir.mkdir()
    db = metadata_dir / "auth.db"
    sqlite3.connect(db).close()
    (metadata_dir / "manifest.json").write_text(
        json.dumps(
            {
                "kind": "hippocampai-metadata-backup",
                "format": 1,
                "files": [
                    {
                        "file": "auth.db",
                        "kind": "auth",
                        "sha256": store_backup._sha256(db),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (backup / "manifest.json").write_text(
        json.dumps(
            {
                "kind": store_backup.BUNDLE_KIND,
                "format": store_backup.BUNDLE_FORMAT,
                "metadata": {"manifest": "metadata/manifest.json", "dialect": "postgres"},
            }
        ),
        encoding="utf-8",
    )
    kwargs = dict(
        qdrant_store=None,
        extra_sqlite=None,
        auth_path=None,
        jobs_path=None,
        graph_path=None,
        skip_existing_guard=True,
    )
    with pytest.raises(RestoreError, match="dialect"):
        store_backup._preflight_restore(
            backup, SimpleNamespace(db_type="sqlite"), force=False, **kwargs
        )
    with pytest.raises(RestoreError, match="destructive"):
        store_backup._preflight_restore(
            backup,
            SimpleNamespace(db_type="postgres"),
            qdrant_store=None,
            force=False,
            extra_sqlite=None,
            auth_path=None,
            jobs_path=None,
            graph_path=None,
            skip_existing_guard=False,
        )

    # sqlite existing-file overwrite guard
    (backup / "manifest.json").write_text(
        json.dumps(
            {
                "kind": store_backup.BUNDLE_KIND,
                "format": store_backup.BUNDLE_FORMAT,
                "metadata": {"manifest": "metadata/manifest.json", "dialect": "sqlite"},
            }
        ),
        encoding="utf-8",
    )
    existing = tmp_path / "existing.db"
    sqlite3.connect(existing).close()
    with pytest.raises(RestoreError, match="Refusing to overwrite existing metadata"):
        store_backup._preflight_restore(
            backup,
            SimpleNamespace(db_type="sqlite"),
            force=False,
            qdrant_store=None,
            extra_sqlite=None,
            auth_path=existing,
            jobs_path=None,
            graph_path=None,
            skip_existing_guard=False,
        )


def _fake_pg_cursor(fetchone=None, fetchall=None):
    import contextlib

    class _Cursor:
        def __init__(self):
            self.queries = []
            self.rowcount = 0

        def execute(self, query, params=()):
            self.queries.append((query, params))
            if fetchone is not None:
                self._one = fetchone(query, params)
            if fetchall is not None:
                self._all = fetchall(query, params)
            self.rowcount = 2

        def fetchone(self):
            return self._one

        def fetchall(self):
            return self._all

    cursor = _Cursor()
    return cursor, lambda **kwargs: contextlib.nullcontext(cursor)


def test_postgres_mutation_find_content_references_covers_filters_and_entries():
    from hippocampai.consistency.postgres_store import PostgresMutationStore

    def one(query, params):
        if "memory_mutations" in query and "COUNT" in query:
            return {"count": 3}
        if "memory_tombstones" in query:
            return {"count": 1}
        if "memory_entity_versions" in query:
            return {"count": 2}
        return {"count": 0}

    def all_rows(query, params):
        if "FROM memory_batches" in query:
            return [
                {
                    "batch_id": "b1",
                    "user_id": "u1",
                    "results": json.dumps(
                        [
                            {"memory_id": "m1", "text": "needle"},
                            "not-a-dict",
                            {"memory_id": "m2", "text": "other"},
                        ]
                    ),
                    "errors": json.dumps([{"memory_id": "m1", "error": "needle-error"}]),
                },
                {
                    "batch_id": "b2",
                    "user_id": "other",
                    "results": [],
                    "errors": [],
                },
            ]
        return []

    cursor, cm = _fake_pg_cursor(one, all_rows)
    store = PostgresMutationStore.__new__(PostgresMutationStore)
    store._pg_cursor = cm
    result = store.find_content_references(
        "needle", user_id="u1", memory_id="m1"
    )
    assert result == {"operations": 3, "batches": 2, "tombstones": 1, "committed_results": 2}
    assert any("memory_id = %s" in q for q, _ in cursor.queries)
    assert any("user_id = %s" in q for q, _ in cursor.queries)

    cursor2, cm2 = _fake_pg_cursor(
        lambda q, p: {"count": 0},
        lambda q, p: [
            {
                "batch_id": "b1",
                "user_id": "u1",
                "results": [{"memory_id": "m9", "text": "needle"}],
                "errors": [],
            }
        ],
    )
    store._pg_cursor = cm2
    unscoped = store.find_content_references("needle")
    assert unscoped["operations"] == 0
    assert unscoped["batches"] == 1


def test_postgres_lifecycle_state_helpers_cover_filters_and_purge():
    from hippocampai.consistency.postgres_store import PostgresLifecycleStateStore

    def execute_rows(query, params):
        if "SELECT key, payload FROM lifecycle_state" in query:
            return [
                {"key": "memory-1", "payload": {"memory_id": "memory-1"}},
                {"key": "key-2", "payload": {"memory_id": "memory-1"}},
                {"key": "key-3", "payload": "not-a-dict"},
            ]
        if "SELECT namespace, COUNT(*) AS count" in query:
            return [{"namespace": "feedback", "count": 4}]
        return []

    cursor, cm = _fake_pg_cursor(lambda q, p: {"count": 0}, execute_rows)
    store = PostgresLifecycleStateStore.__new__(PostgresLifecycleStateStore)
    store._pg_cursor = cm
    assert store.delete_user("feedback", "u1") == 2
    assert store.delete_all_user_state("u1") == 2
    assert store.find_content_references(
        "needle", namespace="feedback", user_id="u1", memory_id="memory-1"
    ) == 2
    assert store.find_content_references("needle") == 3
    removed = store.purge_memory_state("m1")
    assert removed["feedback"] == 2
    assert len(removed) == 6
    assert store.stats() == {"feedback": 4}
