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


def _test_manifest_with_consistency(metadata_dialect: str) -> dict:
    empty_state_sha = store_backup._json_sha256({})
    return {
        "kind": store_backup.BUNDLE_KIND,
        "format": store_backup.BUNDLE_FORMAT,
        "metadata": {"manifest": "metadata/manifest.json", "dialect": metadata_dialect},
        "consistency": {
            "method": store_backup.CONSISTENCY_METHOD,
            "quiescent": True,
            "metadata_watermark": {},
            "metadata_watermark_sha256": empty_state_sha,
            "qdrant_collection_states": {},
            "qdrant_state_sha256": empty_state_sha,
            "graph_sha256": None,
        },
    }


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
            _test_manifest_with_consistency("postgres")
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
            _test_manifest_with_consistency("sqlite")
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


def _client_stub():
    from types import SimpleNamespace

    from hippocampai.client import MemoryClient

    client = MemoryClient.__new__(MemoryClient)
    client.config = SimpleNamespace(collection_facts="facts", collection_prefs="prefs")
    return client


def test_client_export_user_data_includes_artifacts_and_skips_unowned_rows():
    from types import SimpleNamespace

    client = _client_stub()

    class _Qdrant:
        def __init__(self):
            self.calls = 0

        def scroll(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return [
                    {"id": "m1", "payload": {"id": "m1", "user_id": "u1", "text": "one"}},
                    {"id": "m2", "payload": {"id": "m2", "user_id": "other", "text": "no"}},
                    {"id": "", "payload": {}},
                ]
            return [
                {"id": "m1", "payload": {"id": "m1", "user_id": "u1", "text": "dup"}},
                {"id": "m3", "payload": {"id": "m3", "text": "no-user"}},
            ]

    class _Belief:
        def model_dump(self, mode="json"):
            return {"id": "b1"}

    class _FeedbackEvent:
        def model_dump(self, mode="json"):
            return {"id": "f1"}

    client.qdrant = _Qdrant()
    client.truth_maintenance = SimpleNamespace(get_user_beliefs=lambda uid: [_Belief()])
    client.feedback_manager = SimpleNamespace(
        get_user_feedback_events=lambda uid, limit=10000: [_FeedbackEvent()]
    )
    client.graph = SimpleNamespace(export_to_dict=lambda user_id: {"nodes": []})
    bitemporal_store = SimpleNamespace(
        qdrant=SimpleNamespace(
            scroll_all=lambda **kwargs: [{"payload": {"id": "fact-1"}}]
        ),
        collection_name="bitemporal",
    )
    client._get_bitemporal_store = lambda: bitemporal_store
    result = client.export_user_data("u1")
    assert result["schema"] == "hippocampai-user-export-v1"
    assert [item["id"] for item in result["memories"]] == ["m1", "m3"]
    assert result["beliefs"] == [{"id": "b1"}]
    assert result["feedback"] == [{"id": "f1"}]
    assert result["bitemporal_facts"] == [{"id": "fact-1"}]


def test_client_export_user_data_handles_legacy_scroll_and_artifact_errors():
    from types import SimpleNamespace

    client = _client_stub()

    class _LegacyQdrant:
        def scroll(self, **kwargs):
            if "include_deleted" in kwargs:
                raise TypeError("legacy signature")
            return [{"id": "legacy", "payload": {"id": "legacy", "user_id": "u1"}}]

    class _Boom:
        def __getattr__(self, name):
            raise RuntimeError("artifact unavailable")

    client.qdrant = _LegacyQdrant()
    client.truth_maintenance = SimpleNamespace(
        get_user_beliefs=lambda uid: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    client.feedback_manager = SimpleNamespace(
        get_user_feedback_events=lambda uid, limit=10000: (_ for _ in ()).throw(
            RuntimeError("boom")
        )
    )
    client.graph = _Boom()
    client._get_bitemporal_store = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    result = client.export_user_data("u1")
    assert [item["id"] for item in result["memories"]] == ["legacy"]
    assert result["beliefs"] == []
    assert result["feedback"] == []
    assert result["graph"] == {}
    assert result["bitemporal_facts"] == []


def test_client_forget_user_data_scrubs_all_artifacts_and_counts_failures():
    from types import SimpleNamespace

    client = _client_stub()

    class _Qdrant:
        def scroll(self, **kwargs):
            if kwargs["collection_name"] == "facts":
                return [
                    {"id": "m1", "payload": {"id": "m1", "user_id": "u1"}},
                    {"id": "m2", "payload": {"id": "m2", "user_id": "other"}},
                ]
            return [{"id": "m3", "payload": {"id": "m3", "user_id": "u1"}}]

    client.qdrant = _Qdrant()
    client.mutation_coordinator = SimpleNamespace(
        list_tombstones=lambda user_id: [SimpleNamespace(memory_id="m4")],
        is_tombstoned=lambda memory_id: memory_id == "m4",
        store=SimpleNamespace(scrub_memory=lambda memory_id, user_id: None),
    )

    def _delete(memory_id, **kwargs):
        if memory_id == "m3":
            raise RuntimeError("delete failed")
        if memory_id == "m4":
            return False
        return True

    client._delete_memory = _delete
    client.retriever = SimpleNamespace(
        remove_from_corpus=lambda ids, collection, user_id=None: None
    )
    client.lifecycle_store = SimpleNamespace(delete_all_user_state=lambda uid: 5)
    client.truth_maintenance = SimpleNamespace(forget_memory=lambda mid, reason=None: None)
    client.feedback_manager = SimpleNamespace(remove_memory=lambda mid: None)
    store = SimpleNamespace(
        qdrant=SimpleNamespace(scroll_all=lambda **kwargs: []),
        collection_name="bitemporal",
        forget_user=lambda uid: 2,
    )
    client._get_bitemporal_store = lambda: store
    client.telemetry = SimpleNamespace(forget_user=lambda uid: None)
    client.kv_store = SimpleNamespace(delete_user=lambda uid: None)
    result = client.forget_user_data("u1")
    assert result["memories_forgotten"] == 2
    assert result["memories_failed"] == 1
    assert result["lifecycle_rows_removed"] == 5
    assert result["bitemporal_facts_removed"] == 2
    with pytest.raises(ValueError, match="user_id is required"):
        client.forget_user_data("")
    dead = _client_stub()
    dead.qdrant = _Qdrant()
    dead.mutation_coordinator = None
    dead._delete_memory = lambda *args, **kwargs: True
    dead.retriever = SimpleNamespace(remove_from_corpus=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("gone")))
    dead.lifecycle_store = None
    dead.truth_maintenance = None
    dead.feedback_manager = None
    dead._get_bitemporal_store = lambda: (_ for _ in ()).throw(RuntimeError("missing"))
    dead.telemetry = None
    dead.kv_store = SimpleNamespace(delete_user=lambda uid: (_ for _ in ()).throw(RuntimeError("gone")))
    fallback = dead.forget_user_data("u1")
    assert fallback["memories_forgotten"] == 2


def test_hierarchy_preferred_span_legacy_paths_cover_truncation_and_overlap():
    from hippocampai.hierarchy import select_hierarchy_excerpt

    text = "abcdefghij" * 4
    nodes = [
        {"node_id": "n0", "char_start": 0, "char_end": 20},
        {"node_id": "n1", "char_start": 15, "char_end": 35},
    ]
    payload = {
        "text": text,
        "hierarchy": {"memory_id": "m1", "nodes": nodes},
    }
    selection = select_hierarchy_excerpt(
        payload,
        "abcdef",
        18,
        preferred_span_ids=["n0"],
    )
    assert selection is not None
    excerpt, provenance = selection
    assert len(excerpt) <= 18
    assert provenance["truncated_span"] is True
    assert provenance["hierarchy_source"] == "preferred_span_vector"

    payload_overlap = {
        "text": text,
        "hierarchy": {"memory_id": "m1", "nodes": nodes},
    }
    selection2 = select_hierarchy_excerpt(
        payload_overlap,
        "abcdef",
        40,
        preferred_span_ids=["n0", "n1"],
    )
    assert selection2 is not None
    excerpt2, provenance2 = selection2
    assert provenance2["selected_span_ids"] == ["n0", "n1"]
    assert "abcdefghij" in excerpt2


def test_prometheus_fallback_parser_covers_counters_gauges_histograms_and_malformed():
    from hippocampai import telemetry_export

    exposition = "\n".join(
        [
            "# TYPE requests_total counter",
            'requests_total{path="/x",note="a\\"b",escaped="n\\ntab\\t"} 4',
            "requests_total_total 2",
            "# TYPE temperature gauge",
            "temperature 3.5",
            "# TYPE latency histogram",
            'latency_bucket{le="0.1"} 1',
            'latency_bucket{le="0.5"} 3',
            'latency_bucket{le="+Inf"} 4',
            "latency_sum 0.9",
            "latency_count 4",
            "no_type_metric 2",
            "malformed{unclosed 1",
            "# TYPE ignored_only",
            "bad_value gauge NaN",
        ]
    )
    metrics = telemetry_export._prometheus_text_to_otlp_metrics_fallback(
        exposition, "123456"
    )
    names = {metric["name"] for metric in metrics}
    assert "requests_total" in names
    assert "requests_total_total" in names
    assert "temperature" in names
    assert "latency" in names
    payload = telemetry_export.prometheus_text_to_otlp_metrics(
        exposition,
        service_name="svc",
        service_version="1.2.3",
        extra_resource_attributes={"env": "test"},
    )
    assert payload["resourceMetrics"][0]["resource"]["attributes"]
    assert payload["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]
    assert (
        telemetry_export._prometheus_text_to_otlp_metrics_fallback("", "1") == []
    )
    assert telemetry_export._split_prometheus_sample_line("# comment") is None
    assert telemetry_export._split_prometheus_sample_line("badline") is None
    name, labels = telemetry_export._parse_metric_token('metric{a="x",b=y}')
    assert name == "metric"
    assert labels == {"a": "x", "b": "y"}
    assert telemetry_export._parse_metric_token("metric{unterminated") == (
        "metric",
        {},
    )
