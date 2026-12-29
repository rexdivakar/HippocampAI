"""Phase 81: meaningful coverage for startup, deployment, storage and retrieval paths."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit


def _pg_config(**overrides):
    values = {
        "db_type": "postgres",
        "postgres_host": "db.example.invalid",
        "postgres_port": 5439,
        "postgres_db": "hippo",
        "postgres_user": "hippo_user",
        "postgres_password": "secret",
        "sqlite_path": "unused.db",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class _FakePGConnection:
    def __init__(self, *, tables=None, views=None, versions=None):
        from hippocampai.deployment.metadata import REQUIRED_TABLES, REQUIRED_VIEWS

        self.tables = set(REQUIRED_TABLES if tables is None else tables)
        self.views = set(REQUIRED_VIEWS if views is None else views)
        self.versions = list(versions or [])
        self.executed = []
        self.closed = False

    async def fetch(self, query, *args):
        if "information_schema.tables" in query:
            return [{"table_name": name} for name in sorted(self.tables)]
        if "information_schema.views" in query:
            return [{"table_name": name} for name in sorted(self.views)]
        if "SELECT version FROM schema_migrations" in query:
            return [{"version": version} for version in sorted(self.versions)]
        return []

    async def execute(self, query, *args):
        self.executed.append((query, args))
        if query.startswith("CREATE TABLE IF NOT EXISTS schema_migrations"):
            self.tables.add("schema_migrations")
        elif query.startswith("INSERT INTO schema_migrations"):
            self.tables.add("schema_migrations")
            if args and str(args[0]) not in self.versions:
                self.versions.append(str(args[0]))
        elif query.startswith("DELETE FROM schema_migrations"):
            self.tables.add("schema_migrations")
            if args and str(args[0]) in self.versions:
                self.versions.remove(str(args[0]))
        elif query.startswith("DROP TABLE IF EXISTS schema_migrations"):
            self.tables.discard("schema_migrations")

    async def close(self):
        self.closed = True


def test_metadata_postgres_env_tool_resolution_and_backup(tmp_path, monkeypatch):
    from hippocampai.deployment import metadata

    cfg = _pg_config()
    env = metadata._postgres_env(cfg)
    assert env["PGHOST"] == "db.example.invalid"
    assert env["PGPORT"] == "5439"
    assert env["PGDATABASE"] == "hippo"
    assert env["PGUSER"] == "hippo_user"
    assert env["PGPASSWORD"] == "secret"

    tool = tmp_path / "pg_dump"
    tool.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("PG_DUMP_BIN", str(tool))
    assert metadata._resolve_pg_tool("pg_dump") == str(tool)

    monkeypatch.delenv("PG_DUMP_BIN", raising=False)
    monkeypatch.setattr(metadata.shutil, "which", lambda name: None)
    monkeypatch.setattr(Path, "exists", lambda self: False)
    with pytest.raises(metadata.BackupError, match="was not found in PATH"):
        metadata._resolve_pg_tool("pg_dump")
    monkeypatch.undo()

    out = tmp_path / "pg-backup"
    monkeypatch.setattr(metadata, "_resolve_pg_tool", lambda name: "pg_dump")
    monkeypatch.setattr(metadata, "migration_status", lambda config: {"current": "0005"})
    monkeypatch.setattr(
        metadata,
        "postgres_metadata_logical_state",
        lambda config: {
            "dialect": "postgres",
            "tables": {"users": {"row_count": 1, "content_sha256": "b" * 32}},
            "state_sha256": "a" * 64,
        },
    )

    def fake_pg_dump(command, **kwargs):
        target = Path(command[command.index("--file") + 1])
        target.write_bytes(b"PGDMP-fake")
        assert kwargs["env"]["PGPASSWORD"] == "secret"
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(metadata.subprocess, "run", fake_pg_dump)
    manifest = metadata.backup_postgres_metadata(cfg, out)
    assert manifest["dialect"] == "postgres"
    entry = manifest["files"][0]
    assert entry["kind"] == "postgres"
    assert entry["sha256"] == hashlib.sha256(b"PGDMP-fake").hexdigest()
    assert entry["schema_version"] == "0005"
    assert json.loads((out / "manifest.json").read_text())["format"] == 1
    with pytest.raises(metadata.BackupError, match="not empty"):
        metadata.backup_postgres_metadata(cfg, out)

    fail_dir = tmp_path / "pg-backup-fail"
    monkeypatch.setattr(
        metadata.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 1, "", "pg_dump: password=super-secret failed"
        ),
    )
    with pytest.raises(metadata.BackupError, match="pg_dump failed"):
        metadata.backup_postgres_metadata(cfg, fail_dir)
    assert not fail_dir.exists()

    timeout_dir = tmp_path / "pg-backup-timeout"
    monkeypatch.setattr(
        metadata.subprocess,
        "run",
        lambda command, **kwargs: (_ for _ in ()).throw(
            subprocess.TimeoutExpired(command, 300)
        ),
    )
    with pytest.raises(metadata.BackupError, match="timed out"):
        metadata.backup_postgres_metadata(cfg, timeout_dir)


def _write_pg_backup(directory: Path, *, sha=None, dialect="postgres", files=None):
    directory.mkdir(parents=True, exist_ok=True)
    dump = directory / "metadata.dump"
    dump.write_bytes(b"PGDMP-restore")
    entry = {
        "kind": "postgres",
        "file": "metadata.dump",
        "sha256": sha or hashlib.sha256(b"PGDMP-restore").hexdigest(),
        "size_bytes": 13,
        "schema_version": "0005",
    }
    manifest = {
        "format": 1,
        "kind": "hippocampai-metadata-backup",
        "dialect": dialect,
        "files": files if files is not None else [entry],
    }
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory


def test_metadata_postgres_restore_validation_safety_and_restore(tmp_path, monkeypatch):
    from hippocampai.deployment import metadata

    cfg = _pg_config()
    backup = _write_pg_backup(tmp_path / "pg-restore")

    with pytest.raises(metadata.RestoreError, match="manifest missing"):
        metadata.restore_postgres_metadata(tmp_path / "missing", cfg)
    bad = tmp_path / "bad-pg"
    bad.mkdir()
    (bad / "manifest.json").write_text(json.dumps({"kind": "other", "dialect": "postgres"}))
    with pytest.raises(metadata.RestoreError, match="not a PostgreSQL"):
        metadata.restore_postgres_metadata(bad, cfg, force=True)
    wrong_dialect = _write_pg_backup(tmp_path / "sqlite-dialect", dialect="sqlite")
    with pytest.raises(metadata.RestoreError, match="not a PostgreSQL"):
        metadata.restore_postgres_metadata(wrong_dialect, cfg, force=True)
    with pytest.raises(metadata.RestoreError, match="destructive"):
        metadata.restore_postgres_metadata(backup, cfg, force=False)
    no_entry = _write_pg_backup(tmp_path / "no-entry", files=[])
    with pytest.raises(metadata.RestoreError, match="dump entry missing"):
        metadata.restore_postgres_metadata(no_entry, cfg, force=True)
    unsafe = _write_pg_backup(
        tmp_path / "unsafe",
        files=[
            {
                "kind": "postgres",
                "file": "../escape.dump",
                "sha256": "0" * 64,
            }
        ],
    )
    with pytest.raises(metadata.RestoreError, match="Unsafe backup file path"):
        metadata.restore_postgres_metadata(unsafe, cfg, force=True)
    missing_dump = _write_pg_backup(tmp_path / "missing-dump")
    (missing_dump / "metadata.dump").unlink()
    with pytest.raises(metadata.RestoreError, match="dump file missing"):
        metadata.restore_postgres_metadata(missing_dump, cfg, force=True)
    corrupt = _write_pg_backup(tmp_path / "corrupt", sha="f" * 64)
    with pytest.raises(metadata.RestoreError, match="checksum mismatch"):
        metadata.restore_postgres_metadata(corrupt, cfg, force=True)

    events = []
    conn = _FakePGConnection()

    async def fake_connect(config):
        return conn

    safety_calls = []

    def fake_safety_backup(config, safety_dir):
        safety_calls.append(safety_dir)
        return {"backup_dir": str(safety_dir)}

    monkeypatch.setattr(metadata, "_postgres_connect", fake_connect)
    monkeypatch.setattr(metadata, "backup_postgres_metadata", fake_safety_backup)
    monkeypatch.setattr(metadata, "_resolve_pg_tool", lambda name: f"/fake/{name}")

    def fake_restore(command, **kwargs):
        events.append((command, kwargs["env"]["PGDATABASE"]))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(metadata.subprocess, "run", fake_restore)
    result = metadata.restore_postgres_metadata(backup, cfg, force=True)
    assert result["dialect"] == "postgres"
    assert result["pre_restore_backup"] == str(safety_calls[0])
    assert [query for query, _ in conn.executed] == [
        "DROP SCHEMA IF EXISTS public CASCADE",
        "CREATE SCHEMA public",
    ]
    assert conn.closed is True
    assert events[0][0][0] == "/fake/pg_restore"
    assert events[0][1] == "hippo"

    def fail_safety(config, safety_dir):
        raise metadata.BackupError("no pg_dump")

    conn2 = _FakePGConnection()
    monkeypatch.setattr(metadata, "_postgres_connect", lambda config: _return_async(conn2))
    monkeypatch.setattr(metadata, "backup_postgres_metadata", fail_safety)
    monkeypatch.setattr(
        metadata.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, "", ""),
    )
    result2 = metadata.restore_postgres_metadata(backup, cfg, force=True)
    assert result2["pre_restore_backup"] is None

    monkeypatch.setattr(
        metadata.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 1, "", "pg_restore: failure"
        ),
    )
    with pytest.raises(metadata.RestoreError, match="pg_restore failed"):
        metadata.restore_postgres_metadata(backup, cfg, force=True)


async def _return_async(value):
    return value


def test_metadata_postgres_migration_status_upgrade_and_rollback(monkeypatch):
    from hippocampai.deployment import metadata

    cfg = _pg_config()
    conn = _FakePGConnection(
        tables=set(metadata.REQUIRED_TABLES),
        views=set(metadata.REQUIRED_VIEWS),
    )
    monkeypatch.setattr(metadata, "_postgres_connect", lambda config: _return_async(conn))
    status = asyncio.run(metadata._postgres_migration_status(cfg))
    assert status["initialized"] is True
    assert status["applied"] == []
    assert status["pending"] == sorted(metadata.MIGRATION_BY_VERSION)

    dry = asyncio.run(metadata._postgres_upgrade(cfg, target="0005", dry_run=True))
    assert dry["would_apply"] == sorted(metadata.MIGRATION_BY_VERSION)

    upgraded = asyncio.run(metadata._postgres_upgrade(cfg, target="0005", dry_run=False))
    assert upgraded["current"] == "0005"
    assert upgraded["adopted_existing"] is True
    assert upgraded["applied_now"] == ["0001", "0002", "0003", "0004", "0005"]
    assert any("CREATE TABLE IF NOT EXISTS schema_migrations" in q for q, _ in conn.executed)

    partial = _FakePGConnection(
        tables=set(metadata.REQUIRED_TABLES),
        views=set(metadata.REQUIRED_VIEWS),
    )
    monkeypatch.setattr(metadata, "_postgres_connect", lambda config: _return_async(partial))
    with pytest.raises(metadata.MigrationError, match="missing baseline objects"):
        partial.tables.discard("users")
        # make users present but drop another required table
        partial.tables.add("users")
        missing_target = sorted(metadata.REQUIRED_TABLES - {"users"})[0]
        partial.tables.discard(missing_target)
        asyncio.run(metadata._postgres_upgrade(cfg, target="0005", dry_run=False))

    with pytest.raises(metadata.MigrationError, match="destructive"):
        asyncio.run(
            metadata._postgres_rollback(
                cfg, target="base", allow_destructive=False, dry_run=False
            )
        )
    with pytest.raises(metadata.MigrationError, match="Unknown rollback target"):
        asyncio.run(
            metadata._postgres_rollback(
                cfg, target="9999", allow_destructive=True, dry_run=False
            )
        )

    rollback_conn = _FakePGConnection(
        tables=set(metadata.REQUIRED_TABLES) | {"schema_migrations"},
        views=set(metadata.REQUIRED_VIEWS),
        versions=["0001", "0002", "0003", "0004", "0005"],
    )
    monkeypatch.setattr(metadata, "_postgres_connect", lambda config: _return_async(rollback_conn))
    plan = asyncio.run(
        metadata._postgres_rollback(
            cfg, target="0003", allow_destructive=True, dry_run=True
        )
    )
    assert plan["would_rollback"] == ["0005", "0004"]
    rolled = asyncio.run(
        metadata._postgres_rollback(
            cfg, target="0003", allow_destructive=True, dry_run=False
        )
    )
    assert rolled["rolled_back"] == ["0005", "0004"]
    assert rollback_conn.versions == ["0001", "0002", "0003"]
    base_rolled = asyncio.run(
        metadata._postgres_rollback(
            cfg, target="base", allow_destructive=True, dry_run=False
        )
    )
    assert base_rolled["rolled_back"] == ["0003", "0002", "0001"]
    assert "schema_migrations" not in rollback_conn.tables
    with pytest.raises(metadata.MigrationError, match="No applied migrations"):
        asyncio.run(
            metadata._postgres_rollback(
                cfg, target="base", allow_destructive=True, dry_run=False
            )
        )


def test_metadata_restore_validation_branches_and_backup_cleanup(tmp_path):
    from hippocampai.deployment import metadata

    auth = tmp_path / "auth.db"
    conn = sqlite3.connect(auth)
    conn.execute("CREATE TABLE t (a TEXT)")
    conn.commit()
    conn.close()
    with pytest.raises(metadata.BackupError, match="Unsupported extra"):
        metadata.backup_metadata(auth, None, tmp_path / "out", extra_sqlite={"auth": str(auth)})
    with pytest.raises(ValueError):
        metadata.cleanup_metadata_backups(tmp_path, max_backups=-1)

    def _restore(manifest_text):
        backup = tmp_path / f"case-{abs(hash(manifest_text))}"
        backup.mkdir(exist_ok=True)
        (backup / "manifest.json").write_text(manifest_text, encoding="utf-8")
        return metadata.restore_metadata(backup, tmp_path / "restore-auth.db")

    with pytest.raises(metadata.RestoreError, match="not found"):
        metadata.restore_metadata(tmp_path / "missing", tmp_path / "auth.db")
    with pytest.raises(metadata.RestoreError, match="Invalid backup manifest"):
        _restore("{not-json")
    with pytest.raises(metadata.RestoreError, match="Unsupported backup manifest"):
        _restore(json.dumps({"kind": "other", "format": 1}))
    with pytest.raises(metadata.RestoreError, match="has no files"):
        _restore(
            json.dumps(
                {"kind": "hippocampai-metadata-backup", "format": 1, "files": []}
            )
        )
    with pytest.raises(metadata.RestoreError, match="Unknown backup file kind"):
        _restore(
            json.dumps(
                {
                    "kind": "hippocampai-metadata-backup",
                    "format": 1,
                    "files": [{"kind": "unknown", "file": "x.db", "sha256": "0"}],
                }
            )
        )
    with pytest.raises(metadata.RestoreError, match="no jobs_path"):
        _restore(
            json.dumps(
                {
                    "kind": "hippocampai-metadata-backup",
                    "format": 1,
                    "files": [{"kind": "jobs", "file": "x.db", "sha256": "0"}],
                }
            )
        )
    with pytest.raises(metadata.RestoreError, match="no target path"):
        _restore(
            json.dumps(
                {
                    "kind": "hippocampai-metadata-backup",
                    "format": 1,
                    "files": [{"kind": "lexical", "file": "x.db", "sha256": "0"}],
                }
            )
        )
    duplicate_dir = tmp_path / "duplicate"
    duplicate_dir.mkdir()
    auth_sha = hashlib.sha256(auth.read_bytes()).hexdigest()
    (duplicate_dir / "x.db").write_bytes(auth.read_bytes())
    (duplicate_dir / "manifest.json").write_text(
        json.dumps(
            {
                "kind": "hippocampai-metadata-backup",
                "format": 1,
                "files": [
                    {"kind": "auth", "file": "x.db", "sha256": auth_sha},
                    {"kind": "auth", "file": "x.db", "sha256": auth_sha},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(metadata.RestoreError, match="Duplicate kind"):
        metadata.restore_metadata(
            duplicate_dir, tmp_path / "restore-auth.db", force=True
        )
    with pytest.raises(metadata.RestoreError, match="Unsafe backup filename"):
        _restore(
            json.dumps(
                {
                    "kind": "hippocampai-metadata-backup",
                    "format": 1,
                    "files": [{"kind": "auth", "file": "../x.db", "sha256": "0"}],
                }
            )
        )
    with pytest.raises(metadata.RestoreError, match="Backup file missing"):
        _restore(
            json.dumps(
                {
                    "kind": "hippocampai-metadata-backup",
                    "format": 1,
                    "files": [{"kind": "auth", "file": "x.db", "sha256": "0"}],
                }
            )
        )

    # Cleanup ignores unrelated dirs and prunes expired/excess valid backups.
    root = tmp_path / "backups"
    root.mkdir()
    unrelated = root / "unrelated"
    unrelated.mkdir()
    (root / "empty").mkdir()
    for index, created in enumerate(["2020-01-01T00:00:00+00:00", "2099-01-01T00:00:00+00:00"]):
        child = root / f"b{index}"
        child.mkdir()
        (child / "manifest.json").write_text(
            json.dumps(
                {
                    "kind": "hippocampai-metadata-backup",
                    "created_at": created,
                }
            )
        )
    invalid = root / "invalid"
    invalid.mkdir()
    (invalid / "manifest.json").write_text("{bad")
    result = metadata.cleanup_metadata_backups(
        root, max_backups=1, older_than_days=1, dry_run=False
    )
    assert str(root / "b0") in result["deleted"]
    assert str(root / "b1") in result["kept"]
    assert unrelated.exists()
    assert not metadata.cleanup_metadata_backups(tmp_path / "missing-root")["deleted"]
    dry = metadata.cleanup_metadata_backups(root, max_backups=0, dry_run=True)
    assert str(root / "b1") in dry["deleted"]
    assert (root / "b1").exists()


@pytest.mark.asyncio
async def test_api_lifespan_initializes_reconciles_and_shuts_down_services(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from hippocampai.api import async_app as app_module
    from hippocampai.api import deps
    from hippocampai.config import Config

    cfg = Config(_env_file=None)
    cfg.db_type = "sqlite"
    cfg.sqlite_path = str(tmp_path / "metadata.db")
    cfg.jobs_sqlite_path = str(tmp_path / "jobs.db")
    cfg.cache_backend = "local"
    cfg.jobs_backend = "sqlite"
    cfg.enable_mutation_coordination = True
    cfg.enable_background_tasks = True
    cfg.llm_provider = "none"
    cfg.embedding_provider = "local"
    cfg.auto_dedup_enabled = False
    cfg.auto_consolidation_enabled = False

    events = []

    class FakeQdrant:
        def __init__(self, **kwargs):
            events.append(("qdrant", sorted(kwargs)))

    class FakeEmbedder:
        pass

    class FakeReranker:
        def __init__(self, **kwargs):
            events.append(("reranker", kwargs.get("max_query_chars")))

    class FakeCache:
        backend_name = "local"
        raw_client = None

        async def close(self):
            events.append("cache.close")

    class FakeMutationStore:
        db_path = str(tmp_path / "metadata.db")

        def close(self):
            events.append("mutation.close")

    class FakeLifecycleStore:
        def close(self):
            events.append("lifecycle.close")
            raise RuntimeError("close failed")

    class FakeService:
        def __init__(self):
            self.cleanup = None
            self.reconcile_calls = []

        def register_artifact_cleanup(self, callback):
            self.cleanup = callback

        async def reconcile_pending_mutations(self, limit=100):
            self.reconcile_calls.append(("mutations", limit))
            raise RuntimeError("mutation reconcile unavailable")

        async def reconcile_span_index(self, limit=200):
            self.reconcile_calls.append(("spans", limit))
            raise RuntimeError("span reconcile unavailable")

    class FakeDBPool:
        async def close(self):
            events.append("db_pool.close")

    class FakeJobQueue:
        def __init__(self, path, **kwargs):
            events.append(("job_queue.init", path, kwargs.get("max_pending_jobs")))

        async def connect(self):
            events.append("job_queue.connect")

        async def recover_expired_leases(self):
            return 2

        async def close(self):
            events.append("job_queue.close")

    class FakeBackgroundTasks:
        def __init__(self, **kwargs):
            self.service = kwargs["service"]
            events.append(("background.init", kwargs["jobs_backend"] if "jobs_backend" in kwargs else kwargs["job_queue"].__class__.__name__))

        async def start(self):
            events.append("background.start")

        async def stop(self):
            events.append("background.stop")

    class FakeSharedClient:
        def __init__(self):
            self.forgotten = []

        def forget_memory_artifacts(self, memory_id, memory, user_id):
            self.forgotten.append((memory_id, memory, user_id))

    shared_client = FakeSharedClient()
    service = FakeService()
    cache = FakeCache()

    async def fake_create_cache(**kwargs):
        events.append(("cache.init", kwargs.get("backend")))
        return cache

    async def fake_init_auth(app, config, raw_redis_client=None):
        events.append(("auth.init", raw_redis_client))

    async def fake_init_audit(app):
        events.append("audit.init")

    monkeypatch.setattr(app_module, "get_config", lambda: cfg)
    monkeypatch.setattr(
        "hippocampai.deployment.validate_deployment_profile",
        lambda config, api_server=True: SimpleNamespace(
            valid=True,
            warnings=["standalone warning"],
            requested="auto",
            resolved="standalone",
        ),
    )
    monkeypatch.setattr(app_module, "QdrantStore", FakeQdrant)
    monkeypatch.setattr(app_module, "get_embedder", lambda **kwargs: FakeEmbedder())
    monkeypatch.setattr(app_module, "Reranker", FakeReranker)
    monkeypatch.setattr(app_module, "create_memory_kv_store", fake_create_cache)
    monkeypatch.setattr(app_module, "create_llm", lambda config: None)
    monkeypatch.setattr(
        app_module,
        "create_engine_repositories",
        lambda config: (FakeMutationStore(), FakeLifecycleStore()),
    )
    monkeypatch.setattr(app_module, "build_engine_service", lambda *args, **kwargs: service)
    monkeypatch.setattr(deps, "get_existing_memory_client", lambda: shared_client)
    monkeypatch.setattr(
        "hippocampai.jobs.queue.SQLiteJobQueue",
        FakeJobQueue,
    )
    monkeypatch.setattr(app_module, "BackgroundTaskManager", FakeBackgroundTasks)
    monkeypatch.setattr(app_module, "initialize_auth_runtime", fake_init_auth)
    monkeypatch.setattr(app_module, "initialize_audit_runtime", fake_init_audit)
    monkeypatch.setattr(
        app_module, "configure_websocket_runtime", lambda app: events.append("ws.init")
    )
    fake_app = SimpleNamespace(state=SimpleNamespace())
    fake_app.state.db_pool = FakeDBPool()

    async with app_module.lifespan(fake_app):
        assert fake_app.state.deployment_profile == "standalone"
        assert fake_app.state.cache_store is cache
        assert fake_app.state.mutation_store is not None
        assert fake_app.state.background_tasks is not None
        assert service.reconcile_calls == [("mutations", 100), ("spans", 200)]
        assert service.cleanup is not None
        service.cleanup("m1", None, "u1")
        assert shared_client.forgotten == [("m1", None, "u1")]

    assert "background.stop" in events
    assert "job_queue.close" in events
    assert "cache.close" in events
    assert "mutation.close" in events
    assert "lifecycle.close" in events
    assert "db_pool.close" in events
    assert fake_app.state.background_tasks is None
    assert app_module._service is None
    assert app_module._redis_store is None
    assert app_module._background_tasks is None
    assert app_module._job_queue is None


@pytest.mark.asyncio
async def test_api_lifespan_rejects_invalid_profile_and_handles_disabled_background(monkeypatch):
    from types import SimpleNamespace

    from hippocampai.api import async_app as app_module
    from hippocampai.config import Config

    cfg = Config(_env_file=None)
    cfg.db_type = "sqlite"
    cfg.enable_mutation_coordination = False
    cfg.enable_background_tasks = False
    cfg.embedding_provider = "openai"
    cfg.cache_backend = "local"
    cfg.llm_provider = "none"

    async def fake_create_cache(**kwargs):
        cache = SimpleNamespace(
            backend_name="local",
            raw_client=None,
            close=lambda: _async_noop(),
        )
        return cache

    async def _async_noop():
        return None

    class FakeService:
        def register_artifact_cleanup(self, callback):
            self.callback = callback

    async def fake_init_auth(app, config, raw_redis_client=None):
        return None

    async def fake_init_audit(app):
        return None

    monkeypatch.setattr(app_module, "get_config", lambda: cfg)
    monkeypatch.setattr(
        "hippocampai.deployment.validate_deployment_profile",
        lambda config, api_server=True: SimpleNamespace(
            valid=False, warnings=[], requested="embedded", resolved="embedded", errors=["bad"]
        ),
    )
    app = SimpleNamespace(state=SimpleNamespace())
    with pytest.raises(RuntimeError, match="Invalid deployment profile"):
        await app_module.lifespan(app).__aenter__()

    monkeypatch.setattr(
        "hippocampai.deployment.validate_deployment_profile",
        lambda config, api_server=True: SimpleNamespace(
            valid=True, warnings=[], requested="standalone", resolved="standalone", errors=[]
        ),
    )
    monkeypatch.setattr(app_module, "QdrantStore", lambda **kwargs: SimpleNamespace())
    monkeypatch.setattr(
        "hippocampai.embed.embedder.create_embedder",
        lambda config: SimpleNamespace(),
    )
    monkeypatch.setattr(app_module, "Reranker", lambda **kwargs: SimpleNamespace())
    monkeypatch.setattr(app_module, "create_memory_kv_store", fake_create_cache)
    monkeypatch.setattr(app_module, "create_llm", lambda config: object())
    monkeypatch.setattr(app_module, "build_engine_service", lambda *a, **k: FakeService())
    monkeypatch.setattr(app_module, "initialize_auth_runtime", fake_init_auth)
    monkeypatch.setattr(app_module, "initialize_audit_runtime", fake_init_audit)
    monkeypatch.setattr(app_module, "configure_websocket_runtime", lambda app: None)
    monkeypatch.setattr(
        "hippocampai.api.deps.get_existing_memory_client", lambda: None
    )

    async with app_module.lifespan(app):
        assert app.state.mutation_store is None
        assert app.state.lifecycle_store is None
        assert app.state.background_tasks is None

    assert app.state.background_tasks is None


def test_persistent_lexical_store_corpus_checkpoints_search_and_session_neighbors(tmp_path):
    from hippocampai.retrieval.lexical_store import (
        LexicalCheckpointConflict,
        PersistentLexicalStore,
    )

    with pytest.raises(ValueError, match="file-backed"):
        PersistentLexicalStore(":memory:")
    path = tmp_path / "lexical.db"
    store = PersistentLexicalStore(str(path), max_documents=3, cache_kib=128)
    user, collection = "u1", "facts"
    store.upsert(
        user,
        collection,
        "d1",
        "Alice likes tea with identifier 12345",
        {"session_id": "s1", "text": "Alice likes tea", "importance": 4},
    )
    store.upsert_many(
        user,
        collection,
        [
            ("d2", "Bob drinks coffee in session", {"session_id": "s1"}),
            ("d3", "Carol plays piano identifier 99999", {"session_id": "s1"}),
        ],
    )
    # Updating an existing doc replaces postings and identifiers.
    store.upsert(
        user,
        collection,
        "d2",
        "Bob drinks green tea in session",
        {"session_id": "s1", "text": "Bob drinks green tea"},
    )
    assert store.list_documents(user, collection)[0] == (
        "d1",
        "Alice likes tea with identifier 12345",
    )
    warmed = store.warm()
    assert warmed is True
    assert store.warm() is False

    results = store.search(user, collection, "tea")
    assert results and results[0]["doc_id"] in {"d1", "d2"}
    assert "text" in results[0]["payload"] or results[0]["payload"] is None
    exact = store.search(user, collection, "identifier 12345", identifiers=["12345"])
    assert exact and exact[0]["doc_id"] == "d1"
    assert store.search(user, collection, "") == []
    assert store.search(user, collection, "missing_terms_zzz", identifiers=["none"]) == []

    neighbors = store.session_neighbors(
        user,
        collection,
        "s1",
        {"d2"},
        radius=1,
        limit=5,
    )
    assert {item["doc_id"] for item in neighbors} == {"d1", "d3"}
    assert all(item["distance"] == 1 for item in neighbors)
    assert store.session_neighbors(user, collection, "", {"d1"}) == []
    assert store.session_neighbors(user, collection, "s1", {"missing"}) == []

    payloads = store.get_payload_many(user, collection, ["d1", "d3", "missing", "d1"])
    assert set(payloads) == {"d1", "d3"}
    assert store.get_payload_many(user, collection, []) == {}

    store.mark_synced(user, applied_version=5)
    assert store.get_sync_state(user)["applied_version"] == 5
    with pytest.raises(LexicalCheckpointConflict, match="Cannot regress"):
        store.mark_synced(user, applied_version=4)
    assert store.initialize_checkpoint_if_uninitialized(user, applied_version=9) is False

    store.replace_corpus(
        user,
        collection,
        [("new1", "fresh document about gardening", {"session_id": "s2"})],
        applied_version=6,
    )
    assert [doc_id for doc_id, _ in store.list_documents(user, collection)] == ["new1"]
    store.replace_all_corpora(
        user,
        {
            collection: [("a1", "alpha document", {"session_id": "s3"})],
            "prefs": [("p1", "beta preference", {"session_id": "s3"})],
        },
        applied_version=7,
    )
    assert [doc_id for doc_id, _ in store.list_documents(user, "prefs")] == ["p1"]
    store.apply_changes(
        user,
        deletes=[("p1", "prefs"), ("a1", None)],
        upserts={collection: [("a2", "updated alpha document", {"session_id": "s4"})]},
        applied_version=8,
        expected_previous_version=7,
    )
    assert store.get_sync_state(user)["applied_version"] == 8
    assert [doc_id for doc_id, _ in store.list_documents(user, collection)] == ["a2"]
    with pytest.raises(LexicalCheckpointConflict, match="expected"):
        store.apply_changes(
            user,
            deletes=[],
            upserts={},
            applied_version=9,
            expected_previous_version=6,
        )
    with pytest.raises(LexicalCheckpointConflict, match="not initialized"):
        store.apply_changes(
            "new-user",
            deletes=[],
            upserts={},
            applied_version=1,
            allow_initialize=False,
        )
    with pytest.raises(LexicalCheckpointConflict, match="uninitialized"):
        store.apply_changes(
            "new-user",
            deletes=[],
            upserts={},
            applied_version=1,
            expected_previous_version=4,
            allow_initialize=True,
        )

    # Legacy payload snapshots are compacted by migrate/compact.
    store.upsert(
        user,
        collection,
        "legacy",
        "legacy text body",
        {"hierarchy": {"source": "legacy"}, "text": "legacy text body", "tags": ["x"]},
    )
    with store._lock:
        legacy_row = store._conn.execute(
            "SELECT rowid FROM lexical_docs WHERE user_id = ? AND doc_id = ?",
            (user, "legacy"),
        ).fetchone()
        store._conn.execute(
            "UPDATE lexical_docs SET payload = ? WHERE rowid = ?",
            (
                json.dumps(
                    {
                        "hierarchy": {"source": "legacy"},
                        "text": "legacy text body",
                        "tags": ["x"],
                    }
                ),
                int(legacy_row["rowid"]),
            ),
        )
        store._conn.commit()
    assert store.migrate_snapshot_payloads() == 1
    compacted = store.compact()
    assert compacted["documents"] == 2
    assert compacted["payloads_migrated"] == 0
    stats = store.stats()
    assert stats["backend"] == "fts5-persistent"
    assert stats["documents"] == 2

    # Bound enforcement evicts the oldest document.
    for index in range(3):
        store.upsert(user, collection, f"cap-{index}", f"capacity doc {index}", None)
    assert store.stats()["documents"] == 3
    assert store.delete(user, "cap-0", collection) == 1
    assert store.delete(user, "cap-2") == 1
    assert store.delete_collection("prefs") == 0
    assert store.delete_user("new-user") == 0
    assert store.stats()["documents"] == 1
    store.close()


def test_lexical_store_legacy_schema_and_branch_fallbacks(tmp_path, monkeypatch):

    from hippocampai.retrieval import lexical_store as lexical_module
    from hippocampai.retrieval.lexical_store import PersistentLexicalStore

    legacy_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy_path)
    conn.execute(
        "CREATE TABLE lexical_docs (rowid INTEGER PRIMARY KEY AUTOINCREMENT, "
        "user_id TEXT NOT NULL, collection TEXT NOT NULL, doc_id TEXT NOT NULL, "
        "text TEXT NOT NULL, payload TEXT, updated_at TEXT NOT NULL, "
        "UNIQUE(user_id, collection, doc_id))"
    )
    now = "2026-01-01T00:00:00+00:00"
    conn.execute(
        "INSERT INTO lexical_docs (user_id, collection, doc_id, text, payload, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ("u1", "facts", "d1", "apple one", '{"session_id":"s1","text":"apple one"}', now),
    )
    conn.execute(
        "INSERT INTO lexical_docs (user_id, collection, doc_id, text, payload, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ("u1", "facts", "d2", "apple two", "{bad-json", now),
    )
    conn.execute(
        "INSERT INTO lexical_docs (user_id, collection, doc_id, text, payload, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ("u1", "facts", "d3", "apple three", "[1, 2]", now),
    )
    conn.commit()
    conn.close()

    legacy = PersistentLexicalStore(str(legacy_path), cache_kib=128)
    rows = {
        row["doc_id"]: dict(row)
        for row in legacy._conn.execute(
            "SELECT doc_id, session_id, tenant_token FROM lexical_docs"
        ).fetchall()
    }
    assert rows["d1"]["session_id"] == "s1"
    assert rows["d2"]["session_id"] is None
    assert all(row["tenant_token"] for row in rows.values())
    assert legacy.search("u1", "facts", "apple")

    # Legacy/invalid payload rows are skipped safely by session neighbors,
    # payload hydration and snapshot compaction.
    neighbors = legacy.session_neighbors("u1", "facts", "s1", {"d1"}, radius=2)
    assert neighbors == []
    assert legacy.get_payload_many("u1", "facts", ["d1", "d2", "d3"]) == {
        "d1": {"session_id": "s1", "text": "apple one"}
    }
    legacy._conn.execute(
        "UPDATE lexical_docs SET payload = 123 WHERE doc_id = 'd1'"
    )
    legacy._conn.execute(
        "UPDATE lexical_docs SET payload = '[1,2]' WHERE doc_id = 'd2'"
    )
    legacy._conn.commit()
    assert legacy.migrate_snapshot_payloads() == 0

    legacy.upsert(
        "u1", "facts", "legacy-raw", "legacy content", {"tags": ["x"], "text": "legacy content"}
    )
    legacy._conn.execute(
        "UPDATE lexical_docs SET payload = ? WHERE doc_id = 'legacy-raw'",
        ('{"hierarchy":{"x":1},"tags":["x"]}',),
    )
    legacy._conn.commit()
    real_conn = legacy._conn

    class FailingUpdateConn:
        def execute(self, sql, params=None):
            if sql.startswith("UPDATE lexical_docs"):
                raise RuntimeError("simulated compaction failure")
            return real_conn.execute(sql) if params is None else real_conn.execute(sql, params)

        def __getattr__(self, name):
            return getattr(real_conn, name)

    legacy._conn = FailingUpdateConn()
    with pytest.raises(RuntimeError, match="simulated compaction failure"):
        legacy.migrate_snapshot_payloads()
    legacy._conn = real_conn
    assert legacy.migrate_snapshot_payloads() == 1

    # Warm-up handles stat failures and oversize databases without scanning.
    monkeypatch.setattr(lexical_module.os.path, "getsize", lambda path: 0)
    legacy._warmed = False
    assert legacy.warm() is False
    monkeypatch.setattr(lexical_module.os.path, "getsize", lambda path: 10**9)
    legacy._warmed = False
    assert legacy.warm() is False
    monkeypatch.undo()
    legacy.close()

    branch_path = tmp_path / "branches.db"
    branch_store = PersistentLexicalStore(str(branch_path), cache_kib=128)
    branch_store.upsert(
        "u1", "facts", "b1", "alpha apple", {"text": "alpha apple", "session_id": "s1"}
    )
    branch_store.upsert("u1", "facts", "b2", "beta apple", {"session_id": "s1"})
    branch_store.upsert("u1", "facts", "id-doc", "identifier 777 blueprint", None)
    real_branch_conn = branch_store._conn

    class ZeroRankCursor:
        def fetchall(self):
            return [{"doc_id": "b1", "rank": 0.0}, {"doc_id": "b2", "rank": 0.0}]

    class BranchConn:
        def __init__(self, mode):
            self.mode = mode

        def execute(self, sql, params=None):
            if "bm25(" in sql and "MATCH ?" in sql:
                if self.mode == "error":
                    raise sqlite3.OperationalError("fts offline")
                if self.mode == "zero":
                    return ZeroRankCursor()
            if "FROM lexical_identifiers i" in sql and self.mode in {"error", "zero"}:
                raise sqlite3.OperationalError("identifier index offline")
            return (
                real_branch_conn.execute(sql)
                if params is None
                else real_branch_conn.execute(sql, params)
            )

        def __getattr__(self, name):
            return getattr(real_branch_conn, name)

    branch_store._conn = BranchConn("error")
    assert branch_store.search("u1", "facts", "apple", identifiers=["777"]) == []
    branch_store._conn = BranchConn("zero")
    zero_results = branch_store.search("u1", "facts", "apple", identifiers=["777"])
    assert [item["doc_id"] for item in zero_results] == ["b1", "b2"]
    branch_store._conn = real_branch_conn
    real_branch_conn.execute(
        "UPDATE lexical_docs SET payload = ? WHERE doc_id = 'b2'", ("{invalid",)
    )
    real_branch_conn.commit()
    corrupted = branch_store.search(
        "u1", "facts", "beta", identifiers=["not-present"]
    )
    assert corrupted[0]["doc_id"] == "b2" and corrupted[0]["payload"] is None


def test_sqlite_mutation_store_batches_leases_failures_and_content_scrub(tmp_path):
    from hippocampai.consistency import MutationStore
    from hippocampai.consistency.errors import (
        OperationLeaseError,
        StaleOperationError,
        VersionConflictError,
    )

    db = tmp_path / "mutations.db"
    store = MutationStore(str(db))
    assert store.begin_create_operations_batch([]) == []
    assert store.complete_operations_batch([]) == []

    requests = [
        {
            "user_id": "alice",
            "memory_id": f"m{index}",
            "payload": {"text": f"secret value {index}"},
            "claim_owner": "worker-a",
            "lease_seconds": 60,
            "batch_id": "batch-1",
        }
        for index in (1, 2)
    ]
    records = store.begin_create_operations_batch(requests)
    assert [record.reserved_version for record in records] == [1, 1]
    assert [record.fencing_token for record in records] == [1, 1]
    with pytest.raises(VersionConflictError):
        store.begin_create_operations_batch(
            [
                {
                    "user_id": "alice",
                    "memory_id": "m1",
                    "payload": {"text": "conflict"},
                    "claim_owner": "worker-b",
                }
            ]
        )
    # Deterministically expire m1's lease; a fresh batch supersedes it.
    with sqlite3.connect(db) as conn:
        conn.execute(
            "UPDATE memory_mutations SET lease_expires_at = ? WHERE memory_id = 'm1'",
            ("2000-01-01T00:00:00+00:00",),
        )
        conn.commit()
    replacement = store.begin_create_operations_batch(
        [
            {
                "user_id": "alice",
                "memory_id": "m1",
                "payload": {"text": "replacement"},
                "claim_owner": "worker-b",
                "lease_seconds": 60,
            }
        ]
    )[0]
    assert store.get_operation(records[0].operation_id).status == "stale"
    completions = [
        {
            "operation_id": records[1].operation_id,
            "result": {"id": "m2", "user_id": "alice", "text": "secret value 2"},
            "mark_version": {
                "memory_id": "m2",
                "user_id": "alice",
                "collection": "facts",
                "create": True,
                "deleted": False,
            },
            "fencing_token": 1,
            "owner": "worker-a",
        },
        {
            "operation_id": replacement.operation_id,
            "result": {"id": "m1", "user_id": "alice", "text": "secret replacement"},
            "mark_version": {
                "memory_id": "m1",
                "user_id": "alice",
                "collection": "facts",
                "create": True,
                "deleted": False,
            },
            "fencing_token": 1,
            "owner": "worker-b",
        },
    ]
    completed = store.complete_operations_batch(completions)
    assert [record.status for record in completed] == ["completed", "completed"]
    assert store.get_current_version("m1") == 1
    assert store.get_current_version("m2") == 1
    assert int(store.get_user_write_version("alice")) == 2
    assert [event["version"] for event in store.get_change_events_since("alice", 0)] == [1, 2]
    repeated = store.complete_operations_batch(completions)
    assert [record.status for record in repeated] == ["completed", "completed"]
    assert int(store.get_user_write_version("alice")) == 2

    # Fast-path precondition failures fall back to generic validation errors.
    pending = store.begin_create_operations_batch(
        [
            {
                "user_id": "alice",
                "memory_id": "m3",
                "payload": {"text": "pending"},
                "claim_owner": "owner-3",
                "lease_seconds": 60,
            }
        ]
    )[0]
    completion3 = {
        "operation_id": pending.operation_id,
        "result": {"id": "m3"},
        "mark_version": {
            "memory_id": "m3",
            "user_id": "alice",
            "create": True,
            "deleted": False,
        },
        "fencing_token": 1,
        "owner": "owner-3",
    }
    with pytest.raises(StaleOperationError, match="fencing_token_mismatch"):
        store.complete_operations_batch([{**completion3, "fencing_token": 99}])
    with pytest.raises(OperationLeaseError):
        store.complete_operations_batch([{**completion3, "owner": "intruder"}])
    with sqlite3.connect(db) as conn:
        conn.execute(
            "UPDATE memory_mutations SET lease_expires_at = ? WHERE operation_id = ?",
            ("2000-01-01T00:00:00+00:00", pending.operation_id),
        )
        conn.commit()
    with pytest.raises(StaleOperationError, match="lease_expired"):
        store.complete_operations_batch([completion3])
    with pytest.raises(StaleOperationError, match="operation_not_found"):
        store.complete_operations_batch(
            [
                {
                    "operation_id": "missing-op",
                    "mark_version": {"memory_id": "missing", "create": False},
                }
            ]
        )

    # Generic (non-create) batch path and no-mark completion branch.
    update_record, _ = store.begin_operation(
        user_id="alice",
        memory_id="m4",
        operation="update",
        payload={"text": "update secret"},
        expected_version=0,
        claim_owner="updater",
        lease_seconds=60,
    )
    plain_record, _ = store.begin_operation(
        user_id="alice",
        memory_id="m5",
        operation="update",
        payload={"text": "plain"},
        claim_owner="updater",
        lease_seconds=60,
    )
    generic = store.complete_operations_batch(
        [
            {
                "operation_id": update_record.operation_id,
                "result": {"id": "m4", "text": "updated"},
                "mark_version": {
                    "memory_id": "m4",
                    "user_id": "alice",
                    "collection": "facts",
                    "create": False,
                    "deleted": False,
                },
                "fencing_token": update_record.fencing_token,
                "owner": "updater",
            },
            {
                "operation_id": plain_record.operation_id,
                "result": {"id": "m5"},
                "fencing_token": plain_record.fencing_token,
                "owner": "updater",
            },
        ]
    )
    assert [record.status for record in generic] == ["completed", "completed"]
    assert store.get_current_version("m4") == 1
    duplicate = store.begin_create_operations_batch(
        [{"user_id": "alice", "memory_id": "m6", "payload": {"text": "dup"}}]
    )[0]
    dup_completion = {
        "operation_id": duplicate.operation_id,
        "result": {"id": "m6"},
        "mark_version": {
            "memory_id": "m6",
            "user_id": "alice",
            "create": True,
            "deleted": False,
        },
    }
    with pytest.raises(StaleOperationError):
        store.complete_operations_batch([dup_completion, dup_completion])
    assert store.get_operation(duplicate.operation_id).status == "pending"

    # Lease renewal, failure recording and non-mutating reads.
    owned, _ = store.begin_operation(
        user_id="alice",
        memory_id="m9",
        operation="update",
        payload={"text": "owned"},
        expected_version=0,
        claim_owner="owner-9",
        lease_seconds=60,
    )
    assert store.renew_lease(owned.operation_id, "owner-9", 1, 30) is not None
    with pytest.raises(StaleOperationError):
        store.renew_lease(owned.operation_id, "other", 1, 30)
    assert store.renew_lease("missing-op", "owner", 1) is None
    assert store.retry_operation("missing") is None
    with pytest.raises(StaleOperationError):
        store.fail_operation(owned.operation_id, "boom", fencing_token=99)
    with pytest.raises(StaleOperationError):
        store.fail_operation(owned.operation_id, "boom", owner="other")
    failed = store.fail_operation(
        owned.operation_id,
        "boom",
        retryable=True,
        fencing_token=1,
        owner="owner-9",
    )
    assert failed.attempts == 1 and failed.status == "pending"
    exhausted = store.fail_operation(owned.operation_id, "final", retryable=False)
    assert exhausted.status == "failed"
    assert store.fail_operation("missing-op", "err") is None
    assert store.retry_operation(owned.operation_id).status == "pending"
    assert store.compensate_operation(owned.operation_id).status == "compensated"
    assert store.compensate_operation("missing-op") is None
    assert store.list_operations(
        status="compensated", operation="update", user_id="alice", memory_id="m9", limit=5
    )
    assert store.list_operations(limit=1, offset=1)
    stats = store.stats()
    assert stats["backend"] == "sqlite"
    assert stats["tombstones"] == 0
    assert "operations_by_status" in stats

    # Content scrubbing removes hard-forgotten text from durable rows.
    store.add_tombstone(
        "m2", "alice", "forget", metadata={"note": "secret value 2"}
    )
    extra_delete, _ = store.begin_operation(
        user_id="alice",
        memory_id="m2",
        operation="delete",
        payload={
            "collection": "facts",
            "reason": "forget",
            "mode": "hard",
            "text": "secret value 2",
        },
    )
    batch_record = store.create_batch("batch-2", "alice", 2)
    store.update_batch(
        "batch-2",
        completed_delta=1,
        add_result={"memory_id": "m2", "status": "completed", "text": "secret value 2"},
        add_result_list=[{"memory_id": "other", "text": "keep"}],
        add_error={"memory_id": "m2", "error": "secret value 2"},
        status="partial",
    )
    assert batch_record["batch_id"] == "batch-2"
    references = store.find_content_references(
        "secret value 2", memory_id="m2", user_id="alice"
    )
    assert references["operations"] >= 1
    assert references["batches"] >= 1
    assert references["tombstones"] >= 1
    assert references["committed_results"] >= 1
    with sqlite3.connect(db) as conn:
        conn.execute(
            "UPDATE memory_mutations SET status = 'pending', lease_owner = NULL, "
            "lease_expires_at = NULL WHERE operation_id = ?",
            (records[1].operation_id,),
        )
        conn.commit()
    scrubbed = store.scrub_memory(
        "m2", "alice", exclude_operation_id=records[1].operation_id
    )
    assert scrubbed["operations"] >= 2
    assert scrubbed["committed_results"] == 1
    assert scrubbed["tombstones"] == 1
    assert scrubbed["batches"] == 1
    excluded = store.get_operation(records[1].operation_id)
    assert excluded.status == "pending" and excluded.result is None
    compensated = store.get_operation(extra_delete.operation_id)
    assert compensated.status == "compensated"
    assert compensated.payload == {
        "redacted": True,
        "reason": "forget",
        "collection": "facts",
        "mode": "hard",
    }
    after = store.find_content_references(
        "secret value 2", memory_id="m2", user_id="alice"
    )
    assert after == {"operations": 0, "batches": 0, "tombstones": 0, "committed_results": 0}


def test_span_index_state_lifecycle_leases_rebuilds_and_outbox(tmp_path):
    from hippocampai.hierarchy.span_index_state import (
        SpanIndexLeaseError,
        SpanIndexModelMismatch,
        SpanIndexStateConflict,
        SpanIndexStateStore,
    )

    with pytest.raises(ValueError, match="file-backed"):
        SpanIndexStateStore(":memory:")
    db = tmp_path / "span_state.db"
    store = SpanIndexStateStore(str(db))
    user, collection = "u1", "facts"
    assert store.get_scope_state(user, collection) is None
    with pytest.raises(SpanIndexModelMismatch, match="No span index state"):
        store.validate_scope_signature(
            user,
            collection,
            span_collection="spans",
            model_id="m1",
            dimension=2,
        )
    with pytest.raises(SpanIndexStateConflict, match="not registered"):
        store.acquire_scope_lease(user, collection, "owner")

    state = store.ensure_scope_signature(
        user,
        collection,
        span_collection="spans",
        model_id="m1",
        dimension=2,
        schema_version=2,
    )
    assert state["initialized"] is False
    unchanged = store.ensure_scope_signature(
        user,
        collection,
        span_collection="spans",
        model_id="m1",
        dimension=2,
        schema_version=2,
    )
    assert unchanged["signature_changed"] is False
    changed = store.ensure_scope_signature(
        user,
        collection,
        span_collection="spans_v2",
        model_id="m2",
        dimension=3,
        schema_version=2,
    )
    assert changed["signature_changed"] is True
    assert changed["previous"]["model_id"] == "m1"
    assert store.validate_scope_signature(
        user,
        collection,
        span_collection="spans_v2",
        model_id="m2",
        dimension=3,
        schema_version=2,
    )["span_collection"] == "spans_v2"
    with pytest.raises(SpanIndexModelMismatch):
        store.validate_scope_signature(
            user,
            collection,
            span_collection="spans",
            model_id="m1",
            dimension=2,
            schema_version=2,
        )
    with pytest.raises(ValueError, match="owner is required"):
        store.acquire_scope_lease(user, collection, "")
    token = store.acquire_scope_lease(user, collection, "owner-a", lease_seconds=60)
    with pytest.raises(SpanIndexLeaseError, match="leased by owner-a"):
        store.acquire_scope_lease(user, collection, "owner-b", lease_seconds=60)
    assert store.validate_scope_lease(
        user, collection, owner="owner-a", fencing_token=token
    )["lease_owner"] == "owner-a"
    with pytest.raises(SpanIndexStateConflict, match="Stale span index"):
        store.validate_scope_lease(user, collection, owner="other", fencing_token=token)
    assert store.release_scope_lease(user, collection, owner="other", fencing_token=token) is False
    assert store.release_scope_lease(user, collection, owner="owner-a", fencing_token=token)
    assert store.release_scope_lease("missing", "scope", owner="o", fencing_token=1) is False

    token = store.acquire_scope_lease(user, collection, "owner-a", lease_seconds=60)
    assert store.renew_scope_lease(
        user, collection, owner="owner-a", fencing_token=token, lease_seconds=60
    )
    with pytest.raises(SpanIndexStateConflict):
        store.renew_scope_lease(user, collection, owner="other", fencing_token=token)
    with pytest.raises(SpanIndexStateConflict):
        store.renew_scope_lease("missing", "scope", owner="o", fencing_token=1)

    generation = store.begin_rebuild_generation(
        user, collection, owner="owner-a", fencing_token=token
    )
    assert generation == 1
    with pytest.raises(ValueError):
        store.set_rebuild_control(user, collection, "invalid")
    with pytest.raises(SpanIndexStateConflict, match="behind"):
        store.begin_rebuild_generation(
            user, collection, owner="owner-a", fencing_token=token, generation=0
        )
    with pytest.raises(SpanIndexStateConflict, match="Stale span index lease"):
        store.begin_rebuild_generation(
            user, collection, owner="owner-a", fencing_token=token + 99
        )
    job = store.claim_rebuild_job(
        user, collection, owner="owner-a", fencing_token=token
    )
    assert job["generation"] == 1 and job["status"] == "running"
    progress = store.update_rebuild_progress(
        user,
        collection,
        owner="owner-a",
        fencing_token=token,
        generation=generation,
        cursor="cursor-1",
        processed_docs=2,
        processed_spans=5,
        total_docs=10,
    )
    assert progress["processed_spans"] == 5 and progress["total_docs"] == 10
    with pytest.raises(SpanIndexStateConflict, match="no longer active"):
        store.update_rebuild_progress(
            user,
            collection,
            owner="owner-a",
            fencing_token=token,
            generation=99,
            cursor=None,
            processed_docs=0,
            processed_spans=0,
        )
    published = store.publish_rebuild_generation(
        user,
        collection,
        owner="owner-a",
        fencing_token=token,
        generation=generation,
        applied_version=4,
    )
    assert published["published_generation"] == 1
    assert published["initialized"] is True
    assert store.claim_rebuild_job(
        user, collection, owner=None, fencing_token=None
    ) is None

    token = store.acquire_scope_lease(user, collection, "owner-b", lease_seconds=60)
    gen2 = store.begin_rebuild_generation(
        user, collection, owner="owner-b", fencing_token=token
    )
    assert gen2 == 2
    assert store.set_rebuild_control(user, collection, "pause") is True
    claimed2 = store.claim_rebuild_job(
        user, collection, owner="owner-b", fencing_token=token
    )
    assert claimed2["status"] == "running"
    paused = store.set_rebuild_control(user, collection, "pause")
    assert paused is True
    assert store.claim_rebuild_job(user, collection, owner="owner-b", fencing_token=token)
    assert store.mark_rebuild_failed(
        user,
        collection,
        owner="owner-b",
        fencing_token=token,
        generation=gen2,
        error="worker failed",
    ) is True
    assert store.mark_rebuild_failed(
        user,
        collection,
        owner="wrong",
        fencing_token=token,
        generation=gen2,
        error="ignored",
    ) is False
    assert store.mark_rebuild_failed("missing", "scope", owner=None, fencing_token=1, generation=1, error="x") is False
    assert store.get_rebuild_job(user, collection)["status"] == "failed"
    assert store.set_rebuild_control(user, collection, "cancel") is True
    # Stale generation cannot publish over an initialized scope.
    with pytest.raises(SpanIndexStateConflict):
        store.publish_rebuild_generation(
            user,
            collection,
            owner="owner-b",
            fencing_token=token,
            generation=2,
            applied_version=5,
        )
    with pytest.raises(ValueError, match="action must be"):
        store.set_rebuild_control(user, collection, "unknown")
    # apply_checkpoint validation and CAS behavior.
    with pytest.raises(SpanIndexStateConflict, match="expected"):
        store.apply_checkpoint(
            user, collection, expected_previous_version=3, new_version=5
        )
    with pytest.raises(SpanIndexStateConflict, match="must advance"):
        store.apply_checkpoint(
            user, collection, expected_previous_version=4, new_version=4
        )
    with pytest.raises(SpanIndexStateConflict, match="Stale span index fencing"):
        store.apply_checkpoint(
            user,
            collection,
            expected_previous_version=4,
            new_version=5,
            owner="owner-b",
            fencing_token=token + 50,
        )
    applied = store.apply_checkpoint(
        user,
        collection,
        expected_previous_version=4,
        new_version=5,
        owner="owner-b",
        fencing_token=token,
    )
    assert applied["applied_version"] == 5
    store.mark_scope_error(user, collection, "degraded")
    assert store.get_scope_state(user, collection)["last_error"] == "degraded"

    token = store.acquire_scope_lease(user, collection, "owner-c", lease_seconds=60)
    with pytest.raises(SpanIndexStateConflict, match="Stale span index fencing"):
        store.invalidate_scope(
            user, collection, owner="wrong", fencing_token=token
        )
    store.invalidate_scope(
        user, collection, owner="owner-c", fencing_token=token
    )
    assert store.get_scope_state(user, collection)["initialized"] is False
    store.invalidate_scope(user, collection)
    assert store.invalidate_backend(backend="qdrant", span_collection="spans_v2") == 1
    assert store.invalidate_backend(backend="qdrant", span_collection="other") == 0

    # Durable outbox lifecycle, leases, retries and dead-letter behavior.
    with pytest.raises(ValueError, match="Unsupported span outbox action"):
        store.enqueue_outbox(user, collection, "mem1", "invalid")
    assert store.enqueue_outbox_batch([]) == []
    assert store.complete_unleased_outbox_batch([]) == []
    assert store.fail_unleased_outbox_batch([], "err") == {
        "pending": 0,
        "failed": 0,
        "other": 0,
    }
    assert store.fail_unleased_outbox_batch([], "err", retry=False)["other"] == 0
    with pytest.raises(ValueError, match="Unsupported span outbox action"):
        store.enqueue_outbox_batch(
            [{"user_id": user, "collection": collection, "memory_id": "m", "action": "bad"}]
        )
    first_id = store.enqueue_outbox(
        user, collection, "mem1", "upsert", metadata={"n": 1}, max_attempts=2
    )
    second_id = store.enqueue_outbox(user, collection, "mem1", "delete", max_attempts=1)
    assert store.get_outbox(first_id)["status"] == "superseded"
    batch_ids = store.enqueue_outbox_batch(
        [
            {"user_id": user, "collection": collection, "memory_id": "mem2", "action": "upsert"},
            {
                "user_id": user,
                "collection": collection,
                "memory_id": "mem3",
                "action": "delete",
                "operation_id": "fixed-op",
                "max_attempts": 1,
            },
        ],
        max_attempts=3,
    )
    assert len(batch_ids) == 2 and "fixed-op" in batch_ids
    assert store.complete_unleased_outbox_batch([second_id, "missing"]) == [second_id]
    assert store.complete_unleased_outbox_batch([second_id]) == []
    assert store.complete_unleased_outbox(second_id) is False
    assert store.complete_unleased_outbox(batch_ids[0]) is True
    failed_retry = store.fail_unleased_outbox(batch_ids[1], "temporary", retry=True)
    assert failed_retry == "failed"  # max_attempts=1 exhausted immediately
    assert store.fail_unleased_outbox("missing", "err") == "missing"
    assert store.fail_unleased_outbox(batch_ids[0], "err") == "completed"
    counts_batch = store.fail_unleased_outbox_batch(
        [batch_ids[0], "missing-op"], "err"
    )
    assert counts_batch["other"] == 1
    multi = store.enqueue_outbox_batch(
        [
            {"user_id": user, "collection": collection, "memory_id": "retry1"},
            {"user_id": user, "collection": collection, "memory_id": "retry2"},
        ]
    )
    assert store.fail_unleased_outbox_batch(multi, "err", retry=True)["pending"] == 2
    assert store.fail_unleased_outbox_batch(multi, "err", retry=False)["failed"] == 2
    assert store.fail_unleased_outbox_batch(multi, "err")["other"] == 2
    assert store.requeue_expired_outbox() == 0
    assert store.retry_outbox(user_id="other") == 0
    assert store.retry_outbox(user_id=user) == 3
    assert store.retry_outbox() == 0

    with pytest.raises(ValueError, match="owner is required"):
        store.claim_outbox("")
    claimed = store.claim_outbox("worker", limit=10, lease_seconds=60)
    assert claimed and all(item["status"] == "in_progress" for item in claimed)
    item = claimed[0]
    assert store.complete_outbox(
        item["operation_id"], owner="worker", fencing_token=item["fencing_token"]
    )
    assert store.complete_outbox(
        item["operation_id"], owner="worker", fencing_token=item["fencing_token"]
    ) is False
    assert store.complete_outbox("missing", owner="worker", fencing_token=1) is False

    expiring = store.enqueue_outbox(user, collection, "mem-expire", "upsert", max_attempts=2)
    store._conn.execute(
        "UPDATE span_index_outbox SET status = 'in_progress', lease_owner = 'x', "
        "lease_expires_at = '2000-01-01T00:00:00+00:00', attempts = 1 WHERE operation_id = ?",
        (expiring,),
    )
    store._conn.commit()
    assert store.requeue_expired_outbox() == 1
    exhausted = store.enqueue_outbox(user, collection, "mem-dead", "upsert", max_attempts=1)
    store._conn.execute(
        "UPDATE span_index_outbox SET status = 'in_progress', lease_owner = 'x', "
        "lease_expires_at = '2000-01-01T00:00:00+00:00', attempts = 1 WHERE operation_id = ?",
        (exhausted,),
    )
    store._conn.commit()
    assert store.requeue_expired_outbox() == 1
    assert store.get_outbox(exhausted)["status"] == "failed"
    assert store.retry_outbox(user_id=user) == 1
    assert store.retry_outbox() == 0
    assert store.list_outbox(status="pending", user_id=user, collection=collection, limit=5)
    counts = store.outbox_counts(user_id=user)
    assert set(counts) >= {"pending", "in_progress", "completed", "failed", "superseded"}
    assert "pending" in store.outbox_counts()
    assert store.scrub_memory(user, "mem2", collection)["outbox_scrubbed"] == 1
    assert store.scrub_memory(user, "retry1")["outbox_scrubbed"] == 1
    assert store.get_outbox("missing") is None
    assert store.claim_outbox("worker2", limit=1) is not None
    from datetime import datetime, timedelta, timezone

    manual_id = store.enqueue_outbox(
        user, collection, "mem-manual", "upsert", max_attempts=5
    )
    store._conn.execute(
        "UPDATE span_index_outbox SET status = 'in_progress', lease_owner = 'worker3', "
        "lease_expires_at = ?, fencing_token = 1, attempts = 1 WHERE operation_id = ?",
        ((datetime.now(timezone.utc) + timedelta(seconds=60)).isoformat(), manual_id),
    )
    store._conn.commit()
    assert store.fail_outbox(
        "missing", "err", owner="worker3", fencing_token=1
    ) == "missing"
    assert store.fail_outbox(
        manual_id, "err", owner="wrong", fencing_token=1
    ) == "stale"
    assert store.fail_outbox(
        manual_id, "err", owner="worker3", fencing_token=1
    ) == "pending"
    item3 = store.claim_outbox("worker3", limit=1)[0]
    state = store.fail_outbox(
        item3["operation_id"],
        "err",
        owner="worker3",
        fencing_token=item3["fencing_token"],
        retry=False,
    )
    assert state == "failed"

    store.record_deletion_verification(
        user, collection, "mem-del", spans_deleted=True, parent_inactive=True
    )
    stored = store.get_deletion_verification(user, collection, "mem-del")
    assert stored["verified"] is True
    assert store.is_deletion_verified(user, collection, "mem-del") is True
    assert store.is_deletion_verified(user, collection, "missing") is False
    assert store.get_deletion_verification(user, collection, "missing") is None
    assert store.delete_scope_state(user, collection) == 1
    assert store.delete_scope_state(user) == 0
    assert store.delete_scope_state("nobody") == 0
    store.close()


def test_portable_postgres_to_sqlite_migration_helpers_and_safety(tmp_path, monkeypatch):
    from datetime import date, datetime, timezone
    from decimal import Decimal
    from uuid import UUID

    from hippocampai.deployment import portable_migration as pm

    class FakeCursor:
        def __init__(self, conn):
            self.conn = conn
            self.one = None
            self.all = []
            self.sql = ""

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def execute(self, sql, params=None):
            self.sql = sql
            if "to_regclass" in sql:
                table = str(params[0]).split(".", 1)[-1]
                self.one = {"reg": table if table in self.conn.existing else None}
            elif sql.startswith("SELECT COUNT(*)"):
                self.one = {"count": self.conn.counts.get("users", 0)}
            elif "information_schema.columns" in sql:
                self.all = [{"column_name": col} for col in self.conn.columns]
            elif sql.startswith("SELECT * FROM"):
                self.all = self.conn.rows

        def fetchone(self):
            return self.one

        def fetchall(self):
            return self.all

    class FakeConnection:
        def __init__(self):
            self.existing = {"users"}
            self.counts = {"users": 3}
            self.columns = ["id", "email"]
            self.rows = [{"id": "u1", "email": "a@example.com"}]
            self.closed = False

        def cursor(self):
            return FakeCursor(self)

        def close(self):
            self.closed = True

    assert pm._utc_iso(datetime(2026, 1, 2, 3, 4, 5)) == "2026-01-02T03:04:05+00:00"
    assert pm._utc_iso(datetime(2026, 1, 2, tzinfo=timezone.utc)) == "2026-01-02T00:00:00+00:00"
    identifier = UUID("12345678-1234-5678-1234-567812345678")
    assert pm._to_sqlite_value(None) is None
    assert pm._to_sqlite_value(True) == 1
    assert pm._to_sqlite_value(False) == 0
    assert pm._to_sqlite_value(identifier) == str(identifier)
    assert pm._to_sqlite_value(datetime(2026, 1, 2, tzinfo=timezone.utc)) == "2026-01-02T00:00:00+00:00"
    assert pm._to_sqlite_value(date(2026, 1, 2)) == "2026-01-02"
    assert pm._to_sqlite_value(Decimal("1.25")) == pytest.approx(1.25)
    assert pm._to_sqlite_value({"a": 1}) == '{"a": 1}'
    assert pm._to_sqlite_value([1, 2]) == "[1, 2]"
    assert pm._to_sqlite_value(b"bytes") is None
    assert pm._to_sqlite_value(bytearray(b"x")) is None
    assert pm._to_sqlite_value(memoryview(b"x")) is None
    assert pm._to_sqlite_value("plain") == "plain"

    fake_conn = FakeConnection()
    monkeypatch.setattr(pm, "_connect_source", lambda config: fake_conn)
    counts = pm._source_counts(SimpleNamespace())
    assert counts["users"] == 3
    assert counts["organizations"] is None
    assert fake_conn.closed is True
    columns, rows = pm._table_rows(fake_conn, "users")
    assert columns == ["id", "email"]
    assert rows == [{"id": "u1", "email": "a@example.com"}]

    target = tmp_path / "migrated.db"
    config = SimpleNamespace(
        postgres_host="db.example.invalid",
        postgres_port=5439,
        postgres_db="hippo",
        postgres_user="hippo",
        postgres_password="secret",
        sqlite_path=str(target),
    )
    source_counts = {table: None for table in pm.MIGRATED_TABLES}
    source_counts.update(
        {
            "organizations": 1,
            "users": 1,
            "api_keys": 1,
            "sessions": 0,
        }
    )
    table_data = {
        "organizations": (
            ["id", "name", "tier", "max_users", "created_at"],
            [
                {
                    "id": "org-1",
                    "name": "Org",
                    "tier": "pro",
                    "max_users": Decimal("5"),
                    "created_at": datetime(2026, 1, 2, tzinfo=timezone.utc),
                    "ignored": b"dropme",
                }
            ],
        ),
        "users": (
            ["id", "email", "hashed_password", "tier", "is_admin"],
            [
                {
                    "id": "u1",
                    "email": "u@example.com",
                    "hashed_password": "hash",
                    "tier": "free",
                    "is_admin": True,
                }
            ],
        ),
        "api_keys": ([], []),
        "sessions": (["missing_column"], []),
    }
    monkeypatch.setattr(pm, "_source_counts", lambda config: dict(source_counts))
    monkeypatch.setattr(
        pm,
        "_connect_source",
        lambda config: SimpleNamespace(close=lambda: None),
    )
    monkeypatch.setattr(
        pm,
        "_table_rows",
        lambda conn, table: table_data.get(table, ([], [])),
    )

    dry = pm.migrate_postgres_to_sqlite(config, target_path=target, dry_run=True)
    assert dry["dry_run"] is True and dry["would_copy"]["users"] == 1
    assert dry["redis_cache_migrated"] is False

    target.write_bytes(b"existing")
    with pytest.raises(pm.PortableMigrationError, match="already exists"):
        pm.migrate_postgres_to_sqlite(config, target_path=target)
    existing_dry = pm.migrate_postgres_to_sqlite(
        config, target_path=target, dry_run=True, overwrite=True
    )
    assert existing_dry["target_exists"] is True

    migrated = pm.migrate_postgres_to_sqlite(config, target_path=target, overwrite=True)
    assert migrated["dry_run"] is False
    assert migrated["copied"]["organizations"] == 1
    assert migrated["copied"]["users"] == 1
    assert migrated["copied"]["api_keys"] == 0
    assert migrated["total_rows"] == 2
    assert migrated["pre_migration_backup"] is not None
    assert Path(migrated["pre_migration_backup"]).read_bytes() == b"existing"
    conn = sqlite3.connect(target)
    org_rows = conn.execute("SELECT name, tier FROM organizations").fetchall()
    user_rows = conn.execute("SELECT email, is_admin FROM users").fetchall()
    conn.close()
    assert org_rows == [("Org", "pro")]
    assert user_rows == [("u@example.com", 1)]

    # Existing destination is preserved if the final atomic replace fails.
    before = target.read_bytes()
    real_replace = pm.os.replace
    calls = {"count": 0}

    def failing_replace(src, dst):
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("simulated replace failure")
        return real_replace(src, dst)

    monkeypatch.setattr(pm.os, "replace", failing_replace)
    with pytest.raises(RuntimeError, match="simulated replace failure"):
        pm.migrate_postgres_to_sqlite(config, target_path=target, overwrite=True)
    monkeypatch.setattr(pm.os, "replace", real_replace)
    assert target.read_bytes() == before
    assert not list(target.parent.glob(f".{target.name}.*.tmp"))


@pytest.mark.asyncio
async def test_postgres_job_queue_connect_claim_scrub_stats_and_failures(tmp_path, monkeypatch):
    import psycopg2

    from hippocampai.jobs.queue import (
        JobRecord,
        JobStatus,
        PostgresJobQueue,
        SQLiteJobQueue,
        scrub_jobs_database,
    )

    job_time = "2026-01-01T00:00:00+00:00"
    job_row = {
        "id": "job-1",
        "job_key": None,
        "job_type": "expire_memories",
        "payload": "{}",
        "status": "pending",
        "priority": 0,
        "run_at": job_time,
        "interval_seconds": 0,
        "attempts": 0,
        "max_retries": 3,
        "enabled": 1,
        "result": None,
        "last_error": None,
        "created_at": job_time,
        "updated_at": job_time,
        "started_at": None,
        "completed_at": None,
        "lease_owner": None,
        "lease_expires_at": None,
        "fencing_token": 0,
    }

    class FakeAGC:
        def __init__(self, cursor_factory=None, fail_setup=False):
            self.autocommit = False
            self.cursor_factory = cursor_factory
            self.fail_setup = fail_setup
            self.closed = False
            self.executed = []
            self.claim_rows = [dict(job_row)]
            self.job_rows = [
                {"id": "j1", "payload": '{"memory_id":"m1"}', "result": None, "status": "pending"},
                {"id": "j2", "payload": "{}", "result": "secret-needle", "status": "completed"},
                {"id": "j3", "payload": "{}", "result": None, "status": "failed"},
            ]
            self.status_rows = [
                {"status": "pending", "count": 2},
                {"status": "completed", "count": 1},
            ]

        def cursor(self, cursor_factory=None):
            return FakeCursor(self)

        def close(self):
            self.closed = True

    class FakeCursor:
        def __init__(self, conn):
            self.conn = conn
            self._row = None
            self._rows = []
            self.rowcount = 0

        def execute(self, query, params=None):
            self.conn.executed.append((query, params))
            if self.conn.fail_setup and "CREATE TABLE" in query:
                raise RuntimeError("setup failed")
            if "RETURNING *" in query:
                self._row = self.conn.claim_rows.pop(0) if self.conn.claim_rows else None
                self.rowcount = 1 if self._row else 0
            elif "GROUP BY status" in query:
                self._rows = list(self.conn.status_rows)
            elif "COUNT(*) AS count" in query:
                self._row = {"count": len(self.conn.job_rows)}
            elif "SELECT id, payload, result, status" in query:
                self._rows = list(self.conn.job_rows)
            elif query.strip().upper().startswith("UPDATE"):
                self.rowcount = 1
            else:
                self.rowcount = 0

        def fetchone(self):
            return self._row

        def fetchall(self):
            return list(self._rows)

        def close(self):
            return None

    connections = []
    kwargs_seen = []

    def fake_connect(**kwargs):
        kwargs_seen.append(kwargs)
        conn = FakeAGC(fail_setup=bool(connections and len(connections) == 0))
        connections.append(conn)
        return conn

    cfg = SimpleNamespace(
        postgres_host="db.example.invalid",
        postgres_port=5439,
        postgres_db="hippo",
        postgres_user="hippo_user",
        postgres_password="secret",
    )
    monkeypatch.setattr(psycopg2, "connect", fake_connect)

    queue = PostgresJobQueue(cfg)
    assert queue._connect_kwargs()["port"] == 5439
    await queue.connect()
    assert await queue.connect() is None
    assert kwargs_seen[0]["dbname"] == "hippo"
    claimed = await queue.claim_next(worker_id="worker-1", lease_seconds=30)
    assert claimed.id == "job-1"
    assert await queue.claim_next() is None
    scrubbed = await queue.scrub_memory("m1", needle="secret-needle")
    assert scrubbed == 2
    stats = await queue.stats()
    assert stats["backend"] == "postgres"
    assert stats["db_path"] == "postgresql"
    assert stats["by_status"] == {"pending": 2, "completed": 1}
    assert stats["enabled"] == 3
    await queue._conn.close()
    assert connections[0].closed is True
    await queue.close()

    # Connection setup failures close the raw connection and propagate.
    connections.clear()
    kwargs_seen.clear()
    original_connect = fake_connect

    def failing_connect(**kwargs):
        conn = FakeAGC(fail_setup=True)
        connections.append(conn)
        return conn

    monkeypatch.setattr(psycopg2, "connect", failing_connect)
    failing_queue = PostgresJobQueue(cfg)
    with pytest.raises(RuntimeError, match="setup failed"):
        await failing_queue.connect()
    assert connections[0].closed is True
    monkeypatch.setattr(psycopg2, "connect", original_connect)

    # SQLite jobs database scrubbing ignores unrelated trees and redacts matches.
    sqlite_path = tmp_path / "jobs.db"
    conn = sqlite3.connect(sqlite_path)
    conn.execute(
        "CREATE TABLE background_jobs (id TEXT PRIMARY KEY, payload TEXT, result TEXT, "
        "status TEXT, last_error TEXT, updated_at TEXT, lease_owner TEXT, lease_expires_at TEXT)"
    )
    conn.execute(
        "INSERT INTO background_jobs VALUES ('a', '{\"memory_id\":\"m1\"}', NULL, 'pending', "
        "NULL, ?, NULL, NULL)",
        (job_time,),
    )
    conn.execute(
        "INSERT INTO background_jobs VALUES ('b', '{}', 'needle-2', 'completed', "
        "NULL, ?, NULL, NULL)",
        (job_time,),
    )
    conn.execute(
        "INSERT INTO background_jobs VALUES ('c', '{}', NULL, 'completed', "
        "NULL, ?, NULL, NULL)",
        (job_time,),
    )
    conn.commit()
    conn.close()
    assert scrub_jobs_database(str(sqlite_path), "m1", needle="needle-2") == 2
    check = sqlite3.connect(sqlite_path)
    rows = {
        row[0]: row[1:]
        for row in check.execute(
            "SELECT id, payload, result, status, last_error, lease_owner FROM background_jobs"
        ).fetchall()
    }
    check.close()
    assert json.loads(rows["a"][0])["redacted"] is True
    assert rows["a"][1] is None and rows["a"][2] == "cancelled"
    assert rows["a"][3] == "content_scrubbed"
    assert json.loads(rows["b"][0])["memory_id"] == "m1"
    assert rows["b"][2] == "completed"
    assert rows["c"][0] == "{}" and rows["c"][2] == "completed"
    assert scrub_jobs_database(str(tmp_path / "missing.db"), "m1") == 0
    empty_db = tmp_path / "empty.db"
    sqlite3.connect(empty_db).close()
    assert scrub_jobs_database(str(empty_db), "m1") == 0

    # JobRecord serialization covers lease/fencing metadata.
    record = JobRecord(
        id="r1",
        job_key="k",
        job_type="t",
        payload={},
        status=JobStatus.PENDING,
        priority=1,
        run_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        interval_seconds=0,
        attempts=0,
        max_retries=1,
        lease_owner="owner",
        lease_expires_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
        fencing_token=2,
    )
    assert record.to_dict()["fencing_token"] == 2
    sqlite_queue = SQLiteJobQueue(":memory:")
    await sqlite_queue.connect()
    assert "by_status" in (await sqlite_queue.stats())
    assert (await sqlite_queue.claim_next()) is None
    assert (await sqlite_queue.list_dead_letters()) == []
    assert (await sqlite_queue.requeue_dead_letter("missing")) is None
    assert (await sqlite_queue.move_to_dead_letter("missing", "err")) is None
    assert (await sqlite_queue.recover_stale_running()) == 0
    assert (await sqlite_queue.prune_terminal_jobs(older_than_seconds=0)) == 0
    await sqlite_queue.close()


@pytest.mark.asyncio
async def test_api_validation_error_helpers_owned_write_and_audit_hooks(monkeypatch):
    from fastapi import HTTPException

    from hippocampai.api import async_app as app_module

    request = SimpleNamespace(
        headers={}, state=SimpleNamespace(request_id="rid-1"), method="GET"
    )
    payload = app_module._error_payload(request, 400, "bad value")
    assert payload == {
        "detail": "bad value",
        "error": "Bad Request",
        "message": "bad value",
        "request_id": "rid-1",
    }
    structured = app_module._error_payload(
        request, 409, {"error": "ConflictError", "message": "already exists"}
    )
    assert structured["error"] == "ConflictError" and structured["message"] == "already exists"
    fallback = app_module._error_payload(request, 599, {"message": "custom"})
    assert fallback["error"] == "Error" and fallback["message"] == "custom"
    unknown_phrase = app_module._error_payload(
        SimpleNamespace(state=SimpleNamespace()), 599, "custom detail"
    )
    assert unknown_phrase["error"] == "Error" and unknown_phrase["request_id"] is None

    assert app_module._expected_version(None) is None
    assert app_module._expected_version(SimpleNamespace(headers={})) is None
    assert app_module._expected_version(SimpleNamespace(headers={"If-Match": 'W/"3"'})) == 3
    assert app_module._expected_version(SimpleNamespace(headers={"X-Expected-Version": "*"})) is None
    with pytest.raises(HTTPException):
        app_module._expected_version(SimpleNamespace(headers={"If-Match": "abc"}))
    with pytest.raises(HTTPException):
        app_module._expected_version(SimpleNamespace(headers={"If-Match": "-1"}))

    assert app_module._idempotency_key(None) is None
    assert app_module._idempotency_key(SimpleNamespace(headers={})) is None
    assert app_module._idempotency_key(
        SimpleNamespace(headers={"Idempotency-Key": "  key-1  "})
    ) == "key-1"
    with pytest.raises(HTTPException):
        app_module._idempotency_key(SimpleNamespace(headers={"Idempotency-Key": "   "}))
    with pytest.raises(HTTPException):
        app_module._idempotency_key(SimpleNamespace(headers={"Idempotency-Key": "x" * 256}))

    # Owned-write dependency honors durable tombstone owner for idempotent DELETE.
    import uuid

    memory = SimpleNamespace(id="m1", user_id="actor-1")
    calls = []

    async def fake_owned(request_obj, write=False):
        return ("actor-1", ["m1", "m2", "m3"])

    class FakeService:
        mutation_coordinator = SimpleNamespace(
            is_tombstoned=lambda memory_id: memory_id == "m2",
            get_tombstone=lambda memory_id: SimpleNamespace(user_id="actor-1"),
        )

        async def get_memory(self, memory_id, track_access=False):
            return memory if memory_id == "m1" else None

    monkeypatch.setattr(app_module, "owned_memory_ids", fake_owned)
    monkeypatch.setattr(
        app_module,
        "require_memory_owner",
        lambda actor, subject: calls.append((actor, subject)),
    )
    delete_request = SimpleNamespace(
        method="DELETE", headers={"Idempotency-Key": "idem-1"}
    )
    await app_module._require_owned_write(delete_request, FakeService())
    assert calls == [("actor-1", memory), ("actor-1", None)]

    async def no_actor(request_obj, write=False):
        return (None, [])

    monkeypatch.setattr(app_module, "owned_memory_ids", no_actor)
    calls.clear()
    await app_module._require_owned_write(delete_request, FakeService())
    assert calls == []

    # Audit hook logs UUID actors and non-UUID fallback metadata.
    events = []

    class FakeAuditLogger:
        async def log(self, **kwargs):
            events.append(kwargs)

        async def forget_resource(self, resource_id):
            events.append(("forget", resource_id))

    monkeypatch.setattr(app_module.app.state, "audit_logger", FakeAuditLogger(), raising=False)
    actor_uuid = uuid.uuid4()
    await app_module._audit_event(
        "memory_create",
        "created memory",
        user_id=str(actor_uuid),
        resource_type="memory",
        resource_id="m1",
        metadata={"source": "test"},
    )
    await app_module._audit_event(
        "memory_update",
        "external actor",
        user_id="external-user",
    )
    assert str(events[0]["user_id"]) == str(actor_uuid)
    assert events[0]["action"].value == "memory_create"
    assert events[1]["user_id"] is None
    assert events[1]["metadata"]["actor_id"] == "external-user"

    class FailingAuditLogger:
        async def log(self, **kwargs):
            raise RuntimeError("audit backend offline")

    monkeypatch.setattr(app_module.app.state, "audit_logger", FailingAuditLogger(), raising=False)
    await app_module._audit_event("memory_delete", "should not raise", user_id="u1")
    await app_module._forget_audit_resource("m1")
    monkeypatch.setattr(app_module.app.state, "audit_logger", None, raising=False)
    await app_module._audit_event("memory_delete", "no logger", user_id="u1")
    await app_module._forget_audit_resource("m1")


def test_groq_streaming_configuration_metadata_and_failure_paths(monkeypatch):
    import openai

    from hippocampai.adapters import provider_groq
    from hippocampai.adapters.provider_groq import GroqLLM

    breaker_events = []

    class FakeBreaker:
        def before_call(self):
            breaker_events.append("before")

        def record_success(self):
            breaker_events.append("success")

        def record_failure(self):
            breaker_events.append("failure")

    class FakeCompletions:
        def __init__(self, owner):
            self.owner = owner

        def create(self, **kwargs):
            self.owner.create_calls.append(kwargs)
            stream = self.owner.stream
            if isinstance(stream, Exception):
                raise stream
            return stream

    class FakeClient:
        def __init__(self, *, fail_with_options=False):
            self.fail_with_options = fail_with_options
            self.create_calls = []
            self.stream = None
            self.chat = SimpleNamespace(completions=FakeCompletions(self))
            self.options = []

        def with_options(self, timeout):
            if self.fail_with_options:
                raise RuntimeError("cannot clone client")
            self.options.append(timeout)
            clone = FakeClient()
            clone.options = self.options
            return clone

    fake_clients = []

    class FakeOpenAI(FakeClient):
        def __init__(self, **kwargs):
            super().__init__()
            self.init_kwargs = kwargs
            fake_clients.append(self)

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(
        provider_groq, "ensure_circuit_breaker", lambda *args: FakeBreaker()
    )
    monkeypatch.delenv("LLM_REQUEST_TIMEOUT_SECONDS", raising=False)

    llm = GroqLLM(api_key="test-key", model="test-model")
    assert llm.timeout == pytest.approx(30.0)
    assert fake_clients[0].init_kwargs["api_key"] == "test-key"
    assert llm.model == "test-model"

    llm.configure_runtime("groq", timeout_seconds=12.5)
    assert llm.timeout == pytest.approx(12.5)
    assert isinstance(llm.client, FakeClient)
    assert llm.client.options == pytest.approx([12.5])

    bad_client = FakeClient(fail_with_options=True)
    llm.client = bad_client
    llm.configure_runtime("groq", timeout_seconds=5)
    assert llm.timeout == pytest.approx(5.0) and llm.client is bad_client
    llm.configure_runtime("groq", timeout_seconds=0)
    assert llm.timeout == pytest.approx(5.0)

    class FakeStream:
        def __init__(self, chunks, *, error=None):
            self.chunks = chunks
            self.error = error
            self.closed = False

        def __iter__(self):
            for chunk in self.chunks:
                yield chunk
            if self.error is not None:
                raise self.error

        def close(self):
            self.closed = True

    usage_chunk = SimpleNamespace(
        id="req-1",
        model="test-model",
        usage=SimpleNamespace(
            prompt_tokens=3,
            completion_tokens=2,
            total_tokens=5,
            prompt_tokens_details=None,
            completion_tokens_details=None,
        ),
        choices=[],
    )
    content_chunk = SimpleNamespace(
        usage=None,
        id=None,
        choices=[
            SimpleNamespace(
                finish_reason=None, delta=SimpleNamespace(content="Hello")
            )
        ],
    )
    finish_chunk = SimpleNamespace(
        usage=None,
        id=None,
        choices=[SimpleNamespace(finish_reason="stop", delta=None)],
    )
    stream = FakeStream([usage_chunk, content_chunk, finish_chunk])
    client = FakeClient()
    client.stream = stream
    llm.client = client
    breaker_events.clear()
    assert list(llm.stream_chat([{"role": "user", "content": "hi"}])) == ["Hello"]
    assert stream.closed is True
    assert breaker_events == ["before", "success"]
    assert client.create_calls[0]["stream"] is True
    assert client.create_calls[0]["model"] == "test-model"

    failing_stream = FakeStream([], error=RuntimeError("stream broke"))
    failing_client = FakeClient()
    failing_client.stream = failing_stream
    llm.client = failing_client
    breaker_events.clear()
    with pytest.raises(RuntimeError, match="stream broke"):
        list(llm.stream_chat([{"role": "user", "content": "fail"}]))
    assert failing_stream.closed is True
    assert breaker_events == ["before", "failure"]

    raising_client = FakeClient()
    raising_client.stream = RuntimeError("create failed")
    llm.client = raising_client
    breaker_events.clear()
    with pytest.raises(RuntimeError, match="create failed"):
        list(llm.stream_chat([{"role": "user", "content": "fail"}]))
    assert breaker_events == ["before", "failure"]


def test_forgetting_helpers_scrub_exports_child_metadata_and_references(monkeypatch):
    from hippocampai.consistency import forgetting
    from hippocampai.consistency.forgetting import ProvenanceReferenceIndex

    assert forgetting.scrub_registered_exports(None, None, "owner", "m1") == {
        "exports_scanned": 0,
        "records_removed": 0,
        "export_errors": 0,
    }
    assert forgetting.scrub_registered_exports(object(), None, None, "m1") == {
        "exports_scanned": 0,
        "records_removed": 0,
        "export_errors": 0,
    }

    class FailingLifecycle:
        def list(self, namespace, user_id=None):
            raise RuntimeError("metadata offline")

        def delete(self, namespace, key):
            raise RuntimeError("delete offline")

    assert forgetting.scrub_registered_exports(
        FailingLifecycle(), None, "owner", "m1"
    ) == {"exports_scanned": 0, "records_removed": 0, "export_errors": 0}

    class FakeLifecycle:
        def __init__(self):
            self.deleted = []

        def list(self, namespace, user_id=None):
            return {
                "empty": {},
                "missing": {"path": "/missing/export.json"},
                "broken": {"path": "/broken/export.json"},
                "good": {"path": "/good/export.json"},
            }

        def delete(self, namespace, key):
            self.deleted.append((namespace, key))
            return True

    class FakeExporter:
        def __init__(self, client):
            self.client = client

        def forget_from_export(self, path, memory_ids=None):
            if "missing" in path:
                raise FileNotFoundError(path)
            if "broken" in path:
                raise ValueError("corrupt export")
            return 2

    monkeypatch.setattr(
        "hippocampai.portability.exporter.MemoryExporter", FakeExporter
    )
    lifecycle = FakeLifecycle()
    result = forgetting.scrub_registered_exports(lifecycle, object(), "owner", "m1")
    assert result == {"exports_scanned": 3, "records_removed": 2, "export_errors": 1}
    assert lifecycle.deleted == [("export_paths", "missing")]

    index = ProvenanceReferenceIndex(None)
    recorded = []
    index.record_memory = lambda child_id, user_id, metadata: recorded.append(
        (child_id, user_id, metadata)
    )
    updated, changed = index.scrub_child_metadata(
        "child-1",
        "owner",
        "parent-1",
        {"parent_memory_ids": ["parent-1", "keep"], "tags": ["x"]},
    )
    assert changed is True and updated["parent_memory_ids"] == ["keep"]
    assert recorded and recorded[0][0] == "child-1"
    unchanged, changed_again = index.scrub_child_metadata(
        "child-1", "owner", "other", {"parent_memory_ids": ["parent-1"]}
    )
    assert changed_again is False and unchanged == {"parent_memory_ids": ["parent-1"]}

    refs = ProvenanceReferenceIndex.referenced_ids(
        "self",
        {
            "parent_memory_ids": ["p1", "self", ""],
            "lineage": {
                "ancestor_memory_ids": ["a1"],
                "citations": [
                    {"source_id": "c1"},
                    {"source_id": "doc1", "source_type": "document"},
                    {"source_id": "c2", "source_type": "memory"},
                ],
                "transformations": [
                    {"parent_memory_ids": ["t1", None]},
                    {"parent_ids": ["t2"]},
                    "not-a-dict",
                ],
            },
        },
    )
    assert refs == {"p1", "a1", "c1", "c2", "t1", "t2"}

    class ExplodingStore:
        def get(self, namespace, key):
            raise RuntimeError("store read failed")

        def delete(self, namespace, key):
            raise RuntimeError("store delete failed")

    state = forgetting._StateBackedStore(ExplodingStore())
    state._fallback[("ns", "k")] = {"v": 1}
    assert state.get("ns", "k") == {"v": 1}
    assert state.delete("ns", "k") is True
    state._fallback[("ns", "k")] = {"v": 1}
    assert state.delete("ns", "k") is True
    assert state.delete("ns", "k") is False


def test_ci_publishes_integration_coverage_and_sonar_merges_reports():
    root = Path(__file__).resolve().parents[1]
    ci = (root / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    sonar = (root / ".github/workflows/sonar_scan.yml").read_text(encoding="utf-8")
    assert "--cov-report=xml:integration-coverage.xml" in ci
    assert "name: integration-coverage" in ci
    assert "name: python-coverage" in ci
    assert "coverage-integration/integration-coverage.xml" in sonar
    assert "coverage-unit/coverage.xml" in sonar
    assert "merged_hits" in sonar
    assert "sonar.python.coverage.reportPaths=coverage.xml" in sonar
