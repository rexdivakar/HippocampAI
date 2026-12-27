"""Live PostgreSQL metadata integration tests (require POSTGRES_TEST_HOST)."""

from __future__ import annotations

import os
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from hippocampai.consistency import (
    IdempotencyConflictError,
    create_lifecycle_state_store,
    create_mutation_store,
)
from hippocampai.deployment.metadata import (
    RestoreError,
    backup_postgres_metadata,
    migrate_metadata,
    migration_status,
    restore_postgres_metadata,
    rollback_metadata,
)
from hippocampai.deployment.portable_migration import (
    PortableMigrationError,
    migrate_postgres_to_sqlite,
)

pytestmark = pytest.mark.integration


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        pytest.skip(f"{name} is not configured; skipping live PostgreSQL tests")
    return value


def _config(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        db_type="postgres",
        postgres_host=_required_env("POSTGRES_TEST_HOST"),
        postgres_port=int(_required_env("POSTGRES_TEST_PORT")),
        postgres_db=_required_env("POSTGRES_TEST_DB"),
        postgres_user=_required_env("POSTGRES_TEST_USER"),
        postgres_password=_required_env("POSTGRES_TEST_PASSWORD"),
        sqlite_path=str(tmp_path / "standalone.sqlite"),
    )


def _connect(config: SimpleNamespace):
    psycopg2 = pytest.importorskip("psycopg2")
    return psycopg2.connect(
        host=config.postgres_host,
        port=config.postgres_port,
        dbname=config.postgres_db,
        user=config.postgres_user,
        password=config.postgres_password,
    )


@pytest.fixture
def pg_config(tmp_path):
    config = _config(tmp_path)
    conn = _connect(config)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute("DROP SCHEMA IF EXISTS public CASCADE")
            cur.execute("CREATE SCHEMA public")
    finally:
        conn.close()
    return config


def _migrate(config: SimpleNamespace) -> None:
    result = migrate_metadata(config)
    assert result["current"] == "0005"


def test_postgres_metadata_migration_status_rollback_roundtrip(pg_config):
    assert migration_status(pg_config)["initialized"] is False
    dry = migrate_metadata(pg_config, dry_run=True)
    assert dry["would_apply"] == ["0001", "0002", "0003", "0004", "0005"]

    applied = migrate_metadata(pg_config)
    assert applied["applied_now"] == ["0001", "0002", "0003", "0004", "0005"]
    assert applied["initialized"] is True
    assert migration_status(pg_config)["current"] == "0005"
    again = migrate_metadata(pg_config)
    assert again["applied_now"] == []

    rolled = rollback_metadata(pg_config, target="0003", allow_destructive=True)
    assert rolled["rolled_back"] == ["0005", "0004"]
    assert migration_status(pg_config)["current"] == "0003"
    replayed = migrate_metadata(pg_config)
    assert replayed["applied_now"] == ["0004", "0005"]
    assert migration_status(pg_config)["current"] == "0005"


def test_postgres_mutation_and_lifecycle_stores_with_retention(pg_config):
    _migrate(pg_config)
    store = create_mutation_store(pg_config)
    lifecycle = create_lifecycle_state_store(pg_config)
    try:
        record, created = store.begin_operation(
            user_id="alice",
            memory_id="m1",
            operation="create",
            payload={"text": "hello"},
            idempotency_key="key-1",
            tombstone_reason="deleted",
            tombstone_metadata={"source": "test"},
        )
        assert created is True
        same, created_again = store.begin_operation(
            user_id="alice",
            memory_id="m1",
            operation="create",
            payload={"text": "hello"},
            idempotency_key="key-1",
        )
        assert created_again is False and same.operation_id == record.operation_id
        with pytest.raises(IdempotencyConflictError):
            store.begin_operation(
                user_id="alice",
                memory_id="m1",
                operation="create",
                payload={"text": "different"},
                idempotency_key="key-1",
            )
        completed = store.complete_operation(
            record.operation_id,
            {"ok": True},
            mark_version={"memory_id": "m1", "user_id": "alice", "create": True},
        )
        assert completed is not None and completed.status == "completed"
        assert store.get_current_version("m1") == 1
        assert store.is_tombstoned("m1") is True
        assert store.list_tombstones("alice")[0].metadata == {"source": "test"}

        store.set_tombstone_metadata("m1", {"content_scrubbed": True})
        old = datetime.now(timezone.utc) - timedelta(days=60)
        with store._pg_cursor(write=True) as cur:
            cur.execute(
                "UPDATE memory_mutations SET updated_at = %s WHERE operation_id = %s",
                (old, record.operation_id),
            )
            cur.execute(
                "UPDATE memory_tombstones SET deleted_at = %s WHERE memory_id = 'm1'",
                (old,),
            )
        assert store.prune_terminal_operations(older_than_days=30) == 1
        assert store.prune_tombstones(older_than_days=30) == 1
        assert store.get_operation(record.operation_id) is None
        assert store.is_tombstoned("m1") is False

        lifecycle.put("feedback", "m1", {"score": 0.9}, user_id="alice")
        assert lifecycle.get("feedback", "m1") == {"score": 0.9}
        assert lifecycle.list("feedback", user_id="alice") == {"m1": {"score": 0.9}}
        assert lifecycle.delete("feedback", "m1") is True
        lifecycle.put("feedback", "m2", {"score": 0.5}, user_id="alice")
        assert lifecycle.delete_user("feedback", "alice") == 1
        assert lifecycle.stats().get("feedback", 0) == 0
    finally:
        store.close()
        lifecycle.close()


def test_postgres_backup_restore_roundtrip(pg_config, tmp_path):
    _migrate(pg_config)
    conn = _connect(pg_config)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO users (email, hashed_password, tier, is_admin, is_active) "
                "VALUES ('backup@example.com', 'hash', 'free', false, true)"
            )
        backup_dir = tmp_path / "pg-backup"
        backup = backup_postgres_metadata(pg_config, backup_dir)
        assert backup["dialect"] == "postgres"
        assert Path(backup["manifest"]).is_file()
        with conn.cursor() as cur:
            cur.execute("DELETE FROM users WHERE email = 'backup@example.com'")
            cur.execute("SELECT COUNT(*) FROM users WHERE email = 'backup@example.com'")
            assert cur.fetchone()[0] == 0
        with pytest.raises(RestoreError):
            restore_postgres_metadata(backup_dir, pg_config, force=False)
        restored = restore_postgres_metadata(backup_dir, pg_config, force=True)
        assert restored["dialect"] == "postgres"
        assert restored["pre_restore_backup"]
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM users WHERE email = 'backup@example.com'")
            assert cur.fetchone()[0] == 1
    finally:
        conn.close()
        for safety in tmp_path.glob("pg-backup.pre-restore-*"):
            shutil.rmtree(safety, ignore_errors=True)


def test_postgres_to_sqlite_migration_dry_run_apply_overwrite(pg_config, tmp_path):
    _migrate(pg_config)
    conn = _connect(pg_config)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute("INSERT INTO organizations (name) VALUES ('Org X') RETURNING id")
            org_id = cur.fetchone()[0]
            cur.execute(
                "INSERT INTO users (email, hashed_password, organization_id, tier) "
                "VALUES ('migrate@example.com', 'hash', %s, 'free') RETURNING id",
                (org_id,),
            )
            user_id = cur.fetchone()[0]
            cur.execute(
                "INSERT INTO api_keys (user_id, key_prefix, key_hash, name, scopes) "
                "VALUES (%s, 'hc_live', 'hash2', 'key', %s::jsonb)",
                (user_id, '["memories:read"]'),
            )
            cur.execute(
                "INSERT INTO memory_mutations "
                "(operation_id, user_id, memory_id, operation, request_hash, status, payload) "
                "VALUES ('op1', %s, 'm1', 'create', 'digest', 'pending', %s::jsonb)",
                (str(user_id), '{"x": 1}'),
            )
            cur.execute(
                "INSERT INTO lifecycle_state (namespace, key, user_id, payload) "
                "VALUES ('feedback', 'm1', %s, %s::jsonb)",
                (str(user_id), '{"score": 1}'),
            )
    finally:
        conn.close()

    target = Path(pg_config.sqlite_path)
    dry = migrate_postgres_to_sqlite(pg_config, target_path=target, dry_run=True)
    assert dry["would_copy"]["users"] == 1
    assert dry["would_copy"]["memory_mutations"] == 1
    assert not target.exists()

    result = migrate_postgres_to_sqlite(pg_config, target_path=target)
    assert result["schema_version"] == "0005"
    assert result["copied"]["users"] == 1
    sqlite = sqlite3.connect(target)
    try:
        row = sqlite.execute(
            "SELECT email, organization_id FROM users WHERE email='migrate@example.com'"
        ).fetchone()
        assert row[0] == "migrate@example.com"
        payload = sqlite.execute(
            "SELECT payload FROM memory_mutations WHERE operation_id='op1'"
        ).fetchone()[0]
        assert '"x": 1' in payload
        assert sqlite.execute("SELECT payload FROM lifecycle_state").fetchone()[0] == '{"score": 1}'
    finally:
        sqlite.close()

    with pytest.raises(PortableMigrationError, match="already exists"):
        migrate_postgres_to_sqlite(pg_config, target_path=target)
    overwritten = migrate_postgres_to_sqlite(pg_config, target_path=target, overwrite=True)
    assert overwritten["pre_migration_backup"]
    for backup in tmp_path.glob("standalone.sqlite.pre-migration-*"):
        backup.unlink()
