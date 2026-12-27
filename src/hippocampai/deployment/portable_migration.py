"""One-way PostgreSQL metadata -> standalone SQLite migration with dry-run safety."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from hippocampai.deployment.metadata import MigrationError, sqlite_migration_status, sqlite_upgrade

# Copy in FK/dependency order. Redis cache data is disposable and intentionally
# not migrated; Qdrant memories remain in Qdrant and are governed by snapshots.
MIGRATED_TABLES: tuple[str, ...] = (
    "organizations",
    "users",
    "api_keys",
    "api_key_usage",
    "sessions",
    "rate_limit_buckets",
    "audit_log",
    "audit_logs",
    "audit_retention_policies",
    "memory_mutations",
    "memory_tombstones",
    "memory_entity_versions",
    "lifecycle_state",
)


class PortableMigrationError(MigrationError):
    """PostgreSQL to SQLite metadata migration failed."""


def _utc_iso(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _to_sqlite_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, datetime):
        return _utc_iso(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, default=str)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return None
    return value


def _connect_source(config: Any) -> Any:
    try:
        import psycopg2
        from psycopg2.extras import RealDictCursor
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise PortableMigrationError(
            "psycopg2 is required for PostgreSQL metadata migration; install "
            "'hippocampai[postgres]'"
        ) from exc
    conn = psycopg2.connect(
        host=str(getattr(config, "postgres_host", "localhost")),
        port=int(getattr(config, "postgres_port", 5432)),
        dbname=str(getattr(config, "postgres_db", "hippocampai")),
        user=str(getattr(config, "postgres_user", "hippocampai")),
        password=str(getattr(config, "postgres_password", "")),
        connect_timeout=10,
    )
    conn.cursor_factory = RealDictCursor
    return conn


def _source_counts(config: Any) -> dict[str, int | None]:
    conn = _connect_source(config)
    counts: dict[str, int | None] = {}
    try:
        with conn.cursor() as cur:
            for table in MIGRATED_TABLES:
                cur.execute("SELECT to_regclass(%s) AS reg", (f"public.{table}",))
                exists = cur.fetchone()
                if not exists or exists["reg"] is None:
                    counts[table] = None
                    continue
                cur.execute(f"SELECT COUNT(*) AS count FROM {table}")
                counts[table] = int(cur.fetchone()["count"])
    finally:
        conn.close()
    return counts


def _table_rows(conn: Any, table: str) -> tuple[list[str], list[dict[str, Any]]]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema='public' AND table_name=%s ORDER BY ordinal_position",
            (table,),
        )
        columns = [str(row["column_name"]) for row in cur.fetchall()]
        cur.execute(f"SELECT * FROM {table}")
        rows = [dict(row) for row in cur.fetchall()]
    return columns, rows


def migrate_postgres_to_sqlite(
    config: Any,
    *,
    target_path: str | Path | None = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export supported PostgreSQL metadata tables into a standalone SQLite DB.

    The migration writes to a temporary SQLite file and atomically replaces the
    destination only after all tables and a final integrity check succeed.
    Existing destinations are never overwritten unless ``overwrite=True``;
    overwrites preserve a timestamped `.pre-migration-*` safety copy.
    Redis cache state is disposable and not migrated.
    """
    raw_target = (
        target_path
        if target_path is not None
        else getattr(config, "sqlite_path", "data/hippocampai_auth.db")
    )
    target = Path(str(raw_target)).expanduser()
    if target.exists() and not overwrite and not dry_run:
        raise PortableMigrationError(
            f"Destination SQLite path already exists: {target}. Pass overwrite=True "
            "(CLI: --overwrite) only after reviewing the source data."
        )
    counts = _source_counts(config)
    if dry_run:
        return {
            "dialect": "postgres",
            "target": str(target),
            "dry_run": True,
            "overwrite": overwrite,
            "target_exists": target.exists(),
            "would_copy": counts,
            "redis_cache_migrated": False,
            "notes": [
                "Redis cache entries are disposable and not migrated.",
                "Qdrant memory vectors stay in Qdrant; coordinate via snapshots/backup tooling.",
            ],
        }

    target.parent.mkdir(parents=True, exist_ok=True)
    temp_target = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    backup = None
    try:
        sqlite_upgrade(temp_target, target="head")
        source = _connect_source(config)
        copied: dict[str, int] = {}
        try:
            sqlite_conn = sqlite3.connect(temp_target)
            sqlite_conn.execute("PRAGMA foreign_keys=ON")
            try:
                for table in MIGRATED_TABLES:
                    if counts[table] is None:
                        copied[table] = 0
                        continue
                    columns, rows = _table_rows(source, table)
                    if not columns:
                        copied[table] = 0
                        continue
                    sqlite_columns = {
                        row[1]
                        for row in sqlite_conn.execute(f"PRAGMA table_info({table})").fetchall()
                    }
                    usable = [column for column in columns if column in sqlite_columns]
                    if not usable:
                        continue
                    placeholders = ", ".join("?" for _ in usable)
                    quoted = ", ".join(f'"{column}"' for column in usable)
                    insert_sql = f"INSERT INTO {table} ({quoted}) VALUES ({placeholders})"
                    batch = [
                        tuple(_to_sqlite_value(row.get(column)) for column in usable)
                        for row in rows
                    ]
                    if batch:
                        sqlite_conn.executemany(insert_sql, batch)
                    copied[table] = len(batch)
                sqlite_conn.commit()
                integrity = sqlite_conn.execute("PRAGMA integrity_check").fetchone()[0]
                if integrity != "ok":
                    raise PortableMigrationError(f"SQLite integrity check failed: {integrity}")
            finally:
                sqlite_conn.close()
        finally:
            source.close()

        status = sqlite_migration_status(temp_target)
        from hippocampai.deployment.metadata import MIGRATIONS

        head_version = MIGRATIONS[-1].version
        if not status["initialized"] or status.get("current") != head_version:
            raise PortableMigrationError(
                f"Migrated SQLite schema failed validation: current={status.get('current')} "
                f"expected={head_version}"
            )
        if target.exists():
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup = target.with_name(f"{target.name}.pre-migration-{timestamp}")
            os.replace(target, backup)
        os.replace(temp_target, target)
        try:
            os.chmod(target, 0o600)
        except OSError:
            pass
        return {
            "dialect": "postgres",
            "target": str(target),
            "dry_run": False,
            "copied": copied,
            "total_rows": sum(copied.values()),
            "schema_version": status.get("current"),
            "integrity": status.get("integrity"),
            "pre_migration_backup": str(backup) if backup else None,
            "redis_cache_migrated": False,
            "notes": [
                "Redis cache entries are disposable and not migrated.",
                "Qdrant memory vectors stay in Qdrant; coordinate via snapshots/backup tooling.",
            ],
        }
    except Exception:
        if temp_target.exists():
            temp_target.unlink(missing_ok=True)
        if backup is not None and backup.exists() and not target.exists():
            os.replace(backup, target)
        raise
