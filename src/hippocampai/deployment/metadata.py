"""Versioned metadata migrations and SQLite backup/restore.

The metadata database holds accounts, API keys, usage, sessions and audit
events. Memory records themselves remain in Qdrant and are not covered by this
metadata backup (use Qdrant snapshot APIs for those). PostgreSQL schema upgrades
can use the same versioned runner; backups for PostgreSQL should use pg_dump /
WAL archiving.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from hippocampai.consistency.control_store import CONTROL_SCHEMA_NAME

logger = logging.getLogger(__name__)

BASELINE_VERSION = "0001"
BASELINE_NAME = "auth/audit/tenant metadata baseline"
MUTATION_COORDINATION_VERSION = "0002"
MUTATION_COORDINATION_NAME = "memory mutation outbox, tombstones and entity versions"
LIFECYCLE_STATE_VERSION = "0003"
LIFECYCLE_STATE_NAME = "persistent feedback, truth-maintenance beliefs and retention policies"
MUTATION_LEASES_VERSION = "0004"
MUTATION_LEASES_NAME = "mutation version reservation, operation leases/fencing and batch progress"
LEXICAL_CHANGE_TRACKING_VERSION = "0005"
LEXICAL_CHANGE_TRACKING_NAME = "monotonic tenant write versions and lexical change tracking"

AUTH_DIR = Path(__file__).resolve().parents[1] / "auth"
SQLITE_SCHEMA_PATH = AUTH_DIR / "schema_sqlite.sql"
POSTGRES_SCHEMA_PATH = AUTH_DIR / "schema.sql"
SQLITE_MUTATIONS_PATH = AUTH_DIR / "migrations" / "0002_mutation_coordination.sqlite.sql"
POSTGRES_MUTATIONS_PATH = AUTH_DIR / "migrations" / "0002_mutation_coordination.postgres.sql"
SQLITE_MUTATIONS_DOWN_PATH = AUTH_DIR / "migrations" / "0002_mutation_coordination_down.sqlite.sql"
POSTGRES_MUTATIONS_DOWN_PATH = (
    AUTH_DIR / "migrations" / "0002_mutation_coordination_down.postgres.sql"
)
SQLITE_LIFECYCLE_PATH = AUTH_DIR / "migrations" / "0003_lifecycle_state.sqlite.sql"
POSTGRES_LIFECYCLE_PATH = AUTH_DIR / "migrations" / "0003_lifecycle_state.postgres.sql"
SQLITE_LIFECYCLE_DOWN_PATH = AUTH_DIR / "migrations" / "0003_lifecycle_state_down.sqlite.sql"
POSTGRES_LIFECYCLE_DOWN_PATH = AUTH_DIR / "migrations" / "0003_lifecycle_state_down.postgres.sql"
SQLITE_MUTATIONS_0004_PATH = AUTH_DIR / "migrations" / "0004_mutation_leases.sqlite.sql"
POSTGRES_MUTATIONS_0004_PATH = AUTH_DIR / "migrations" / "0004_mutation_leases.postgres.sql"
SQLITE_MUTATIONS_0004_DOWN_PATH = AUTH_DIR / "migrations" / "0004_mutation_leases_down.sqlite.sql"
POSTGRES_MUTATIONS_0004_DOWN_PATH = (
    AUTH_DIR / "migrations" / "0004_mutation_leases_down.postgres.sql"
)
SQLITE_LEXICAL_0005_PATH = AUTH_DIR / "migrations" / "0005_lexical_change_tracking.sqlite.sql"
POSTGRES_LEXICAL_0005_PATH = AUTH_DIR / "migrations" / "0005_lexical_change_tracking.postgres.sql"
SQLITE_LEXICAL_0005_DOWN_PATH = (
    AUTH_DIR / "migrations" / "0005_lexical_change_tracking_down.sqlite.sql"
)
POSTGRES_LEXICAL_0005_DOWN_PATH = (
    AUTH_DIR / "migrations" / "0005_lexical_change_tracking_down.postgres.sql"
)

REQUIRED_TABLES = {
    "users",
    "api_keys",
    "api_key_usage",
    "organizations",
    "rate_limit_buckets",
    "sessions",
    "audit_log",
    "audit_logs",
    "audit_retention_policies",
}
REQUIRED_VIEWS = {"user_statistics", "api_key_statistics"}

_SQLITE_DOWN_SQL = """
DROP VIEW IF EXISTS api_key_statistics;
DROP VIEW IF EXISTS user_statistics;
DROP TABLE IF EXISTS audit_retention_policies;
DROP TABLE IF EXISTS audit_logs;
DROP TABLE IF EXISTS audit_log;
DROP TABLE IF EXISTS sessions;
DROP TABLE IF EXISTS rate_limit_buckets;
DROP TABLE IF EXISTS api_key_usage;
DROP TABLE IF EXISTS api_keys;
DROP TABLE IF EXISTS users;
DROP TABLE IF EXISTS organizations;
"""

_POSTGRES_DOWN_SQL = """
DROP VIEW IF EXISTS api_key_statistics CASCADE;
DROP VIEW IF EXISTS user_statistics CASCADE;
DROP TABLE IF EXISTS audit_retention_policies CASCADE;
DROP TABLE IF EXISTS audit_logs CASCADE;
DROP TABLE IF EXISTS audit_log CASCADE;
DROP TABLE IF EXISTS sessions CASCADE;
DROP TABLE IF EXISTS rate_limit_buckets CASCADE;
DROP TABLE IF EXISTS api_key_usage CASCADE;
DROP TABLE IF EXISTS api_keys CASCADE;
DROP TABLE IF EXISTS users CASCADE;
DROP TABLE IF EXISTS organizations CASCADE;
DROP FUNCTION IF EXISTS update_updated_at_column() CASCADE;
DROP FUNCTION IF EXISTS create_default_admin(TEXT) CASCADE;
"""


class MetadataError(RuntimeError):
    """Base metadata/deployment operation error."""


class MigrationError(MetadataError):
    """Schema migration or rollback failed or was refused."""


class BackupError(MetadataError):
    """Metadata backup failed."""


class RestoreError(MetadataError):
    """Metadata restore failed or was refused."""


@dataclass(frozen=True)
class Migration:
    version: str
    name: str
    sqlite_up_path: Path = SQLITE_SCHEMA_PATH
    postgres_up_path: Path = POSTGRES_SCHEMA_PATH
    sqlite_down_sql: str = _SQLITE_DOWN_SQL
    postgres_down_sql: str = _POSTGRES_DOWN_SQL


MIGRATIONS: tuple[Migration, ...] = (
    Migration(BASELINE_VERSION, BASELINE_NAME),
    Migration(
        MUTATION_COORDINATION_VERSION,
        MUTATION_COORDINATION_NAME,
        sqlite_up_path=SQLITE_MUTATIONS_PATH,
        postgres_up_path=POSTGRES_MUTATIONS_PATH,
        sqlite_down_sql=SQLITE_MUTATIONS_DOWN_PATH.read_text(encoding="utf-8"),
        postgres_down_sql=POSTGRES_MUTATIONS_DOWN_PATH.read_text(encoding="utf-8"),
    ),
    Migration(
        LIFECYCLE_STATE_VERSION,
        LIFECYCLE_STATE_NAME,
        sqlite_up_path=SQLITE_LIFECYCLE_PATH,
        postgres_up_path=POSTGRES_LIFECYCLE_PATH,
        sqlite_down_sql=SQLITE_LIFECYCLE_DOWN_PATH.read_text(encoding="utf-8"),
        postgres_down_sql=POSTGRES_LIFECYCLE_DOWN_PATH.read_text(encoding="utf-8"),
    ),
    Migration(
        MUTATION_LEASES_VERSION,
        MUTATION_LEASES_NAME,
        sqlite_up_path=SQLITE_MUTATIONS_0004_PATH,
        postgres_up_path=POSTGRES_MUTATIONS_0004_PATH,
        sqlite_down_sql=SQLITE_MUTATIONS_0004_DOWN_PATH.read_text(encoding="utf-8"),
        postgres_down_sql=POSTGRES_MUTATIONS_0004_DOWN_PATH.read_text(encoding="utf-8"),
    ),
    Migration(
        LEXICAL_CHANGE_TRACKING_VERSION,
        LEXICAL_CHANGE_TRACKING_NAME,
        sqlite_up_path=SQLITE_LEXICAL_0005_PATH,
        postgres_up_path=POSTGRES_LEXICAL_0005_PATH,
        sqlite_down_sql=SQLITE_LEXICAL_0005_DOWN_PATH.read_text(encoding="utf-8"),
        postgres_down_sql=POSTGRES_LEXICAL_0005_DOWN_PATH.read_text(encoding="utf-8"),
    ),
)
MIGRATION_BY_VERSION = {migration.version: migration for migration in MIGRATIONS}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _config_value(config: Any, name: str, default: Any = None) -> Any:
    return getattr(config, name, default)


def _sqlite_path(config: Any) -> Path:
    path = _config_value(config, "sqlite_path", "data/hippocampai_auth.db")
    return Path(str(path)).expanduser()


def _sqlite_connect(path: Path, *, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        uri = f"{path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
    else:
        conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    if not readonly:
        conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _sqlite_objects(conn: sqlite3.Connection) -> tuple[set[str], set[str]]:
    rows = conn.execute(
        "SELECT name, type FROM sqlite_master "
        "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    tables = {row["name"] for row in rows if row["type"] == "table"}
    views = {row["name"] for row in rows if row["type"] == "view"}
    return tables, views


def _missing_baseline_objects(tables: set[str], views: set[str]) -> list[str]:
    missing = [f"table:{name}" for name in sorted(REQUIRED_TABLES - tables)]
    missing += [f"view:{name}" for name in sorted(REQUIRED_VIEWS - views)]
    return missing


def _sqlite_applied(conn: sqlite3.Connection) -> list[str]:
    tables, _ = _sqlite_objects(conn)
    if "schema_migrations" not in tables:
        return []
    rows = conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()
    return [str(row["version"]) for row in rows]


def _sqlite_integrity(conn: sqlite3.Connection) -> str:
    rows = conn.execute("PRAGMA integrity_check").fetchall()
    return "; ".join(str(row[0]) for row in rows)


def sqlite_migration_status(path: str | Path) -> dict[str, Any]:
    """Read-only migration status for a SQLite metadata database."""
    db_path = Path(path).expanduser()
    result: dict[str, Any] = {
        "dialect": "sqlite",
        "path": str(db_path),
        "exists": db_path.exists(),
        "initialized": False,
        "integrity": None,
        "applied": [],
        "current": None,
        "pending": [],
        "missing_objects": [],
    }
    if not db_path.exists():
        result["pending"] = list(MIGRATION_BY_VERSION)
        return result
    conn = _sqlite_connect(db_path, readonly=True)
    try:
        tables, views = _sqlite_objects(conn)
        applied = _sqlite_applied(conn)
        missing = _missing_baseline_objects(tables, views)
        result.update(
            {
                "initialized": not missing,
                "integrity": _sqlite_integrity(conn),
                "applied": applied,
                "current": applied[-1] if applied else None,
                "pending": sorted(set(MIGRATION_BY_VERSION) - set(applied)),
                "missing_objects": missing,
            }
        )
    finally:
        conn.close()
    return result


def _validate_target(target: str) -> str:
    if target == "head":
        return MIGRATIONS[-1].version
    if target not in MIGRATION_BY_VERSION:
        raise MigrationError(
            f"Unknown migration target {target!r}. Valid: 'head', {sorted(MIGRATION_BY_VERSION)}"
        )
    return target


def _plan_sqlite_upgrade(db_path: Path, target: str) -> dict[str, Any]:
    status = sqlite_migration_status(db_path)
    applied = set(status["applied"])
    pending = [version for version in sorted(MIGRATION_BY_VERSION) if version not in applied]
    pending = [version for version in pending if version <= target]
    if db_path.exists() and BASELINE_VERSION not in applied:
        conn = _sqlite_connect(db_path, readonly=True)
        try:
            tables, views = _sqlite_objects(conn)
        finally:
            conn.close()
        missing = _missing_baseline_objects(tables, views)
        if "users" in tables and missing:
            raise MigrationError(
                "Existing metadata DB is missing baseline objects and cannot be safely "
                f"adopted: {missing}. Back up and review manually."
            )
    return {"applied_before": sorted(applied), "would_apply": pending}


def sqlite_upgrade(
    path: str | Path, *, target: str = "head", dry_run: bool = False
) -> dict[str, Any]:
    """Apply pending SQLite metadata migrations (adopting or initializing baseline)."""
    target_version = _validate_target(target)
    db_path = Path(path).expanduser()
    if dry_run:
        plan = _plan_sqlite_upgrade(db_path, target_version)
        return {
            "dialect": "sqlite",
            "path": str(db_path),
            "dry_run": True,
            **plan,
        }

    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = _sqlite_connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        applied_row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
        ).fetchone()
        if applied_row is None:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                "version TEXT PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL)"
            )
            conn.commit()
        applied = set(_sqlite_applied(conn))
        applied_before = sorted(applied)
        adopted = False
        applied_now: list[str] = []

        if BASELINE_VERSION not in applied and BASELINE_VERSION <= target_version:
            tables, views = _sqlite_objects(conn)
            missing = _missing_baseline_objects(tables, views)
            metadata_exists = bool(tables & (REQUIRED_TABLES | {"schema_migrations"})) and (
                "users" in tables
            )
            if metadata_exists:
                if missing:
                    raise MigrationError(
                        "Existing metadata DB is missing baseline objects and cannot be safely "
                        f"adopted: {missing}. Back up and review manually."
                    )
                adopted = True
            else:
                schema_path = MIGRATION_BY_VERSION[BASELINE_VERSION].sqlite_up_path
                if not schema_path.exists():
                    raise MigrationError(f"SQLite metadata schema file missing: {schema_path}")
                conn.executescript(schema_path.read_text(encoding="utf-8"))
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, name, applied_at) "
                "VALUES (?, ?, ?)",
                (BASELINE_VERSION, BASELINE_NAME, _iso(_utcnow())),
            )
            applied.add(BASELINE_VERSION)
            applied_now.append(BASELINE_VERSION)

        # Reserved for future incremental migrations. The baseline is the only
        # version currently shipped; unknown versions are refused above.
        for migration in MIGRATIONS:
            if migration.version == BASELINE_VERSION:
                continue
            if migration.version in applied or migration.version > target_version:
                continue
            conn.executescript(migration.sqlite_up_path.read_text(encoding="utf-8"))
            conn.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (migration.version, migration.name, _iso(_utcnow())),
            )
            applied.add(migration.version)
            applied_now.append(migration.version)

        conn.commit()
        status = sqlite_migration_status(db_path)
        status.update(
            {
                "dry_run": False,
                "applied_before": applied_before,
                "applied_now": applied_now,
                "adopted_existing": adopted,
            }
        )
        return status
    finally:
        conn.close()


def sqlite_rollback(
    path: str | Path,
    *,
    target: str = "base",
    allow_destructive: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Roll back SQLite metadata migrations (destructive; requires explicit opt-in)."""
    db_path = Path(path).expanduser()
    if not db_path.exists():
        raise MigrationError(f"SQLite metadata DB does not exist: {db_path}")
    if not allow_destructive:
        raise MigrationError(
            "Metadata rollback drops tables and is destructive; pass allow_destructive=True "
            "(CLI: --allow-destructive) only after taking a backup"
        )
    conn = _sqlite_connect(db_path, readonly=dry_run)
    try:
        applied = _sqlite_applied(conn)
        if target != "base" and target not in MIGRATION_BY_VERSION:
            raise MigrationError(
                f"Unknown rollback target {target!r}. Valid: 'base', {sorted(MIGRATION_BY_VERSION)}"
            )
        if target in MIGRATION_BY_VERSION:
            to_rollback = [version for version in reversed(applied) if version > target]
        else:
            to_rollback = list(reversed(applied))
        if not to_rollback:
            raise MigrationError(f"No applied migrations to roll back for target {target!r}")
        if dry_run:
            return {
                "dialect": "sqlite",
                "path": str(db_path),
                "dry_run": True,
                "would_rollback": to_rollback,
            }
        for version in to_rollback:
            migration = MIGRATION_BY_VERSION[version]
            conn.executescript(migration.sqlite_down_sql)
            conn.execute("DELETE FROM schema_migrations WHERE version = ?", (version,))
        if target == "base":
            conn.execute("DROP TABLE IF EXISTS schema_migrations")
        conn.commit()
        return {
            "dialect": "sqlite",
            "path": str(db_path),
            "dry_run": False,
            "rolled_back": to_rollback,
            "target": target,
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# PostgreSQL migration runner (asyncpg; same version tracking)
# ---------------------------------------------------------------------------


async def _postgres_connect(config: Any) -> Any:
    try:
        import asyncpg
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise MigrationError("asyncpg is required for PostgreSQL metadata operations") from exc
    return await asyncpg.connect(
        host=str(_config_value(config, "postgres_host", "localhost")),
        port=int(_config_value(config, "postgres_port", 5432)),
        database=str(_config_value(config, "postgres_db", "hippocampai")),
        user=str(_config_value(config, "postgres_user", "hippocampai")),
        password=str(_config_value(config, "postgres_password", "hippocampai_secret")),
        timeout=10,
    )


async def _postgres_schema_objects(conn: Any) -> tuple[set[str], set[str]]:
    table_rows = await conn.fetch(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
    )
    view_rows = await conn.fetch(
        "SELECT table_name FROM information_schema.views WHERE table_schema = 'public'"
    )
    return {str(r["table_name"]) for r in table_rows}, {str(r["table_name"]) for r in view_rows}


async def _postgres_migration_status(config: Any) -> dict[str, Any]:
    conn = await _postgres_connect(config)
    try:
        tables, views = await _postgres_schema_objects(conn)
        applied: list[str] = []
        if "schema_migrations" in tables:
            rows = await conn.fetch("SELECT version FROM schema_migrations ORDER BY version")
            applied = [str(row["version"]) for row in rows]
        missing = _missing_baseline_objects(tables, views)
        return {
            "dialect": "postgres",
            "initialized": not missing,
            "applied": applied,
            "current": applied[-1] if applied else None,
            "pending": sorted(set(MIGRATION_BY_VERSION) - set(applied)),
            "missing_objects": missing,
        }
    finally:
        await conn.close()


async def _postgres_upgrade(config: Any, *, target: str, dry_run: bool) -> dict[str, Any]:
    target_version = _validate_target(target)
    if dry_run:
        status = await _postgres_migration_status(config)
        applied = set(status["applied"])
        pending = [
            v for v in sorted(MIGRATION_BY_VERSION) if v not in applied and v <= target_version
        ]
        return {"dialect": "postgres", "dry_run": True, "would_apply": pending}
    conn = await _postgres_connect(config)
    try:
        tables, views = await _postgres_schema_objects(conn)
        if "schema_migrations" not in tables:
            await conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                "version VARCHAR(32) PRIMARY KEY, name VARCHAR(255) NOT NULL, "
                "applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW())"
            )
        rows = await conn.fetch("SELECT version FROM schema_migrations ORDER BY version")
        applied = {str(row["version"]) for row in rows}
        applied_before = sorted(applied)
        applied_now: list[str] = []
        adopted = False
        if BASELINE_VERSION not in applied and BASELINE_VERSION <= target_version:
            missing = _missing_baseline_objects(tables, views)
            if "users" in tables:
                if missing:
                    raise MigrationError(
                        "Existing PostgreSQL metadata DB is missing baseline objects: "
                        f"{missing}; back up and review manually."
                    )
                adopted = True
            else:
                schema_path = MIGRATION_BY_VERSION[BASELINE_VERSION].postgres_up_path
                if not schema_path.exists():
                    raise MigrationError(f"PostgreSQL schema file missing: {schema_path}")
                await conn.execute(schema_path.read_text(encoding="utf-8"))
            await conn.execute(
                "INSERT INTO schema_migrations (version, name) VALUES ($1, $2) "
                "ON CONFLICT (version) DO NOTHING",
                BASELINE_VERSION,
                BASELINE_NAME,
            )
            applied.add(BASELINE_VERSION)
            applied_now.append(BASELINE_VERSION)
        for migration in MIGRATIONS:
            if migration.version == BASELINE_VERSION:
                continue
            if migration.version in applied or migration.version > target_version:
                continue
            if not migration.postgres_up_path.exists():
                raise MigrationError(
                    f"PostgreSQL metadata migration file missing: {migration.postgres_up_path}"
                )
            await conn.execute(migration.postgres_up_path.read_text(encoding="utf-8"))
            await conn.execute(
                "INSERT INTO schema_migrations (version, name) VALUES ($1, $2) "
                "ON CONFLICT (version) DO NOTHING",
                migration.version,
                migration.name,
            )
            applied.add(migration.version)
            applied_now.append(migration.version)
        status = await _postgres_migration_status(config)
        status.update(
            {
                "dry_run": False,
                "applied_before": applied_before,
                "applied_now": applied_now,
                "adopted_existing": adopted,
            }
        )
        return status
    finally:
        await conn.close()


async def _postgres_rollback(
    config: Any, *, target: str, allow_destructive: bool, dry_run: bool
) -> dict[str, Any]:
    if not allow_destructive:
        raise MigrationError(
            "Metadata rollback drops tables and is destructive; pass allow_destructive=True "
            "(CLI: --allow-destructive) only after taking a backup"
        )
    if target != "base" and target not in MIGRATION_BY_VERSION:
        raise MigrationError(
            f"Unknown rollback target {target!r}. Valid: 'base', {sorted(MIGRATION_BY_VERSION)}"
        )
    conn = await _postgres_connect(config)
    try:
        rows = await conn.fetch("SELECT version FROM schema_migrations ORDER BY version")
        applied = [str(row["version"]) for row in rows]
        if target in MIGRATION_BY_VERSION:
            to_rollback = [version for version in reversed(applied) if version > target]
        else:
            to_rollback = list(reversed(applied))
        if not to_rollback:
            raise MigrationError(f"No applied migrations to roll back for target {target!r}")
        if dry_run:
            return {"dialect": "postgres", "dry_run": True, "would_rollback": to_rollback}
        for version in to_rollback:
            await conn.execute(MIGRATION_BY_VERSION[version].postgres_down_sql)
            await conn.execute("DELETE FROM schema_migrations WHERE version = $1", version)
        if target == "base":
            await conn.execute("DROP TABLE IF EXISTS schema_migrations")
        return {
            "dialect": "postgres",
            "dry_run": False,
            "rolled_back": to_rollback,
            "target": target,
        }
    finally:
        await conn.close()


def migration_status(config: Any) -> dict[str, Any]:
    """Migration status for the configured metadata backend."""
    if str(_config_value(config, "db_type", "sqlite")).lower() == "sqlite":
        return sqlite_migration_status(_sqlite_path(config))
    return asyncio.run(_postgres_migration_status(config))


def migrate_metadata(config: Any, *, target: str = "head", dry_run: bool = False) -> dict[str, Any]:
    """Apply metadata migrations on the configured backend."""
    if str(_config_value(config, "db_type", "sqlite")).lower() == "sqlite":
        return sqlite_upgrade(_sqlite_path(config), target=target, dry_run=dry_run)
    return asyncio.run(_postgres_upgrade(config, target=target, dry_run=dry_run))


def rollback_metadata(
    config: Any,
    *,
    target: str = "base",
    allow_destructive: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Roll back metadata migrations (destructive; explicit opt-in required)."""
    if str(_config_value(config, "db_type", "sqlite")).lower() == "sqlite":
        return sqlite_rollback(
            _sqlite_path(config),
            target=target,
            allow_destructive=allow_destructive,
            dry_run=dry_run,
        )
    return asyncio.run(
        _postgres_rollback(
            config,
            target=target,
            allow_destructive=allow_destructive,
            dry_run=dry_run,
        )
    )


# ---------------------------------------------------------------------------
# SQLite metadata backup/restore (consistent online backup via SQLite API)
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sqlite_backup(src: Path, dest: Path) -> None:
    source = sqlite3.connect(src)
    try:
        check = source.execute("PRAGMA integrity_check").fetchone()
        if not check or check[0] != "ok":
            raise BackupError(f"SQLite integrity check failed for {src}: {check}")
        destination = sqlite3.connect(dest)
        try:
            source.backup(destination)
            destination.commit()
        finally:
            destination.close()
    finally:
        source.close()
    os.chmod(dest, 0o600)


def _validate_sqlite_file(path: Path, expected_sha: str, *, label: str) -> None:
    if not path.exists():
        raise RestoreError(f"Backup file missing for {label}: {path}")
    actual = _sha256(path)
    if actual != expected_sha:
        raise RestoreError(
            f"Checksum mismatch for {label} backup {path.name}: "
            f"expected {expected_sha}, got {actual}"
        )
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        check = conn.execute("PRAGMA integrity_check").fetchone()
    finally:
        conn.close()
    if not check or check[0] != "ok":
        raise RestoreError(f"SQLite integrity check failed for backup {label}: {check}")


_EXTRA_SQLITE_KINDS = frozenset({"lexical", "span_state"})
_EXTRA_SQLITE_FILES = {"lexical": "lexical.db", "span_state": "span_state.db"}


def _validate_extra_sqlite(extra_sqlite: Optional[dict[str, str]]) -> dict[str, Path]:
    resolved: dict[str, Path] = {}
    for kind, raw_path in (extra_sqlite or {}).items():
        key = str(kind)
        if key in {"auth", "jobs"} or key not in _EXTRA_SQLITE_KINDS:
            raise BackupError(
                f"Unsupported extra metadata SQLite kind {key!r}; "
                f"allowed: {sorted(_EXTRA_SQLITE_KINDS)}"
            )
        if not raw_path:
            continue
        resolved[key] = Path(str(raw_path)).expanduser()
    return resolved


def backup_metadata(
    auth_path: str | Path,
    jobs_path: Optional[str | Path],
    output_dir: str | Path,
    *,
    extra_sqlite: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Create a consistent backup directory for SQLite auth/jobs and derived state.

    ``extra_sqlite`` may include ``lexical`` and ``span_state`` SQLite
    checkpoints/outboxes when those files exist. Derived state is included so
    operators can inspect/reproduce indexing checkpoints; restore always resets
    derived indexing state to force rebuild against parent Qdrant + tombstones.
    """
    auth = Path(auth_path).expanduser()
    if not auth.exists():
        raise BackupError(f"Auth metadata DB does not exist: {auth}")
    extra_paths = _validate_extra_sqlite(extra_sqlite)
    out = Path(output_dir).expanduser()
    if out.exists() and any(out.iterdir()):
        raise BackupError(f"Backup output directory already exists and is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []

    def _add(kind: str, source: Path, name: str, schema_version: Any = None) -> None:
        destination = out / name
        _sqlite_backup(source, destination)
        entries.append(
            {
                "kind": kind,
                "file": name,
                "sha256": _sha256(destination),
                "size_bytes": destination.stat().st_size,
                "schema_version": schema_version,
            }
        )

    auth_status = sqlite_migration_status(auth)
    _add("auth", auth, "auth.db", auth_status.get("current"))

    if jobs_path:
        jobs = Path(jobs_path).expanduser()
        if jobs.exists():
            _add("jobs", jobs, "jobs.db", "sqlite-job-queue")

    for kind, source in sorted(extra_paths.items()):
        if source.exists():
            _add(kind, source, _EXTRA_SQLITE_FILES[kind], "sqlite-derived-state")

    manifest = {
        "format": 1,
        "kind": "hippocampai-metadata-backup",
        "created_at": _iso(_utcnow()),
        "files": entries,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.chmod(manifest_path, 0o600)
    return {**manifest, "backup_dir": str(out), "manifest": str(manifest_path)}


def cleanup_metadata_backups(
    backup_root: str | Path,
    *,
    max_backups: int = 5,
    older_than_days: Optional[int] = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Delete expired/excess SQLite metadata backup directories safely.

    Only directories containing a valid ``hippocampai-metadata-backup`` manifest
    are considered; unrelated files/directories under the root are ignored.
    """
    root = Path(backup_root).expanduser()
    if max_backups < 0 or (older_than_days is not None and older_than_days < 0):
        raise ValueError("max_backups and older_than_days must be >= 0")
    if not root.exists() or not root.is_dir():
        return {"root": str(root), "deleted": [], "kept": [], "dry_run": dry_run}
    now = datetime.now(timezone.utc)
    candidates: list[tuple[datetime, Path]] = []
    for child in root.iterdir():
        if child.is_symlink() or not child.is_dir():
            continue
        manifest_path = child / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("kind") != "hippocampai-metadata-backup":
                continue
            created_at = datetime.fromisoformat(str(manifest["created_at"]))
            if created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=timezone.utc)
        except Exception:  # noqa: BLE001
            continue
        candidates.append((created_at, child))
    candidates.sort(key=lambda item: item[0], reverse=True)
    kept: list[str] = []
    deleted: list[str] = []
    for index, (created_at, path) in enumerate(candidates):
        expired = older_than_days is not None and (now - created_at) > timedelta(
            days=older_than_days
        )
        if index >= max_backups or expired:
            deleted.append(str(path))
            if not dry_run:
                shutil.rmtree(path)
        else:
            kept.append(str(path))
    return {
        "root": str(root),
        "deleted": deleted,
        "kept": kept,
        "dry_run": dry_run,
    }


def _postgres_env(config: Any) -> dict[str, str]:
    env = os.environ.copy()
    env["PGHOST"] = str(_config_value(config, "postgres_host", "localhost"))
    env["PGPORT"] = str(_config_value(config, "postgres_port", 5432))
    env["PGDATABASE"] = str(_config_value(config, "postgres_db", "hippocampai"))
    env["PGUSER"] = str(_config_value(config, "postgres_user", "hippocampai"))
    env["PGPASSWORD"] = str(_config_value(config, "postgres_password", ""))
    return env


def _resolve_pg_tool(name: str) -> str:
    env_override = os.environ.get(f"{name.upper()}_BIN")
    candidates = [env_override, shutil.which(name)]
    if name == "pg_dump":
        candidates.append("/opt/homebrew/opt/postgresql@17/bin/pg_dump")
    elif name == "pg_restore":
        candidates.append("/opt/homebrew/opt/postgresql@17/bin/pg_restore")
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return str(candidate)
    raise BackupError(f"Required PostgreSQL tool {name!r} was not found in PATH")


def _postgres_table_digest(cur: Any, table: str) -> dict[str, Any]:
    quoted = table.replace('"', '""')
    cur.execute(
        f'SELECT COUNT(*) AS row_count, '
        f"md5(COALESCE(string_agg(row_to_json(t)::text, E'\\n' "
        f'ORDER BY row_to_json(t)::text), \'\')) AS content_sha256 '
        f'FROM public."{quoted}" AS t'
    )
    row = cur.fetchone()
    if row is None:
        raise BackupError(f"Could not read PostgreSQL metadata table {table!r}")
    count, digest = row[0], row[1]
    digest_text = str(digest or "")
    if len(digest_text) != 32:
        raise BackupError(
            f"Could not compute logical digest for PostgreSQL table {table!r}"
        )
    return {"row_count": int(count), "content_sha256": digest_text}


def postgres_metadata_logical_state(config: Any) -> dict[str, Any]:
    """Full logical state (all public tables, counts + row digests) for mutation fencing.

    Count/max-timestamp checks miss same-timestamp updates and delete+insert swaps.
    Hashing every row of every public base table detects any durable metadata mutation
    during pg_dump or multi-store backup stages; connection/query failures fail closed.
    """
    try:
        import psycopg2
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise BackupError("psycopg2 is required to verify PostgreSQL backup consistency") from exc
    try:
        conn = psycopg2.connect(
            host=str(_config_value(config, "postgres_host", "localhost")),
            port=int(_config_value(config, "postgres_port", 5432)),
            dbname=str(_config_value(config, "postgres_db", "hippocampai")),
            user=str(_config_value(config, "postgres_user", "hippocampai")),
            password=str(_config_value(config, "postgres_password", "")),
            connect_timeout=5,
        )
    except Exception as exc:  # noqa: BLE001
        raise BackupError(
            f"Cannot connect to PostgreSQL to verify backup consistency: {type(exc).__name__}"
        ) from exc
    try:
        conn.autocommit = True
        cur = conn.cursor()
        try:
            cur.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_type = 'BASE TABLE' "
                "ORDER BY table_name"
            )
            tables: dict[str, Any] = {}
            for row in cur.fetchall():
                name = str(row[0])
                tables[name] = _postgres_table_digest(cur, name)
        finally:
            cur.close()
    except BackupError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise BackupError(
            f"PostgreSQL metadata consistency verification failed: {type(exc).__name__}: {exc}"
        ) from exc
    finally:
        conn.close()
    encoded = json.dumps(
        {"dialect": "postgres", "tables": tables},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "dialect": "postgres",
        "tables": tables,
        "state_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def _redacted_stderr(result: subprocess.CompletedProcess[str]) -> str:
    from hippocampai.utils.redaction import redact_secrets

    return redact_secrets((result.stderr or result.stdout or "")[-1000:]).strip()


def backup_postgres_metadata(config: Any, output_dir: str | Path) -> dict[str, Any]:
    """Create a pg_dump custom-format backup with comprehensive mutation fencing."""
    out = Path(output_dir).expanduser()
    if out.exists() and any(out.iterdir()):
        raise BackupError(f"Backup output directory already exists and is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    dump_path = out / "metadata.dump"
    try:
        before_state = postgres_metadata_logical_state(config)
        pg_dump = _resolve_pg_tool("pg_dump")
        command = [
            pg_dump,
            "--format=custom",
            "--no-owner",
            "--no-privileges",
            f"--exclude-schema={CONTROL_SCHEMA_NAME}",
            "--file",
            str(dump_path),
        ]
        try:
            result = subprocess.run(
                command,
                env=_postgres_env(config),
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise BackupError("pg_dump timed out after 300 seconds") from exc
        if result.returncode != 0:
            raise BackupError(f"pg_dump failed: {_redacted_stderr(result)}")
        after_state = postgres_metadata_logical_state(config)
        if before_state["state_sha256"] != after_state["state_sha256"]:
            before_tables = before_state["tables"]
            after_tables = after_state["tables"]
            changed = sorted(
                table
                for table in set(before_tables) | set(after_tables)
                if before_tables.get(table) != after_tables.get(table)
            )
            raise BackupError(
                "PostgreSQL metadata changed during pg_dump (logical state mismatch: "
                f"{changed}); quiesce writes or retry"
            )
        os.chmod(dump_path, 0o600)
        manifest = {
            "format": 1,
            "kind": "hippocampai-metadata-backup",
            "dialect": "postgres",
            "created_at": _iso(_utcnow()),
            "consistency": {
                "method": "postgres_full_logical_state_digest",
                "quiescent": True,
                "table_count": len(before_state["tables"]),
                "state_sha256": before_state["state_sha256"],
            },
            "files": [
                {
                    "kind": "postgres",
                    "file": dump_path.name,
                    "sha256": _sha256(dump_path),
                    "size_bytes": dump_path.stat().st_size,
                    "schema_version": migration_status(config).get("current"),
                }
            ],
        }
        manifest_path = out / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.chmod(manifest_path, 0o600)
        return {**manifest, "backup_dir": str(out), "manifest": str(manifest_path)}
    except Exception:
        shutil.rmtree(out, ignore_errors=True)
        raise


def restore_postgres_metadata(
    backup_dir: str | Path,
    config: Any,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Restore a pg_dump backup with checksum validation and optional safety backup."""
    source = Path(backup_dir).expanduser()
    manifest_path = source / "manifest.json"
    if not manifest_path.is_file():
        raise RestoreError(f"Backup manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("kind") != "hippocampai-metadata-backup" or manifest.get("dialect") != "postgres":
        raise RestoreError("Backup is not a PostgreSQL HippocampAI metadata backup")
    if not force:
        raise RestoreError(
            "PostgreSQL metadata restore is destructive; pass force=True (CLI: --force) "
            "only after reviewing the backup"
        )
    dump_entry = None
    for entry in manifest.get("files", []):
        if entry.get("kind") == "postgres":
            dump_entry = entry
            break
    if not dump_entry:
        raise RestoreError("PostgreSQL dump entry missing from manifest")
    dump_path = (source / str(dump_entry["file"])).resolve()
    if source.resolve() not in dump_path.parents:
        raise RestoreError("Unsafe backup file path in manifest")
    if not dump_path.is_file():
        raise RestoreError(f"Backup dump file missing: {dump_path}")
    if _sha256(dump_path) != str(dump_entry.get("sha256")):
        raise RestoreError("PostgreSQL dump checksum mismatch")
    now = _utcnow().strftime("%Y%m%dT%H%M%SZ")
    safety_dir = source.parent / f"{source.name}.pre-restore-{now}"
    safety: dict[str, Any] | None = None
    try:
        safety = backup_postgres_metadata(config, safety_dir)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Pre-restore PostgreSQL backup failed: %s", type(exc).__name__)
    async def _reset_public_schema() -> None:
        conn = await _postgres_connect(config)
        try:
            await conn.execute("DROP SCHEMA IF EXISTS public CASCADE")
            await conn.execute("CREATE SCHEMA public")
        finally:
            await conn.close()

    asyncio.run(_reset_public_schema())
    pg_restore = _resolve_pg_tool("pg_restore")
    result = subprocess.run(
        [
            pg_restore,
            "--no-owner",
            "--no-privileges",
            "--dbname",
            str(_config_value(config, "postgres_db", "hippocampai")),
            str(dump_path),
        ],
        env=_postgres_env(config),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if result.returncode != 0:
        raise RestoreError(f"pg_restore failed: {_redacted_stderr(result)}")
    return {
        "dialect": "postgres",
        "restored": manifest.get("files", []),
        "backup_dir": str(source),
        "pre_restore_backup": safety.get("backup_dir") if safety else None,
    }


def invalidate_derived_sqlite_state(
    *,
    lexical_path: Optional[str | Path] = None,
    span_state_path: Optional[str | Path] = None,
) -> dict[str, int]:
    """Reset derived indexing checkpoints after a metadata restore.

    Restoring an older auth/mutation snapshot while derived state stays newer
    (or restoring an older span state while parent Qdrant/tombstones are newer)
    can otherwise skip/rewind change events or replay stale outbox upserts.
    Resetting checkpoints forces a fresh rebuild from parent Qdrant + durable
    tombstones and clears queued derived work/verification records.
    """
    result = {
        "lexical_scopes_reset": 0,
        "span_scopes_invalidated": 0,
        "span_outbox_cleared": 0,
        "span_verifications_cleared": 0,
    }
    if lexical_path:
        path = Path(lexical_path).expanduser()
        if path.exists():
            conn = sqlite3.connect(path, timeout=10.0)
            try:
                tables = {
                    str(row[0])
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    ).fetchall()
                }
                if "lexical_sync_state" in tables:
                    cursor = conn.execute(
                        "UPDATE lexical_sync_state SET applied_version = 0, "
                        "initialized = 0, updated_at = ?",
                        (_iso(_utcnow()),),
                    )
                    result["lexical_scopes_reset"] = int(cursor.rowcount or 0)
                conn.commit()
            finally:
                conn.close()
    if span_state_path:
        path = Path(span_state_path).expanduser()
        if path.exists():
            conn = sqlite3.connect(path, timeout=10.0)
            try:
                tables = {
                    str(row[0])
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    ).fetchall()
                }
                now = _iso(_utcnow())
                if "span_sync_state" in tables:
                    cursor = conn.execute(
                        """
                        UPDATE span_sync_state
                        SET applied_version = 0, initialized = 0, lease_owner = NULL,
                            lease_expires_at = NULL,
                            fencing_token = fencing_token + 1, updated_at = ?
                        """,
                        (now,),
                    )
                    result["span_scopes_invalidated"] = int(cursor.rowcount or 0)
                if "span_index_outbox" in tables:
                    cursor = conn.execute("DELETE FROM span_index_outbox")
                    result["span_outbox_cleared"] = int(cursor.rowcount or 0)
                if "span_deletion_verifications" in tables:
                    cursor = conn.execute("DELETE FROM span_deletion_verifications")
                    result["span_verifications_cleared"] = int(cursor.rowcount or 0)
                conn.commit()
            finally:
                conn.close()
    return result


def _reconcile_sqlite_deletion_ledger_after_restore(auth_path: str | Path) -> dict[str, Any]:
    """Merge restored tombstones with the independent control ledger and replay.

    If no independent control DB exists for this auth path, no ledger was ever
    recorded and reconciliation is a no-op (backward compatible with legacy
    metadata-only backups).
    """
    try:
        from hippocampai.consistency.control_store import (
            ControlStore,
            resolve_control_db_path,
        )
        from hippocampai.consistency.store import MutationStore
    except Exception as exc:  # noqa: BLE001
        raise RestoreError(
            f"Cannot load independent deletion ledger support: {type(exc).__name__}: {exc}"
        ) from exc
    control_path = resolve_control_db_path(auth_path=auth_path)
    if not control_path or not Path(control_path).exists():
        return {
            "enabled": False,
            "control_db_path": str(control_path) if control_path else None,
            "ledger_entries": 0,
            "reapplied_to_restored_metadata": 0,
        }
    try:
        control = ControlStore(sqlite_path=control_path, db_type="sqlite")
        conn = sqlite3.connect(str(auth_path))
        try:
            table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_tombstones'"
            ).fetchone()
            if table is not None:
                rows = conn.execute(
                    "SELECT memory_id, user_id, reason, operation_id, metadata, deleted_at "
                    "FROM memory_tombstones"
                ).fetchall()
                existing_entries = [
                    {
                        "memory_id": str(row[0]),
                        "user_id": str(row[1]),
                        "reason": str(row[2]),
                        "operation_id": row[3],
                        "metadata": json.loads(row[4]) if row[4] else {},
                        "deleted_at": row[5],
                    }
                    for row in rows
                ]
                control.merge_entries(existing_entries)
        finally:
            conn.close()
        store = MutationStore(str(auth_path))
        reapplied = control.merge_into_store(store)
        cache_generation = control.bump_cache_generation("query")
        ledger_entries = len(control.list_deletions())
        return {
            "enabled": True,
            "control_db_path": str(control_path),
            "ledger_entries": ledger_entries,
            "reapplied_to_restored_metadata": reapplied,
            "cache_generation": cache_generation,
        }
    except RestoreError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise RestoreError(
            "Independent deletion ledger replay after metadata restore failed: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def restore_metadata(
    backup_dir: str | Path,
    auth_path: str | Path,
    jobs_path: Optional[str | Path] = None,
    *,
    force: bool = False,
    extra_sqlite: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Verify and restore SQLite metadata backup into configured target paths.

    When ``extra_sqlite`` supplies derived ``lexical``/``span_state`` targets,
    manifests containing those kinds are restored with checksum validation, and
    all derived checkpoints/outboxes are invalidated afterwards so stale child
    spans or index state cannot survive a restore/resurrection.
    """
    backup = Path(backup_dir).expanduser()
    manifest_path = backup / "manifest.json"
    if not manifest_path.exists():
        raise RestoreError(f"Backup manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RestoreError(f"Invalid backup manifest: {exc}") from exc
    if manifest.get("kind") != "hippocampai-metadata-backup" or manifest.get("format") != 1:
        raise RestoreError("Unsupported backup manifest format")
    entries = manifest.get("files") or []
    if not isinstance(entries, list) or not entries:
        raise RestoreError("Backup manifest has no files")

    extra_targets = _validate_extra_sqlite(extra_sqlite)
    target_by_kind: dict[str, Path] = {"auth": Path(auth_path).expanduser()}
    if jobs_path:
        target_by_kind["jobs"] = Path(jobs_path).expanduser()
    target_by_kind.update(extra_targets)

    verified: list[tuple[dict[str, Any], Path, Path]] = []
    seen_kinds: set[str] = set()
    for entry in entries:
        kind = str(entry.get("kind", ""))
        filename = str(entry.get("file", ""))
        if kind not in target_by_kind:
            if kind == "jobs" and jobs_path is None:
                raise RestoreError(
                    "Backup contains a jobs DB but no jobs_path was supplied for restore"
                )
            if kind in _EXTRA_SQLITE_KINDS:
                raise RestoreError(
                    f"Backup contains {kind!r} state but no target path was supplied "
                    "in extra_sqlite for restore"
                )
            raise RestoreError(f"Unknown backup file kind: {kind!r}")
        if kind in seen_kinds:
            raise RestoreError(f"Duplicate kind in backup manifest: {kind!r}")
        seen_kinds.add(kind)
        if not filename or Path(filename).name != filename:
            raise RestoreError(f"Unsafe backup filename in manifest: {filename!r}")
        source = backup / filename
        _validate_sqlite_file(source, str(entry.get("sha256", "")), label=kind)
        verified.append((entry, source, target_by_kind[kind]))

    existing = [
        str(target)
        for _entry, _source, target in verified
        if target.exists()
    ]
    if existing and not force:
        raise RestoreError(
            "Refusing to overwrite existing metadata files without force: "
            f"{existing}. Pass force=True (CLI: --force) after confirming a backup."
        )
    # Derived lexical/span-state targets are rebuildable and are invalidated
    # immediately after restore, so overwriting them does not require force and
    # cannot resurrect stale child spans/checkpoints.

    timestamp = _utcnow().strftime("%Y%m%dT%H%M%SZ")
    pre_restore: list[str] = []
    restored: list[dict[str, Any]] = []
    for entry, source, target in verified:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            safety = target.with_name(f"{target.name}.pre-restore-{timestamp}")
            try:
                _sqlite_backup(target, safety)
            except Exception:
                shutil.copy2(target, safety)
                os.chmod(safety, 0o600)
            pre_restore.append(str(safety))
        fd, temp_name = tempfile.mkstemp(
            prefix=f"{target.name}.restore-", suffix=".tmp", dir=str(target.parent)
        )
        os.close(fd)
        temp_path = Path(temp_name)
        try:
            shutil.copy2(source, temp_path)
            os.chmod(temp_path, 0o600)
            for suffix in ("-wal", "-shm"):
                stale = Path(str(target) + suffix)
                if stale.exists():
                    stale.unlink()
            os.replace(temp_path, target)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
        check = sqlite3.connect(f"{target.resolve().as_uri()}?mode=ro", uri=True)
        try:
            integrity = check.execute("PRAGMA integrity_check").fetchone()
        finally:
            check.close()
        if not integrity or integrity[0] != "ok":
            raise RestoreError(f"Restored database failed integrity check: {target}")
        restored.append(
            {
                "kind": entry["kind"],
                "path": str(target),
                "sha256": entry["sha256"],
                "schema_version": entry.get("schema_version"),
            }
        )

    derived_invalidation = invalidate_derived_sqlite_state(
        lexical_path=extra_targets.get("lexical"),
        span_state_path=extra_targets.get("span_state"),
    )
    deletion_ledger = _reconcile_sqlite_deletion_ledger_after_restore(auth_path)
    return {
        "restored": restored,
        "pre_restore_backups": pre_restore,
        "source_backup": str(backup),
        "derived_state_invalidated": derived_invalidation,
        "deletion_ledger": deletion_ledger,
        "schema_version": next(
            (entry.get("schema_version") for entry in entries if entry.get("kind") == "auth"),
            None,
        ),
    }
