"""Independent durable deletion ledger and coordinated write barriers.

The control store lives outside the restore-replaced metadata tables/schema:

* SQLite: a separate control SQLite file beside the auth metadata DB
  (``CONTROL_DB_PATH`` or ``<SQLITE_PATH>.control.db``). Metadata restore
  replaces auth/jobs/derived files but never this control file.
* PostgreSQL: a separate ``hippocampai_control`` schema; pg_dump/restore and
  public metadata schema resets operate only on ``public`` while the control
  schema persists independently.

Hard deletions are recorded monotonically in ``memory_deletion_ledger`` and
replayed into restored metadata/Qdrant verification, so a backup that predates
a deletion cannot resurrect the memory. ``memory_write_barriers`` provides a
cross-worker exclusive barrier acquired by backup/restore and checked by
mutation/write paths before mutating Qdrant/metadata.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from hippocampai.consistency.errors import ConsistencyError, WriteBarrierError

logger = logging.getLogger(__name__)

CONTROL_SCHEMA_NAME = "hippocampai_control"
BARRIER_SCOPE = "backup_restore"

SQLITE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS memory_deletion_ledger (
    memory_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    operation_id TEXT,
    metadata TEXT NOT NULL DEFAULT '{}',
    deleted_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_deletion_ledger_user
    ON memory_deletion_ledger(user_id);
CREATE TABLE IF NOT EXISTS memory_write_barriers (
    barrier_id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    owner TEXT NOT NULL,
    reason TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}',
    acquired_at TEXT NOT NULL,
    heartbeat_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_write_barriers_scope_expires
    ON memory_write_barriers(scope, expires_at);
CREATE TABLE IF NOT EXISTS memory_cache_generations (
    scope TEXT PRIMARY KEY,
    generation INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
"""

POSTGRES_SCHEMA_SQL = (
    f"CREATE SCHEMA IF NOT EXISTS {CONTROL_SCHEMA_NAME}",
    f"""
    CREATE TABLE IF NOT EXISTS {CONTROL_SCHEMA_NAME}.memory_deletion_ledger (
        memory_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        reason TEXT NOT NULL,
        operation_id TEXT,
        metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        deleted_at TIMESTAMPTZ NOT NULL
    )
    """,
    f"""
    CREATE INDEX IF NOT EXISTS idx_deletion_ledger_user
    ON {CONTROL_SCHEMA_NAME}.memory_deletion_ledger(user_id)
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {CONTROL_SCHEMA_NAME}.memory_write_barriers (
        barrier_id TEXT PRIMARY KEY,
        scope TEXT NOT NULL,
        owner TEXT NOT NULL,
        reason TEXT NOT NULL,
        metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
        acquired_at TIMESTAMPTZ NOT NULL,
        heartbeat_at TIMESTAMPTZ NOT NULL,
        expires_at TIMESTAMPTZ NOT NULL
    )
    """,
    f"""
    CREATE INDEX IF NOT EXISTS idx_write_barriers_scope_expires
    ON {CONTROL_SCHEMA_NAME}.memory_write_barriers(scope, expires_at)
    """,
    f"""
    CREATE TABLE IF NOT EXISTS {CONTROL_SCHEMA_NAME}.memory_cache_generations (
        scope TEXT PRIMARY KEY,
        generation BIGINT NOT NULL DEFAULT 0,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _parse_dt(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    parsed = datetime.fromisoformat(str(value))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _default_owner(prefix: str) -> str:
    return f"{prefix}:{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:12]}"


def resolve_control_db_path(
    *,
    config: Any = None,
    auth_path: Optional[str | Path] = None,
) -> Optional[Path]:
    """Resolve SQLite control DB path (independent from auth metadata backup)."""
    explicit = getattr(config, "control_db_path", None) if config is not None else None
    if explicit:
        return Path(str(explicit)).expanduser()
    raw_auth = auth_path if auth_path is not None else getattr(config, "sqlite_path", None)
    if not raw_auth:
        return None
    auth = Path(str(raw_auth)).expanduser()
    if str(auth) == ":memory:" or auth.name == ":memory:":
        return None
    return auth.with_name(f"{auth.name}.control.db")


def resolve_db_type(config: Any = None, db_type: Optional[str] = None) -> str:
    value = db_type or (getattr(config, "db_type", "sqlite") if config is not None else "sqlite")
    return "postgres" if str(value).lower() == "postgres" else "sqlite"


class _NullControlStore:
    """Disabled control store for lightweight test doubles without a DB path."""

    enabled = False
    db_type = "memory"

    def ensure_writes_allowed(self) -> None:
        return None

    def record_deletion(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "memory_id": str(args[0]) if args else str(kwargs.get("memory_id") or ""),
            "user_id": str(kwargs.get("user_id") or "unknown"),
            "reason": str(kwargs.get("reason") or "deleted"),
            "operation_id": kwargs.get("operation_id"),
            "metadata": kwargs.get("metadata") or {},
            "deleted_at": _iso(_utcnow()),
        }

    def list_deletions(self, user_id: Optional[str] = None) -> list[dict[str, Any]]:
        return []

    def deletion_ids(self, user_id: Optional[str] = None) -> set[str]:
        return set()

    def is_deleted(self, memory_id: str) -> bool:
        return False

    def _has_deletion(self, memory_id: str) -> bool:
        return False

    def sync_from_store(self, store: Any) -> int:
        return 0

    def merge_into_store(self, store: Any) -> int:
        return 0

    def merge_entries(self, entries: list[dict[str, Any]]) -> int:
        return 0

    def get_active_barrier(self, scope: Optional[str] = None, **kwargs: Any) -> None:
        return None

    def get_cache_generation(self, scope: str = "query") -> int:
        return 0

    def bump_cache_generation(self, scope: str = "query") -> int:
        return 0


class ControlStore:
    """SQLite/PostgreSQL control store: durable deletion ledger + write barriers."""

    def __init__(
        self,
        *,
        config: Any = None,
        sqlite_path: Optional[str | Path] = None,
        db_type: Optional[str] = None,
    ) -> None:
        self.config = config
        self.db_type = resolve_db_type(config, db_type)
        self.sqlite_path: Optional[Path] = None
        if self.db_type == "sqlite":
            self.sqlite_path = (
                Path(str(sqlite_path)).expanduser()
                if sqlite_path is not None
                else resolve_control_db_path(config=config)
            )
            if self.sqlite_path is None:
                raise ValueError("SQLite ControlStore requires a file-backed control path")
        self._schema_lock = threading.Lock()
        self._schema_ready = False
        self._read_state = threading.local()
        self._ensure_schema()

    @classmethod
    def for_config(cls, config: Any) -> Any:
        if resolve_db_type(config) == "sqlite" and resolve_control_db_path(config=config) is None:
            return _NullControlStore()
        return cls(config=config)

    @classmethod
    def for_store(cls, store: Any) -> Any:
        config = getattr(store, "config", None)
        if config is not None and str(getattr(config, "db_type", "")).lower() == "postgres":
            return cls(config=config)
        db_path = getattr(store, "db_path", None)
        if not db_path:
            return _NullControlStore()
        text = str(db_path)
        if text.startswith("postgres"):
            if config is None:
                return _NullControlStore()
            return cls(config=config)
        control_path = resolve_control_db_path(config=config, auth_path=text)
        if control_path is None:
            return _NullControlStore()
        return cls(sqlite_path=control_path, db_type="sqlite")

    @classmethod
    def for_auth_path(cls, auth_path: str | Path) -> Optional["ControlStore"]:
        path = resolve_control_db_path(auth_path=auth_path)
        if path is None:
            return None
        return cls(sqlite_path=path, db_type="sqlite")

    def _ensure_schema(self) -> None:
        if self._schema_ready:
            return
        with self._schema_lock:
            if self._schema_ready:
                return
            if self.db_type == "sqlite":
                assert self.sqlite_path is not None
                parent = self.sqlite_path.parent
                if str(parent) not in ("", "."):
                    parent.mkdir(parents=True, exist_ok=True)
                existed = self.sqlite_path.exists()
                conn = sqlite3.connect(str(self.sqlite_path), timeout=5.0)
                try:
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.executescript(SQLITE_SCHEMA_SQL)
                    conn.commit()
                finally:
                    conn.close()
                if not existed:
                    try:
                        os.chmod(self.sqlite_path, 0o600)
                    except OSError:
                        pass
            else:
                conn = self._pg_connect()
                try:
                    conn.autocommit = True
                    cur = conn.cursor()
                    try:
                        for statement in POSTGRES_SCHEMA_SQL:
                            cur.execute(statement)
                    finally:
                        cur.close()
                finally:
                    conn.close()
            self._schema_ready = True

    def _pg_connect(self) -> Any:
        try:
            import psycopg2
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ConsistencyError(
                "psycopg2 is required for PostgreSQL control store"
            ) from exc
        return psycopg2.connect(
            host=str(getattr(self.config, "postgres_host", "localhost")),
            port=int(getattr(self.config, "postgres_port", 5432)),
            dbname=str(getattr(self.config, "postgres_db", "hippocampai")),
            user=str(getattr(self.config, "postgres_user", "hippocampai")),
            password=str(getattr(self.config, "postgres_password", "")),
            connect_timeout=5,
        )

    @contextmanager
    def _sqlite_connect(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        assert self.sqlite_path is not None
        if not write:
            # Query-time cache generation/deletion lookups reuse a per-thread
            # autocommit connection but still observe newly committed WAL state
            # from other workers/processes.
            conn = getattr(self._read_state, "connection", None)
            if conn is None:
                conn = sqlite3.connect(str(self.sqlite_path), timeout=5.0)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA busy_timeout=5000")
                self._read_state.connection = conn
            yield conn
            return
        conn = sqlite3.connect(str(self.sqlite_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            if write:
                conn.execute("PRAGMA synchronous=NORMAL")
            yield conn
            if write:
                conn.commit()
        except Exception:
            if write:
                conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Independent durable deletion ledger
    # ------------------------------------------------------------------

    def record_deletion(
        self,
        memory_id: str,
        user_id: str,
        reason: str = "deleted",
        *,
        operation_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        deleted_at: Optional[datetime | str] = None,
    ) -> dict[str, Any]:
        memory_id = str(memory_id)
        if not memory_id:
            raise ValueError("memory_id is required")
        ts = _parse_dt(deleted_at) if deleted_at is not None else _utcnow()
        payload = metadata or {}
        if self.db_type == "sqlite":
            with self._sqlite_connect() as conn:
                conn.execute(
                    """
                    INSERT INTO memory_deletion_ledger (
                        memory_id, user_id, reason, operation_id, metadata, deleted_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(memory_id) DO NOTHING
                    """,
                    (
                        memory_id,
                        str(user_id),
                        str(reason),
                        operation_id,
                        json.dumps(payload, default=str, sort_keys=True),
                        _iso(ts),
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM memory_deletion_ledger WHERE memory_id = ?",
                    (memory_id,),
                ).fetchone()
                return self._ledger_row(row)
        conn = self._pg_connect()
        try:
            conn.autocommit = False
            cur = conn.cursor()
            try:
                cur.execute(
                    f"""
                    INSERT INTO {CONTROL_SCHEMA_NAME}.memory_deletion_ledger (
                        memory_id, user_id, reason, operation_id, metadata, deleted_at
                    ) VALUES (%s, %s, %s, %s, %s::jsonb, %s)
                    ON CONFLICT (memory_id) DO NOTHING
                    """,
                    (
                        memory_id,
                        str(user_id),
                        str(reason),
                        operation_id,
                        json.dumps(payload, default=str, sort_keys=True),
                        ts,
                    ),
                )
                cur.execute(
                    f"SELECT * FROM {CONTROL_SCHEMA_NAME}.memory_deletion_ledger "
                    "WHERE memory_id = %s",
                    (memory_id,),
                )
                row = cur.fetchone()
                cols = [desc[0] for desc in cur.description]
                conn.commit()
                return self._ledger_mapping(cols, row)
            finally:
                cur.close()
        finally:
            conn.close()

    @staticmethod
    def _ledger_row(row: Any) -> dict[str, Any]:
        metadata = row["metadata"]
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except (TypeError, ValueError):
                metadata = {}
        return {
            "memory_id": str(row["memory_id"]),
            "user_id": str(row["user_id"]),
            "reason": str(row["reason"]),
            "operation_id": row["operation_id"],
            "metadata": metadata if isinstance(metadata, dict) else {},
            "deleted_at": _parse_dt(row["deleted_at"]).isoformat(),
        }

    @staticmethod
    def _ledger_mapping(cols: list[str], row: Any) -> dict[str, Any]:
        data = dict(zip(cols, row))
        metadata = data.get("metadata")
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except (TypeError, ValueError):
                metadata = {}
        return {
            "memory_id": str(data["memory_id"]),
            "user_id": str(data["user_id"]),
            "reason": str(data["reason"]),
            "operation_id": data.get("operation_id"),
            "metadata": metadata if isinstance(metadata, dict) else {},
            "deleted_at": _parse_dt(data["deleted_at"]).isoformat(),
        }

    def list_deletions(self, user_id: Optional[str] = None) -> list[dict[str, Any]]:
        if self.db_type == "sqlite":
            with self._sqlite_connect(write=False) as conn:
                if user_id is None:
                    rows = conn.execute(
                        "SELECT * FROM memory_deletion_ledger ORDER BY deleted_at, memory_id"
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM memory_deletion_ledger WHERE user_id = ? "
                        "ORDER BY deleted_at, memory_id",
                        (str(user_id),),
                    ).fetchall()
                return [self._ledger_row(row) for row in rows]
        conn = self._pg_connect()
        try:
            cur = conn.cursor()
            try:
                if user_id is None:
                    cur.execute(
                        f"SELECT * FROM {CONTROL_SCHEMA_NAME}.memory_deletion_ledger "
                        "ORDER BY deleted_at, memory_id"
                    )
                else:
                    cur.execute(
                        f"SELECT * FROM {CONTROL_SCHEMA_NAME}.memory_deletion_ledger "
                        "WHERE user_id = %s ORDER BY deleted_at, memory_id",
                        (str(user_id),),
                    )
                cols = [desc[0] for desc in cur.description]
                return [self._ledger_mapping(cols, row) for row in cur.fetchall() or []]
            finally:
                cur.close()
        finally:
            conn.close()

    def deletion_ids(self, user_id: Optional[str] = None) -> set[str]:
        return {item["memory_id"] for item in self.list_deletions(user_id=user_id)}

    def merge_entries(self, entries: list[dict[str, Any]]) -> int:
        """Append ledger entries monotonically; existing memory_ids are preserved."""
        added = 0
        for item in entries:
            memory_id = str(item.get("memory_id") or "")
            if not memory_id:
                continue
            before = self._has_deletion(memory_id)
            self.record_deletion(
                memory_id,
                str(item.get("user_id") or "unknown"),
                str(item.get("reason") or "deleted"),
                operation_id=item.get("operation_id"),
                metadata=item.get("metadata") if isinstance(item.get("metadata"), dict) else {},
                deleted_at=item.get("deleted_at"),
            )
            if not before:
                added += 1
        return added

    def is_deleted(self, memory_id: str) -> bool:
        return self._has_deletion(memory_id)

    def _has_deletion(self, memory_id: str) -> bool:
        if self.db_type == "sqlite":
            with self._sqlite_connect(write=False) as conn:
                row = conn.execute(
                    "SELECT 1 FROM memory_deletion_ledger WHERE memory_id = ?",
                    (str(memory_id),),
                ).fetchone()
                return row is not None
        conn = self._pg_connect()
        try:
            cur = conn.cursor()
            try:
                cur.execute(
                    f"SELECT 1 FROM {CONTROL_SCHEMA_NAME}.memory_deletion_ledger "
                    "WHERE memory_id = %s",
                    (str(memory_id),),
                )
                return cur.fetchone() is not None
            finally:
                cur.close()
        finally:
            conn.close()

    def sync_from_store(self, store: Any) -> int:
        """Copy existing metadata-store tombstones into the independent ledger."""
        added = 0
        existing = self.deletion_ids()
        offset = 0
        page_size = 500
        while True:
            rows = store.list_tombstones(limit=page_size, offset=offset)
            if not rows:
                break
            for tombstone in rows:
                if isinstance(tombstone, dict):
                    memory_id = str(tombstone.get("memory_id") or "")
                    user_id = str(tombstone.get("user_id") or "unknown")
                    reason = str(tombstone.get("reason") or "deleted")
                    operation_id = tombstone.get("operation_id")
                    metadata = tombstone.get("metadata") or {}
                    deleted_at = tombstone.get("deleted_at")
                else:
                    memory_id = str(getattr(tombstone, "memory_id", ""))
                    user_id = str(getattr(tombstone, "user_id", "unknown"))
                    reason = str(getattr(tombstone, "reason", "deleted"))
                    operation_id = getattr(tombstone, "operation_id", None)
                    metadata = getattr(tombstone, "metadata", {}) or {}
                    deleted_at = getattr(tombstone, "deleted_at", None)
                if not memory_id or memory_id in existing:
                    continue
                self.record_deletion(
                    memory_id,
                    user_id,
                    reason,
                    operation_id=operation_id,
                    metadata=metadata if isinstance(metadata, dict) else {},
                    deleted_at=deleted_at,
                )
                existing.add(memory_id)
                added += 1
            offset += len(rows)
            if len(rows) < page_size:
                break
        return added

    def merge_into_store(self, store: Any) -> int:
        """Replay independent-ledger tombstones into a metadata mutation store."""
        existing = set()
        get_ids = getattr(store, "get_tombstone_ids", None)
        if callable(get_ids):
            try:
                existing = set(get_ids())
            except TypeError:
                existing = set(get_ids(None))
        applied = 0
        for item in self.list_deletions():
            memory_id = item["memory_id"]
            if memory_id in existing:
                continue
            deleted_at = _parse_dt(item["deleted_at"])
            try:
                store.add_tombstone(
                    memory_id,
                    item["user_id"],
                    item["reason"],
                    operation_id=item.get("operation_id"),
                    metadata=item.get("metadata") or {},
                    deleted_at=deleted_at,
                )
            except TypeError:
                store.add_tombstone(
                    memory_id,
                    item["user_id"],
                    item["reason"],
                    operation_id=item.get("operation_id"),
                    metadata=item.get("metadata") or {},
                )
            applied += 1
        return applied

    # ------------------------------------------------------------------
    # Coordinated write barriers
    # ------------------------------------------------------------------

    def clear_expired_barriers(self, scope: Optional[str] = None) -> int:
        now = _utcnow()
        if self.db_type == "sqlite":
            with self._sqlite_connect() as conn:
                if scope is None:
                    cursor = conn.execute(
                        "DELETE FROM memory_write_barriers WHERE expires_at <= ?",
                        (_iso(now),),
                    )
                else:
                    cursor = conn.execute(
                        "DELETE FROM memory_write_barriers WHERE scope = ? AND expires_at <= ?",
                        (scope, _iso(now)),
                    )
                return int(cursor.rowcount or 0)
        conn = self._pg_connect()
        try:
            conn.autocommit = False
            cur = conn.cursor()
            try:
                if scope is None:
                    cur.execute(
                        f"DELETE FROM {CONTROL_SCHEMA_NAME}.memory_write_barriers "
                        "WHERE expires_at <= %s",
                        (now,),
                    )
                else:
                    cur.execute(
                        f"DELETE FROM {CONTROL_SCHEMA_NAME}.memory_write_barriers "
                        "WHERE scope = %s AND expires_at <= %s",
                        (scope, now),
                    )
                count = int(cur.rowcount or 0)
                conn.commit()
                return count
            finally:
                cur.close()
        finally:
            conn.close()

    @staticmethod
    def _barrier_row(row: Any) -> dict[str, Any]:
        metadata = row["metadata"]
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except (TypeError, ValueError):
                metadata = {}
        return {
            "barrier_id": str(row["barrier_id"]),
            "scope": str(row["scope"]),
            "owner": str(row["owner"]),
            "reason": str(row["reason"]),
            "metadata": metadata if isinstance(metadata, dict) else {},
            "acquired_at": _parse_dt(row["acquired_at"]).isoformat(),
            "heartbeat_at": _parse_dt(row["heartbeat_at"]).isoformat(),
            "expires_at": _parse_dt(row["expires_at"]).isoformat(),
        }

    @staticmethod
    def _barrier_mapping(cols: list[str], row: Any) -> dict[str, Any]:
        data = dict(zip(cols, row))
        metadata = data.get("metadata")
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except (TypeError, ValueError):
                metadata = {}
        return {
            "barrier_id": str(data["barrier_id"]),
            "scope": str(data["scope"]),
            "owner": str(data["owner"]),
            "reason": str(data["reason"]),
            "metadata": metadata if isinstance(metadata, dict) else {},
            "acquired_at": _parse_dt(data["acquired_at"]).isoformat(),
            "heartbeat_at": _parse_dt(data["heartbeat_at"]).isoformat(),
            "expires_at": _parse_dt(data["expires_at"]).isoformat(),
        }

    def get_active_barrier(
        self,
        scope: Optional[str] = None,
        *,
        now: Optional[datetime] = None,
    ) -> Optional[dict[str, Any]]:
        current = now or _utcnow()
        if self.db_type == "sqlite":
            with self._sqlite_connect(write=False) as conn:
                if scope is None:
                    row = conn.execute(
                        "SELECT * FROM memory_write_barriers WHERE expires_at > ? "
                        "ORDER BY acquired_at LIMIT 1",
                        (_iso(current),),
                    ).fetchone()
                else:
                    row = conn.execute(
                        "SELECT * FROM memory_write_barriers WHERE scope = ? "
                        "AND expires_at > ? ORDER BY acquired_at LIMIT 1",
                        (scope, _iso(current)),
                    ).fetchone()
                return self._barrier_row(row) if row is not None else None
        conn = self._pg_connect()
        try:
            cur = conn.cursor()
            try:
                if scope is None:
                    cur.execute(
                        f"SELECT * FROM {CONTROL_SCHEMA_NAME}.memory_write_barriers "
                        "WHERE expires_at > %s ORDER BY acquired_at LIMIT 1",
                        (current,),
                    )
                else:
                    cur.execute(
                        f"SELECT * FROM {CONTROL_SCHEMA_NAME}.memory_write_barriers "
                        "WHERE scope = %s AND expires_at > %s "
                        "ORDER BY acquired_at LIMIT 1",
                        (scope, current),
                    )
                row = cur.fetchone()
                if row is None:
                    return None
                cols = [desc[0] for desc in cur.description]
                return self._barrier_mapping(cols, row)
            finally:
                cur.close()
        finally:
            conn.close()

    def ensure_writes_allowed(self) -> None:
        active = self.get_active_barrier(BARRIER_SCOPE)
        if active is not None:
            raise WriteBarrierError(
                "Memory writes are blocked by active "
                f"{active.get('reason', 'maintenance')} barrier "
                f"(owner={active.get('owner')}, expires_at={active.get('expires_at')})"
            )

    def get_cache_generation(self, scope: str = "query") -> int:
        """Return the durable cross-worker cache generation for *scope*."""
        if self.db_type == "sqlite":
            with self._sqlite_connect(write=False) as conn:
                row = conn.execute(
                    "SELECT generation FROM memory_cache_generations WHERE scope = ?",
                    (str(scope),),
                ).fetchone()
                return int(row["generation"]) if row is not None else 0
        conn = self._pg_connect()
        try:
            cur = conn.cursor()
            try:
                cur.execute(
                    f"SELECT generation FROM {CONTROL_SCHEMA_NAME}.memory_cache_generations "
                    "WHERE scope = %s",
                    (str(scope),),
                )
                row = cur.fetchone()
                return int(row[0]) if row is not None else 0
            finally:
                cur.close()
        finally:
            conn.close()

    def bump_cache_generation(self, scope: str = "query") -> int:
        """Atomically advance durable cache generation, invalidating all workers."""
        now = _utcnow()
        if self.db_type == "sqlite":
            with self._sqlite_connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    INSERT INTO memory_cache_generations (scope, generation, updated_at)
                    VALUES (?, 1, ?)
                    ON CONFLICT(scope) DO UPDATE SET
                        generation = memory_cache_generations.generation + 1,
                        updated_at = excluded.updated_at
                    """,
                    (str(scope), _iso(now)),
                )
                row = conn.execute(
                    "SELECT generation FROM memory_cache_generations WHERE scope = ?",
                    (str(scope),),
                ).fetchone()
                return int(row["generation"])
        conn = self._pg_connect()
        try:
            conn.autocommit = False
            cur = conn.cursor()
            try:
                cur.execute(
                    f"""
                    INSERT INTO {CONTROL_SCHEMA_NAME}.memory_cache_generations (
                        scope, generation, updated_at
                    ) VALUES (%s, 1, %s)
                    ON CONFLICT (scope) DO UPDATE SET
                        generation = {CONTROL_SCHEMA_NAME}.memory_cache_generations.generation + 1,
                        updated_at = EXCLUDED.updated_at
                    RETURNING generation
                    """,
                    (str(scope), now),
                )
                generation = int(cur.fetchone()[0])
                conn.commit()
                return generation
            finally:
                cur.close()
        finally:
            conn.close()

    def acquire_write_barrier(
        self,
        reason: str,
        *,
        scope: str = BARRIER_SCOPE,
        owner: Optional[str] = None,
        ttl_seconds: float = 900.0,
        metadata: Optional[dict[str, Any]] = None,
        adopt: bool = False,
        adopt_key: Optional[str] = None,
    ) -> dict[str, Any]:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        owner = owner or _default_owner("barrier")
        barrier_id = str(uuid.uuid4())
        now = _utcnow()
        expires = now + timedelta(seconds=float(ttl_seconds))
        payload = metadata or {}
        payload_text = json.dumps(payload, default=str, sort_keys=True)
        if self.db_type == "sqlite":
            with self._sqlite_connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "DELETE FROM memory_write_barriers WHERE expires_at <= ?",
                    (_iso(now),),
                )
                existing = conn.execute(
                    "SELECT * FROM memory_write_barriers WHERE scope = ?",
                    (scope,),
                ).fetchone()
                if existing is not None:
                    existing_meta = self._barrier_row(existing)["metadata"]
                    can_adopt = bool(adopt) and adopt_key is not None and (
                        str(existing_meta.get("adopt_key") or "") == str(adopt_key)
                    )
                    if not can_adopt:
                        conn.rollback()
                        raise WriteBarrierError(
                            "An active write barrier already exists for scope "
                            f"{scope!r}: owner={existing['owner']} reason={existing['reason']} "
                            f"expires_at={existing['expires_at']}"
                        )
                    conn.execute(
                        "DELETE FROM memory_write_barriers WHERE barrier_id = ?",
                        (existing["barrier_id"],),
                    )
                conn.execute(
                    """
                    INSERT INTO memory_write_barriers (
                        barrier_id, scope, owner, reason, metadata,
                        acquired_at, heartbeat_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        barrier_id,
                        scope,
                        owner,
                        str(reason),
                        payload_text,
                        _iso(now),
                        _iso(now),
                        _iso(expires),
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM memory_write_barriers WHERE barrier_id = ?",
                    (barrier_id,),
                ).fetchone()
                return self._barrier_row(row)
        conn = self._pg_connect()
        try:
            conn.autocommit = False
            cur = conn.cursor()
            try:
                cur.execute(
                    "SELECT pg_advisory_xact_lock(hashtext(%s))", ("hippocampai_write_barrier",)
                )
                cur.execute(
                    f"DELETE FROM {CONTROL_SCHEMA_NAME}.memory_write_barriers "
                    "WHERE expires_at <= %s",
                    (now,),
                )
                cur.execute(
                    f"SELECT * FROM {CONTROL_SCHEMA_NAME}.memory_write_barriers "
                    "WHERE scope = %s FOR UPDATE",
                    (scope,),
                )
                existing = cur.fetchone()
                if existing is not None:
                    cols = [desc[0] for desc in cur.description]
                    existing_record = self._barrier_mapping(cols, existing)
                    existing_meta = existing_record["metadata"]
                    can_adopt = bool(adopt) and adopt_key is not None and (
                        str(existing_meta.get("adopt_key") or "") == str(adopt_key)
                    )
                    if not can_adopt:
                        conn.rollback()
                        raise WriteBarrierError(
                            "An active write barrier already exists for scope "
                            f"{scope!r}: owner={existing_record.get('owner')} "
                            f"expires_at={existing_record.get('expires_at')}"
                        )
                    cur.execute(
                        f"DELETE FROM {CONTROL_SCHEMA_NAME}.memory_write_barriers "
                        "WHERE barrier_id = %s",
                        (existing_record["barrier_id"],),
                    )
                cur.execute(
                    f"""
                    INSERT INTO {CONTROL_SCHEMA_NAME}.memory_write_barriers (
                        barrier_id, scope, owner, reason, metadata,
                        acquired_at, heartbeat_at, expires_at
                    ) VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s)
                    """,
                    (
                        barrier_id,
                        scope,
                        owner,
                        str(reason),
                        payload_text,
                        now,
                        now,
                        expires,
                    ),
                )
                cur.execute(
                    f"SELECT * FROM {CONTROL_SCHEMA_NAME}.memory_write_barriers "
                    "WHERE barrier_id = %s",
                    (barrier_id,),
                )
                row = cur.fetchone()
                cols = [desc[0] for desc in cur.description]
                conn.commit()
                return self._barrier_mapping(cols, row)
            finally:
                cur.close()
        finally:
            conn.close()

    def heartbeat_write_barrier(
        self,
        barrier_id: str,
        owner: str,
        *,
        ttl_seconds: float = 900.0,
    ) -> dict[str, Any]:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        now = _utcnow()
        expires = now + timedelta(seconds=float(ttl_seconds))
        if self.db_type == "sqlite":
            with self._sqlite_connect() as conn:
                cursor = conn.execute(
                    "UPDATE memory_write_barriers SET heartbeat_at = ?, expires_at = ? "
                    "WHERE barrier_id = ? AND owner = ?",
                    (_iso(now), _iso(expires), barrier_id, owner),
                )
                if int(cursor.rowcount or 0) == 0:
                    raise WriteBarrierError(
                        f"Write barrier {barrier_id} is missing or owned by another worker"
                    )
                row = conn.execute(
                    "SELECT * FROM memory_write_barriers WHERE barrier_id = ?",
                    (barrier_id,),
                ).fetchone()
                return self._barrier_row(row)
        conn = self._pg_connect()
        try:
            conn.autocommit = False
            cur = conn.cursor()
            try:
                cur.execute(
                    f"UPDATE {CONTROL_SCHEMA_NAME}.memory_write_barriers "
                    "SET heartbeat_at = %s, expires_at = %s "
                    "WHERE barrier_id = %s AND owner = %s",
                    (now, expires, barrier_id, owner),
                )
                if int(cur.rowcount or 0) == 0:
                    conn.rollback()
                    raise WriteBarrierError(
                        f"Write barrier {barrier_id} is missing or owned by another worker"
                    )
                cur.execute(
                    f"SELECT * FROM {CONTROL_SCHEMA_NAME}.memory_write_barriers "
                    "WHERE barrier_id = %s",
                    (barrier_id,),
                )
                row = cur.fetchone()
                cols = [desc[0] for desc in cur.description]
                conn.commit()
                return self._barrier_mapping(cols, row)
            finally:
                cur.close()
        finally:
            conn.close()

    def release_write_barrier(self, barrier_id: str, owner: str) -> bool:
        if self.db_type == "sqlite":
            with self._sqlite_connect() as conn:
                cursor = conn.execute(
                    "DELETE FROM memory_write_barriers WHERE barrier_id = ? AND owner = ?",
                    (barrier_id, owner),
                )
                return bool(cursor.rowcount)
        conn = self._pg_connect()
        try:
            conn.autocommit = False
            cur = conn.cursor()
            try:
                cur.execute(
                    f"DELETE FROM {CONTROL_SCHEMA_NAME}.memory_write_barriers "
                    "WHERE barrier_id = %s AND owner = %s",
                    (barrier_id, owner),
                )
                released = bool(cur.rowcount)
                conn.commit()
                return released
            finally:
                cur.close()
        finally:
            conn.close()

    @contextmanager
    def write_barrier(
        self,
        reason: str,
        *,
        scope: str = BARRIER_SCOPE,
        owner: Optional[str] = None,
        ttl_seconds: float = 900.0,
        metadata: Optional[dict[str, Any]] = None,
        adopt: bool = False,
        adopt_key: Optional[str] = None,
    ) -> Iterator[dict[str, Any]]:
        record = self.acquire_write_barrier(
            reason,
            scope=scope,
            owner=owner,
            ttl_seconds=ttl_seconds,
            metadata=metadata,
            adopt=adopt,
            adopt_key=adopt_key,
        )
        try:
            yield record
        finally:
            try:
                self.release_write_barrier(record["barrier_id"], record["owner"])
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to release write barrier %s: %s", record["barrier_id"], exc)
