"""PostgreSQL-backed durable mutation and lifecycle state stores.

Used by distributed API/SDK deployments where SQLite metadata cannot be shared
safely across workers. The schema is managed by the supported
``hippocampai-metadata migrate`` runner (migrations 0002/0003).
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Any, Iterator, Optional
from uuid import uuid4

from hippocampai.consistency.errors import IdempotencyConflictError, VersionConflictError
from hippocampai.consistency.lifecycle_store import LifecycleStateStore
from hippocampai.consistency.store import (
    EntityVersion,
    MutationRecord,
    MutationStore,
    TombstoneRecord,
    _iso,
    _json,
    _utcnow,
    request_hash,
)

logger = logging.getLogger(__name__)


def _pg_connection_kwargs(config: Any) -> dict[str, Any]:
    return {
        "host": str(getattr(config, "postgres_host", "localhost")),
        "port": int(getattr(config, "postgres_port", 5432)),
        "dbname": str(getattr(config, "postgres_db", "hippocampai")),
        "user": str(getattr(config, "postgres_user", "hippocampai")),
        "password": str(getattr(config, "postgres_password", "")),
        "connect_timeout": 10,
    }


class _PostgresPoolMixin:
    """Lazily creates a psycopg2 connection pool and typed cursor helpers."""

    def _init_pool(self, config: Any) -> None:
        try:
            from psycopg2.extras import RealDictCursor
            from psycopg2.pool import ThreadedConnectionPool
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "psycopg2 is required for PostgreSQL mutation/lifecycle stores; "
                "install with pip install 'hippocampai[postgres]'"
            ) from exc
        self._psycopg2 = __import__("psycopg2")
        self._RealDictCursor = RealDictCursor
        kwargs = _pg_connection_kwargs(config)
        self._pool = ThreadedConnectionPool(1, 8, **kwargs)
        self._connection_kwargs = kwargs

    @contextmanager
    def _pg_cursor(self, *, write: bool = False) -> Iterator[Any]:
        conn = self._pool.getconn()
        try:
            conn.autocommit = False
            with conn.cursor(cursor_factory=self._RealDictCursor) as cur:
                yield cur
            if write:
                conn.commit()
            else:
                conn.rollback()
        except Exception:
            conn.rollback()
            raise
        finally:
            self._pool.putconn(conn)

    def close(self) -> None:
        pool = getattr(self, "_pool", None)
        if pool is not None:
            pool.closeall()
            self._pool = None


class PostgresMutationStore(_PostgresPoolMixin, MutationStore):
    """Same outbox/tombstone/version contract as MutationStore, backed by PostgreSQL."""

    def __init__(self, config: Any) -> None:
        self.config = config
        self.db_path = f"postgresql://{getattr(config, 'postgres_host', 'localhost')}:{getattr(config, 'postgres_port', 5432)}/{getattr(config, 'postgres_db', 'hippocampai')}"
        self._init_pool(config)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self._pg_cursor(write=False) as cur:
            for table in ("memory_mutations", "memory_tombstones", "memory_entity_versions"):
                cur.execute(
                    "SELECT to_regclass(%s) AS table_name",
                    (f"public.{table}",),
                )
                row = cur.fetchone()
                if not row or row["table_name"] is None:
                    raise RuntimeError(
                        f"PostgreSQL metadata table {table!r} is missing; run "
                        "'hippocampai-metadata migrate' first"
                    )

    @staticmethod
    def _operation_from_row(row: dict[str, Any]) -> MutationRecord:
        return MutationRecord(
            operation_id=row["operation_id"],
            idempotency_key=row["idempotency_key"],
            user_id=row["user_id"],
            memory_id=row["memory_id"],
            operation=row["operation"],
            request_hash=row["request_hash"],
            status=row["status"],
            payload=_json(row.get("payload"), {}),
            result=_json(row.get("result"), None),
            attempts=int(row["attempts"] or 0),
            last_error=row["last_error"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            completed_at=row["completed_at"],
        )

    @staticmethod
    def _tombstone_from_row(row: dict[str, Any]) -> TombstoneRecord:
        return TombstoneRecord(
            memory_id=row["memory_id"],
            user_id=row["user_id"],
            reason=row["reason"],
            operation_id=row["operation_id"],
            metadata=_json(row.get("metadata"), {}),
            deleted_at=row["deleted_at"],
        )

    @staticmethod
    def _version_from_row(row: dict[str, Any]) -> EntityVersion:
        return EntityVersion(
            memory_id=row["memory_id"],
            user_id=row["user_id"],
            version=int(row["version"]),
            deleted=bool(row["deleted"]),
            updated_at=row["updated_at"],
        )

    def begin_operation(
        self,
        *,
        user_id: str,
        memory_id: str,
        operation: str,
        payload: dict[str, Any],
        idempotency_key: Optional[str] = None,
        operation_id: Optional[str] = None,
        request_digest: Optional[str] = None,
        tombstone_reason: Optional[str] = None,
        tombstone_metadata: Optional[dict[str, Any]] = None,
    ) -> tuple[MutationRecord, bool]:
        op_id = operation_id or str(uuid4())
        digest = request_digest or request_hash(payload)
        now = _utcnow()
        payload_json = json.dumps(payload, default=str)
        tombstone_json = json.dumps(tombstone_metadata or {}, default=str)
        with self._pg_cursor(write=True) as cur:
            if idempotency_key is not None:
                cur.execute(
                    "SELECT * FROM memory_mutations "
                    "WHERE user_id = %s AND idempotency_key = %s FOR UPDATE",
                    (user_id, idempotency_key),
                )
                existing = cur.fetchone()
                if existing is not None:
                    if existing["request_hash"] != digest:
                        raise IdempotencyConflictError(
                            "Idempotency key was reused with a different request payload"
                        )
                    return self._operation_from_row(existing), False
            cur.execute(
                """
                INSERT INTO memory_mutations (
                    operation_id, idempotency_key, user_id, memory_id, operation,
                    request_hash, status, payload, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, 'pending', %s::jsonb, %s, %s)
                """,
                (
                    op_id,
                    idempotency_key,
                    user_id,
                    memory_id,
                    operation,
                    digest,
                    payload_json,
                    now,
                    now,
                ),
            )
            if tombstone_reason is not None:
                cur.execute(
                    """
                    INSERT INTO memory_tombstones (
                        memory_id, user_id, reason, operation_id, metadata, deleted_at
                    ) VALUES (%s, %s, %s, %s, %s::jsonb, %s)
                    ON CONFLICT(memory_id) DO NOTHING
                    """,
                    (
                        memory_id,
                        user_id,
                        tombstone_reason,
                        op_id,
                        tombstone_json,
                        now,
                    ),
                )
            cur.execute("SELECT * FROM memory_mutations WHERE operation_id = %s", (op_id,))
            return self._operation_from_row(cur.fetchone()), True

    def retry_operation(self, operation_id: str) -> Optional[MutationRecord]:
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                """
                UPDATE memory_mutations
                SET status = 'pending', updated_at = NOW(), completed_at = NULL
                WHERE operation_id = %s AND status IN ('pending', 'failed')
                """,
                (operation_id,),
            )
            cur.execute("SELECT * FROM memory_mutations WHERE operation_id = %s", (operation_id,))
            row = cur.fetchone()
            return self._operation_from_row(row) if row else None

    def complete_operation(
        self,
        operation_id: str,
        result: Any = None,
        *,
        mark_version: Optional[dict[str, Any]] = None,
    ) -> Optional[MutationRecord]:
        now = _utcnow()
        result_json = json.dumps(result, default=str) if result is not None else None
        with self._pg_cursor(write=True) as cur:
            if mark_version is not None:
                self._apply_version_unlocked(cur, now_iso=_iso(now), **mark_version)
            cur.execute(
                """
                UPDATE memory_mutations
                SET status = 'completed', result = %s::jsonb, last_error = NULL,
                    completed_at = %s, updated_at = %s
                WHERE operation_id = %s
                RETURNING *
                """,
                (result_json, now, now, operation_id),
            )
            row = cur.fetchone()
            return self._operation_from_row(row) if row else None

    def fail_operation(
        self, operation_id: str, error: str, *, retryable: bool = True
    ) -> Optional[MutationRecord]:
        status = "pending" if retryable else "failed"
        message = (error or "error")[:1000]
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                """
                UPDATE memory_mutations
                SET status = %s, attempts = attempts + 1, last_error = %s,
                    updated_at = NOW(), completed_at = NULL
                WHERE operation_id = %s
                RETURNING *
                """,
                (status, message, operation_id),
            )
            row = cur.fetchone()
            return self._operation_from_row(row) if row else None

    def compensate_operation(
        self, operation_id: str, reason: str = "tombstoned_before_replay"
    ) -> Optional[MutationRecord]:
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                """
                UPDATE memory_mutations
                SET status = 'compensated', last_error = %s, updated_at = NOW(),
                    completed_at = NOW()
                WHERE operation_id = %s AND status IN ('pending', 'failed')
                RETURNING *
                """,
                (reason[:1000], operation_id),
            )
            row = cur.fetchone()
            return self._operation_from_row(row) if row else None

    def get_operation(self, operation_id: str) -> Optional[MutationRecord]:
        with self._pg_cursor() as cur:
            cur.execute("SELECT * FROM memory_mutations WHERE operation_id = %s", (operation_id,))
            row = cur.fetchone()
            return self._operation_from_row(row) if row else None

    def get_operation_by_idempotency(
        self, user_id: str, idempotency_key: str
    ) -> Optional[MutationRecord]:
        with self._pg_cursor() as cur:
            cur.execute(
                "SELECT * FROM memory_mutations WHERE user_id = %s AND idempotency_key = %s",
                (user_id, idempotency_key),
            )
            row = cur.fetchone()
            return self._operation_from_row(row) if row else None

    def list_operations(
        self,
        *,
        status: Optional[str] = None,
        operation: Optional[str] = None,
        user_id: Optional[str] = None,
        memory_id: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[MutationRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        for column, value in (
            ("status", status),
            ("operation", operation),
            ("user_id", user_id),
            ("memory_id", memory_id),
        ):
            if value:
                params.append(value)
                clauses.append(f"{column} = %s")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([max(1, min(limit, 1000)), max(0, int(offset))])
        with self._pg_cursor() as cur:
            cur.execute(
                f"SELECT * FROM memory_mutations {where} "
                "ORDER BY updated_at DESC LIMIT %s OFFSET %s",
                tuple(params),
            )
            return [self._operation_from_row(row) for row in cur.fetchall()]

    def list_pending_operations(self, limit: int = 100) -> list[MutationRecord]:
        with self._pg_cursor() as cur:
            cur.execute(
                "SELECT * FROM memory_mutations WHERE status = 'pending' "
                "ORDER BY updated_at ASC LIMIT %s FOR UPDATE SKIP LOCKED",
                (max(1, min(limit, 1000)),),
            )
            return [self._operation_from_row(row) for row in cur.fetchall()]

    def add_tombstone(
        self,
        memory_id: str,
        user_id: str,
        reason: str = "deleted",
        *,
        operation_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> TombstoneRecord:
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                """
                INSERT INTO memory_tombstones (
                    memory_id, user_id, reason, operation_id, metadata, deleted_at
                ) VALUES (%s, %s, %s, %s, %s::jsonb, NOW())
                ON CONFLICT(memory_id) DO NOTHING
                """,
                (memory_id, user_id, reason, operation_id, json.dumps(metadata or {}, default=str)),
            )
            cur.execute("SELECT * FROM memory_tombstones WHERE memory_id = %s", (memory_id,))
            return self._tombstone_from_row(cur.fetchone())

    def is_tombstoned(self, memory_id: str) -> bool:
        with self._pg_cursor() as cur:
            cur.execute("SELECT 1 FROM memory_tombstones WHERE memory_id = %s", (memory_id,))
            return cur.fetchone() is not None

    def get_tombstone(self, memory_id: str) -> Optional[TombstoneRecord]:
        with self._pg_cursor() as cur:
            cur.execute("SELECT * FROM memory_tombstones WHERE memory_id = %s", (memory_id,))
            row = cur.fetchone()
            return self._tombstone_from_row(row) if row else None

    def list_tombstones(
        self,
        user_id: Optional[str] = None,
        limit: int = 1000,
        offset: int = 0,
    ) -> list[TombstoneRecord]:
        bounded_limit = max(1, min(limit, 10000))
        bounded_offset = max(0, int(offset))
        with self._pg_cursor() as cur:
            if user_id is None:
                cur.execute(
                    "SELECT * FROM memory_tombstones ORDER BY deleted_at DESC LIMIT %s OFFSET %s",
                    (bounded_limit, bounded_offset),
                )
            else:
                cur.execute(
                    "SELECT * FROM memory_tombstones WHERE user_id = %s "
                    "ORDER BY deleted_at DESC LIMIT %s OFFSET %s",
                    (user_id, bounded_limit, bounded_offset),
                )
            return [self._tombstone_from_row(row) for row in cur.fetchall()]

    def get_tombstone_ids(self, user_id: Optional[str] = None) -> set[str]:
        with self._pg_cursor() as cur:
            if user_id is None:
                cur.execute("SELECT memory_id FROM memory_tombstones")
            else:
                cur.execute(
                    "SELECT memory_id FROM memory_tombstones WHERE user_id = %s", (user_id,)
                )
            return {str(row["memory_id"]) for row in cur.fetchall()}

    def get_current_version(self, memory_id: str) -> int:
        with self._pg_cursor() as cur:
            cur.execute(
                "SELECT version FROM memory_entity_versions WHERE memory_id = %s", (memory_id,)
            )
            row = cur.fetchone()
            return int(row["version"]) if row else 0

    def get_entity_version(self, memory_id: str) -> Optional[EntityVersion]:
        with self._pg_cursor() as cur:
            cur.execute("SELECT * FROM memory_entity_versions WHERE memory_id = %s", (memory_id,))
            row = cur.fetchone()
            return self._version_from_row(row) if row else None

    def _apply_version_unlocked(
        self,
        cur: Any,
        *,
        now_iso: str,
        memory_id: str,
        user_id: str,
        deleted: bool = False,
        create: bool = False,
    ) -> int:
        cur.execute(
            "SELECT version FROM memory_entity_versions WHERE memory_id = %s FOR UPDATE",
            (memory_id,),
        )
        row = cur.fetchone()
        if row is None:
            cur.execute(
                """
                INSERT INTO memory_entity_versions
                    (memory_id, user_id, version, deleted, updated_at)
                VALUES (%s, %s, 1, %s, %s)
                """,
                (memory_id, user_id, deleted, now_iso),
            )
            return 1
        version = int(row["version"]) + 1
        cur.execute(
            """
            UPDATE memory_entity_versions
            SET version = %s, deleted = %s, updated_at = %s, user_id = %s
            WHERE memory_id = %s
            """,
            (version, deleted, now_iso, user_id, memory_id),
        )
        return version

    def set_created_version(self, memory_id: str, user_id: str) -> int:
        with self._pg_cursor(write=True) as cur:
            return self._apply_version_unlocked(
                cur, now_iso=_iso(_utcnow()), memory_id=memory_id, user_id=user_id, create=True
            )

    def bump_version(
        self,
        memory_id: str,
        user_id: str,
        *,
        expected_version: Optional[int] = None,
        deleted: bool = False,
    ) -> int:
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                "SELECT version FROM memory_entity_versions WHERE memory_id = %s FOR UPDATE",
                (memory_id,),
            )
            row = cur.fetchone()
            actual = int(row["version"]) if row else 0
            if expected_version is not None and expected_version != actual:
                raise VersionConflictError(memory_id, expected_version, actual)
            return self._apply_version_unlocked(
                cur,
                now_iso=_iso(_utcnow()),
                memory_id=memory_id,
                user_id=user_id,
                deleted=deleted,
            )

    def prune_terminal_operations(
        self, older_than_days: int = 30, *, now: Optional[datetime] = None
    ) -> int:
        if older_than_days <= 0:
            return 0
        cutoff = (now or _utcnow()) - timedelta(days=older_than_days)
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                "DELETE FROM memory_mutations WHERE status IN "
                "('completed', 'compensated', 'failed') AND updated_at < %s",
                (cutoff,),
            )
            return int(cur.rowcount or 0)

    def prune_tombstones(self, older_than_days: int, *, now: Optional[datetime] = None) -> int:
        if older_than_days <= 0:
            return 0
        cutoff = (now or _utcnow()) - timedelta(days=older_than_days)
        with self._pg_cursor(write=True) as cur:
            cur.execute("DELETE FROM memory_tombstones WHERE deleted_at < %s", (cutoff,))
            return int(cur.rowcount or 0)

    def stats(self) -> dict[str, Any]:
        with self._pg_cursor() as cur:
            cur.execute("SELECT status, COUNT(*) AS count FROM memory_mutations GROUP BY status")
            op_rows = cur.fetchall()
            cur.execute("SELECT COUNT(*) AS count FROM memory_tombstones")
            tombstones = cur.fetchone()
            cur.execute("SELECT COUNT(*) AS count FROM memory_entity_versions")
            versions = cur.fetchone()
            return {
                "backend": "postgres",
                "path": f"{getattr(self.config, 'postgres_host', 'localhost')}:{getattr(self.config, 'postgres_port', 5432)}/{getattr(self.config, 'postgres_db', 'hippocampai')}",
                "operations_by_status": {str(r["status"]): int(r["count"]) for r in op_rows},
                "pending_operations": sum(
                    int(r["count"]) for r in op_rows if r["status"] == "pending"
                ),
                "tombstones": int(tombstones["count"]) if tombstones else 0,
                "entity_versions": int(versions["count"]) if versions else 0,
            }


class PostgresLifecycleStateStore(_PostgresPoolMixin, LifecycleStateStore):
    """PostgreSQL-backed versioned JSON lifecycle state (feedback/TMS/retention)."""

    def __init__(self, config: Any) -> None:
        self.config = config
        self.db_path = f"postgresql://{getattr(config, 'postgres_host', 'localhost')}:{getattr(config, 'postgres_port', 5432)}/{getattr(config, 'postgres_db', 'hippocampai')}"
        self._init_pool(config)
        with self._pg_cursor() as cur:
            cur.execute("SELECT to_regclass('public.lifecycle_state') AS table_name")
            row = cur.fetchone()
            if not row or row["table_name"] is None:
                raise RuntimeError(
                    "PostgreSQL metadata table 'lifecycle_state' is missing; run "
                    "'hippocampai-metadata migrate' first"
                )

    def put(
        self,
        namespace: str,
        key: str,
        payload: dict[str, Any],
        *,
        user_id: Optional[str] = None,
    ) -> None:
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                """
                INSERT INTO lifecycle_state (namespace, key, user_id, payload, updated_at)
                VALUES (%s, %s, %s, %s::jsonb, NOW())
                ON CONFLICT(namespace, key) DO UPDATE SET
                    user_id = EXCLUDED.user_id,
                    payload = EXCLUDED.payload,
                    updated_at = EXCLUDED.updated_at
                """,
                (namespace, key, user_id, json.dumps(payload, default=str)),
            )

    def get(self, namespace: str, key: str) -> Optional[dict[str, Any]]:
        with self._pg_cursor() as cur:
            cur.execute(
                "SELECT payload FROM lifecycle_state WHERE namespace = %s AND key = %s",
                (namespace, key),
            )
            row = cur.fetchone()
            if not row:
                return None
            value = row["payload"]
            if isinstance(value, dict):
                return value
            try:
                return json.loads(value)
            except (TypeError, ValueError):
                return None

    def list(self, namespace: str, *, user_id: Optional[str] = None) -> dict[str, dict[str, Any]]:
        with self._pg_cursor() as cur:
            if user_id is None:
                cur.execute(
                    "SELECT key, payload FROM lifecycle_state WHERE namespace = %s", (namespace,)
                )
            else:
                cur.execute(
                    "SELECT key, payload FROM lifecycle_state "
                    "WHERE namespace = %s AND user_id = %s",
                    (namespace, user_id),
                )
            result: dict[str, dict[str, Any]] = {}
            for row in cur.fetchall():
                value = row["payload"]
                result[str(row["key"])] = value if isinstance(value, dict) else json.loads(value)
            return result

    def delete(self, namespace: str, key: str) -> bool:
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                "DELETE FROM lifecycle_state WHERE namespace = %s AND key = %s",
                (namespace, key),
            )
            return bool(cur.rowcount)

    def delete_user(self, namespace: str, user_id: str) -> int:
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                "DELETE FROM lifecycle_state WHERE namespace = %s AND user_id = %s",
                (namespace, user_id),
            )
            return int(cur.rowcount or 0)

    def stats(self) -> dict[str, int]:
        with self._pg_cursor() as cur:
            cur.execute(
                "SELECT namespace, COUNT(*) AS count FROM lifecycle_state GROUP BY namespace"
            )
            return {str(row["namespace"]): int(row["count"]) for row in cur.fetchall()}


def create_mutation_store(config: Any) -> MutationStore:
    """Return SQLite or PostgreSQL mutation store according to DB_TYPE."""
    if str(getattr(config, "db_type", "sqlite")).lower() == "postgres":
        return PostgresMutationStore(config)
    return MutationStore(config.sqlite_path)


def create_lifecycle_state_store(config: Any) -> LifecycleStateStore:
    """Return SQLite or PostgreSQL lifecycle store according to DB_TYPE."""
    if str(getattr(config, "db_type", "sqlite")).lower() == "postgres":
        return PostgresLifecycleStateStore(config)
    return LifecycleStateStore(config.sqlite_path)
