"""Durable SQLite mutation store for outbox operations, tombstones and versions.

This store does not claim cross-database atomicity with Qdrant. It records
durable intent before vector mutations and completion afterwards; a pending
operation is replayed by reconciliation handlers, and tombstones are enforced
before serving reads or accepting mutations so deleted memories cannot be
resurrected by a late retry or restore.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Optional

from hippocampai.consistency.errors import IdempotencyConflictError, VersionConflictError

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS memory_mutations (
    operation_id TEXT PRIMARY KEY,
    idempotency_key TEXT,
    user_id TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    operation TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    payload TEXT NOT NULL DEFAULT '{}',
    result TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT,
    UNIQUE(user_id, idempotency_key)
);
CREATE INDEX IF NOT EXISTS idx_memory_mutations_status
    ON memory_mutations(status, updated_at);
CREATE INDEX IF NOT EXISTS idx_memory_mutations_memory
    ON memory_mutations(memory_id);
CREATE TABLE IF NOT EXISTS memory_tombstones (
    memory_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    operation_id TEXT,
    metadata TEXT NOT NULL DEFAULT '{}',
    deleted_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_tombstones_user
    ON memory_tombstones(user_id);
CREATE TABLE IF NOT EXISTS memory_entity_versions (
    memory_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    deleted INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_entity_versions_user
    ON memory_entity_versions(user_id);
"""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _json(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def request_hash(payload: Any) -> str:
    """Deterministic SHA-256 hash used for idempotency conflict detection."""
    encoded = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class OperationStatus(str, Enum):
    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
    COMPENSATED = "compensated"


@dataclass
class MutationRecord:
    operation_id: str
    memory_id: str
    user_id: str
    operation: str
    status: str
    request_hash: str
    payload: dict[str, Any] = field(default_factory=dict)
    idempotency_key: Optional[str] = None
    result: Any = None
    attempts: int = 0
    last_error: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "idempotency_key": self.idempotency_key,
            "user_id": self.user_id,
            "memory_id": self.memory_id,
            "operation": self.operation,
            "request_hash": self.request_hash,
            "status": self.status,
            "payload": self.payload,
            "result": self.result,
            "attempts": self.attempts,
            "last_error": self.last_error,
            "created_at": _iso(self.created_at) if self.created_at else None,
            "updated_at": _iso(self.updated_at) if self.updated_at else None,
            "completed_at": _iso(self.completed_at) if self.completed_at else None,
        }


@dataclass
class TombstoneRecord:
    memory_id: str
    user_id: str
    reason: str
    operation_id: Optional[str]
    metadata: dict[str, Any]
    deleted_at: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "user_id": self.user_id,
            "reason": self.reason,
            "operation_id": self.operation_id,
            "metadata": self.metadata,
            "deleted_at": _iso(self.deleted_at),
        }


@dataclass
class EntityVersion:
    memory_id: str
    user_id: str
    version: int
    deleted: bool
    updated_at: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "user_id": self.user_id,
            "version": self.version,
            "deleted": self.deleted,
            "updated_at": _iso(self.updated_at),
        }


class MutationStore:
    """SQLite-backed durable mutation log, tombstone registry and versions."""

    def __init__(self, db_path: str = "data/hippocampai_auth.db") -> None:
        self.db_path = os.path.expanduser(str(db_path))
        if self.db_path == ":memory:":
            raise ValueError("MutationStore requires a file-backed SQLite path")
        self._ensure_schema()

    @contextmanager
    def _connect(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA foreign_keys=ON")
            if write:
                conn.execute("PRAGMA journal_mode=WAL")
            yield conn
            if write:
                conn.commit()
        except Exception:
            if write:
                conn.rollback()
            raise
        finally:
            conn.close()

    def _ensure_schema(self) -> None:
        parent = Path(self.db_path).parent
        if str(parent) not in ("", "."):
            parent.mkdir(parents=True, exist_ok=True)
        existed = Path(self.db_path).exists()
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
        if not existed:
            try:
                os.chmod(self.db_path, 0o600)
            except OSError:
                logger.debug("Could not restrict permissions on %s", self.db_path)

    @staticmethod
    def _row_to_operation(row: sqlite3.Row) -> MutationRecord:
        return MutationRecord(
            operation_id=row["operation_id"],
            idempotency_key=row["idempotency_key"],
            user_id=row["user_id"],
            memory_id=row["memory_id"],
            operation=row["operation"],
            request_hash=row["request_hash"],
            status=row["status"],
            payload=_json(row["payload"], {}),
            result=_json(row["result"], None),
            attempts=int(row["attempts"]),
            last_error=row["last_error"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            completed_at=datetime.fromisoformat(row["completed_at"])
            if row["completed_at"]
            else None,
        )

    @staticmethod
    def _row_to_tombstone(row: sqlite3.Row) -> TombstoneRecord:
        return TombstoneRecord(
            memory_id=row["memory_id"],
            user_id=row["user_id"],
            reason=row["reason"],
            operation_id=row["operation_id"],
            metadata=_json(row["metadata"], {}),
            deleted_at=datetime.fromisoformat(row["deleted_at"]),
        )

    @staticmethod
    def _row_to_version(row: sqlite3.Row) -> EntityVersion:
        return EntityVersion(
            memory_id=row["memory_id"],
            user_id=row["user_id"],
            version=int(row["version"]),
            deleted=bool(row["deleted"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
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
        """Durably record intent (and optionally a tombstone) before mutating Qdrant.

        Returns ``(record, created)``. Reusing an idempotency key with a
        different request payload raises ``IdempotencyConflictError``.
        """
        op_id = operation_id or str(uuid.uuid4())
        digest = request_digest or request_hash(payload)
        now = _utcnow()
        now_iso = _iso(now)
        payload_json = json.dumps(payload, default=str)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if idempotency_key is not None:
                existing = conn.execute(
                    "SELECT * FROM memory_mutations WHERE user_id = ? AND idempotency_key = ?",
                    (user_id, idempotency_key),
                ).fetchone()
                if existing is not None:
                    if existing["request_hash"] != digest:
                        raise IdempotencyConflictError(
                            "Idempotency key was reused with a different request payload"
                        )
                    conn.commit()
                    return self._row_to_operation(existing), False
            conn.execute(
                """
                INSERT INTO memory_mutations (
                    operation_id, idempotency_key, user_id, memory_id, operation,
                    request_hash, status, payload, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)
                """,
                (
                    op_id,
                    idempotency_key,
                    user_id,
                    memory_id,
                    operation,
                    digest,
                    payload_json,
                    now_iso,
                    now_iso,
                ),
            )
            if tombstone_reason is not None:
                conn.execute(
                    """
                    INSERT INTO memory_tombstones (
                        memory_id, user_id, reason, operation_id, metadata, deleted_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(memory_id) DO NOTHING
                    """,
                    (
                        memory_id,
                        user_id,
                        tombstone_reason,
                        op_id,
                        json.dumps(tombstone_metadata or {}, default=str),
                        now_iso,
                    ),
                )
            row = conn.execute(
                "SELECT * FROM memory_mutations WHERE operation_id = ?", (op_id,)
            ).fetchone()
            conn.commit()
            return self._row_to_operation(row), True

    def retry_operation(self, operation_id: str) -> Optional[MutationRecord]:
        """Mark a pending/failed operation as eligible for another attempt."""
        now_iso = _iso(_utcnow())
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE memory_mutations
                SET status = 'pending', updated_at = ?, completed_at = NULL
                WHERE operation_id = ? AND status IN ('pending', 'failed')
                """,
                (now_iso, operation_id),
            )
            row = conn.execute(
                "SELECT * FROM memory_mutations WHERE operation_id = ?", (operation_id,)
            ).fetchone()
            return self._row_to_operation(row) if row is not None else None

    def complete_operation(
        self,
        operation_id: str,
        result: Any = None,
        *,
        mark_version: Optional[dict[str, Any]] = None,
    ) -> Optional[MutationRecord]:
        """Mark an outbox operation complete, optionally advancing entity version."""
        now = _utcnow()
        now_iso = _iso(now)
        result_json = json.dumps(result, default=str) if result is not None else None
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.execute(
                """
                UPDATE memory_mutations
                SET status = 'completed', result = ?, last_error = NULL,
                    completed_at = ?, updated_at = ?
                WHERE operation_id = ?
                """,
                (result_json, now_iso, now_iso, operation_id),
            )
            if mark_version is not None:
                self._apply_version_unlocked(conn, now_iso=now_iso, **mark_version)
            conn.commit()
            row = conn.execute(
                "SELECT * FROM memory_mutations WHERE operation_id = ?", (operation_id,)
            ).fetchone()
            if cursor.rowcount == 0 or row is None:
                return None
            return self._row_to_operation(row)

    def fail_operation(
        self, operation_id: str, error: str, *, retryable: bool = True
    ) -> Optional[MutationRecord]:
        """Record a failed attempt; retryable failures remain pending for replay."""
        now_iso = _iso(_utcnow())
        status = "pending" if retryable else "failed"
        # Never expose arbitrary exception detail beyond a bounded message.
        message = (error or type(error).__name__)[:1000]
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE memory_mutations
                SET status = ?, attempts = attempts + 1, last_error = ?,
                    updated_at = ?, completed_at = NULL
                WHERE operation_id = ?
                """,
                (status, message, now_iso, operation_id),
            )
            row = conn.execute(
                "SELECT * FROM memory_mutations WHERE operation_id = ?", (operation_id,)
            ).fetchone()
            return self._row_to_operation(row) if row is not None else None

    def compensate_operation(
        self, operation_id: str, reason: str = "tombstoned_before_replay"
    ) -> Optional[MutationRecord]:
        """Mark a pending create/update as compensated instead of replaying it."""
        now_iso = _iso(_utcnow())
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE memory_mutations
                SET status = 'compensated', last_error = ?, updated_at = ?,
                    completed_at = ?
                WHERE operation_id = ? AND status IN ('pending', 'failed')
                """,
                (reason[:1000], now_iso, now_iso, operation_id),
            )
            row = conn.execute(
                "SELECT * FROM memory_mutations WHERE operation_id = ?", (operation_id,)
            ).fetchone()
            return self._row_to_operation(row) if row is not None else None

    def get_operation(self, operation_id: str) -> Optional[MutationRecord]:
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT * FROM memory_mutations WHERE operation_id = ?", (operation_id,)
            ).fetchone()
            return self._row_to_operation(row) if row is not None else None

    def get_operation_by_idempotency(
        self, user_id: str, idempotency_key: str
    ) -> Optional[MutationRecord]:
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT * FROM memory_mutations WHERE user_id = ? AND idempotency_key = ?",
                (user_id, idempotency_key),
            ).fetchone()
            return self._row_to_operation(row) if row is not None else None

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
        if status:
            clauses.append("status = ?")
            params.append(status)
        if operation:
            clauses.append("operation = ?")
            params.append(operation)
        if user_id:
            clauses.append("user_id = ?")
            params.append(user_id)
        if memory_id:
            clauses.append("memory_id = ?")
            params.append(memory_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(limit, 1000)))
        params.append(max(0, int(offset)))
        with self._connect(write=False) as conn:
            rows = conn.execute(
                f"SELECT * FROM memory_mutations {where} ORDER BY updated_at DESC LIMIT ? OFFSET ?",
                tuple(params),
            ).fetchall()
            return [self._row_to_operation(row) for row in rows]

    def list_pending_operations(self, limit: int = 100) -> list[MutationRecord]:
        with self._connect(write=False) as conn:
            rows = conn.execute(
                """
                SELECT * FROM memory_mutations
                WHERE status = 'pending'
                ORDER BY updated_at ASC LIMIT ?
                """,
                (max(1, min(limit, 1000)),),
            ).fetchall()
            return [self._row_to_operation(row) for row in rows]

    def add_tombstone(
        self,
        memory_id: str,
        user_id: str,
        reason: str = "deleted",
        *,
        operation_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> TombstoneRecord:
        now_iso = _iso(_utcnow())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memory_tombstones (
                    memory_id, user_id, reason, operation_id, metadata, deleted_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO NOTHING
                """,
                (
                    memory_id,
                    user_id,
                    reason,
                    operation_id,
                    json.dumps(metadata or {}, default=str),
                    now_iso,
                ),
            )
            row = conn.execute(
                "SELECT * FROM memory_tombstones WHERE memory_id = ?", (memory_id,)
            ).fetchone()
            return self._row_to_tombstone(row)

    def is_tombstoned(self, memory_id: str) -> bool:
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT 1 FROM memory_tombstones WHERE memory_id = ?", (memory_id,)
            ).fetchone()
            return row is not None

    def get_tombstone(self, memory_id: str) -> Optional[TombstoneRecord]:
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT * FROM memory_tombstones WHERE memory_id = ?", (memory_id,)
            ).fetchone()
            return self._row_to_tombstone(row) if row is not None else None

    def list_tombstones(
        self,
        user_id: Optional[str] = None,
        limit: int = 1000,
        offset: int = 0,
    ) -> list[TombstoneRecord]:
        bounded_limit = max(1, min(limit, 10000))
        bounded_offset = max(0, int(offset))
        with self._connect(write=False) as conn:
            if user_id is None:
                rows = conn.execute(
                    "SELECT * FROM memory_tombstones ORDER BY deleted_at DESC LIMIT ? OFFSET ?",
                    (bounded_limit, bounded_offset),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM memory_tombstones WHERE user_id = ? "
                    "ORDER BY deleted_at DESC LIMIT ? OFFSET ?",
                    (user_id, bounded_limit, bounded_offset),
                ).fetchall()
            return [self._row_to_tombstone(row) for row in rows]

    def get_tombstone_ids(self, user_id: Optional[str] = None) -> set[str]:
        with self._connect(write=False) as conn:
            if user_id is None:
                rows = conn.execute("SELECT memory_id FROM memory_tombstones").fetchall()
            else:
                rows = conn.execute(
                    "SELECT memory_id FROM memory_tombstones WHERE user_id = ?", (user_id,)
                ).fetchall()
            return {str(row["memory_id"]) for row in rows}

    def get_current_version(self, memory_id: str) -> int:
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT version FROM memory_entity_versions WHERE memory_id = ?", (memory_id,)
            ).fetchone()
            return int(row["version"]) if row is not None else 0

    def get_entity_version(self, memory_id: str) -> Optional[EntityVersion]:
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT * FROM memory_entity_versions WHERE memory_id = ?", (memory_id,)
            ).fetchone()
            return self._row_to_version(row) if row is not None else None

    def _apply_version_unlocked(
        self,
        conn: sqlite3.Connection,
        *,
        now_iso: str,
        memory_id: str,
        user_id: str,
        deleted: bool = False,
        create: bool = False,
    ) -> int:
        row = conn.execute(
            "SELECT version FROM memory_entity_versions WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        if create and row is None:
            version = 1
            conn.execute(
                """
                INSERT INTO memory_entity_versions
                    (memory_id, user_id, version, deleted, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (memory_id, user_id, version, 1 if deleted else 0, now_iso),
            )
            return version
        if row is None:
            version = 1
            conn.execute(
                """
                INSERT INTO memory_entity_versions
                    (memory_id, user_id, version, deleted, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (memory_id, user_id, version, 1 if deleted else 0, now_iso),
            )
            return version
        version = int(row["version"]) + 1
        conn.execute(
            """
            UPDATE memory_entity_versions
            SET version = ?, deleted = ?, updated_at = ?, user_id = ?
            WHERE memory_id = ?
            """,
            (version, 1 if deleted else 0, now_iso, user_id, memory_id),
        )
        return version

    def set_created_version(self, memory_id: str, user_id: str) -> int:
        now_iso = _iso(_utcnow())
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            version = self._apply_version_unlocked(
                conn, now_iso=now_iso, memory_id=memory_id, user_id=user_id, create=True
            )
            conn.commit()
            return version

    def bump_version(
        self,
        memory_id: str,
        user_id: str,
        *,
        expected_version: Optional[int] = None,
        deleted: bool = False,
    ) -> int:
        now_iso = _iso(_utcnow())
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT version FROM memory_entity_versions WHERE memory_id = ?", (memory_id,)
            ).fetchone()
            actual = int(row["version"]) if row is not None else 0
            if expected_version is not None and expected_version != actual:
                conn.rollback()
                raise VersionConflictError(memory_id, expected_version, actual)
            version = self._apply_version_unlocked(
                conn,
                now_iso=now_iso,
                memory_id=memory_id,
                user_id=user_id,
                deleted=deleted,
                create=False,
            )
            conn.commit()
            return version

    def check_version(self, memory_id: str, expected_version: Optional[int]) -> int:
        actual = self.get_current_version(memory_id)
        if expected_version is not None and expected_version != actual:
            raise VersionConflictError(memory_id, expected_version, actual)
        return actual

    def prune_terminal_operations(
        self, older_than_days: int = 30, *, now: Optional[datetime] = None
    ) -> int:
        """Delete completed/compensated/failed outbox rows older than the cutoff."""
        if older_than_days <= 0:
            return 0
        cutoff = (now or _utcnow()) - timedelta(days=older_than_days)
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM memory_mutations WHERE status IN "
                "('completed', 'compensated', 'failed') AND updated_at < ?",
                (_iso(cutoff),),
            )
            return int(cursor.rowcount or 0)

    def prune_tombstones(self, older_than_days: int, *, now: Optional[datetime] = None) -> int:
        """Optionally expire old tombstones (requires explicit positive retention)."""
        if older_than_days <= 0:
            return 0
        cutoff = (now or _utcnow()) - timedelta(days=older_than_days)
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM memory_tombstones WHERE deleted_at < ?",
                (_iso(cutoff),),
            )
            return int(cursor.rowcount or 0)

    def stats(self) -> dict[str, Any]:
        with self._connect(write=False) as conn:
            op_rows = conn.execute(
                "SELECT status, COUNT(*) AS count FROM memory_mutations GROUP BY status"
            ).fetchall()
            tombstones = conn.execute("SELECT COUNT(*) AS count FROM memory_tombstones").fetchone()
            versions = conn.execute(
                "SELECT COUNT(*) AS count FROM memory_entity_versions"
            ).fetchone()
            return {
                "backend": "sqlite",
                "path": self.db_path,
                "operations_by_status": {str(row["status"]): int(row["count"]) for row in op_rows},
                "pending_operations": sum(
                    int(row["count"]) for row in op_rows if row["status"] == "pending"
                ),
                "tombstones": int(tombstones["count"]) if tombstones else 0,
                "entity_versions": int(versions["count"]) if versions else 0,
            }
