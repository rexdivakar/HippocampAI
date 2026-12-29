"""Durable SQLite mutation store for outbox operations, tombstones and versions.

This store does not claim cross-database atomicity with Qdrant. It records
durable intent before vector mutations and completion afterwards; a pending
operation is replayed by reconciliation handlers, and tombstones are enforced
before serving reads or accepting mutations so deleted memories cannot be
resurrected by a late retry or restore.

Mutation rows also carry an atomically reserved entity generation
(``expected_version`` / ``reserved_version``), lease ownership and fencing
tokens. Complete is conditional on the reservation still being current, so an
older pending update can never overwrite or advance past a newer committed
update.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Optional

from hippocampai.consistency.errors import (
    IdempotencyConflictError,
    OperationLeaseError,
    StaleOperationError,
    VersionConflictError,
)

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
    expected_version INTEGER,
    reserved_version INTEGER,
    lease_owner TEXT,
    lease_expires_at TEXT,
    fencing_token INTEGER NOT NULL DEFAULT 0,
    batch_id TEXT,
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
    updated_at TEXT NOT NULL,
    committed_result TEXT
);
CREATE INDEX IF NOT EXISTS idx_memory_entity_versions_user
    ON memory_entity_versions(user_id);
CREATE TABLE IF NOT EXISTS memory_batches (
    batch_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'in_progress',
    total INTEGER NOT NULL DEFAULT 0,
    completed INTEGER NOT NULL DEFAULT 0,
    failed INTEGER NOT NULL DEFAULT 0,
    skipped INTEGER NOT NULL DEFAULT 0,
    results TEXT NOT NULL DEFAULT '[]',
    errors TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_memory_batches_user
    ON memory_batches(user_id);
CREATE TABLE IF NOT EXISTS memory_tenant_versions (
    user_id TEXT PRIMARY KEY,
    version INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memory_change_log (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    collection TEXT,
    operation TEXT,
    deleted INTEGER NOT NULL DEFAULT 0,
    version INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_change_log_user_version
    ON memory_change_log(user_id, version);
CREATE INDEX IF NOT EXISTS idx_memory_change_log_memory
    ON memory_change_log(memory_id);
"""

_SQLITE_ADDED_COLUMNS = {
    "memory_mutations": [
        ("expected_version", "INTEGER"),
        ("reserved_version", "INTEGER"),
        ("lease_owner", "TEXT"),
        ("lease_expires_at", "TEXT"),
        ("fencing_token", "INTEGER NOT NULL DEFAULT 0"),
        ("batch_id", "TEXT"),
    ],
    "memory_entity_versions": [("committed_result", "TEXT")],
}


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


def _row_value(row: Any, key: str, default: Any = None) -> Any:
    """Read an optional column from sqlite3.Row / psycopg2 RealDictRow."""
    try:
        if key in row.keys():
            return row[key]
    except (AttributeError, TypeError):
        pass
    try:
        return row[key]
    except (KeyError, IndexError, TypeError):
        return default


def _parse_dt(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def request_hash(payload: Any) -> str:
    """Deterministic SHA-256 hash used for idempotency conflict detection."""
    encoded = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class OperationStatus(str, Enum):
    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
    COMPENSATED = "compensated"
    STALE = "stale"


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
    expected_version: Optional[int] = None
    reserved_version: Optional[int] = None
    lease_owner: Optional[str] = None
    lease_expires_at: Optional[datetime] = None
    fencing_token: int = 0
    batch_id: Optional[str] = None
    tenant_version: Optional[int] = None
    change_seq: Optional[int] = None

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
            "expected_version": self.expected_version,
            "reserved_version": self.reserved_version,
            "lease_owner": self.lease_owner,
            "lease_expires_at": (_iso(self.lease_expires_at) if self.lease_expires_at else None),
            "fencing_token": self.fencing_token,
            "batch_id": self.batch_id,
            "tenant_version": self.tenant_version,
            "change_seq": self.change_seq,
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
    committed_result: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "user_id": self.user_id,
            "version": self.version,
            "deleted": self.deleted,
            "updated_at": _iso(self.updated_at),
            "committed_result": self.committed_result,
        }


class MutationStore:
    """SQLite-backed durable mutation log, tombstone registry and versions."""

    batch_mutations_supported = True

    def __init__(self, db_path: str = "data/hippocampai_auth.db") -> None:
        self.db_path = os.path.expanduser(str(db_path))
        if self.db_path == ":memory:":
            raise ValueError("MutationStore requires a file-backed SQLite path")
        self._read_state = threading.local()
        self._ensure_schema()

    @contextmanager
    def _connect(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        if not write:
            # Reuse a per-thread read connection so repeated query-time version
            # and tombstone lookups avoid sqlite3.connect overhead. Each SELECT
            # runs in autocommit mode and sees newly committed WAL state.
            conn = getattr(self._read_state, "connection", None)
            if conn is None:
                conn = sqlite3.connect(self.db_path, timeout=5.0)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA busy_timeout=5000")
                conn.execute("PRAGMA foreign_keys=ON")
                self._read_state.connection = conn
            yield conn
            return
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA foreign_keys=ON")
            if write:
                # WAL mode is persistent and configured once in _ensure_schema;
                # NORMAL sync keeps commits durable for process crashes without
                # an fsync per per-item batch mutation transaction.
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

    def _ensure_schema(self) -> None:
        parent = Path(self.db_path).parent
        if str(parent) not in ("", "."):
            parent.mkdir(parents=True, exist_ok=True)
        existed = Path(self.db_path).exists()
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA_SQL)
            for table, columns in _SQLITE_ADDED_COLUMNS.items():
                existing = {str(row["name"]) for row in conn.execute(f"PRAGMA table_info({table})")}
                for name, ddl in columns:
                    if name not in existing:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")
        if not existed:
            try:
                os.chmod(self.db_path, 0o600)
            except OSError:
                logger.debug("Could not restrict permissions on %s", self.db_path)

    @staticmethod
    def _row_to_operation(row: Any) -> MutationRecord:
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
            created_at=_parse_dt(row["created_at"]),
            updated_at=_parse_dt(row["updated_at"]),
            completed_at=_parse_dt(row["completed_at"]),
            expected_version=(
                int(_row_value(row, "expected_version"))
                if _row_value(row, "expected_version") is not None
                else None
            ),
            reserved_version=(
                int(_row_value(row, "reserved_version"))
                if _row_value(row, "reserved_version") is not None
                else None
            ),
            lease_owner=_row_value(row, "lease_owner"),
            lease_expires_at=_parse_dt(_row_value(row, "lease_expires_at")),
            fencing_token=int(_row_value(row, "fencing_token", 0) or 0),
            batch_id=_row_value(row, "batch_id"),
        )

    @staticmethod
    def _row_to_tombstone(row: Any) -> TombstoneRecord:
        return TombstoneRecord(
            memory_id=row["memory_id"],
            user_id=row["user_id"],
            reason=row["reason"],
            operation_id=row["operation_id"],
            metadata=_json(row["metadata"], {}),
            deleted_at=_parse_dt(row["deleted_at"]) or _utcnow(),
        )

    @staticmethod
    def _row_to_version(row: Any) -> EntityVersion:
        return EntityVersion(
            memory_id=row["memory_id"],
            user_id=row["user_id"],
            version=int(row["version"]),
            deleted=bool(row["deleted"]),
            updated_at=_parse_dt(row["updated_at"]) or _utcnow(),
            committed_result=_json(_row_value(row, "committed_result"), None),
        )

    @staticmethod
    def _row_to_batch(row: Any) -> dict[str, Any]:
        completed_raw = row["completed_at"]
        completed_at = _parse_dt(completed_raw) if completed_raw else None
        return {
            "batch_id": row["batch_id"],
            "user_id": row["user_id"],
            "status": row["status"],
            "total": int(row["total"]),
            "completed": int(row["completed"]),
            "failed": int(row["failed"]),
            "skipped": int(row["skipped"]),
            "results": _json(row["results"], []),
            "errors": _json(row["errors"], []),
            "created_at": _iso(_parse_dt(row["created_at"]) or _utcnow()),
            "updated_at": _iso(_parse_dt(row["updated_at"]) or _utcnow()),
            "completed_at": _iso(completed_at) if completed_at is not None else None,
        }

    def _check_lease_columns(self) -> None:
        return None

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
        expected_version: Optional[int] = None,
        claim_owner: Optional[str] = None,
        lease_seconds: Optional[float] = None,
        batch_id: Optional[str] = None,
    ) -> tuple[MutationRecord, bool]:
        """Atomically reserve an entity generation and record mutation intent.

        Only one active (pending, unexpired) reservation may exist per memory.
        Abandoned or unleased pending reservations are marked ``stale`` and
        superseded; active leases raise ``VersionConflictError``. Callers that
        intend to mutate immediately pass ``claim_owner`` to insert the row
        already leased (with fencing token 1) in the same transaction.
        """
        if lease_seconds is None:
            lease_seconds = 60.0
        lease_seconds = max(0.001, float(lease_seconds))
        op_id = operation_id or str(uuid.uuid4())
        digest = request_digest or request_hash(payload)
        now = _utcnow()
        now_iso = _iso(now)
        payload_json = json.dumps(payload, default=str)
        lease_expires = _iso(now + timedelta(seconds=lease_seconds)) if claim_owner else None
        conflict_actual: Optional[int] = None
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

            version_row = conn.execute(
                "SELECT version FROM memory_entity_versions WHERE memory_id = ?", (memory_id,)
            ).fetchone()
            current_version = int(version_row["version"]) if version_row is not None else 0
            if expected_version is not None and expected_version != current_version:
                raise VersionConflictError(memory_id, expected_version, current_version)

            pending_rows = conn.execute(
                "SELECT * FROM memory_mutations WHERE memory_id = ? AND status = 'pending'",
                (memory_id,),
            ).fetchall()
            for pending in pending_rows:
                lease_owner = _row_value(pending, "lease_owner")
                lease_exp = _parse_dt(_row_value(pending, "lease_expires_at"))
                reserved = _row_value(pending, "reserved_version")
                leased = bool(
                    lease_owner
                    and lease_exp is not None
                    and lease_exp.astimezone(timezone.utc) > now
                )
                if leased:
                    conflict_actual = int(reserved) if reserved is not None else current_version + 1
                    break
                conn.execute(
                    "UPDATE memory_mutations SET status = 'stale', last_error = ?, "
                    "updated_at = ?, completed_at = ?, lease_owner = NULL, "
                    "lease_expires_at = NULL WHERE operation_id = ? AND status = 'pending'",
                    (
                        "superseded_by_newer_reservation",
                        now_iso,
                        now_iso,
                        pending["operation_id"],
                    ),
                )
            if conflict_actual is not None:
                raise VersionConflictError(
                    memory_id,
                    expected_version if expected_version is not None else current_version,
                    conflict_actual,
                )

            reserved_version = current_version + 1
            fencing_token = 1 if claim_owner else 0
            conn.execute(
                """
                INSERT INTO memory_mutations (
                    operation_id, idempotency_key, user_id, memory_id, operation,
                    request_hash, status, payload, created_at, updated_at,
                    expected_version, reserved_version, lease_owner,
                    lease_expires_at, fencing_token, batch_id
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    expected_version if expected_version is not None else current_version,
                    reserved_version,
                    claim_owner,
                    lease_expires,
                    fencing_token,
                    batch_id,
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

    def begin_create_operations_batch(
        self, requests: list[dict[str, Any]]
    ) -> list[MutationRecord]:
        """Reserve many create operations in one bounded SQLite transaction.

        Each request mirrors ``begin_operation`` for create-only batch writes
        (no idempotency key): user_id, memory_id, payload, request_digest,
        claim_owner, lease_seconds and optional batch_id. All rows commit
        atomically or none do; callers fall back to per-item reservations when
        batch preconditions fail.
        """
        if not requests:
            return []
        now = _utcnow()
        now_iso = _iso(now)
        records: list[MutationRecord] = []
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for request in requests:
                user_id = str(request["user_id"])
                memory_id = str(request["memory_id"])
                payload = request["payload"]
                digest = str(request.get("request_digest") or request_hash(payload))
                claim_owner = request.get("claim_owner")
                lease_seconds = max(0.001, float(request.get("lease_seconds", 60.0)))
                lease_expires = (
                    _iso(now + timedelta(seconds=lease_seconds)) if claim_owner else None
                )
                pending_rows = conn.execute(
                    "SELECT operation_id, reserved_version, lease_owner, lease_expires_at "
                    "FROM memory_mutations WHERE memory_id = ? AND status = 'pending'",
                    (memory_id,),
                ).fetchall()
                for pending in pending_rows:
                    lease_exp = _parse_dt(pending["lease_expires_at"])
                    leased = bool(
                        pending["lease_owner"]
                        and lease_exp is not None
                        and lease_exp.astimezone(timezone.utc) > now
                    )
                    if leased:
                        raise VersionConflictError(
                            memory_id,
                            0,
                            int(pending["reserved_version"] or 1),
                        )
                    conn.execute(
                        "UPDATE memory_mutations SET status = 'stale', last_error = ?, "
                        "updated_at = ?, completed_at = ?, lease_owner = NULL, "
                        "lease_expires_at = NULL WHERE operation_id = ? AND status = 'pending'",
                        (
                            "superseded_by_newer_reservation",
                            now_iso,
                            now_iso,
                            pending["operation_id"],
                        ),
                    )
                version_row = conn.execute(
                    "SELECT version FROM memory_entity_versions WHERE memory_id = ?",
                    (memory_id,),
                ).fetchone()
                current_version = int(version_row["version"]) if version_row else 0
                reserved_version = current_version + 1
                op_id = str(uuid.uuid4())
                fencing_token = 1 if claim_owner else 0
                payload_json = json.dumps(payload, default=str)
                conn.execute(
                    """
                    INSERT INTO memory_mutations (
                        operation_id, idempotency_key, user_id, memory_id, operation,
                        request_hash, status, payload, created_at, updated_at,
                        expected_version, reserved_version, lease_owner,
                        lease_expires_at, fencing_token, batch_id
                    ) VALUES (?, NULL, ?, ?, 'create', ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        op_id,
                        user_id,
                        memory_id,
                        digest,
                        payload_json,
                        now_iso,
                        now_iso,
                        current_version,
                        reserved_version,
                        claim_owner,
                        lease_expires,
                        fencing_token,
                        request.get("batch_id"),
                    ),
                )
                records.append(
                    MutationRecord(
                        operation_id=op_id,
                        memory_id=memory_id,
                        user_id=user_id,
                        operation="create",
                        status="pending",
                        request_hash=digest,
                        payload=payload,
                        created_at=now,
                        updated_at=now,
                        expected_version=current_version,
                        reserved_version=reserved_version,
                        lease_owner=claim_owner,
                        lease_expires_at=(
                            now + timedelta(seconds=lease_seconds) if claim_owner else None
                        ),
                        fencing_token=fencing_token,
                        batch_id=request.get("batch_id"),
                    )
                )
            conn.commit()
        return records

    def _complete_create_operations_batch_fast(
        self,
        completions: list[dict[str, Any]],
        *,
        now: datetime,
        now_iso: str,
    ) -> Optional[list[MutationRecord]]:
        """Fast path for fresh create completions (reserved version 1, no prior row).

        Returns None to fall back to the generic per-item validator when any
        precondition does not hold (existing version, non-create operation,
        stale lease/token), preserving exact error semantics.
        """
        if not completions:
            return []
        operation_ids = [str(c["operation_id"]) for c in completions]
        memory_ids = [str(c["mark_version"]["memory_id"]) for c in completions]
        if len(set(operation_ids)) != len(operation_ids):
            return None
        now_dt = now
        result_jsons = [
            json.dumps(c.get("result"), default=str) if c.get("result") is not None else None
            for c in completions
        ]
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows: dict[str, MutationRecord] = {}
            for start in range(0, len(operation_ids), 400):
                chunk = operation_ids[start : start + 400]
                placeholders = ",".join("?" for _ in chunk)
                for row in conn.execute(
                    f"SELECT * FROM memory_mutations WHERE operation_id IN ({placeholders})",
                    tuple(chunk),
                ).fetchall():
                    rows[str(row["operation_id"])] = self._row_to_operation(row)
            if len(rows) != len(operation_ids):
                conn.rollback()
                return None
            for completion in completions:
                record = rows[str(completion["operation_id"])]
                if (
                    record.operation != "create"
                    or record.status != "pending"
                    or record.reserved_version != 1
                ):
                    conn.rollback()
                    return None
                fencing_token = completion.get("fencing_token")
                owner = completion.get("owner")
                if fencing_token is not None and record.fencing_token != int(fencing_token):
                    conn.rollback()
                    return None
                if (
                    owner is not None
                    and record.lease_owner is not None
                    and record.lease_owner != owner
                ):
                    conn.rollback()
                    return None
                if (
                    record.lease_expires_at is not None
                    and record.lease_expires_at.astimezone(timezone.utc) <= now_dt
                ):
                    conn.rollback()
                    return None
                mark = completion["mark_version"]
                if str(mark.get("memory_id")) != record.memory_id or str(
                    mark.get("user_id", record.user_id)
                ) != record.user_id:
                    conn.rollback()
                    return None
            # No prior entity version may exist for fresh create fast path.
            existing_versions: set[str] = set()
            for start in range(0, len(memory_ids), 400):
                chunk = memory_ids[start : start + 400]
                placeholders = ",".join("?" for _ in chunk)
                for row in conn.execute(
                    f"SELECT memory_id FROM memory_entity_versions WHERE memory_id IN ({placeholders})",
                    tuple(chunk),
                ).fetchall():
                    existing_versions.add(str(row["memory_id"]))
            if existing_versions:
                conn.rollback()
                return None
            conn.executemany(
                """
                INSERT INTO memory_entity_versions
                    (memory_id, user_id, version, deleted, updated_at, committed_result)
                VALUES (?, ?, 1, 0, ?, ?)
                """,
                [
                    (
                        str(c["mark_version"]["memory_id"]),
                        str(c["mark_version"].get("user_id", rows[str(c["operation_id"])].user_id)),
                        now_iso,
                        result_json,
                    )
                    for c, result_json in zip(completions, result_jsons, strict=True)
                ],
            )
            # Group contiguous tenant change events with one version bump per tenant.
            user_versions: dict[str, int] = {}
            event_rows: list[tuple[Any, ...]] = []
            event_meta: list[tuple[int, int]] = []
            for completion, result_json in zip(completions, result_jsons, strict=True):
                record = rows[str(completion["operation_id"])]
                mark = completion["mark_version"]
                user_id = str(mark.get("user_id", record.user_id))
                if user_id not in user_versions:
                    version_row = conn.execute(
                        "SELECT version FROM memory_tenant_versions WHERE user_id = ?",
                        (user_id,),
                    ).fetchone()
                    user_versions[user_id] = int(version_row["version"]) if version_row else 0
                user_versions[user_id] += 1
                tenant_version = user_versions[user_id]
                event_rows.append(
                    (
                        user_id,
                        str(mark.get("memory_id", record.memory_id)),
                        mark.get("collection"),
                        str(record.operation),
                        0,
                        tenant_version,
                        now_iso,
                    )
                )
                event_meta.append((tenant_version, 0))
            sequence_base = int(
                (conn.execute("SELECT COALESCE(MAX(seq), 0) AS m FROM memory_change_log").fetchone())[
                    "m"
                ]
                or 0
            )
            conn.executemany(
                """
                INSERT INTO memory_change_log
                    (user_id, memory_id, collection, operation, deleted, version, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                event_rows,
            )
            conn.executemany(
                """
                UPDATE memory_mutations
                SET status = 'completed', result = ?, last_error = NULL,
                    completed_at = ?, updated_at = ?,
                    lease_owner = NULL, lease_expires_at = NULL
                WHERE operation_id = ? AND status = 'pending'
                """,
                [
                    (
                        result_json,
                        now_iso,
                        now_iso,
                        str(completion["operation_id"]),
                    )
                    for completion, result_json in zip(completions, result_jsons, strict=True)
                ],
            )
            conn.executemany(
                """
                INSERT INTO memory_tenant_versions (user_id, version, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    version = excluded.version,
                    updated_at = excluded.updated_at
                """,
                [(user_id, version, now_iso) for user_id, version in user_versions.items()],
            )
            conn.commit()
        completed: list[MutationRecord] = []
        event_index = 0
        for completion, result_json in zip(completions, result_jsons, strict=True):
            record = rows[str(completion["operation_id"])]
            if record.status == "completed":
                completed.append(record)
                event_index += 1
                continue
            record.status = "completed"
            record.result = completion.get("result")
            record.completed_at = now_dt
            record.updated_at = now_dt
            record.tenant_version = event_meta[event_index][0]
            event_index += 1
            record.change_seq = sequence_base + event_index
            record.lease_owner = None
            record.lease_expires_at = None
            completed.append(record)
        return completed

    def complete_operations_batch(
        self, completions: list[dict[str, Any]]
    ) -> list[MutationRecord]:
        """Complete many leased create/update operations in one transaction.

        Validation runs first for every completion (pending status, lease owner,
        fencing token, unexpired lease and reserved version); any mismatch rolls
        the entire batch back and raises so callers can replay per-item error
        semantics. Successful items commit entity versions and contiguous tenant
        change events atomically in one commit.
        """
        if not completions:
            return []
        now = _utcnow()
        now_iso = _iso(now)
        fast_create = all(
            isinstance(completion.get("mark_version"), dict)
            and bool(completion["mark_version"].get("create"))
            and not bool(completion["mark_version"].get("deleted"))
            for completion in completions
        )
        if fast_create:
            fast_result = self._complete_create_operations_batch_fast(
                completions, now=now, now_iso=now_iso
            )
            if fast_result is not None:
                return fast_result
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            results: list[Optional[MutationRecord]] = [None] * len(completions)
            validated: list[tuple[int, dict[str, Any], MutationRecord, str]] = []
            for index, completion in enumerate(completions):
                operation_id = str(completion["operation_id"])
                result = completion.get("result")
                result_json = json.dumps(result, default=str) if result is not None else None
                mark_version = completion.get("mark_version")
                fencing_token = completion.get("fencing_token")
                owner = completion.get("owner")
                row = conn.execute(
                    "SELECT * FROM memory_mutations WHERE operation_id = ?", (operation_id,)
                ).fetchone()
                if row is None:
                    raise StaleOperationError(operation_id, "operation_not_found")
                record = self._row_to_operation(row)
                if record.status == "completed":
                    # Idempotent repeat matching complete_operation semantics.
                    results[index] = record
                    continue
                if record.status != "pending":
                    raise StaleOperationError(operation_id, f"operation_status_{record.status}")
                if fencing_token is not None and record.fencing_token != int(fencing_token):
                    raise StaleOperationError(operation_id, "fencing_token_mismatch")
                if (
                    record.lease_expires_at is not None
                    and record.lease_expires_at.astimezone(timezone.utc) <= now
                ):
                    raise StaleOperationError(operation_id, "lease_expired")
                if (
                    owner is not None
                    and record.lease_owner is not None
                    and record.lease_owner != owner
                ):
                    raise OperationLeaseError(operation_id, record.lease_owner)
                if mark_version is not None and record.reserved_version is not None:
                    version_row = conn.execute(
                        "SELECT version FROM memory_entity_versions WHERE memory_id = ?",
                        (record.memory_id,),
                    ).fetchone()
                    current_version = int(version_row["version"]) if version_row else 0
                    if current_version >= int(record.reserved_version):
                        raise StaleOperationError(operation_id, "newer_version_committed")
                    if current_version != int(record.reserved_version) - 1:
                        raise StaleOperationError(operation_id, "reserved_version_gap")
                validated.append((index, completion, record, result_json or ""))
            for index, completion, record, result_json in validated:
                mark_version = completion.get("mark_version")
                result_value = json.loads(result_json) if result_json else None
                if mark_version is not None:
                    if record.reserved_version is not None:
                        self._set_version_unlocked(
                            conn,
                            now_iso=now_iso,
                            memory_id=record.memory_id,
                            user_id=str(mark_version.get("user_id", record.user_id)),
                            version=int(record.reserved_version),
                            deleted=bool(mark_version.get("deleted", False)),
                            committed_result=result_json or None,
                        )
                    else:
                        self._apply_version_unlocked(
                            conn,
                            now_iso=now_iso,
                            memory_id=str(mark_version.get("memory_id", record.memory_id)),
                            user_id=str(mark_version.get("user_id", record.user_id)),
                            deleted=bool(mark_version.get("deleted", False)),
                            create=bool(mark_version.get("create", False)),
                            committed_result=result_json or None,
                        )
                    user_for_event = str(mark_version.get("user_id", record.user_id))
                    tenant_version, change_seq = self._record_tenant_change_unlocked(
                        conn,
                        now_iso=now_iso,
                        user_id=user_for_event,
                        memory_id=str(mark_version.get("memory_id", record.memory_id)),
                        collection=mark_version.get("collection"),
                        operation=str(record.operation),
                        deleted=bool(mark_version.get("deleted", False)),
                    )
                    cursor = conn.execute(
                        """
                        UPDATE memory_mutations
                        SET status = 'completed', result = ?, last_error = NULL,
                            completed_at = ?, updated_at = ?,
                            lease_owner = NULL, lease_expires_at = NULL
                        WHERE operation_id = ? AND status = 'pending'
                        """,
                        (result_json or None, now_iso, now_iso, record.operation_id),
                    )
                    if cursor.rowcount != 1:
                        raise StaleOperationError(
                            record.operation_id, "concurrent_completion"
                        )
                    record.status = "completed"
                    record.result = result_value
                    record.completed_at = now
                    record.updated_at = now
                    record.tenant_version = tenant_version
                    record.change_seq = change_seq
                else:
                    cursor = conn.execute(
                        """
                        UPDATE memory_mutations
                        SET status = 'completed', result = ?, last_error = NULL,
                            completed_at = ?, updated_at = ?,
                            lease_owner = NULL, lease_expires_at = NULL
                        WHERE operation_id = ? AND status = 'pending'
                        """,
                        (result_json or None, now_iso, now_iso, record.operation_id),
                    )
                    if cursor.rowcount != 1:
                        raise StaleOperationError(
                            record.operation_id, "concurrent_completion"
                        )
                    record.status = "completed"
                    record.result = result_value
                    record.completed_at = now
                    record.updated_at = now
                results[index] = record
            conn.commit()
        return [record for record in results if record is not None]

    def claim_operation(
        self,
        operation_id: str,
        owner: str,
        lease_seconds: float = 60.0,
    ) -> Optional[MutationRecord]:
        """Lease a pending operation with a monotonically increasing fencing token."""
        now = _utcnow()
        now_iso = _iso(now)
        lease_seconds = max(0.001, float(lease_seconds))
        stale_reason: Optional[str] = None
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM memory_mutations WHERE operation_id = ?", (operation_id,)
            ).fetchone()
            if row is None:
                conn.commit()
                return None
            record = self._row_to_operation(row)
            if record.status != "pending":
                stale_reason = f"operation_status_{record.status}"
                row = record
            if stale_reason is None and record.reserved_version is not None:
                version_row = conn.execute(
                    "SELECT version FROM memory_entity_versions WHERE memory_id = ?",
                    (record.memory_id,),
                ).fetchone()
                current_version = int(version_row["version"]) if version_row else 0
                if current_version >= record.reserved_version:
                    conn.execute(
                        "UPDATE memory_mutations SET status = 'stale', last_error = ?, "
                        "updated_at = ?, completed_at = ?, lease_owner = NULL, "
                        "lease_expires_at = NULL WHERE operation_id = ? AND status = 'pending'",
                        (
                            "newer_version_committed",
                            now_iso,
                            now_iso,
                            operation_id,
                        ),
                    )
                    conn.commit()
                    stale_reason = "newer_version_committed"
            if stale_reason is None:
                if (
                    record.lease_owner is not None
                    and record.lease_owner != owner
                    and record.lease_expires_at is not None
                    and record.lease_expires_at.astimezone(timezone.utc) > now
                ):
                    conn.rollback()
                    raise OperationLeaseError(operation_id, record.lease_owner)
                new_token = record.fencing_token + 1
                new_expiry = _iso(now + timedelta(seconds=lease_seconds))
                conn.execute(
                    "UPDATE memory_mutations SET lease_owner = ?, lease_expires_at = ?, "
                    "fencing_token = ?, updated_at = ? WHERE operation_id = ? AND status = 'pending'",
                    (owner, new_expiry, new_token, now_iso, operation_id),
                )
                row = conn.execute(
                    "SELECT * FROM memory_mutations WHERE operation_id = ?", (operation_id,)
                ).fetchone()
                conn.commit()
                return self._row_to_operation(row)
        if stale_reason is not None:
            raise StaleOperationError(operation_id, stale_reason)
        return None

    def renew_lease(
        self,
        operation_id: str,
        owner: str,
        fencing_token: int,
        lease_seconds: float = 60.0,
    ) -> Optional[MutationRecord]:
        """Extend an unexpired lease only for the current owner and fencing token."""
        now = _utcnow()
        now_iso = _iso(now)
        new_expiry = _iso(now + timedelta(seconds=max(0.001, float(lease_seconds))))
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM memory_mutations WHERE operation_id = ?", (operation_id,)
            ).fetchone()
            if row is None:
                conn.commit()
                return None
            record = self._row_to_operation(row)
            if (
                record.status != "pending"
                or record.lease_owner != owner
                or record.fencing_token != fencing_token
            ):
                conn.rollback()
                raise StaleOperationError(operation_id, "lease_owner_or_fencing_token_mismatch")
            conn.execute(
                "UPDATE memory_mutations SET lease_expires_at = ?, updated_at = ? "
                "WHERE operation_id = ?",
                (new_expiry, now_iso, operation_id),
            )
            row = conn.execute(
                "SELECT * FROM memory_mutations WHERE operation_id = ?", (operation_id,)
            ).fetchone()
            conn.commit()
            return self._row_to_operation(row)

    def retry_operation(self, operation_id: str) -> Optional[MutationRecord]:
        """Mark a pending/failed operation as eligible for another attempt."""
        now_iso = _iso(_utcnow())
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE memory_mutations
                SET status = 'pending', updated_at = ?, completed_at = NULL,
                    lease_owner = NULL, lease_expires_at = NULL
                WHERE operation_id = ? AND status IN ('pending', 'failed')
                """,
                (now_iso, operation_id),
            )
            row = conn.execute(
                "SELECT * FROM memory_mutations WHERE operation_id = ?", (operation_id,)
            ).fetchone()
            return self._row_to_operation(row) if row is not None else None

    @staticmethod
    def _record_tenant_change_unlocked(
        conn: sqlite3.Connection,
        *,
        now_iso: str,
        user_id: str,
        memory_id: str,
        collection: Optional[str],
        operation: str,
        deleted: bool,
    ) -> tuple[int, int]:
        """Advance the per-tenant monotonic version and append a change event."""
        conn.execute(
            """
            INSERT INTO memory_tenant_versions (user_id, version, updated_at)
            VALUES (?, 1, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                version = memory_tenant_versions.version + 1,
                updated_at = excluded.updated_at
            """,
            (user_id, now_iso),
        )
        version_row = conn.execute(
            "SELECT version FROM memory_tenant_versions WHERE user_id = ?", (user_id,)
        ).fetchone()
        tenant_version = int(version_row["version"])
        cursor = conn.execute(
            """
            INSERT INTO memory_change_log
                (user_id, memory_id, collection, operation, deleted, version, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                memory_id,
                collection,
                operation,
                1 if deleted else 0,
                tenant_version,
                now_iso,
            ),
        )
        return tenant_version, int(cursor.lastrowid or 0)

    def get_change_events_since(
        self, user_id: str, after_version: int = 0, limit: int = 1000
    ) -> list[dict[str, Any]]:
        """Return committed change events after *after_version* (bounded, ordered)."""
        with self._connect(write=False) as conn:
            rows = conn.execute(
                """
                SELECT seq, memory_id, collection, operation, deleted, version, created_at
                FROM memory_change_log
                WHERE user_id = ? AND version > ?
                ORDER BY version ASC, seq ASC
                LIMIT ?
                """,
                (user_id, int(after_version), max(1, min(int(limit), 5000))),
            ).fetchall()
            return [
                {
                    "seq": int(row["seq"]),
                    "memory_id": str(row["memory_id"]),
                    "collection": row["collection"],
                    "operation": row["operation"],
                    "deleted": bool(row["deleted"]),
                    "version": int(row["version"]),
                    "created_at": row["created_at"],
                }
                for row in rows
            ]

    def get_max_change_version(self, user_id: str) -> int:
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT version FROM memory_tenant_versions WHERE user_id = ?", (user_id,)
            ).fetchone()
            return int(row["version"]) if row is not None else 0

    def complete_operation(
        self,
        operation_id: str,
        result: Any = None,
        *,
        mark_version: Optional[dict[str, Any]] = None,
        fencing_token: Optional[int] = None,
        owner: Optional[str] = None,
    ) -> Optional[MutationRecord]:
        """Complete an operation exactly once and commit its reserved generation.

        Repeating completion for the same operation returns the stored completed
        record without advancing the entity version again. Fencing/lease loss or
        a newer committed generation rejects stale completion.
        """
        now = _utcnow()
        now_iso = _iso(now)
        result_json = json.dumps(result, default=str) if result is not None else None
        stale_reason: Optional[str] = None
        lease_reason: Optional[str] = None
        lease_owner_conflict: Optional[str] = None
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM memory_mutations WHERE operation_id = ?", (operation_id,)
            ).fetchone()
            if row is None:
                conn.commit()
                return None
            record = self._row_to_operation(row)
            if record.status == "completed":
                conn.commit()
                return record
            if record.status != "pending":
                stale_reason = f"operation_status_{record.status}"
            if stale_reason is None and fencing_token is not None:
                if record.fencing_token != int(fencing_token):
                    stale_reason = "fencing_token_mismatch"
                elif (
                    record.lease_expires_at is not None
                    and record.lease_expires_at.astimezone(timezone.utc) <= now
                ):
                    lease_reason = "lease_expired"
            if (
                stale_reason is None
                and lease_reason is None
                and owner is not None
                and record.lease_owner is not None
                and record.lease_owner != owner
            ):
                lease_owner_conflict = record.lease_owner
            current_version: Optional[int] = None
            if stale_reason is None and lease_reason is None and mark_version is not None:
                version_row = conn.execute(
                    "SELECT version FROM memory_entity_versions WHERE memory_id = ?",
                    (record.memory_id,),
                ).fetchone()
                current_version = int(version_row["version"]) if version_row else 0
                if record.reserved_version is not None and current_version >= int(
                    record.reserved_version
                ):
                    conn.execute(
                        "UPDATE memory_mutations SET status = 'stale', last_error = ?, "
                        "updated_at = ?, completed_at = ?, lease_owner = NULL, "
                        "lease_expires_at = NULL WHERE operation_id = ? AND status = 'pending'",
                        (
                            "newer_version_committed",
                            now_iso,
                            now_iso,
                            operation_id,
                        ),
                    )
                    stale_reason = "newer_version_committed"
            if (
                stale_reason is not None
                or lease_reason is not None
                or lease_owner_conflict is not None
            ):
                # Commit stale status update if we made one; otherwise rollback/no-op.
                if stale_reason == "newer_version_committed":
                    conn.commit()
                else:
                    conn.rollback()
            else:
                if mark_version is not None:
                    if (
                        record.reserved_version is not None
                        and current_version is not None
                        and current_version != int(record.reserved_version) - 1
                    ):
                        stale_reason = "reserved_version_gap"
                        conn.execute(
                            "UPDATE memory_mutations SET status = 'stale', last_error = ?, "
                            "updated_at = ?, completed_at = ?, lease_owner = NULL, "
                            "lease_expires_at = NULL WHERE operation_id = ? AND status = 'pending'",
                            (stale_reason, now_iso, now_iso, operation_id),
                        )
                        conn.commit()
                    elif record.reserved_version is not None:
                        self._set_version_unlocked(
                            conn,
                            now_iso=now_iso,
                            memory_id=record.memory_id,
                            user_id=mark_version.get("user_id", record.user_id),
                            version=int(record.reserved_version),
                            deleted=bool(mark_version.get("deleted", False)),
                            committed_result=result_json,
                        )
                    else:
                        self._apply_version_unlocked(
                            conn,
                            now_iso=now_iso,
                            memory_id=mark_version["memory_id"],
                            user_id=mark_version["user_id"],
                            deleted=bool(mark_version.get("deleted", False)),
                            create=bool(mark_version.get("create", False)),
                            committed_result=result_json,
                        )
                if stale_reason is None:
                    tenant_version: Optional[int] = None
                    change_seq: Optional[int] = None
                    if mark_version is not None:
                        user_for_event = str(
                            mark_version.get("user_id", record.user_id)
                        )
                        tenant_version, change_seq = self._record_tenant_change_unlocked(
                            conn,
                            now_iso=now_iso,
                            user_id=user_for_event,
                            memory_id=str(mark_version.get("memory_id", record.memory_id)),
                            collection=mark_version.get("collection"),
                            operation=str(record.operation),
                            deleted=bool(mark_version.get("deleted", False)),
                        )
                    conn.execute(
                        """
                        UPDATE memory_mutations
                        SET status = 'completed', result = ?, last_error = NULL,
                            completed_at = ?, updated_at = ?,
                            lease_owner = NULL, lease_expires_at = NULL
                        WHERE operation_id = ? AND status = 'pending'
                        """,
                        (result_json, now_iso, now_iso, operation_id),
                    )
                    row = conn.execute(
                        "SELECT * FROM memory_mutations WHERE operation_id = ?", (operation_id,)
                    ).fetchone()
                    completed_record = self._row_to_operation(row)
                    completed_record.tenant_version = tenant_version
                    completed_record.change_seq = change_seq
                    conn.commit()
                    return completed_record
        if lease_owner_conflict is not None:
            raise OperationLeaseError(operation_id, lease_owner_conflict)
        if lease_reason is not None:
            raise StaleOperationError(operation_id, lease_reason)
        if stale_reason is not None:
            raise StaleOperationError(operation_id, stale_reason)
        return None

    def fail_operation(
        self,
        operation_id: str,
        error: str,
        *,
        retryable: bool = True,
        fencing_token: Optional[int] = None,
        owner: Optional[str] = None,
    ) -> Optional[MutationRecord]:
        """Record a failed attempt; retryable failures remain pending for replay."""
        now_iso = _iso(_utcnow())
        status = "pending" if retryable else "failed"
        message = (error or "error")[:1000]
        if isinstance(error, type):  # defensive: accept exception class
            message = error.__name__[:1000]
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM memory_mutations WHERE operation_id = ?", (operation_id,)
            ).fetchone()
            if row is None:
                conn.commit()
                return None
            record = self._row_to_operation(row)
            if record.status in {"completed", "compensated", "stale"}:
                conn.commit()
                return record
            if fencing_token is not None and record.fencing_token != int(fencing_token):
                raise StaleOperationError(operation_id, "fencing_token_mismatch")
            if owner is not None and record.lease_owner is not None and record.lease_owner != owner:
                raise StaleOperationError(operation_id, "lease_owner_mismatch")
            conn.execute(
                """
                UPDATE memory_mutations
                SET status = ?, attempts = attempts + 1, last_error = ?,
                    updated_at = ?, completed_at = NULL,
                    lease_owner = NULL, lease_expires_at = NULL
                WHERE operation_id = ? AND status IN ('pending', 'failed')
                """,
                (status, message, now_iso, operation_id),
            )
            row = conn.execute(
                "SELECT * FROM memory_mutations WHERE operation_id = ?", (operation_id,)
            ).fetchone()
            conn.commit()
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
                    completed_at = ?, lease_owner = NULL, lease_expires_at = NULL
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

    def list_pending_operations(
        self, limit: int = 100, *, only_claimable: bool = False
    ) -> list[MutationRecord]:
        with self._connect(write=False) as conn:
            rows = conn.execute(
                """
                SELECT * FROM memory_mutations
                WHERE status = 'pending'
                ORDER BY updated_at ASC LIMIT ?
                """,
                (max(1, min(limit, 1000)),),
            ).fetchall()
            now = _utcnow()
            result = [self._row_to_operation(row) for row in rows]
            if only_claimable:
                result = [
                    record
                    for record in result
                    if not (
                        record.lease_owner
                        and record.lease_expires_at
                        and record.lease_expires_at.astimezone(timezone.utc) > now
                    )
                ]
            return result

    def add_tombstone(
        self,
        memory_id: str,
        user_id: str,
        reason: str = "deleted",
        *,
        operation_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        deleted_at: Optional[datetime] = None,
    ) -> TombstoneRecord:
        now_iso = _iso(deleted_at) if deleted_at is not None else _iso(_utcnow())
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

    def set_tombstone_metadata(
        self, memory_id: str, metadata: dict[str, Any]
    ) -> Optional[TombstoneRecord]:
        """Replace tombstone metadata with content-free operational metadata."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE memory_tombstones SET metadata = ? WHERE memory_id = ?",
                (json.dumps(metadata, default=str), memory_id),
            )
            row = conn.execute(
                "SELECT * FROM memory_tombstones WHERE memory_id = ?", (memory_id,)
            ).fetchone()
            return self._row_to_tombstone(row) if row is not None else None

    def scrub_memory(
        self,
        memory_id: str,
        user_id: Optional[str] = None,
        *,
        exclude_operation_id: Optional[str] = None,
    ) -> dict[str, int]:
        """Scrub serialized memory content from outbox payloads/results, batches and tombstones.

        Content-free audit fields (operation identity/status/timestamps/tombstone
        identity and reason) are retained; committed result snapshots are removed.
        An in-flight operation can be excluded from terminal compensation while
        still having its content-bearing snapshot redacted.
        """
        now_iso = _iso(_utcnow())
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                "SELECT operation_id, operation, status, payload FROM memory_mutations "
                "WHERE memory_id = ?",
                (memory_id,),
            ).fetchall()
            operations = 0
            for row in rows:
                old_payload = _json(row["payload"], {})
                redacted: dict[str, Any] = {"redacted": True, "reason": "hard_forgotten"}
                if row["operation"] == "delete" and isinstance(old_payload, dict):
                    for key in ("collection", "reason", "mode"):
                        if key in old_payload:
                            redacted[key] = old_payload[key]
                redacted_json = json.dumps(redacted, default=str, sort_keys=True)
                if row["operation_id"] == exclude_operation_id and row["status"] == "pending":
                    conn.execute(
                        "UPDATE memory_mutations SET payload = ?, result = NULL, updated_at = ? "
                        "WHERE operation_id = ?",
                        (redacted_json, now_iso, row["operation_id"]),
                    )
                else:
                    conn.execute(
                        "UPDATE memory_mutations SET payload = ?, result = NULL, "
                        "status = CASE WHEN status = 'pending' THEN 'compensated' ELSE status END, "
                        "last_error = CASE WHEN status IN ('pending', 'failed') THEN 'content_scrubbed' "
                        "ELSE last_error END, "
                        "completed_at = CASE WHEN status = 'pending' THEN ? ELSE completed_at END, "
                        "lease_owner = NULL, lease_expires_at = NULL, updated_at = ? "
                        "WHERE operation_id = ?",
                        (redacted_json, now_iso, now_iso, row["operation_id"]),
                    )
                operations += 1
            cur = conn.execute(
                "UPDATE memory_entity_versions SET committed_result = NULL WHERE memory_id = ?",
                (memory_id,),
            )
            committed = int(cur.rowcount or 0)
            tomb = conn.execute(
                "UPDATE memory_tombstones SET metadata = ? WHERE memory_id = ?",
                (json.dumps({"content_scrubbed": True}, sort_keys=True), memory_id),
            )
            tombstones = int(tomb.rowcount or 0)
            batches_scrubbed = 0
            batch_rows = conn.execute(
                "SELECT batch_id, results, errors FROM memory_batches"
            ).fetchall()
            for row in batch_rows:
                results = _json(row["results"], [])
                errors = _json(row["errors"], [])
                changed = False
                new_results = []
                for entry in results:
                    if isinstance(entry, dict) and str(entry.get("memory_id")) == str(memory_id):
                        changed = True
                        new_results.append(
                            {
                                "memory_id": memory_id,
                                "status": entry.get("status", "redacted"),
                                "content_scrubbed": True,
                            }
                        )
                    else:
                        new_results.append(entry)
                new_errors = []
                for entry in errors:
                    if isinstance(entry, dict) and str(entry.get("memory_id")) == str(memory_id):
                        changed = True
                        new_errors.append(
                            {
                                "memory_id": memory_id,
                                "error_type": entry.get("error_type", "redacted"),
                                "error": "content_scrubbed",
                            }
                        )
                    else:
                        new_errors.append(entry)
                if changed:
                    conn.execute(
                        "UPDATE memory_batches SET results = ?, errors = ?, updated_at = ? "
                        "WHERE batch_id = ?",
                        (
                            json.dumps(new_results, default=str),
                            json.dumps(new_errors, default=str),
                            now_iso,
                            row["batch_id"],
                        ),
                    )
                    batches_scrubbed += 1
            conn.commit()
        return {
            "operations": operations,
            "committed_results": committed,
            "tombstones": tombstones,
            "batches": batches_scrubbed,
        }

    def find_content_references(
        self,
        needle: str,
        *,
        memory_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> dict[str, int]:
        """Count rows in durable mutation/batch/tombstone tables still containing *needle*."""
        escaped = str(needle).replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{escaped}%"
        result = {
            "operations": 0,
            "batches": 0,
            "tombstones": 0,
            "committed_results": 0,
        }
        with self._connect(write=False) as conn:
            clauses = ["(payload LIKE ? ESCAPE '\\' OR result LIKE ? ESCAPE '\\')"]
            params: list[Any] = [pattern, pattern]
            if memory_id is not None:
                clauses.append("memory_id = ?")
                params.append(memory_id)
            if user_id is not None:
                clauses.append("user_id = ?")
                params.append(user_id)
            result["operations"] = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM memory_mutations WHERE {' AND '.join(clauses)}",
                    tuple(params),
                ).fetchone()[0]
            )
            batch_clauses = ["(results LIKE ? ESCAPE '\\' OR errors LIKE ? ESCAPE '\\')"]
            batch_params: list[Any] = [pattern, pattern]
            if user_id is not None:
                batch_clauses.append("user_id = ?")
                batch_params.append(user_id)
            batch_rows = conn.execute(
                "SELECT batch_id, user_id, results, errors FROM memory_batches WHERE "
                + " AND ".join(batch_clauses),
                tuple(batch_params),
            ).fetchall()
            batch_hits = 0
            for row in batch_rows:
                entries = list(_json(row["results"], []) or []) + list(
                    _json(row["errors"], []) or []
                )
                if user_id is not None and str(row["user_id"]) != str(user_id):
                    continue
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    if memory_id is not None and str(entry.get("memory_id")) != str(memory_id):
                        continue
                    if needle in json.dumps(entry, default=str):
                        batch_hits += 1
            result["batches"] = batch_hits

            tomb_clauses = ["metadata LIKE ? ESCAPE '\\'"]
            tomb_params: list[Any] = [pattern]
            if memory_id is not None:
                tomb_clauses.append("memory_id = ?")
                tomb_params.append(memory_id)
            if user_id is not None:
                tomb_clauses.append("user_id = ?")
                tomb_params.append(user_id)
            result["tombstones"] = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM memory_tombstones WHERE {' AND '.join(tomb_clauses)}",
                    tuple(tomb_params),
                ).fetchone()[0]
            )
            committed_clauses = ["committed_result LIKE ? ESCAPE '\\'"]
            committed_params: list[Any] = [pattern]
            if memory_id is not None:
                committed_clauses.append("memory_id = ?")
                committed_params.append(memory_id)
            if user_id is not None:
                committed_clauses.append("user_id = ?")
                committed_params.append(user_id)
            result["committed_results"] = int(
                conn.execute(
                    "SELECT COUNT(*) FROM memory_entity_versions WHERE "
                    + " AND ".join(committed_clauses),
                    tuple(committed_params),
                ).fetchone()[0]
            )
        return result

    def get_tombstone_ids(self, user_id: Optional[str] = None) -> set[str]:
        with self._connect(write=False) as conn:
            if user_id is None:
                rows = conn.execute("SELECT memory_id FROM memory_tombstones").fetchall()
            else:
                rows = conn.execute(
                    "SELECT memory_id FROM memory_tombstones WHERE user_id = ?", (user_id,)
                ).fetchall()
            return {str(row["memory_id"]) for row in rows}

    def get_user_write_version(self, user_id: str) -> float:
        """Return the transactional monotonic per-tenant version for cache/lexical coherence."""
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT version FROM memory_tenant_versions WHERE user_id = ?", (user_id,)
            ).fetchone()
            return float(row["version"]) if row is not None else 0.0

    def get_tombstoned_ids_among(
        self, memory_ids: list[str], user_id: Optional[str] = None
    ) -> set[str]:
        """Indexed candidate-scoped tombstone check (never loads full history)."""
        ids = [str(mid) for mid in dict.fromkeys(memory_ids)]
        if not ids:
            return set()
        found: set[str] = set()
        with self._connect(write=False) as conn:
            for start in range(0, len(ids), 400):
                chunk = ids[start : start + 400]
                placeholders = ",".join("?" for _ in chunk)
                params: list[Any] = list(chunk)
                clause = f"memory_id IN ({placeholders})"
                if user_id is not None:
                    clause += " AND user_id = ?"
                    params.append(user_id)
                rows = conn.execute(
                    f"SELECT memory_id FROM memory_tombstones WHERE {clause}", tuple(params)
                ).fetchall()
                found.update(str(row["memory_id"]) for row in rows)
        return found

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

    def get_committed_result(self, memory_id: str) -> Optional[Any]:
        version = self.get_entity_version(memory_id)
        return version.committed_result if version is not None else None

    def _set_version_unlocked(
        self,
        conn: sqlite3.Connection,
        *,
        now_iso: str,
        memory_id: str,
        user_id: str,
        version: int,
        deleted: bool = False,
        committed_result: Optional[str] = None,
    ) -> int:
        row = conn.execute(
            "SELECT version FROM memory_entity_versions WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        if row is None:
            conn.execute(
                """
                INSERT INTO memory_entity_versions
                    (memory_id, user_id, version, deleted, updated_at, committed_result)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (memory_id, user_id, version, 1 if deleted else 0, now_iso, committed_result),
            )
        else:
            conn.execute(
                """
                UPDATE memory_entity_versions
                SET version = ?, deleted = ?, updated_at = ?, user_id = ?,
                    committed_result = ?
                WHERE memory_id = ?
                """,
                (
                    version,
                    1 if deleted else 0,
                    now_iso,
                    user_id,
                    committed_result,
                    memory_id,
                ),
            )
        return version

    def _apply_version_unlocked(
        self,
        conn: sqlite3.Connection,
        *,
        now_iso: str,
        memory_id: str,
        user_id: str,
        deleted: bool = False,
        create: bool = False,
        committed_result: Optional[str] = None,
    ) -> int:
        row = conn.execute(
            "SELECT version FROM memory_entity_versions WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        if create and row is None:
            return self._set_version_unlocked(
                conn,
                now_iso=now_iso,
                memory_id=memory_id,
                user_id=user_id,
                version=1,
                deleted=deleted,
                committed_result=committed_result,
            )
        if row is None:
            return self._set_version_unlocked(
                conn,
                now_iso=now_iso,
                memory_id=memory_id,
                user_id=user_id,
                version=1,
                deleted=deleted,
                committed_result=committed_result,
            )
        version = int(row["version"]) + 1
        return self._set_version_unlocked(
            conn,
            now_iso=now_iso,
            memory_id=memory_id,
            user_id=user_id,
            version=version,
            deleted=deleted,
            committed_result=committed_result,
        )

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
        """Delete completed/compensated/failed/stale outbox rows older than the cutoff."""
        if older_than_days <= 0:
            return 0
        cutoff = (now or _utcnow()) - timedelta(days=older_than_days)
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM memory_mutations WHERE status IN "
                "('completed', 'compensated', 'failed', 'stale') AND updated_at < ?",
                (_iso(cutoff),),
            )
            return int(cursor.rowcount or 0)

    def prune_tombstones(self, older_than_days: int, *, now: Optional[datetime] = None) -> int:
        """Expire old tombstones only when replay/content safety checks allow it.

        Default tombstone retention is disabled (``TOMBSTONE_RETENTION_DAYS=0``).
        A tombstone is retained when a pending operation references the memory,
        when durable mutation payloads/results or committed snapshots still carry
        content, or when the tombstone metadata is not marked content-scrubbed.
        External/immutable backups remain an operator responsibility documented
        in docs/FORGETTING.md.
        """
        if older_than_days <= 0:
            return 0
        cutoff = (now or _utcnow()) - timedelta(days=older_than_days)
        deleted = 0
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            candidates = conn.execute(
                "SELECT memory_id, metadata FROM memory_tombstones WHERE deleted_at < ?",
                (_iso(cutoff),),
            ).fetchall()
            for row in candidates:
                memory_id = str(row["memory_id"])
                metadata = _json(row["metadata"], {})
                if metadata.get("content_scrubbed") is not True:
                    continue
                pending = conn.execute(
                    "SELECT 1 FROM memory_mutations WHERE memory_id = ? AND status = 'pending'",
                    (memory_id,),
                ).fetchone()
                if pending is not None:
                    continue
                contentful = conn.execute(
                    "SELECT 1 FROM memory_mutations WHERE memory_id = ? AND "
                    "(result IS NOT NULL OR payload NOT LIKE '%\"redacted\": true%')",
                    (memory_id,),
                ).fetchone()
                if contentful is not None:
                    continue
                conn.execute("DELETE FROM memory_tombstones WHERE memory_id = ?", (memory_id,))
                deleted += 1
            conn.commit()
        return deleted

    # ------------------------------------------------------------------
    # Durable batch progress
    # ------------------------------------------------------------------

    def create_batch(
        self, batch_id: str, user_id: str, total: int, *, results: Optional[list] = None
    ) -> dict[str, Any]:
        now_iso = _iso(_utcnow())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memory_batches (
                    batch_id, user_id, status, total, completed, failed, skipped,
                    results, errors, created_at, updated_at, completed_at
                ) VALUES (?, ?, 'in_progress', ?, 0, 0, 0, ?, '[]', ?, ?, NULL)
                ON CONFLICT(batch_id) DO UPDATE SET
                    user_id = excluded.user_id,
                    status = 'in_progress',
                    total = excluded.total,
                    completed = 0,
                    failed = 0,
                    skipped = 0,
                    results = excluded.results,
                    errors = '[]',
                    created_at = excluded.created_at,
                    updated_at = excluded.updated_at,
                    completed_at = NULL
                """,
                (
                    batch_id,
                    user_id,
                    max(0, int(total)),
                    json.dumps(results or [], default=str),
                    now_iso,
                    now_iso,
                ),
            )
            row = conn.execute(
                "SELECT * FROM memory_batches WHERE batch_id = ?", (batch_id,)
            ).fetchone()
            return self._row_to_batch(row)

    def update_batch(
        self,
        batch_id: str,
        *,
        completed_delta: int = 0,
        failed_delta: int = 0,
        skipped_delta: int = 0,
        add_result: Optional[dict[str, Any]] = None,
        add_result_list: Optional[list[dict[str, Any]]] = None,
        add_error: Optional[dict[str, Any]] = None,
        status: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        now_iso = _iso(_utcnow())
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM memory_batches WHERE batch_id = ?", (batch_id,)
            ).fetchone()
            if row is None:
                conn.commit()
                return None
            results = _json(row["results"], [])
            if add_result_list:
                results.extend(add_result_list)
            if add_result:
                results.append(add_result)
            errors = _json(row["errors"], [])
            if add_error:
                errors.append(add_error)
            new_status = status or row["status"]
            completed_at = now_iso if new_status in {"completed", "partial", "failed"} else None
            conn.execute(
                """
                UPDATE memory_batches
                SET status = ?, completed = completed + ?, failed = failed + ?,
                    skipped = skipped + ?, results = ?, errors = ?,
                    updated_at = ?, completed_at = COALESCE(?, completed_at)
                WHERE batch_id = ?
                """,
                (
                    new_status,
                    int(completed_delta),
                    int(failed_delta),
                    int(skipped_delta),
                    json.dumps(results, default=str),
                    json.dumps(errors, default=str),
                    now_iso,
                    completed_at,
                    batch_id,
                ),
            )
            row = conn.execute(
                "SELECT * FROM memory_batches WHERE batch_id = ?", (batch_id,)
            ).fetchone()
            conn.commit()
            return self._row_to_batch(row)

    def get_batch(self, batch_id: str) -> Optional[dict[str, Any]]:
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT * FROM memory_batches WHERE batch_id = ?", (batch_id,)
            ).fetchone()
            return self._row_to_batch(row) if row is not None else None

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
