"""Durable SQLite state for independently searchable child-span indexes.

The child-span vector index is a *derived* index: parent memories in Qdrant and
the durable mutation/change log remain the source of truth. This store tracks
per-tenant/per-collection scope checkpoints, model/dimension signatures, leased
sync workers with fencing tokens, retryable outbox intents and verified
deletion records. It stores identifiers and offsets only -- never raw memory
text -- so hard-forget scrubbing remains straightforward.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS span_sync_state (
    user_id TEXT NOT NULL,
    collection TEXT NOT NULL,
    backend TEXT NOT NULL DEFAULT 'qdrant',
    span_collection TEXT NOT NULL,
    model_id TEXT NOT NULL,
    dimension INTEGER NOT NULL,
    applied_version INTEGER NOT NULL DEFAULT 0,
    initialized INTEGER NOT NULL DEFAULT 0,
    lease_owner TEXT,
    lease_expires_at TEXT,
    fencing_token INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, collection, backend)
);
CREATE INDEX IF NOT EXISTS idx_span_sync_state_backend
    ON span_sync_state(backend, span_collection);

CREATE TABLE IF NOT EXISTS span_index_outbox (
    operation_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    collection TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    action TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 5,
    last_error TEXT,
    lease_owner TEXT,
    lease_expires_at TEXT,
    fencing_token INTEGER NOT NULL DEFAULT 0,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_span_outbox_status
    ON span_index_outbox(status, updated_at);
CREATE INDEX IF NOT EXISTS idx_span_outbox_scope_memory
    ON span_index_outbox(user_id, collection, memory_id);

CREATE TABLE IF NOT EXISTS span_deletion_verifications (
    user_id TEXT NOT NULL,
    collection TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    spans_deleted INTEGER NOT NULL DEFAULT 1,
    parent_inactive INTEGER NOT NULL DEFAULT 0,
    verified INTEGER NOT NULL DEFAULT 1,
    checked_at TEXT NOT NULL,
    PRIMARY KEY (user_id, collection, memory_id)
);
CREATE INDEX IF NOT EXISTS idx_span_deletion_scope
    ON span_deletion_verifications(user_id, collection);
"""


class SpanIndexStateConflict(RuntimeError):
    """Checkpoint CAS, fencing token or lease validation failed."""


class SpanIndexLeaseError(RuntimeError):
    """A live lease is held by another sync worker."""


class SpanIndexModelMismatch(RuntimeError):
    """Stored child-span vectors were built with a different model/dimension."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_dt(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _due(value: Any, now: datetime) -> bool:
    parsed = _parse_dt(value)
    return parsed is None or parsed.astimezone(timezone.utc) <= now


class SpanIndexStateStore:
    """SQLite-backed durable state/outbox/lease store for span vector indexes."""

    def __init__(self, db_path: str) -> None:
        if not db_path or db_path == ":memory:":
            raise ValueError("SpanIndexStateStore requires a file-backed SQLite path")
        self.db_path = os.path.expanduser(str(db_path))
        parent = Path(self.db_path).parent
        if str(parent) not in ("", "."):
            parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, timeout=5.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    # ------------------------------------------------------------------
    # Scope signature + checkpoint state
    # ------------------------------------------------------------------

    @staticmethod
    def _state_row(row: Any) -> dict[str, Any]:
        return {
            "user_id": str(row["user_id"]),
            "collection": str(row["collection"]),
            "backend": str(row["backend"]),
            "span_collection": str(row["span_collection"]),
            "model_id": str(row["model_id"]),
            "dimension": int(row["dimension"]),
            "applied_version": int(row["applied_version"]),
            "initialized": bool(row["initialized"]),
            "lease_owner": row["lease_owner"],
            "lease_expires_at": row["lease_expires_at"],
            "fencing_token": int(row["fencing_token"] or 0),
            "updated_at": row["updated_at"],
        }

    def get_scope_state(
        self,
        user_id: str,
        collection: str,
        *,
        backend: str = "qdrant",
    ) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM span_sync_state WHERE user_id = ? AND collection = ? AND backend = ?",
                (user_id, collection, backend),
            ).fetchone()
            return self._state_row(row) if row is not None else None

    def ensure_scope_signature(
        self,
        user_id: str,
        collection: str,
        *,
        backend: str = "qdrant",
        span_collection: str,
        model_id: str,
        dimension: int,
    ) -> dict[str, Any]:
        """Register/validate an index model signature, resetting stale scopes.

        Returns the current scope state plus ``signature_changed`` and
        ``previous`` (the old state when a model/dimension/collection mismatch
        forced a rebuild).
        """
        now = _now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT * FROM span_sync_state WHERE user_id = ? AND collection = ? AND backend = ?",
                    (user_id, collection, backend),
                ).fetchone()
                changed = False
                previous = None
                if row is None:
                    self._conn.execute(
                        """
                        INSERT INTO span_sync_state (
                            user_id, collection, backend, span_collection, model_id,
                            dimension, applied_version, initialized, fencing_token, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, 0, 0, 0, ?)
                        """,
                        (
                            user_id,
                            collection,
                            backend,
                            span_collection,
                            model_id,
                            int(dimension),
                            now,
                        ),
                    )
                else:
                    existing = self._state_row(row)
                    same = (
                        existing["span_collection"] == span_collection
                        and existing["model_id"] == model_id
                        and existing["dimension"] == int(dimension)
                    )
                    if not same:
                        changed = True
                        previous = existing
                        self._conn.execute(
                            """
                            UPDATE span_sync_state
                            SET span_collection = ?, model_id = ?, dimension = ?,
                                applied_version = 0, initialized = 0, lease_owner = NULL,
                                lease_expires_at = NULL, fencing_token = fencing_token + 1,
                                updated_at = ?
                            WHERE user_id = ? AND collection = ? AND backend = ?
                            """,
                            (
                                span_collection,
                                model_id,
                                int(dimension),
                                now,
                                user_id,
                                collection,
                                backend,
                            ),
                        )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        state = self.get_scope_state(user_id, collection, backend=backend)
        assert state is not None
        return {**state, "signature_changed": changed, "previous": previous}

    def validate_scope_signature(
        self,
        user_id: str,
        collection: str,
        *,
        backend: str = "qdrant",
        span_collection: str,
        model_id: str,
        dimension: int,
    ) -> dict[str, Any]:
        state = self.get_scope_state(user_id, collection, backend=backend)
        if state is None:
            raise SpanIndexModelMismatch(
                f"No span index state registered for {user_id}/{collection}"
            )
        if (
            state["span_collection"] != span_collection
            or state["model_id"] != model_id
            or state["dimension"] != int(dimension)
        ):
            raise SpanIndexModelMismatch(
                "Span index signature mismatch for "
                f"{user_id}/{collection}: stored="
                f"{state['model_id']}/{state['dimension']}/{state['span_collection']} "
                f"requested={model_id}/{int(dimension)}/{span_collection}"
            )
        return state

    def acquire_scope_lease(
        self,
        user_id: str,
        collection: str,
        owner: str,
        *,
        backend: str = "qdrant",
        lease_seconds: float = 30.0,
    ) -> int:
        if not owner:
            raise ValueError("owner is required")
        now = datetime.now(timezone.utc)
        expiry = now + timedelta(seconds=max(0.001, float(lease_seconds)))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT * FROM span_sync_state WHERE user_id = ? AND collection = ? AND backend = ?",
                    (user_id, collection, backend),
                ).fetchone()
                if row is None:
                    raise SpanIndexStateConflict(
                        f"Span index scope {user_id}/{collection} is not registered"
                    )
                if row["lease_owner"] and not _due(row["lease_expires_at"], now):
                    if row["lease_owner"] != owner:
                        raise SpanIndexLeaseError(
                            f"Span index scope {user_id}/{collection} is leased by "
                            f"{row['lease_owner']}"
                        )
                token = int(row["fencing_token"] or 0) + 1
                self._conn.execute(
                    """
                    UPDATE span_sync_state
                    SET lease_owner = ?, lease_expires_at = ?, fencing_token = ?, updated_at = ?
                    WHERE user_id = ? AND collection = ? AND backend = ?
                    """,
                    (
                        owner,
                        expiry.isoformat(),
                        token,
                        now.isoformat(),
                        user_id,
                        collection,
                        backend,
                    ),
                )
                self._conn.commit()
                return token
            except Exception:
                self._conn.rollback()
                raise

    def validate_scope_lease(
        self,
        user_id: str,
        collection: str,
        *,
        owner: str,
        fencing_token: int,
        backend: str = "qdrant",
    ) -> dict[str, Any]:
        state = self.get_scope_state(user_id, collection, backend=backend)
        if state is None:
            raise SpanIndexStateConflict(
                f"Span index scope {user_id}/{collection} is not registered"
            )
        if (
            state["lease_owner"] != owner
            or int(state["fencing_token"]) != int(fencing_token)
        ):
            raise SpanIndexStateConflict(
                f"Stale span index lease/fencing token for {user_id}/{collection}"
            )
        if _due(state["lease_expires_at"], datetime.now(timezone.utc)):
            raise SpanIndexStateConflict(
                f"Span index lease expired for {user_id}/{collection}"
            )
        return state

    def release_scope_lease(
        self,
        user_id: str,
        collection: str,
        *,
        owner: str,
        fencing_token: int,
        backend: str = "qdrant",
    ) -> bool:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT lease_owner, fencing_token FROM span_sync_state "
                    "WHERE user_id = ? AND collection = ? AND backend = ?",
                    (user_id, collection, backend),
                ).fetchone()
                if row is None:
                    self._conn.rollback()
                    return False
                if (
                    row["lease_owner"] != owner
                    or int(row["fencing_token"] or 0) != int(fencing_token)
                ):
                    self._conn.rollback()
                    return False
                self._conn.execute(
                    """
                    UPDATE span_sync_state
                    SET lease_owner = NULL, lease_expires_at = NULL, updated_at = ?
                    WHERE user_id = ? AND collection = ? AND backend = ?
                    """,
                    (_now_iso(), user_id, collection, backend),
                )
                self._conn.commit()
                return True
            except Exception:
                self._conn.rollback()
                raise

    def apply_checkpoint(
        self,
        user_id: str,
        collection: str,
        *,
        expected_previous_version: Optional[int],
        new_version: int,
        initialized: bool = True,
        owner: Optional[str] = None,
        fencing_token: Optional[int] = None,
        backend: str = "qdrant",
    ) -> dict[str, Any]:
        """Atomically advance a scoped span-index checkpoint with CAS/fencing."""
        target = max(0, int(new_version))
        now = datetime.now(timezone.utc)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT * FROM span_sync_state WHERE user_id = ? AND collection = ? AND backend = ?",
                    (user_id, collection, backend),
                ).fetchone()
                if row is None:
                    raise SpanIndexStateConflict(
                        f"Span index scope {user_id}/{collection} is not registered"
                    )
                state = self._state_row(row)
                if owner is not None or fencing_token is not None:
                    if (
                        state["lease_owner"] != owner
                        or int(state["fencing_token"]) != int(fencing_token or 0)
                    ):
                        raise SpanIndexStateConflict(
                            f"Stale span index fencing token for {user_id}/{collection}"
                        )
                    if _due(state["lease_expires_at"], now):
                        raise SpanIndexStateConflict(
                            f"Span index lease expired for {user_id}/{collection}"
                        )
                previous = int(state["applied_version"])
                if expected_previous_version is not None:
                    expected = max(0, int(expected_previous_version))
                    if state["initialized"] and previous != expected:
                        raise SpanIndexStateConflict(
                            f"Span checkpoint for {user_id}/{collection} is {previous}, "
                            f"expected {expected}"
                        )
                    if not state["initialized"] and expected != 0:
                        raise SpanIndexStateConflict(
                            f"Span checkpoint for {user_id}/{collection} is uninitialized "
                            f"but expected previous version {expected}"
                        )
                if state["initialized"] and target <= previous and initialized:
                    raise SpanIndexStateConflict(
                        f"Span checkpoint for {user_id}/{collection} must advance past "
                        f"{previous} (got {target})"
                    )
                self._conn.execute(
                    """
                    UPDATE span_sync_state
                    SET applied_version = ?, initialized = ?, lease_owner = NULL,
                        lease_expires_at = NULL, updated_at = ?
                    WHERE user_id = ? AND collection = ? AND backend = ?
                    """,
                    (
                        target,
                        1 if initialized else 0,
                        now.isoformat(),
                        user_id,
                        collection,
                        backend,
                    ),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        updated = self.get_scope_state(user_id, collection, backend=backend)
        assert updated is not None
        return updated

    def invalidate_scope(
        self,
        user_id: str,
        collection: str,
        *,
        backend: str = "qdrant",
        owner: Optional[str] = None,
        fencing_token: Optional[int] = None,
    ) -> None:
        now = datetime.now(timezone.utc)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if owner is not None or fencing_token is not None:
                    row = self._conn.execute(
                        "SELECT * FROM span_sync_state "
                        "WHERE user_id = ? AND collection = ? AND backend = ?",
                        (user_id, collection, backend),
                    ).fetchone()
                    if row is None:
                        raise SpanIndexStateConflict(
                            f"Span index scope {user_id}/{collection} is not registered"
                        )
                    if (
                        row["lease_owner"] != owner
                        or int(row["fencing_token"] or 0) != int(fencing_token or 0)
                    ):
                        raise SpanIndexStateConflict(
                            f"Stale span index fencing token for {user_id}/{collection}"
                        )
                    if _due(row["lease_expires_at"], now):
                        raise SpanIndexStateConflict(
                            f"Span index lease expired for {user_id}/{collection}"
                        )
                    self._conn.execute(
                        """
                        UPDATE span_sync_state
                        SET applied_version = 0, initialized = 0, updated_at = ?
                        WHERE user_id = ? AND collection = ? AND backend = ?
                        """,
                        (now.isoformat(), user_id, collection, backend),
                    )
                else:
                    self._conn.execute(
                        """
                        UPDATE span_sync_state
                        SET applied_version = 0, initialized = 0, lease_owner = NULL,
                            lease_expires_at = NULL, fencing_token = fencing_token + 1,
                            updated_at = ?
                        WHERE user_id = ? AND collection = ? AND backend = ?
                        """,
                        (_now_iso(), user_id, collection, backend),
                    )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def invalidate_backend(self, *, backend: str = "qdrant", span_collection: str) -> int:
        """Reset all scope checkpoints after a span collection recreation."""
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE span_sync_state
                SET applied_version = 0, initialized = 0, lease_owner = NULL,
                    lease_expires_at = NULL, fencing_token = fencing_token + 1,
                    updated_at = ?
                WHERE backend = ? AND span_collection = ?
                """,
                (_now_iso(), backend, span_collection),
            )
            self._conn.commit()
            return int(cursor.rowcount or 0)

    # ------------------------------------------------------------------
    # Durable outbox + leases/fencing/retries/dead-letter
    # ------------------------------------------------------------------

    @staticmethod
    def _outbox_row(row: Any) -> dict[str, Any]:
        return {
            "operation_id": str(row["operation_id"]),
            "user_id": str(row["user_id"]),
            "collection": str(row["collection"]),
            "memory_id": str(row["memory_id"]),
            "action": str(row["action"]),
            "status": str(row["status"]),
            "attempts": int(row["attempts"] or 0),
            "max_attempts": int(row["max_attempts"] or 5),
            "last_error": row["last_error"],
            "lease_owner": row["lease_owner"],
            "lease_expires_at": row["lease_expires_at"],
            "fencing_token": int(row["fencing_token"] or 0),
            "metadata": json.loads(row["metadata"] or "{}"),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "completed_at": row["completed_at"],
        }

    def enqueue_outbox(
        self,
        user_id: str,
        collection: str,
        memory_id: str,
        action: str,
        *,
        metadata: Optional[dict[str, Any]] = None,
        max_attempts: int = 5,
    ) -> str:
        if action not in {"upsert", "delete"}:
            raise ValueError(f"Unsupported span outbox action: {action}")
        operation_id = str(uuid.uuid4())
        now = _now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                # A newer intent makes older pending intents stale so a late
                # retry cannot resurrect deleted/updated spans.
                self._conn.execute(
                    """
                    UPDATE span_index_outbox
                    SET status = 'superseded', updated_at = ?, lease_owner = NULL,
                        lease_expires_at = NULL
                    WHERE user_id = ? AND collection = ? AND memory_id = ?
                      AND status = 'pending'
                    """,
                    (now, user_id, collection, memory_id),
                )
                self._conn.execute(
                    """
                    INSERT INTO span_index_outbox (
                        operation_id, user_id, collection, memory_id, action, status,
                        attempts, max_attempts, metadata, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'pending', 0, ?, ?, ?, ?)
                    """,
                    (
                        operation_id,
                        user_id,
                        collection,
                        memory_id,
                        action,
                        max(1, int(max_attempts)),
                        json.dumps(metadata or {}, default=str),
                        now,
                        now,
                    ),
                )
                self._conn.commit()
                return operation_id
            except Exception:
                self._conn.rollback()
                raise

    def requeue_expired_outbox(self) -> int:
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rows = self._conn.execute(
                    "SELECT * FROM span_index_outbox WHERE status = 'in_progress'"
                ).fetchall()
                changed = 0
                for row in rows:
                    if not _due(row["lease_expires_at"], now):
                        continue
                    status = (
                        "failed" if int(row["attempts"] or 0) >= int(row["max_attempts"] or 5)
                        else "pending"
                    )
                    self._conn.execute(
                        """
                        UPDATE span_index_outbox
                        SET status = ?, lease_owner = NULL, lease_expires_at = NULL,
                            last_error = COALESCE(last_error, 'lease_expired'), updated_at = ?
                        WHERE operation_id = ? AND status = 'in_progress'
                        """,
                        (status, now_iso, row["operation_id"]),
                    )
                    changed += 1
                self._conn.commit()
                return changed
            except Exception:
                self._conn.rollback()
                raise

    def claim_outbox(
        self,
        owner: str,
        *,
        limit: int = 20,
        lease_seconds: float = 30.0,
    ) -> list[dict[str, Any]]:
        """Lease pending outbox rows with fencing tokens.

        Rows for the same scope/memory are serialized: a row is not claimable
        while another unexpired in-progress row exists for that memory.
        """
        if not owner:
            raise ValueError("owner is required")
        limit = max(1, int(limit))
        now = datetime.now(timezone.utc)
        expiry = now + timedelta(seconds=max(0.001, float(lease_seconds)))
        now_iso = now.isoformat()
        self.requeue_expired_outbox()
        claimed: list[dict[str, Any]] = []
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                candidates = self._conn.execute(
                    """
                    SELECT * FROM span_index_outbox
                    WHERE status = 'pending' AND attempts < max_attempts
                    ORDER BY created_at ASC, operation_id ASC
                    LIMIT ?
                    """,
                    (max(limit * 4, limit),),
                ).fetchall()
                blocked_memories: set[tuple[str, str, str]] = set(
                    (
                        str(row["user_id"]),
                        str(row["collection"]),
                        str(row["memory_id"]),
                    )
                    for row in self._conn.execute(
                        "SELECT user_id, collection, memory_id, lease_expires_at "
                        "FROM span_index_outbox WHERE status = 'in_progress'"
                    ).fetchall()
                    if not _due(row["lease_expires_at"], now)
                )
                for row in candidates:
                    if len(claimed) >= limit:
                        break
                    scope = (
                        str(row["user_id"]),
                        str(row["collection"]),
                        str(row["memory_id"]),
                    )
                    if scope in blocked_memories:
                        continue
                    token = int(row["fencing_token"] or 0) + 1
                    attempts = int(row["attempts"] or 0) + 1
                    cursor = self._conn.execute(
                        """
                        UPDATE span_index_outbox
                        SET status = 'in_progress', attempts = ?, lease_owner = ?,
                            lease_expires_at = ?, fencing_token = ?, updated_at = ?
                        WHERE operation_id = ? AND status = 'pending'
                        """,
                        (
                            attempts,
                            owner,
                            expiry.isoformat(),
                            token,
                            now_iso,
                            row["operation_id"],
                        ),
                    )
                    if cursor.rowcount != 1:
                        continue
                    blocked_memories.add(scope)
                    updated = self._conn.execute(
                        "SELECT * FROM span_index_outbox WHERE operation_id = ?",
                        (row["operation_id"],),
                    ).fetchone()
                    claimed.append(self._outbox_row(updated))
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return claimed

    def complete_unleased_outbox(self, operation_id: str) -> bool:
        """Complete an immediately-attempted outbox row without a worker lease."""
        now = _now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = self._conn.execute(
                    """
                    UPDATE span_index_outbox
                    SET status = 'completed', attempts = attempts + 1,
                        completed_at = ?, updated_at = ?, last_error = NULL,
                        lease_owner = NULL, lease_expires_at = NULL
                    WHERE operation_id = ? AND status = 'pending'
                    """,
                    (now, now, operation_id),
                )
                self._conn.commit()
                return cursor.rowcount == 1
            except Exception:
                self._conn.rollback()
                raise

    def fail_unleased_outbox(
        self,
        operation_id: str,
        error: str,
        *,
        retry: bool = True,
    ) -> str:
        """Record a failed immediate attempt; exhausted rows become dead letters."""
        now = _now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT * FROM span_index_outbox WHERE operation_id = ?",
                    (operation_id,),
                ).fetchone()
                if row is None or row["status"] not in {"pending", "superseded"}:
                    self._conn.rollback()
                    return str(row["status"]) if row is not None else "missing"
                attempts = int(row["attempts"] or 0) + 1
                exhausted = not retry or attempts >= int(row["max_attempts"] or 5)
                status = "failed" if exhausted else "pending"
                self._conn.execute(
                    """
                    UPDATE span_index_outbox
                    SET status = ?, attempts = ?, last_error = ?, updated_at = ?,
                        lease_owner = NULL, lease_expires_at = NULL
                    WHERE operation_id = ?
                    """,
                    (status, attempts, str(error)[:2000], now, operation_id),
                )
                self._conn.commit()
                return status
            except Exception:
                self._conn.rollback()
                raise

    def complete_outbox(
        self,
        operation_id: str,
        *,
        owner: str,
        fencing_token: int,
    ) -> bool:
        now = _now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT * FROM span_index_outbox WHERE operation_id = ?",
                    (operation_id,),
                ).fetchone()
                if row is None:
                    self._conn.rollback()
                    return False
                if (
                    row["status"] != "in_progress"
                    or row["lease_owner"] != owner
                    or int(row["fencing_token"] or 0) != int(fencing_token)
                    or _due(row["lease_expires_at"], datetime.now(timezone.utc))
                ):
                    self._conn.rollback()
                    return False
                cursor = self._conn.execute(
                    """
                    UPDATE span_index_outbox
                    SET status = 'completed', lease_owner = NULL, lease_expires_at = NULL,
                        completed_at = ?, updated_at = ?, last_error = NULL
                    WHERE operation_id = ? AND status = 'in_progress'
                      AND lease_owner = ? AND fencing_token = ?
                    """,
                    (now, now, operation_id, owner, int(fencing_token)),
                )
                self._conn.commit()
                return cursor.rowcount == 1
            except Exception:
                self._conn.rollback()
                raise

    def fail_outbox(
        self,
        operation_id: str,
        error: str,
        *,
        owner: str,
        fencing_token: int,
        retry: bool = True,
    ) -> str:
        now = _now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT * FROM span_index_outbox WHERE operation_id = ?",
                    (operation_id,),
                ).fetchone()
                if row is None:
                    self._conn.rollback()
                    return "missing"
                if (
                    row["status"] != "in_progress"
                    or row["lease_owner"] != owner
                    or int(row["fencing_token"] or 0) != int(fencing_token)
                ):
                    self._conn.rollback()
                    return "stale"
                exhausted = not retry or int(row["attempts"] or 0) >= int(
                    row["max_attempts"] or 5
                )
                status = "failed" if exhausted else "pending"
                self._conn.execute(
                    """
                    UPDATE span_index_outbox
                    SET status = ?, lease_owner = NULL, lease_expires_at = NULL,
                        last_error = ?, updated_at = ?
                    WHERE operation_id = ? AND status = 'in_progress'
                    """,
                    (status, str(error)[:2000], now, operation_id),
                )
                self._conn.commit()
                return status
            except Exception:
                self._conn.rollback()
                raise

    def retry_outbox(self, user_id: Optional[str] = None) -> int:
        """Operator/repair helper: requeue dead-lettered rows with fresh attempts."""
        now = _now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if user_id is None:
                    cursor = self._conn.execute(
                        """
                        UPDATE span_index_outbox
                        SET status = 'pending', attempts = 0, last_error = NULL,
                            lease_owner = NULL, lease_expires_at = NULL, updated_at = ?
                        WHERE status = 'failed'
                        """,
                        (now,),
                    )
                else:
                    cursor = self._conn.execute(
                        """
                        UPDATE span_index_outbox
                        SET status = 'pending', attempts = 0, last_error = NULL,
                            lease_owner = NULL, lease_expires_at = NULL, updated_at = ?
                        WHERE status = 'failed' AND user_id = ?
                        """,
                        (now, user_id),
                    )
                self._conn.commit()
                return int(cursor.rowcount or 0)
            except Exception:
                self._conn.rollback()
                raise

    def list_outbox(
        self,
        *,
        status: Optional[str] = None,
        user_id: Optional[str] = None,
        collection: Optional[str] = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if collection is not None:
            clauses.append("collection = ?")
            params.append(collection)
        sql = (
            "SELECT * FROM span_index_outbox WHERE "
            + " AND ".join(clauses)
            + " ORDER BY created_at ASC, operation_id ASC LIMIT ?"
        )
        params.append(max(1, int(limit)))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._outbox_row(row) for row in rows]

    def outbox_counts(self, *, user_id: Optional[str] = None) -> dict[str, int]:
        clauses = ["1=1"]
        params: list[Any] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        sql = (
            "SELECT status, COUNT(*) AS count FROM span_index_outbox WHERE "
            + " AND ".join(clauses)
            + " GROUP BY status"
        )
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        counts = {str(row["status"]): int(row["count"]) for row in rows}
        for key in ("pending", "in_progress", "completed", "failed", "superseded"):
            counts.setdefault(key, 0)
        return counts

    def scrub_memory(
        self,
        user_id: str,
        memory_id: str,
        collection: Optional[str] = None,
    ) -> dict[str, int]:
        """Hard-forget scrubbing: remove every queued span work row for a memory.

        Completed/superseded/failed rows are removed too so no pending retry or
        audit identifier can recreate child spans after hard forgetting.
        Verification rows remain as tombstone evidence for the deletion
        workflow's final verify stage and are purged by tenant deletion.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if collection is None:
                    cursor = self._conn.execute(
                        "DELETE FROM span_index_outbox WHERE user_id = ? AND memory_id = ?",
                        (user_id, memory_id),
                    )
                else:
                    cursor = self._conn.execute(
                        "DELETE FROM span_index_outbox WHERE user_id = ? AND collection = ? "
                        "AND memory_id = ?",
                        (user_id, collection, memory_id),
                    )
                self._conn.commit()
                return {"outbox_scrubbed": int(cursor.rowcount or 0)}
            except Exception:
                self._conn.rollback()
                raise

    def get_outbox(self, operation_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM span_index_outbox WHERE operation_id = ?",
                (operation_id,),
            ).fetchone()
        return self._outbox_row(row) if row is not None else None

    # ------------------------------------------------------------------
    # Deletion verification
    # ------------------------------------------------------------------

    def record_deletion_verification(
        self,
        user_id: str,
        collection: str,
        memory_id: str,
        *,
        spans_deleted: bool,
        parent_inactive: bool,
    ) -> None:
        now = _now_iso()
        verified = bool(spans_deleted and parent_inactive)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO span_deletion_verifications (
                    user_id, collection, memory_id, spans_deleted, parent_inactive,
                    verified, checked_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, collection, memory_id) DO UPDATE SET
                    spans_deleted = excluded.spans_deleted,
                    parent_inactive = excluded.parent_inactive,
                    verified = excluded.verified,
                    checked_at = excluded.checked_at
                """,
                (
                    user_id,
                    collection,
                    memory_id,
                    1 if spans_deleted else 0,
                    1 if parent_inactive else 0,
                    1 if verified else 0,
                    now,
                ),
            )
            self._conn.commit()

    def get_deletion_verification(
        self,
        user_id: str,
        collection: str,
        memory_id: str,
    ) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM span_deletion_verifications "
                "WHERE user_id = ? AND collection = ? AND memory_id = ?",
                (user_id, collection, memory_id),
            ).fetchone()
        if row is None:
            return None
        return {
            "user_id": str(row["user_id"]),
            "collection": str(row["collection"]),
            "memory_id": str(row["memory_id"]),
            "spans_deleted": bool(row["spans_deleted"]),
            "parent_inactive": bool(row["parent_inactive"]),
            "verified": bool(row["verified"]),
            "checked_at": row["checked_at"],
        }

    def is_deletion_verified(
        self,
        user_id: str,
        collection: str,
        memory_id: str,
    ) -> bool:
        row = self.get_deletion_verification(user_id, collection, memory_id)
        return bool(row and row.get("verified"))

    def delete_scope_state(
        self,
        user_id: str,
        collection: Optional[str] = None,
    ) -> int:
        """Explicit rebuild/tenant-deletion helper."""
        with self._lock:
            if collection is None:
                cursor = self._conn.execute(
                    "DELETE FROM span_sync_state WHERE user_id = ?", (user_id,)
                )
                self._conn.execute(
                    "DELETE FROM span_index_outbox WHERE user_id = ?", (user_id,)
                )
                self._conn.execute(
                    "DELETE FROM span_deletion_verifications WHERE user_id = ?", (user_id,)
                )
            else:
                cursor = self._conn.execute(
                    "DELETE FROM span_sync_state WHERE user_id = ? AND collection = ?",
                    (user_id, collection),
                )
                self._conn.execute(
                    "DELETE FROM span_index_outbox WHERE user_id = ? AND collection = ?",
                    (user_id, collection),
                )
                self._conn.execute(
                    "DELETE FROM span_deletion_verifications WHERE user_id = ? AND collection = ?",
                    (user_id, collection),
                )
            self._conn.commit()
            return int(cursor.rowcount or 0)
