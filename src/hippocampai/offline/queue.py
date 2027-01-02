"""Offline operation queue for resilient memory operations."""

import json
import logging
import os
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)


class StaleClaimError(RuntimeError):
    """A worker tried to change a row it no longer holds the claim on."""


class OperationType(str, Enum):
    """Types of queued operations."""

    REMEMBER = "remember"
    UPDATE = "update"
    DELETE = "delete"
    RECALL = "recall"


@dataclass
class QueuedOperation:
    """A queued offline operation."""

    id: str
    operation: OperationType
    user_id: str
    data: dict[str, Any]
    created_at: str
    retry_count: int = 0
    max_retries: int = 3
    priority: int = 0  # Higher = more important
    session_id: Optional[str] = None
    error: Optional[str] = None
    # Set by claim_pending(): the claim this worker holds on the row. State
    # changes made with it only apply while the claim is still this worker's.
    claim_token: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "operation": self.operation.value,
            "user_id": self.user_id,
            "data": self.data,
            "created_at": self.created_at,
            "retry_count": self.retry_count,
            "max_retries": self.max_retries,
            "priority": self.priority,
            "session_id": self.session_id,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QueuedOperation":
        """Create from dictionary."""
        return cls(
            id=data["id"],
            operation=OperationType(data["operation"]),
            user_id=data["user_id"],
            data=data["data"],
            created_at=data["created_at"],
            retry_count=data.get("retry_count", 0),
            max_retries=data.get("max_retries", 3),
            priority=data.get("priority", 0),
            session_id=data.get("session_id"),
            error=data.get("error"),
        )


class OfflineQueue:
    """SQLite-backed queue for offline operations.

    Persists operations to disk when backend is unavailable,
    allowing sync when connectivity is restored.

    Example:
        >>> queue = OfflineQueue("~/.hippocampai/queue.db")
        >>> queue.enqueue(OperationType.REMEMBER, "alice", {"text": "Hello"})
        >>> pending = queue.get_pending(limit=10)
        >>> queue.mark_completed(pending[0].id)
    """

    def __init__(self, db_path: str = "~/.hippocampai/offline_queue.db"):
        """Initialize offline queue.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = os.path.expanduser(db_path)
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        """Initialize database schema."""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS operations (
                    id TEXT PRIMARY KEY,
                    operation TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    session_id TEXT,
                    data TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    retry_count INTEGER DEFAULT 0,
                    max_retries INTEGER DEFAULT 3,
                    priority INTEGER DEFAULT 0,
                    status TEXT DEFAULT 'pending',
                    error TEXT,
                    completed_at TEXT,
                    claimed_at TEXT,
                    claim_token TEXT,
                    memory_key TEXT
                )
            """)
            columns = {row[1] for row in conn.execute("PRAGMA table_info(operations)")}
            # Queues created before claims existed.
            if "claimed_at" not in columns:
                conn.execute("ALTER TABLE operations ADD COLUMN claimed_at TEXT")
            if "claim_token" not in columns:
                conn.execute("ALTER TABLE operations ADD COLUMN claim_token TEXT")
            if "memory_key" not in columns:
                conn.execute("ALTER TABLE operations ADD COLUMN memory_key TEXT")
                # Rows queued before the column existed still keep their order.
                rows = conn.execute("SELECT id, user_id, data FROM operations").fetchall()
                for op_id, row_user, raw in rows:
                    try:
                        key = self._memory_key(row_user, json.loads(raw))
                    except (TypeError, ValueError):
                        key = None
                    if key is not None:
                        conn.execute(
                            "UPDATE operations SET memory_key = ? WHERE id = ?", (key, op_id)
                        )
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_memory_key ON operations(memory_key)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_status ON operations(status)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_user ON operations(user_id)
            """)
            conn.commit()

    @staticmethod
    def _memory_key(user_id: str, data: Any) -> Optional[str]:
        """The (user, memory) an operation acts on, or None if it names no memory."""
        memory_id = data.get("memory_id") if isinstance(data, dict) else None
        if memory_id is None:
            return None
        return json.dumps([str(user_id), str(memory_id)])

    def enqueue(
        self,
        operation: OperationType,
        user_id: str,
        data: dict[str, Any],
        session_id: Optional[str] = None,
        priority: int = 0,
    ) -> str:
        """Add operation to queue.

        Args:
            operation: Type of operation
            user_id: User ID
            data: Operation data
            session_id: Optional session ID
            priority: Priority (higher = more important)

        Returns:
            Operation ID
        """
        op_id = str(uuid4())
        created_at = datetime.now(timezone.utc).isoformat()

        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO operations
                    (id, operation, user_id, session_id, data, created_at, priority, memory_key)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        op_id,
                        operation.value,
                        user_id,
                        session_id,
                        json.dumps(data),
                        created_at,
                        priority,
                        self._memory_key(user_id, data),
                    ),
                )
                conn.commit()

        logger.debug(f"Queued {operation.value} operation: {op_id}")
        return op_id

    def get_pending(
        self,
        limit: int = 100,
        user_id: Optional[str] = None,
    ) -> list[QueuedOperation]:
        """Get pending operations.

        Args:
            limit: Maximum operations to return
            user_id: Optional filter by user

        Returns:
            List of pending operations
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            if user_id:
                cursor = conn.execute(
                    """
                    SELECT * FROM operations 
                    WHERE status = 'pending' AND user_id = ?
                    ORDER BY priority DESC, created_at ASC
                    LIMIT ?
                    """,
                    (user_id, limit),
                )
            else:
                cursor = conn.execute(
                    """
                    SELECT * FROM operations 
                    WHERE status = 'pending'
                    ORDER BY priority DESC, created_at ASC
                    LIMIT ?
                    """,
                    (limit,),
                )

            operations = []
            for row in cursor:
                operations.append(
                    QueuedOperation(
                        id=row["id"],
                        operation=OperationType(row["operation"]),
                        user_id=row["user_id"],
                        data=json.loads(row["data"]),
                        created_at=row["created_at"],
                        retry_count=row["retry_count"],
                        max_retries=row["max_retries"],
                        priority=row["priority"],
                        session_id=row["session_id"],
                        error=row["error"],
                    )
                )
            return operations

    def claim_pending(
        self,
        limit: int = 100,
        lease_seconds: float = 300.0,
    ) -> list[QueuedOperation]:
        """Atomically claim pending operations for replay.

        Claimed rows move to ``in_progress`` in one write transaction, so two
        sync managers (or two processes) sharing this database never replay the
        same row at the same time. Each claim gets its own token, returned on the
        operation; :meth:`release`, :meth:`mark_completed`, :meth:`mark_failed`
        and :meth:`renew_claim` given that token only act while the claim is
        still held. A claim older than ``lease_seconds`` is treated as abandoned
        and can be claimed again, with a new token, so the old worker can no
        longer change the row.

        Operations on one memory (same user and ``memory_id``) run in the order
        they were queued, whatever their priority and across workers and
        batches: a row is only claimed when no earlier row for that memory is
        still pending or in progress.
        """
        from datetime import timedelta

        now = datetime.now(timezone.utc)
        stale_before = (now - timedelta(seconds=lease_seconds)).isoformat()
        with self._lock:
            conn = sqlite3.connect(self.db_path, isolation_level=None)
            try:
                conn.row_factory = sqlite3.Row
                conn.execute("BEGIN IMMEDIATE")
                rows = conn.execute(
                    """
                    SELECT * FROM operations AS op
                    WHERE (op.status = 'pending'
                           OR (op.status = 'in_progress' AND op.claimed_at < ?))
                      AND (op.memory_key IS NULL OR NOT EXISTS (
                           SELECT 1 FROM operations AS earlier
                           WHERE earlier.memory_key = op.memory_key
                             AND earlier.rowid < op.rowid
                             AND earlier.status IN ('pending', 'in_progress')))
                    ORDER BY op.priority DESC, op.created_at ASC, op.rowid ASC
                    LIMIT ?
                    """,
                    (stale_before, limit),
                ).fetchall()
                claims = [(row["id"], uuid4().hex) for row in rows]
                conn.executemany(
                    """
                    UPDATE operations
                    SET status = 'in_progress', claimed_at = ?, claim_token = ?
                    WHERE id = ?
                    """,
                    [(now.isoformat(), token, op_id) for op_id, token in claims],
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
        operations = [self._row_to_operation(row) for row in rows]
        for operation, (_, token) in zip(operations, claims, strict=True):
            operation.claim_token = token
        return operations

    def renew_claim(self, op_id: str, claim_token: str) -> bool:
        """Extend a claim's lease. False if the claim is no longer this worker's."""
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    """
                    UPDATE operations SET claimed_at = ?
                    WHERE id = ? AND status = 'in_progress' AND claim_token = ?
                    """,
                    (datetime.now(timezone.utc).isoformat(), op_id, claim_token),
                )
                conn.commit()
                return cursor.rowcount == 1

    @staticmethod
    def _claim_args(claim_token: Optional[str]) -> tuple[Optional[str], Optional[str]]:
        """Parameters for the fixed claim condition used by the queries below.

        ``(? IS NULL OR (status = 'in_progress' AND claim_token = ?))`` is true
        for any row without a token and only for the live claim with one, so
        the SQL stays static and the token is always a bound parameter.
        """
        return (claim_token, claim_token)

    def release(self, op_id: str, claim_token: Optional[str] = None) -> bool:
        """Put a claimed operation back to pending without counting a retry.

        With ``claim_token``, only while that claim is still held. Returns True
        if the row was put back.
        """
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    """
                    UPDATE operations
                    SET status = 'pending', claimed_at = NULL, claim_token = NULL
                    WHERE id = ? AND status = 'in_progress'
                      AND (? IS NULL OR (status = 'in_progress' AND claim_token = ?))
                    """,
                    (op_id, *self._claim_args(claim_token)),
                )
                conn.commit()
                return cursor.rowcount == 1

    @staticmethod
    def _row_to_operation(row: sqlite3.Row) -> QueuedOperation:
        return QueuedOperation(
            id=row["id"],
            operation=OperationType(row["operation"]),
            user_id=row["user_id"],
            data=json.loads(row["data"]),
            created_at=row["created_at"],
            retry_count=row["retry_count"],
            max_retries=row["max_retries"],
            priority=row["priority"],
            session_id=row["session_id"],
            error=row["error"],
        )

    def mark_completed(self, op_id: str, claim_token: Optional[str] = None) -> None:
        """Mark operation as completed.

        With ``claim_token``, raises :class:`StaleClaimError` and changes
        nothing if the claim was lost (its lease ran out and another worker
        claimed the row).
        """
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    """
                    UPDATE operations
                    SET status = 'completed', completed_at = ?, claimed_at = NULL,
                        claim_token = NULL
                    WHERE id = ?
                      AND (? IS NULL OR (status = 'in_progress' AND claim_token = ?))
                    """,
                    (datetime.now(timezone.utc).isoformat(), op_id, *self._claim_args(claim_token)),
                )
                conn.commit()
                if claim_token is not None and cursor.rowcount != 1:
                    raise StaleClaimError(f"Claim on operation {op_id} was lost")

    def mark_failed(self, op_id: str, error: str, claim_token: Optional[str] = None) -> bool:
        """Mark operation as failed, increment retry count.

        With ``claim_token``, raises :class:`StaleClaimError` and changes
        nothing if the claim was lost.

        Returns:
            True if operation should be retried
        """
        with self._lock:
            conn = sqlite3.connect(self.db_path, isolation_level=None)
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    """
                    SELECT retry_count, max_retries FROM operations
                    WHERE id = ?
                      AND (? IS NULL OR (status = 'in_progress' AND claim_token = ?))
                    """,
                    (op_id, *self._claim_args(claim_token)),
                ).fetchone()
                if not row:
                    conn.execute("COMMIT")
                    if claim_token is not None:
                        raise StaleClaimError(f"Claim on operation {op_id} was lost")
                    return False

                retry_count, max_retries = row
                new_retry_count = retry_count + 1
                retry = new_retry_count < max_retries
                conn.execute(
                    """
                    UPDATE operations
                    SET status = ?, error = ?, retry_count = ?, claimed_at = NULL,
                        claim_token = NULL
                    WHERE id = ?""",
                    ("pending" if retry else "failed", error, new_retry_count, op_id),
                )
                conn.execute("COMMIT")
                return retry
            except StaleClaimError:
                raise
            except Exception:
                conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def get_stats(self) -> dict[str, int]:
        """Get queue statistics."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT status, COUNT(*) as count 
                FROM operations 
                GROUP BY status
            """)
            stats = {"pending": 0, "in_progress": 0, "completed": 0, "failed": 0}
            for row in cursor:
                stats[row[0]] = row[1]
            return stats

    def clear_completed(self, older_than_days: int = 7) -> int:
        """Clear completed operations older than N days."""
        from datetime import timedelta

        cutoff = (datetime.now(timezone.utc) - timedelta(days=older_than_days)).isoformat()

        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    """
                    DELETE FROM operations 
                    WHERE status = 'completed' AND completed_at < ?
                    """,
                    (cutoff,),
                )
                conn.commit()
                return cursor.rowcount

    def clear_all(self) -> int:
        """Clear all operations (use with caution)."""
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute("DELETE FROM operations")
                conn.commit()
                return cursor.rowcount
