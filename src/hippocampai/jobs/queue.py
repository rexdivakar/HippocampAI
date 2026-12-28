"""Durable SQLite-backed background job queue.

Used by the standalone/local runtime so maintenance jobs survive restarts without
Redis or Celery. Lease/fencing support allows multiple SQLite workers to claim
jobs safely; distributed deployments can continue to use Celery/RQ workers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Optional

logger = logging.getLogger(__name__)


class QueueBackpressureError(RuntimeError):
    """Raised when a bounded durable job queue refuses new pending work."""


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    DEAD_LETTER = "dead_letter"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _parse_dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    return datetime.fromisoformat(value)


def _json_load(value: Optional[str], fallback: Any) -> Any:
    if value is None:
        return fallback
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return fallback


@dataclass
class JobRecord:
    """A persisted background job record."""

    id: str
    job_key: Optional[str]
    job_type: str
    payload: dict[str, Any]
    status: JobStatus
    priority: int
    run_at: datetime
    interval_seconds: int
    attempts: int
    max_retries: int
    enabled: bool = True
    result: Any = None
    last_error: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    lease_owner: Optional[str] = None
    lease_expires_at: Optional[datetime] = None
    fencing_token: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "job_key": self.job_key,
            "job_type": self.job_type,
            "payload": self.payload,
            "status": self.status.value,
            "priority": self.priority,
            "run_at": _iso(self.run_at),
            "interval_seconds": self.interval_seconds,
            "attempts": self.attempts,
            "max_retries": self.max_retries,
            "enabled": self.enabled,
            "result": self.result,
            "last_error": self.last_error,
            "created_at": _iso(self.created_at) if self.created_at else None,
            "updated_at": _iso(self.updated_at) if self.updated_at else None,
            "started_at": _iso(self.started_at) if self.started_at else None,
            "completed_at": _iso(self.completed_at) if self.completed_at else None,
            "lease_owner": self.lease_owner,
            "lease_expires_at": _iso(self.lease_expires_at) if self.lease_expires_at else None,
            "fencing_token": self.fencing_token,
        }


class SQLiteJobQueue:
    """Async SQLite durable queue with retry, recurring schedules and recovery."""

    def __init__(
        self,
        db_path: str = "data/hippocampai_jobs.db",
        default_max_retries: int = 3,
        retry_backoff_seconds: float = 5.0,
        max_backoff_seconds: float = 300.0,
        max_pending_jobs: int = 0,
    ) -> None:
        self.db_path = os.path.expanduser(db_path)
        self.default_max_retries = default_max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.max_backoff_seconds = max_backoff_seconds
        self.max_pending_jobs = max(0, int(max_pending_jobs))
        self._conn: Any = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        if self._conn is not None:
            return
        import aiosqlite

        if self.db_path != ":memory:":
            directory = os.path.dirname(self.db_path)
            if directory:
                os.makedirs(directory, mode=0o700, exist_ok=True)
        conn = await aiosqlite.connect(self.db_path)
        try:
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA journal_mode=WAL")
            await conn.execute("PRAGMA busy_timeout=5000")
            await conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS background_jobs (
                    id TEXT PRIMARY KEY,
                    job_key TEXT UNIQUE,
                    job_type TEXT NOT NULL,
                    payload TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'pending',
                    priority INTEGER NOT NULL DEFAULT 0,
                    run_at TEXT NOT NULL,
                    interval_seconds INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_retries INTEGER NOT NULL DEFAULT 3,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    result TEXT,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    lease_owner TEXT,
                    lease_expires_at TEXT,
                    fencing_token INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_background_jobs_due
                    ON background_jobs(status, enabled, run_at);
                CREATE INDEX IF NOT EXISTS idx_background_jobs_key
                    ON background_jobs(job_key);
                """
            )
            # Add lease/fencing columns to databases created by older versions.
            cursor = await conn.execute("PRAGMA table_info(background_jobs)")
            columns = {row[1] for row in await cursor.fetchall()}
            for name, definition in (
                ("lease_owner", "TEXT"),
                ("lease_expires_at", "TEXT"),
                ("fencing_token", "INTEGER NOT NULL DEFAULT 0"),
            ):
                if name not in columns:
                    await conn.execute(
                        f"ALTER TABLE background_jobs ADD COLUMN {name} {definition}"
                    )
            await conn.commit()
            if self.db_path != ":memory:":
                try:
                    os.chmod(self.db_path, 0o600)
                except OSError:
                    logger.debug("Could not restrict permissions on %s", self.db_path)
            self._conn = conn
        except Exception:
            await conn.close()
            raise

    async def close(self) -> None:
        async with self._lock:
            if self._conn is not None:
                await self._conn.close()
                self._conn = None

    @staticmethod
    def _row_to_job(row: Any) -> JobRecord:
        return JobRecord(
            id=row["id"],
            job_key=row["job_key"],
            job_type=row["job_type"],
            payload=_json_load(row["payload"], {}),
            status=JobStatus(row["status"]),
            priority=int(row["priority"]),
            run_at=_parse_dt(row["run_at"]) or _utcnow(),
            interval_seconds=int(row["interval_seconds"]),
            attempts=int(row["attempts"]),
            max_retries=int(row["max_retries"]),
            enabled=bool(row["enabled"]),
            result=_json_load(row["result"], None),
            last_error=row["last_error"],
            created_at=_parse_dt(row["created_at"]),
            updated_at=_parse_dt(row["updated_at"]),
            started_at=_parse_dt(row["started_at"]),
            completed_at=_parse_dt(row["completed_at"]),
            lease_owner=row["lease_owner"] if "lease_owner" in row.keys() else None,
            lease_expires_at=_parse_dt(
                row["lease_expires_at"] if "lease_expires_at" in row.keys() else None
            ),
            fencing_token=int(row["fencing_token"] or 0) if "fencing_token" in row.keys() else 0,
        )

    async def _fetch_one(self, query: str, params: tuple[Any, ...]) -> Any:
        if self._conn is None:
            raise RuntimeError("SQLiteJobQueue is not connected")
        cursor = await self._conn.execute(query, params)
        return await cursor.fetchone()

    async def enqueue(
        self,
        job_type: str,
        payload: Optional[dict[str, Any]] = None,
        *,
        job_key: Optional[str] = None,
        priority: int = 0,
        run_at: Optional[datetime] = None,
        interval_seconds: int = 0,
        max_retries: Optional[int] = None,
        replace: bool = False,
    ) -> JobRecord:
        """Add a job. With job_key, duplicates return the existing active record unless replace."""
        async with self._lock:
            await self._ensure_connected()
            now = _utcnow()
            existing = None
            if job_key is not None:
                existing = await self._fetch_one(
                    "SELECT * FROM background_jobs WHERE job_key = ?", (job_key,)
                )
                if existing is not None and not replace:
                    return self._row_to_job(existing)
            if existing is None and self.max_pending_jobs:
                count_row = await self._fetch_one(
                    "SELECT COUNT(*) AS pending_count FROM background_jobs "
                    "WHERE status = 'pending'",
                    (),
                )
                pending_count = int(count_row["pending_count"] or 0)
                if pending_count >= self.max_pending_jobs:
                    raise QueueBackpressureError(
                        f"Durable job queue is full ({pending_count}/"
                        f"{self.max_pending_jobs} pending); retry later"
                    )
            run_at_iso = _iso(run_at or now)
            payload_json = json.dumps(payload or {}, default=str)
            retries = self.default_max_retries if max_retries is None else max_retries
            if existing is not None:
                job_id = existing["id"]
                await self._conn.execute(
                    """
                    UPDATE background_jobs
                    SET job_type = ?, payload = ?, status = 'pending', priority = ?,
                        run_at = ?, interval_seconds = ?, attempts = 0,
                        max_retries = ?, enabled = 1, result = NULL, last_error = NULL,
                        updated_at = ?, started_at = NULL, completed_at = NULL
                    WHERE id = ?
                    """,
                    (
                        job_type,
                        payload_json,
                        priority,
                        run_at_iso,
                        interval_seconds,
                        retries,
                        _iso(now),
                        job_id,
                    ),
                )
            else:
                job_id = str(uuid.uuid4())
                await self._conn.execute(
                    """
                    INSERT INTO background_jobs (
                        id, job_key, job_type, payload, status, priority, run_at,
                        interval_seconds, attempts, max_retries, enabled,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'pending', ?, ?, ?, 0, ?, 1, ?, ?)
                    """,
                    (
                        job_id,
                        job_key,
                        job_type,
                        payload_json,
                        priority,
                        run_at_iso,
                        interval_seconds,
                        retries,
                        _iso(now),
                        _iso(now),
                    ),
                )
            await self._conn.commit()
            row = await self._fetch_one("SELECT * FROM background_jobs WHERE id = ?", (job_id,))
            return self._row_to_job(row)

    async def upsert_recurring(
        self,
        job_key: str,
        job_type: str,
        interval_seconds: int,
        payload: Optional[dict[str, Any]] = None,
        *,
        priority: int = 0,
        scheduled_at: Optional[datetime] = None,
    ) -> JobRecord:
        """Register or re-enable a recurring job; preserves an existing schedule."""
        if interval_seconds <= 0:
            raise ValueError("Recurring jobs require interval_seconds > 0")
        async with self._lock:
            await self._ensure_connected()
            now = _utcnow()
            existing = await self._fetch_one(
                "SELECT * FROM background_jobs WHERE job_key = ?", (job_key,)
            )
            payload_json = json.dumps(payload or {}, default=str)
            if existing is None:
                job_id = str(uuid.uuid4())
                next_run = scheduled_at or (now + timedelta(seconds=interval_seconds))
                await self._conn.execute(
                    """
                    INSERT INTO background_jobs (
                        id, job_key, job_type, payload, status, priority, run_at,
                        interval_seconds, attempts, max_retries, enabled,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'pending', ?, ?, ?, 0, ?, 1, ?, ?)
                    """,
                    (
                        job_id,
                        job_key,
                        job_type,
                        payload_json,
                        priority,
                        _iso(next_run),
                        interval_seconds,
                        self.default_max_retries,
                        _iso(now),
                        _iso(now),
                    ),
                )
            elif existing["status"] in {"failed", "cancelled", "completed"}:
                next_run = scheduled_at or (now + timedelta(seconds=interval_seconds))
                await self._conn.execute(
                    """
                    UPDATE background_jobs
                    SET job_type = ?, payload = ?, status = 'pending', priority = ?,
                        run_at = ?, interval_seconds = ?, attempts = 0, enabled = 1,
                        last_error = NULL, updated_at = ?, started_at = NULL,
                        completed_at = NULL
                    WHERE job_key = ?
                    """,
                    (
                        job_type,
                        payload_json,
                        priority,
                        _iso(next_run),
                        interval_seconds,
                        _iso(now),
                        job_key,
                    ),
                )
            else:
                await self._conn.execute(
                    """
                    UPDATE background_jobs
                    SET enabled = 1, job_type = ?, payload = ?, interval_seconds = ?,
                        priority = ?, updated_at = ?
                    WHERE job_key = ?
                    """,
                    (
                        job_type,
                        payload_json,
                        interval_seconds,
                        priority,
                        _iso(now),
                        job_key,
                    ),
                )
            await self._conn.commit()
            row = await self._fetch_one(
                "SELECT * FROM background_jobs WHERE job_key = ?", (job_key,)
            )
            return self._row_to_job(row)

    async def deactivate_recurring(self, job_key: str) -> None:
        async with self._lock:
            await self._ensure_connected()
            await self._conn.execute(
                "UPDATE background_jobs SET enabled = 0, updated_at = ? WHERE job_key = ?",
                (_iso(_utcnow()), job_key),
            )
            await self._conn.commit()

    async def claim_next(
        self,
        now: Optional[datetime] = None,
        *,
        worker_id: Optional[str] = None,
        lease_seconds: float = 300.0,
    ) -> Optional[JobRecord]:
        """Atomically claim the next due job with a lease and fencing token."""
        async with self._lock:
            await self._ensure_connected()
            current = now or _utcnow()
            now_iso = _iso(current)
            lease_until = current + timedelta(seconds=max(1.0, float(lease_seconds)))
            row = await self._fetch_one(
                """
                SELECT * FROM background_jobs
                WHERE status = 'pending' AND enabled = 1 AND run_at <= ?
                ORDER BY priority DESC, run_at ASC, created_at ASC
                LIMIT 1
                """,
                (now_iso,),
            )
            if row is None:
                return None
            await self._conn.execute(
                """
                UPDATE background_jobs
                SET status = 'running', attempts = attempts + 1,
                    started_at = ?, completed_at = NULL, updated_at = ?,
                    lease_owner = ?, lease_expires_at = ?,
                    fencing_token = COALESCE(fencing_token, 0) + 1
                WHERE id = ? AND status = 'pending'
                """,
                (
                    now_iso,
                    now_iso,
                    worker_id or "worker",
                    _iso(lease_until),
                    row["id"],
                ),
            )
            await self._conn.commit()
            updated = await self._fetch_one(
                "SELECT * FROM background_jobs WHERE id = ?", (row["id"],)
            )
            return self._row_to_job(updated)

    async def heartbeat(
        self,
        job_id: str,
        *,
        worker_id: Optional[str] = None,
        fencing_token: Optional[int] = None,
        lease_seconds: float = 300.0,
        now: Optional[datetime] = None,
    ) -> Optional[JobRecord]:
        """Extend a running job's lease; reject stale workers via fencing token."""
        async with self._lock:
            await self._ensure_connected()
            current = now or _utcnow()
            row = await self._fetch_one("SELECT * FROM background_jobs WHERE id = ?", (job_id,))
            if row is None or row["status"] != "running":
                return None
            if worker_id is not None and row["lease_owner"] not in (None, worker_id):
                return None
            if fencing_token is not None and int(row["fencing_token"] or 0) != int(fencing_token):
                return None
            lease_until = current + timedelta(seconds=max(1.0, float(lease_seconds)))
            await self._conn.execute(
                """
                UPDATE background_jobs
                SET lease_expires_at = ?, updated_at = ?
                WHERE id = ? AND status = 'running' AND fencing_token = ?
                """,
                (_iso(lease_until), _iso(current), job_id, int(row["fencing_token"] or 0)),
            )
            await self._conn.commit()
            updated = await self._fetch_one("SELECT * FROM background_jobs WHERE id = ?", (job_id,))
            return self._row_to_job(updated)

    async def recover_expired_leases(
        self, now: Optional[datetime] = None, max_lease_seconds: Optional[float] = None
    ) -> int:
        """Requeue only running jobs whose lease has expired (lease-aware recovery)."""
        async with self._lock:
            await self._ensure_connected()
            current = now or _utcnow()
            now_iso = _iso(current)
            threshold = current
            if max_lease_seconds is not None:
                threshold = current - timedelta(seconds=max_lease_seconds)
            cursor = await self._conn.execute(
                """
                UPDATE background_jobs
                SET status = 'pending', run_at = ?, started_at = NULL,
                    lease_owner = NULL, lease_expires_at = NULL,
                    attempts = CASE WHEN attempts > 0 THEN attempts - 1 ELSE 0 END,
                    updated_at = ?
                WHERE status = 'running' AND (
                    lease_expires_at IS NULL OR lease_expires_at <= ?
                )
                """,
                (now_iso, now_iso, _iso(threshold)),
            )
            await self._conn.commit()
            return int(cursor.rowcount or 0)

    async def release_lease(
        self,
        job_id: str,
        *,
        worker_id: Optional[str] = None,
        fencing_token: Optional[int] = None,
        now: Optional[datetime] = None,
    ) -> Optional[JobRecord]:
        """Release a running job's lease immediately for graceful worker shutdown."""
        async with self._lock:
            await self._ensure_connected()
            row = await self._fetch_one("SELECT * FROM background_jobs WHERE id = ?", (job_id,))
            if row is None or row["status"] != "running":
                return None
            if worker_id is not None and row["lease_owner"] not in (None, worker_id):
                return None
            if fencing_token is not None and int(row["fencing_token"] or 0) != int(fencing_token):
                return None
            now_iso = _iso(now or _utcnow())
            await self._conn.execute(
                """
                UPDATE background_jobs
                SET status = 'pending', run_at = ?, started_at = NULL,
                    lease_owner = NULL, lease_expires_at = NULL,
                    attempts = CASE WHEN attempts > 0 THEN attempts - 1 ELSE 0 END,
                    updated_at = ?
                WHERE id = ? AND status = 'running' AND fencing_token = ?
                """,
                (now_iso, now_iso, job_id, int(row["fencing_token"] or 0)),
            )
            await self._conn.commit()
            updated = await self._fetch_one("SELECT * FROM background_jobs WHERE id = ?", (job_id,))
            return self._row_to_job(updated) if updated is not None else None

    async def move_to_dead_letter(
        self, job_id: str, reason: str = "manual", now: Optional[datetime] = None
    ) -> Optional[JobRecord]:
        """Move a failed/exhausted job to dead-letter for explicit operator triage."""
        async with self._lock:
            await self._ensure_connected()
            now_iso = _iso(now or _utcnow())
            await self._conn.execute(
                """
                UPDATE background_jobs
                SET status = 'dead_letter', last_error = ?, completed_at = ?,
                    lease_owner = NULL, lease_expires_at = NULL, updated_at = ?
                WHERE id = ? AND status IN ('failed', 'pending', 'running')
                """,
                (reason[:1000], now_iso, now_iso, job_id),
            )
            await self._conn.commit()
            row = await self._fetch_one("SELECT * FROM background_jobs WHERE id = ?", (job_id,))
            return self._row_to_job(row) if row is not None else None

    async def requeue_dead_letter(
        self, job_id: str, now: Optional[datetime] = None
    ) -> Optional[JobRecord]:
        """Requeue a dead-letter job with reset attempts and cleared lease."""
        async with self._lock:
            await self._ensure_connected()
            now_iso = _iso(now or _utcnow())
            cursor = await self._conn.execute(
                """
                UPDATE background_jobs
                SET status = 'pending', attempts = 0, run_at = ?, started_at = NULL,
                    completed_at = NULL, last_error = NULL, lease_owner = NULL,
                    lease_expires_at = NULL, updated_at = ?
                WHERE id = ? AND status = 'dead_letter'
                """,
                (now_iso, now_iso, job_id),
            )
            await self._conn.commit()
            if not cursor.rowcount:
                return None
            row = await self._fetch_one("SELECT * FROM background_jobs WHERE id = ?", (job_id,))
            return self._row_to_job(row) if row is not None else None

    async def list_dead_letters(self, limit: int = 100) -> list[JobRecord]:
        """List failed and dead-letter jobs for diagnostics/triage."""
        async with self._lock:
            await self._ensure_connected()
            cursor = await self._conn.execute(
                """
                SELECT * FROM background_jobs
                WHERE status IN ('failed', 'dead_letter')
                ORDER BY updated_at DESC LIMIT ?
                """,
                (max(1, min(limit, 1000)),),
            )
            return [self._row_to_job(row) for row in await cursor.fetchall()]

    async def complete(
        self,
        job_id: str,
        result: Any = None,
        now: Optional[datetime] = None,
        *,
        worker_id: Optional[str] = None,
        fencing_token: Optional[int] = None,
    ) -> Optional[JobRecord]:
        async with self._lock:
            await self._ensure_connected()
            row = await self._fetch_one("SELECT * FROM background_jobs WHERE id = ?", (job_id,))
            if row is None:
                return None
            if worker_id is not None and row["lease_owner"] not in (None, worker_id):
                return None
            if fencing_token is not None and int(row["fencing_token"] or 0) != int(fencing_token):
                return None
            current = now or _utcnow()
            now_iso = _iso(current)
            result_json = json.dumps(result, default=str) if result is not None else None
            if int(row["interval_seconds"]) > 0 and bool(row["enabled"]):
                next_run = current + timedelta(seconds=int(row["interval_seconds"]))
                await self._conn.execute(
                    """
                    UPDATE background_jobs
                    SET status = 'pending', attempts = 0, run_at = ?, started_at = NULL,
                        completed_at = ?, result = ?, last_error = NULL, updated_at = ?,
                        lease_owner = NULL, lease_expires_at = NULL
                    WHERE id = ?
                    """,
                    (_iso(next_run), now_iso, result_json, now_iso, job_id),
                )
            else:
                await self._conn.execute(
                    """
                    UPDATE background_jobs
                    SET status = 'completed', completed_at = ?, result = ?,
                        last_error = NULL, updated_at = ?,
                        lease_owner = NULL, lease_expires_at = NULL
                    WHERE id = ?
                    """,
                    (now_iso, result_json, now_iso, job_id),
                )
            await self._conn.commit()
            updated = await self._fetch_one("SELECT * FROM background_jobs WHERE id = ?", (job_id,))
            return self._row_to_job(updated)

    async def fail(
        self,
        job_id: str,
        error: str,
        now: Optional[datetime] = None,
        *,
        worker_id: Optional[str] = None,
        fencing_token: Optional[int] = None,
    ) -> Optional[JobRecord]:
        async with self._lock:
            await self._ensure_connected()
            row = await self._fetch_one("SELECT * FROM background_jobs WHERE id = ?", (job_id,))
            if row is None:
                return None
            if worker_id is not None and row["lease_owner"] not in (None, worker_id):
                return None
            if fencing_token is not None and int(row["fencing_token"] or 0) != int(fencing_token):
                return None
            current = now or _utcnow()
            now_iso = _iso(current)
            attempts = int(row["attempts"])
            max_retries = int(row["max_retries"])
            interval = int(row["interval_seconds"])
            if attempts <= max_retries:
                backoff = min(
                    self.retry_backoff_seconds * (2 ** max(0, attempts - 1)),
                    self.max_backoff_seconds,
                )
                retry_at = current + timedelta(seconds=backoff)
                await self._conn.execute(
                    """
                    UPDATE background_jobs
                    SET status = 'pending', run_at = ?, started_at = NULL,
                        completed_at = NULL, last_error = ?, updated_at = ?,
                        lease_owner = NULL, lease_expires_at = NULL
                    WHERE id = ?
                    """,
                    (_iso(retry_at), error, now_iso, job_id),
                )
            elif interval > 0 and bool(row["enabled"]):
                next_run = current + timedelta(seconds=interval)
                await self._conn.execute(
                    """
                    UPDATE background_jobs
                    SET status = 'pending', attempts = 0, run_at = ?, started_at = NULL,
                        completed_at = ?, last_error = ?, updated_at = ?,
                        lease_owner = NULL, lease_expires_at = NULL
                    WHERE id = ?
                    """,
                    (_iso(next_run), now_iso, error, now_iso, job_id),
                )
            else:
                await self._conn.execute(
                    """
                    UPDATE background_jobs
                    SET status = 'failed', completed_at = ?, last_error = ?, updated_at = ?,
                        lease_owner = NULL, lease_expires_at = NULL
                    WHERE id = ?
                    """,
                    (now_iso, error, now_iso, job_id),
                )
            await self._conn.commit()
            updated = await self._fetch_one("SELECT * FROM background_jobs WHERE id = ?", (job_id,))
            return self._row_to_job(updated)

    async def recover_stale_running(self, now: Optional[datetime] = None) -> int:
        """Requeue jobs left running by a previous crashed process."""
        async with self._lock:
            await self._ensure_connected()
            now_iso = _iso(now or _utcnow())
            cursor = await self._conn.execute(
                """
                UPDATE background_jobs
                SET status = 'pending', run_at = ?, started_at = NULL,
                    attempts = CASE WHEN attempts > 0 THEN attempts - 1 ELSE 0 END,
                    updated_at = ?
                WHERE status = 'running'
                """,
                (now_iso, now_iso),
            )
            await self._conn.commit()
            return int(cursor.rowcount or 0)

    async def get_job(self, job_id: str) -> Optional[JobRecord]:
        async with self._lock:
            await self._ensure_connected()
            row = await self._fetch_one("SELECT * FROM background_jobs WHERE id = ?", (job_id,))
            return self._row_to_job(row) if row is not None else None

    async def get_job_by_key(self, job_key: str) -> Optional[JobRecord]:
        async with self._lock:
            await self._ensure_connected()
            row = await self._fetch_one(
                "SELECT * FROM background_jobs WHERE job_key = ?", (job_key,)
            )
            return self._row_to_job(row) if row is not None else None

    async def list_jobs(
        self,
        status: Optional[JobStatus | str] = None,
        limit: int = 100,
        include_disabled: bool = True,
    ) -> list[JobRecord]:
        async with self._lock:
            await self._ensure_connected()
            clauses: list[str] = []
            params: list[Any] = []
            if status is not None:
                status_value = status.value if isinstance(status, JobStatus) else str(status)
                clauses.append("status = ?")
                params.append(status_value)
            if not include_disabled:
                clauses.append("enabled = 1")
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            params.append(limit)
            cursor = await self._conn.execute(
                f"SELECT * FROM background_jobs {where} ORDER BY priority DESC, run_at ASC LIMIT ?",
                tuple(params),
            )
            rows = await cursor.fetchall()
            return [self._row_to_job(row) for row in rows]

    async def cancel_job(self, job_id: str, now: Optional[datetime] = None) -> bool:
        async with self._lock:
            await self._ensure_connected()
            now_iso = _iso(now or _utcnow())
            cursor = await self._conn.execute(
                """
                UPDATE background_jobs
                SET status = 'cancelled', completed_at = ?, updated_at = ?
                WHERE id = ? AND status = 'pending'
                """,
                (now_iso, now_iso, job_id),
            )
            await self._conn.commit()
            return bool(cursor.rowcount)

    async def prune_terminal_jobs(
        self,
        *,
        older_than_seconds: float = 30 * 86400,
        now: Optional[datetime] = None,
        statuses: Optional[set[JobStatus | str]] = None,
    ) -> int:
        """Delete completed/failed/cancelled/dead-letter rows older than retention window."""
        if older_than_seconds < 0:
            raise ValueError("older_than_seconds must be >= 0")
        terminal = statuses or {
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
            JobStatus.DEAD_LETTER,
        }
        status_values = [
            item.value if isinstance(item, JobStatus) else str(item) for item in terminal
        ]
        current = now or _utcnow()
        cutoff_iso = _iso(current - timedelta(seconds=float(older_than_seconds)))
        placeholders = ",".join("?" for _ in status_values)
        async with self._lock:
            await self._ensure_connected()
            cursor = await self._conn.execute(
                f"""
                DELETE FROM background_jobs
                WHERE status IN ({placeholders})
                  AND COALESCE(completed_at, updated_at, created_at) <= ?
                """,
                (*status_values, cutoff_iso),
            )
            await self._conn.commit()
            return int(cursor.rowcount or 0)

    async def stats(self) -> dict[str, Any]:
        async with self._lock:
            await self._ensure_connected()
            cursor = await self._conn.execute(
                "SELECT status, COUNT(*) AS count FROM background_jobs GROUP BY status"
            )
            rows = await cursor.fetchall()
            by_status = {row["status"]: int(row["count"]) for row in rows}
            cursor = await self._conn.execute(
                "SELECT COUNT(*) AS count FROM background_jobs WHERE enabled = 1"
            )
            enabled_row = await cursor.fetchone()
            return {
                "total": sum(by_status.values()),
                "by_status": by_status,
                "enabled": int(enabled_row["count"]) if enabled_row else 0,
                "db_path": self.db_path,
            }

    async def scrub_memory(self, memory_id: str, *, needle: Optional[str] = None) -> int:
        """Scrub job payloads/results that reference a hard-forgotten memory."""
        return scrub_jobs_database(self.db_path, memory_id, needle=needle)

    async def _ensure_connected(self) -> None:
        if self._conn is None:
            await self.connect()
        if self._conn is None:
            raise RuntimeError("SQLiteJobQueue is not connected")


def scrub_jobs_database(db_path: str, memory_id: str, *, needle: Optional[str] = None) -> int:
    """Redact memory-referencing pending/terminal job payloads from a SQLite jobs DB.

    Safe to call when the jobs database does not exist. Pending jobs matching the
    memory are cancelled so they cannot execute after hard forgetting.
    """
    import sqlite3

    path = os.path.expanduser(str(db_path))
    if not path or not os.path.exists(path):
        return 0
    scrubbed = 0
    conn = sqlite3.connect(path, timeout=5.0)
    try:
        conn.row_factory = sqlite3.Row
        columns = {
            str(row[1]) for row in conn.execute("PRAGMA table_info(background_jobs)").fetchall()
        }
        if not columns:
            return 0
        rows = conn.execute("SELECT id, payload, result, status FROM background_jobs").fetchall()
        for row in rows:
            blob = f"{row['payload'] or ''} {row['result'] or ''}"
            if memory_id not in blob and (not needle or needle not in blob):
                continue
            redacted = json.dumps(
                {"redacted": True, "reason": "hard_forgotten", "memory_id": memory_id}
            )
            new_status = "cancelled" if row["status"] in {"pending", "running"} else row["status"]
            conn.execute(
                "UPDATE background_jobs SET payload = ?, result = NULL, "
                "last_error = ?, status = ?, updated_at = ?, "
                "lease_owner = NULL, lease_expires_at = NULL WHERE id = ?",
                (
                    redacted,
                    "content_scrubbed",
                    new_status,
                    _iso(_utcnow()),
                    row["id"],
                ),
            )
            scrubbed += 1
        conn.commit()
    finally:
        conn.close()
    return scrubbed


class _AsyncPgCursor:
    """Thin async facade over a psycopg2 cursor (queue operations are serialized)."""

    def __init__(self, cursor: Any) -> None:
        self._cursor = cursor

    @property
    def rowcount(self) -> int:
        return int(self._cursor.rowcount or 0)

    async def fetchone(self) -> Any:
        return self._cursor.fetchone()

    async def fetchall(self) -> list[Any]:
        return list(self._cursor.fetchall() or [])


class _AsyncPgConnection:
    """Async-compatible connection wrapper using psycopg2 in worker threads."""

    def __init__(self, connection: Any) -> None:
        self._connection = connection

    async def execute(self, query: str, params: tuple[Any, ...] = ()) -> _AsyncPgCursor:
        translated = query.replace("?", "%s")

        def _run() -> Any:
            cursor = self._connection.cursor()
            cursor.execute(translated, params or None)
            return cursor

        cursor = await asyncio.to_thread(_run)
        return _AsyncPgCursor(cursor)

    async def commit(self) -> None:
        # Connection is in autocommit mode; commit is a no-op compatibility hook.
        return None

    async def close(self) -> None:
        await asyncio.to_thread(self._connection.close)


class PostgresJobQueue(SQLiteJobQueue):
    """PostgreSQL-backed durable queue sharing the SQLite queue contract.

    Uses row-level locking (``FOR UPDATE SKIP LOCKED``) so multiple worker
    processes can atomically claim distinct jobs, plus lease/fencing columns and
    shared cache/state semantics. PostgreSQL remains optional; SQLite is the
    default standalone queue.
    """

    def __init__(
        self,
        config: Any,
        default_max_retries: int = 3,
        retry_backoff_seconds: float = 5.0,
        max_backoff_seconds: float = 300.0,
        max_pending_jobs: int = 0,
    ) -> None:
        super().__init__(
            db_path="postgresql",
            default_max_retries=default_max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
            max_backoff_seconds=max_backoff_seconds,
            max_pending_jobs=max_pending_jobs,
        )
        self._config = config

    def _connect_kwargs(self) -> dict[str, Any]:
        return {
            "host": str(getattr(self._config, "postgres_host", "localhost")),
            "port": int(getattr(self._config, "postgres_port", 5432)),
            "dbname": str(getattr(self._config, "postgres_db", "hippocampai")),
            "user": str(getattr(self._config, "postgres_user", "hippocampai")),
            "password": str(getattr(self._config, "postgres_password", "")),
            "connect_timeout": 5,
        }

    async def connect(self) -> None:
        if self._conn is not None:
            return
        import psycopg2
        import psycopg2.extras

        connection = await asyncio.to_thread(psycopg2.connect, **self._connect_kwargs())
        connection.autocommit = True
        connection.cursor_factory = psycopg2.extras.RealDictCursor
        raw = connection.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        statements = [
            """
            CREATE TABLE IF NOT EXISTS background_jobs (
                id TEXT PRIMARY KEY,
                job_key TEXT UNIQUE,
                job_type TEXT NOT NULL,
                payload TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'pending',
                priority INTEGER NOT NULL DEFAULT 0,
                run_at TEXT NOT NULL,
                interval_seconds INTEGER NOT NULL DEFAULT 0,
                attempts INTEGER NOT NULL DEFAULT 0,
                max_retries INTEGER NOT NULL DEFAULT 3,
                enabled INTEGER NOT NULL DEFAULT 1,
                result TEXT,
                last_error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                started_at TEXT,
                completed_at TEXT,
                lease_owner TEXT,
                lease_expires_at TEXT,
                fencing_token INTEGER NOT NULL DEFAULT 0
            )
            """,
            """
            ALTER TABLE background_jobs ADD COLUMN IF NOT EXISTS lease_owner TEXT
            """,
            """
            ALTER TABLE background_jobs ADD COLUMN IF NOT EXISTS lease_expires_at TEXT
            """,
            """
            ALTER TABLE background_jobs ADD COLUMN IF NOT EXISTS fencing_token INTEGER NOT NULL DEFAULT 0
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_background_jobs_due
                ON background_jobs(status, enabled, run_at)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_background_jobs_key
                ON background_jobs(job_key)
            """,
        ]

        def _setup() -> None:
            try:
                for statement in statements:
                    raw.execute(statement)
            finally:
                raw.close()

        try:
            await asyncio.to_thread(_setup)
        except Exception:
            await asyncio.to_thread(connection.close)
            raise
        self._conn = _AsyncPgConnection(connection)
        self._pg_connection = connection

    async def _ensure_connected(self) -> None:
        if self._conn is None:
            await self.connect()
        if self._conn is None:
            raise RuntimeError("PostgresJobQueue is not connected")

    async def claim_next(
        self,
        now: Optional[datetime] = None,
        *,
        worker_id: Optional[str] = None,
        lease_seconds: float = 300.0,
    ) -> Optional[JobRecord]:
        """Atomically claim one due job across processes using SKIP LOCKED."""
        async with self._lock:
            await self._ensure_connected()
            current = now or _utcnow()
            now_iso = _iso(current)
            lease_until = current + timedelta(seconds=max(1.0, float(lease_seconds)))
            row = await self._fetch_one(
                """
                UPDATE background_jobs
                SET status = 'running', attempts = attempts + 1,
                    started_at = ?, completed_at = NULL, updated_at = ?,
                    lease_owner = ?, lease_expires_at = ?,
                    fencing_token = COALESCE(fencing_token, 0) + 1
                WHERE id = (
                    SELECT id FROM background_jobs
                    WHERE status = 'pending' AND enabled = 1 AND run_at <= ?
                    ORDER BY priority DESC, run_at ASC, created_at ASC
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1
                )
                RETURNING *
                """,
                (
                    now_iso,
                    now_iso,
                    worker_id or "worker",
                    _iso(lease_until),
                    now_iso,
                ),
            )
            await self._conn.commit()
            if row is None:
                return None
            return self._row_to_job(row)

    async def scrub_memory(self, memory_id: str, *, needle: Optional[str] = None) -> int:
        """Scrub hard-forgotten memory references from PostgreSQL job payloads."""
        async with self._lock:
            await self._ensure_connected()
            cursor = await self._conn.execute(
                "SELECT id, payload, result, status FROM background_jobs"
            )
            rows = await cursor.fetchall()
            scrubbed = 0
            now = _iso(_utcnow())
            for row in rows:
                blob = f"{row.get('payload') or ''} {row.get('result') or ''}"
                if memory_id not in blob and (not needle or needle not in blob):
                    continue
                redacted = json.dumps(
                    {"redacted": True, "reason": "hard_forgotten", "memory_id": memory_id}
                )
                new_status = (
                    "cancelled" if row.get("status") in {"pending", "running"} else row["status"]
                )
                await self._conn.execute(
                    "UPDATE background_jobs SET payload = ?, result = NULL, "
                    "last_error = ?, status = ?, updated_at = ?, "
                    "lease_owner = NULL, lease_expires_at = NULL WHERE id = ?",
                    (redacted, "content_scrubbed", new_status, now, row["id"]),
                )
                scrubbed += 1
            await self._conn.commit()
            return scrubbed

    async def stats(self) -> dict[str, Any]:
        data = await super().stats()
        data["backend"] = "postgres"
        data["db_path"] = "postgresql"
        return data
