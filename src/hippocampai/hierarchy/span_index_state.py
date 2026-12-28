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
    index_schema_version INTEGER NOT NULL DEFAULT 1,
    published_generation INTEGER NOT NULL DEFAULT 0,
    generation_counter INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    last_sync_at TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, collection, backend)
);
CREATE INDEX IF NOT EXISTS idx_span_sync_state_backend
    ON span_sync_state(backend, span_collection);

CREATE TABLE IF NOT EXISTS span_rebuild_jobs (
    user_id TEXT NOT NULL,
    collection TEXT NOT NULL,
    backend TEXT NOT NULL DEFAULT 'qdrant',
    generation INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    owner TEXT,
    fencing_token INTEGER NOT NULL DEFAULT 0,
    cursor TEXT,
    processed_docs INTEGER NOT NULL DEFAULT 0,
    processed_spans INTEGER NOT NULL DEFAULT 0,
    total_docs INTEGER,
    last_error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, collection, backend)
);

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
        # Additive migration for durable span-index databases created before
        # generation-aware rebuild/staleness tracking was introduced.
        self._ensure_columns(
            "span_sync_state",
            {
                "index_schema_version": "INTEGER NOT NULL DEFAULT 1",
                "published_generation": "INTEGER NOT NULL DEFAULT 0",
                "generation_counter": "INTEGER NOT NULL DEFAULT 0",
                "last_error": "TEXT",
                "last_sync_at": "TEXT",
            },
        )
        self._conn.commit()
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass

    def _ensure_columns(self, table: str, columns: dict[str, str]) -> None:
        existing = {
            str(row["name"])
            for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        for name, definition in columns.items():
            if name not in existing:
                self._conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN {name} {definition}"
                )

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
            "index_schema_version": int(row["index_schema_version"] or 1),
            "published_generation": int(row["published_generation"] or 0),
            "generation_counter": int(row["generation_counter"] or 0),
            "last_error": row["last_error"],
            "last_sync_at": row["last_sync_at"],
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
        schema_version: int = 1,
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
                            dimension, applied_version, initialized, fencing_token,
                            index_schema_version, published_generation, generation_counter,
                            updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, 0, 0, 0, ?, 0, 0, ?)
                        """,
                        (
                            user_id,
                            collection,
                            backend,
                            span_collection,
                            model_id,
                            int(dimension),
                            int(schema_version),
                            now,
                        ),
                    )
                else:
                    existing = self._state_row(row)
                    same = (
                        existing["span_collection"] == span_collection
                        and existing["model_id"] == model_id
                        and existing["dimension"] == int(dimension)
                        and int(existing.get("index_schema_version") or 1)
                        == int(schema_version)
                    )
                    if not same:
                        changed = True
                        previous = existing
                        self._conn.execute(
                            """
                            UPDATE span_sync_state
                            SET span_collection = ?, model_id = ?, dimension = ?,
                                index_schema_version = ?, applied_version = 0,
                                initialized = 0, published_generation = 0,
                                generation_counter = 0, lease_owner = NULL,
                                lease_expires_at = NULL, fencing_token = fencing_token + 1,
                                updated_at = ?
                            WHERE user_id = ? AND collection = ? AND backend = ?
                            """,
                            (
                                span_collection,
                                model_id,
                                int(dimension),
                                int(schema_version),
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
        schema_version: Optional[int] = None,
    ) -> dict[str, Any]:
        state = self.get_scope_state(user_id, collection, backend=backend)
        if state is None:
            raise SpanIndexModelMismatch(
                f"No span index state registered for {user_id}/{collection}"
            )
        schema_ok = schema_version is None or (
            int(state.get("index_schema_version") or 1) == int(schema_version)
        )
        if (
            state["span_collection"] != span_collection
            or state["model_id"] != model_id
            or state["dimension"] != int(dimension)
            or not schema_ok
        ):
            raise SpanIndexModelMismatch(
                "Span index signature mismatch for "
                f"{user_id}/{collection}: stored="
                f"{state['model_id']}/{state['dimension']}/{state['span_collection']}"
                f"/v{state.get('index_schema_version')} "
                f"requested={model_id}/{int(dimension)}/{span_collection}"
                f"/v{schema_version if schema_version is not None else state.get('index_schema_version')}"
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

    # ------------------------------------------------------------------
    # Rebuild generations / progress / publication
    # ------------------------------------------------------------------

    @staticmethod
    def _rebuild_row(row: Any) -> dict[str, Any]:
        return {
            "user_id": str(row["user_id"]),
            "collection": str(row["collection"]),
            "backend": str(row["backend"]),
            "generation": int(row["generation"]),
            "status": str(row["status"]),
            "owner": row["owner"],
            "fencing_token": int(row["fencing_token"] or 0),
            "cursor": row["cursor"],
            "processed_docs": int(row["processed_docs"] or 0),
            "processed_spans": int(row["processed_spans"] or 0),
            "total_docs": int(row["total_docs"]) if row["total_docs"] is not None else None,
            "last_error": row["last_error"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_rebuild_job(
        self,
        user_id: str,
        collection: str,
        *,
        backend: str = "qdrant",
    ) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM span_rebuild_jobs WHERE user_id = ? AND collection = ? AND backend = ?",
                (user_id, collection, backend),
            ).fetchone()
            return self._rebuild_row(row) if row is not None else None

    def _validate_lease_tx(
        self,
        row: Any,
        *,
        owner: Optional[str],
        fencing_token: Optional[int],
        now: datetime,
    ) -> None:
        if owner is not None or fencing_token is not None:
            if (
                row["lease_owner"] != owner
                or int(row["fencing_token"] or 0) != int(fencing_token or 0)
            ):
                raise SpanIndexStateConflict("Stale span index lease/fencing token")
            if _due(row["lease_expires_at"], now):
                raise SpanIndexStateConflict("Span index lease expired")

    def begin_rebuild_generation(
        self,
        user_id: str,
        collection: str,
        *,
        owner: str,
        fencing_token: int,
        backend: str = "qdrant",
        generation: Optional[int] = None,
    ) -> int:
        """Allocate a fresh unpublished generation while the old one stays visible."""
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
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
                self._validate_lease_tx(
                    row, owner=owner, fencing_token=fencing_token, now=now
                )
                current_generation = int(row["generation_counter"] or 0)
                requested_generation = (
                    int(generation) if generation is not None else current_generation + 1
                )
                if generation is not None:
                    if requested_generation < current_generation:
                        raise SpanIndexStateConflict(
                            f"Span rebuild generation {requested_generation} is behind "
                            f"{current_generation} for {user_id}/{collection}"
                        )
                elif requested_generation <= current_generation:
                    raise SpanIndexStateConflict(
                        f"Span rebuild generation {requested_generation} must advance past "
                        f"{current_generation} for {user_id}/{collection}"
                    )
                generation = requested_generation
                self._conn.execute(
                    "UPDATE span_sync_state SET generation_counter = ?, updated_at = ? "
                    "WHERE user_id = ? AND collection = ? AND backend = ?",
                    (generation, now_iso, user_id, collection, backend),
                )
                self._conn.execute(
                    "UPDATE span_rebuild_jobs SET status = 'superseded', updated_at = ? "
                    "WHERE user_id = ? AND collection = ? AND backend = ?",
                    (now_iso, user_id, collection, backend),
                )
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO span_rebuild_jobs (
                        user_id, collection, backend, generation, status, owner,
                        fencing_token, cursor, processed_docs, processed_spans,
                        total_docs, last_error, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'running', ?, ?, NULL, 0, 0, NULL, NULL, ?, ?)
                    """,
                    (
                        user_id,
                        collection,
                        backend,
                        generation,
                        owner,
                        int(fencing_token),
                        now_iso,
                        now_iso,
                    ),
                )
                self._conn.commit()
                return generation
            except Exception:
                self._conn.rollback()
                raise

    def claim_rebuild_job(
        self,
        user_id: str,
        collection: str,
        *,
        owner: str,
        fencing_token: int,
        backend: str = "qdrant",
    ) -> Optional[dict[str, Any]]:
        """Resume an unpublished rebuild job with the caller's active lease."""
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                state_row = self._conn.execute(
                    "SELECT * FROM span_sync_state WHERE user_id = ? AND collection = ? AND backend = ?",
                    (user_id, collection, backend),
                ).fetchone()
                if state_row is None:
                    raise SpanIndexStateConflict(
                        f"Span index scope {user_id}/{collection} is not registered"
                    )
                self._validate_lease_tx(
                    state_row, owner=owner, fencing_token=fencing_token, now=now
                )
                job_row = self._conn.execute(
                    "SELECT * FROM span_rebuild_jobs WHERE user_id = ? AND collection = ? AND backend = ?",
                    (user_id, collection, backend),
                ).fetchone()
                if job_row is None:
                    self._conn.commit()
                    return None
                job = self._rebuild_row(job_row)
                if (
                    job["status"] in {"completed", "cancelled", "superseded"}
                    or job["generation"] == int(state_row["published_generation"] or 0)
                    and bool(state_row["initialized"])
                ):
                    self._conn.commit()
                    return None
                self._conn.execute(
                    """
                    UPDATE span_rebuild_jobs
                    SET status = 'running', owner = ?, fencing_token = ?, updated_at = ?
                    WHERE user_id = ? AND collection = ? AND backend = ?
                    """,
                    (owner, int(fencing_token), now_iso, user_id, collection, backend),
                )
                self._conn.execute(
                    """
                    UPDATE span_sync_state
                    SET lease_expires_at = lease_expires_at, last_error = NULL, updated_at = ?
                    WHERE user_id = ? AND collection = ? AND backend = ?
                    """,
                    (now_iso, user_id, collection, backend),
                )
                self._conn.commit()
                updated = self._conn.execute(
                    "SELECT * FROM span_rebuild_jobs WHERE user_id = ? AND collection = ? AND backend = ?",
                    (user_id, collection, backend),
                ).fetchone()
                return self._rebuild_row(updated)
            except Exception:
                self._conn.rollback()
                raise

    def renew_scope_lease(
        self,
        user_id: str,
        collection: str,
        *,
        owner: str,
        fencing_token: int,
        lease_seconds: float = 30.0,
        backend: str = "qdrant",
    ) -> bool:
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
                self._validate_lease_tx(
                    row, owner=owner, fencing_token=fencing_token, now=now
                )
                self._conn.execute(
                    """
                    UPDATE span_sync_state
                    SET lease_expires_at = ?, updated_at = ?
                    WHERE user_id = ? AND collection = ? AND backend = ?
                    """,
                    (expiry.isoformat(), now.isoformat(), user_id, collection, backend),
                )
                self._conn.commit()
                return True
            except Exception:
                self._conn.rollback()
                raise

    def update_rebuild_progress(
        self,
        user_id: str,
        collection: str,
        *,
        owner: str,
        fencing_token: int,
        generation: int,
        cursor: Optional[str],
        processed_docs: int,
        processed_spans: int,
        total_docs: Optional[int] = None,
        lease_seconds: float = 30.0,
        backend: str = "qdrant",
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        expiry = now + timedelta(seconds=max(0.001, float(lease_seconds)))
        now_iso = now.isoformat()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                state_row = self._conn.execute(
                    "SELECT * FROM span_sync_state WHERE user_id = ? AND collection = ? AND backend = ?",
                    (user_id, collection, backend),
                ).fetchone()
                if state_row is None:
                    raise SpanIndexStateConflict(
                        f"Span index scope {user_id}/{collection} is not registered"
                    )
                self._validate_lease_tx(
                    state_row, owner=owner, fencing_token=fencing_token, now=now
                )
                job_row = self._conn.execute(
                    "SELECT * FROM span_rebuild_jobs WHERE user_id = ? AND collection = ? AND backend = ?",
                    (user_id, collection, backend),
                ).fetchone()
                if job_row is None or int(job_row["generation"]) != int(generation):
                    raise SpanIndexStateConflict(
                        f"Span rebuild generation {generation} is no longer active for "
                        f"{user_id}/{collection}"
                    )
                if job_row["owner"] != owner or int(job_row["fencing_token"] or 0) != int(
                    fencing_token
                ):
                    raise SpanIndexStateConflict(
                        f"Stale span rebuild owner/fencing token for {user_id}/{collection}"
                    )
                if str(job_row["status"]) not in {"running", "paused"}:
                    raise SpanIndexStateConflict(
                        f"Span rebuild for {user_id}/{collection} is {job_row['status']}"
                    )
                self._conn.execute(
                    """
                    UPDATE span_rebuild_jobs
                    SET cursor = ?, processed_docs = ?, processed_spans = ?,
                        total_docs = COALESCE(?, total_docs), updated_at = ?
                    WHERE user_id = ? AND collection = ? AND backend = ?
                    """,
                    (
                        cursor,
                        max(0, int(processed_docs)),
                        max(0, int(processed_spans)),
                        int(total_docs) if total_docs is not None else None,
                        now_iso,
                        user_id,
                        collection,
                        backend,
                    ),
                )
                self._conn.execute(
                    """
                    UPDATE span_sync_state
                    SET lease_expires_at = ?, last_sync_at = ?, last_error = NULL, updated_at = ?
                    WHERE user_id = ? AND collection = ? AND backend = ?
                    """,
                    (expiry.isoformat(), now_iso, now_iso, user_id, collection, backend),
                )
                self._conn.commit()
                updated = self._conn.execute(
                    "SELECT * FROM span_rebuild_jobs WHERE user_id = ? AND collection = ? AND backend = ?",
                    (user_id, collection, backend),
                ).fetchone()
                return self._rebuild_row(updated)
            except Exception:
                self._conn.rollback()
                raise

    def set_rebuild_control(
        self,
        user_id: str,
        collection: str,
        action: str,
        *,
        backend: str = "qdrant",
    ) -> bool:
        """Operator pause/cancel control checked cooperatively by rebuild workers."""
        if action not in {"pause", "cancel"}:
            raise ValueError("action must be 'pause' or 'cancel'")
        status = "paused" if action == "pause" else "cancelled"
        now = _now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = self._conn.execute(
                    """
                    UPDATE span_rebuild_jobs SET status = ?, updated_at = ?
                    WHERE user_id = ? AND collection = ? AND backend = ?
                      AND status IN ('running', 'paused', 'failed')
                    """,
                    (status, now, user_id, collection, backend),
                )
                self._conn.commit()
                return cursor.rowcount > 0
            except Exception:
                self._conn.rollback()
                raise

    def mark_rebuild_failed(
        self,
        user_id: str,
        collection: str,
        *,
        owner: Optional[str],
        fencing_token: int,
        generation: int,
        error: str,
        backend: str = "qdrant",
    ) -> bool:
        now = _now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                state_row = self._conn.execute(
                    "SELECT * FROM span_sync_state WHERE user_id = ? AND collection = ? AND backend = ?",
                    (user_id, collection, backend),
                ).fetchone()
                if state_row is None:
                    self._conn.rollback()
                    return False
                # A stale worker must not clobber a newer failed/active job.
                if owner is not None and (
                    state_row["lease_owner"] != owner
                    or int(state_row["fencing_token"] or 0) != int(fencing_token)
                ):
                    self._conn.rollback()
                    return False
                cursor = self._conn.execute(
                    """
                    UPDATE span_rebuild_jobs
                    SET status = 'failed', last_error = ?, updated_at = ?
                    WHERE user_id = ? AND collection = ? AND backend = ?
                      AND generation = ? AND status IN ('running', 'paused')
                    """,
                    (str(error)[:2000], now, user_id, collection, backend, int(generation)),
                )
                self._conn.execute(
                    "UPDATE span_sync_state SET last_error = ?, updated_at = ? "
                    "WHERE user_id = ? AND collection = ? AND backend = ?",
                    (str(error)[:2000], now, user_id, collection, backend),
                )
                self._conn.commit()
                return cursor.rowcount > 0
            except Exception:
                self._conn.rollback()
                raise

    def publish_rebuild_generation(
        self,
        user_id: str,
        collection: str,
        *,
        owner: str,
        fencing_token: int,
        generation: int,
        applied_version: int,
        backend: str = "qdrant",
    ) -> dict[str, Any]:
        """CAS-publish a completed rebuild generation and advance the checkpoint."""
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        target_version = max(0, int(applied_version))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                state_row = self._conn.execute(
                    "SELECT * FROM span_sync_state WHERE user_id = ? AND collection = ? AND backend = ?",
                    (user_id, collection, backend),
                ).fetchone()
                if state_row is None:
                    raise SpanIndexStateConflict(
                        f"Span index scope {user_id}/{collection} is not registered"
                    )
                self._validate_lease_tx(
                    state_row, owner=owner, fencing_token=fencing_token, now=now
                )
                job_row = self._conn.execute(
                    "SELECT * FROM span_rebuild_jobs WHERE user_id = ? AND collection = ? AND backend = ?",
                    (user_id, collection, backend),
                ).fetchone()
                if job_row is None or int(job_row["generation"]) != int(generation):
                    raise SpanIndexStateConflict(
                        f"Span rebuild generation {generation} is not active for "
                        f"{user_id}/{collection}"
                    )
                if str(job_row["status"]) != "running":
                    raise SpanIndexStateConflict(
                        f"Span rebuild for {user_id}/{collection} is {job_row['status']}"
                    )
                if job_row["owner"] != owner or int(job_row["fencing_token"] or 0) != int(
                    fencing_token
                ):
                    raise SpanIndexStateConflict(
                        f"Stale span rebuild owner/fencing token for {user_id}/{collection}"
                    )
                previous_generation = int(state_row["published_generation"] or 0)
                if int(generation) <= previous_generation and bool(state_row["initialized"]):
                    raise SpanIndexStateConflict(
                        f"Span rebuild generation {generation} <= published "
                        f"{previous_generation} for {user_id}/{collection}"
                    )
                self._conn.execute(
                    """
                    UPDATE span_sync_state
                    SET published_generation = ?, applied_version = ?, initialized = 1,
                        lease_owner = NULL, lease_expires_at = NULL, last_error = NULL,
                        last_sync_at = ?, updated_at = ?
                    WHERE user_id = ? AND collection = ? AND backend = ?
                    """,
                    (
                        int(generation),
                        target_version,
                        now_iso,
                        now_iso,
                        user_id,
                        collection,
                        backend,
                    ),
                )
                self._conn.execute(
                    """
                    UPDATE span_rebuild_jobs
                    SET status = 'completed', cursor = NULL, updated_at = ?
                    WHERE user_id = ? AND collection = ? AND backend = ?
                    """,
                    (now_iso, user_id, collection, backend),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        updated = self.get_scope_state(user_id, collection, backend=backend)
        assert updated is not None
        return {
            **updated,
            "previous_generation": previous_generation,
            "published_generation": int(generation),
        }

    def mark_scope_error(
        self,
        user_id: str,
        collection: str,
        error: str,
        *,
        backend: str = "qdrant",
    ) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE span_sync_state SET last_error = ?, updated_at = ? "
                "WHERE user_id = ? AND collection = ? AND backend = ?",
                (str(error)[:2000], _now_iso(), user_id, collection, backend),
            )
            self._conn.commit()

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
                        SET applied_version = 0, initialized = 0,
                            published_generation = 0, updated_at = ?
                        WHERE user_id = ? AND collection = ? AND backend = ?
                        """,
                        (now.isoformat(), user_id, collection, backend),
                    )
                else:
                    self._conn.execute(
                        """
                        UPDATE span_sync_state
                        SET applied_version = 0, initialized = 0,
                            published_generation = 0, lease_owner = NULL,
                            lease_expires_at = NULL, fencing_token = fencing_token + 1,
                            updated_at = ?
                        WHERE user_id = ? AND collection = ? AND backend = ?
                        """,
                        (_now_iso(), user_id, collection, backend),
                    )
                self._conn.execute(
                    "DELETE FROM span_rebuild_jobs WHERE user_id = ? AND collection = ? AND backend = ?",
                    (user_id, collection, backend),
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
                SET applied_version = 0, initialized = 0, published_generation = 0,
                    lease_owner = NULL, lease_expires_at = NULL,
                    fencing_token = fencing_token + 1, updated_at = ?
                WHERE backend = ? AND span_collection = ?
                """,
                (_now_iso(), backend, span_collection),
            )
            self._conn.execute(
                "UPDATE span_rebuild_jobs SET status = 'superseded', updated_at = ? "
                "WHERE backend = ?",
                (_now_iso(), backend),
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

    def enqueue_outbox_batch(
        self,
        entries: list[dict[str, Any]],
        *,
        max_attempts: int = 5,
    ) -> list[str]:
        """Enqueue many durable span intents in one SQLite transaction.

        Preserves one operation id per input entry and supersedes older pending
        intents for the same memory so retried batch writes remain idempotent.
        """
        if not entries:
            return []
        now = _now_iso()
        operation_ids: list[str] = []
        rows: list[tuple[Any, ...]] = []
        supersede: list[tuple[str, str, str, str]] = []
        for entry in entries:
            user_id = str(entry["user_id"])
            collection = str(entry["collection"])
            memory_id = str(entry["memory_id"])
            action = str(entry.get("action") or "upsert")
            if action not in {"upsert", "delete"}:
                raise ValueError(f"Unsupported span outbox action: {action}")
            operation_id = str(entry.get("operation_id") or uuid.uuid4())
            operation_ids.append(operation_id)
            supersede.append((now, user_id, collection, memory_id))
            rows.append(
                (
                    operation_id,
                    user_id,
                    collection,
                    memory_id,
                    action,
                    max(1, int(entry.get("max_attempts") or max_attempts)),
                    json.dumps(entry.get("metadata") or {}, default=str),
                    now,
                    now,
                )
            )
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                # Deduplicate supersede statements by scope/memory while keeping
                # order deterministic; one statement per scope/memory is enough
                # even when a batch contains repeated writes to the same id.
                for item in dict.fromkeys(supersede):
                    self._conn.execute(
                        """
                        UPDATE span_index_outbox
                        SET status = 'superseded', updated_at = ?, lease_owner = NULL,
                            lease_expires_at = NULL
                        WHERE user_id = ? AND collection = ? AND memory_id = ?
                          AND status = 'pending'
                        """,
                        item,
                    )
                self._conn.executemany(
                    """
                    INSERT INTO span_index_outbox (
                        operation_id, user_id, collection, memory_id, action, status,
                        attempts, max_attempts, metadata, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 'pending', 0, ?, ?, ?, ?)
                    """,
                    rows,
                )
                self._conn.commit()
                return operation_ids
            except Exception:
                self._conn.rollback()
                raise

    def complete_unleased_outbox_batch(self, operation_ids: list[str]) -> list[str]:
        """Complete many immediately-attempted pending rows in one transaction.

        Returns only operation ids that were actually pending and transitioned
        to ``completed`` so callers never record already-superseded or missing
        intents as applied.
        """
        ids = [str(item) for item in operation_ids if item]
        if not ids:
            return []
        now = _now_iso()
        completed: list[str] = []
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for start in range(0, len(ids), 400):
                    chunk = ids[start : start + 400]
                    placeholders = ",".join("?" for _ in chunk)
                    rows = self._conn.execute(
                        f"""
                        SELECT operation_id FROM span_index_outbox
                        WHERE operation_id IN ({placeholders}) AND status = 'pending'
                        """,
                        tuple(chunk),
                    ).fetchall()
                    if not rows:
                        continue
                    done_ids = [str(row["operation_id"]) for row in rows]
                    placeholders_done = ",".join("?" for _ in done_ids)
                    cursor = self._conn.execute(
                        f"""
                        UPDATE span_index_outbox
                        SET status = 'completed', attempts = attempts + 1,
                            completed_at = ?, updated_at = ?, last_error = NULL,
                            lease_owner = NULL, lease_expires_at = NULL
                        WHERE operation_id IN ({placeholders_done}) AND status = 'pending'
                        """,
                        (now, now, *done_ids),
                    )
                    if int(cursor.rowcount or 0) == len(done_ids):
                        completed.extend(done_ids)
                    else:
                        # A concurrent writer changed state between select/update;
                        # read authoritative completed rows for this chunk.
                        verified = self._conn.execute(
                            f"""
                            SELECT operation_id FROM span_index_outbox
                            WHERE operation_id IN ({placeholders_done})
                              AND status = 'completed' AND updated_at = ?
                            """,
                            (*done_ids, now),
                        ).fetchall()
                        completed.extend(str(row["operation_id"]) for row in verified)
                self._conn.commit()
                return completed
            except Exception:
                self._conn.rollback()
                raise

    def fail_unleased_outbox_batch(
        self,
        operation_ids: list[str],
        error: str,
        *,
        retry: bool = True,
    ) -> dict[str, int]:
        """Record failures for many immediate outbox attempts in one transaction.

        Superseded/completed rows are never resurrected into retryable state: a
        late failure from an older intent must not overwrite a newer write or
        deletion that already superseded it.
        """
        ids = [str(item) for item in operation_ids if item]
        counts = {"pending": 0, "failed": 0, "other": 0}
        if not ids:
            return counts
        now = _now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for start in range(0, len(ids), 400):
                    chunk = ids[start : start + 400]
                    placeholders = ",".join("?" for _ in chunk)
                    rows = self._conn.execute(
                        f"SELECT * FROM span_index_outbox WHERE operation_id IN ({placeholders})",
                        tuple(chunk),
                    ).fetchall()
                    for row in rows:
                        if row["status"] != "pending":
                            counts["other"] += 1
                            continue
                        attempts = int(row["attempts"] or 0) + 1
                        exhausted = not retry or attempts >= int(row["max_attempts"] or 5)
                        status = "failed" if exhausted else "pending"
                        self._conn.execute(
                            """
                            UPDATE span_index_outbox
                            SET status = ?, attempts = ?, last_error = ?, updated_at = ?,
                                lease_owner = NULL, lease_expires_at = NULL
                            WHERE operation_id = ? AND status = 'pending'
                            """,
                            (status, attempts, str(error)[:2000], now, row["operation_id"]),
                        )
                        counts[status] += 1
                self._conn.commit()
                return counts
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
                if row is None:
                    self._conn.rollback()
                    return "missing"
                if row["status"] != "pending":
                    self._conn.rollback()
                    return str(row["status"])
                attempts = int(row["attempts"] or 0) + 1
                exhausted = not retry or attempts >= int(row["max_attempts"] or 5)
                status = "failed" if exhausted else "pending"
                self._conn.execute(
                    """
                    UPDATE span_index_outbox
                    SET status = ?, attempts = ?, last_error = ?, updated_at = ?,
                        lease_owner = NULL, lease_expires_at = NULL
                    WHERE operation_id = ? AND status = 'pending'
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
                self._conn.execute(
                    "DELETE FROM span_rebuild_jobs WHERE user_id = ?", (user_id,)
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
                self._conn.execute(
                    "DELETE FROM span_rebuild_jobs WHERE user_id = ? AND collection = ?",
                    (user_id, collection),
                )
            self._conn.commit()
            return int(cursor.rowcount or 0)
