"""Durable JSON state storage for feedback, TMS beliefs and retention policies."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS lifecycle_state (
    namespace TEXT NOT NULL,
    key TEXT NOT NULL,
    user_id TEXT,
    payload TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (namespace, key)
);
CREATE INDEX IF NOT EXISTS idx_lifecycle_state_user
    ON lifecycle_state(namespace, user_id);
"""


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


class LifecycleStateStore:
    """SQLite-backed durable state for SDK lifecycle managers.

    Stores versioned JSON documents by namespace/key; auth metadata migration
    ``0003`` creates the same table in production databases. The store
    auto-creates the table for standalone SDK users.
    """

    def __init__(self, db_path: str = "data/hippocampai_auth.db") -> None:
        self.db_path = os.path.expanduser(str(db_path))
        if self.db_path == ":memory:":
            raise ValueError("LifecycleStateStore requires a file-backed SQLite path")
        self._ensure_schema()

    @contextmanager
    def _connect(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=5000")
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

    def put(
        self,
        namespace: str,
        key: str,
        payload: dict[str, Any],
        *,
        user_id: Optional[str] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO lifecycle_state (namespace, key, user_id, payload, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(namespace, key) DO UPDATE SET
                    user_id = excluded.user_id,
                    payload = excluded.payload,
                    updated_at = excluded.updated_at
                """,
                (
                    namespace,
                    key,
                    user_id,
                    json.dumps(payload, default=str),
                    _iso(datetime.now(timezone.utc)),
                ),
            )

    def update(
        self,
        namespace: str,
        key: str,
        mutator: Callable[[Optional[dict[str, Any]]], dict[str, Any]],
        *,
        user_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Atomically apply *mutator* to one JSON document in a write transaction."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT payload, user_id FROM lifecycle_state WHERE namespace = ? AND key = ?",
                (namespace, key),
            ).fetchone()
            existing: Optional[dict[str, Any]] = None
            if row is not None:
                value = row["payload"]
                if isinstance(value, dict):
                    existing = value
                elif isinstance(value, str):
                    try:
                        parsed = json.loads(value)
                    except (TypeError, ValueError):
                        parsed = None
                    existing = parsed if isinstance(parsed, dict) else None
            updated = mutator(existing)
            resolved_user = (
                user_id if user_id is not None else (row["user_id"] if row is not None else None)
            )
            conn.execute(
                """
                INSERT INTO lifecycle_state (namespace, key, user_id, payload, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(namespace, key) DO UPDATE SET
                    user_id = excluded.user_id,
                    payload = excluded.payload,
                    updated_at = excluded.updated_at
                """,
                (
                    namespace,
                    key,
                    resolved_user,
                    json.dumps(updated, default=str),
                    _iso(datetime.now(timezone.utc)),
                ),
            )
            conn.commit()
            return updated

    def get(self, namespace: str, key: str) -> Optional[dict[str, Any]]:
        with self._connect(write=False) as conn:
            row = conn.execute(
                "SELECT payload FROM lifecycle_state WHERE namespace = ? AND key = ?",
                (namespace, key),
            ).fetchone()
            if row is None:
                return None
            value = row["payload"]
            if isinstance(value, dict):
                return value
            if not isinstance(value, str):
                return None
            try:
                parsed = json.loads(value)
            except (TypeError, ValueError):
                return None
            return parsed if isinstance(parsed, dict) else None

    def get_many(self, namespace: str, keys: list[str]) -> dict[str, dict[str, Any]]:
        """Fetch many JSON documents in one connection (bounded parameter chunks)."""
        unique = [str(key) for key in dict.fromkeys(keys)]
        if not unique:
            return {}
        result: dict[str, dict[str, Any]] = {}
        with self._connect(write=False) as conn:
            for start in range(0, len(unique), 400):
                chunk = unique[start : start + 400]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT key, payload FROM lifecycle_state WHERE namespace = ? AND key IN ({placeholders})",
                    (namespace, *chunk),
                ).fetchall()
                for row in rows:
                    value = row["payload"]
                    if isinstance(value, dict):
                        result[str(row["key"])] = value
                        continue
                    if not isinstance(value, str):
                        continue
                    try:
                        parsed = json.loads(value)
                    except (TypeError, ValueError):
                        continue
                    if isinstance(parsed, dict):
                        result[str(row["key"])] = parsed
        return result

    def list(self, namespace: str, *, user_id: Optional[str] = None) -> dict[str, dict[str, Any]]:
        with self._connect(write=False) as conn:
            if user_id is None:
                rows = conn.execute(
                    "SELECT key, payload FROM lifecycle_state WHERE namespace = ?", (namespace,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT key, payload FROM lifecycle_state WHERE namespace = ? AND user_id = ?",
                    (namespace, user_id),
                ).fetchall()
            result: dict[str, dict[str, Any]] = {}
            for row in rows:
                value = row["payload"]
                if isinstance(value, dict):
                    result[str(row["key"])] = value
                    continue
                if not isinstance(value, str):
                    continue
                try:
                    parsed = json.loads(value)
                except (TypeError, ValueError):
                    continue
                if isinstance(parsed, dict):
                    result[str(row["key"])] = parsed
            return result

    def delete(self, namespace: str, key: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM lifecycle_state WHERE namespace = ? AND key = ?",
                (namespace, key),
            )
            return bool(cursor.rowcount)

    def delete_user(self, namespace: str, user_id: str) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM lifecycle_state WHERE namespace = ? AND user_id = ?",
                (namespace, user_id),
            )
            return int(cursor.rowcount or 0)

    def delete_all_user_state(self, user_id: str) -> int:
        """Erase every lifecycle-state row owned by *user_id* across namespaces."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM lifecycle_state WHERE user_id = ?", (user_id,)
            )
            return int(cursor.rowcount or 0)

    def find_content_references(
        self,
        needle: str,
        *,
        namespace: Optional[str] = None,
        user_id: Optional[str] = None,
        memory_id: Optional[str] = None,
    ) -> int:
        """Count lifecycle JSON documents whose payload contains *needle*.

        When ``memory_id`` is supplied, only records belonging to that memory
        (key match or JSON ``memory_id`` field) are counted so a second live
        memory with identical text cannot cause false-positive hard-forget
        verification failures.
        """
        escaped = str(needle).replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{escaped}%"
        clauses = ["payload LIKE ? ESCAPE '\\'"]
        params: list[Any] = [pattern]
        if namespace is not None:
            clauses.append("namespace = ?")
            params.append(namespace)
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if memory_id is not None:
            clauses.append("(key = ? OR payload LIKE ? ESCAPE '\\')")
            params.extend([memory_id, f'%"memory_id"%{escaped}%'])
        with self._connect(write=False) as conn:
            rows = conn.execute(
                f"SELECT key, payload FROM lifecycle_state WHERE {' AND '.join(clauses)}",
                tuple(params),
            ).fetchall()
        if memory_id is None:
            return len(rows)
        matched = 0
        for row in rows:
            if str(row["key"]) == str(memory_id):
                matched += 1
                continue
            value = row["payload"]
            try:
                parsed = json.loads(value) if isinstance(value, str) else value
            except (TypeError, ValueError):
                continue
            if isinstance(parsed, dict) and str(parsed.get("memory_id")) == str(memory_id):
                matched += 1
        return matched

    def purge_memory_state(self, memory_id: str) -> dict[str, int]:
        """Delete memory-keyed lifecycle documents across lifecycle namespaces."""
        removed: dict[str, int] = {}
        namespaces = (
            "memory_access",
            "feedback",
            "feedback_events",
            "tms_belief",
            "tms_contradiction",
            "deletion_visibility",
        )
        with self._connect() as conn:
            for namespace in namespaces:
                cursor = conn.execute(
                    "DELETE FROM lifecycle_state WHERE namespace = ? AND key = ?",
                    (namespace, memory_id),
                )
                removed[namespace] = int(cursor.rowcount or 0)
        return removed

    def stats(self) -> dict[str, int]:
        with self._connect(write=False) as conn:
            rows = conn.execute(
                "SELECT namespace, COUNT(*) AS count FROM lifecycle_state GROUP BY namespace"
            ).fetchall()
            return {str(row["namespace"]): int(row["count"]) for row in rows}
