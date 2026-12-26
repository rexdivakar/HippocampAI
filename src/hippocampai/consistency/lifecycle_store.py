"""Durable JSON state storage for feedback, TMS beliefs and retention policies."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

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

    def stats(self) -> dict[str, int]:
        with self._connect(write=False) as conn:
            rows = conn.execute(
                "SELECT namespace, COUNT(*) AS count FROM lifecycle_state GROUP BY namespace"
            ).fetchall()
            return {str(row["namespace"]): int(row["count"]) for row in rows}
