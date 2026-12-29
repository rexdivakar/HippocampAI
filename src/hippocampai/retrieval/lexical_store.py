"""Persistent SQLite FTS5 lexical index with transactional change tracking.

The store keeps documents/FTS postings/identifier postings on disk under a
bounded SQLite page cache and applies mutations transactionally. Normal recall
reads only this store; Qdrant is consulted incrementally (changed document IDs
from the durable change log) or once for an initial bootstrap, never by
scrolling the full corpus per query.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from hippocampai.retrieval.identifiers import extract_identifiers

logger = logging.getLogger(__name__)


class LexicalCheckpointConflict(RuntimeError):
    """Raised when a lexical checkpoint update violates contiguous sync state."""

_TOKEN_RE = re.compile(r"\w+")
_QUERY_STOPWORDS = frozenset(
    """
    a an and are as at be been but by can could did do does for from had has have
    he her his how i if in into is it its me my of on or our she should so some
    such than that the their them then there these they this those to too us was
    we were what when where which who whom why will with would you your
    """.split()
)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").casefold())


_SNAPSHOT_EXCLUDED_FIELDS = frozenset({"hierarchy", "text"})
_SNAPSHOT_TEXT_MARKER = "__snapshot_has_text__"


def _snapshot_payload(
    payload: Optional[dict[str, Any]], text: Optional[str] = None
) -> Optional[dict[str, Any]]:
    """Return the retrieval snapshot payload without duplicated large fields.

    Raw text already lives in the dedicated ``lexical_docs.text`` column, and
    the canonical hierarchy descriptor is owned by the Qdrant payload. Keeping
    either inside the snapshot JSON duplicates megabytes per tenant and makes
    candidate hydration slow; text is reconstructed from the text column and
    hierarchy is lazily fetched only for final excerpted results.
    """
    if not isinstance(payload, dict):
        return payload
    if not any(key in payload for key in _SNAPSHOT_EXCLUDED_FIELDS):
        return payload
    include_text = "text" in payload
    snapshot = {
        key: value
        for key, value in payload.items()
        if key not in _SNAPSHOT_EXCLUDED_FIELDS
    }
    if include_text:
        snapshot[_SNAPSHOT_TEXT_MARKER] = True
    return snapshot


def _restore_snapshot_payload(
    snapshot: Optional[dict[str, Any]], text: Optional[str]
) -> Optional[dict[str, Any]]:
    if not isinstance(snapshot, dict):
        return snapshot
    has_text = bool(snapshot.get(_SNAPSHOT_TEXT_MARKER))
    if has_text or _SNAPSHOT_TEXT_MARKER in snapshot:
        restored = {
            key: value
            for key, value in snapshot.items()
            if key != _SNAPSHOT_TEXT_MARKER
        }
        if has_text and isinstance(text, str) and "text" not in restored:
            restored["text"] = text
        return restored
    return snapshot


_SCHEMA_VERSION = 3


def _tenant_token(user_id: str, collection: str) -> str:
    digest = hashlib.sha256(f"{user_id}\x00{collection}".encode("utf-8")).hexdigest()[:24]
    return f"t{digest}"


class PersistentLexicalStore:
    """Disk-backed FTS5 lexical index scoped by ``(user_id, collection)``."""

    supports_deferred_search = True

    def __init__(
        self,
        db_path: str,
        *,
        max_documents: int = 200000,
        cache_kib: int = 4096,
    ) -> None:
        self.db_path = os.path.expanduser(str(db_path))
        if self.db_path == ":memory:":
            raise ValueError("PersistentLexicalStore requires a file-backed SQLite path")
        self.max_documents = max(1, int(max_documents))
        self.cache_kib = max(64, int(cache_kib))
        self._lock = threading.RLock()
        self._warmed = False
        parent = Path(self.db_path).parent
        if str(parent) not in ("", "."):
            parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, timeout=5.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(f"PRAGMA cache_size=-{self.cache_kib}")
        self._conn.execute("PRAGMA mmap_size=268435456")
        self._conn.execute("PRAGMA temp_store=MEMORY")
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._ensure_schema()
        try:
            if self.db_path != ":memory:":
                os.chmod(self.db_path, 0o600)
        except OSError:
            logger.debug("Could not restrict lexical DB permissions")

    _FTS_TABLES = ("lexical_fts", "lexical_fts_stem")

    def _ensure_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS lexical_docs (
                    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    collection TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    payload TEXT,
                    tenant_token TEXT NOT NULL DEFAULT '',
                    session_id TEXT,
                    updated_at TEXT NOT NULL,
                    UNIQUE(user_id, collection, doc_id)
                );
                CREATE INDEX IF NOT EXISTS idx_lexical_docs_scope
                    ON lexical_docs(user_id, collection);
                CREATE TABLE IF NOT EXISTS lexical_identifiers (
                    identifier TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    collection TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    PRIMARY KEY(identifier, user_id, collection, doc_id)
                );
                CREATE INDEX IF NOT EXISTS idx_lexical_identifiers_lookup
                    ON lexical_identifiers(user_id, collection, identifier);
                CREATE TABLE IF NOT EXISTS lexical_sync_state (
                    user_id TEXT PRIMARY KEY,
                    applied_version INTEGER NOT NULL DEFAULT 0,
                    initialized INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                """
            )
            columns = {
                str(row["name"])
                for row in self._conn.execute("PRAGMA table_info(lexical_docs)").fetchall()
            }
            if "tenant_token" not in columns:
                self._conn.execute(
                    "ALTER TABLE lexical_docs ADD COLUMN tenant_token TEXT NOT NULL DEFAULT ''"
                )
            added_session_id = "session_id" not in columns
            if added_session_id:
                self._conn.execute("ALTER TABLE lexical_docs ADD COLUMN session_id TEXT")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_lexical_docs_session "
                "ON lexical_docs(user_id, collection, session_id)"
            )
            version = int(
                (self._conn.execute("PRAGMA user_version").fetchone() or [0])[0] or 0
            )
            if version < _SCHEMA_VERSION:
                rows = self._conn.execute(
                    "SELECT rowid, user_id, collection FROM lexical_docs "
                    "WHERE tenant_token IS NULL OR tenant_token = ''"
                ).fetchall()
                if rows:
                    self._conn.executemany(
                        "UPDATE lexical_docs SET tenant_token = ? WHERE rowid = ?",
                        [
                            (_tenant_token(str(row["user_id"]), str(row["collection"])), int(row["rowid"]))
                            for row in rows
                        ],
                    )
                if added_session_id:
                    # Populate session_id from persisted snapshots once on migration;
                    # preserves fast session-neighbor candidate windows.
                    session_updates: list[tuple[Optional[str], int]] = []
                    for row in self._conn.execute(
                        "SELECT rowid, payload FROM lexical_docs WHERE payload IS NOT NULL"
                    ).fetchall():
                        try:
                            parsed = json.loads(str(row["payload"]))
                        except (TypeError, ValueError):
                            continue
                        session_id = (
                            parsed.get("session_id") if isinstance(parsed, dict) else None
                        )
                        if isinstance(session_id, str) and session_id:
                            session_updates.append((session_id, int(row["rowid"])))
                    if session_updates:
                        self._conn.executemany(
                            "UPDATE lexical_docs SET session_id = ? WHERE rowid = ?",
                            session_updates,
                        )
                self._conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            existing = {
                str(row["name"]): str(row["sql"] or "")
                for row in self._conn.execute(
                    "SELECT name, sql FROM sqlite_master WHERE type = 'table' "
                    "AND name IN ('lexical_fts', 'lexical_fts_stem')"
                ).fetchall()
            }
            desired = {
                "lexical_fts": (
                    "unicode61",
                    "CREATE VIRTUAL TABLE lexical_fts USING fts5("
                    "text, tenant_token, content='lexical_docs', content_rowid='rowid', "
                    "tokenize='unicode61')",
                ),
                "lexical_fts_stem": (
                    "porter unicode61",
                    "CREATE VIRTUAL TABLE lexical_fts_stem USING fts5("
                    "text, tenant_token, content='lexical_docs', content_rowid='rowid', "
                    "tokenize='porter unicode61')",
                ),
            }
            rebuild_all = False
            for table, (needle, ddl) in desired.items():
                sql = existing.get(table)
                if sql is None:
                    self._conn.execute(ddl)
                    rebuild_all = True
                elif needle not in sql.lower() or "tenant_token" not in sql.lower():
                    # Self-healing schema/tokenizer migration: rebuild postings
                    # from durable lexical_docs without touching sync state.
                    self._conn.execute(f"DROP TABLE {table}")
                    self._conn.execute(ddl)
                    rebuild_all = True
            if rebuild_all:
                doc_count = int(
                    self._conn.execute("SELECT COUNT(*) AS c FROM lexical_docs").fetchone()["c"]
                    or 0
                )
                if doc_count:
                    rows = self._conn.execute(
                        "SELECT rowid, text, tenant_token FROM lexical_docs"
                    ).fetchall()
                    self._conn.executemany(
                        "INSERT INTO lexical_fts(rowid, text, tenant_token) VALUES (?, ?, ?)",
                        [
                            (int(r["rowid"]), str(r["text"]), str(r["tenant_token"]))
                            for r in rows
                        ],
                    )
                    self._conn.executemany(
                        "INSERT INTO lexical_fts_stem(rowid, text, tenant_token) VALUES (?, ?, ?)",
                        [
                            (int(r["rowid"]), str(r["text"]), str(r["tenant_token"]))
                            for r in rows
                        ],
                    )
            self._conn.commit()

    def _fts_delete_locked(self, rowid: int, text: str, tenant_token: str) -> None:
        for table in self._FTS_TABLES:
            self._conn.execute(
                f"INSERT INTO {table}({table}, rowid, text, tenant_token) "
                "VALUES ('delete', ?, ?, ?)",
                (rowid, text, tenant_token),
            )

    def _fts_insert_locked(self, rowid: int, text: str, tenant_token: str) -> None:
        for table in self._FTS_TABLES:
            self._conn.execute(
                f"INSERT INTO {table}(rowid, text, tenant_token) VALUES (?, ?, ?)",
                (rowid, text, tenant_token),
            )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    def _doc_count_locked(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS count FROM lexical_docs").fetchone()
        return int(row["count"] or 0) if row else 0

    def _insert_identifiers_locked(
        self, user_id: str, collection: str, doc_id: str, text: str
    ) -> None:
        identifiers = extract_identifiers(text)
        if not identifiers:
            return
        self._conn.executemany(
            "INSERT OR IGNORE INTO lexical_identifiers "
            "(identifier, user_id, collection, doc_id) VALUES (?, ?, ?, ?)",
            [(identifier, user_id, collection, doc_id) for identifier in identifiers],
        )

    def _upsert_locked(
        self,
        user_id: str,
        collection: str,
        doc_id: str,
        text: str,
        payload: Optional[dict[str, Any]],
    ) -> None:
        now = self._now()
        tenant_token = _tenant_token(user_id, collection)
        session_value = (
            payload.get("session_id") if isinstance(payload, dict) else None
        )
        session_id = (
            str(session_value)
            if isinstance(session_value, str) and session_value
            else None
        )
        payload_json = (
            json.dumps(_snapshot_payload(payload, text), default=str)
            if payload is not None
            else None
        )
        existing = self._conn.execute(
            "SELECT rowid, text, tenant_token FROM lexical_docs "
            "WHERE user_id = ? AND collection = ? AND doc_id = ?",
            (user_id, collection, doc_id),
        ).fetchone()
        if existing is not None:
            rowid = int(existing["rowid"])
            old_text = str(existing["text"])
            old_token = str(existing["tenant_token"] or tenant_token)
            self._fts_delete_locked(rowid, old_text, old_token)
            self._conn.execute(
                "UPDATE lexical_docs SET text = ?, payload = ?, tenant_token = ?, "
                "session_id = ?, updated_at = ? WHERE rowid = ?",
                (text, payload_json, tenant_token, session_id, now, rowid),
            )
            self._fts_insert_locked(rowid, text, tenant_token)
            self._conn.execute(
                "DELETE FROM lexical_identifiers "
                "WHERE user_id = ? AND collection = ? AND doc_id = ?",
                (user_id, collection, doc_id),
            )
            self._insert_identifiers_locked(user_id, collection, doc_id, text)
            return

        # Strict document bound: evict the oldest document when full. Using
        # MAX(rowid) is O(1) in SQLite and avoids a full COUNT(*) scan on every
        # steady-state insert when the table is below max_documents.
        needs_eviction = False
        if self.max_documents > 0:
            max_row = self._conn.execute(
                "SELECT MAX(rowid) AS max_rowid FROM lexical_docs"
            ).fetchone()
            max_rowid = int(max_row["max_rowid"] or 0) if max_row else 0
            if max_rowid >= self.max_documents:
                needs_eviction = self._doc_count_locked() >= self.max_documents
        if needs_eviction:
            victim = self._conn.execute(
                "SELECT rowid, user_id, collection, doc_id, text, tenant_token "
                "FROM lexical_docs ORDER BY updated_at ASC, rowid ASC LIMIT 1"
            ).fetchone()
            if victim is not None:
                self._fts_delete_locked(
                    int(victim["rowid"]),
                    str(victim["text"]),
                    str(victim["tenant_token"]),
                )
                self._conn.execute(
                    "DELETE FROM lexical_identifiers WHERE user_id = ? AND collection = ? AND doc_id = ?",
                    (victim["user_id"], victim["collection"], victim["doc_id"]),
                )
                self._conn.execute("DELETE FROM lexical_docs WHERE rowid = ?", (victim["rowid"],))
                logger.warning(
                    "Persistent lexical index reached max_documents=%d; evicted oldest doc",
                    self.max_documents,
                )
        cur = self._conn.execute(
            "INSERT INTO lexical_docs "
            "(user_id, collection, doc_id, text, payload, tenant_token, session_id, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                user_id,
                collection,
                doc_id,
                text,
                payload_json,
                tenant_token,
                session_id,
                now,
            ),
        )
        rowid = int(cur.lastrowid or 0)
        self._fts_insert_locked(rowid, text, tenant_token)
        self._insert_identifiers_locked(user_id, collection, doc_id, text)

    def upsert(
        self,
        user_id: str,
        collection: str,
        doc_id: str,
        text: str,
        payload: Optional[dict[str, Any]] = None,
    ) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._upsert_locked(user_id, collection, doc_id, text, payload)
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def upsert_many(
        self,
        user_id: str,
        collection: str,
        docs: list[tuple[str, str, Optional[dict[str, Any]]]],
    ) -> None:
        if not docs:
            return
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                # Bulk fast path for fresh-append batches (common ingestion
                # shape): avoid per-document MAX(rowid)/existing probes and
                # group FTS5 posting/identifier inserts into executemany calls.
                bulk_ok = True
                if self.max_documents > 0:
                    max_row = self._conn.execute(
                        "SELECT MAX(rowid) AS max_rowid FROM lexical_docs"
                    ).fetchone()
                    max_rowid = int(max_row["max_rowid"] or 0) if max_row else 0
                    if max_rowid + len(docs) > self.max_documents:
                        bulk_ok = False
                if not bulk_ok:
                    for doc_id, text, payload in docs:
                        self._upsert_locked(user_id, collection, doc_id, text, payload)
                    self._conn.commit()
                    return
                unique_ids = list(dict.fromkeys(str(doc_id) for doc_id, _text, _payload in docs))
                existing_ids: set[str] = set()
                for start in range(0, len(unique_ids), 400):
                    chunk = unique_ids[start : start + 400]
                    placeholders = ",".join("?" for _ in chunk)
                    rows = self._conn.execute(
                        f"SELECT doc_id FROM lexical_docs "
                        f"WHERE user_id = ? AND collection = ? AND doc_id IN ({placeholders})",
                        (user_id, collection, *chunk),
                    ).fetchall()
                    existing_ids.update(str(row["doc_id"]) for row in rows)
                now = self._now()
                tenant_token = _tenant_token(user_id, collection)
                exact_rows: list[tuple[int, str, str]] = []
                stem_rows: list[tuple[int, str, str]] = []
                identifier_rows: list[tuple[str, str, str, str]] = []
                seen_new: set[str] = set()
                for raw_doc_id, text, payload in docs:
                    doc_id = str(raw_doc_id)
                    if doc_id in existing_ids or doc_id in seen_new:
                        self._upsert_locked(user_id, collection, doc_id, text, payload)
                        if doc_id not in existing_ids:
                            seen_new.add(doc_id)
                        continue
                    session_value = (
                        payload.get("session_id") if isinstance(payload, dict) else None
                    )
                    session_id = (
                        str(session_value)
                        if isinstance(session_value, str) and session_value
                        else None
                    )
                    payload_json = (
                        json.dumps(_snapshot_payload(payload, text), default=str)
                        if payload is not None
                        else None
                    )
                    cur = self._conn.execute(
                        "INSERT INTO lexical_docs "
                        "(user_id, collection, doc_id, text, payload, tenant_token, session_id, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            user_id,
                            collection,
                            doc_id,
                            text,
                            payload_json,
                            tenant_token,
                            session_id,
                            now,
                        ),
                    )
                    rowid = int(cur.lastrowid or 0)
                    seen_new.add(doc_id)
                    exact_rows.append((rowid, text, tenant_token))
                    stem_rows.append((rowid, text, tenant_token))
                    identifiers = extract_identifiers(text)
                    if identifiers:
                        identifier_rows.extend(
                            (identifier, user_id, collection, doc_id)
                            for identifier in identifiers
                        )
                if exact_rows:
                    self._conn.executemany(
                        "INSERT INTO lexical_fts(rowid, text, tenant_token) VALUES (?, ?, ?)",
                        exact_rows,
                    )
                    self._conn.executemany(
                        "INSERT INTO lexical_fts_stem(rowid, text, tenant_token) VALUES (?, ?, ?)",
                        stem_rows,
                    )
                if identifier_rows:
                    self._conn.executemany(
                        "INSERT OR IGNORE INTO lexical_identifiers "
                        "(identifier, user_id, collection, doc_id) VALUES (?, ?, ?, ?)",
                        identifier_rows,
                    )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def delete(self, user_id: str, doc_id: str, collection: Optional[str] = None) -> int:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if collection is None:
                    rows = self._conn.execute(
                        "SELECT rowid, text, tenant_token FROM lexical_docs WHERE user_id = ? AND doc_id = ?",
                        (user_id, doc_id),
                    ).fetchall()
                else:
                    rows = self._conn.execute(
                        "SELECT rowid, text, tenant_token FROM lexical_docs "
                        "WHERE user_id = ? AND collection = ? AND doc_id = ?",
                        (user_id, collection, doc_id),
                    ).fetchall()
                for row in rows:
                    rowid = int(row["rowid"])
                    self._fts_delete_locked(rowid, str(row["text"]), str(row["tenant_token"]))
                    self._conn.execute("DELETE FROM lexical_docs WHERE rowid = ?", (rowid,))
                if rows:
                    if collection is None:
                        self._conn.execute(
                            "DELETE FROM lexical_identifiers WHERE user_id = ? AND doc_id = ?",
                            (user_id, doc_id),
                        )
                    else:
                        self._conn.execute(
                            "DELETE FROM lexical_identifiers "
                            "WHERE user_id = ? AND collection = ? AND doc_id = ?",
                            (user_id, collection, doc_id),
                        )
                self._conn.commit()
                return len(rows)
            except Exception:
                self._conn.rollback()
                raise

    def delete_user(self, user_id: str) -> int:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rows = self._conn.execute(
                    "SELECT rowid, text, tenant_token FROM lexical_docs WHERE user_id = ?", (user_id,)
                ).fetchall()
                for row in rows:
                    self._fts_delete_locked(
                        int(row["rowid"]), str(row["text"]), str(row["tenant_token"])
                    )
                self._conn.execute("DELETE FROM lexical_docs WHERE user_id = ?", (user_id,))
                self._conn.execute("DELETE FROM lexical_identifiers WHERE user_id = ?", (user_id,))
                self._conn.execute("DELETE FROM lexical_sync_state WHERE user_id = ?", (user_id,))
                self._conn.commit()
                return len(rows)
            except Exception:
                self._conn.rollback()
                raise

    def delete_collection(self, collection: str) -> int:
        """Remove all rows for one Qdrant collection after external recreation."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rows = self._conn.execute(
                    "SELECT rowid, text, tenant_token FROM lexical_docs WHERE collection = ?",
                    (collection,),
                ).fetchall()
                for row in rows:
                    self._fts_delete_locked(
                        int(row["rowid"]), str(row["text"]), str(row["tenant_token"])
                    )
                self._conn.execute(
                    "DELETE FROM lexical_docs WHERE collection = ?", (collection,)
                )
                self._conn.execute(
                    "DELETE FROM lexical_identifiers WHERE collection = ?", (collection,)
                )
                self._conn.commit()
                return len(rows)
            except Exception:
                self._conn.rollback()
                raise

    def replace_corpus(
        self,
        user_id: str,
        collection: str,
        docs: list[tuple[str, str, Optional[dict[str, Any]]]],
        *,
        applied_version: Optional[int] = None,
    ) -> None:
        """Atomically replace one tenant/collection corpus (initial backfill/recovery)."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT rowid, text, tenant_token FROM lexical_docs WHERE user_id = ? AND collection = ?",
                    (user_id, collection),
                ).fetchall()
                for row in existing:
                    self._fts_delete_locked(
                        int(row["rowid"]), str(row["text"]), str(row["tenant_token"])
                    )
                self._conn.execute(
                    "DELETE FROM lexical_docs WHERE user_id = ? AND collection = ?",
                    (user_id, collection),
                )
                self._conn.execute(
                    "DELETE FROM lexical_identifiers WHERE user_id = ? AND collection = ?",
                    (user_id, collection),
                )
                for doc_id, text, payload in docs:
                    self._upsert_locked(user_id, collection, doc_id, text, payload)
                if applied_version is not None:
                    self._set_sync_state_locked(
                        user_id,
                        applied_version=applied_version,
                        initialized=True,
                    )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def warm(self) -> bool:
        """Warm SQLite pages for small/medium indexes within the bounded cache.

        First-touch page faults on FTS postings and payload rows otherwise add
        tens of milliseconds to the first few unique queries after restart.
        Skip the scan when the database exceeds the configured page cache so
        memory stays strictly bounded.
        """
        if self._warmed:
            return False
        self._warmed = True
        try:
            size = os.path.getsize(self.db_path)
        except OSError:
            return False
        if size <= 0 or size > self.cache_kib * 1024:
            return False
        with self._lock:
            try:
                self._conn.execute("SELECT COUNT(*) FROM lexical_docs").fetchone()
                self._conn.execute("SELECT COUNT(*) FROM lexical_fts_data").fetchone()
                self._conn.execute("SELECT COUNT(*) FROM lexical_fts_stem_data").fetchone()
                self._conn.execute("SELECT COUNT(*) FROM lexical_identifiers").fetchone()
                return True
            except sqlite3.Error:
                return False

    def list_documents(
        self, user_id: str, collection: str
    ) -> list[tuple[str, str]]:
        """Return (doc_id, text) pairs for one tenant/collection (bounded SQLite scan)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT doc_id, text FROM lexical_docs "
                "WHERE user_id = ? AND collection = ? ORDER BY rowid",
                (user_id, collection),
            ).fetchall()
            return [(str(row["doc_id"]), str(row["text"])) for row in rows]

    def session_neighbors(
        self,
        user_id: str,
        collection: str,
        session_id: str,
        anchor_ids: set[str],
        *,
        radius: int = 2,
        limit: int = 32,
    ) -> list[dict[str, Any]]:
        """Return bounded adjacent-turn candidates around anchor documents.

        Session order is durable lexical row insertion order (ingestion order),
        which preserves conversation turn order without extra timestamp parsing.
        Only rows within ``radius`` of an anchor are returned and anchors
        themselves are excluded; payload/text hydration follows search's
        compact-snapshot restoration.
        """
        if not session_id or not anchor_ids or radius <= 0 or limit <= 0:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT doc_id, text, payload FROM lexical_docs "
                "WHERE user_id = ? AND collection = ? AND session_id = ? "
                "ORDER BY rowid",
                (user_id, collection, session_id),
            ).fetchall()
        if len(rows) < 2:
            return []
        doc_ids = [str(row["doc_id"]) for row in rows]
        positions = {doc_id: index for index, doc_id in enumerate(doc_ids)}
        selected: dict[int, int] = {}
        for anchor in anchor_ids:
            index = positions.get(anchor)
            if index is None:
                continue
            for distance in range(1, radius + 1):
                for neighbor_index in (index - distance, index + distance):
                    if neighbor_index < 0 or neighbor_index >= len(rows):
                        continue
                    doc_id = doc_ids[neighbor_index]
                    if doc_id in anchor_ids:
                        continue
                    if neighbor_index not in selected or distance < selected[neighbor_index]:
                        selected[neighbor_index] = distance
        candidates: list[dict[str, Any]] = []
        for index in sorted(selected, key=lambda idx: (selected[idx], idx))[:limit]:
            row = rows[index]
            payload_raw = row["payload"]
            payload: Optional[dict[str, Any]] = None
            if isinstance(payload_raw, str) and payload_raw:
                try:
                    parsed = json.loads(payload_raw)
                    if isinstance(parsed, dict):
                        restored = _restore_snapshot_payload(parsed, row["text"])
                        payload = restored if isinstance(restored, dict) else parsed
                except (TypeError, ValueError):
                    payload = None
            if payload is None:
                continue
            candidates.append(
                {
                    "doc_id": str(row["doc_id"]),
                    "text": str(row["text"]),
                    "payload": payload,
                    "distance": selected[index],
                    "session_id": session_id,
                }
            )
        return candidates

    def _sync_state_locked(self, user_id: str) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT applied_version, initialized FROM lexical_sync_state WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        if row is None:
            return {"applied_version": 0, "initialized": False}
        return {
            "applied_version": int(row["applied_version"]),
            "initialized": bool(row["initialized"]),
        }

    def get_sync_state(self, user_id: str) -> dict[str, Any]:
        with self._lock:
            return self._sync_state_locked(user_id)

    def _set_sync_state_locked(
        self, user_id: str, *, applied_version: int, initialized: bool
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO lexical_sync_state (user_id, applied_version, initialized, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                applied_version = excluded.applied_version,
                initialized = excluded.initialized,
                updated_at = excluded.updated_at
            """,
            (user_id, int(applied_version), 1 if initialized else 0, self._now()),
        )

    def mark_synced(self, user_id: str, *, applied_version: int, initialized: bool = True) -> None:
        """Set a checkpoint monotonically; direct callers must already have fully synced."""
        target_version = max(0, int(applied_version))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                current = self._sync_state_locked(user_id)
                if current["initialized"] and target_version < current["applied_version"]:
                    raise LexicalCheckpointConflict(
                        f"Cannot regress lexical checkpoint for {user_id} "
                        f"from {current['applied_version']} to {target_version}"
                    )
                self._set_sync_state_locked(
                    user_id, applied_version=target_version, initialized=initialized
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def initialize_checkpoint_if_uninitialized(
        self, user_id: str, *, applied_version: int
    ) -> bool:
        """Atomically mark a fully-materialized local snapshot initialized once."""
        version = max(0, int(applied_version))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                current = self._sync_state_locked(user_id)
                if current["initialized"]:
                    self._conn.rollback()
                    return False
                self._set_sync_state_locked(
                    user_id, applied_version=version, initialized=True
                )
                self._conn.commit()
                return True
            except Exception:
                self._conn.rollback()
                raise

    def replace_all_corpora(
        self,
        user_id: str,
        docs_by_collection: dict[str, list[tuple[str, str, Optional[dict[str, Any]]]]],
        *,
        applied_version: Optional[int] = None,
    ) -> None:
        """Atomically replace every tenant corpus and checkpoint (bootstrap recovery)."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT rowid, text, tenant_token FROM lexical_docs WHERE user_id = ?",
                    (user_id,),
                ).fetchall()
                for row in existing:
                    self._fts_delete_locked(
                        int(row["rowid"]), str(row["text"]), str(row["tenant_token"])
                    )
                self._conn.execute(
                    "DELETE FROM lexical_docs WHERE user_id = ?", (user_id,)
                )
                self._conn.execute(
                    "DELETE FROM lexical_identifiers WHERE user_id = ?", (user_id,)
                )
                for collection, docs in docs_by_collection.items():
                    for doc_id, text, payload in docs:
                        self._upsert_locked(user_id, collection, doc_id, text, payload)
                if applied_version is not None:
                    self._set_sync_state_locked(
                        user_id,
                        applied_version=max(0, int(applied_version)),
                        initialized=True,
                    )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def apply_changes(
        self,
        user_id: str,
        *,
        deletes: list[tuple[str, Optional[str]]],
        upserts: dict[str, list[tuple[str, str, dict[str, Any]]]],
        applied_version: int,
        expected_previous_version: Optional[int] = None,
        allow_initialize: bool = True,
    ) -> None:
        """Apply lexical changes and advance the sync checkpoint atomically.

        When ``expected_previous_version`` is supplied the stored checkpoint must
        equal it inside the same SQLite transaction; concurrent/out-of-order or
        gapped syncs raise ``LexicalCheckpointConflict`` and roll back both docs
        and checkpoint.
        """
        target_version = max(0, int(applied_version))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                state = self._sync_state_locked(user_id)
                if expected_previous_version is not None:
                    expected = max(0, int(expected_previous_version))
                    if not state["initialized"]:
                        if not allow_initialize:
                            raise LexicalCheckpointConflict(
                                f"Lexical state for {user_id} is not initialized"
                            )
                        if expected != 0:
                            raise LexicalCheckpointConflict(
                                f"Lexical state for {user_id} uninitialized at "
                                f"previous_version={expected}"
                            )
                    elif state["applied_version"] != expected:
                        raise LexicalCheckpointConflict(
                            f"Lexical checkpoint for {user_id} is "
                            f"{state['applied_version']}, expected {expected}"
                        )
                elif not state["initialized"] and not allow_initialize:
                    raise LexicalCheckpointConflict(
                        f"Lexical state for {user_id} is not initialized"
                    )
                if state["initialized"] and target_version <= state["applied_version"]:
                    raise LexicalCheckpointConflict(
                        f"Lexical checkpoint for {user_id} must advance past "
                        f"{state['applied_version']} (got {target_version})"
                    )
                for doc_id, collection in deletes:
                    if collection is None:
                        rows = self._conn.execute(
                            "SELECT rowid, text, tenant_token FROM lexical_docs WHERE user_id = ? AND doc_id = ?",
                            (user_id, doc_id),
                        ).fetchall()
                    else:
                        rows = self._conn.execute(
                            "SELECT rowid, text, tenant_token FROM lexical_docs "
                            "WHERE user_id = ? AND collection = ? AND doc_id = ?",
                            (user_id, collection, doc_id),
                        ).fetchall()
                    for row in rows:
                        rowid = int(row["rowid"])
                        self._fts_delete_locked(rowid, str(row["text"]), str(row["tenant_token"]))
                        self._conn.execute("DELETE FROM lexical_docs WHERE rowid = ?", (rowid,))
                    if collection is None:
                        self._conn.execute(
                            "DELETE FROM lexical_identifiers WHERE user_id = ? AND doc_id = ?",
                            (user_id, doc_id),
                        )
                    else:
                        self._conn.execute(
                            "DELETE FROM lexical_identifiers "
                            "WHERE user_id = ? AND collection = ? AND doc_id = ?",
                            (user_id, collection, doc_id),
                        )
                for collection, docs in upserts.items():
                    for doc_id, text, payload in docs:
                        self._upsert_locked(user_id, collection, doc_id, text, payload)
                self._set_sync_state_locked(
                    user_id, applied_version=applied_version, initialized=True
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def get_payload_many(
        self, user_id: str, collection: str, doc_ids: list[str]
    ) -> dict[str, dict[str, Any]]:
        """Return snapshot payloads for doc IDs in bounded SQLite batches."""
        unique = [str(doc_id) for doc_id in dict.fromkeys(doc_ids) if doc_id]
        if not unique:
            return {}
        found: dict[str, dict[str, Any]] = {}
        with self._lock:
            for start in range(0, len(unique), 256):
                chunk = unique[start : start + 256]
                placeholders = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    f"SELECT doc_id, text, payload FROM lexical_docs "
                    f"WHERE user_id = ? AND collection = ? AND doc_id IN ({placeholders})",
                    (user_id, collection, *chunk),
                ).fetchall()
                for row in rows:
                    raw = row["payload"]
                    if not isinstance(raw, str) or not raw:
                        continue
                    try:
                        parsed = json.loads(raw)
                    except (TypeError, ValueError):
                        continue
                    if isinstance(parsed, dict):
                        restored = _restore_snapshot_payload(parsed, row["text"])
                        if isinstance(restored, dict):
                            found[str(row["doc_id"])] = restored
        return found

    @staticmethod
    def _query_expression(query: str) -> tuple[str, list[str]]:
        all_tokens = [token for token in _tokenize(query) if token]
        content = [token for token in all_tokens if token not in _QUERY_STOPWORDS]
        tokens = (content or all_tokens)[:32]
        if not tokens:
            return "", []
        escaped = [f'"{token.replace(chr(34), "")}"' for token in tokens]
        return " OR ".join(escaped), tokens

    def search(
        self,
        user_id: str,
        collection: str,
        query: str,
        *,
        top_k: int = 100,
        identifiers: Optional[list[str]] = None,
        include_payload: bool = True,
    ) -> list[dict[str, Any]]:
        """Search one tenant/collection and return ranked candidates with snapshots."""
        limit = max(1, int(top_k))
        expression, _tokens = self._query_expression(query)
        query_identifiers = (
            identifiers if identifiers is not None else extract_identifiers(query)
        )[:32]
        with self._lock:
            scores: dict[str, float] = {}
            if expression:
                tenant_filtered_expression = (
                    f'tenant_token : "{_tenant_token(user_id, collection)}" '
                    f"AND ({expression})"
                )
                rankings: list[list[tuple[str, float]]] = []
                for table in self._FTS_TABLES:
                    try:
                        rows = self._conn.execute(
                            f"""
                            SELECT d.doc_id, bm25({table}) AS rank
                            FROM {table}
                            JOIN lexical_docs d ON d.rowid = {table}.rowid
                            WHERE {table} MATCH ?
                              AND d.user_id = ? AND d.collection = ?
                            ORDER BY rank
                            LIMIT ?
                            """,
                            (tenant_filtered_expression, user_id, collection, limit),
                        ).fetchall()
                    except sqlite3.Error as exc:
                        logger.debug("Lexical FTS5 query failed for %s: %s", table, exc)
                        rows = []
                    # FTS5 bm25() returns more-negative values for better matches.
                    strengths = [
                        (str(row["doc_id"]), max(0.0, -float(row["rank"] or 0.0)))
                        for row in rows
                    ]
                    rankings.append(strengths)
                # Fuse exact-token and Porter-stemmed postings by best normalized
                # BM25 strength per document (not additive reciprocal ranks):
                # the two analyzers are highly correlated for common query terms
                # (e.g. speaker names), so summing their RRF contributions lets a
                # document matching only a common token in both analyzers outrank
                # a document matching a rare morphologically-stemmed term in one.
                for strengths in rankings:
                    if not strengths:
                        continue
                    top_strength = max(score for _doc_id, score in strengths)
                    if top_strength <= 0.0:
                        # Degenerate analyzer score (e.g. tiny synthetic corpus):
                        # preserve deterministic order with a normalized fallback.
                        count = len(strengths)
                        for index, (doc_id, _score) in enumerate(strengths):
                            normalized = (count - index) / float(count)
                            if normalized > scores.get(doc_id, -1.0):
                                scores[doc_id] = normalized
                        continue
                    for doc_id, strength in strengths:
                        normalized = strength / top_strength
                        if normalized > scores.get(doc_id, -1.0):
                            scores[doc_id] = normalized
            exact_hits: dict[str, float] = {}
            exact_doc_ids: set[str] = set()
            if query_identifiers:
                placeholders = ",".join("?" for _ in query_identifiers)
                try:
                    identifier_rows = self._conn.execute(
                        f"""
                        SELECT i.doc_id, i.identifier
                        FROM lexical_identifiers i
                        WHERE i.user_id = ? AND i.collection = ?
                          AND i.identifier IN ({placeholders})
                        LIMIT ?
                        """,
                        (user_id, collection, *query_identifiers, limit * 4),
                    ).fetchall()
                except sqlite3.Error as exc:
                    logger.debug("Lexical identifier lookup failed: %s", exc)
                    identifier_rows = []
                matched_by_doc: dict[str, set[str]] = {}
                for row in identifier_rows:
                    doc_id = str(row["doc_id"])
                    matched_by_doc.setdefault(doc_id, set()).add(str(row["identifier"]))
                    exact_doc_ids.add(doc_id)
                for doc_id, matched in matched_by_doc.items():
                    exact_hits[doc_id] = len(matched) / max(1, len(query_identifiers))

            candidate_ids = set(scores) | exact_doc_ids
            if not candidate_ids:
                return []
            combined: list[tuple[str, float]] = [
                (
                    doc_id,
                    scores.get(doc_id, 0.0) + exact_hits.get(doc_id, 0.0),
                )
                for doc_id in candidate_ids
            ]
            combined.sort(key=lambda item: (item[1], item[0]), reverse=True)
            selected = combined[:limit]
            if not include_payload:
                # Deferred hydration: callers fuse rankings first and fetch only
                # the bounded finalist payloads in one indexed query.
                return [
                    {
                        "doc_id": doc_id,
                        "score": float(score),
                        "text": "",
                        "payload": None,
                        "exact": exact_hits.get(doc_id, 0.0),
                    }
                    for doc_id, score in selected
                ]

            # Fetch text/payload only for the final bounded page instead of
            # materializing payloads for every FTS candidate row.
            details: dict[str, dict[str, Any]] = {}
            selected_ids = [doc_id for doc_id, _score in selected]
            for start in range(0, len(selected_ids), 256):
                chunk = selected_ids[start : start + 256]
                placeholders = ",".join("?" for _ in chunk)
                detail_rows = self._conn.execute(
                    f"""
                    SELECT doc_id, text, payload
                    FROM lexical_docs
                    WHERE user_id = ? AND collection = ?
                      AND doc_id IN ({placeholders})
                    """,
                    (user_id, collection, *chunk),
                ).fetchall()
                for row in detail_rows:
                    details[str(row["doc_id"])] = dict(row)

            results: list[dict[str, Any]] = []
            for doc_id, score in selected:
                row = details.get(doc_id)
                if row is None:
                    continue
                payload_raw = row.get("payload")
                payload: Optional[dict[str, Any]] = None
                if isinstance(payload_raw, str) and payload_raw:
                    try:
                        parsed = json.loads(payload_raw)
                        if isinstance(parsed, dict):
                            restored = _restore_snapshot_payload(parsed, row.get("text"))
                            payload = restored if isinstance(restored, dict) else parsed
                    except (TypeError, ValueError):
                        payload = None
                results.append(
                    {
                        "doc_id": doc_id,
                        "score": float(score),
                        "text": str(row.get("text") or ""),
                        "payload": payload,
                        "exact": exact_hits.get(doc_id, 0.0),
                    }
                )
            return results

    def migrate_snapshot_payloads(self) -> int:
        """Strip duplicated text/hierarchy from existing snapshot payload rows."""
        updated = 0
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rows = self._conn.execute(
                    "SELECT rowid, text, payload FROM lexical_docs WHERE payload IS NOT NULL"
                ).fetchall()
                now = self._now()
                for row in rows:
                    raw = row["payload"]
                    if not isinstance(raw, str):
                        continue
                    try:
                        parsed = json.loads(raw)
                    except (TypeError, ValueError):
                        continue
                    if not isinstance(parsed, dict):
                        continue
                    if (
                        "hierarchy" not in parsed
                        and "text" not in parsed
                        and _SNAPSHOT_TEXT_MARKER not in parsed
                    ):
                        continue
                    stripped = _snapshot_payload(parsed, row["text"])
                    if stripped is None or stripped == parsed:
                        continue
                    self._conn.execute(
                        "UPDATE lexical_docs SET payload = ?, updated_at = ? WHERE rowid = ?",
                        (json.dumps(stripped, default=str), now, int(row["rowid"])),
                    )
                    updated += 1
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return updated

    def compact(self) -> dict[str, Any]:
        """Optimize FTS postings and optionally reclaim deleted pages."""
        started = time.perf_counter()
        migrated = self.migrate_snapshot_payloads()
        with self._lock:
            self._conn.execute("INSERT INTO lexical_fts(lexical_fts) VALUES('optimize')")
            self._conn.execute("INSERT INTO lexical_fts_stem(lexical_fts_stem) VALUES('optimize')")
            self._conn.commit()
            doc_count = self._doc_count_locked()
        elapsed_ms = (time.perf_counter() - started) * 1000
        try:
            size_bytes = os.path.getsize(self.db_path)
        except OSError:
            size_bytes = 0
        return {
            "documents": doc_count,
            "elapsed_ms": elapsed_ms,
            "size_bytes": size_bytes,
            "payloads_migrated": migrated,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            docs = self._doc_count_locked()
            identifiers = int(
                self._conn.execute("SELECT COUNT(*) AS count FROM lexical_identifiers").fetchone()[
                    "count"
                ]
                or 0
            )
            try:
                size = os.path.getsize(self.db_path)
            except OSError:
                size = 0
            return {
                "backend": "fts5-persistent",
                "db_path": self.db_path,
                "documents": docs,
                "identifiers": identifiers,
                "max_documents": self.max_documents,
                "size_bytes": size,
            }
