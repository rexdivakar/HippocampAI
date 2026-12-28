"""Independently searchable child-span vectors over canonical hierarchy spans.

Raw evidence stays in the parent Qdrant/lexical payload; this SQLite index stores
only span offsets, exact-slice SHA-256, provenance identifiers and dense vectors
scoped by ``(user_id, collection)``. Search returns parent memory IDs and span
provenance so retriever hydration can reconstruct exact text offsets from raw
evidence and select multi-span excerpts without answer leakage.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from hippocampai.hierarchy import HIERARCHY_SCHEMA_VERSION, hierarchy_is_current


@dataclass(frozen=True)
class SpanVectorHit:
    user_id: str
    collection: str
    memory_id: str
    span_id: str
    span_index: int
    char_start: int
    char_end: int
    text_sha256: str
    score: float

    def to_dict(self, *, root_node_id: Optional[str] = None) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "collection": self.collection,
            "memory_id": self.memory_id,
            "parent_memory_id": self.memory_id,
            "span_id": self.span_id,
            "span_index": self.span_index,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "text_sha256": self.text_sha256,
            "score": round(self.score, 6),
            "root_node_id": root_node_id or f"memory:{self.memory_id}",
            "offset_unit": "character",
            "offset_basis": "raw_memory_text",
        }


class SpanVectorIndex:
    """SQLite-backed exact cosine child-span vector index with tenant isolation."""

    def __init__(self, db_path: str) -> None:
        if not db_path or db_path == ":memory:":
            raise ValueError("SpanVectorIndex requires a file-backed SQLite path")
        self.db_path = os.path.expanduser(str(db_path))
        parent = Path(self.db_path).parent
        if str(parent) not in ("", "."):
            parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self.db_path, timeout=5.0, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS hierarchy_span_vectors (
                user_id TEXT NOT NULL,
                collection TEXT NOT NULL,
                memory_id TEXT NOT NULL,
                span_id TEXT NOT NULL,
                span_index INTEGER NOT NULL,
                char_start INTEGER NOT NULL,
                char_end INTEGER NOT NULL,
                text_sha256 TEXT NOT NULL,
                dimension INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                provenance TEXT NOT NULL DEFAULT '{}',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, collection, memory_id, span_id)
            );
            CREATE INDEX IF NOT EXISTS idx_span_vectors_scope
                ON hierarchy_span_vectors(user_id, collection);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    def delete_memory(
        self, user_id: str, memory_id: str, collection: Optional[str] = None
    ) -> int:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if collection is None:
                    cursor = self._conn.execute(
                        "DELETE FROM hierarchy_span_vectors WHERE user_id = ? AND memory_id = ?",
                        (user_id, memory_id),
                    )
                else:
                    cursor = self._conn.execute(
                        "DELETE FROM hierarchy_span_vectors "
                        "WHERE user_id = ? AND collection = ? AND memory_id = ?",
                        (user_id, collection, memory_id),
                    )
                self._conn.commit()
                return int(cursor.rowcount or 0)
            except Exception:
                self._conn.rollback()
                raise

    def delete_user(self, user_id: str) -> int:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = self._conn.execute(
                    "DELETE FROM hierarchy_span_vectors WHERE user_id = ?", (user_id,)
                )
                self._conn.commit()
                return int(cursor.rowcount or 0)
            except Exception:
                self._conn.rollback()
                raise

    def clear(self) -> int:
        """Remove every derived span vector row (explicit rebuild/reset helper)."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = self._conn.execute("DELETE FROM hierarchy_span_vectors")
                self._conn.commit()
                return int(cursor.rowcount or 0)
            except Exception:
                self._conn.rollback()
                raise

    def delete_collection(self, collection: str) -> int:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = self._conn.execute(
                    "DELETE FROM hierarchy_span_vectors WHERE collection = ?", (collection,)
                )
                self._conn.commit()
                return int(cursor.rowcount or 0)
            except Exception:
                self._conn.rollback()
                raise

    @staticmethod
    def _prepare_entries(
        memory_id: str,
        text: str,
        hierarchy: Optional[dict[str, Any]],
        *,
        min_chars: int = 1,
    ) -> list[tuple[dict[str, Any], str, str]]:
        """Validate hierarchy and return ``(node, exact_piece, sha256)`` entries."""
        if not hierarchy_is_current(hierarchy, memory_id, text):
            return []
        assert isinstance(hierarchy, dict)
        nodes = hierarchy.get("nodes") or []
        entries: list[tuple[dict[str, Any], str, str]] = []
        for item in nodes:
            if not isinstance(item, dict):
                continue
            start, end = item.get("char_start"), item.get("char_end")
            if not isinstance(start, int) or not isinstance(end, int):
                continue
            if start < 0 or end <= start or end > len(text):
                continue
            piece = text[start:end]
            if len(piece) < min_chars:
                continue
            digest = hashlib.sha256(piece.encode("utf-8")).hexdigest()
            if item.get("text_sha256") and item["text_sha256"] != digest:
                continue
            entries.append((item, piece, digest))
        return entries

    @staticmethod
    def _build_records(
        user_id: str,
        collection: str,
        memory_id: str,
        text: str,
        hierarchy: dict[str, Any],
        entries: list[tuple[dict[str, Any], str, str]],
        vectors: list[Any],
        now: str,
    ) -> list[tuple[Any, ...]]:
        root = hierarchy.get("root_node") or {}
        provenance_base = {
            "schema_version": HIERARCHY_SCHEMA_VERSION,
            "root_node_id": root.get("node_id") or f"memory:{memory_id}",
            "session_node_id": hierarchy.get("session_node_id"),
            "memory_id": memory_id,
        }
        records: list[tuple[Any, ...]] = []
        for (item, _piece, digest), raw_vector in zip(entries, vectors, strict=True):
            vector = np.asarray(raw_vector, dtype=np.float32).reshape(-1)
            if vector.size == 0 or not np.all(np.isfinite(vector)):
                continue
            norm = float(np.linalg.norm(vector))
            if norm <= 0:
                continue
            vector = vector / norm
            start = int(item["char_start"])
            end = int(item["char_end"])
            provenance = {
                **provenance_base,
                "span_id": item.get("node_id"),
                "span_index": item.get("index"),
                "node_type": item.get("node_type"),
                "speaker": item.get("speaker"),
            }
            records.append(
                (
                    user_id,
                    collection,
                    memory_id,
                    str(item.get("node_id") or f"span:{memory_id}:{item.get('index', 0):03d}"),
                    int(item.get("index", len(records))),
                    start,
                    end,
                    digest,
                    int(vector.size),
                    vector.tobytes(),
                    json.dumps(provenance, sort_keys=True, default=str),
                    now,
                )
            )
        return records

    def _replace_records_locked(
        self,
        user_id: str,
        collection: str,
        memory_id: str,
        records: list[tuple[Any, ...]],
    ) -> None:
        self._conn.execute(
            "DELETE FROM hierarchy_span_vectors "
            "WHERE user_id = ? AND collection = ? AND memory_id = ?",
            (user_id, collection, memory_id),
        )
        if records:
            self._conn.executemany(
                """
                INSERT INTO hierarchy_span_vectors (
                    user_id, collection, memory_id, span_id, span_index,
                    char_start, char_end, text_sha256, dimension, embedding,
                    provenance, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                records,
            )

    def upsert_memory_spans(
        self,
        user_id: str,
        collection: str,
        memory_id: str,
        text: str,
        hierarchy: Optional[dict[str, Any]],
        embed_fn: Callable[[str], Any],
        *,
        min_chars: int = 1,
    ) -> int:
        """Replace child-span vectors for one memory atomically.

        ``hierarchy`` must be current for ``memory_id``/``text`` and contain exact
        validated character offsets. Raw span text is not persisted here; only
        offsets/hash embedding/provenance.
        """
        entries = self._prepare_entries(memory_id, text, hierarchy, min_chars=min_chars)
        if not entries:
            return 0
        assert isinstance(hierarchy, dict)
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        vectors = [embed_fn(piece) for _node, piece, _digest in entries]
        records = self._build_records(
            user_id, collection, memory_id, text, hierarchy, entries, vectors, now
        )
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._replace_records_locked(user_id, collection, memory_id, records)
                self._conn.commit()
                return len(records)
            except Exception:
                self._conn.rollback()
                raise

    def upsert_memory_spans_batch(
        self,
        items: list[tuple[str, str, str, str, Optional[dict[str, Any]]]],
        embed_many_fn: Callable[[list[str]], Any],
        *,
        min_chars: int = 1,
    ) -> dict[tuple[str, str, str], int]:
        """Batch-embed and atomically replace span vectors for many memories.

        ``items`` are ``(user_id, collection, memory_id, text, hierarchy)``.
        One embedder call amortizes model overhead across batch ingestion;
        all replacements commit in one SQLite transaction. Invalid/stale
        hierarchies are skipped without deleting prior vectors, matching the
        single-memory semantics.
        """
        if not items:
            return {}
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        prepared: list[
            tuple[str, str, str, str, dict[str, Any], list[tuple[dict[str, Any], str, str]]]
        ] = []
        all_pieces: list[str] = []
        for user_id, collection, memory_id, text, hierarchy in items:
            entries = self._prepare_entries(memory_id, text, hierarchy, min_chars=min_chars)
            if not entries or not isinstance(hierarchy, dict):
                continue
            prepared.append((user_id, collection, memory_id, text, hierarchy, entries))
            all_pieces.extend(piece for _node, piece, _digest in entries)
        if not prepared:
            return {}
        vectors = embed_many_fn(all_pieces)
        if len(vectors) != len(all_pieces):
            raise ValueError(
                "span batch embedder returned unexpected vector count: "
                f"{len(vectors) if hasattr(vectors, '__len__') else type(vectors)} "
                f"!= {len(all_pieces)}"
            )
        counts: dict[tuple[str, str, str], int] = {}
        cursor = 0
        replacements: list[tuple[str, str, str, list[tuple[Any, ...]]]] = []
        for user_id, collection, memory_id, text, hierarchy, entries in prepared:
            item_vectors = list(vectors[cursor : cursor + len(entries)])
            cursor += len(entries)
            records = self._build_records(
                user_id,
                collection,
                memory_id,
                text,
                hierarchy,
                entries,
                item_vectors,
                now,
            )
            replacements.append((user_id, collection, memory_id, records))
            counts[(user_id, collection, memory_id)] = len(records)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for user_id, collection, memory_id, records in replacements:
                    self._replace_records_locked(user_id, collection, memory_id, records)
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return counts

    def search(
        self,
        user_id: str,
        collection: str,
        query_vector: Any,
        *,
        top_k: int = 10,
        min_score: float = 0.0,
    ) -> list[SpanVectorHit]:
        """Exact cosine nearest child spans scoped to one tenant/collection."""
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(query))
        if query.size == 0 or norm <= 0 or top_k <= 0:
            return []
        query = query / norm
        with self._lock:
            rows = self._conn.execute(
                "SELECT user_id, collection, memory_id, span_id, span_index, "
                "char_start, char_end, text_sha256, dimension, embedding "
                "FROM hierarchy_span_vectors WHERE user_id = ? AND collection = ?",
                (user_id, collection),
            ).fetchall()
        hits: list[SpanVectorHit] = []
        for row in rows:
            if int(row["dimension"]) != int(query.size):
                continue
            vector = np.frombuffer(row["embedding"], dtype=np.float32)
            if vector.size != query.size:
                continue
            score = float(np.dot(query, vector))
            if score < min_score:
                continue
            hits.append(
                SpanVectorHit(
                    user_id=str(row["user_id"]),
                    collection=str(row["collection"]),
                    memory_id=str(row["memory_id"]),
                    span_id=str(row["span_id"]),
                    span_index=int(row["span_index"]),
                    char_start=int(row["char_start"]),
                    char_end=int(row["char_end"]),
                    text_sha256=str(row["text_sha256"]),
                    score=score,
                )
            )
        hits.sort(key=lambda item: (-item.score, item.memory_id, item.span_index))
        return hits[:top_k]

    def search_parent_spans(
        self,
        user_id: str,
        collection: str,
        query_vector: Any,
        *,
        top_k_parents: int = 5,
        max_spans_per_parent: int = 3,
        min_score: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Group child hits by parent memory and return multi-span parent evidence."""
        if top_k_parents <= 0 or max_spans_per_parent <= 0:
            return []
        hits = self.search(
            user_id,
            collection,
            query_vector,
            top_k=max(1, top_k_parents * max_spans_per_parent * 4),
            min_score=min_score,
        )
        grouped: dict[str, list[SpanVectorHit]] = {}
        for hit in hits:
            grouped.setdefault(hit.memory_id, []).append(hit)
        parents: list[dict[str, Any]] = []
        for memory_id, parent_hits in grouped.items():
            selected = parent_hits[:max_spans_per_parent]
            parents.append(
                {
                    "memory_id": memory_id,
                    "parent_memory_id": memory_id,
                    "score": max(hit.score for hit in selected),
                    "root_node_id": f"memory:{memory_id}",
                    "spans": [hit.to_dict() for hit in selected],
                }
            )
        parents.sort(key=lambda item: (-float(item["score"]), str(item["memory_id"])))
        return parents[:top_k_parents]
