"""Tenant-filtered Qdrant ANN child-span vector index.

Raw evidence remains in the parent Qdrant collections. This derived index stores
child-span vectors in a dedicated Qdrant collection with tenant/collection
payload filters and no raw span text. Each span point carries exact character
offsets, exact-slice SHA-256, provenance and embedding model/dimension metadata
so parent hydration and multi-span excerpt selection can reconstruct evidence
without answer leakage.

The legacy SQLite ``SpanVectorIndex`` below remains available as a bounded
small-scale reference/test backend, but is deprecated for production use.

Durability model:
* Mutations are recorded in a SQLite outbox before Qdrant writes.
* Each ``(user_id, collection)`` scope has an independent checkpoint advanced
  only through contiguous durable change-log events with CAS + fencing tokens.
* Failed writes stay pending for idempotent retries; exhausted retries become
  visible dead-letter rows and mark indexing not ready.
* Deletions remove every child span and record verification; reconciliation
  refuses to recreate spans for tombstoned/absent/inactive parents.
* Model/dimension/collection signature changes invalidate the scope and purge
  stale vectors rather than mixing incompatible vectors.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, cast

import numpy as np

from hippocampai.hierarchy import HIERARCHY_SCHEMA_VERSION, hierarchy_is_current
from hippocampai.hierarchy.span_index_state import (
    SpanIndexModelMismatch,
    SpanIndexStateConflict,
    SpanIndexStateStore,
)

logger = logging.getLogger(__name__)

SPAN_VECTOR_BACKEND_QDRANT = "qdrant"
SPAN_VECTOR_BACKEND_SQLITE = "sqlite"
SPAN_INDEX_SCHEMA_VERSION = 2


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
    index_generation: int
    score: float
    parent_version: Optional[str] = None
    parent_text_sha256: Optional[str] = None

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
            "index_generation": self.index_generation,
            "parent_version": self.parent_version,
            "parent_text_sha256": self.parent_text_sha256,
            "score": round(self.score, 6),
            "root_node_id": root_node_id or f"memory:{self.memory_id}",
            "offset_unit": "character",
            "offset_basis": "raw_memory_text",
        }


class SpanVectorIndex:
    """Deprecated SQLite exact-cosine child-span vector index (test/reference only).

    Production retrieval must use :class:`QdrantSpanVectorIndex`, which performs
    tenant-filtered ANN search instead of loading every tenant vector into
    Python memory. This class remains for small-scale compatibility and the
    Phase 37 unit contract tests.
    """

    backend = SPAN_VECTOR_BACKEND_SQLITE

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

    def delete_memories_batch(
        self, user_id: str, collection: str, memory_ids: Sequence[str]
    ) -> int:
        """Bulk-remove many memories' spans in one SQLite transaction."""
        ids = list(dict.fromkeys(str(item) for item in memory_ids if item))
        if not ids:
            return 0
        removed = 0
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for start in range(0, len(ids), 200):
                    chunk = ids[start : start + 200]
                    placeholders = ",".join("?" for _ in chunk)
                    cursor = self._conn.execute(
                        f"DELETE FROM hierarchy_span_vectors "
                        f"WHERE user_id = ? AND collection = ? AND memory_id IN ({placeholders})",
                        (user_id, collection, *chunk),
                    )
                    removed += int(cursor.rowcount or 0)
                self._conn.commit()
                return removed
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
        for raw_item in items:
            if len(raw_item) >= 6:
                user_id, collection, memory_id, text, hierarchy, _parent_version = raw_item[:6]
            else:
                user_id, collection, memory_id, text, hierarchy = raw_item[:5]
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
                    index_generation=0,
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


# ---------------------------------------------------------------------------
# Qdrant-backed production child-span index
# ---------------------------------------------------------------------------


class _SpanSyncScheduler:
    """Bounded coalescing background worker for child-span index sync.

    Recall never blocks on embedding/rebuild work when background mode is
    selected: callers enqueue a coalesced per-scope task and immediately use
    parent retrieval as the deterministic fallback until the scope is ready.
    """

    def __init__(
        self,
        max_queue: int = 64,
        max_batches: int = 2,
        step_budget_seconds: float = 0.5,
    ) -> None:
        import heapq

        self._heapq = heapq
        self.max_queue = max(1, int(max_queue))
        self.max_batches = max(1, int(max_batches))
        self.step_budget_seconds = max(0.01, float(step_budget_seconds))
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._heap: list[tuple[int, int, str, Callable[[], dict[str, Any]]]] = []
        self._queued_keys: set[str] = set()
        self._active_key: Optional[str] = None
        self._seq = 0
        self._stop = False
        self._thread: Optional[threading.Thread] = None
        self.stats: dict[str, Any] = {
            "queued": 0,
            "running": 0,
            "completed": 0,
            "failed": 0,
            "dropped": 0,
            "coalesced": 0,
            "requeued": 0,
            "last_error": None,
            "last_sync_at": None,
        }

    def _ensure_started_locked(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop = False
        self._thread = threading.Thread(
            target=self._run,
            name="hippocampai-span-sync",
            daemon=True,
        )
        self._thread.start()

    def submit(
        self,
        key: str,
        priority: int,
        task_fn: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        with self._condition:
            self._ensure_started_locked()
            if key == self._active_key or key in self._queued_keys:
                self.stats["coalesced"] += 1
                return {"scheduled": False, "coalesced": True}
            if len(self._heap) >= self.max_queue:
                # Keep higher-priority/newer scopes; drop the lowest-priority
                # queued task (or the new task when it is lower priority).
                victim_index = min(
                    range(len(self._heap)),
                    key=lambda idx: (-self._heap[idx][0], -self._heap[idx][1]),
                )
                victim = self._heap[victim_index]
                victim_priority = -victim[0]
                if victim_priority >= int(priority):
                    self.stats["dropped"] += 1
                    return {"scheduled": False, "dropped_scope": True}
                self._heap.pop(victim_index)
                self._heapq.heapify(self._heap)
                self._queued_keys.discard(victim[2])
                self.stats["dropped"] += 1
            self._queued_keys.add(key)
            self._seq += 1
            self._heapq.heappush(
                self._heap, (-int(priority), self._seq, key, task_fn)
            )
            self.stats["queued"] = len(self._heap)
            self._condition.notify()
            return {"scheduled": True, "coalesced": False}

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._heap and not self._stop:
                    self._condition.wait(timeout=0.5)
                if self._stop and not self._heap:
                    self._active_key = None
                    self.stats["running"] = 0
                    self._condition.notify_all()
                    return
                _neg_priority, _seq, key, task_fn = self._heapq.heappop(self._heap)
                self._queued_keys.discard(key)
                self._active_key = key
                self.stats["running"] = 1
                self.stats["queued"] = len(self._heap)
            result: Optional[dict[str, Any]] = None
            error: Optional[str] = None
            try:
                result = task_fn() or {}
            except Exception as exc:  # noqa: BLE001 - background task failure is isolated
                error = f"{type(exc).__name__}: {exc}"
            with self._condition:
                self._active_key = None
                self.stats["running"] = 0
                if error is not None:
                    self.stats["failed"] += 1
                    self.stats["last_error"] = error[:500]
                    logger.warning("Background span index sync failed: %s", error)
                else:
                    self.stats["completed"] += 1
                    self.stats["last_sync_at"] = time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                    )
                    self.stats["last_error"] = None
                    current_result = result if isinstance(result, dict) else {}
                    if current_result.get("more_work") and not self._stop:
                        priority = int(current_result.get("priority") or 1)
                        self.stats["requeued"] += 1
                        if len(self._heap) < self.max_queue:
                            self._queued_keys.add(key)
                            self._seq += 1
                            self._heapq.heappush(
                                self._heap,
                                (-priority, self._seq, key, task_fn),
                            )
                            self.stats["queued"] = len(self._heap)
                self._condition.notify_all()
            # Cooperative fairness yield between background sync batches.
            time.sleep(0.001)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self.stats,
                "queued": len(self._heap),
                "running": 1 if self._active_key else 0,
                "max_queue": self.max_queue,
            }

    def wait_until_idle(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._condition:
            while self._heap or self._active_key:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(timeout=min(remaining, 0.1))
            return True

    def shutdown(self, timeout: float = 2.0) -> None:
        with self._condition:
            self._stop = True
            self._condition.notify_all()
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.1, float(timeout)))


class QdrantSpanVectorIndex:
    """Tenant-filtered Qdrant ANN index for independently searchable child spans."""

    backend = SPAN_VECTOR_BACKEND_QDRANT

    def __init__(
        self,
        qdrant_store: Any,
        *,
        dimension: int,
        model_id: str,
        span_collection: Optional[str] = None,
        state_store: Optional[SpanIndexStateStore] = None,
        state_db_path: Optional[str] = None,
        parent_collections: Optional[Sequence[str]] = None,
        min_span_chars: int = 1,
        hnsw_m: Optional[int] = None,
        ef_construction: Optional[int] = None,
        ef_search: Optional[int] = None,
        indexing_threshold: Optional[int] = None,
        rebuild_page_size: int = 64,
        embed_batch_spans: int = 64,
        embed_batch_chars: int = 8192,
        sync_queue_size: int = 64,
        sync_max_batches: int = 2,
        sync_step_budget_seconds: float = 0.5,
    ) -> None:
        self.qdrant = qdrant_store
        client = getattr(qdrant_store, "client", None)
        if client is None:
            raise ValueError("QdrantSpanVectorIndex requires a QdrantStore with a client")
        self.client = client
        self.dimension = int(dimension)
        if self.dimension <= 0:
            raise ValueError("dimension must be positive")
        self.model_id = str(model_id or "unknown")
        self.min_span_chars = max(1, int(min_span_chars))
        self.span_collection = (
            span_collection
            or f"{getattr(qdrant_store, 'collection_facts', 'hippocampai_facts')}__span_vectors"
        )
        facts = getattr(qdrant_store, "collection_facts", None)
        prefs = getattr(qdrant_store, "collection_prefs", None)
        if parent_collections is not None:
            self.parent_collections = tuple(str(item) for item in parent_collections)
        else:
            self.parent_collections = tuple(
                item for item in (facts, prefs) if isinstance(item, str) and item
            )
        if not self.parent_collections:
            self.parent_collections = ("facts", "prefs")
        self.hnsw_m = int(hnsw_m or getattr(qdrant_store, "hnsw_m", None) or 48)
        self.ef_construction = int(
            ef_construction or getattr(qdrant_store, "ef_construction", None) or 256
        )
        self.ef_search = int(ef_search or getattr(qdrant_store, "ef_search", None) or 128)
        threshold = (
            indexing_threshold
            if indexing_threshold is not None
            else getattr(qdrant_store, "indexing_threshold", 1000)
        )
        self.indexing_threshold = int(threshold or 0)
        self.rebuild_page_size = max(1, int(rebuild_page_size))
        self.embed_batch_spans = max(1, int(embed_batch_spans))
        self.embed_batch_chars = max(256, int(embed_batch_chars))
        self.sync_queue_size = max(1, int(sync_queue_size))
        self.sync_max_batches = max(1, int(sync_max_batches))
        self.sync_step_budget_seconds = max(0.01, float(sync_step_budget_seconds))
        self._scheduler: Optional[_SpanSyncScheduler] = None
        self._scheduler_lock = threading.Lock()
        if state_store is not None:
            self.state = state_store
            self._owns_state = False
        else:
            resolved_path = state_db_path
            if not resolved_path:
                digest = hashlib.sha256(
                    f"{self.span_collection}\x00{self.dimension}\x00{self.model_id}".encode()
                ).hexdigest()[:12]
                resolved_path = str(
                    Path(tempfile.gettempdir())
                    / f"hippocampai_span_state_{digest}.db"
                )
            self.state = SpanIndexStateStore(str(resolved_path))
            self._owns_state = True
        self.last_sync: dict[str, Any] = {
            "rebuilt": 0,
            "event_batches": 0,
            "changed_ids": 0,
            "fetch_failures": 0,
            "version_gap_fallbacks": 0,
            "outbox_enqueued": 0,
            "outbox_completed": 0,
            "outbox_failed": 0,
            "signature_resets": 0,
        }
        self._ensure_collection()

    # -- collection / filter helpers ------------------------------------------------

    def _ensure_collection(self) -> bool:
        from qdrant_client.models import (
            Distance,
            HnswConfigDiff,
            OptimizersConfigDiff,
            PayloadSchemaType,
            VectorParams,
            WalConfigDiff,
        )

        created = False
        try:
            exists = bool(self.client.collection_exists(self.span_collection))
        except Exception:  # noqa: BLE001
            exists = False
        if not exists:
            try:
                self.client.create_collection(
                    collection_name=self.span_collection,
                    vectors_config=VectorParams(
                        size=self.dimension, distance=Distance.COSINE
                    ),
                    hnsw_config=HnswConfigDiff(
                        m=self.hnsw_m, ef_construct=self.ef_construction
                    ),
                    optimizers_config=OptimizersConfigDiff(
                        indexing_threshold=self.indexing_threshold
                    ),
                    wal_config=WalConfigDiff(wal_capacity_mb=32),
                )
                created = True
                logger.info("Created span vector collection '%s'", self.span_collection)
            except Exception as exc:  # noqa: BLE001
                if "already exists" not in str(exc).lower():
                    raise
        else:
            self._validate_collection_dimension()
        for field, schema in (
            ("user_id", PayloadSchemaType.KEYWORD),
            ("collection", PayloadSchemaType.KEYWORD),
            ("memory_id", PayloadSchemaType.KEYWORD),
            ("span_id", PayloadSchemaType.KEYWORD),
            ("model_id", PayloadSchemaType.KEYWORD),
            ("dimension", PayloadSchemaType.INTEGER),
            ("schema_version", PayloadSchemaType.INTEGER),
            ("index_generation", PayloadSchemaType.INTEGER),
        ):
            try:
                self.client.create_payload_index(
                    collection_name=self.span_collection,
                    field_name=field,
                    field_schema=schema,
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "Could not ensure span payload index %s: %s", field, exc
                )
        if created:
            reset = self.state.invalidate_backend(
                backend=SPAN_VECTOR_BACKEND_QDRANT,
                span_collection=self.span_collection,
            )
            if reset:
                logger.info(
                    "Invalidated %d span scope checkpoint(s) after recreating '%s'",
                    reset,
                    self.span_collection,
                )
        return created

    def _validate_collection_dimension(self) -> None:
        try:
            info = self.client.get_collection(self.span_collection)
            params = getattr(getattr(info, "config", None), "params", None)
            vectors = getattr(params, "vectors", None)
            size = getattr(vectors, "size", None)
            if size is not None and int(size) != self.dimension:
                raise SpanIndexModelMismatch(
                    f"Span collection '{self.span_collection}' has dimension {size}, "
                    f"configured dimension is {self.dimension}; migrate/recreate the "
                    "span collection before enabling the new embedding model"
                )
            if hasattr(vectors, "size"):
                pass
            elif isinstance(vectors, dict):
                for config in vectors.values():
                    config_size = getattr(config, "size", None)
                    if config_size is not None and int(config_size) != self.dimension:
                        raise SpanIndexModelMismatch(
                            f"Span collection '{self.span_collection}' has dimension "
                            f"{config_size}, configured dimension is {self.dimension}"
                        )
        except SpanIndexModelMismatch:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not validate span collection dimension: %s", exc)

    @staticmethod
    def _condition(key: str, value: Any) -> Any:
        from qdrant_client.models import FieldCondition, MatchValue

        return FieldCondition(key=key, match=MatchValue(value=value))

    def _span_filter(
        self,
        user_id: str,
        *,
        collection: Optional[str],
        memory_id: Optional[str] = None,
        memory_ids: Optional[Sequence[str]] = None,
        span_ids: Optional[Sequence[str]] = None,
        include_signature: bool = False,
        exclude_span_ids: Optional[Sequence[str]] = None,
        index_generation: Optional[int] = None,
    ) -> Any:
        from qdrant_client.models import FieldCondition, Filter, MatchAny

        must: list[Any] = [self._condition("user_id", user_id)]
        if collection is not None:
            must.append(self._condition("collection", collection))
        if memory_id is not None:
            must.append(self._condition("memory_id", memory_id))
        if memory_ids is not None:
            must.append(
                FieldCondition(key="memory_id", match=MatchAny(any=list(memory_ids)))
            )
        if span_ids is not None:
            must.append(FieldCondition(key="span_id", match=MatchAny(any=list(span_ids))))
        if include_signature:
            must.append(self._condition("model_id", self.model_id))
            must.append(self._condition("dimension", self.dimension))
            must.append(
                self._condition("schema_version", SPAN_INDEX_SCHEMA_VERSION)
            )
        if index_generation is not None:
            must.append(self._condition("index_generation", int(index_generation)))
        must_not: Optional[list[Any]] = None
        if exclude_span_ids:
            must_not = [
                FieldCondition(key="span_id", match=MatchAny(any=list(exclude_span_ids)))
            ]
        return Filter(must=must, must_not=cast(Any, must_not))

    def _collection_exists(self) -> bool:
        try:
            return bool(self.client.collection_exists(self.span_collection))
        except Exception:  # noqa: BLE001
            return False

    def _count_points(self, query_filter: Any = None) -> int:
        if not self._collection_exists():
            return 0
        try:
            result = self.client.count(
                collection_name=self.span_collection,
                count_filter=query_filter,
                exact=True,
            )
            return int(getattr(result, "count", 0) or 0)
        except Exception:  # noqa: BLE001
            return 0

    def _delete_by_filter(self, query_filter: Any, *, count_before: bool = True) -> int:
        from qdrant_client.models import FilterSelector

        if not self._collection_exists():
            return 0
        before = 0
        if count_before:
            before = self._count_points(query_filter)
            if before <= 0:
                return 0
        self.client.delete(
            collection_name=self.span_collection,
            points_selector=FilterSelector(filter=query_filter),
        )
        return before

    def _scope_signature(self, user_id: str, collection: str) -> dict[str, Any]:
        return self.state.ensure_scope_signature(
            user_id,
            collection,
            backend=SPAN_VECTOR_BACKEND_QDRANT,
            span_collection=self.span_collection,
            model_id=self.model_id,
            dimension=self.dimension,
            schema_version=SPAN_INDEX_SCHEMA_VERSION,
        )

    def _published_generation(self, user_id: str, collection: str) -> int:
        state = self.state.get_scope_state(
            user_id, collection, backend=SPAN_VECTOR_BACKEND_QDRANT
        )
        return int(state["published_generation"]) if state is not None else 0

    def _purge_scope_points(self, user_id: str, collection: Optional[str] = None) -> int:
        query_filter = self._span_filter(user_id, collection=collection)
        return self._delete_by_filter(query_filter)

    def _write_scope_signature(self, user_id: str, collection: str) -> None:
        result = self._scope_signature(user_id, collection)
        if result.get("signature_changed"):
            previous = result.get("previous") or {}
            if previous:
                purged = self._purge_scope_points(user_id, collection)
                logger.info(
                    "Span index signature changed for %s/%s (%s/%s -> %s/%s); "
                    "purged %d stale span points and reset checkpoint",
                    user_id,
                    collection,
                    previous.get("model_id"),
                    previous.get("dimension"),
                    self.model_id,
                    self.dimension,
                    purged,
                )
            self.last_sync["signature_resets"] = int(
                self.last_sync.get("signature_resets", 0)
            ) + 1

    # -- point construction / writing -----------------------------------------------

    def _point_id(
        self,
        user_id: str,
        collection: str,
        memory_id: str,
        span_id: str,
        generation: int = 0,
    ) -> str:
        return str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                ":".join(
                    (
                        "hippocampai",
                        "span",
                        user_id,
                        collection,
                        memory_id,
                        span_id,
                        self.model_id,
                        str(self.dimension),
                        str(int(generation)),
                    )
                ),
            )
        )

    def _build_points(
        self,
        user_id: str,
        collection: str,
        memory_id: str,
        text: str,
        hierarchy: dict[str, Any],
        entries: list[tuple[dict[str, Any], str, str]],
        vectors: Sequence[Any],
        *,
        now: str,
        generation: int = 0,
        parent_version: Optional[str] = None,
    ) -> list[Any]:
        from qdrant_client.models import PointStruct

        root = hierarchy.get("root_node") or {}
        provenance_base = {
            "schema_version": HIERARCHY_SCHEMA_VERSION,
            "root_node_id": root.get("node_id") or f"memory:{memory_id}",
            "session_node_id": hierarchy.get("session_node_id"),
            "memory_id": memory_id,
        }
        points: list[Any] = []
        parent_text_digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        for (item, _piece, digest), raw_vector in zip(entries, vectors, strict=True):
            vector = np.asarray(raw_vector, dtype=np.float32).reshape(-1)
            if vector.size == 0 or not np.all(np.isfinite(vector)):
                continue
            if int(vector.size) != self.dimension:
                raise SpanIndexModelMismatch(
                    f"Embedding dimension {int(vector.size)} != span index dimension "
                    f"{self.dimension} for model '{self.model_id}'"
                )
            norm = float(np.linalg.norm(vector))
            if norm <= 0:
                continue
            vector = vector / norm
            span_id = str(
                item.get("node_id")
                or f"span:{memory_id}:{item.get('index', len(points)):03d}"
            )
            span_index = int(item.get("index", len(points)))
            start = int(item["char_start"])
            end = int(item["char_end"])
            payload = {
                "user_id": user_id,
                "collection": collection,
                "memory_id": memory_id,
                "parent_memory_id": memory_id,
                "span_id": span_id,
                "span_index": span_index,
                "char_start": start,
                "char_end": end,
                "text_sha256": digest,
                "offset_unit": "character",
                "offset_basis": "raw_memory_text",
                "dimension": self.dimension,
                "model_id": self.model_id,
                "schema_version": SPAN_INDEX_SCHEMA_VERSION,
                "index_generation": int(generation),
                "parent_version": parent_version,
                "parent_text_sha256": parent_text_digest,
                "root_node_id": provenance_base["root_node_id"],
                "session_node_id": provenance_base.get("session_node_id"),
                "node_type": item.get("node_type"),
                "speaker": item.get("speaker"),
                "provenance": {
                    **provenance_base,
                    "span_id": span_id,
                    "span_index": span_index,
                    "node_type": item.get("node_type"),
                    "speaker": item.get("speaker"),
                    "index_generation": int(generation),
                    "indexed_at": now,
                },
            }
            points.append(
                PointStruct(
                    id=self._point_id(
                        user_id, collection, memory_id, span_id, generation
                    ),
                    vector=vector.tolist(),
                    payload=payload,
                )
            )
        return points

    def _upsert_points(self, points: list[Any]) -> None:
        if not points:
            return
        for start in range(0, len(points), 256):
            self.client.upsert(
                collection_name=self.span_collection,
                points=points[start : start + 256],
            )

    def _replace_points(
        self,
        user_id: str,
        collection: str,
        memory_id: str,
        points: list[Any],
        *,
        generation: Optional[int] = None,
        lease_guard: Optional[Callable[[], Any]] = None,
    ) -> None:
        # Generation-scoped delete + upsert. Rebuild workers write to a fresh
        # unpublished generation so a kill between delete and upsert never
        # destroys the currently published generation. Lease/fencing is checked
        # immediately before each external Qdrant mutation.
        target_generation = (
            int(generation)
            if generation is not None
            else self._published_generation(user_id, collection)
        )
        if lease_guard is not None:
            lease_guard()
        self._delete_by_filter(
            self._span_filter(
                user_id,
                collection=collection,
                memory_id=memory_id,
                include_signature=True,
                index_generation=target_generation,
            ),
            count_before=False,
        )
        if lease_guard is not None:
            lease_guard()
        self._upsert_points(points)

    # -- lifecycle API used by retriever --------------------------------------------

    def upsert_memory_spans(
        self,
        user_id: str,
        collection: str,
        memory_id: str,
        text: str,
        hierarchy: Optional[dict[str, Any]],
        embed_fn: Callable[[str], Any],
        *,
        min_chars: Optional[int] = None,
        parent_version: Optional[str] = None,
    ) -> int:
        entries = SpanVectorIndex._prepare_entries(
            memory_id,
            text,
            hierarchy,
            min_chars=self.min_span_chars if min_chars is None else min_chars,
        )
        if not entries or not isinstance(hierarchy, dict):
            return 0
        self._write_scope_signature(user_id, collection)
        operation_id = self.state.enqueue_outbox(
            user_id, collection, memory_id, "upsert", metadata={"span_count": len(entries)}
        )
        self.last_sync["outbox_enqueued"] += 1
        try:
            generation = self._published_generation(user_id, collection)
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            vectors = [embed_fn(piece) for _node, piece, _digest in entries]
            points = self._build_points(
                user_id,
                collection,
                memory_id,
                text,
                hierarchy,
                entries,
                vectors,
                now=now,
                generation=generation,
                parent_version=parent_version,
            )
            self._replace_points(
                user_id, collection, memory_id, points, generation=generation
            )
            after = self._count_points(
                self._span_filter(
                    user_id,
                    collection=collection,
                    memory_id=memory_id,
                    include_signature=True,
                    index_generation=generation,
                )
            )
            if after != len(points):
                raise RuntimeError(
                    f"Span upsert verification failed for {memory_id}: "
                    f"expected {len(points)}, found {after}"
                )
        except Exception as exc:  # noqa: BLE001
            self.state.fail_unleased_outbox(operation_id, str(exc), retry=True)
            self.last_sync["outbox_failed"] += 1
            logger.warning(
                "Span vector write failed for %s/%s; retained durable outbox intent: %s",
                user_id,
                memory_id,
                exc,
            )
            raise
        self._complete_unleased_outbox(operation_id)
        return len(points)

    def upsert_memory_spans_batch(
        self,
        items: list[tuple[Any, ...]],
        embed_many_fn: Callable[[list[str]], Any],
        *,
        min_chars: Optional[int] = None,
        lease_guard: Optional[Callable[[], Any]] = None,
    ) -> dict[tuple[str, str, str], int]:
        """Bulk-embed and write child spans with bounded per-scope Qdrant ops.

        Supports 5-tuples ``(user_id, collection, memory_id, text, hierarchy)``
        and optional 6th ``parent_version`` (for stale parent-write detection).
        All span pieces are embedded once; delete, upsert and verification are
        issued once per scope group instead of per memory, drastically reducing
        round trips while keeping durable outbox intent and verification.
        """
        if not items:
            return {}
        threshold = self.min_span_chars if min_chars is None else min_chars
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        prepared: list[
            tuple[
                str,
                str,
                str,
                str,
                dict[str, Any],
                list[tuple[dict[str, Any], str, str]],
                Optional[str],
            ]
        ] = []
        all_pieces: list[str] = []
        for raw in items:
            if len(raw) >= 6:
                user_id, collection, memory_id, text, hierarchy, parent_version = raw[:6]
            else:
                user_id, collection, memory_id, text, hierarchy = raw[:5]
                parent_version = None
            if not isinstance(hierarchy, dict):
                continue
            entries = SpanVectorIndex._prepare_entries(
                memory_id, str(text), hierarchy, min_chars=threshold
            )
            if not entries:
                continue
            parsed_parent_version = (
                str(parent_version) if parent_version is not None else None
            )
            prepared.append(
                (
                    str(user_id),
                    str(collection),
                    str(memory_id),
                    str(text),
                    hierarchy,
                    entries,
                    parsed_parent_version,
                )
            )
            all_pieces.extend(piece for _node, piece, _digest in entries)
        if not prepared:
            return {}
        scopes: dict[tuple[str, str], int] = {}
        for user_id, collection, _memory_id, _text, _hierarchy, _entries, _pv in prepared:
            scope_key = (user_id, collection)
            if scope_key not in scopes:
                self._write_scope_signature(user_id, collection)
                scopes[scope_key] = self._published_generation(user_id, collection)
        by_scope: dict[tuple[str, str], list[int]] = {}
        for index, item in enumerate(prepared):
            by_scope.setdefault((item[0], item[1]), []).append(index)
        operation_ids: list[Optional[str]] = [None] * len(prepared)
        for (user_id, collection), indexes in by_scope.items():
            scope_ops = self.state.enqueue_outbox_batch(
                [
                    {
                        "user_id": user_id,
                        "collection": collection,
                        "memory_id": prepared[i][2],
                        "action": "upsert",
                        "metadata": {"span_count": len(prepared[i][5])},
                    }
                    for i in indexes
                ]
            )
            self.last_sync["outbox_enqueued"] += len(scope_ops)
            for i, operation_id in zip(indexes, scope_ops, strict=True):
                operation_ids[i] = operation_id
        try:
            if lease_guard is not None:
                lease_guard()
            vectors = embed_many_fn(all_pieces)
            if lease_guard is not None:
                lease_guard()
            if len(vectors) != len(all_pieces):
                raise ValueError(
                    "span batch embedder returned unexpected vector count: "
                    f"{len(vectors) if hasattr(vectors, '__len__') else type(vectors)} "
                    f"!= {len(all_pieces)}"
                )
        except Exception as exc:  # noqa: BLE001
            all_ops = [op for op in operation_ids if op]
            failure_counts = self.state.fail_unleased_outbox_batch(
                all_ops, str(exc), retry=True
            )
            self.last_sync["outbox_failed"] += len(all_ops)
            if failure_counts.get("failed"):
                self.last_sync["outbox_dead_lettered"] = int(
                    self.last_sync.get("outbox_dead_lettered", 0)
                ) + int(failure_counts["failed"])
            raise
        cursor = 0
        counts: dict[tuple[str, str, str], int] = {}
        completed_ops: set[str] = set()
        try:
            for (user_id, collection), indexes in by_scope.items():
                generation = scopes[(user_id, collection)]
                scope_points: list[Any] = []
                scope_memory_ids: list[str] = []
                expected_total = 0
                for item_index in indexes:
                    (
                        _user,
                        _collection,
                        memory_id,
                        text,
                        hierarchy,
                        entries,
                        parent_version,
                    ) = prepared[item_index]
                    item_vectors = list(vectors[cursor : cursor + len(entries)])
                    cursor += len(entries)
                    points = self._build_points(
                        user_id,
                        collection,
                        memory_id,
                        text,
                        hierarchy,
                        entries,
                        item_vectors,
                        now=now,
                        generation=generation,
                        parent_version=parent_version,
                    )
                    scope_memory_ids.append(memory_id)
                    scope_points.extend(points)
                    expected_total += len(points)
                    counts[(user_id, collection, memory_id)] = len(points)
                if lease_guard is not None:
                    lease_guard()
                delete_filter = self._span_filter(
                    user_id,
                    collection=collection,
                    memory_ids=scope_memory_ids,
                    include_signature=True,
                    index_generation=generation,
                )
                self._delete_by_filter(delete_filter, count_before=False)
                if lease_guard is not None:
                    lease_guard()
                self._upsert_points(scope_points)
                after = self._count_points(
                    self._span_filter(
                        user_id,
                        collection=collection,
                        memory_ids=scope_memory_ids,
                        include_signature=True,
                        index_generation=generation,
                    )
                )
                if after != expected_total:
                    raise RuntimeError(
                        "Span batch upsert verification failed for "
                        f"{user_id}/{collection}: expected {expected_total}, found {after}"
                    )
                scope_ops = [
                    operation_ids[i]
                    for i in indexes
                    if operation_ids[i] is not None
                ]
                completed_ids = self.state.complete_unleased_outbox_batch(
                    [str(op) for op in scope_ops]
                )
                self.last_sync["outbox_completed"] += len(completed_ids)
                completed_ops.update(completed_ids)
            return counts
        except Exception as exc:  # noqa: BLE001
            remaining = [
                op for op in operation_ids if op and str(op) not in completed_ops
            ]
            if remaining:
                failed_counts = self.state.fail_unleased_outbox_batch(
                    [str(op) for op in remaining], str(exc), retry=True
                )
                self.last_sync["outbox_failed"] += len(remaining)
                if failed_counts.get("failed"):
                    self.last_sync["outbox_dead_lettered"] = int(
                        self.last_sync.get("outbox_dead_lettered", 0)
                    ) + int(failed_counts["failed"])
            logger.warning(
                "Span batch write failed for %s: %s", list(by_scope), exc
            )
            raise

    def _complete_unleased_outbox(self, operation_id: str) -> None:
        if not operation_id:
            return
        if self.state.complete_unleased_outbox(operation_id):
            self.last_sync["outbox_completed"] += 1

    def _parent_inactive(self, user_id: str, collection: str, memory_id: str) -> bool:
        payload = self._fetch_parent(collection, memory_id)
        if payload is None:
            return True
        if payload.get("user_id") not in (None, user_id):
            return True
        if payload.get("is_deleted") or payload.get("is_archived"):
            return True
        metadata = payload.get("metadata")
        if isinstance(metadata, dict):
            if (
                metadata.get("retracted")
                or metadata.get("quarantined")
                or (isinstance(metadata.get("trust"), dict) and metadata["trust"].get("quarantined"))
                or metadata.get("lineage_invalid")
                or metadata.get("lineage_status") == "invalid"
            ):
                return True
        return False

    def _fetch_parent(self, collection: str, memory_id: str) -> Optional[dict[str, Any]]:
        getter = getattr(self.qdrant, "get", None)
        if callable(getter):
            try:
                point = getter(collection, memory_id)
            except Exception:  # noqa: BLE001
                point = None
            if point is None:
                return None
            payload = point.get("payload") if isinstance(point, dict) else None
            if isinstance(payload, dict):
                return payload
        get_many = getattr(self.qdrant, "get_many", None)
        if callable(get_many):
            try:
                points = get_many(collection, [memory_id])
            except Exception:  # noqa: BLE001
                return None
            for point in points or []:
                if str(point.get("id")) == str(memory_id) and isinstance(
                    point.get("payload"), dict
                ):
                    return point["payload"]
        return None

    def _delete_memory_internal(
        self,
        user_id: str,
        memory_id: str,
        collection: Optional[str],
        *,
        record_verification: bool = True,
        require_parent_inactive: bool = False,
    ) -> tuple[int, bool]:
        if collection is None:
            targets = list(self.parent_collections)
            removed = 0
            for target in targets:
                filt = self._span_filter(user_id, collection=target, memory_id=memory_id)
                removed += self._delete_by_filter(filt)
            remaining = self._count_points(
                self._span_filter(user_id, collection=None, memory_id=memory_id)
            )
            spans_deleted = remaining == 0
            if record_verification:
                for target in targets:
                    parent_inactive = self._parent_inactive(user_id, target, memory_id)
                    self.state.record_deletion_verification(
                        user_id,
                        target,
                        memory_id,
                        spans_deleted=spans_deleted,
                        parent_inactive=parent_inactive,
                    )
            if require_parent_inactive:
                parent_ok = all(
                    self._parent_inactive(user_id, target, memory_id) for target in targets
                )
                return removed, spans_deleted and parent_ok
            return removed, spans_deleted
        filt = self._span_filter(user_id, collection=collection, memory_id=memory_id)
        removed = self._delete_by_filter(filt)
        remaining = self._count_points(filt)
        spans_deleted = remaining == 0
        parent_inactive = self._parent_inactive(user_id, collection, memory_id)
        if record_verification:
            self.state.record_deletion_verification(
                user_id,
                collection,
                memory_id,
                spans_deleted=spans_deleted,
                parent_inactive=parent_inactive,
            )
        verified = spans_deleted and (parent_inactive or not require_parent_inactive)
        return removed, verified

    def delete_memory(
        self,
        user_id: str,
        memory_id: str,
        collection: Optional[str] = None,
        *,
        enqueue_outbox: bool = True,
        lease_guard: Optional[Callable[[], Any]] = None,
    ) -> int:
        targets = [collection] if collection is not None else list(self.parent_collections)
        operation_ids: list[tuple[str, str]] = []
        if enqueue_outbox:
            for target in targets:
                operation_ids.append(
                    (
                        target,
                        self.state.enqueue_outbox(
                            user_id, target, memory_id, "delete", metadata={"reason": "delete"}
                        ),
                    )
                )
                self.last_sync["outbox_enqueued"] += 1
        try:
            if lease_guard is not None:
                lease_guard()
            removed, verified = self._delete_memory_internal(
                user_id, memory_id, collection, record_verification=True
            )
            if lease_guard is not None:
                lease_guard()
            if not verified:
                raise RuntimeError(
                    f"Span deletion verification failed for {user_id}/{memory_id}"
                )
        except Exception as exc:  # noqa: BLE001
            self.last_sync["outbox_failed"] += 1
            logger.warning(
                "Span vector deletion failed for %s/%s: %s", user_id, memory_id, exc
            )
            raise
        for _target, operation_id in operation_ids:
            self._complete_unleased_outbox(operation_id)
        return removed

    def delete_memories_batch(
        self,
        user_id: str,
        collection: str,
        memory_ids: Sequence[str],
        *,
        enqueue_outbox: bool = True,
        lease_guard: Optional[Callable[[], Any]] = None,
    ) -> int:
        """Delete child spans for many memories with one bounded Qdrant filter.

        Used when inline batch writes replace/remove stale derived spans (for
        example an updated memory that no longer has multi-span hierarchy).
        Durable delete intents are enqueued and completed once per scope batch,
        preserving retryability without per-memory round trips.
        """
        ids = list(dict.fromkeys(str(item) for item in memory_ids if item))
        if not ids:
            return 0
        operation_ids: list[str] = []
        if enqueue_outbox:
            operation_ids = self.state.enqueue_outbox_batch(
                [
                    {
                        "user_id": user_id,
                        "collection": collection,
                        "memory_id": memory_id,
                        "action": "delete",
                        "metadata": {"reason": "batch_cleanup"},
                    }
                    for memory_id in ids
                ]
            )
            self.last_sync["outbox_enqueued"] += len(operation_ids)
        try:
            if lease_guard is not None:
                lease_guard()
            query_filter = self._span_filter(
                user_id,
                collection=collection,
                memory_ids=ids,
            )
            removed = self._delete_by_filter(query_filter)
            if lease_guard is not None:
                lease_guard()
            remaining = self._count_points(query_filter)
            if remaining != 0:
                raise RuntimeError(
                    f"Span batch deletion verification failed for {user_id}/{collection}: "
                    f"{remaining} points remain"
                )
        except Exception as exc:  # noqa: BLE001
            if operation_ids:
                counts = self.state.fail_unleased_outbox_batch(
                    operation_ids, str(exc), retry=True
                )
                self.last_sync["outbox_failed"] += len(operation_ids)
                if counts.get("failed"):
                    self.last_sync["outbox_dead_lettered"] = int(
                        self.last_sync.get("outbox_dead_lettered", 0)
                    ) + int(counts["failed"])
            logger.warning(
                "Span batch deletion failed for %s/%s: %s", user_id, collection, exc
            )
            raise
        if operation_ids:
            completed = self.state.complete_unleased_outbox_batch(operation_ids)
            self.last_sync["outbox_completed"] += len(completed)
        return removed

    def delete_user(self, user_id: str) -> int:
        filt = self._span_filter(user_id, collection=None)
        removed = self._delete_by_filter(filt)
        remaining = self._count_points(filt)
        if remaining != 0:
            raise RuntimeError(
                f"Span user deletion verification failed for {user_id}: "
                f"{remaining} points remain"
            )
        self.state.delete_scope_state(user_id, None)
        return removed

    def delete_collection(self, collection: str) -> int:
        # user_id is mandatory in every filter; enforce collection-only deletion
        # through an explicit collection filter.
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        collection_filter = Filter(
            must=[FieldCondition(key="collection", match=MatchValue(value=collection))]
        )
        removed = self._delete_by_filter(collection_filter)
        if self._count_points(collection_filter) != 0:
            raise RuntimeError(
                f"Span collection deletion verification failed for {collection}"
            )
        # Invalidate scope checkpoints for every user in this logical collection.
        with self.state._lock:
            now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self.state._conn.execute(
                "UPDATE span_sync_state SET applied_version = 0, initialized = 0, "
                "published_generation = 0, lease_owner = NULL, lease_expires_at = NULL, "
                "fencing_token = fencing_token + 1, updated_at = ? "
                "WHERE collection = ? AND backend = ?",
                (
                    now_iso,
                    collection,
                    SPAN_VECTOR_BACKEND_QDRANT,
                ),
            )
            self.state._conn.execute(
                "UPDATE span_rebuild_jobs SET status = 'superseded', updated_at = ? "
                "WHERE collection = ? AND backend = ?",
                (now_iso, collection, SPAN_VECTOR_BACKEND_QDRANT),
            )
            self.state._conn.commit()
        return removed

    def clear(self) -> int:
        if not self._collection_exists():
            return 0
        try:
            count_result = self.client.count(
                collection_name=self.span_collection, exact=True
            )
            before = int(getattr(count_result, "count", 0) or 0)
        except Exception:  # noqa: BLE001
            before = 0
        try:
            self.client.delete_collection(collection_name=self.span_collection)
        except Exception as exc:  # noqa: BLE001
            if "not found" not in str(exc).lower() and "doesn't exist" not in str(exc).lower():
                raise
        self._ensure_collection_existing_only()
        self.state.invalidate_backend(
            backend=SPAN_VECTOR_BACKEND_QDRANT, span_collection=self.span_collection
        )
        return before

    def _ensure_collection_existing_only(self) -> None:
        # Recreate the empty collection after clear/delete_collection.
        try:
            exists = bool(self.client.collection_exists(self.span_collection))
        except Exception:  # noqa: BLE001
            exists = False
        if not exists:
            self._ensure_collection()

    def close(self) -> None:
        scheduler = self._scheduler
        if scheduler is not None:
            scheduler.shutdown()
            self._scheduler = None
        if self._owns_state:
            self.state.close()

    # -- search ----------------------------------------------------------------------

    def _signature_valid(self, user_id: str, collection: str) -> bool:
        try:
            self.state.validate_scope_signature(
                user_id,
                collection,
                backend=SPAN_VECTOR_BACKEND_QDRANT,
                span_collection=self.span_collection,
                model_id=self.model_id,
                dimension=self.dimension,
                schema_version=SPAN_INDEX_SCHEMA_VERSION,
            )
            return True
        except SpanIndexModelMismatch:
            return False

    def search(
        self,
        user_id: str,
        collection: str,
        query_vector: Any,
        *,
        top_k: int = 10,
        min_score: float = 0.0,
    ) -> list[SpanVectorHit]:
        """Tenant-filtered ANN nearest child spans from the Qdrant span collection."""
        if top_k <= 0:
            return []
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if query.size == 0 or int(query.size) != self.dimension:
            logger.warning(
                "Span vector query dimension %d != configured %d",
                int(query.size),
                self.dimension,
            )
            return []
        norm = float(np.linalg.norm(query))
        if not np.isfinite(norm) or norm <= 0:
            return []
        query = query / norm
        # Validate and derive published generation atomically from durable state;
        # if state is absent or signature/schema is stale, fall back to parent
        # retrieval (search must never error on stale derived state).
        try:
            state = self.state.validate_scope_signature(
                user_id,
                collection,
                backend=SPAN_VECTOR_BACKEND_QDRANT,
                span_collection=self.span_collection,
                model_id=self.model_id,
                dimension=self.dimension,
                schema_version=SPAN_INDEX_SCHEMA_VERSION,
            )
        except SpanIndexModelMismatch:
            existing_state = self.state.get_scope_state(
                user_id, collection, backend=SPAN_VECTOR_BACKEND_QDRANT
            )
            if existing_state is not None:
                logger.warning(
                    "Span index signature is stale for %s/%s (%s/%s != %s/%s); "
                    "rebuild required",
                    user_id,
                    collection,
                    existing_state.get("model_id"),
                    existing_state.get("dimension"),
                    self.model_id,
                    self.dimension,
                )
            return []
        published_generation = int(state.get("published_generation") or 0)
        if not self._collection_exists():
            return []
        from qdrant_client.http.exceptions import UnexpectedResponse
        from qdrant_client.models import SearchParams

        query_filter = self._span_filter(
            user_id,
            collection=collection,
            include_signature=True,
            index_generation=published_generation,
        )
        try:
            response = self.client.query_points(
                collection_name=self.span_collection,
                query=query.tolist(),
                limit=max(1, int(top_k)),
                query_filter=query_filter,
                search_params=SearchParams(hnsw_ef=self.ef_search)
                if self.ef_search
                else None,
                with_payload=True,
            )
            points = response.points
        except UnexpectedResponse as exc:
            if exc.status_code == 404:
                return []
            raise
        hits: list[SpanVectorHit] = []
        for point in points:
            payload = point.payload or {}
            if payload.get("user_id") != user_id or payload.get("collection") != collection:
                continue
            if (
                payload.get("model_id") != self.model_id
                or int(payload.get("dimension", -1)) != self.dimension
                or int(payload.get("schema_version", -1)) != SPAN_INDEX_SCHEMA_VERSION
                or int(payload.get("index_generation", 0)) != published_generation
            ):
                continue
            score = float(point.score)
            if score < min_score:
                continue
            hits.append(
                SpanVectorHit(
                    user_id=user_id,
                    collection=collection,
                    memory_id=str(payload.get("memory_id") or point.id),
                    span_id=str(payload.get("span_id") or ""),
                    span_index=int(payload.get("span_index", 0)),
                    char_start=int(payload.get("char_start", 0)),
                    char_end=int(payload.get("char_end", 0)),
                    text_sha256=str(payload.get("text_sha256") or ""),
                    index_generation=published_generation,
                    score=score,
                    parent_version=(
                        str(payload.get("parent_version"))
                        if payload.get("parent_version")
                        else None
                    ),
                    parent_text_sha256=(
                        str(payload.get("parent_text_sha256"))
                        if payload.get("parent_text_sha256")
                        else None
                    ),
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
        if top_k_parents <= 0 or max_spans_per_parent <= 0:
            return []
        hits = self.search(
            user_id,
            collection,
            query_vector,
            top_k=min(
                512,
                max(1, top_k_parents * max_spans_per_parent * 4),
            ),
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

    # -- readiness / status ----------------------------------------------------------

    def initialize_scope_checkpoint(
        self, user_id: str, collection: str, applied_version: int
    ) -> bool:
        """Initialize a fresh scope checkpoint after fully inline-indexed writes.

        Safe only for a fresh tenant whose complete mutation history was proven
        by the lexical write finalizer and whose inline span writes succeeded.
        Existing initialized checkpoints are never advanced here; contiguous
        event sync/rebuild remains authoritative for updates.
        """
        version = max(0, int(applied_version))
        if version <= 0:
            return False
        self._write_scope_signature(user_id, collection)
        state = self.state.get_scope_state(
            user_id, collection, backend=SPAN_VECTOR_BACKEND_QDRANT
        )
        if state is None or state["initialized"]:
            return False
        if not (
            state["span_collection"] == self.span_collection
            and state["model_id"] == self.model_id
            and state["dimension"] == self.dimension
            and int(state.get("index_schema_version") or 1) == SPAN_INDEX_SCHEMA_VERSION
        ):
            return False
        counts = self.state.outbox_counts(user_id=user_id)
        if any(int(counts.get(key) or 0) for key in ("pending", "in_progress", "failed")):
            return False
        try:
            self.state.apply_checkpoint(
                user_id,
                collection,
                expected_previous_version=0,
                new_version=version,
                initialized=True,
                backend=SPAN_VECTOR_BACKEND_QDRANT,
            )
            return True
        except SpanIndexStateConflict:
            return False

    def indexing_status(
        self,
        user_id: str,
        collection: str,
        *,
        durable: Optional[Any] = None,
    ) -> dict[str, Any]:
        state = self.state.get_scope_state(
            user_id, collection, backend=SPAN_VECTOR_BACKEND_QDRANT
        )
        signature_ok = bool(
            state
            and state["span_collection"] == self.span_collection
            and state["model_id"] == self.model_id
            and state["dimension"] == self.dimension
            and int(state.get("index_schema_version") or 1) == SPAN_INDEX_SCHEMA_VERSION
        )
        pending = self.state.list_outbox(
            status="pending", user_id=user_id, collection=collection, limit=10000
        )
        failed = self.state.list_outbox(
            status="failed", user_id=user_id, collection=collection, limit=10000
        )
        in_progress = self.state.list_outbox(
            status="in_progress", user_id=user_id, collection=collection, limit=10000
        )
        lag: Optional[int] = None
        if durable is not None and hasattr(durable, "get_user_write_version"):
            try:
                lag = max(
                    0,
                    int(durable.get_user_write_version(user_id))
                    - int(state["applied_version"] if state else 0),
                )
            except Exception:  # noqa: BLE001
                lag = None
        rebuild_job = self.state.get_rebuild_job(
            user_id, collection, backend=SPAN_VECTOR_BACKEND_QDRANT
        )
        rebuild_active = bool(
            rebuild_job
            and rebuild_job.get("status") in {"running", "paused", "failed"}
            and (
                state is None
                or int(rebuild_job.get("generation") or 0)
                != int(state.get("published_generation") or 0)
                or not bool(state.get("initialized"))
            )
        )
        scheduler_status = self.sync_status()
        sync_pending = int(scheduler_status.get("queued", 0) or 0)
        sync_running = int(scheduler_status.get("running", 0) or 0)
        ready = bool(
            signature_ok
            and state is not None
            and state["initialized"]
            and not pending
            and not failed
            and not in_progress
            and not rebuild_active
            and sync_pending == 0
            and sync_running == 0
            and (lag is None or lag == 0)
        )
        return {
            "ready": ready,
            "initialized": bool(state and state["initialized"]),
            "signature_valid": signature_ok,
            "applied_version": int(state["applied_version"]) if state else 0,
            "write_version_lag": lag,
            "pending": len(pending),
            "in_progress": len(in_progress),
            "failed": len(failed),
            "dead_letter": len(failed),
            "span_collection": self.span_collection,
            "model_id": self.model_id,
            "dimension": self.dimension,
            "schema_version": SPAN_INDEX_SCHEMA_VERSION,
            "published_generation": int(state["published_generation"]) if state else 0,
            "generation_counter": int(state["generation_counter"]) if state else 0,
            "rebuild_active": rebuild_active,
            "rebuild": (
                {
                    "status": rebuild_job["status"],
                    "generation": rebuild_job["generation"],
                    "cursor": rebuild_job["cursor"],
                    "processed_docs": rebuild_job["processed_docs"],
                    "processed_spans": rebuild_job["processed_spans"],
                    "total_docs": rebuild_job["total_docs"],
                    "last_error": rebuild_job["last_error"],
                    "updated_at": rebuild_job["updated_at"],
                }
                if rebuild_job
                else None
            ),
            "sync": scheduler_status,
            "sync_pending": sync_pending,
            "sync_running": sync_running,
            "last_error": state["last_error"] if state else None,
            "last_sync_at": state["last_sync_at"] if state else None,
            "collection_exists": self._collection_exists(),
            "fencing_token": int(state["fencing_token"]) if state else 0,
            "lease_owner": state["lease_owner"] if state else None,
        }

    def reset_scope(
        self,
        user_id: str,
        collection: str,
        *,
        purge: bool = True,
    ) -> dict[str, Any]:
        purged = self._purge_scope_points(user_id, collection) if purge else 0
        self.state.delete_scope_state(user_id, collection)
        self._write_scope_signature(user_id, collection)
        return {"purged_points": purged, "scope": f"{user_id}/{collection}"}

    # -- bounded streaming rebuild ---------------------------------------------------

    @staticmethod
    def _cursor_from_point(offset: Any) -> Optional[str]:
        if offset is None:
            return None
        return json.dumps({"kind": "point", "offset": offset}, default=str)

    @staticmethod
    def _index_cursor(index: int) -> Optional[str]:
        return json.dumps({"kind": "index", "index": int(index)})

    @staticmethod
    def _decode_cursor(cursor: Optional[str]) -> tuple[str, Any]:
        if not cursor:
            return "point", None
        try:
            parsed = json.loads(cursor)
            if isinstance(parsed, dict):
                if parsed.get("kind") == "index":
                    return "index", int(parsed.get("index", 0))
                return "point", parsed.get("offset")
            return "point", parsed
        except (ValueError, TypeError):
            return "point", cursor

    @staticmethod
    def _point_to_doc(
        point: Any, user_id: str
    ) -> Optional[tuple[str, str, dict[str, Any]]]:
        if isinstance(point, dict):
            payload = point.get("payload")
            point_id = point.get("id")
        else:
            payload = getattr(point, "payload", None)
            point_id = getattr(point, "id", None)
        if not isinstance(payload, dict) or payload.get("user_id") != user_id:
            return None
        if payload.get("is_deleted") or payload.get("is_archived"):
            return None
        if payload.get("retracted") or payload.get("quarantined"):
            return None
        metadata = payload.get("metadata")
        if isinstance(metadata, dict):
            if metadata.get("retracted") or metadata.get("quarantined"):
                return None
            trust = metadata.get("trust")
            if isinstance(trust, dict) and trust.get("quarantined"):
                return None
            if metadata.get("lineage_invalid") or metadata.get("lineage_status") == "invalid":
                return None
        text = payload.get("text")
        if not isinstance(text, str):
            return None
        hierarchy = payload.get("hierarchy")
        if not isinstance(hierarchy, dict) and isinstance(metadata, dict):
            hierarchy = metadata.get("hierarchy")
        if not isinstance(hierarchy, dict):
            return None
        nodes = hierarchy.get("nodes")
        if not isinstance(nodes, list) or len(nodes) < 2:
            return None
        memory_id = str(point_id or payload.get("id") or "")
        if not memory_id:
            return None
        return memory_id, text, hierarchy

    def _iter_scope_doc_pages(
        self,
        user_id: str,
        collection: str,
        *,
        scroll_fn: Optional[Callable[[str, str], list[dict[str, Any]]]],
        page_size: int,
        start_cursor: Optional[str],
    ) -> Any:
        """Yield ``(docs, next_cursor, total_docs_hint)`` with bounded memory.

        The default path uses Qdrant server-side offset pagination; custom
        legacy scroll callbacks are sliced into the same bounded pages so
        callers/tests retain the deterministic scroll hook without forcing
        full-scope embeddings or writes into memory.
        """
        kind, offset = self._decode_cursor(start_cursor)
        if scroll_fn is not None:
            points = scroll_fn(collection, user_id) or []
            start_index = int(offset) if kind == "index" and isinstance(offset, int) else 0
            total = len(points)
            for start in range(max(0, start_index), total, page_size):
                chunk = points[start : start + page_size]
                docs: list[tuple[str, str, dict[str, Any]]] = []
                for point in chunk:
                    doc = self._point_to_doc(point, user_id)
                    if doc is not None:
                        docs.append(doc)
                next_index = start + len(chunk)
                next_cursor = self._index_cursor(next_index) if next_index < total else None
                yield docs, next_cursor, total
            return
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        if not self._collection_exists_any(collection):
            yield [], None, 0
            return
        query_filter = Filter(
            must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
        )
        qdrant_offset: Any = offset if kind == "point" else None
        while True:
            records, next_offset = self.client.scroll(
                collection_name=collection,
                scroll_filter=query_filter,
                limit=page_size,
                offset=qdrant_offset,
                with_payload=True,
                with_vectors=False,
            )
            docs = []
            for point in records or []:
                doc = self._point_to_doc(point, user_id)
                if doc is not None:
                    docs.append(doc)
            cursor = self._cursor_from_point(next_offset)
            yield docs, cursor, None
            if next_offset is None or not records:
                break
            qdrant_offset = next_offset

    def _collection_exists_any(self, collection: str) -> bool:
        try:
            return bool(self.client.collection_exists(collection))
        except Exception:  # noqa: BLE001
            return False

    def _rebuild_active_parents(
        self,
        user_id: str,
        collection: str,
        docs: list[tuple[str, str, dict[str, Any]]],
        tombstones: Optional[Any],
    ) -> list[tuple[str, str, dict[str, Any]]]:
        if not docs:
            return docs
        active: list[tuple[str, str, dict[str, Any]]] = []
        for memory_id, text, hierarchy in docs:
            if tombstones is not None and callable(
                getattr(tombstones, "is_tombstoned", None)
            ):
                try:
                    if tombstones.is_tombstoned(memory_id):
                        continue
                except Exception:  # noqa: BLE001
                    pass
            active.append((memory_id, text, hierarchy))
        get_many = getattr(self.qdrant, "get_many", None)
        if callable(get_many) and active:
            try:
                points = get_many(collection, [item[0] for item in active])
                by_id = {
                    str(point.get("id")): point.get("payload")
                    for point in points or []
                    if isinstance(point, dict) and isinstance(point.get("payload"), dict)
                }
                def _active_in_store(memory_id: str) -> bool:
                    payload = by_id.get(memory_id)
                    return isinstance(payload, dict) and self._payload_active(
                        payload, user_id
                    )

                active = [item for item in active if _active_in_store(item[0])]
            except Exception:  # noqa: BLE001
                # Parent verification errors must not make rebuild publish
                # unverifiable spans; fall back to per-document checks below.
                verified: list[tuple[str, str, dict[str, Any]]] = []
                for item in active:
                    payload = self._fetch_parent(collection, item[0])
                    if payload is not None and self._payload_active(payload, user_id):
                        verified.append(item)
                active = verified
        return active

    def _write_rebuild_batch(
        self,
        user_id: str,
        collection: str,
        generation: int,
        batch: list[
            tuple[str, str, dict[str, Any], list[tuple[dict[str, Any], str, str]]]
        ],
        embed_many_fn: Callable[[list[str]], Any],
        lease_guard: Callable[[], Any],
        tombstones: Optional[Any] = None,
    ) -> int:
        if not batch:
            return 0
        batch_docs = [(mid, text, hierarchy) for mid, text, hierarchy, _e in batch]
        pieces = [piece for _mid, _text, _h, entries in batch for _n, piece, _d in entries]
        lease_guard()
        vectors = embed_many_fn(pieces)
        if len(vectors) != len(pieces):
            raise ValueError("span rebuild embedder returned wrong vector count")
        lease_guard()
        # Re-verify parent liveness after potentially slow embedding so a
        # concurrent hard delete/correction cannot have child spans published.
        still_active_ids = {
            mid
            for mid, _text, _h in self._rebuild_active_parents(
                user_id, collection, batch_docs, tombstones
            )
        }
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        cursor = 0
        indexed = 0
        for memory_id, text, hierarchy, entries in batch:
            item_vectors = list(vectors[cursor : cursor + len(entries)])
            cursor += len(entries)
            if memory_id not in still_active_ids:
                continue
            points = self._build_points(
                user_id,
                collection,
                memory_id,
                text,
                hierarchy,
                entries,
                item_vectors,
                now=now,
                generation=generation,
            )
            self._replace_points(
                user_id,
                collection,
                memory_id,
                points,
                generation=generation,
                lease_guard=lease_guard,
            )
            indexed += len(points)
        return indexed

    def rebuild_scope(
        self,
        user_id: str,
        collection: str,
        embed_many_fn: Callable[[list[str]], Any],
        *,
        applied_version: int = 0,
        scroll_fn: Optional[Callable[[str, str], list[dict[str, Any]]]] = None,
        lease_owner: Optional[str] = None,
        lease_seconds: float = 120.0,
        page_size: Optional[int] = None,
        max_pages: Optional[int] = None,
        embed_batch_spans: Optional[int] = None,
        embed_batch_chars: Optional[int] = None,
        tombstones: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Stream a bounded, generation-aware rebuild and CAS-publish it.

        The currently published generation remains visible while a new
        generation is built. Pause/cancel/failure leave it intact; a failed or
        paused job retains its cursor for idempotent resume. Stale workers lose
        their lease/fencing token and can neither mutate visible points nor
        publish.
        """
        self._write_scope_signature(user_id, collection)
        owner = lease_owner or f"span-rebuild-{uuid.uuid4().hex[:12]}"
        token = self.state.acquire_scope_lease(
            user_id,
            collection,
            owner,
            backend=SPAN_VECTOR_BACKEND_QDRANT,
            lease_seconds=lease_seconds,
        )

        def lease_guard() -> None:
            self.state.validate_scope_lease(
                user_id,
                collection,
                owner=owner,
                fencing_token=token,
                backend=SPAN_VECTOR_BACKEND_QDRANT,
            )

        page_limit = max(1, int(page_size or self.rebuild_page_size))
        batch_span_limit = max(1, int(embed_batch_spans or self.embed_batch_spans))
        batch_char_limit = max(256, int(embed_batch_chars or self.embed_batch_chars))
        generation = 0
        try:
            job = self.state.claim_rebuild_job(
                user_id,
                collection,
                owner=owner,
                fencing_token=token,
                backend=SPAN_VECTOR_BACKEND_QDRANT,
            )
            if job is None:
                generation = self.state.begin_rebuild_generation(
                    user_id,
                    collection,
                    owner=owner,
                    fencing_token=token,
                    backend=SPAN_VECTOR_BACKEND_QDRANT,
                )
                cursor: Optional[str] = None
                processed_docs = 0
                processed_spans = 0
                resumed = False
            else:
                generation = int(job["generation"])
                cursor = job.get("cursor")
                processed_docs = int(job.get("processed_docs") or 0)
                processed_spans = int(job.get("processed_spans") or 0)
                resumed = True
            pages = 0
            indexed_spans = 0
            indexed_memories = 0
            total_docs: Optional[int] = None
            for docs_page, next_cursor, total_hint in self._iter_scope_doc_pages(
                user_id,
                collection,
                scroll_fn=scroll_fn,
                page_size=page_limit,
                start_cursor=cursor,
            ):
                current_job = self.state.get_rebuild_job(
                    user_id, collection, backend=SPAN_VECTOR_BACKEND_QDRANT
                )
                if (
                    current_job is None
                    or int(current_job.get("generation") or -1) != generation
                ):
                    raise SpanIndexStateConflict(
                        f"Span rebuild generation {generation} superseded for "
                        f"{user_id}/{collection}"
                    )
                status = str(current_job.get("status") or "")
                if status == "paused":
                    return {
                        "scope": f"{user_id}/{collection}",
                        "paused": True,
                        "generation": generation,
                        "cursor": cursor,
                        "processed_docs": processed_docs,
                        "processed_spans": processed_spans,
                        "total_docs": total_docs,
                        "initialized": False,
                    }
                if status in {"cancelled", "superseded"}:
                    if status == "cancelled":
                        self._delete_by_filter(
                            self._span_filter(
                                user_id,
                                collection=collection,
                                index_generation=generation,
                            )
                        )
                    return {
                        "scope": f"{user_id}/{collection}",
                        "cancelled": True,
                        "generation": generation,
                        "cursor": cursor,
                        "processed_docs": processed_docs,
                        "processed_spans": processed_spans,
                        "initialized": False,
                    }
                lease_guard()
                if total_hint is not None:
                    total_docs = total_hint
                active_docs = self._rebuild_active_parents(
                    user_id, collection, docs_page, tombstones
                )
                page_batch: list[
                    tuple[str, str, dict[str, Any], list[tuple[dict[str, Any], str, str]]]
                ] = []
                page_batch_chars = 0
                page_indexed = 0
                for memory_id, text, hierarchy in active_docs:
                    entries = SpanVectorIndex._prepare_entries(
                        memory_id,
                        text,
                        hierarchy,
                        min_chars=self.min_span_chars,
                    )
                    processed_docs += 1
                    if not entries:
                        continue
                    item_chars = sum(len(piece) for _n, piece, _d in entries)
                    if page_batch and (
                        len(page_batch) >= batch_span_limit
                        or page_batch_chars + item_chars > batch_char_limit
                    ):
                        page_indexed += self._write_rebuild_batch(
                            user_id,
                            collection,
                            generation,
                            page_batch,
                            embed_many_fn,
                            lease_guard,
                            tombstones,
                        )
                        page_batch = []
                        page_batch_chars = 0
                    page_batch.append((memory_id, text, hierarchy, entries))
                    page_batch_chars += item_chars
                    if len(page_batch) >= batch_span_limit or page_batch_chars >= batch_char_limit:
                        page_indexed += self._write_rebuild_batch(
                            user_id,
                            collection,
                            generation,
                            page_batch,
                            embed_many_fn,
                            lease_guard,
                            tombstones,
                        )
                        page_batch = []
                        page_batch_chars = 0
                if page_batch:
                    page_indexed += self._write_rebuild_batch(
                        user_id,
                        collection,
                        generation,
                        page_batch,
                        embed_many_fn,
                        lease_guard,
                        tombstones,
                    )
                indexed_spans += page_indexed
                indexed_memories += len(active_docs)
                processed_spans += page_indexed
                latest = self.state.get_rebuild_job(
                    user_id, collection, backend=SPAN_VECTOR_BACKEND_QDRANT
                )
                latest_status = str(latest.get("status") or "") if latest else ""
                if latest_status == "cancelled":
                    self._delete_by_filter(
                        self._span_filter(
                            user_id,
                            collection=collection,
                            index_generation=generation,
                        )
                    )
                    return {
                        "scope": f"{user_id}/{collection}",
                        "cancelled": True,
                        "generation": generation,
                        "cursor": cursor,
                        "processed_docs": processed_docs,
                        "processed_spans": processed_spans,
                        "initialized": False,
                    }
                self.state.update_rebuild_progress(
                    user_id,
                    collection,
                    owner=owner,
                    fencing_token=token,
                    generation=generation,
                    cursor=next_cursor,
                    processed_docs=processed_docs,
                    processed_spans=processed_spans,
                    total_docs=total_docs,
                    lease_seconds=lease_seconds,
                    backend=SPAN_VECTOR_BACKEND_QDRANT,
                )
                cursor = next_cursor
                if latest_status == "paused":
                    return {
                        "scope": f"{user_id}/{collection}",
                        "paused": True,
                        "generation": generation,
                        "cursor": next_cursor,
                        "processed_docs": processed_docs,
                        "processed_spans": processed_spans,
                        "total_docs": total_docs,
                        "initialized": False,
                    }
                pages += 1
                if max_pages is not None and pages >= max(int(max_pages), 1):
                    if next_cursor is not None:
                        return {
                            "scope": f"{user_id}/{collection}",
                            "incomplete": "page_budget",
                            "generation": generation,
                            "cursor": next_cursor,
                            "processed_docs": processed_docs,
                            "processed_spans": processed_spans,
                            "total_docs": total_docs,
                            "initialized": False,
                        }
                if next_cursor is None:
                    break
            lease_guard()
            latest = self.state.get_rebuild_job(
                user_id, collection, backend=SPAN_VECTOR_BACKEND_QDRANT
            )
            latest_status = str(latest.get("status") or "") if latest else ""
            if latest_status == "paused":
                return {
                    "scope": f"{user_id}/{collection}",
                    "paused": True,
                    "generation": generation,
                    "cursor": cursor,
                    "processed_docs": processed_docs,
                    "processed_spans": processed_spans,
                    "total_docs": total_docs,
                    "initialized": False,
                }
            if latest_status == "cancelled":
                self._delete_by_filter(
                    self._span_filter(
                        user_id,
                        collection=collection,
                        index_generation=generation,
                    )
                )
                return {
                    "scope": f"{user_id}/{collection}",
                    "cancelled": True,
                    "generation": generation,
                    "cursor": cursor,
                    "processed_docs": processed_docs,
                    "processed_spans": processed_spans,
                    "initialized": False,
                }
            published = self.state.publish_rebuild_generation(
                user_id,
                collection,
                owner=owner,
                fencing_token=token,
                generation=generation,
                applied_version=max(0, int(applied_version)),
                backend=SPAN_VECTOR_BACKEND_QDRANT,
            )
            previous_generation = int(published.get("previous_generation") or 0)
            if previous_generation != generation:
                try:
                    self._delete_by_filter(
                        self._span_filter(
                            user_id,
                            collection=collection,
                            index_generation=previous_generation,
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug(
                        "Could not clean previous span generation %s for %s/%s: %s",
                        previous_generation,
                        user_id,
                        collection,
                        exc,
                    )
            return {
                "scope": f"{user_id}/{collection}",
                "generation": generation,
                "previous_generation": previous_generation,
                "resumed": resumed,
                "indexed_spans": indexed_spans,
                "indexed_memories": indexed_memories,
                "processed_docs": processed_docs,
                "applied_version": max(0, int(applied_version)),
                "initialized": True,
                "cursor": None,
            }
        except Exception as exc:
            try:
                self.state.mark_rebuild_failed(
                    user_id,
                    collection,
                    owner=owner,
                    fencing_token=token,
                    generation=generation,
                    error=str(exc),
                    backend=SPAN_VECTOR_BACKEND_QDRANT,
                )
            except Exception:  # noqa: BLE001
                pass
            raise
        finally:
            try:
                self.state.release_scope_lease(
                    user_id,
                    collection,
                    owner=owner,
                    fencing_token=token,
                    backend=SPAN_VECTOR_BACKEND_QDRANT,
                )
            except Exception:  # noqa: BLE001
                pass

    def _collect_scope_docs(
        self,
        user_id: str,
        collection: str,
        *,
        scroll_fn: Optional[Callable[[str, str], list[dict[str, Any]]]] = None,
    ) -> list[tuple[str, str, dict[str, Any]]]:
        docs: list[tuple[str, str, dict[str, Any]]] = []
        for page, _cursor, _total in self._iter_scope_doc_pages(
            user_id,
            collection,
            scroll_fn=scroll_fn,
            page_size=max(1, self.rebuild_page_size),
            start_cursor=None,
        ):
            docs.extend(page)
        return docs

    def pause_rebuild(self, user_id: str, collection: str) -> bool:
        return self.state.set_rebuild_control(
            user_id, collection, "pause", backend=SPAN_VECTOR_BACKEND_QDRANT
        )

    def cancel_rebuild(self, user_id: str, collection: str) -> bool:
        return self.state.set_rebuild_control(
            user_id, collection, "cancel", backend=SPAN_VECTOR_BACKEND_QDRANT
        )

    def rebuild_job_status(self, user_id: str, collection: str) -> Optional[dict[str, Any]]:
        return self.state.get_rebuild_job(
            user_id, collection, backend=SPAN_VECTOR_BACKEND_QDRANT
        )

    # -- durable incremental sync + outbox reconciliation ----------------------------

    def sync_scope(
        self,
        user_id: str,
        collection: str,
        durable: Any,
        embed_many_fn: Callable[[list[str]], Any],
        *,
        fetch_points: Optional[
            Callable[[list[str], list[str]], tuple[dict[str, tuple[str, dict[str, Any]]], bool]]
        ] = None,
        scroll_fn: Optional[Callable[[str, str], list[dict[str, Any]]]] = None,
        owner: Optional[str] = None,
        lease_seconds: float = 30.0,
        max_batches: int = 16,
        rebuild_max_pages: Optional[int] = None,
    ) -> dict[str, Any]:
        """Bring one scope checkpoint up to the durable tenant write version."""
        if durable is None or not hasattr(durable, "get_change_events_since"):
            return {"scope": f"{user_id}/{collection}", "skipped": "no_change_log"}
        self._write_scope_signature(user_id, collection)
        state = self.state.get_scope_state(
            user_id, collection, backend=SPAN_VECTOR_BACKEND_QDRANT
        )
        if state is None:
            return {"scope": f"{user_id}/{collection}", "skipped": "no_state"}
        current = int(durable.get_user_write_version(user_id))
        if not state["initialized"]:
            rebuilt = self.rebuild_scope(
                user_id,
                collection,
                embed_many_fn,
                applied_version=current,
                scroll_fn=scroll_fn,
                lease_owner=owner,
                lease_seconds=lease_seconds,
                max_pages=rebuild_max_pages,
                tombstones=durable,
            )
            self.last_sync["rebuilt"] += 1
            return {"scope": f"{user_id}/{collection}", "rebuilt": True, **rebuilt}
        applied = int(state["applied_version"])
        if current <= applied:
            return {
                "scope": f"{user_id}/{collection}",
                "changed": False,
                "applied_version": applied,
                "current_version": current,
            }
        lease_owner = owner or f"span-sync-{uuid.uuid4().hex[:12]}"
        token = self.state.acquire_scope_lease(
            user_id,
            collection,
            lease_owner,
            backend=SPAN_VECTOR_BACKEND_QDRANT,
            lease_seconds=lease_seconds,
        )
        batches = 0
        changed = 0
        applied_now = applied

        def _fallback_rebuild() -> dict[str, Any]:
            nonlocal self
            try:
                self.state.release_scope_lease(
                    user_id,
                    collection,
                    owner=lease_owner,
                    fencing_token=token,
                    backend=SPAN_VECTOR_BACKEND_QDRANT,
                )
            except Exception:  # noqa: BLE001
                pass
            rebuilt = self.rebuild_scope(
                user_id,
                collection,
                embed_many_fn,
                applied_version=current,
                scroll_fn=scroll_fn,
                lease_owner=lease_owner,
                lease_seconds=lease_seconds,
                max_pages=rebuild_max_pages,
                tombstones=durable,
            )
            self.last_sync["rebuilt"] += 1
            return {
                "scope": f"{user_id}/{collection}",
                "rebuilt": True,
                "changed": False,
                **rebuilt,
            }

        def lease_guard() -> None:
            self.state.validate_scope_lease(
                user_id,
                collection,
                owner=lease_owner,
                fencing_token=token,
                backend=SPAN_VECTOR_BACKEND_QDRANT,
            )

        try:
            while applied_now < current and batches < max_batches:
                self.state.renew_scope_lease(
                    user_id,
                    collection,
                    owner=lease_owner,
                    fencing_token=token,
                    lease_seconds=lease_seconds,
                    backend=SPAN_VECTOR_BACKEND_QDRANT,
                )
                events = durable.get_change_events_since(
                    user_id, applied_now, limit=500
                )
                if not events:
                    self.last_sync["version_gap_fallbacks"] += 1
                    return _fallback_rebuild()
                first_version = int(events[0]["version"])
                if first_version != applied_now + 1:
                    self.last_sync["version_gap_fallbacks"] += 1
                    return _fallback_rebuild()
                expected_version = applied_now + 1
                contiguous = True
                relevant_upsert_ids: list[str] = []
                relevant_delete_ids: list[str] = []
                affected_scope_version = False
                for event in events:
                    event_version = int(event["version"])
                    if event_version != expected_version:
                        contiguous = False
                        break
                    expected_version += 1
                    event_collection = event.get("collection")
                    in_scope = event_collection in (None, collection)
                    if not in_scope:
                        continue
                    affected_scope_version = True
                    memory_id = str(event["memory_id"])
                    if event.get("deleted"):
                        relevant_delete_ids.append(memory_id)
                    else:
                        relevant_upsert_ids.append(memory_id)
                if not contiguous:
                    self.last_sync["version_gap_fallbacks"] += 1
                    return _fallback_rebuild()
                last_version = expected_version - 1
                if affected_scope_version:
                    upserts: list[tuple[str, str, str, dict[str, Any]]] = []
                    deletes: list[tuple[str, str, str]] = []
                    unique_upsert_ids = list(dict.fromkeys(relevant_upsert_ids))
                    unique_delete_ids = list(dict.fromkeys(relevant_delete_ids))
                    if unique_upsert_ids:
                        found, ok = self._fetch_changed_points(
                            collection, unique_upsert_ids, fetch_points
                        )
                        if not ok:
                            self.last_sync["fetch_failures"] += 1
                            # Uncertain fetch: never convert into deletion or
                            # advance the checkpoint. Release lease in finally.
                            return {
                                "scope": f"{user_id}/{collection}",
                                "changed": changed > 0,
                                "applied_version": applied_now,
                                "current_version": current,
                                "incomplete": "fetch_failed",
                            }
                        for memory_id in unique_upsert_ids:
                            payload = found.get(memory_id)
                            if payload is None:
                                deletes.append((user_id, collection, memory_id))
                            elif not self._payload_active(payload, user_id):
                                deletes.append((user_id, collection, memory_id))
                            else:
                                text = payload.get("text")
                                hierarchy = self._payload_hierarchy(payload)
                                if isinstance(text, str) and isinstance(hierarchy, dict):
                                    upserts.append((user_id, collection, memory_id, payload))
                                else:
                                    deletes.append((user_id, collection, memory_id))
                    for memory_id in unique_delete_ids:
                        deletes.append((user_id, collection, memory_id))
                    # Apply mutations: outbox rows are enqueued/completed by the
                    # public helpers; any failure aborts before checkpoint advance.
                    try:
                        for target_user, target_collection, memory_id in deletes:
                            self.delete_memory(
                                target_user,
                                memory_id,
                                target_collection,
                                lease_guard=lease_guard,
                            )
                        if upserts:
                            items: list[
                                tuple[str, str, str, str, Optional[dict[str, Any]]]
                            ] = []
                            for target_user, target_collection, memory_id, payload in upserts:
                                hierarchy = self._payload_hierarchy(payload)
                                if not isinstance(hierarchy, dict):
                                    continue
                                nodes = hierarchy.get("nodes")
                                if not isinstance(nodes, list) or len(nodes) < 2:
                                    # Single-span memories need no child spans;
                                    # ensure any stale child spans are removed.
                                    self.delete_memory(
                                        target_user,
                                        memory_id,
                                        target_collection,
                                        lease_guard=lease_guard,
                                    )
                                    continue
                                items.append(
                                    (
                                        target_user,
                                        target_collection,
                                        memory_id,
                                        str(payload.get("text") or ""),
                                        hierarchy,
                                    )
                                )
                            if items:
                                self.upsert_memory_spans_batch(
                                    items, embed_many_fn, lease_guard=lease_guard
                                )
                        changed_ids = len(unique_upsert_ids) + len(unique_delete_ids)
                        changed += changed_ids
                        self.last_sync["changed_ids"] += changed_ids
                    except Exception:  # noqa: BLE001
                        # Outbox intent stays pending; checkpoint must not advance.
                        return {
                            "scope": f"{user_id}/{collection}",
                            "changed": changed > 0,
                            "applied_version": applied_now,
                            "current_version": current,
                            "incomplete": "apply_failed",
                        }
                try:
                    lease_guard()
                    self.state.apply_checkpoint(
                        user_id,
                        collection,
                        expected_previous_version=applied_now,
                        new_version=last_version,
                        initialized=True,
                        owner=lease_owner,
                        fencing_token=token,
                        backend=SPAN_VECTOR_BACKEND_QDRANT,
                    )
                except SpanIndexStateConflict:
                    return {
                        "scope": f"{user_id}/{collection}",
                        "changed": changed > 0,
                        "applied_version": applied_now,
                        "current_version": current,
                        "incomplete": "checkpoint_conflict",
                    }
                applied_now = last_version
                batches += 1
                self.last_sync["event_batches"] += 1
            return {
                "scope": f"{user_id}/{collection}",
                "changed": changed > 0,
                "applied_version": applied_now,
                "current_version": current,
                "batches": batches,
            }
        finally:
            try:
                self.state.release_scope_lease(
                    user_id,
                    collection,
                    owner=lease_owner,
                    fencing_token=token,
                    backend=SPAN_VECTOR_BACKEND_QDRANT,
                )
            except Exception:  # noqa: BLE001
                pass

    def _payload_active(self, payload: dict[str, Any], user_id: str) -> bool:
        if payload.get("user_id") != user_id:
            return False
        if payload.get("is_deleted") or payload.get("is_archived"):
            return False
        metadata = payload.get("metadata")
        if isinstance(metadata, dict):
            if metadata.get("retracted") or metadata.get("quarantined"):
                return False
            trust = metadata.get("trust")
            if isinstance(trust, dict) and trust.get("quarantined"):
                return False
            if metadata.get("lineage_invalid") or metadata.get("lineage_status") == "invalid":
                return False
        return True

    @staticmethod
    def _payload_hierarchy(payload: dict[str, Any]) -> Optional[dict[str, Any]]:
        hierarchy = payload.get("hierarchy")
        if isinstance(hierarchy, dict):
            return hierarchy
        metadata = payload.get("metadata")
        if isinstance(metadata, dict):
            nested = metadata.get("hierarchy")
            if isinstance(nested, dict):
                return nested
        return None

    def _fetch_changed_points(
        self,
        collection: str,
        ids: list[str],
        fetch_points: Optional[
            Callable[[list[str], list[str]], tuple[dict[str, tuple[str, dict[str, Any]]], bool]]
        ],
    ) -> tuple[dict[str, dict[str, Any]], bool]:
        found: dict[str, dict[str, Any]] = {}
        unique = list(dict.fromkeys(str(item) for item in ids if item))
        if fetch_points is not None:
            try:
                raw, ok = fetch_points([collection], unique)
            except Exception:  # noqa: BLE001
                return found, False
            if not ok:
                return found, False
            for memory_id, (point_collection, payload) in raw.items():
                if point_collection == collection and isinstance(payload, dict):
                    found[str(memory_id)] = payload
            return found, True
        get_many = getattr(self.qdrant, "get_many", None)
        if not callable(get_many):
            return found, False
        try:
            for start in range(0, len(unique), 256):
                chunk = unique[start : start + 256]
                for result in get_many(collection, chunk):
                    doc_id = str(result.get("id") or "")
                    payload = result.get("payload")
                    if doc_id and isinstance(payload, dict):
                        found[doc_id] = payload
            return found, True
        except Exception:  # noqa: BLE001
            return {}, False

    def _get_scheduler(self) -> _SpanSyncScheduler:
        with self._scheduler_lock:
            if self._scheduler is None:
                self._scheduler = _SpanSyncScheduler(
                    max_queue=self.sync_queue_size,
                    max_batches=self.sync_max_batches,
                    step_budget_seconds=self.sync_step_budget_seconds,
                )
            return self._scheduler

    def sync_status(self) -> dict[str, Any]:
        scheduler = getattr(self, "_scheduler", None)
        if scheduler is None:
            return {
                "queued": 0,
                "running": 0,
                "completed": 0,
                "failed": 0,
                "dropped": 0,
                "coalesced": 0,
                "requeued": 0,
                "last_error": None,
                "last_sync_at": None,
                "max_queue": self.sync_queue_size,
            }
        return scheduler.status()

    def wait_for_sync(self, timeout: float = 5.0) -> bool:
        scheduler = getattr(self, "_scheduler", None)
        return True if scheduler is None else scheduler.wait_until_idle(timeout)

    def sync_tenant(
        self,
        user_id: str,
        collections: Sequence[str],
        durable: Any,
        embed_many_fn: Callable[[list[str]], Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        results: dict[str, Any] = {}
        for collection in collections:
            results[collection] = self.sync_scope(
                user_id, collection, durable, embed_many_fn, **kwargs
            )
        return results

    def request_sync(
        self,
        user_id: str,
        collections: Sequence[str],
        durable: Any,
        embed_many_fn: Callable[[list[str]], Any],
        *,
        fetch_points: Optional[Callable[..., Any]] = None,
        scroll_fn: Optional[Callable[[str, str], list[dict[str, Any]]]] = None,
        lease_seconds: float = 30.0,
        max_batches: Optional[int] = None,
        wait_timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        """Schedule non-blocking durable sync for a tenant's span scopes.

        Per-scope tasks coalesce inside a bounded single-worker queue; newly
        written/updated tenants receive higher priority from the durable write
        version. ``wait_timeout`` is an explicit testing/read-after-write hook,
        not used by default recall.
        """
        scheduler = self._get_scheduler()
        try:
            priority = int(durable.get_user_write_version(user_id)) + 1
        except Exception:  # noqa: BLE001
            priority = 1
        collections_tuple = tuple(str(item) for item in collections if item)
        key = f"{user_id}:{','.join(sorted(collections_tuple))}"

        def _task() -> dict[str, Any]:
            started = time.monotonic()
            results = self.sync_tenant(
                user_id,
                collections_tuple,
                durable,
                embed_many_fn,
                fetch_points=fetch_points,
                scroll_fn=scroll_fn,
                lease_seconds=lease_seconds,
                max_batches=max(1, int(max_batches or self.sync_max_batches)),
                rebuild_max_pages=max(1, int(max_batches or self.sync_max_batches)),
                owner=f"span-bg-{uuid.uuid4().hex[:10]}",
            )
            more_work = False
            terminal_problem = False
            latest_priority = priority
            for collection, result in results.items():
                if not isinstance(result, dict):
                    continue
                incomplete = result.get("incomplete")
                if incomplete in {"fetch_failed", "apply_failed", "checkpoint_conflict"}:
                    terminal_problem = True
                current_version = result.get("current_version")
                applied_version = result.get("applied_version")
                if current_version is not None and applied_version is not None:
                    try:
                        if int(current_version) > int(applied_version):
                            more_work = True
                            latest_priority = max(latest_priority, int(current_version) + 1)
                    except (TypeError, ValueError):
                        pass
                if result.get("incomplete") == "page_budget":
                    more_work = True
                if result.get("rebuilt") is False and result.get("initialized") is False:
                    more_work = True
                if time.monotonic() - started >= self.sync_step_budget_seconds:
                    more_work = True
                    break
            if terminal_problem:
                more_work = False
            return {
                "results": results,
                "more_work": more_work and not terminal_problem,
                "priority": latest_priority,
            }

        submit = scheduler.submit(key, priority, _task)
        if wait_timeout is not None and float(wait_timeout) > 0:
            scheduler.wait_until_idle(float(wait_timeout))
        return {
            **submit,
            "mode": "background",
            "wait_timeout": wait_timeout,
        }

    def reconcile_outbox(
        self,
        embed_many_fn: Optional[Callable[[list[str]], Any]] = None,
        *,
        owner: Optional[str] = None,
        limit: int = 20,
        lease_seconds: float = 30.0,
        tombstones: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Retry leased outbox operations idempotently; verify deletions."""
        worker = owner or f"span-reconcile-{uuid.uuid4().hex[:12]}"
        rows = self.state.claim_outbox(
            worker, limit=limit, lease_seconds=lease_seconds
        )
        stats = {
            "checked": len(rows),
            "completed": 0,
            "failed": 0,
            "retried": 0,
            "dead_lettered": 0,
            "deleted": 0,
            "upserted": 0,
        }
        for row in rows:
            operation_id = row["operation_id"]
            fencing_token = int(row["fencing_token"])
            user_id = row["user_id"]
            collection = row["collection"]
            memory_id = row["memory_id"]
            action = row["action"]
            try:
                tombstoned = bool(
                    tombstones is not None
                    and callable(getattr(tombstones, "is_tombstoned", None))
                    and tombstones.is_tombstoned(memory_id)
                )
                effective_action = "delete" if tombstoned else action
                if effective_action == "delete":
                    _removed, verified = self._delete_memory_internal(
                        user_id, memory_id, collection, record_verification=True
                    )
                    if not verified:
                        raise RuntimeError(
                            f"Span deletion verification failed for {memory_id}"
                        )
                    if tombstoned:
                        self.state.record_deletion_verification(
                            user_id,
                            collection,
                            memory_id,
                            spans_deleted=True,
                            parent_inactive=True,
                        )
                    ok = self.state.complete_outbox(
                        operation_id, owner=worker, fencing_token=fencing_token
                    )
                    if ok:
                        stats["completed"] += 1
                        stats["deleted"] += 1
                    else:
                        stats["failed"] += 1
                    continue
                payload = self._fetch_parent(collection, memory_id)
                if payload is None or not self._payload_active(payload, user_id):
                    _removed, verified = self._delete_memory_internal(
                        user_id, memory_id, collection, record_verification=True
                    )
                    if not verified:
                        raise RuntimeError(
                            f"Span deletion verification failed for {memory_id}"
                        )
                    if tombstoned:
                        self.state.record_deletion_verification(
                            user_id,
                            collection,
                            memory_id,
                            spans_deleted=True,
                            parent_inactive=True,
                        )
                    ok = self.state.complete_outbox(
                        operation_id, owner=worker, fencing_token=fencing_token
                    )
                    stats["completed" if ok else "failed"] += 1
                    if ok:
                        stats["deleted"] += 1
                    continue
                text = payload.get("text")
                hierarchy = self._payload_hierarchy(payload)
                nodes = hierarchy.get("nodes") if isinstance(hierarchy, dict) else None
                if (
                    not isinstance(text, str)
                    or not isinstance(hierarchy, dict)
                    or not isinstance(nodes, list)
                    or len(nodes) < 2
                ):
                    # Single-span/stale hierarchy: no child spans required.
                    _removed, verified = self._delete_memory_internal(
                        user_id, memory_id, collection, record_verification=True
                    )
                    if not verified:
                        raise RuntimeError(
                            f"Span deletion verification failed for {memory_id}"
                        )
                    ok = self.state.complete_outbox(
                        operation_id, owner=worker, fencing_token=fencing_token
                    )
                    stats["completed" if ok else "failed"] += 1
                    if ok:
                        stats["deleted"] += 1
                    continue
                if embed_many_fn is None:
                    raise RuntimeError("embed_many_fn is required to reconcile span upserts")
                entries = SpanVectorIndex._prepare_entries(
                    memory_id, text, hierarchy, min_chars=self.min_span_chars
                )
                if not entries:
                    _removed, verified = self._delete_memory_internal(
                        user_id, memory_id, collection, record_verification=True
                    )
                    if not verified:
                        raise RuntimeError(
                            f"Span deletion verification failed for {memory_id}"
                        )
                    ok = self.state.complete_outbox(
                        operation_id, owner=worker, fencing_token=fencing_token
                    )
                    stats["completed" if ok else "failed"] += 1
                    if ok:
                        stats["deleted"] += 1
                    continue
                vectors = embed_many_fn([piece for _node, piece, _digest in entries])
                if len(vectors) != len(entries):
                    raise ValueError("span reconcile embedder returned wrong vector count")
                self._write_scope_signature(user_id, collection)
                generation = self._published_generation(user_id, collection)
                now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                points = self._build_points(
                    user_id,
                    collection,
                    memory_id,
                    text,
                    hierarchy,
                    entries,
                    list(vectors),
                    now=now,
                    generation=generation,
                    parent_version=(
                        str(payload.get("updated_at"))
                        if payload.get("updated_at")
                        else None
                    ),
                )
                self._replace_points(
                    user_id, collection, memory_id, points, generation=generation
                )
                after = self._count_points(
                    self._span_filter(
                        user_id,
                        collection=collection,
                        memory_id=memory_id,
                        include_signature=True,
                        index_generation=generation,
                    )
                )
                if after != len(points):
                    raise RuntimeError(
                        f"Span reconcile verification failed for {memory_id}: "
                        f"expected {len(points)}, found {after}"
                    )
                ok = self.state.complete_outbox(
                    operation_id, owner=worker, fencing_token=fencing_token
                )
                if ok:
                    stats["completed"] += 1
                    stats["upserted"] += 1
                else:
                    # If the outbox row was scrubbed/deleted while this worker
                    # ran (for example concurrent hard forget), remove any span
                    # points this stale write created so they cannot resurrect.
                    remaining = self.state.get_outbox(operation_id)
                    if remaining is None or remaining.get("status") in {
                        "superseded",
                        "failed",
                    }:
                        self._delete_memory_internal(
                            user_id,
                            memory_id,
                            collection,
                            record_verification=True,
                        )
                    stats["failed"] += 1
            except Exception as exc:  # noqa: BLE001
                status = self.state.fail_outbox(
                    operation_id,
                    str(exc),
                    owner=worker,
                    fencing_token=fencing_token,
                    retry=True,
                )
                if status == "failed":
                    stats["dead_lettered"] += 1
                    stats["failed"] += 1
                elif status == "pending":
                    stats["retried"] += 1
                    stats["failed"] += 1
                else:
                    stats["failed"] += 1
                logger.warning(
                    "Span outbox reconciliation failed for %s/%s/%s (%s): %s",
                    user_id,
                    collection,
                    memory_id,
                    status,
                    exc,
                )
        return stats

    def retry_failed_outbox(self, user_id: Optional[str] = None) -> int:
        return self.state.retry_outbox(user_id)


def resolve_span_index_state_path(config: Any) -> Optional[str]:
    """Resolve the durable span-index SQLite state path for a configuration."""
    explicit = getattr(config, "span_vector_state_db_path", None)
    if explicit:
        return os.path.expanduser(str(explicit))
    legacy_db = getattr(config, "span_vector_db_path", None)
    if legacy_db:
        return os.path.expanduser(str(legacy_db))
    from hippocampai.core.contracts import resolve_lexical_db_path

    lexical = resolve_lexical_db_path(config)
    if lexical:
        return f"{lexical}.spans.db"
    sqlite_path = str(getattr(config, "sqlite_path", "") or "")
    if sqlite_path and sqlite_path != ":memory:":
        return f"{os.path.expanduser(sqlite_path)}.spans.db"
    return None


def build_span_vector_index(
    config: Any,
    qdrant_store: Any,
    embedder: Any,
    *,
    state_db_path: Optional[str] = None,
) -> Optional[Any]:
    """Build the configured child-span index (shared by SDK/REST/MCP entrypoints).

    ``ENABLE_SPAN_VECTORS`` defaults to false. When enabled, production uses
    the tenant-filtered Qdrant ANN backend; the SQLite exact backend requires
    an explicit ``SPAN_VECTOR_BACKEND=sqlite`` selection and is documented as a
    small-scale/test-only fallback.
    """
    if not bool(getattr(config, "enable_span_vectors", False)):
        return None
    backend = str(getattr(config, "span_vector_backend", "qdrant") or "qdrant").strip().lower()
    if backend == SPAN_VECTOR_BACKEND_SQLITE:
        path = state_db_path or resolve_span_index_state_path(config)
        if not path:
            logger.warning(
                "ENABLE_SPAN_VECTORS with sqlite backend requires SPAN_VECTOR_DB_PATH "
                "or a file-backed SQLITE_PATH; span vectors disabled"
            )
            return None
        from hippocampai.hierarchy.span_index import SpanVectorIndex

        return SpanVectorIndex(str(path))
    if backend != SPAN_VECTOR_BACKEND_QDRANT:
        raise ValueError(f"Unsupported SPAN_VECTOR_BACKEND: {backend!r}")
    resolved_state = state_db_path or resolve_span_index_state_path(config)
    if not resolved_state:
        logger.warning(
            "ENABLE_SPAN_VECTORS requires SPAN_VECTOR_STATE_DB_PATH, "
            "SPAN_VECTOR_DB_PATH or a file-backed SQLITE_PATH; span vectors disabled"
        )
        return None
    raw_dimension = (
        getattr(embedder, "dimension", None)
        or getattr(config, "embed_dimension", None)
        or getattr(qdrant_store, "dimension", None)
        or 384
    )
    dimension = int(raw_dimension)
    model_id = (
        getattr(config, "span_vector_model_id", None)
        or getattr(embedder, "model_name", None)
        or getattr(config, "embed_model", None)
        or "unknown"
    )
    span_collection = getattr(config, "span_vector_collection", None) or (
        f"{getattr(qdrant_store, 'collection_facts', 'hippocampai_facts')}__span_vectors"
    )
    coordination_backend = str(
        getattr(config, "span_index_coordination_backend", "auto") or "auto"
    ).strip().lower()
    if coordination_backend == "auto":
        coordination_backend = (
            "postgres" if str(getattr(config, "db_type", "sqlite")).lower() == "postgres" else "sqlite"
        )
    state_store: Optional[Any] = None
    state_path: Optional[str] = resolved_state
    if coordination_backend == "postgres":
        from hippocampai.hierarchy.span_index_postgres import (
            CoordinatedSpanIndexStateStore,
            PostgresSpanCoordination,
        )

        state_store = CoordinatedSpanIndexStateStore(
            resolved_state, PostgresSpanCoordination(config)
        )
        state_path = None
    elif coordination_backend != "sqlite":
        raise ValueError(
            f"Unsupported SPAN_INDEX_COORDINATION_BACKEND: {coordination_backend!r}"
        )
    return QdrantSpanVectorIndex(
        qdrant_store,
        dimension=dimension,
        model_id=str(model_id),
        span_collection=str(span_collection),
        state_db_path=state_path,
        state_store=state_store,
        min_span_chars=int(getattr(config, "span_vector_min_span_chars", 1) or 1),
        rebuild_page_size=int(getattr(config, "span_index_rebuild_page_size", 64)),
        embed_batch_spans=int(getattr(config, "span_index_embed_batch_spans", 64)),
        embed_batch_chars=int(getattr(config, "span_index_embed_batch_chars", 8192)),
        sync_queue_size=int(getattr(config, "span_index_sync_queue_size", 64)),
        sync_max_batches=int(getattr(config, "span_index_sync_max_batches", 2)),
        sync_step_budget_seconds=float(
            getattr(config, "span_index_sync_step_budget_ms", 500)
        )
        / 1000.0,
    )
