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
SPAN_INDEX_SCHEMA_VERSION = 1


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


# ---------------------------------------------------------------------------
# Qdrant-backed production child-span index
# ---------------------------------------------------------------------------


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
        span_ids: Optional[Sequence[str]] = None,
        include_signature: bool = False,
        exclude_span_ids: Optional[Sequence[str]] = None,
    ) -> Any:
        from qdrant_client.models import FieldCondition, Filter, MatchAny

        must: list[Any] = [self._condition("user_id", user_id)]
        if collection is not None:
            must.append(self._condition("collection", collection))
        if memory_id is not None:
            must.append(self._condition("memory_id", memory_id))
        if span_ids is not None:
            must.append(FieldCondition(key="span_id", match=MatchAny(any=list(span_ids))))
        if include_signature:
            must.append(self._condition("model_id", self.model_id))
            must.append(self._condition("dimension", self.dimension))
            must.append(
                self._condition("schema_version", SPAN_INDEX_SCHEMA_VERSION)
            )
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

    def _delete_by_filter(self, query_filter: Any) -> int:
        from qdrant_client.models import FilterSelector

        if not self._collection_exists():
            return 0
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
        )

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
                    "indexed_at": now,
                },
            }
            points.append(
                PointStruct(
                    id=self._point_id(user_id, collection, memory_id, span_id),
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
    ) -> None:
        # Delete old spans for this memory/signature before writing replacements
        # so a partial crash leaves a missing derived index (repaired by outbox/
        # reconciliation) rather than stale or duplicated spans.
        self._delete_by_filter(
            self._span_filter(
                user_id,
                collection=collection,
                memory_id=memory_id,
                include_signature=True,
            )
        )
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
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            vectors = [embed_fn(piece) for _node, piece, _digest in entries]
            points = self._build_points(
                user_id, collection, memory_id, text, hierarchy, entries, vectors, now=now
            )
            self._replace_points(user_id, collection, memory_id, points)
            after = self._count_points(
                self._span_filter(
                    user_id,
                    collection=collection,
                    memory_id=memory_id,
                    include_signature=True,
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
        items: list[tuple[str, str, str, str, Optional[dict[str, Any]]]],
        embed_many_fn: Callable[[list[str]], Any],
        *,
        min_chars: Optional[int] = None,
    ) -> dict[tuple[str, str, str], int]:
        if not items:
            return {}
        threshold = self.min_span_chars if min_chars is None else min_chars
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        prepared: list[
            tuple[str, str, str, str, dict[str, Any], list[tuple[dict[str, Any], str, str]]]
        ] = []
        all_pieces: list[str] = []
        for user_id, collection, memory_id, text, hierarchy in items:
            entries = SpanVectorIndex._prepare_entries(
                memory_id, text, hierarchy, min_chars=threshold
            )
            if not entries or not isinstance(hierarchy, dict):
                continue
            prepared.append((user_id, collection, memory_id, text, hierarchy, entries))
            all_pieces.extend(piece for _node, piece, _digest in entries)
        if not prepared:
            return {}
        for user_id, collection, _memory_id, _text, _hierarchy, _entries in prepared:
            self._write_scope_signature(user_id, collection)
        # Record durable intents before invoking the embedder or Qdrant so a
        # crash/model failure leaves visible retryable outbox rows.
        operation_ids: list[str] = []
        for user_id, collection, memory_id, _text, _hierarchy, entries in prepared:
            operation_ids.append(
                self.state.enqueue_outbox(
                    user_id,
                    collection,
                    memory_id,
                    "upsert",
                    metadata={"span_count": len(entries)},
                )
            )
            self.last_sync["outbox_enqueued"] += 1
        try:
            vectors = embed_many_fn(all_pieces)
            if len(vectors) != len(all_pieces):
                raise ValueError(
                    "span batch embedder returned unexpected vector count: "
                    f"{len(vectors) if hasattr(vectors, '__len__') else type(vectors)} "
                    f"!= {len(all_pieces)}"
                )
        except Exception as exc:  # noqa: BLE001
            for operation_id in operation_ids:
                self.state.fail_unleased_outbox(operation_id, str(exc), retry=True)
            self.last_sync["outbox_failed"] += len(operation_ids)
            raise
        cursor = 0
        counts: dict[tuple[str, str, str], int] = {}
        try:
            for index, (
                user_id,
                collection,
                memory_id,
                text,
                hierarchy,
                entries,
            ) in enumerate(prepared):
                operation_id = operation_ids[index]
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
                )
                try:
                    self._replace_points(user_id, collection, memory_id, points)
                    after = self._count_points(
                        self._span_filter(
                            user_id,
                            collection=collection,
                            memory_id=memory_id,
                            include_signature=True,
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
                        "Span batch write failed for %s/%s; outbox retained: %s",
                        user_id,
                        memory_id,
                        exc,
                    )
                    raise
                self._complete_unleased_outbox(operation_id)
                counts[(user_id, collection, memory_id)] = len(points)
        except Exception as exc:  # noqa: BLE001
            # Remaining already-enqueued rows must stay retryable rather than
            # looking pending forever with no error recorded.
            for remaining in operation_ids:
                self.state.fail_unleased_outbox(remaining, str(exc), retry=True)
            raise
        return counts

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
            removed, verified = self._delete_memory_internal(
                user_id, memory_id, collection, record_verification=True
            )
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
            self.state._conn.execute(
                "UPDATE span_sync_state SET applied_version = 0, initialized = 0, "
                "lease_owner = NULL, lease_expires_at = NULL, "
                "fencing_token = fencing_token + 1, updated_at = ? "
                "WHERE collection = ? AND backend = ?",
                (
                    time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    collection,
                    SPAN_VECTOR_BACKEND_QDRANT,
                ),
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
        if not self._signature_valid(user_id, collection):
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
        if not self._collection_exists():
            return []
        from qdrant_client.http.exceptions import UnexpectedResponse
        from qdrant_client.models import SearchParams

        query_filter = self._span_filter(
            user_id, collection=collection, include_signature=True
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
        ready = bool(
            signature_ok
            and state is not None
            and state["initialized"]
            and not pending
            and not failed
            and not in_progress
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
    ) -> dict[str, Any]:
        """Rebuild one scope from parent Qdrant payloads with lease/fencing."""
        self._write_scope_signature(user_id, collection)
        owner = lease_owner or f"span-rebuild-{uuid.uuid4().hex[:12]}"
        # Acquire the fenced scope lease before resetting state so concurrent
        # rebuilds cannot interleave purge/write/checkpoint operations.
        token = self.state.acquire_scope_lease(
            user_id,
            collection,
            owner,
            backend=SPAN_VECTOR_BACKEND_QDRANT,
            lease_seconds=lease_seconds,
        )
        try:
            self.state.invalidate_scope(
                user_id,
                collection,
                backend=SPAN_VECTOR_BACKEND_QDRANT,
                owner=owner,
                fencing_token=token,
            )
            purged = self._purge_scope_points(user_id, collection)
            docs = self._collect_scope_docs(
                user_id, collection, scroll_fn=scroll_fn
            )
            entries_per_item: list[
                tuple[str, str, dict[str, Any], list[tuple[dict[str, Any], str, str]]]
            ] = []
            all_pieces: list[str] = []
            for memory_id, text, hierarchy in docs:
                entries = SpanVectorIndex._prepare_entries(
                    memory_id,
                    text,
                    hierarchy,
                    min_chars=self.min_span_chars,
                )
                if not entries:
                    continue
                entries_per_item.append((memory_id, text, hierarchy, entries))
                all_pieces.extend(piece for _node, piece, _digest in entries)
            indexed = 0
            if all_pieces:
                # Rebuild writes directly without outbox rows; failures leave the
                # scope uninitialized so readiness stays false and retry is safe.
                vectors = embed_many_fn(all_pieces)
                if len(vectors) != len(all_pieces):
                    raise ValueError("span rebuild embedder returned wrong vector count")
                cursor = 0
                now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                for memory_id, text, hierarchy, entries in entries_per_item:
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
                    )
                    self._replace_points(user_id, collection, memory_id, points)
                    indexed += len(points)
            self.state.apply_checkpoint(
                user_id,
                collection,
                expected_previous_version=0,
                new_version=max(0, int(applied_version)),
                initialized=True,
                owner=owner,
                fencing_token=token,
                backend=SPAN_VECTOR_BACKEND_QDRANT,
            )
            return {
                "scope": f"{user_id}/{collection}",
                "purged_points": purged,
                "indexed_spans": indexed,
                "indexed_memories": len(entries_per_item),
                "applied_version": max(0, int(applied_version)),
                "initialized": True,
            }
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
        if scroll_fn is not None:
            points = scroll_fn(collection, user_id)
        else:
            scroll_all = getattr(self.qdrant, "scroll_all", None)
            if not callable(scroll_all):
                return docs
            points = scroll_all(
                collection_name=collection,
                filters={"user_id": user_id},
                page_size=256,
            )
        for point in points or []:
            payload = point.get("payload") if isinstance(point, dict) else None
            if not isinstance(payload, dict):
                continue
            if payload.get("user_id") != user_id:
                continue
            if payload.get("is_deleted") or payload.get("is_archived"):
                continue
            text = payload.get("text")
            if not isinstance(text, str):
                continue
            hierarchy = payload.get("hierarchy")
            if not isinstance(hierarchy, dict):
                metadata = payload.get("metadata")
                hierarchy = metadata.get("hierarchy") if isinstance(metadata, dict) else None
            if not isinstance(hierarchy, dict):
                continue
            nodes = hierarchy.get("nodes")
            if not isinstance(nodes, list) or len(nodes) < 2:
                continue
            memory_id = str(point.get("id") or payload.get("id") or "")
            if not memory_id:
                continue
            docs.append((memory_id, text, hierarchy))
        return docs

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
            )
            self.last_sync["rebuilt"] += 1
            return {
                "scope": f"{user_id}/{collection}",
                "rebuilt": True,
                "changed": False,
                **rebuilt,
            }

        try:
            while applied_now < current and batches < max_batches:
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
                                target_user, memory_id, target_collection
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
                                        target_user, memory_id, target_collection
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
                                self.upsert_memory_spans_batch(items, embed_many_fn)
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
                )
                self._replace_points(user_id, collection, memory_id, points)
                after = self._count_points(
                    self._span_filter(
                        user_id,
                        collection=collection,
                        memory_id=memory_id,
                        include_signature=True,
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
    return QdrantSpanVectorIndex(
        qdrant_store,
        dimension=dimension,
        model_id=str(model_id),
        span_collection=str(span_collection),
        state_db_path=resolved_state,
        min_span_chars=int(getattr(config, "span_vector_min_span_chars", 1) or 1),
    )
