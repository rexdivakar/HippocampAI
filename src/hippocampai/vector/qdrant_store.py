"""Qdrant vector store with HNSW tuning."""

import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from typing import Any, Optional, cast

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import (
    Direction,
    Distance,
    FieldCondition,
    Filter,
    HnswConfigDiff,
    MatchAny,
    MatchValue,
    OptimizersConfigDiff,
    OrderBy,
    PayloadSchemaType,
    PointStruct,
    SearchParams,
    VectorParams,
    WalConfigDiff,
)

from hippocampai.utils.retry import get_qdrant_retry_decorator
from hippocampai.vector.write_lock import WriteLock, ensure_lock_collection

logger = logging.getLogger(__name__)

# Exact-match payload keys supported by tenant/scope filters. Bitemporal facts
# additionally filter on entity_id/property_name/status/fact_id; memory scopes
# use the rest. Values are conjunctive (never OR) to preserve ownership bounds.
_EXACT_FILTER_KEYS = (
    "user_id",
    "session_id",
    "type",
    "entity_id",
    "property_name",
    "status",
    "fact_id",
    "memory_id",
    "source_memory_id",
    "agent_id",
    "run_id",
    "visibility",
)


def _canonical_state_value(value: Any) -> Any:
    """Normalize vectors/payloads into deterministic JSON-compatible values."""
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        value = tolist()
    if isinstance(value, dict):
        return {
            str(key): _canonical_state_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple, set)):
        items = [_canonical_state_value(item) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, default=str)) if isinstance(value, set) else items
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).hex()
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


class QdrantStore:
    """Qdrant store with HNSW optimization."""

    def __init__(
        self,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        collection_facts: str = "hippocampai_facts",
        collection_prefs: str = "hippocampai_prefs",
        dimension: int = 384,
        hnsw_m: int = 48,
        ef_construction: int = 256,
        ef_search: int = 128,
        indexing_threshold: int = 1000,
        ensure_collections: bool = True,
    ):
        import os

        resolved_url = url or os.getenv("QDRANT_URL", "http://localhost:6333")
        # api_key stays None for unauthenticated local Qdrant; Qdrant Cloud requires it.
        # Never logged below - only the URL is safe to print.
        # Falsy (None or "") means "no key" so a blank QDRANT_API_KEY= in a
        # .env template behaves the same as leaving it unset.
        resolved_api_key: Optional[str] = api_key or os.getenv("QDRANT_API_KEY") or None
        self.client = QdrantClient(url=resolved_url, api_key=resolved_api_key, timeout=60)
        self._url = str(resolved_url or "http://localhost:6333").rstrip("/")
        self._api_key = resolved_api_key
        self.collection_facts = collection_facts
        self.collection_prefs = collection_prefs
        self.dimension = dimension
        self.hnsw_m = hnsw_m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self._search_filter_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._search_filter_lock = threading.RLock()
        self.indexing_threshold = max(0, int(indexing_threshold))
        self.collection_locks = f"{collection_facts}_locks"
        self._locks_ready = False
        self._locks_init_lock = threading.Lock()
        self._collection_nonempty_cache: dict[str, tuple[bool, float]] = {}
        self._schema_lock = threading.RLock()
        self._ready_collections: set[str] = set()
        self._created_collections: set[str] = set()

        logger.info(f"Connected to Qdrant at {resolved_url}")
        if ensure_collections:
            self._ensure_collections()

    def _ensure_collections(self, collection_name: Optional[str] = None) -> None:
        """Explicitly create or revalidate the requested collection schemas."""
        names = (
            [collection_name] if collection_name else [self.collection_facts, self.collection_prefs]
        )
        for name in names:
            self.ensure_collection(name)

    def consume_created_collections(self) -> set[str]:
        """Return and clear collections newly created by this store instance.

        Used by callers with derived lexical indexes to invalidate stale rows
        when an external collection deletion/recreation occurred.
        """
        with self._schema_lock:
            created = set(self._created_collections)
            self._created_collections.clear()
            return created

    def _ensure_for_write(self, collection_name: str) -> None:
        """Initialize a new collection once per store, not once per point.

        An explicitly removed or unavailable initialized collection must fail
        the write rather than silently create an empty replacement.
        """
        with self._schema_lock:
            if collection_name not in self._ready_collections:
                self.ensure_collection(collection_name)

    def ensure_collection(
        self,
        collection_name: str,
        vector_size: Optional[int] = None,
        distance: str = "Cosine",
    ) -> None:
        """
        Public method to ensure a collection exists.

        Args:
            collection_name: Name of the collection to ensure exists
            vector_size: Dimension of vectors (uses instance dimension if not provided)
            distance: Distance metric (Cosine, Euclid, or Dot)
        """
        with self._schema_lock:
            # Publish readiness only after successful collection and index setup.
            self._ready_collections.discard(collection_name)
            self._ensure_collection_schema(collection_name, vector_size, distance)
            self._ready_collections.add(collection_name)

    def _ensure_collection_schema(
        self, collection_name: str, vector_size: Optional[int], distance: str
    ) -> None:
        dimension = vector_size if vector_size is not None else self.dimension
        distance_map = {
            "cosine": Distance.COSINE,
            "euclid": Distance.EUCLID,
            "dot": Distance.DOT,
        }
        dist_metric = distance_map.get(distance.lower(), Distance.COSINE)

        try:
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=dimension, distance=dist_metric),
                hnsw_config=HnswConfigDiff(m=self.hnsw_m, ef_construct=self.ef_construction),
                optimizers_config=OptimizersConfigDiff(indexing_threshold=self.indexing_threshold),
                wal_config=WalConfigDiff(wal_capacity_mb=32),
            )
            logger.info(f"Created collection '{collection_name}'")
            self._created_collections.add(collection_name)
            self._collection_nonempty_cache.pop(collection_name, None)
            self._wait_for_collection_ready(collection_name)
        except Exception as exc:
            if "already exists" not in str(exc).lower():
                raise
            logger.debug(f"Collection '{collection_name}' already exists")

        # Ensure all indexes on initialization/explicit refresh, including
        # schemas created by an older version. Qdrant treats existing indexes
        # as idempotent. Do not repeat these network calls for every point.
        schemas = {
            "user_id": PayloadSchemaType.KEYWORD,
            "type": PayloadSchemaType.KEYWORD,
            "tags": PayloadSchemaType.KEYWORD,
            "importance": PayloadSchemaType.FLOAT,
            "created_at": PayloadSchemaType.DATETIME,
            "updated_at": PayloadSchemaType.DATETIME,
            "is_deleted": PayloadSchemaType.BOOL,
            "is_archived": PayloadSchemaType.BOOL,
            "session_id": PayloadSchemaType.KEYWORD,
            "metadata.retracted": PayloadSchemaType.BOOL,
            "metadata.quarantined": PayloadSchemaType.BOOL,
            "metadata.trust.quarantined": PayloadSchemaType.BOOL,
            "metadata.lineage_invalid": PayloadSchemaType.BOOL,
            "metadata.lineage_status": PayloadSchemaType.KEYWORD,
        }
        for field, schema in schemas.items():
            self.client.create_payload_index(
                collection_name=collection_name, field_name=field, field_schema=schema
            )
        logger.info(f"Ensured {len(schemas)} payload indices on '{collection_name}'")

    def _wait_for_collection_ready(self, collection_name: str, max_attempts: int = 10) -> None:
        """Wait for collection to be fully initialized and queryable."""
        for attempt in range(max_attempts):
            try:
                # Try to get collection info to verify it's ready
                info = self.client.get_collection(collection_name)
                if info.status == "green":
                    logger.debug(f"Collection {collection_name} is ready")
                    return
                logger.debug(f"Collection {collection_name} status: {info.status}, waiting...")
            except Exception as e:
                logger.debug(f"Collection {collection_name} not ready (attempt {attempt + 1}): {e}")

            if attempt < max_attempts - 1:
                time.sleep(0.2)  # Short wait between attempts

        logger.warning(
            f"Collection {collection_name} may not be fully ready after {max_attempts} attempts"
        )

    def mark_collection_nonempty(self, collection_name: str) -> None:
        import time

        self._collection_nonempty_cache[collection_name] = (True, time.monotonic())

    def is_collection_empty(self, collection_name: str, *, ttl_seconds: float = 30.0) -> bool:
        """Best-effort cached emptiness check used to avoid empty-collection fanout."""
        import time

        now = time.monotonic()
        cached = getattr(self, "_collection_nonempty_cache", {}).get(collection_name)
        if cached is not None and now - cached[1] < ttl_seconds:
            return not cached[0]
        client = getattr(self, "client", None)
        if client is None:
            return False
        try:
            if hasattr(client, "collection_exists") and not client.collection_exists(
                collection_name
            ):
                self._collection_nonempty_cache[collection_name] = (False, now)
                return True
            if hasattr(client, "count"):
                result = client.count(collection_name=collection_name, exact=False)
                count = int(getattr(result, "count", 0) or 0)
                self._collection_nonempty_cache[collection_name] = (count > 0, now)
                return count == 0
        except Exception:  # noqa: BLE001
            return False
        return False

    @get_qdrant_retry_decorator(max_attempts=3, min_wait=1, max_wait=5)
    def upsert(
        self, collection_name: str, id: str, vector: np.ndarray, payload: dict[str, Any]
    ) -> None:
        """Insert or update a point (with automatic retry on transient failures)."""
        self._ensure_for_write(collection_name)
        self.mark_collection_nonempty(collection_name)

        self.client.upsert(
            collection_name=collection_name,
            points=[
                PointStruct(
                    id=id,
                    vector=vector.tolist() if isinstance(vector, np.ndarray) else vector,
                    payload=payload,
                )
            ],
        )

    @get_qdrant_retry_decorator(max_attempts=3, min_wait=1, max_wait=5)
    def bulk_upsert(
        self,
        collection_name: str,
        ids: list[str],
        vectors: list[np.ndarray],
        payloads: list[dict[str, Any]],
    ) -> None:
        """
        Bulk insert or update multiple points (3-5x faster than individual upserts).

        Args:
            collection_name: Name of the collection
            ids: List of point IDs
            vectors: List of vectors
            payloads: List of payloads

        Raises:
            ValueError: If lengths don't match
        """
        if not (len(ids) == len(vectors) == len(payloads)):
            raise ValueError("ids, vectors, and payloads must have the same length")

        self._ensure_for_write(collection_name)
        if ids:
            self.mark_collection_nonempty(collection_name)
        points = [
            PointStruct(
                id=id_val,
                vector=vec.tolist() if isinstance(vec, np.ndarray) else vec,
                payload=payload,
            )
            for id_val, vec, payload in zip(ids, vectors, payloads)
        ]

        self.client.upsert(collection_name=collection_name, points=points)
        logger.debug(f"Bulk upserted {len(points)} points to {collection_name}")

    def _must_conditions_for_filters(self, filters: Optional[dict[str, Any]]) -> list[Any]:
        must_conditions: list[Any] = []
        if not filters:
            return must_conditions
        for key in _EXACT_FILTER_KEYS:
            if key not in filters:
                continue
            raw_value = filters[key]
            if raw_value is None:
                continue
            if isinstance(raw_value, (list, tuple, set)):
                values = [str(item) for item in raw_value]
                if not values:
                    continue
                must_conditions.append(
                    FieldCondition(key=key, match=MatchAny(any=values))
                )
            else:
                must_conditions.append(
                    FieldCondition(key=key, match=MatchValue(value=raw_value))
                )
        if "tags" in filters:
            tags = filters["tags"]
            if isinstance(tags, str):
                tags = [tags]
            must_conditions.append(FieldCondition(key="tags", match=MatchAny(any=tags)))
        return must_conditions

    def _cached_search_filter(self, filters: Optional[dict[str, Any]]) -> Any:
        """Return a bounded cached Qdrant filter for repeated tenant queries."""
        cache = getattr(self, "_search_filter_cache", None)
        lock = getattr(self, "_search_filter_lock", None)
        if filters is not None:
            items = []
            for key, value in filters.items():
                if isinstance(value, (list, tuple, set)):
                    value = tuple(str(v) for v in value)
                elif isinstance(value, dict):
                    value = tuple(sorted((str(k), str(v)) for k, v in value.items()))
                items.append((str(key), value))
            cache_key: tuple[Any, ...] = tuple(sorted(items))
        else:
            cache_key = ()
        if cache is not None and lock is not None:
            with lock:
                cached = cache.get(cache_key)
                if cached is not None:
                    cache.move_to_end(cache_key)
                    return cached

        must_conditions = self._must_conditions_for_filters(filters)
        must_not_conditions = [
            FieldCondition(key="is_deleted", match=MatchValue(value=True)),
            FieldCondition(key="is_archived", match=MatchValue(value=True)),
            FieldCondition(key="metadata.retracted", match=MatchValue(value=True)),
            FieldCondition(key="metadata.quarantined", match=MatchValue(value=True)),
            FieldCondition(key="metadata.trust.quarantined", match=MatchValue(value=True)),
            FieldCondition(key="metadata.lineage_invalid", match=MatchValue(value=True)),
            FieldCondition(key="metadata.lineage_status", match=MatchValue(value="invalid")),
        ]
        query_filter = Filter(
            must=cast(Any, must_conditions or None),
            must_not=cast(Any, must_not_conditions or None),
        )
        if cache is not None and lock is not None:
            with lock:
                cache[cache_key] = query_filter
                cache.move_to_end(cache_key)
                while len(cache) > 64:
                    cache.popitem(last=False)
        return query_filter

    @get_qdrant_retry_decorator(max_attempts=3, min_wait=1, max_wait=5)
    def search(
        self,
        collection_name: str,
        vector: np.ndarray,
        limit: int = 100,
        filters: Optional[dict[str, Any]] = None,
        ef: Optional[int] = None,
        include_deleted: bool = False,
        with_payload: bool = True,
    ) -> list[dict[str, Any]]:
        """Vector similarity search (with automatic retry on transient failures)."""
        if include_deleted:
            must_conditions = []
            must_not_conditions = [
                FieldCondition(key="is_archived", match=MatchValue(value=True)),
                FieldCondition(key="metadata.retracted", match=MatchValue(value=True)),
                FieldCondition(key="metadata.quarantined", match=MatchValue(value=True)),
                FieldCondition(key="metadata.trust.quarantined", match=MatchValue(value=True)),
                FieldCondition(key="metadata.lineage_invalid", match=MatchValue(value=True)),
                FieldCondition(key="metadata.lineage_status", match=MatchValue(value="invalid")),
            ]
            if filters:
                if "user_id" in filters:
                    must_conditions.append(
                        FieldCondition(key="user_id", match=MatchValue(value=filters["user_id"]))
                    )
                if "session_id" in filters:
                    must_conditions.append(
                        FieldCondition(
                            key="session_id", match=MatchValue(value=filters["session_id"])
                        )
                    )
                if "type" in filters:
                    must_conditions.append(
                        FieldCondition(key="type", match=MatchValue(value=filters["type"]))
                    )
                if "tags" in filters:
                    tags = filters["tags"]
                    if isinstance(tags, str):
                        tags = [tags]
                    must_conditions.append(FieldCondition(key="tags", match=MatchAny(any=tags)))
            query_filter = (
                Filter(
                    must=cast(Any, must_conditions or None),
                    must_not=cast(Any, must_not_conditions or None),
                )
                if must_conditions or must_not_conditions
                else None
            )
        else:
            query_filter = self._cached_search_filter(filters)

        # Build search params
        hnsw_ef = ef if ef else self.ef_search
        search_params = SearchParams(hnsw_ef=hnsw_ef) if hnsw_ef else None

        # Use query_points instead of deprecated search
        try:
            results = self.client.query_points(
                collection_name=collection_name,
                query=vector.tolist() if isinstance(vector, np.ndarray) else vector,
                limit=limit,
                query_filter=query_filter,
                search_params=search_params,
                with_payload=with_payload,
            ).points
            return [
                {"id": str(r.id), "score": r.score, "payload": r.payload if with_payload else None}
                for r in results
            ]
        except UnexpectedResponse as e:
            # Handle the specific case where the collection does not exist
            if e.status_code == 404:
                logger.warning(
                    f"Collection {collection_name} does not exist. Returning empty list."
                )
                return []
            # Re-raise other unexpected errors
            raise

    @get_qdrant_retry_decorator(max_attempts=3, min_wait=1, max_wait=5)
    def count_filtered(
        self,
        collection_name: str,
        filters: Optional[dict[str, Any]] = None,
        *,
        exact: bool = True,
    ) -> int:
        """Count active matching points for a tenant/scope filter."""
        try:
            result = self.client.count(
                collection_name=collection_name,
                count_filter=self._cached_search_filter(filters),
                exact=exact,
            )
            return int(getattr(result, "count", 0) or 0)
        except UnexpectedResponse as exc:
            if exc.status_code == 404:
                return 0
            raise

    def count_filtered_raw(
        self,
        collection_name: str,
        filters: Optional[dict[str, Any]] = None,
        *,
        exact: bool = True,
    ) -> int:
        """Count matching points including quarantined/archived/deleted payloads.

        Used by fresh-tenant provenance checks that must compare persisted point
        identity against the complete durable mutation log. Quarantined points
        remain stored (and lexically indexed) even though active retrieval
        filters exclude them, so active-only counts cannot verify completeness.
        """
        try:
            query_filter = Filter(must=cast(Any, self._must_conditions_for_filters(filters) or None))
            result = self.client.count(
                collection_name=collection_name,
                count_filter=query_filter,
                exact=exact,
            )
            return int(getattr(result, "count", 0) or 0)
        except UnexpectedResponse as exc:
            if exc.status_code == 404:
                return 0
            raise

    @get_qdrant_retry_decorator(max_attempts=3, min_wait=1, max_wait=5)
    def search_batch(
        self,
        collection_name: str,
        vectors: list[np.ndarray],
        limit: int = 10,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[list[dict[str, Any]]]:
        """Batched ANN queries returning one candidate list per input vector."""
        if not vectors:
            return []
        must_conditions = []
        must_not_conditions = [
            FieldCondition(key="is_deleted", match=MatchValue(value=True)),
            FieldCondition(key="is_archived", match=MatchValue(value=True)),
            FieldCondition(key="metadata.retracted", match=MatchValue(value=True)),
            FieldCondition(key="metadata.quarantined", match=MatchValue(value=True)),
            FieldCondition(key="metadata.trust.quarantined", match=MatchValue(value=True)),
            FieldCondition(key="metadata.lineage_invalid", match=MatchValue(value=True)),
            FieldCondition(key="metadata.lineage_status", match=MatchValue(value="invalid")),
        ]
        if filters:
            if "user_id" in filters:
                must_conditions.append(
                    FieldCondition(key="user_id", match=MatchValue(value=filters["user_id"]))
                )
            if "session_id" in filters:
                must_conditions.append(
                    FieldCondition(key="session_id", match=MatchValue(value=filters["session_id"]))
                )
            if "type" in filters:
                must_conditions.append(
                    FieldCondition(key="type", match=MatchValue(value=filters["type"]))
                )
            if "tags" in filters:
                tags = filters["tags"]
                tags = [tags] if isinstance(tags, str) else tags
                must_conditions.append(FieldCondition(key="tags", match=MatchAny(any=tags)))
        query_filter = Filter(
            must=cast(Any, must_conditions or None),
            must_not=cast(Any, must_not_conditions or None),
        )
        try:
            from qdrant_client.models import QueryRequest

            requests = [
                QueryRequest(
                    query=vec.tolist() if isinstance(vec, np.ndarray) else vec,
                    filter=query_filter,
                    limit=limit,
                    with_payload=True,
                )
                for vec in vectors
            ]
            responses = self.client.query_batch_points(
                collection_name=collection_name, requests=requests
            )
            return [
                [
                    {"id": str(point.id), "score": point.score, "payload": point.payload}
                    for point in response.points
                ]
                for response in responses
            ]
        except Exception:
            return [
                self.search(
                    collection_name=collection_name,
                    vector=vec,
                    limit=limit,
                    filters=filters,
                )
                for vec in vectors
            ]

    def _build_scroll_filter(
        self,
        filters: Optional[dict[str, Any]],
        include_deleted: bool = False,
        include_archived: bool = False,
    ) -> Optional[Filter]:
        must_conditions = self._must_conditions_for_filters(filters)
        must_not_conditions = []
        should_conditions = []

        # Exclude soft-deleted memories using must_not (handles missing field case)
        if not include_deleted:
            must_not_conditions.append(
                FieldCondition(key="is_deleted", match=MatchValue(value=True))
            )

        # Exclude archived memories by default
        if not include_archived:
            must_not_conditions.append(
                FieldCondition(key="is_archived", match=MatchValue(value=True))
            )

        if filters and "should" in filters:
            for should_item in filters["should"]:
                if isinstance(should_item, dict):
                    for key, value in should_item.items():
                        should_conditions.append(
                            FieldCondition(key=key, match=MatchValue(value=value))
                        )

        # Build the filter with must, must_not, and should
        query_filter = None
        if must_conditions or must_not_conditions or should_conditions:
            query_filter = Filter(
                must=cast(Any, must_conditions or None),
                must_not=cast(Any, must_not_conditions or None),
                should=cast(Any, should_conditions or None),
            )
        return query_filter

    @get_qdrant_retry_decorator(max_attempts=3, min_wait=1, max_wait=5)
    def scroll(
        self,
        collection_name: str,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 100,
        include_deleted: bool = False,
        include_archived: bool = False,
        newest_first: bool = False,
    ) -> list[dict[str, Any]]:
        """Scroll through points (with automatic retry on transient failures).

        Args:
            collection_name: Name of the collection
            filters: Optional filters dict
            limit: Maximum number of results
            include_deleted: If True, include soft-deleted memories
            include_archived: If True, include archived memories
            newest_first: If True, return the most recently created points first.
                Qdrant otherwise returns points in id order.
        """
        query_filter = self._build_scroll_filter(
            filters, include_deleted=include_deleted, include_archived=include_archived
        )

        try:
            results, _ = self.client.scroll(
                collection_name=collection_name,
                scroll_filter=query_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
                order_by=(
                    OrderBy(key="created_at", direction=Direction.DESC) if newest_first else None
                ),
            )
            return [{"id": str(r.id), "payload": r.payload} for r in results]
        except UnexpectedResponse as e:
            # Handle the specific case where the collection does not exist
            if e.status_code == 404:
                logger.warning(
                    f"Collection {collection_name} does not exist. Returning empty list."
                )
                return []
            # Re-raise other unexpected errors
            raise

    @get_qdrant_retry_decorator(max_attempts=3, min_wait=1, max_wait=5)
    def scroll_all(
        self,
        collection_name: str,
        filters: Optional[dict[str, Any]] = None,
        page_size: int = 1000,
        max_points: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Scroll every matching point using server-side offset pagination.

        Used for index rebuilds where a single 10k-point page would silently
        truncate larger tenants.
        """
        if page_size <= 0:
            raise ValueError("page_size must be > 0")
        if max_points is not None and max_points < 0:
            raise ValueError("max_points must be >= 0")

        query_filter = self._build_scroll_filter(filters)
        points: list[dict[str, Any]] = []
        offset: Any = None
        try:
            while max_points is None or len(points) < max_points:
                remaining = page_size if max_points is None else max_points - len(points)
                results, next_offset = self.client.scroll(
                    collection_name=collection_name,
                    scroll_filter=query_filter,
                    limit=min(page_size, remaining),
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                points.extend({"id": str(r.id), "payload": r.payload} for r in results)
                if next_offset is None or not results:
                    break
                offset = next_offset
            return points
        except UnexpectedResponse as e:
            if e.status_code == 404:
                logger.warning(
                    f"Collection {collection_name} does not exist. Returning empty list."
                )
                return []
            raise

    @get_qdrant_retry_decorator(max_attempts=3, min_wait=1, max_wait=5)
    def delete(self, collection_name: str, ids: list[str]) -> None:
        """Delete points by IDs (with automatic retry on transient failures)."""
        self._collection_nonempty_cache.pop(collection_name, None)
        # If collection doesn't exist, nothing to delete
        if not self.client.collection_exists(collection_name):
            logger.warning(f"Collection {collection_name} does not exist. Skipping delete.")
            return

        from qdrant_client.models import PointIdsList

        self.client.delete(
            collection_name=collection_name, points_selector=PointIdsList(points=list(ids))
        )

    @get_qdrant_retry_decorator(max_attempts=3, min_wait=1, max_wait=5)
    def get(
        self, collection_name: str, id: str, raise_on_error: bool = False
    ) -> Optional[dict[str, Any]]:
        """Get a single point by ID (with automatic retry on transient failures).

        A failed lookup returns None, like a missing point, unless ``raise_on_error``
        is set.
        """
        # If collection doesn't exist, nothing to get
        if not self.client.collection_exists(collection_name):
            logger.warning(f"Collection {collection_name} does not exist.")
            return None

        try:
            result = self.client.retrieve(
                collection_name=collection_name,
                ids=[id],
                with_payload=True,
                with_vectors=False,
            )
            if result:
                return {"id": str(result[0].id), "payload": result[0].payload}
            return None
        except Exception as e:
            logger.error(f"Failed to get point {id}: {e}")
            if raise_on_error:
                raise
            return None

    @get_qdrant_retry_decorator(max_attempts=3, min_wait=1, max_wait=5)
    def get_many(self, collection_name: str, ids: list[str]) -> list[dict[str, Any]]:
        """Batch payload lookup. Callers must enforce authorization on returned points."""
        if not ids:
            return []
        points = self.client.retrieve(
            collection_name=collection_name,
            ids=list(dict.fromkeys(ids)),
            with_payload=True,
            with_vectors=False,
        )
        return [{"id": str(point.id), "payload": point.payload} for point in points]

    @get_qdrant_retry_decorator(max_attempts=3, min_wait=1, max_wait=5)
    def update(self, collection_name: str, id: str, payload: dict[str, Any]) -> bool:
        """Update payload of an existing point (with automatic retry on transient failures)."""
        # If collection doesn't exist, can't update
        if not self.client.collection_exists(collection_name):
            logger.warning(f"Collection {collection_name} does not exist. Skipping update.")
            return False

        try:
            self.client.set_payload(
                collection_name=collection_name,
                payload=payload,
                points=[id],
            )
            return True
        except Exception as e:
            logger.error(f"Failed to update point {id}: {e}")
            return False

    def write_lock(self, user_id: str) -> WriteLock:
        """Lock one user's memories against other writers on any machine.

        Use it as a context manager around a duplicate check and the insert that depends
        on it.
        """
        if not self._locks_ready:
            with self._locks_init_lock:
                if not self._locks_ready:
                    ensure_lock_collection(self.client, self.collection_locks)
                    self._locks_ready = True
        return WriteLock(self.client, self.collection_locks, user_id)

    def create_snapshot(self, collection_name: str) -> str:
        """Create collection snapshot."""
        result = self.client.create_snapshot(collection_name=collection_name)
        if result is None or not hasattr(result, "name"):
            raise ValueError(f"Failed to create snapshot for {collection_name}")
        return result.name

    def collection_exists(self, collection_name: str) -> bool:
        """Return whether a collection exists in Qdrant."""
        return bool(self.client.collection_exists(collection_name=collection_name))

    def count_points(self, collection_name: str) -> int:
        """Return exact point count for a collection (0 when missing)."""
        if not self.collection_exists(collection_name):
            return 0
        result = self.client.count(collection_name=collection_name, exact=True)
        return int(getattr(result, "count", 0) or 0)

    @get_qdrant_retry_decorator(max_attempts=3, min_wait=1, max_wait=5)
    def collection_consistency_state(self, collection_name: str) -> dict[str, Any]:
        """Compute a full logical digest (ids + payloads + vectors) for backup fencing.

        Point counts alone cannot detect same-count updates, delete+insert swaps or
        payload/vector rewrites. Backup consistency uses this digest before and after
        each snapshot and between stages; failure to read any point fails closed.
        """
        if not self.collection_exists(collection_name):
            empty = json.dumps(
                {"collection": collection_name, "exists": False},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            return {
                "collection": collection_name,
                "exists": False,
                "points": 0,
                "state_sha256": hashlib.sha256(empty).hexdigest(),
            }
        page_count = 0
        digest_sum = 0
        modulus = 1 << 256
        offset: Any = None
        while True:
            results, next_offset = self.client.scroll(
                collection_name=collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            for record in results:
                canonical = {
                    "id": str(record.id),
                    "payload": _canonical_state_value(record.payload or {}),
                    "vector": _canonical_state_value(record.vector),
                }
                encoded = json.dumps(
                    canonical,
                    sort_keys=True,
                    separators=(",", ":"),
                    default=str,
                ).encode("utf-8")
                digest_sum = (
                    digest_sum + int.from_bytes(hashlib.sha256(encoded).digest(), "big")
                ) % modulus
                page_count += 1
            results = []  # release page before fetching the next bounded page
            if next_offset is None or not results:
                # ``results`` was cleared after processing; rely on next_offset
                # to determine completion (Qdrant returns None on last page).
                if next_offset is None:
                    break
            offset = next_offset
        body = json.dumps(
            {
                "collection": collection_name,
                "exists": True,
                "points": page_count,
                "record_digest_sum": f"{digest_sum:064x}",
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return {
            "collection": collection_name,
            "exists": True,
            "points": page_count,
            "state_sha256": hashlib.sha256(body).hexdigest(),
        }

    def invalidate_caches(self) -> None:
        """Drop process-local Qdrant lookup caches after restore/collection changes."""
        with self._search_filter_lock:
            self._search_filter_cache.clear()
        self._collection_nonempty_cache.clear()

    def _snapshot_headers(self) -> dict[str, str]:
        return {"api-key": self._api_key} if self._api_key else {}

    def _snapshot_url(self, collection_name: str, suffix: str) -> str:
        from urllib.parse import quote

        collection = quote(collection_name, safe="")
        return f"{self._url}/collections/{collection}/snapshots{suffix}"

    def download_snapshot(
        self,
        collection_name: str,
        snapshot_name: str,
        destination: Any,
    ) -> dict[str, Any]:
        """Download a collection snapshot file with auth and atomic write.

        Returns ``{"file", "sha256", "size_bytes"}`` after streaming the file to
        ``destination``. Snapshot paths are validated to stay inside the target.
        """
        import hashlib
        import os
        import tempfile
        from pathlib import Path
        from urllib.parse import quote

        if not snapshot_name or Path(snapshot_name).name != snapshot_name:
            raise ValueError(f"Unsafe snapshot name: {snapshot_name!r}")
        target = Path(destination).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        url = self._snapshot_url(collection_name, f"/{quote(snapshot_name, safe='')}")
        import httpx

        fd, temp_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".part", dir=str(target.parent)
        )
        os.close(fd)
        temp_path = Path(temp_name)
        digest = hashlib.sha256()
        size = 0
        try:
            with httpx.stream(
                "GET",
                url,
                headers=self._snapshot_headers(),
                timeout=300.0,
                follow_redirects=False,
            ) as response:
                if response.status_code != 200:
                    raise ConnectionError(
                        f"Snapshot download failed for {collection_name}/{snapshot_name}: "
                        f"HTTP {response.status_code}"
                    )
                with temp_path.open("wb") as handle:
                    for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        digest.update(chunk)
                        size += len(chunk)
                    handle.flush()
                    os.fsync(handle.fileno())
            os.chmod(temp_path, 0o600)
            os.replace(temp_path, target)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
        return {"file": str(target), "sha256": digest.hexdigest(), "size_bytes": size}

    def upload_snapshot(self, collection_name: str, snapshot_path: Any) -> bool:
        """Upload a snapshot file to recover/replace a Qdrant collection."""
        from pathlib import Path

        import httpx

        source = Path(snapshot_path).expanduser()
        if not source.is_file():
            raise FileNotFoundError(f"Snapshot file missing: {source}")
        url = self._snapshot_url(collection_name, "/upload")
        with source.open("rb") as handle:
            response = httpx.post(
                url,
                headers=self._snapshot_headers(),
                params={"priority": "snapshot"},
                files={"snapshot": (source.name, handle, "application/octet-stream")},
                timeout=300.0,
                follow_redirects=False,
            )
        if response.status_code < 200 or response.status_code >= 300:
            raise ConnectionError(
                f"Snapshot upload failed for {collection_name}/{source.name}: "
                f"HTTP {response.status_code}"
            )
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        if payload.get("result") is False:
            raise ConnectionError(
                f"Snapshot upload rejected for {collection_name}/{source.name}"
            )
        return True

    @get_qdrant_retry_decorator(max_attempts=3, min_wait=1, max_wait=5)
    def list_snapshots(self, collection_name: str) -> list[str]:
        """List snapshot names for a collection."""
        if not self.client.collection_exists(collection_name):
            return []
        snapshots = self.client.list_snapshots(collection_name=collection_name)
        names: list[str] = []
        for item in snapshots or []:
            name = getattr(item, "name", None)
            if name is None and isinstance(item, dict):
                name = item.get("name")
            if name:
                names.append(str(name))
        return names

    @get_qdrant_retry_decorator(max_attempts=3, min_wait=1, max_wait=5)
    def delete_snapshot(self, collection_name: str, snapshot_name: str) -> bool:
        """Delete a collection snapshot (for forgetting/retention cleanup)."""
        if not snapshot_name:
            return False
        if not self.client.collection_exists(collection_name):
            return False
        self.client.delete_snapshot(
            collection_name=collection_name, snapshot_name=snapshot_name
        )
        return True

    @get_qdrant_retry_decorator(max_attempts=3, min_wait=1, max_wait=5)
    def delete_collection(self, collection_name: str) -> bool:
        """Delete a collection if it exists (used for migration shadow cleanup)."""
        if not self.client.collection_exists(collection_name):
            return False
        self.client.delete_collection(collection_name=collection_name)
        self._ready_collections.discard(collection_name)
        return True
