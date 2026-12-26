"""Comprehensive memory management service with CRUD, batch, dedup, and consolidation."""

import asyncio
import hashlib
import json
import logging
import time
import weakref
from contextlib import AsyncExitStack
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional, cast

import numpy as np

from hippocampai.adapters.llm_base import BaseLLM
from hippocampai.consistency import (
    IdempotencyConflictError,
    MemoryMutationCoordinator,
    MutationStore,
    TombstonedMemoryError,
    request_hash,
)
from hippocampai.consistency.lifecycle_store import LifecycleStateStore
from hippocampai.embed.embedder import Embedder
from hippocampai.models.memory import Memory, MemoryType, RetrievalResult
from hippocampai.pipeline.conflict_resolution import (
    ConflictResolutionStrategy,
    MemoryConflictResolver,
)
from hippocampai.pipeline.consolidate import MemoryConsolidator, is_protected_memory
from hippocampai.pipeline.conversation_memory import (
    ConversationMemoryManager,
    ConversationSummary,
    ConversationTurn,
    SpeakerRole,
)
from hippocampai.pipeline.dedup import MemoryDeduplicator, same_memory_identity
from hippocampai.pipeline.errors import MemoryNotFoundError
from hippocampai.pipeline.memory_lifecycle import (
    LifecycleConfig,
    MemoryLifecycleManager,
    MemoryTier,
)
from hippocampai.pipeline.memory_merge import (
    MemoryMergeEngine,
    MergeCandidate,
    MergeResult,
    MergeStrategy,
)
from hippocampai.pipeline.memory_quality import (
    DuplicateCluster,
    HealthStatus,
    MemoryHealthScore,
    MemoryQualityMonitor,
    MemoryStoreHealth,
    TopicCoverage,
)
from hippocampai.retrieval.rerank import Reranker
from hippocampai.retrieval.retriever import HybridRetriever
from hippocampai.storage.redis_store import AsyncMemoryKVStore
from hippocampai.vector.qdrant_store import QdrantStore
from hippocampai.vector.write_lock import WriteLock

logger = logging.getLogger(__name__)


class MemoryLockManager:
    """Thread-safe async lock manager for memory operations.

    Uses weak references to automatically cleanup locks when no longer in use.
    Provides atomic lock acquisition to prevent race conditions between coroutines.
    """

    def __init__(self, max_locks: int = 10000) -> None:
        """Initialize the lock manager.

        Args:
            max_locks: Maximum number of locks to hold (prevents unbounded growth)
        """
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
        self._strong_refs: dict[str, asyncio.Lock] = {}
        self._ref_counts: dict[str, int] = {}
        self._manager_lock = asyncio.Lock()
        self._max_locks = max_locks

    async def acquire(self, memory_id: str) -> asyncio.Lock:
        """Atomically get or create a lock for a memory ID.

        Args:
            memory_id: The memory ID to lock

        Returns:
            The lock for this memory ID (already acquired)
        """
        async with self._manager_lock:
            # Check if we have a lock for this memory
            lock = self._strong_refs.get(memory_id)
            if lock is None:
                # Cleanup if at capacity
                if len(self._strong_refs) >= self._max_locks:
                    self._cleanup_unused_locks()

                # Create new lock
                lock = asyncio.Lock()
                self._strong_refs[memory_id] = lock
                self._ref_counts[memory_id] = 0

            # Increment reference count
            self._ref_counts[memory_id] = self._ref_counts.get(memory_id, 0) + 1

        # Acquire the lock outside the manager lock to prevent deadlock
        await lock.acquire()
        return lock

    async def release(self, memory_id: str, lock: asyncio.Lock) -> None:
        """Release a lock and decrement reference count.

        Args:
            memory_id: The memory ID being unlocked
            lock: The lock to release
        """
        # Release the lock first
        try:
            lock.release()
        except RuntimeError:
            # Lock wasn't held - shouldn't happen but handle gracefully
            logger.warning(f"Attempted to release unheld lock for memory {memory_id}")

        async with self._manager_lock:
            if memory_id in self._ref_counts:
                self._ref_counts[memory_id] -= 1

                # Remove lock if no more references
                if self._ref_counts[memory_id] <= 0:
                    self._strong_refs.pop(memory_id, None)
                    self._ref_counts.pop(memory_id, None)

    def _cleanup_unused_locks(self) -> None:
        """Remove locks with zero references (called under _manager_lock)."""
        to_remove = [mid for mid, count in self._ref_counts.items() if count <= 0]
        for memory_id in to_remove:
            self._strong_refs.pop(memory_id, None)
            self._ref_counts.pop(memory_id, None)


# Global lock manager instance
_memory_lock_manager = MemoryLockManager()


class MemoryManagementService:
    """
    Comprehensive memory management service.

    Provides:
    - CRUD operations (create, read, update, delete)
    - Batch operations (batch create, update, delete)
    - Automatic extraction from conversation logs
    - Hybrid search with customizable weights
    - Deduplication service
    - Consolidation service
    - Conflict resolution for contradictory memories
    """

    def __init__(
        self,
        qdrant_store: QdrantStore,
        embedder: Embedder,
        reranker: Reranker,
        redis_store: AsyncMemoryKVStore,
        llm: Optional[BaseLLM] = None,
        weights: Optional[dict[str, float]] = None,
        half_lives: Optional[dict[str, int]] = None,
        dedup_threshold: float = 0.88,
        enable_conflict_resolution: bool = True,
        conflict_resolution_strategy: ConflictResolutionStrategy = ConflictResolutionStrategy.TEMPORAL,
        conflict_similarity_threshold: float = 0.75,
        lifecycle_config: Optional[LifecycleConfig] = None,
        enable_lifecycle_management: bool = True,
        mutation_store: Optional[MutationStore] = None,
        lifecycle_store: Optional[LifecycleStateStore] = None,
        enable_truth_maintenance: bool = True,
        retrieval_max_per_session: int = 0,
        retrieval_max_per_type: int = 0,
        rerank_max_candidates: int = 100,
        bm25_max_tenants: int = 32,
        bm25_rebuild_page_size: int = 1000,
        retrieval_search_workers: int = 2,
    ):
        """
        Initialize memory management service.

        Args:
            qdrant_store: Vector store for memories
            embedder: Embedding model
            reranker: Reranking model
            redis_store: Redis KV store for caching
            llm: Optional LLM for extraction and consolidation
            weights: Optional custom scoring weights
            half_lives: Optional custom half-lives for memory types
            dedup_threshold: Similarity threshold for deduplication
            enable_conflict_resolution: Enable automatic conflict detection and resolution
            conflict_resolution_strategy: Default strategy for resolving conflicts
            conflict_similarity_threshold: Minimum similarity to check for conflicts
            lifecycle_config: Optional lifecycle management configuration
            enable_lifecycle_management: Enable automatic memory tiering and lifecycle management
        """
        self.qdrant = qdrant_store
        self.embedder = embedder
        self.redis = redis_store
        self.llm = llm
        self.mutation_coordinator = (
            MemoryMutationCoordinator(mutation_store) if mutation_store is not None else None
        )
        self.enable_conflict_resolution = enable_conflict_resolution
        self.conflict_resolution_strategy = conflict_resolution_strategy
        self.enable_lifecycle_management = enable_lifecycle_management

        # Initialize retriever
        self.retriever = HybridRetriever(
            qdrant_store=qdrant_store,
            embedder=embedder,
            reranker=reranker,
            weights=weights,
            half_lives=half_lives,
            max_per_session=retrieval_max_per_session,
            max_per_type=retrieval_max_per_type,
            rerank_max_candidates=rerank_max_candidates,
            bm25_max_tenants=bm25_max_tenants,
            bm25_rebuild_page_size=bm25_rebuild_page_size,
            search_workers=retrieval_search_workers,
        )

        # Initialize deduplicator
        self.deduplicator = MemoryDeduplicator(
            qdrant_store=qdrant_store,
            embedder=embedder,
            reranker=reranker,
            similarity_threshold=dedup_threshold,
        )

        # Initialize consolidator
        self.consolidator = MemoryConsolidator(llm=llm)

        # Initialize conflict resolver
        self.conflict_resolver = MemoryConflictResolver(
            embedder=embedder,
            llm=llm,
            default_strategy=conflict_resolution_strategy,
            similarity_threshold=conflict_similarity_threshold,
        )

        # Initialize lifecycle manager
        self.lifecycle_manager = MemoryLifecycleManager(
            config=lifecycle_config or LifecycleConfig()
        )

        # Initialize quality monitor
        self.quality_monitor = MemoryQualityMonitor(
            stale_threshold_days=90,
            duplicate_threshold=0.85,
            near_duplicate_threshold=0.70,
        )

        # Initialize conversation memory manager
        self.conversation_manager = ConversationMemoryManager(
            llm=llm,
        )

        # Initialize memory merge engine
        self.merge_engine = MemoryMergeEngine(
            llm=llm,
            similarity_threshold=0.85,
            auto_merge_threshold=0.9,
        )

        # Durable lifecycle components shared through the configured SQLite store.
        self.lifecycle_store = lifecycle_store
        from hippocampai.feedback.feedback_manager import FeedbackManager

        self.feedback_manager = FeedbackManager(state_store=lifecycle_store)
        self.retriever.feedback_manager = self.feedback_manager
        self.truth_maintenance: Optional[Any] = None
        if enable_truth_maintenance and self.conflict_resolver is not None:
            from hippocampai.pipeline.truth_maintenance import TruthMaintenanceSystem

            self.truth_maintenance = TruthMaintenanceSystem(
                conflict_resolver=self.conflict_resolver,
                config=None,
                state_store=lifecycle_store,
            )
        from hippocampai.retention.policies import RetentionPolicyManager

        self.retention_manager = RetentionPolicyManager(
            qdrant_store=qdrant_store,
            delete_callback=self.delete_memory,
            state_store=lifecycle_store,
        )

        # Optional callbacks let the API process clean derived state owned by
        # separate MemoryClient instances (graph/session/prospective/version).
        self._artifact_cleanup_callbacks: list[
            Callable[[str, Optional[Memory], Optional[str]], None]
        ] = []

        # Query cache TTL (60 seconds)
        self.query_cache_ttl = 60

    def register_artifact_cleanup(
        self, callback: Callable[[str, Optional[Memory], Optional[str]], None]
    ) -> None:
        """Register a best-effort cleanup hook invoked after a memory delete."""
        if callback not in self._artifact_cleanup_callbacks:
            self._artifact_cleanup_callbacks.append(callback)

    def _generate_query_cache_key(
        self,
        query: str,
        user_id: str,
        session_id: Optional[str],
        k: int,
        filters: Optional[dict[str, Any]],
        custom_weights: Optional[dict[str, float]],
        write_version: str = "0",
    ) -> str:
        """Generate a cache key for query results."""
        cache_data = {
            "query": query,
            "user_id": user_id,
            "session_id": session_id,
            "k": k,
            "filters": filters,
            "weights": custom_weights,
            "write_version": write_version,
            "schema": 2,
        }
        cache_str = json.dumps(cache_data, sort_keys=True)
        cache_hash = hashlib.sha256(cache_str.encode()).hexdigest()
        return f"query_cache:{cache_hash}"

    async def _handle_duplicate_check(
        self,
        memory: Memory,
        user_id: str,
        metadata: Optional[dict[str, Any]],
        vector: Optional[np.ndarray] = None,
    ) -> tuple[Optional[Memory], bool]:
        """Handle duplicate check and return (existing_memory, should_continue)."""
        if (metadata or {}).get("skip_duplicate_check", False):
            return None, True

        action, duplicate_ids = self.deduplicator.check_duplicate(memory, user_id, vector)

        if action in ("skip", "update") and duplicate_ids:
            logger.info(f"Skipping duplicate memory: {memory.id}")
            existing_id = duplicate_ids[0]
            try:
                existing_memory = await self.get_memory(existing_id, track_access=False)
                if existing_memory is None:
                    logger.warning(
                        f"Detected duplicate {existing_id} no longer exists, creating new memory"
                    )
                    return None, True
                if same_memory_identity(memory, existing_memory.model_dump(mode="json")):
                    return existing_memory, False
                return None, True
            except Exception as e:
                logger.error(f"Error retrieving duplicate memory {existing_id}: {e}")
                raise MemoryNotFoundError(f"Duplicate memory {existing_id} not found")

        return None, True

    async def _apply_conflict_resolutions(
        self,
        memory: Memory,
        conflicts: list,
        auto_resolve: bool,
        resolution_strategy: Optional[ConflictResolutionStrategy] = None,
    ) -> Memory:
        """Apply conflict resolutions and return possibly modified memory."""
        if not auto_resolve:
            logger.info(f"Flagging {len(conflicts)} conflict(s) for user review")
            memory.metadata["has_conflicts"] = True
            memory.metadata["conflict_count"] = len(conflicts)
            memory.metadata["conflict_ids"] = [c.id for c in conflicts]
            return memory

        memories_to_delete: set[str] = set()
        keep_first_memory = None
        merged_memory = None

        for conflict in conflicts:
            resolution = self.conflict_resolver.resolve_conflict(
                conflict, strategy=resolution_strategy or self.conflict_resolution_strategy
            )

            if resolution.action == "keep_first":
                keep_first_memory = conflict.memory_1
                break
            elif resolution.action == "keep_second":
                memories_to_delete.add(conflict.memory_1.id)
            elif resolution.action == "merge":
                merged_memory = resolution.updated_memory
                memories_to_delete.update(resolution.deleted_memory_ids)
            elif resolution.action in ["flag", "keep_both"]:
                await self.update_memory(
                    memory_id=conflict.memory_1.id,
                    metadata=conflict.memory_1.metadata,
                )
                memory.metadata.update(conflict.memory_2.metadata)

        if keep_first_memory:
            logger.info(f"Conflict resolved: keeping existing memory {keep_first_memory.id}")
            return keep_first_memory
        if merged_memory:
            logger.info("Conflict resolved: merged memories into new memory")
            memory = merged_memory

        for mem_id in memories_to_delete:
            try:
                await self.delete_memory(mem_id)
                logger.info(f"Deleted conflicting memory: {mem_id}")
            except Exception as e:
                logger.warning(f"Failed to delete memory {mem_id}: {e}")

        return memory

    async def _mark_bm25_dirty(self, user_id: str) -> int:
        """Advance the tenant's monotonic BM25 write version in Redis.

        Key: ``hippocampai:bm25_write_version:{user_id}``
        Value: strictly increasing integer counter (not wall-clock time), so
        clock skew and same-millisecond writes cannot leave a stale index
        considered fresh on another worker.
        """
        key = f"hippocampai:bm25_write_version:{user_id}"
        store = self.redis.store
        incr = getattr(store, "incr", None)
        if callable(incr):
            return int(await incr(key))
        # Fallback for legacy/custom cache backends without atomic INCR.
        previous_raw = await store.get(key)
        try:
            previous = int(previous_raw) if previous_raw is not None else 0
        except (TypeError, ValueError):
            previous = 0
        version = previous + 1
        await store.set(key, str(version))
        return version

    async def _store_and_cache_memory(self, memory: Memory, vector: np.ndarray) -> None:
        """Store memory in vector DB and cache."""
        collection = memory.collection_name(
            self.qdrant.collection_facts, self.qdrant.collection_prefs
        )
        text = memory.text
        self.qdrant.upsert(
            collection_name=collection,
            id=memory.id,
            vector=vector,
            payload=memory.model_dump(mode="json"),
        )
        await self.redis.set_memory(memory.id, memory.model_dump(mode="json"))
        await self._mark_bm25_dirty(memory.user_id)

        try:
            from hippocampai.monitoring.prometheus_metrics import (
                memories_created_total,
                memory_operations_total,
                memory_size_bytes,
            )

            memory_operations_total.labels(operation="create", status="success").inc()
            memories_created_total.labels(memory_type=memory.type.value).inc()
            memory_size_bytes.labels(memory_type=memory.type.value).observe(
                len(text.encode("utf-8"))
            )
        except Exception as metrics_err:
            logger.warning(f"Failed to track Prometheus metrics: {metrics_err}")

    async def create_memory(
        self,
        text: str,
        user_id: str,
        session_id: Optional[str] = None,
        memory_type: str = "fact",
        importance: Optional[float] = None,
        tags: Optional[list[str]] = None,
        ttl_days: Optional[int] = None,
        metadata: Optional[dict[str, Any]] = None,
        check_duplicate: bool = True,
        check_conflicts: bool = True,
        auto_resolve_conflicts: bool = False,
        resolution_strategy: Optional[ConflictResolutionStrategy] = None,
        idempotency_key: Optional[str] = None,
        operation_id: Optional[str] = None,
    ) -> Memory:
        """
        Create a new memory with optional deduplication and conflict resolution.

        Args:
            text: Memory content
            user_id: User identifier
            session_id: Optional session identifier
            memory_type: Type of memory
            importance: Importance score (0-10)
            tags: Optional tags
            ttl_days: Optional time-to-live in days
            metadata: Optional metadata
            check_duplicate: Whether to check for duplicates
            check_conflicts: Whether to check for conflicting memories
            auto_resolve_conflicts: Explicitly opt in to automatic conflict resolution
            resolution_strategy: Optional request-local conflict resolution policy
            idempotency_key: Optional caller-supplied idempotency key
            operation_id: Optional externally supplied operation ID

        Returns:
            Created memory
        """
        # Create memory object
        memory = Memory(
            text=text,
            user_id=user_id,
            session_id=session_id,
            type=MemoryType(memory_type),
            importance=importance if importance is not None else 5.0,
            tags=tags or [],
            metadata=metadata or {},
        )
        if ttl_days:
            memory.expires_at = datetime.now(timezone.utc) + timedelta(days=ttl_days)
        memory.calculate_size_metrics()

        coordinator = getattr(self, "mutation_coordinator", None)
        durable_operation_id: Optional[str] = None
        if coordinator is not None:
            request_data = {
                "op": "create",
                "text": text,
                "user_id": user_id,
                "session_id": session_id,
                "memory_type": memory_type,
                "importance": importance,
                "tags": tags,
                "ttl_days": ttl_days,
                "metadata": metadata,
                "check_duplicate": check_duplicate,
                "check_conflicts": check_conflicts,
                "auto_resolve_conflicts": auto_resolve_conflicts,
                "resolution_strategy": (
                    resolution_strategy.value if resolution_strategy is not None else None
                ),
            }
            collection = memory.collection_name(
                self.qdrant.collection_facts, self.qdrant.collection_prefs
            )
            record, created = coordinator.begin(
                user_id=user_id,
                memory_id=memory.id,
                operation="create",
                payload={
                    "memory": memory.model_dump(mode="json"),
                    "collection": collection,
                },
                idempotency_key=idempotency_key,
                operation_id=operation_id,
                request_digest=request_hash(request_data),
            )
            durable_operation_id = record.operation_id
            if not created:
                if record.status == "completed" and isinstance(record.result, dict):
                    return Memory(**record.result)
                if record.status == "compensated":
                    raise TombstonedMemoryError(
                        f"Memory {record.memory_id} was deleted before replay"
                    )
                memory.id = record.memory_id
                if record.status == "failed":
                    coordinator.store.retry_operation(record.operation_id)
            if coordinator.is_tombstoned(memory.id):
                coordinator.store.compensate_operation(
                    record.operation_id, "tombstoned_before_create"
                )
                raise TombstonedMemoryError(f"Memory {memory.id} is durably deleted")

        try:
            async with self.qdrant.write_lock(user_id) as lock:
                stored = await self._store_unless_duplicate(
                    memory,
                    metadata,
                    check_duplicate,
                    check_conflicts,
                    auto_resolve_conflicts,
                    lock,
                    resolution_strategy,
                )
        except Exception as exc:
            if coordinator is not None and durable_operation_id is not None:
                coordinator.fail(durable_operation_id, str(exc), retryable=True)
            raise

        if coordinator is not None and durable_operation_id is not None:
            result_json = stored.model_dump(mode="json")
            if stored.id == memory.id:
                coordinator.complete(
                    durable_operation_id,
                    result=result_json,
                    mark_version={
                        "memory_id": stored.id,
                        "user_id": stored.user_id,
                        "create": True,
                    },
                )
            else:
                coordinator.complete(durable_operation_id, result=result_json)
                if coordinator.store.get_current_version(stored.id) == 0:
                    coordinator.store.set_created_version(stored.id, stored.user_id)
        if self.truth_maintenance is not None and (
            stored.id == memory.id
            and self.truth_maintenance.get_belief_by_memory(stored.id) is None
        ):
            try:
                self.truth_maintenance.evaluate_belief(
                    memory_id=stored.id,
                    text=stored.text,
                    user_id=stored.user_id,
                    confidence=(stored.importance / 10.0 if stored.importance is not None else 0.5),
                    justification_type="direct_observation",
                )
            except Exception as tms_err:  # noqa: BLE001
                logger.warning("TMS belief evaluation failed: %s", tms_err)

        return stored

    async def _store_unless_duplicate(
        self,
        memory: Memory,
        metadata: Optional[dict[str, Any]],
        check_duplicate: bool,
        check_conflicts: bool,
        auto_resolve_conflicts: bool,
        lock: WriteLock,
        resolution_strategy: Optional[ConflictResolutionStrategy] = None,
    ) -> Memory:
        """Check a new memory against the existing ones and store it.

        ``lock`` must be held, so that no other writer adds a similar memory meanwhile.
        """
        text, user_id, memory_type = memory.text, memory.user_id, memory.type.value

        # Encode at most once unless explicit resolution changes the stored text.
        vector = self.embedder.encode_single(text)
        # Check duplicates
        if check_duplicate:
            existing, should_continue = await self._handle_duplicate_check(
                memory, user_id, metadata, vector
            )
            if not should_continue:
                return cast(Memory, existing)

        # Check for conflicts
        if check_conflicts and self.enable_conflict_resolution:
            existing_memories = await self.get_memories(
                user_id=user_id,
                memory_type=memory_type,
                limit=100,
            )
            if existing_memories:
                conflicts = self.conflict_resolver.detect_conflicts(
                    memory, existing_memories, check_llm=bool(self.llm)
                )
                if conflicts:
                    logger.info(
                        f"Detected {len(conflicts)} conflict(s) for new memory: '{text[:50]}...'"
                    )
                    result = await self._apply_conflict_resolutions(
                        memory, conflicts, auto_resolve_conflicts, resolution_strategy
                    )
                    # If we got back an existing memory (keep_first), return it
                    if result.id != memory.id and result.id in [c.memory_1.id for c in conflicts]:
                        return result
                    memory = result

        # Store and cache
        lock.ensure_held()
        if memory.text != text:
            vector = self.embedder.encode_single(memory.text)
        await self._store_and_cache_memory(memory, vector)
        logger.info(f"Created memory {memory.id} for user {user_id}")
        return memory

    async def get_memory(self, memory_id: str, track_access: bool = True) -> Optional[Memory]:
        """
        Get a memory by ID.

        Args:
            memory_id: Memory identifier
            track_access: Whether to track this access and update lifecycle metrics

        Returns:
            Memory object or None if not found
        """
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is not None and coordinator.is_tombstoned(memory_id):
            return None
        # Try Redis cache first
        cached = await self.redis.get_memory(memory_id)
        if cached:
            memory = Memory(**cached)
            if track_access and self.enable_lifecycle_management:
                # Increment access count asynchronously without mutating the returned object
                memory_copy = memory.model_copy(deep=True)
                memory_copy.access_count += 1
                asyncio.create_task(self._update_memory_access(memory_copy))
            return memory

        # Fall back to vector store
        # Try both collections
        for collection in [self.qdrant.collection_facts, self.qdrant.collection_prefs]:
            try:
                point = self.qdrant.get(collection_name=collection, id=memory_id)
                if point:
                    payload = point["payload"]
                    memory = Memory(**payload)

                    if track_access and self.enable_lifecycle_management:
                        # Update access metrics asynchronously using a copy
                        memory_copy = memory.model_copy(deep=True)
                        memory_copy.access_count += 1
                        asyncio.create_task(self._update_memory_access(memory_copy))

                    # Cache in Redis without in-place mutations
                    await self.redis.set_memory(memory_id, memory.model_dump(mode="json"))
                    return memory
            except Exception as e:
                logger.debug(f"Memory {memory_id} not found in {collection}: {e}")

        return None

    async def update_memory(
        self,
        memory_id: str,
        text: Optional[str] = None,
        importance: Optional[float] = None,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        expires_at: Optional[datetime] = None,
        expected_version: Optional[int] = None,
        idempotency_key: Optional[str] = None,
        operation_id: Optional[str] = None,
    ) -> Optional[Memory]:
        """Serialize updates per memory ID before applying mutation coordination."""
        lock = await _memory_lock_manager.acquire(memory_id)
        try:
            return await self._update_memory_locked(
                memory_id=memory_id,
                text=text,
                importance=importance,
                tags=tags,
                metadata=metadata,
                expires_at=expires_at,
                expected_version=expected_version,
                idempotency_key=idempotency_key,
                operation_id=operation_id,
            )
        finally:
            await _memory_lock_manager.release(memory_id, lock)

    async def _update_memory_locked(
        self,
        memory_id: str,
        text: Optional[str] = None,
        importance: Optional[float] = None,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        expires_at: Optional[datetime] = None,
        expected_version: Optional[int] = None,
        idempotency_key: Optional[str] = None,
        operation_id: Optional[str] = None,
    ) -> Optional[Memory]:
        """
        Update an existing memory.

        Args:
            memory_id: Memory identifier
            text: Optional new text
            importance: Optional new importance
            tags: Optional new tags
            metadata: Optional new metadata
            expires_at: Optional new expiration date
            expected_version: Optional optimistic-concurrency version
            idempotency_key: Optional caller-supplied idempotency key
            operation_id: Optional externally supplied operation ID

        Returns:
            Updated memory or None if not found
        """
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is not None and coordinator.is_tombstoned(memory_id):
            return None
        # Get existing memory (don't track access to avoid race condition with cache update)
        memory = await self.get_memory(memory_id, track_access=False)
        if not memory:
            return None

        durable_operation_id: Optional[str] = None
        request_digest: Optional[str] = None
        if coordinator is not None:
            request_data = {
                "op": "update",
                "memory_id": memory_id,
                "text": text,
                "importance": importance,
                "tags": tags,
                "metadata": metadata,
                "expires_at": expires_at.isoformat() if expires_at else None,
            }
            request_digest = request_hash(request_data)
            if idempotency_key is not None:
                existing = coordinator.store.get_operation_by_idempotency(
                    memory.user_id, idempotency_key
                )
                if existing is not None:
                    if existing.request_hash != request_digest:
                        raise IdempotencyConflictError(
                            "Idempotency key was reused with a different request payload"
                        )
                    if existing.status == "completed" and isinstance(existing.result, dict):
                        return Memory(**existing.result)
                    if existing.memory_id != memory_id:
                        raise IdempotencyConflictError(
                            "Idempotency key belongs to a different memory"
                        )
                    durable_operation_id = existing.operation_id
                    if existing.status == "failed":
                        coordinator.store.retry_operation(existing.operation_id)
            coordinator.store.check_version(memory_id, expected_version)

        # Update fields
        if text is not None:
            memory.text = text
            memory.calculate_size_metrics()
        if importance is not None:
            memory.importance = importance
        if tags is not None:
            memory.tags = tags
        if metadata is not None:
            memory.metadata.update(metadata)
        if expires_at is not None:
            memory.expires_at = expires_at

        memory.updated_at = datetime.now(timezone.utc)

        # Update in vector store
        collection = memory.collection_name(
            self.qdrant.collection_facts, self.qdrant.collection_prefs
        )
        if coordinator is not None:
            payload = {
                "memory": memory.model_dump(mode="json"),
                "collection": collection,
            }
            if durable_operation_id is None:
                record, _ = coordinator.begin(
                    user_id=memory.user_id,
                    memory_id=memory_id,
                    operation="update",
                    payload=payload,
                    idempotency_key=idempotency_key,
                    operation_id=operation_id,
                    request_digest=request_digest,
                )
                durable_operation_id = record.operation_id

        # Always re-upsert with re-embedding (simpler and ensures consistency)
        vector = self.embedder.encode_single(memory.text)
        try:
            self.qdrant.upsert(
                collection_name=collection,
                id=memory.id,
                vector=vector,
                payload=memory.model_dump(mode="json"),
            )

            # Update cache
            await self.redis.set_memory(memory.id, memory.model_dump(mode="json"))
            await self._mark_bm25_dirty(memory.user_id)
        except Exception as exc:
            if coordinator is not None and durable_operation_id is not None:
                coordinator.fail(durable_operation_id, str(exc), retryable=True)
            raise

        if coordinator is not None and durable_operation_id is not None:
            if coordinator.is_tombstoned(memory_id):
                # Lost a race with deletion: remove the stale upsert and do not
                # advance the entity as live/visible.
                try:
                    self.qdrant.delete(collection_name=collection, ids=[memory_id])
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to remove stale upsert for %s: %s", memory_id, exc)
                coordinator.store.compensate_operation(
                    durable_operation_id, "tombstoned_during_update"
                )
                await self.redis.delete_memory(memory_id)
                return None
            coordinator.complete(
                durable_operation_id,
                result=memory.model_dump(mode="json"),
                mark_version={
                    "memory_id": memory.id,
                    "user_id": memory.user_id,
                    "deleted": False,
                    "create": False,
                },
            )

        if self.truth_maintenance is not None:
            try:
                belief = self.truth_maintenance.get_belief_by_memory(memory.id)
                if belief is None:
                    self.truth_maintenance.evaluate_belief(
                        memory_id=memory.id,
                        text=memory.text,
                        user_id=memory.user_id,
                        confidence=memory.confidence,
                        justification_type="direct_observation",
                    )
                else:
                    self.truth_maintenance.update_memory_belief(
                        memory.id,
                        text=memory.text,
                        confidence=memory.confidence,
                        user_id=memory.user_id,
                        reason="memory_updated",
                    )
            except Exception as tms_err:  # noqa: BLE001
                logger.warning("TMS belief update failed: %s", tms_err)

        logger.info(f"Updated memory {memory_id}")
        return memory

    async def delete_memory(
        self,
        memory_id: str,
        user_id: Optional[str] = None,
        expected_version: Optional[int] = None,
        idempotency_key: Optional[str] = None,
        operation_id: Optional[str] = None,
        reason: str = "deleted",
    ) -> bool:
        """
        Delete a memory.

        Args:
            memory_id: Memory identifier
            user_id: Optional user ID for authorization
            expected_version: Optional optimistic-concurrency version
            idempotency_key: Optional caller-supplied idempotency key
            operation_id: Optional externally supplied operation ID
            reason: Durable tombstone reason (deleted, expired, retention, ...)

        Returns:
            True if deleted, False otherwise
        """
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is not None and coordinator.is_tombstoned(memory_id):
            if coordinator is not None and idempotency_key and user_id:
                existing = coordinator.store.get_operation_by_idempotency(user_id, idempotency_key)
                if (
                    existing is not None
                    and existing.memory_id == memory_id
                    and existing.status == "completed"
                ):
                    return True
            return False

        # Acquire lock using the lock manager (atomic operation)
        lock = await _memory_lock_manager.acquire(memory_id)

        try:
            # Get memory to check ownership and determine collection
            memory = await self.get_memory(memory_id, track_access=False)
            if not memory:
                return False

            # Check authorization
            if user_id and memory.user_id != user_id:
                logger.warning(
                    f"Unauthorized delete attempt for memory {memory_id} by user {user_id}"
                )
                return False

            # Delete from vector store
            collection = memory.collection_name(
                self.qdrant.collection_facts, self.qdrant.collection_prefs
            )
            durable_operation_id: Optional[str] = None
            if coordinator is not None:
                request_data = {
                    "op": "delete",
                    "memory_id": memory_id,
                    "user_id": memory.user_id,
                    "expected_version": expected_version,
                    "reason": reason,
                }
                request_digest = request_hash(request_data)
                if idempotency_key is not None:
                    existing = coordinator.store.get_operation_by_idempotency(
                        memory.user_id, idempotency_key
                    )
                    if existing is not None:
                        if existing.request_hash != request_digest:
                            raise IdempotencyConflictError(
                                "Idempotency key was reused with a different request payload"
                            )
                        if existing.status == "completed":
                            return True
                        if existing.memory_id != memory_id:
                            raise IdempotencyConflictError(
                                "Idempotency key belongs to a different memory"
                            )
                        durable_operation_id = existing.operation_id
                        if existing.status == "failed":
                            coordinator.store.retry_operation(existing.operation_id)
                coordinator.store.check_version(memory_id, expected_version)
                payload = {
                    "memory": memory.model_dump(mode="json"),
                    "collection": collection,
                    "reason": reason,
                }
                if durable_operation_id is None:
                    record, _ = coordinator.begin(
                        user_id=memory.user_id,
                        memory_id=memory_id,
                        operation="delete",
                        payload=payload,
                        idempotency_key=idempotency_key,
                        operation_id=operation_id,
                        request_digest=request_digest,
                        tombstone_reason=reason,
                        tombstone_metadata={
                            "expected_version": expected_version,
                            "reason": reason,
                        },
                    )
                    durable_operation_id = record.operation_id

            try:
                self.qdrant.delete(collection_name=collection, ids=[memory_id])
                self.retriever.remove_from_corpus([memory_id], collection, user_id=memory.user_id)

                # Delete from Redis cache
                await self.redis.delete_memory(memory_id)

                # Invalidate BM25 corpus for this user across all workers
                await self._mark_bm25_dirty(memory.user_id)
            except Exception as exc:
                if coordinator is not None and durable_operation_id is not None:
                    coordinator.fail(durable_operation_id, str(exc), retryable=True)
                raise

            if coordinator is not None and durable_operation_id is not None:
                coordinator.complete(
                    durable_operation_id,
                    result={"deleted": True, "memory_id": memory_id, "reason": reason},
                    mark_version={
                        "memory_id": memory_id,
                        "user_id": memory.user_id,
                        "deleted": True,
                        "create": False,
                    },
                )

            if self.truth_maintenance is not None:
                try:
                    self.truth_maintenance.forget_memory(memory_id, reason=f"memory_{reason}")
                except Exception as tms_err:  # noqa: BLE001
                    logger.warning("TMS cleanup failed for memory %s: %s", memory_id, tms_err)
            try:
                self.feedback_manager.remove_memory(memory_id)
            except Exception as feedback_err:  # noqa: BLE001
                logger.warning("Feedback cleanup failed for memory %s: %s", memory_id, feedback_err)

            try:
                self.scrub_provenance_references(memory.user_id, memory_id)
            except Exception as provenance_err:  # noqa: BLE001
                logger.warning(
                    "Provenance cleanup failed for memory %s: %s", memory_id, provenance_err
                )

            for callback in list(self._artifact_cleanup_callbacks):
                try:
                    callback(memory_id, memory, memory.user_id)
                except Exception as cleanup_err:  # noqa: BLE001
                    logger.warning(
                        "Registered artifact cleanup failed for memory %s: %s",
                        memory_id,
                        cleanup_err,
                    )

            logger.info(f"Deleted memory {memory_id}")
            return True
        finally:
            # Release lock using the lock manager (handles cleanup automatically)
            await _memory_lock_manager.release(memory_id, lock)

    def scrub_provenance_references(self, owner: Optional[str], memory_id: str) -> int:
        """Remove forgotten memory IDs from remaining memories' lineage metadata."""
        if not owner:
            return 0
        from hippocampai.pipeline.provenance_tracker import ProvenanceTracker

        updated = 0
        for collection in [self.qdrant.collection_facts, self.qdrant.collection_prefs]:
            points = self.qdrant.scroll_all(
                collection_name=collection,
                filters={"user_id": owner},
                page_size=1000,
            )
            for point in points:
                if str(point.get("id")) == str(memory_id):
                    continue
                payload = dict(point.get("payload") or {})
                metadata = dict(payload.get("metadata") or {})
                if ProvenanceTracker.scrub_forgotten_references(metadata, [memory_id]):
                    payload["metadata"] = metadata
                    if self.qdrant.update(
                        collection_name=collection,
                        id=str(point["id"]),
                        payload=payload,
                    ):
                        updated += 1
        return updated

    def purge_snapshots(self, collection: Optional[str] = None) -> dict[str, Any]:
        """Delete Qdrant snapshots for forgetting/retention cleanup (admin use)."""
        targets: list[tuple[str, str]] = []
        if collection in (None, "facts"):
            targets.append(("facts", self.qdrant.collection_facts))
        if collection in (None, "prefs"):
            targets.append(("prefs", self.qdrant.collection_prefs))
        if not targets:
            raise ValueError("collection must be 'facts', 'prefs', or None")
        result: dict[str, Any] = {"deleted": [], "errors": []}
        for label, coll_name in targets:
            try:
                snapshots = self.qdrant.list_snapshots(coll_name)
                for snapshot in snapshots:
                    if self.qdrant.delete_snapshot(coll_name, snapshot):
                        result["deleted"].append(
                            {
                                "collection": label,
                                "collection_name": coll_name,
                                "snapshot": snapshot,
                            }
                        )
            except Exception as exc:  # noqa: BLE001
                result["errors"].append({"collection": label, "error": str(exc)})
        return result

    async def get_memories(
        self,
        user_id: str,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 100,
        memory_type: Optional[str] = None,
        tags: Optional[list[str]] = None,
        importance_min: Optional[float] = None,
        importance_max: Optional[float] = None,
        created_after: Optional[datetime] = None,
        created_before: Optional[datetime] = None,
        updated_after: Optional[datetime] = None,
        updated_before: Optional[datetime] = None,
        search_text: Optional[str] = None,
        offset: int = 0,
    ) -> list[Memory]:
        """
        Get memories for a user with advanced filtering.

        Args:
            user_id: User identifier
            filters: Optional filters (type, tags, etc.)
            limit: Maximum number of memories to return
            memory_type: Filter by memory type
            tags: Filter by tags (memories with ANY of these tags)
            importance_min: Minimum importance score
            importance_max: Maximum importance score
            created_after: Filter memories created after this date
            created_before: Filter memories created before this date
            updated_after: Filter memories updated after this date
            updated_before: Filter memories updated before this date
            search_text: Text search in memory content

        Returns:
            List of memories
        """
        memories = []
        coordinator = getattr(self, "mutation_coordinator", None)
        tombstoned_ids = (
            coordinator.store.get_tombstone_ids(user_id) if coordinator is not None else set()
        )
        inactive_ids = (
            self.truth_maintenance.get_inactive_memory_ids(user_id)
            if self.truth_maintenance is not None
            else set()
        )
        hidden_ids = tombstoned_ids | inactive_ids

        # Build filter
        query_filter = dict(filters or {})
        include_quarantined = bool(query_filter.pop("include_quarantined", False))
        query_filter["user_id"] = user_id
        if memory_type:
            query_filter["type"] = memory_type

        offset = max(0, int(offset))
        fetch_limit = (limit + offset) * 2 + len(hidden_ids)
        # Query both collections
        for collection in [self.qdrant.collection_facts, self.qdrant.collection_prefs]:
            try:
                results = self.qdrant.scroll(
                    collection_name=collection,
                    filters=query_filter,
                    limit=fetch_limit,  # Get more for filtering/pagination
                )
                for result in results:
                    payload = result["payload"]
                    memory = Memory(**payload)
                    if memory.user_id != user_id:
                        continue
                    if memory.id in hidden_ids:
                        continue
                    if not include_quarantined and memory.is_quarantined:
                        continue

                    # Apply advanced filters
                    if tags and not any(tag in memory.tags for tag in tags):
                        continue

                    if importance_min is not None and memory.importance < importance_min:
                        continue

                    if importance_max is not None and memory.importance > importance_max:
                        continue

                    if created_after and memory.created_at < created_after:
                        continue

                    if created_before and memory.created_at > created_before:
                        continue

                    if updated_after and memory.updated_at < updated_after:
                        continue

                    if updated_before and memory.updated_at > updated_before:
                        continue

                    if search_text and search_text.lower() not in memory.text.lower():
                        continue

                    memories.append(memory)

            except Exception as e:
                logger.debug(f"Error querying {collection}: {e}")

        # Sort by created_at descending
        memories.sort(key=lambda m: m.created_at, reverse=True)
        return memories[offset : offset + limit]

    async def batch_create_memories(
        self,
        memories: list[dict[str, Any]],
        check_duplicates: bool = True,
    ) -> list[Memory]:
        """
        Batch create multiple memories with parallel embeddings and bulk upsert (5-10x faster).

        Args:
            memories: List of memory data dictionaries
            check_duplicates: Whether to check for duplicates

        Returns:
            List of created memories
        """
        if not memories:
            return []

        # Phase 1: Create Memory objects
        memory_objects = []
        for mem_data in memories:
            # Build kwargs, only including optional fields if provided
            mem_kwargs = {
                "text": mem_data["text"],
                "user_id": mem_data["user_id"],
                "type": MemoryType(mem_data.get("type", "fact")),
                "tags": mem_data.get("tags", []),
                "metadata": mem_data.get("metadata", {}),
            }

            # Only include optional fields if they are provided
            if "session_id" in mem_data:
                mem_kwargs["session_id"] = mem_data["session_id"]
            if "importance" in mem_data:
                mem_kwargs["importance"] = mem_data["importance"]

            memory = Memory(**mem_kwargs)

            # Handle TTL
            if mem_data.get("ttl_days"):
                memory.expires_at = datetime.now(timezone.utc) + timedelta(
                    days=mem_data["ttl_days"]
                )

            memory_objects.append(memory)

        # Phase 2: Parallel embedding generation (5-10x faster than sequential)
        texts = [m.text for m in memory_objects]
        vectors = self.embedder.encode(texts)  # Batch encoding in parallel

        async with AsyncExitStack() as stack:
            # A fixed order, so that overlapping batches cannot wait for each other
            locks = [
                await stack.enter_async_context(self.qdrant.write_lock(user_id))
                for user_id in sorted({m.user_id for m in memory_objects})
            ]
            return await self._store_batch(memory_objects, vectors, check_duplicates, locks)

    async def _store_batch(
        self,
        memory_objects: list[Memory],
        vectors: np.ndarray,
        check_duplicates: bool,
        locks: list[WriteLock],
    ) -> list[Memory]:
        """Store the memories that are not duplicates. ``locks`` must be held."""
        # Phase 3: Optionally check for duplicates
        if check_duplicates:
            # Note: Bulk duplicate checking can be optimized in future
            filtered_memories: list[Memory] = []
            filtered_vectors: list[np.ndarray] = []
            for memory, vector in zip(memory_objects, vectors):
                action, _ = self.deduplicator.check_duplicate(memory, memory.user_id)
                if action == "store":
                    filtered_memories.append(memory)
                    filtered_vectors.append(vector)
                else:
                    logger.debug(f"Skipping duplicate memory for user {memory.user_id}")
            memory_objects = filtered_memories
            vectors = np.array(filtered_vectors)

        if not memory_objects:
            logger.info("All memories were duplicates, skipping batch create")
            return []

        # Phase 4: Bulk upsert to Qdrant (3-5x faster than individual upserts)
        # Group by collection
        facts_memories = []
        facts_vectors = []
        facts_ids = []
        prefs_memories = []
        prefs_vectors = []
        prefs_ids = []

        for memory, vector in zip(memory_objects, vectors):
            collection = memory.collection_name(
                self.qdrant.collection_facts, self.qdrant.collection_prefs
            )
            if collection == self.qdrant.collection_facts:
                facts_memories.append(memory)
                facts_vectors.append(vector)
                facts_ids.append(memory.id)
            else:
                prefs_memories.append(memory)
                prefs_vectors.append(vector)
                prefs_ids.append(memory.id)

        for lock in locks:
            lock.ensure_held()

        # Bulk upsert facts
        if facts_memories:
            self.qdrant.bulk_upsert(
                collection_name=self.qdrant.collection_facts,
                ids=facts_ids,
                vectors=facts_vectors,
                payloads=[m.model_dump(mode="json") for m in facts_memories],
            )

        # Bulk upsert preferences
        if prefs_memories:
            self.qdrant.bulk_upsert(
                collection_name=self.qdrant.collection_prefs,
                ids=prefs_ids,
                vectors=prefs_vectors,
                payloads=[m.model_dump(mode="json") for m in prefs_memories],
            )

        # Phase 5: Bulk cache to Redis
        await self.redis.batch_set_memories(
            [(m.id, m.model_dump(mode="json")) for m in memory_objects]
        )
        for user_id in {m.user_id for m in memory_objects}:
            await self._mark_bm25_dirty(user_id)

        logger.info(
            f"Batch created {len(memory_objects)} memories ({len(facts_memories)} facts, {len(prefs_memories)} prefs) using parallel embeddings + bulk upsert"
        )
        return memory_objects

    async def batch_update_memories(self, updates: list[dict[str, Any]]) -> list[Optional[Memory]]:
        """
        Batch update multiple memories.

        Args:
            updates: List of update data (must include memory_id)

        Returns:
            List of updated memories
        """
        updated_memories = []

        for update_data in updates:
            memory_id = update_data.pop("memory_id")
            memory = await self.update_memory(memory_id=memory_id, **update_data)
            updated_memories.append(memory)

        logger.info(f"Batch updated {len(updated_memories)} memories")
        return updated_memories

    async def batch_delete_memories(
        self, memory_ids: list[str], user_id: Optional[str] = None
    ) -> dict[str, bool]:
        """
        Batch delete multiple memories.

        Args:
            memory_ids: List of memory IDs to delete
            user_id: Optional user ID for authorization

        Returns:
            Dictionary mapping memory_id to deletion success
        """
        results = {}

        for memory_id in memory_ids:
            success = await self.delete_memory(memory_id, user_id)
            results[memory_id] = success

        logger.info(f"Batch deleted {sum(results.values())}/{len(memory_ids)} memories")
        return results

    async def recall_memories(
        self,
        query: str,
        user_id: str,
        session_id: Optional[str] = None,
        k: int = 5,
        filters: Optional[dict[str, Any]] = None,
        custom_weights: Optional[dict[str, float]] = None,
    ) -> list[RetrievalResult]:
        """
        Recall memories using hybrid search with customizable weights.
        Results are cached for 60 seconds to improve performance on repeated queries.

        Args:
            query: Search query
            user_id: User identifier
            session_id: Optional session identifier
            k: Number of results to return
            filters: Optional filters
            custom_weights: Optional custom scoring weights

        Returns:
            List of retrieval results
        """
        # Cache entries are scoped to a user write version; mutations supersede
        # existing query cache entries without scanning Redis keys.
        recall_started_at = time.perf_counter()
        coordinator = getattr(self, "mutation_coordinator", None)
        tombstoned_ids = (
            coordinator.store.get_tombstone_ids(user_id) if coordinator is not None else set()
        )
        truth_maintenance = getattr(self, "truth_maintenance", None)
        inactive_ids = (
            truth_maintenance.get_inactive_memory_ids(user_id)
            if truth_maintenance is not None
            else set()
        )
        hidden_ids = tombstoned_ids | inactive_ids
        bm25_version_key = f"hippocampai:bm25_write_version:{user_id}"
        last_write_raw = await self.redis.store.get(bm25_version_key)
        last_write_version = float(last_write_raw) if last_write_raw is not None else 0.0
        cache_key = self._generate_query_cache_key(
            query, user_id, session_id, k, filters, custom_weights, str(last_write_version)
        )

        cached_results = await self.redis.store.get(cache_key)
        if cached_results is not None:
            results = [RetrievalResult(**result) for result in cached_results]
            if all(
                result.memory.user_id == user_id
                and result.memory.id not in hidden_ids
                and not result.memory.is_expired()
                and not result.memory.is_archived
                and (session_id is None or result.memory.session_id == session_id)
                for result in results
            ):
                try:
                    from hippocampai.monitoring.prometheus_metrics import (
                        cache_hits_total,
                        search_duration_seconds,
                        search_requests_total,
                    )

                    cache_hits_total.labels(cache_type="query").inc()
                    search_requests_total.labels(search_type="cache", status="success").inc()
                    search_duration_seconds.labels(search_type="cache").observe(
                        time.perf_counter() - recall_started_at
                    )
                except Exception as metrics_err:  # noqa: BLE001
                    logger.warning(f"Failed to track cache search metrics: {metrics_err}")
                return results

        try:
            from hippocampai.monitoring.prometheus_metrics import cache_misses_total

            cache_misses_total.labels(cache_type="query").inc()
        except Exception as metrics_err:  # noqa: BLE001
            logger.debug(f"Failed to track cache miss metrics: {metrics_err}")

        if self.retriever.needs_bm25_rebuild(user_id, last_write_version):
            await asyncio.to_thread(self.retriever.rebuild_bm25, user_id, last_write_version)
            logger.debug(
                f"BM25 rebuilt for user {user_id} (write_version={last_write_version:.0f})"
            )

        candidate_k = k
        if hidden_ids:
            candidate_k = min(k + len(hidden_ids), max(k, self.retriever.top_k_qdrant))
        results = await asyncio.to_thread(
            self.retriever.retrieve,
            query=query,
            user_id=user_id,
            session_id=session_id,
            k=candidate_k,
            filters=filters,
            weight_overrides=custom_weights,
        )
        if hidden_ids:
            from hippocampai.pipeline.truth_maintenance import BeliefState

            filtered_results = []
            for result in results:
                if result.memory.id in hidden_ids:
                    continue
                if self.truth_maintenance is not None:
                    belief = self.truth_maintenance.get_belief_by_memory(str(result.memory.id))
                    if belief is not None and belief.state != BeliefState.ACTIVE:
                        continue
                filtered_results.append(result)
            results = filtered_results[:k]

        # Cache the results
        serialized_results = [result.model_dump(mode="json") for result in results]
        await self.redis.store.set(cache_key, serialized_results, ttl_seconds=self.query_cache_ttl)

        # Track Prometheus metrics
        try:
            from hippocampai.monitoring.prometheus_metrics import (
                search_duration_seconds,
                search_requests_total,
                search_results_count,
            )

            search_requests_total.labels(search_type="hybrid", status="success").inc()
            search_results_count.observe(len(results))
            search_duration_seconds.labels(search_type="hybrid").observe(
                time.perf_counter() - recall_started_at
            )
        except Exception as metrics_err:
            logger.warning(f"Failed to track Prometheus search metrics: {metrics_err}")

        return cast(list[Any], results)

    async def deduplicate_user_memories(
        self, user_id: str, dry_run: bool = False
    ) -> dict[str, Any]:
        """
        Deduplicate memories for a user.

        Args:
            user_id: User identifier
            dry_run: If True, only report duplicates without deleting

        Returns:
            Dictionary with deduplication results
        """
        # Get all memories for user
        memories = await self.get_memories(user_id, limit=10000)

        duplicates_found = []
        memories_removed = 0

        for memory in memories:
            action, duplicate_ids = self.deduplicator.check_duplicate(memory, user_id)

            if action in ["skip", "update"] and duplicate_ids:
                duplicates_found.append(
                    {"memory_id": memory.id, "action": action, "duplicates": duplicate_ids}
                )

                if not dry_run and action == "skip":
                    # Delete the duplicate
                    await self.delete_memory(memory.id)
                    memories_removed += 1

        result = {
            "user_id": user_id,
            "total_memories": len(memories),
            "duplicates_found": len(duplicates_found),
            "memories_removed": memories_removed if not dry_run else 0,
            "dry_run": dry_run,
            "details": duplicates_found[:100],  # Limit details
        }

        logger.info(f"Deduplication for user {user_id}: {result}")
        return result

    async def consolidate_memories(
        self,
        user_id: str,
        similarity_threshold: float = 0.85,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """
        Consolidate similar memories for a user.

        Args:
            user_id: User identifier
            similarity_threshold: Threshold for considering memories similar
            dry_run: If True, only report consolidations without executing

        Returns:
            Dictionary with consolidation results
        """
        # Get all memories for user
        memories = await self.get_memories(user_id, limit=10000)

        consolidation_groups: list[list[Memory]] = []
        consolidated_count = 0
        deleted_originals = 0
        skipped: list[dict[str, Any]] = []
        preview_groups: list[dict[str, Any]] = []

        # Group similar memories using embeddings (encoded once per memory)
        vectors: dict[str, np.ndarray] = {}

        def _vector(memory: Memory) -> np.ndarray:
            if memory.id not in vectors:
                vectors[memory.id] = np.asarray(
                    self.embedder.encode_single(memory.text), dtype=float
                )
            return vectors[memory.id]

        processed: set[str] = set()
        for i, memory in enumerate(memories):
            if memory.id in processed:
                continue

            similar_group = [memory]
            for other_memory in memories[i + 1 :]:
                if other_memory.id in processed:
                    continue

                if memory.type != other_memory.type:
                    continue
                vec1 = _vector(memory)
                vec2 = _vector(other_memory)
                denom = float(np.linalg.norm(vec1) * np.linalg.norm(vec2))
                similarity = float(np.dot(vec1, vec2) / denom) if denom > 0 else 0.0

                if similarity >= similarity_threshold:
                    similar_group.append(other_memory)

            if len(similar_group) >= 2:
                for member in similar_group:
                    processed.add(member.id)
                consolidation_groups.append(similar_group)
                group_ids = [member.id for member in similar_group]
                if any(is_protected_memory(member) for member in similar_group):
                    skipped.append({"memory_ids": group_ids, "reason": "protected_memory"})
                    continue

                # Preview with deterministic evidence-preserving merge (never calls LLM).
                preview = MemoryConsolidator(llm=None).consolidate(similar_group)
                if preview is None:
                    skipped.append({"memory_ids": group_ids, "reason": "consolidation_failed"})
                    continue
                preview_groups.append(
                    {
                        "memory_ids": group_ids,
                        "merged_preview": preview.text,
                        "merged_type": preview.type.value,
                        "importance": preview.importance,
                        "tags": preview.tags,
                        "tokens_before": sum(
                            member.token_count or Memory.estimate_tokens(member.text)
                            for member in similar_group
                        ),
                        "tokens_after": Memory.estimate_tokens(preview.text),
                        "provenance": preview.metadata,
                    }
                )

                if not dry_run:
                    consolidated = self.consolidator.consolidate(similar_group)
                    if consolidated is None:
                        skipped.append({"memory_ids": group_ids, "reason": "consolidation_failed"})
                        continue
                    try:
                        stored = await self.create_memory(
                            text=consolidated.text,
                            user_id=user_id,
                            memory_type=consolidated.type.value,
                            importance=consolidated.importance,
                            tags=consolidated.tags,
                            metadata=consolidated.metadata,
                            check_duplicate=False,
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Consolidation store failed for user %s: %s", user_id, exc)
                        skipped.append({"memory_ids": group_ids, "reason": "store_failed"})
                        continue

                    # Delete originals only after merged record persists.
                    group_deleted = 0
                    for mem in similar_group:
                        if mem.id == stored.id:
                            continue
                        try:
                            if await self.delete_memory(mem.id):
                                group_deleted += 1
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "Failed to delete consolidated source %s: %s", mem.id, exc
                            )
                    deleted_originals += group_deleted
                    expected_delete = sum(1 for mem in similar_group if mem.id != stored.id)
                    if group_deleted == expected_delete:
                        consolidated_count += 1
                    else:
                        logger.warning(
                            "Partially cleaned consolidated sources for user %s: %d/%d",
                            user_id,
                            group_deleted,
                            expected_delete,
                        )
                processed.add(memory.id)

        result = {
            "user_id": user_id,
            "total_memories": len(memories),
            "groups_found": len(consolidation_groups),
            "proposed_consolidations": len(preview_groups),
            "memories_consolidated": consolidated_count if not dry_run else 0,
            "deleted_originals": deleted_originals,
            "dry_run": dry_run,
            "groups": preview_groups,
            "skipped": skipped,
        }

        logger.info(f"Consolidation for user {user_id}: {result}")
        return result

    async def extract_from_conversation(
        self,
        conversation: str,
        user_id: str,
        session_id: Optional[str] = None,
    ) -> list[Memory]:
        """
        Extract memories from a conversation log.

        Args:
            conversation: Conversation text
            user_id: User identifier
            session_id: Optional session identifier

        Returns:
            List of extracted memories
        """
        if not self.llm:
            raise ValueError("LLM required for conversation extraction")

        # Extract memories using LLM
        prompt = f"""Extract important memories from this conversation.
Return a JSON array of memories with fields: text, type (preference/fact/goal/habit/event/context), importance (0-10), tags.

Conversation:
{conversation[:2000]}

JSON:"""

        try:
            import json

            response = self.llm.generate(prompt, max_tokens=1000, temperature=0.3)
            memories_data = json.loads(response)

            extracted_memories = []
            for mem_data in memories_data:
                memory = await self.create_memory(
                    text=mem_data["text"],
                    user_id=user_id,
                    session_id=session_id,
                    memory_type=mem_data.get("type", "fact"),
                    importance=mem_data.get("importance", 5.0),
                    tags=mem_data.get("tags", []),
                    metadata={"extracted_from": "conversation"},
                )
                extracted_memories.append(memory)

            logger.info(f"Extracted {len(extracted_memories)} memories from conversation")
            return extracted_memories

        except Exception as e:
            logger.error(f"Failed to extract memories from conversation: {e}")
            return []

    async def expire_memories(self, user_id: Optional[str] = None) -> int:
        """
        Expire memories based on TTL.

        Args:
            user_id: Optional user ID to limit expiration

        Returns:
            Number of expired memories
        """
        if user_id:
            memories = await self.get_memories(user_id, limit=10000)
        else:
            # Get all memories (expensive operation)
            all_memories = []
            for collection in [self.qdrant.collection_facts, self.qdrant.collection_prefs]:
                results = self.qdrant.scroll(collection_name=collection, limit=100000)
                all_memories.extend([Memory(**r["payload"]) for r in results])
            memories = all_memories

        expired_count = 0
        now = datetime.now(timezone.utc)

        for memory in memories:
            if memory.expires_at and now > memory.expires_at:
                await self.delete_memory(memory.id, reason="expired")
                expired_count += 1

        logger.info(f"Expired {expired_count} memories")
        return expired_count

    async def reconcile_pending_mutations(self, limit: int = 100) -> dict[str, Any]:
        """Replay durable pending mutations into Qdrant/cache idempotently.

        This is intentionally eventual consistency: metadata/tombstone writes
        and Qdrant writes are not one atomic transaction. Pending operations are
        replayed until completion; create/update replays are compensated if the
        memory has since been tombstoned so deleted memories cannot resurrect.
        """
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is None:
            return {
                "enabled": False,
                "checked": 0,
                "completed": 0,
                "compensated": 0,
                "failed": 0,
                "errors": [],
            }
        result: dict[str, Any] = {
            "enabled": True,
            "checked": 0,
            "completed": 0,
            "compensated": 0,
            "failed": 0,
            "errors": [],
        }
        # Import request data classes locally to avoid circular imports.
        for record in coordinator.store.list_pending_operations(limit=limit):
            result["checked"] += 1
            if record.operation in {"create", "update"} and coordinator.is_tombstoned(
                record.memory_id
            ):
                coordinator.store.compensate_operation(
                    record.operation_id, "tombstoned_before_replay"
                )
                result["compensated"] += 1
                continue
            try:
                payload = record.payload
                if record.operation in {"create", "update"}:
                    memory_data = payload.get("memory")
                    if not isinstance(memory_data, dict):
                        raise ValueError("Pending mutation payload missing memory snapshot")
                    memory = Memory(**memory_data)
                    collection = payload.get("collection") or memory.collection_name(
                        self.qdrant.collection_facts, self.qdrant.collection_prefs
                    )
                    vector = self.embedder.encode_single(memory.text)
                    self.qdrant.upsert(
                        collection_name=collection,
                        id=memory.id,
                        vector=vector,
                        payload=memory.model_dump(mode="json"),
                    )
                    await self.redis.set_memory(memory.id, memory.model_dump(mode="json"))
                    await self._mark_bm25_dirty(memory.user_id)
                    is_new = (
                        record.operation == "create"
                        and coordinator.store.get_current_version(memory.id) == 0
                    )
                    coordinator.complete(
                        record.operation_id,
                        result=memory.model_dump(mode="json"),
                        mark_version={
                            "memory_id": memory.id,
                            "user_id": memory.user_id,
                            "deleted": False,
                            "create": is_new,
                        },
                    )
                elif record.operation == "delete":
                    memory_data = payload.get("memory")
                    collection = payload.get("collection")
                    if not collection:
                        if not isinstance(memory_data, dict):
                            raise ValueError("Delete payload missing collection")
                        collection = Memory(**memory_data).collection_name(
                            self.qdrant.collection_facts, self.qdrant.collection_prefs
                        )
                    self.qdrant.delete(collection_name=collection, ids=[record.memory_id])
                    self.retriever.remove_from_corpus(
                        [record.memory_id], collection, user_id=record.user_id
                    )
                    await self.redis.delete_memory(record.memory_id)
                    await self._mark_bm25_dirty(record.user_id)
                    coordinator.complete(
                        record.operation_id,
                        result={"deleted": True, "memory_id": record.memory_id},
                        mark_version={
                            "memory_id": record.memory_id,
                            "user_id": record.user_id,
                            "deleted": True,
                            "create": False,
                        },
                    )
                else:
                    raise ValueError(f"Unsupported pending operation: {record.operation}")
                result["completed"] += 1
            except Exception as exc:  # noqa: BLE001
                coordinator.fail(record.operation_id, str(exc), retryable=True)
                result["failed"] += 1
                result["errors"].append(
                    {
                        "operation_id": record.operation_id,
                        "memory_id": record.memory_id,
                        "operation": record.operation,
                        "error": type(exc).__name__,
                    }
                )
        return result

    def reconcile_orphan_memories(
        self, user_id: Optional[str] = None, limit: int = 10000
    ) -> dict[str, Any]:
        """Detect and purge Qdrant records hidden by durable tombstones."""
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is None:
            return {
                "enabled": False,
                "orphans_found": 0,
                "orphans_deleted": 0,
                "collections": [],
            }
        result = coordinator.purge_orphans(self.qdrant, user_id=user_id, limit=limit)
        return {"enabled": True, **result}

    def consistency_status(self) -> dict[str, Any]:
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is None:
            return {"enabled": False}
        return {"enabled": True, **coordinator.status()}

    def prune_consistency_history(
        self,
        *,
        operations_older_than_days: Optional[int] = None,
        tombstones_older_than_days: Optional[int] = None,
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        """Prune terminal mutation records and optionally expired tombstones."""
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is None:
            return {"enabled": False, "pruned_operations": 0, "pruned_tombstones": 0}
        store = coordinator.store
        op_days = operations_older_than_days
        if op_days is None:
            config = getattr(self, "config", None)
            op_days = int(getattr(config, "mutation_retention_days", 30))
        tomb_days = tombstones_older_than_days
        if tomb_days is None:
            config = getattr(self, "config", None)
            tomb_days = int(getattr(config, "tombstone_retention_days", 0))
        pruned_ops = store.prune_terminal_operations(op_days, now=now) if op_days > 0 else 0
        pruned_tombstones = store.prune_tombstones(tomb_days, now=now) if tomb_days > 0 else 0
        return {
            "enabled": True,
            "pruned_operations": pruned_ops,
            "pruned_tombstones": pruned_tombstones,
            "operations_older_than_days": op_days,
            "tombstones_older_than_days": tomb_days,
        }

    def list_consistency_operations(
        self,
        *,
        status: Optional[str] = None,
        user_id: Optional[str] = None,
        memory_id: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is None:
            return []
        return coordinator.list_operations(
            status=status,
            user_id=user_id,
            memory_id=memory_id,
            limit=limit,
            offset=offset,
        )

    def list_tombstones(
        self,
        user_id: Optional[str] = None,
        limit: int = 1000,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is None:
            return []
        return coordinator.list_tombstones(user_id=user_id, limit=limit, offset=offset)

    # ------------------------------------------------------------------
    # Durable lifecycle APIs (feedback, TMS, retention)
    # ------------------------------------------------------------------

    def record_feedback(
        self,
        memory_id: str,
        user_id: str,
        feedback_type: Any,
        query: str = "",
    ) -> Any:
        from hippocampai.feedback.feedback_manager import FeedbackType

        parsed = (
            feedback_type
            if isinstance(feedback_type, FeedbackType)
            else FeedbackType(feedback_type)
        )
        return self.feedback_manager.record_feedback(
            memory_id=memory_id,
            user_id=user_id,
            feedback_type=parsed,
            query=query,
        )

    def get_memory_feedback(self, memory_id: str, user_id: Optional[str] = None) -> Optional[dict]:
        return self.feedback_manager.get_aggregated_score(memory_id, user_id=user_id)

    def get_feedback_stats(self, user_id: str) -> dict[str, int]:
        return self.feedback_manager.get_user_feedback_stats(user_id)

    def _require_tms(self) -> Any:
        if self.truth_maintenance is None:
            raise RuntimeError("Truth maintenance system not enabled")
        return self.truth_maintenance

    def evaluate_belief(
        self,
        memory_id: str,
        text: str,
        user_id: str,
        confidence: float = 1.0,
        justification_type: str = "direct_observation",
        source_memory_ids: Optional[list[str]] = None,
    ) -> Any:
        return self._require_tms().evaluate_belief(
            memory_id=memory_id,
            text=text,
            user_id=user_id,
            confidence=confidence,
            justification_type=justification_type,
            source_memory_ids=source_memory_ids,
        )

    def get_belief_state(self, memory_id: str) -> Optional[Any]:
        return self._require_tms().get_belief_by_memory(memory_id=memory_id)

    def get_belief(self, belief_id: str) -> Optional[Any]:
        return self._require_tms().get_belief(belief_id=belief_id)

    def revise_belief(
        self,
        belief_id: str,
        new_state: str,
        reason: str = "",
        triggered_by: Optional[str] = None,
    ) -> Any:
        return self._require_tms().revise_belief(
            belief_id=belief_id,
            new_state=new_state,
            reason=reason,
            triggered_by=triggered_by,
        )

    def get_contradictions(self, user_id: str, include_resolved: bool = False) -> list[Any]:
        return self._require_tms().get_contradictions(
            user_id=user_id, include_resolved=include_resolved
        )

    def get_belief_history(self, belief_id: str) -> list[Any]:
        return self._require_tms().get_belief_history(belief_id=belief_id)

    def get_contradiction(self, link_id: str) -> Optional[Any]:
        return self._require_tms().get_contradiction(link_id=link_id)

    def resolve_contradiction(
        self, link_id: str, winning_belief_id: str, strategy: str = "manual"
    ) -> Any:
        return self._require_tms().resolve_contradiction(
            link_id=link_id, winning_belief_id=winning_belief_id, strategy=strategy
        )

    def create_retention_policy(
        self,
        name: str,
        retention_days: int,
        user_id: Optional[str] = None,
        memory_type: Optional[str] = None,
        min_importance: Optional[float] = None,
        min_access_count: Optional[int] = None,
        tags_to_preserve: Optional[list[str]] = None,
        min_confidence: Optional[float] = None,
        min_utility_score: Optional[float] = None,
        min_novelty_score: Optional[float] = None,
        enabled: bool = True,
    ) -> Any:
        return self.retention_manager.create_policy(
            name=name,
            retention_days=retention_days,
            user_id=user_id,
            memory_type=memory_type,
            min_importance=min_importance,
            min_access_count=min_access_count,
            tags_to_preserve=tags_to_preserve,
            min_confidence=min_confidence,
            min_utility_score=min_utility_score,
            min_novelty_score=min_novelty_score,
            enabled=enabled,
        )

    def list_retention_policies(
        self, user_id: Optional[str] = None, enabled_only: bool = True
    ) -> list[Any]:
        return self.retention_manager.get_policies(user_id=user_id, enabled_only=enabled_only)

    def get_retention_policy(self, policy_id: str) -> Optional[Any]:
        return self.retention_manager.get_policy(policy_id)

    def update_retention_policy(self, policy_id: str, **updates: Any) -> Optional[Any]:
        return self.retention_manager.update_policy(policy_id, **updates)

    def delete_retention_policy(self, policy_id: str) -> bool:
        return self.retention_manager.delete_policy(policy_id)

    async def apply_retention_policies(
        self, user_id: Optional[str] = None, dry_run: bool = False
    ) -> dict[str, Any]:
        return await self.retention_manager.apply_policies_async(user_id=user_id, dry_run=dry_run)

    async def quarantine_memory(
        self,
        memory_id: str,
        *,
        user_id: Optional[str] = None,
        reason: str = "policy_violation",
    ) -> Optional[Memory]:
        """Hide a memory from retrieval/listings without deleting it."""
        memory = await self.get_memory(memory_id, track_access=False)
        if memory is None or (user_id and memory.user_id != user_id):
            return None
        trust = (
            dict(memory.metadata.get("trust") or {})
            if isinstance(memory.metadata.get("trust"), dict)
            else {}
        )
        now = datetime.now(timezone.utc).isoformat()
        trust.update({"quarantined": True, "reason": reason, "quarantined_at": now})
        return await self.update_memory(
            memory_id,
            metadata={
                "quarantined": True,
                "quarantine_reason": reason,
                "quarantined_at": now,
                "trust": trust,
            },
        )

    async def release_memory(
        self,
        memory_id: str,
        *,
        user_id: Optional[str] = None,
        reason: str = "manual_release",
    ) -> Optional[Memory]:
        """Release a quarantined memory back into normal retrieval/listings."""
        memory = await self.get_memory(memory_id, track_access=False)
        if memory is None or (user_id and memory.user_id != user_id):
            return None
        trust = (
            dict(memory.metadata.get("trust") or {})
            if isinstance(memory.metadata.get("trust"), dict)
            else {}
        )
        now = datetime.now(timezone.utc).isoformat()
        trust.update(
            {
                "quarantined": False,
                "reason": reason,
                "released_at": now,
            }
        )
        return await self.update_memory(
            memory_id,
            metadata={
                "quarantined": False,
                "quarantine_reason": None,
                "released_at": now,
                "trust": trust,
            },
        )

    def get_retention_statistics(self) -> dict[str, Any]:
        return self.retention_manager.get_statistics()

    async def detect_memory_conflicts(
        self,
        user_id: str,
        memory_type: Optional[str] = None,
        check_llm: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Detect conflicts in existing memories for a user.

        Args:
            user_id: User identifier
            memory_type: Optional memory type filter
            check_llm: Whether to use LLM for deep contradiction analysis

        Returns:
            List of detected conflicts with details
        """
        # Get user memories
        memories = await self.get_memories(user_id=user_id, memory_type=memory_type, limit=1000)

        if len(memories) < 2:
            logger.info(f"No conflicts possible with {len(memories)} memories")
            return []

        # Detect conflicts
        conflicts = self.conflict_resolver.batch_detect_conflicts(memories, check_llm=check_llm)

        # Format results
        conflict_details = []
        for conflict in conflicts:
            conflict_details.append(
                {
                    "conflict_id": conflict.id,
                    "memory_1": {
                        "id": conflict.memory_1.id,
                        "text": conflict.memory_1.text,
                        "created_at": conflict.memory_1.created_at.isoformat(),
                        "confidence": conflict.memory_1.confidence,
                        "importance": conflict.memory_1.importance,
                    },
                    "memory_2": {
                        "id": conflict.memory_2.id,
                        "text": conflict.memory_2.text,
                        "created_at": conflict.memory_2.created_at.isoformat(),
                        "confidence": conflict.memory_2.confidence,
                        "importance": conflict.memory_2.importance,
                    },
                    "conflict_type": conflict.conflict_type,
                    "confidence_score": conflict.confidence_score,
                    "similarity_score": conflict.similarity_score,
                    "detected_at": conflict.detected_at.isoformat(),
                }
            )

        logger.info(f"Detected {len(conflicts)} conflicts for user {user_id}")
        return conflict_details

    async def resolve_memory_conflicts(
        self,
        user_id: str,
        strategy: Optional[ConflictResolutionStrategy] = None,
        memory_type: Optional[str] = None,
        dry_run: bool = False,
        check_llm: bool = True,
    ) -> dict[str, Any]:
        """
        Detect and resolve conflicts in existing memories.

        Args:
            user_id: User identifier
            strategy: Resolution strategy (uses default if not specified)
            memory_type: Optional memory type filter
            dry_run: If True, only report conflicts without resolving
            check_llm: Whether to use LLM for deep contradiction analysis

        Returns:
            Dictionary with resolution results
        """
        # Get user memories
        memories = await self.get_memories(user_id=user_id, memory_type=memory_type, limit=1000)

        if len(memories) < 2:
            return {
                "user_id": user_id,
                "total_memories": len(memories),
                "conflicts_found": 0,
                "conflicts_resolved": 0,
                "dry_run": dry_run,
            }

        # Detect conflicts
        conflicts = self.conflict_resolver.batch_detect_conflicts(memories, check_llm=check_llm)

        if not conflicts:
            return {
                "user_id": user_id,
                "total_memories": len(memories),
                "conflicts_found": 0,
                "conflicts_resolved": 0,
                "dry_run": dry_run,
            }

        logger.info(f"Found {len(conflicts)} conflicts for user {user_id}")

        resolved_count = 0
        memories_deleted = 0
        memories_updated = 0
        memories_flagged = 0
        resolution_details = []

        if not dry_run:
            for conflict in conflicts:
                resolution = self.conflict_resolver.resolve_conflict(
                    conflict, strategy=strategy or self.conflict_resolution_strategy
                )

                # Apply resolution
                if resolution.action == "keep_first":
                    # Delete second memory
                    await self.delete_memory(conflict.memory_2.id)
                    memories_deleted += 1
                    resolved_count += 1

                elif resolution.action == "keep_second":
                    # Delete first memory
                    await self.delete_memory(conflict.memory_1.id)
                    memories_deleted += 1
                    resolved_count += 1

                elif resolution.action == "merge":
                    # Create merged memory and delete originals
                    if resolution.updated_memory:
                        await self.create_memory(
                            text=resolution.updated_memory.text,
                            user_id=user_id,
                            memory_type=resolution.updated_memory.type.value,
                            importance=resolution.updated_memory.importance,
                            tags=resolution.updated_memory.tags,
                            metadata=resolution.updated_memory.metadata,
                            check_duplicate=False,
                            check_conflicts=False,
                        )
                        memories_updated += 1

                    # Delete original memories
                    for mem_id in resolution.deleted_memory_ids:
                        await self.delete_memory(mem_id)
                        memories_deleted += 1

                    resolved_count += 1

                elif resolution.action in ["flag", "keep_both"]:
                    # Update both memories with conflict flags
                    await self.update_memory(
                        memory_id=conflict.memory_1.id,
                        metadata=conflict.memory_1.metadata,
                    )
                    await self.update_memory(
                        memory_id=conflict.memory_2.id,
                        metadata=conflict.memory_2.metadata,
                    )
                    memories_flagged += 2
                    resolved_count += 1

                resolution_details.append(
                    {
                        "conflict_id": conflict.id,
                        "action": resolution.action,
                        "notes": resolution.notes,
                    }
                )

        result = {
            "user_id": user_id,
            "total_memories": len(memories),
            "conflicts_found": len(conflicts),
            "conflicts_resolved": resolved_count if not dry_run else 0,
            "memories_deleted": memories_deleted if not dry_run else 0,
            "memories_updated": memories_updated if not dry_run else 0,
            "memories_flagged": memories_flagged if not dry_run else 0,
            "dry_run": dry_run,
            "resolution_strategy": (strategy or self.conflict_resolution_strategy).value,
            "details": resolution_details[:50],  # Limit details
        }

        logger.info(f"Conflict resolution for user {user_id}: {result}")
        return result

    async def _update_memory_access(self, memory: Memory) -> None:
        """
        Update memory access patterns and lifecycle tier.

        Args:
            memory: Memory object with updated access_count
        """
        try:
            # Calculate temperature
            temperature = self.lifecycle_manager.calculate_temperature(
                memory_id=memory.id,
                created_at=memory.created_at,
                access_count=memory.access_count,
                last_access=datetime.now(timezone.utc),
                importance=memory.importance,
            )

            # Get current tier from metadata
            current_tier_str = memory.metadata.get("lifecycle", {}).get("tier")
            current_tier = MemoryTier(current_tier_str) if current_tier_str else MemoryTier.WARM

            # Update metadata with lifecycle info
            memory_data = memory.model_dump()
            memory_data = self.lifecycle_manager.update_access_metadata(memory_data, temperature)

            # Check if tier migration is needed
            if self.lifecycle_manager.should_migrate(current_tier, temperature.tier):
                logger.info(
                    f"Memory {memory.id} tier change: {current_tier.value} -> {temperature.tier.value} "
                    f"(temp: {temperature.temperature_score:.1f})"
                )

            # Update in vector store
            collection = memory.collection_name(
                self.qdrant.collection_facts, self.qdrant.collection_prefs
            )
            self.qdrant.update(
                collection_name=collection,
                id=memory.id,
                payload=memory_data,
            )

            # Update cache
            await self.redis.set_memory(memory.id, memory_data)

            logger.debug(
                f"Updated memory {memory.id} access: count={memory.access_count}, "
                f"tier={temperature.tier.value}, temp={temperature.temperature_score:.1f}"
            )

        except Exception as e:
            logger.error(f"Failed to update memory access for {memory.id}: {e}")

    async def get_memory_temperature(
        self, memory_id: str, *, user_id: str
    ) -> Optional[dict[str, Any]]:
        """
        Get temperature metrics for a memory.

        Args:
            memory_id: Memory identifier
            user_id: Required tenant/owner identity; foreign memories look missing

        Returns:
            Temperature metrics dictionary or None if memory not found/owned
        """
        memory = await self.get_memory(memory_id, track_access=False)
        if not memory or memory.user_id != user_id:
            return None

        temperature = self.lifecycle_manager.calculate_temperature(
            memory_id=memory.id,
            created_at=memory.created_at,
            access_count=memory.access_count,
            last_access=memory.metadata.get("lifecycle", {}).get("last_tier_update"),
            importance=memory.importance,
        )

        return cast(Optional[dict[str, Any]], temperature.model_dump())

    async def migrate_memory_tier(
        self, memory_id: str, target_tier: MemoryTier, *, user_id: str
    ) -> bool:
        """
        Manually migrate a memory to a specific tier.

        Args:
            memory_id: Memory identifier
            target_tier: Target storage tier
            user_id: Required tenant/owner identity; foreign memories fail

        Returns:
            True if migration successful
        """
        memory = await self.get_memory(memory_id, track_access=False)
        if not memory or memory.user_id != user_id:
            logger.warning(f"Memory {memory_id} not found/owned for tier migration")
            return False

        # Calculate current temperature
        temperature = self.lifecycle_manager.calculate_temperature(
            memory_id=memory.id,
            created_at=memory.created_at,
            access_count=memory.access_count,
            last_access=memory.metadata.get("lifecycle", {}).get("last_tier_update"),
            importance=memory.importance,
        )

        # Override recommended tier with target tier
        temperature.tier = target_tier

        # Update metadata
        memory_data = memory.model_dump()
        memory_data = self.lifecycle_manager.update_access_metadata(memory_data, temperature)

        # Handle compression for archived/hibernated tiers
        if target_tier in {MemoryTier.ARCHIVED, MemoryTier.HIBERNATED}:
            if self.lifecycle_manager.config.compress_archived or (
                target_tier == MemoryTier.HIBERNATED
                and self.lifecycle_manager.config.compress_hibernated
            ):
                # Store compression flag in metadata
                memory_data["metadata"]["compressed"] = True
                logger.info(f"Memory {memory_id} will be compressed in tier {target_tier.value}")

        # Update in vector store
        collection = memory.collection_name(
            self.qdrant.collection_facts, self.qdrant.collection_prefs
        )
        self.qdrant.update(collection_name=collection, id=memory.id, payload=memory_data)

        # Update cache
        await self.redis.set_memory(memory.id, memory_data)

        logger.info(f"Migrated memory {memory_id} to tier {target_tier.value}")
        return True

    async def get_tier_statistics(self, user_id: str) -> dict[str, Any]:
        """
        Get statistics about memory tiers for a user.

        Args:
            user_id: User identifier

        Returns:
            Dictionary with tier statistics
        """
        # Get all user memories
        memories = await self.get_memories(user_id=user_id, limit=10000)

        tier_counts = {tier.value: 0 for tier in MemoryTier}
        tier_temperatures: dict[str, list[float]] = {tier.value: [] for tier in MemoryTier}
        total_size = 0
        total_accesses = 0

        for mem in memories:
            # Calculate temperature
            temperature = self.lifecycle_manager.calculate_temperature(
                memory_id=mem.id,
                created_at=mem.created_at,
                access_count=mem.access_count,
                last_access=mem.metadata.get("lifecycle", {}).get("last_tier_update"),
                importance=mem.importance,
            )

            tier = temperature.tier.value
            tier_counts[tier] += 1
            tier_temperatures[tier].append(temperature.temperature_score)
            total_size += mem.text_length
            total_accesses += mem.access_count

        # Calculate average temperatures
        tier_avg_temps = {}
        for tier, temps in tier_temperatures.items():
            tier_avg_temps[tier] = sum(temps) / len(temps) if temps else 0.0

        return {
            "user_id": user_id,
            "total_memories": len(memories),
            "total_size_bytes": total_size,
            "total_accesses": total_accesses,
            "tier_counts": tier_counts,
            "tier_average_temperatures": tier_avg_temps,
            "lifecycle_config": self.lifecycle_manager.config.model_dump(),
        }

    # ========================================================================
    # MEMORY QUALITY & HEALTH MONITORING
    # ========================================================================

    async def assess_memory_health(self, memory_id: str) -> Optional[MemoryHealthScore]:
        """
        Assess health of a single memory.

        Args:
            memory_id: Memory identifier

        Returns:
            MemoryHealthScore or None if memory not found
        """
        try:
            # Get memory from cache or vector store
            memory_data = await self.redis.get_memory(memory_id)
            if not memory_data:
                # Try vector store
                results = self.qdrant.get(self.qdrant.collection_facts, memory_id)
                if not results:
                    results = self.qdrant.get(self.qdrant.collection_prefs, memory_id)
                if not results:
                    return None
                memory_data = results

            # Parse to Memory object
            memory = Memory(**memory_data)

            # Assess health
            health = self.quality_monitor.assess_memory_health(
                memory_id=memory.id,
                text=memory.text,
                confidence=memory.confidence,
                importance=memory.importance,
                created_at=memory.created_at,
                updated_at=memory.updated_at,
                tags=memory.tags,
                metadata=memory.metadata,
            )

            return health

        except Exception as e:
            logger.error(f"Failed to assess memory health for {memory_id}: {e}")
            return None

    async def detect_duplicates(
        self, user_id: str, similarity_threshold: Optional[float] = None
    ) -> list[DuplicateCluster]:
        """
        Detect duplicate and near-duplicate memory clusters.

        Args:
            user_id: User identifier
            similarity_threshold: Custom threshold (uses default if not provided)

        Returns:
            List of duplicate clusters
        """
        try:
            # Get all user memories
            memories = await self.get_memories(user_id=user_id, limit=10000)

            if len(memories) < 2:
                return []

            # Build similarity matrix using embeddings
            similarity_matrix: dict[tuple[str, str], float] = {}

            logger.info(f"Computing similarity matrix for {len(memories)} memories...")

            for i, mem1 in enumerate(memories):
                for j, mem2 in enumerate(memories[i + 1 :], start=i + 1):
                    # Use embeddings if available
                    if mem1.embedding and mem2.embedding:
                        # Cosine similarity
                        dot_product = np.dot(mem1.embedding, mem2.embedding)
                        norm1 = np.linalg.norm(mem1.embedding)
                        norm2 = np.linalg.norm(mem2.embedding)
                        similarity = (
                            dot_product / (norm1 * norm2) if norm1 > 0 and norm2 > 0 else 0.0
                        )
                    else:
                        # Fallback: use text similarity via reranker
                        sim_result = self.deduplicator.reranker.rerank(
                            query=mem1.text, candidates=[(mem2.id, mem2.text, 1.0)]
                        )
                        similarity = sim_result[0][3] if sim_result else 0.0

                    if similarity >= (
                        similarity_threshold or self.quality_monitor.near_duplicate_threshold
                    ):
                        similarity_matrix[(mem1.id, mem2.id)] = similarity

            # Detect clusters
            memory_dicts = [
                {"id": m.id, "text": m.text, "confidence": m.confidence} for m in memories
            ]
            clusters = self.quality_monitor.detect_duplicate_clusters(
                memories=memory_dicts, similarity_matrix=similarity_matrix
            )

            logger.info(f"Found {len(clusters)} duplicate clusters for user {user_id}")

            return cast(list[Any], clusters)

        except Exception as e:
            logger.error(f"Failed to detect duplicates for user {user_id}: {e}")
            return []

    async def analyze_topic_coverage(
        self, user_id: str, topics: Optional[list[str]] = None
    ) -> list[TopicCoverage]:
        """
        Analyze memory coverage across topics.

        Args:
            user_id: User identifier
            topics: Optional predefined topics (extracts from tags if not provided)

        Returns:
            List of topic coverage analysis
        """
        try:
            # Get all user memories
            memories = await self.get_memories(user_id=user_id, limit=10000)

            if not memories:
                return []

            # Convert to dicts for analyzer
            memory_dicts = [
                {
                    "id": m.id,
                    "text": m.text,
                    "tags": m.tags,
                    "confidence": m.confidence,
                    "updated_at": m.updated_at,
                }
                for m in memories
            ]

            # Analyze coverage
            coverage = self.quality_monitor.analyze_topic_coverage(
                memories=memory_dicts, topics=topics
            )

            logger.info(f"Analyzed coverage for {len(coverage)} topics for user {user_id}")

            return cast(list[Any], coverage)

        except Exception as e:
            logger.error(f"Failed to analyze topic coverage for user {user_id}: {e}")
            return []

    async def assess_memory_store_health(self, user_id: str) -> Optional[MemoryStoreHealth]:
        """
        Assess overall health of user's memory store.

        Args:
            user_id: User identifier

        Returns:
            MemoryStoreHealth with comprehensive assessment
        """
        try:
            # Get all user memories
            memories = await self.get_memories(user_id=user_id, limit=10000)

            if not memories:
                return MemoryStoreHealth(
                    user_id=user_id,
                    overall_health_score=0.0,
                    health_status=HealthStatus.CRITICAL,
                    recommendations=["No memories found in store."],
                )

            # Assess each memory
            health_scores: list[MemoryHealthScore] = []
            for memory in memories:
                health = self.quality_monitor.assess_memory_health(
                    memory_id=memory.id,
                    text=memory.text,
                    confidence=memory.confidence,
                    importance=memory.importance,
                    created_at=memory.created_at,
                    updated_at=memory.updated_at,
                    tags=memory.tags,
                    metadata=memory.metadata,
                )
                health_scores.append(health)

            # Detect duplicates
            duplicate_clusters = await self.detect_duplicates(user_id)

            # Analyze topic coverage
            topic_coverage = await self.analyze_topic_coverage(user_id)

            # Assess overall store health
            store_health = self.quality_monitor.assess_memory_store_health(
                user_id=user_id,
                memory_health_scores=health_scores,
                duplicate_clusters=duplicate_clusters,
                topic_coverage=topic_coverage,
            )

            logger.info(
                f"Memory store health for user {user_id}: "
                f"{store_health.health_status.value} ({store_health.overall_health_score:.1f}/100)"
            )

            return store_health

        except Exception as e:
            logger.error(f"Failed to assess memory store health for user {user_id}: {e}")
            return None

    async def get_stale_memories(
        self, user_id: str, threshold_days: Optional[int] = None
    ) -> list[Memory]:
        """
        Get memories that are stale (not updated recently).

        Args:
            user_id: User identifier
            threshold_days: Custom threshold (uses default if not provided)

        Returns:
            List of stale memories
        """
        try:
            memories = await self.get_memories(user_id=user_id, limit=10000)
            threshold = threshold_days or self.quality_monitor.stale_threshold_days

            stale_memories = []
            now = datetime.now(timezone.utc)

            for memory in memories:
                updated_at = memory.updated_at
                if updated_at.tzinfo is None:
                    updated_at = updated_at.replace(tzinfo=timezone.utc)

                days_since_update = (now - updated_at).total_seconds() / 86400

                if days_since_update > threshold:
                    stale_memories.append(memory)

            logger.info(
                f"Found {len(stale_memories)} stale memories "
                f"(>{threshold} days old) for user {user_id}"
            )

            return stale_memories

        except Exception as e:
            logger.error(f"Failed to get stale memories for user {user_id}: {e}")
            return []

    # Conversation-Aware Memory Methods

    async def add_conversation_turn(
        self,
        conversation_id: str,
        session_id: str,
        user_id: str,
        speaker: str,
        text: str,
        role: SpeakerRole = SpeakerRole.USER,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ConversationTurn:
        """
        Add a turn to a conversation and track it.

        Args:
            conversation_id: Unique conversation identifier
            session_id: Session identifier
            user_id: User identifier
            speaker: Name of the speaker
            text: Content of the turn
            role: Speaker role (USER, ASSISTANT, SYSTEM, PARTICIPANT)
            metadata: Optional metadata

        Returns:
            Parsed conversation turn
        """
        try:
            # Parse the turn
            turn = self.conversation_manager.parse_turn(
                text=text,
                speaker=speaker,
                role=role,
                conversation_id=conversation_id,
                metadata=metadata,
            )

            # Add to conversation context
            self.conversation_manager.add_turn(
                conversation_id=conversation_id,
                session_id=session_id,
                user_id=user_id,
                turn=turn,
            )

            logger.info(
                f"Added turn {turn.turn_id} to conversation {conversation_id} by {speaker} ({role})"
            )

            return turn

        except Exception as e:
            logger.error(f"Failed to add conversation turn to {conversation_id}: {e}")
            raise

    async def get_conversation_summary(
        self, conversation_id: str, use_llm: bool = True
    ) -> Optional[ConversationSummary]:
        """
        Get a multi-level summary of a conversation.

        Args:
            conversation_id: Conversation identifier
            use_llm: Whether to use LLM for better summarization

        Returns:
            Conversation summary with key points, decisions, action items, etc.
        """
        try:
            summary = self.conversation_manager.summarize_conversation(
                conversation_id=conversation_id, use_llm=use_llm
            )

            if summary:
                logger.info(
                    f"Generated summary for conversation {conversation_id}: "
                    f"{summary.total_turns} turns, {len(summary.key_points)} key points, "
                    f"{len(summary.decisions)} decisions, {len(summary.action_items)} actions"
                )

            return summary

        except Exception as e:
            logger.error(f"Failed to get conversation summary for {conversation_id}: {e}")
            return None

    async def extract_conversation_memories(
        self,
        conversation_id: str,
        user_id: str,
        session_id: Optional[str] = None,
        auto_tag: bool = True,
    ) -> list[Memory]:
        """
        Extract and store memories from a conversation.

        Args:
            conversation_id: Conversation identifier
            user_id: User identifier
            session_id: Optional session identifier
            auto_tag: Whether to auto-tag with conversation topics

        Returns:
            List of created memories
        """
        try:
            summary = await self.get_conversation_summary(
                conversation_id=conversation_id, use_llm=True
            )

            if not summary:
                logger.warning(f"No summary available for conversation {conversation_id}")
                return []

            created_memories = []

            # Create memory from key points
            for idx, point in enumerate(summary.key_points):
                tags = summary.topics_discussed if auto_tag else []
                tags.append(f"conversation:{conversation_id}")

                memory = await self.create_memory(
                    text=point,
                    user_id=user_id,
                    session_id=session_id,
                    memory_type="fact",
                    importance=7.0,
                    tags=tags,
                    metadata={
                        "source": "conversation",
                        "conversation_id": conversation_id,
                        "key_point_index": idx,
                    },
                )
                created_memories.append(memory)

            # Create memories from decisions
            for decision in summary.decisions:
                tags = summary.topics_discussed if auto_tag else []
                tags.extend(["decision", f"conversation:{conversation_id}"])

                memory = await self.create_memory(
                    text=f"Decision: {decision.text}. Rationale: {decision.rationale}",
                    user_id=user_id,
                    session_id=session_id,
                    memory_type="fact",
                    importance=9.0,
                    tags=tags,
                    metadata={
                        "source": "conversation_decision",
                        "conversation_id": conversation_id,
                        "decision_maker": decision.made_by,
                        "topic": decision.related_topic,
                    },
                )
                created_memories.append(memory)

            # Create memories from action items
            for action in summary.action_items:
                tags = summary.topics_discussed if auto_tag else []
                tags.extend(["action_item", f"conversation:{conversation_id}"])

                memory = await self.create_memory(
                    text=f"Action: {action.text} (Priority: {action.priority})",
                    user_id=user_id,
                    session_id=session_id,
                    memory_type="task",
                    importance=8.0,
                    tags=tags,
                    metadata={
                        "source": "conversation_action",
                        "conversation_id": conversation_id,
                        "assignee": action.assignee,
                        "deadline": action.deadline.isoformat() if action.deadline else None,
                        "status": action.status,
                    },
                )
                created_memories.append(memory)

            logger.info(
                f"Extracted {len(created_memories)} memories from conversation {conversation_id}"
            )

            return created_memories

        except Exception as e:
            logger.error(f"Failed to extract memories from conversation {conversation_id}: {e}")
            return []

    # Memory Merge Methods

    async def suggest_memory_merges(self, user_id: str, limit: int = 100) -> list[MergeCandidate]:
        """
        Suggest memory merges based on similarity.

        Args:
            user_id: User identifier
            limit: Maximum number of memories to analyze

        Returns:
            List of merge candidates with similarity scores and conflicts
        """
        try:
            # Get recent memories
            memories = await self.get_memories(user_id=user_id, limit=limit)

            if len(memories) < 2:
                logger.info(f"Not enough memories for user {user_id} to suggest merges")
                return []

            # Convert to dict format for merge engine
            memory_dicts = []
            for mem in memories:
                memory_dicts.append(
                    {
                        "id": mem.id,
                        "text": mem.text,
                        "type": mem.type.value,
                        "importance": mem.importance,
                        "confidence": mem.confidence,
                        "tags": mem.tags,
                        "metadata": mem.metadata,
                        "created_at": mem.created_at,
                        "updated_at": mem.updated_at,
                    }
                )

            # Calculate similarity matrix
            similarity_matrix: dict[tuple[str, str], float] = {}
            for i, mem1 in enumerate(memory_dicts):
                for j, mem2 in enumerate(memory_dicts):
                    if i < j:
                        # Get embeddings and calculate similarity
                        mem1_text = str(mem1["text"])
                        mem2_text = str(mem2["text"])
                        mem1_id = str(mem1["id"])
                        mem2_id = str(mem2["id"])

                        result1 = self.retriever.retrieve(
                            query=mem1_text,
                            user_id=user_id,
                            k=1,
                            filters={"id": mem1_id},
                        )
                        result2 = self.retriever.retrieve(
                            query=mem2_text,
                            user_id=user_id,
                            k=1,
                            filters={"id": mem2_id},
                        )

                        if result1 and result2:
                            # Simple cosine similarity between embeddings
                            emb1 = result1[0].memory.metadata.get("embedding", [])
                            emb2 = result2[0].memory.metadata.get("embedding", [])
                            if emb1 and emb2:
                                similarity = float(
                                    np.dot(emb1, emb2)
                                    / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
                                )
                                similarity_matrix[(mem1_id, mem2_id)] = similarity

            # Get merge suggestions
            candidates = self.merge_engine.suggest_merges(
                memories=memory_dicts, similarity_matrix=similarity_matrix
            )

            logger.info(f"Found {len(candidates)} merge candidates for user {user_id}")

            return cast(list[Any], candidates)

        except Exception as e:
            logger.error(f"Failed to suggest merges for user {user_id}: {e}")
            return []

    async def merge_memories(
        self,
        memory_ids: list[str],
        user_id: str,
        strategy: Optional[MergeStrategy] = None,
        manual_resolutions: Optional[dict[str, Any]] = None,
    ) -> Optional[MergeResult]:
        """
        Merge multiple memories into one.

        Args:
            memory_ids: List of memory IDs to merge
            user_id: User identifier
            strategy: Merge strategy (NEWEST, HIGHEST_CONFIDENCE, LONGEST, COMBINE, MANUAL)
            manual_resolutions: Manual conflict resolutions

        Returns:
            Merge result with merged memory ID and metrics
        """
        try:
            if len(memory_ids) < 2:
                logger.warning("Need at least 2 memories to merge")
                return None

            # Fetch memories
            memories = []
            for mem_id in memory_ids:
                mem = await self.get_memory(memory_id=mem_id)
                if mem and mem.user_id == user_id:
                    memories.append(
                        {
                            "id": mem.id,
                            "text": mem.text,
                            "type": mem.type.value,
                            "importance": mem.importance,
                            "confidence": mem.confidence,
                            "tags": mem.tags,
                            "metadata": mem.metadata,
                            "created_at": mem.created_at,
                            "updated_at": mem.updated_at,
                        }
                    )

            if len(memories) != len(memory_ids):
                logger.error("Some memories not found or don't belong to user")
                return None

            # Execute merge
            result = self.merge_engine.merge_memories(
                memories=memories,
                strategy=strategy,
                user_id=user_id,
                manual_resolutions=manual_resolutions,
            )

            if result.success:
                # Create the merged memory in the store
                merged_data = result.rollback_data.get("merged_memory", {})

                merged_memory = await self.create_memory(
                    text=merged_data["text"],
                    user_id=user_id,
                    memory_type=merged_data["type"],
                    importance=merged_data["importance"],
                    tags=merged_data["tags"],
                    metadata=merged_data.get("metadata", {}),
                    check_duplicate=False,  # Already verified
                )

                # Delete original memories
                for mem_id in memory_ids:
                    await self.delete_memory(memory_id=mem_id)

                # Update result with actual merged memory ID
                result.merged_memory_id = merged_memory.id

                logger.info(
                    f"Successfully merged {len(memory_ids)} memories into {merged_memory.id} "
                    f"using {result.strategy_used} strategy"
                )

            return result

        except Exception as e:
            logger.error(f"Failed to merge memories: {e}")
            return None

    async def preview_memory_merge(
        self,
        memory_ids: list[str],
        user_id: str,
        strategy: Optional[MergeStrategy] = None,
    ) -> Optional[dict[str, Any]]:
        """
        Preview what a memory merge would look like without executing it.

        Args:
            memory_ids: List of memory IDs to preview merge
            user_id: User identifier
            strategy: Optional merge strategy

        Returns:
            Preview of merged memory with conflicts and quality metrics
        """
        try:
            if len(memory_ids) < 2:
                return None

            # Fetch memories
            memories = []
            for mem_id in memory_ids:
                mem = await self.get_memory(memory_id=mem_id)
                if mem and mem.user_id == user_id:
                    memories.append(
                        {
                            "id": mem.id,
                            "text": mem.text,
                            "type": mem.type.value,
                            "importance": mem.importance,
                            "confidence": mem.confidence,
                            "tags": mem.tags,
                            "metadata": mem.metadata,
                            "created_at": mem.created_at,
                            "updated_at": mem.updated_at,
                        }
                    )

            if len(memories) != len(memory_ids):
                return None

            # Get preview
            preview = self.merge_engine.preview_merge(memories=memories, strategy=strategy)

            logger.info(f"Generated merge preview for {len(memory_ids)} memories")

            return cast(Optional[dict[str, Any]], preview)

        except Exception as e:
            logger.error(f"Failed to preview merge: {e}")
            return None
