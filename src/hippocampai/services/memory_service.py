"""Comprehensive memory management service with CRUD, batch, dedup, and consolidation."""

import asyncio
import hashlib
import json
import logging
import os
import socket
import threading
import time
import uuid
import weakref
from contextlib import AsyncExitStack
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional, cast

import numpy as np

from hippocampai.adapters.llm_base import BaseLLM
from hippocampai.consistency import (
    DeletionMode,
    DeletionWorkflowStore,
    IdempotencyConflictError,
    MemoryMutationCoordinator,
    MutationStore,
    ProvenanceReferenceIndex,
    TombstonedMemoryError,
    request_hash,
)
from hippocampai.consistency.errors import (
    BatchPartialFailureError,
    OperationLeaseError,
    StaleOperationError,
)
from hippocampai.consistency.forgetting import scrub_registered_exports
from hippocampai.consistency.lifecycle_store import LifecycleStateStore
from hippocampai.embed.embedder import Embedder
from hippocampai.graph.knowledge_graph import KnowledgeGraph
from hippocampai.hierarchy import attach_hierarchy_metadata
from hippocampai.models.memory import Memory, MemoryType, RetrievalResult, is_active_payload
from hippocampai.models.search import SearchMode
from hippocampai.pipeline.conflict_resolution import (
    ConflictResolutionStrategy,
    MemoryConflictResolver,
)
from hippocampai.pipeline.consolidate import MemoryConsolidator
from hippocampai.pipeline.conversation_memory import (
    ConversationMemoryManager,
    ConversationSummary,
    ConversationTurn,
    SpeakerRole,
)
from hippocampai.pipeline.dedup import MemoryDeduplicator, same_memory_identity
from hippocampai.pipeline.entity_recognition import EntityRecognizer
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
from hippocampai.retrieval.graph_retriever import GraphRetriever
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
        rerank_balanced_max_candidates: int = 20,
        bm25_max_tenants: int = 32,
        bm25_rebuild_page_size: int = 1000,
        retrieval_search_workers: int = 2,
        top_k_qdrant: int = 200,
        top_k_final: int = 20,
        rrf_k: int = 60,
        enable_graph_retrieval: bool = False,
        graph_retrieval_max_depth: int = 2,
        query_cache_ttl: int = 60,
        bm25_backend: str = "auto",
        bm25_max_bytes: int = 64 * 1024 * 1024,
        bm25_max_documents: int = 200000,
        profile: str = "balanced",
        enable_reranking: bool = True,
        max_concurrent_ingestions: int = 64,
        lexical_db_path: Optional[str] = None,
        lexical_cache_kib: int = 32768,
        rerank_gating: bool = True,
        rerank_exact_bypass: bool = True,
        rerank_deadline_ms: float = 150.0,
        rerank_queue_timeout_ms: float = 50.0,
        rerank_max_pair_tokens: int = 64,
        rerank_pre_confidence_threshold: Optional[float] = None,
        span_index: Optional[Any] = None,
        query_max_chars: int = 4096,
        query_max_tokens: int = 512,
        multi_hop_max_subqueries: int = 3,
        multi_hop_entity_hop: bool = True,
        evidence_diversity_threshold: float = 0.98,
        candidate_prune_limit: int = 0,
        adaptive_rerank_escalation: bool = True,
        rerank_escalation_candidates: int = 12,
        rerank_escalation_max_candidates: int = 32,
        facts_collection_weight: float = 1.0,
        prefs_collection_weight: float = 1.0,
        span_sync_mode: str = "background",
        span_sync_queue_size: int = 64,
        span_sync_max_batches: int = 2,
        span_sync_step_budget_ms: int = 500,
        span_sync_wait_timeout_ms: int = 0,
        span_query_max_parents: int = 24,
        span_query_max_spans_per_parent: int = 4,
        span_query_min_score: float = 0.0,
        max_memory_text_chars: int = 1_000_000,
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
        self.mutation_lease_seconds = 60.0
        self._access_stats_fallback: dict[str, dict[str, Any]] = {}
        self._access_stats_lock = threading.Lock()
        self._deletion_workflows = DeletionWorkflowStore(lifecycle_store)
        self._provenance_index = ProvenanceReferenceIndex(lifecycle_store)
        self._jobs_db_path: Optional[str] = None
        self.enable_conflict_resolution = enable_conflict_resolution
        self.conflict_resolution_strategy = conflict_resolution_strategy
        self.enable_lifecycle_management = enable_lifecycle_management

        self.enable_graph_retrieval = bool(enable_graph_retrieval)
        self.graph: Optional[KnowledgeGraph] = None
        self.entity_recognizer: Optional[EntityRecognizer] = None
        self.graph_retriever: Optional[GraphRetriever] = None
        if self.enable_graph_retrieval:
            self.graph = KnowledgeGraph()
            self.entity_recognizer = EntityRecognizer(llm=llm)
            self.graph_retriever = GraphRetriever(
                graph=self.graph,
                entity_recognizer=self.entity_recognizer,
                max_depth=max(1, int(graph_retrieval_max_depth)),
            )

        # Initialize retriever (single canonical retrieval policy)
        self.retriever = HybridRetriever(
            qdrant_store=qdrant_store,
            embedder=embedder,
            reranker=reranker,
            top_k_qdrant=top_k_qdrant,
            top_k_final=top_k_final,
            rrf_k=rrf_k,
            weights=weights,
            half_lives=half_lives,
            max_per_session=retrieval_max_per_session,
            max_per_type=retrieval_max_per_type,
            rerank_max_candidates=rerank_max_candidates,
            balanced_rerank_max_candidates=rerank_balanced_max_candidates,
            bm25_max_tenants=bm25_max_tenants,
            bm25_rebuild_page_size=bm25_rebuild_page_size,
            search_workers=retrieval_search_workers,
            bm25_backend=bm25_backend,
            bm25_max_bytes=bm25_max_bytes,
            bm25_max_documents=bm25_max_documents,
            profile=profile,
            graph_retriever=self.graph_retriever,
            lexical_db_path=lexical_db_path,
            lexical_cache_kib=lexical_cache_kib,
            rerank_gating=rerank_gating,
            rerank_exact_bypass=rerank_exact_bypass,
            rerank_deadline_ms=rerank_deadline_ms,
            rerank_queue_timeout_ms=rerank_queue_timeout_ms,
            rerank_max_pair_tokens=rerank_max_pair_tokens,
            rerank_pre_confidence_threshold=rerank_pre_confidence_threshold,
            span_index=span_index,
            query_max_chars=query_max_chars,
            query_max_tokens=query_max_tokens,
            multi_hop_max_subqueries=multi_hop_max_subqueries,
            multi_hop_entity_hop=multi_hop_entity_hop,
            evidence_diversity_threshold=evidence_diversity_threshold,
            candidate_prune_limit=candidate_prune_limit,
            adaptive_rerank_escalation=adaptive_rerank_escalation,
            rerank_escalation_candidates=rerank_escalation_candidates,
            rerank_escalation_max_candidates=rerank_escalation_max_candidates,
            facts_collection_weight=facts_collection_weight,
            prefs_collection_weight=prefs_collection_weight,
            span_sync_mode=span_sync_mode,
            span_sync_queue_size=span_sync_queue_size,
            span_sync_max_batches=span_sync_max_batches,
            span_sync_step_budget_ms=span_sync_step_budget_ms,
            span_sync_wait_timeout_ms=span_sync_wait_timeout_ms,
            span_query_max_parents=span_query_max_parents,
            span_query_max_spans_per_parent=span_query_max_spans_per_parent,
            span_query_min_score=span_query_min_score,
        )
        self.span_index = span_index
        self.max_memory_text_chars = max(1, int(max_memory_text_chars))
        self.enable_reranking = bool(enable_reranking)
        self._ingestion_semaphore = asyncio.Semaphore(max(1, int(max_concurrent_ingestions)))
        self._local_bm25_write_versions: dict[str, int] = {}
        self._local_bm25_write_versions_lock = threading.Lock()
        self._cache_outage_warned = False
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is not None:
            self.retriever.configure_lexical_sync(coordinator.store)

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

        def _feedback_memory_valid(memory_id: str, user_id: str) -> bool:
            coordinator = getattr(self, "mutation_coordinator", None)
            if coordinator is not None and coordinator.is_tombstoned(memory_id):
                return False
            for collection in (self.qdrant.collection_facts, self.qdrant.collection_prefs):
                point = self.qdrant.get(collection, memory_id)
                if not point:
                    continue
                payload = point.get("payload") or {}
                if payload.get("user_id") != user_id:
                    return False
                return bool(is_active_payload(payload))
            return False

        self.feedback_manager.set_memory_validator(_feedback_memory_valid)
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

        # Query cache TTL (config-controlled; default 60s for direct service use)
        self.query_cache_ttl = max(0, int(query_cache_ttl))

    def _get_provenance_index(self) -> ProvenanceReferenceIndex:
        index = getattr(self, "_provenance_index", None)
        if index is None:
            index = ProvenanceReferenceIndex(getattr(self, "lifecycle_store", None))
            self._provenance_index = index
        return index

    def _index_provenance_references(self, memory: Memory) -> None:
        if not isinstance(getattr(memory, "metadata", None), dict):
            return
        index = self._get_provenance_index()
        refs = index.referenced_ids(memory.id, memory.metadata)
        if refs or index.memory_exists(memory.id):
            try:
                index.record_memory(memory.id, memory.user_id, memory.metadata)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Provenance index update failed for %s: %s", memory.id, exc)

    def _get_deletion_workflows(self) -> DeletionWorkflowStore:
        workflows = getattr(self, "_deletion_workflows", None)
        if workflows is None:
            workflows = DeletionWorkflowStore(getattr(self, "lifecycle_store", None))
            self._deletion_workflows = workflows
        return workflows

    @staticmethod
    def _mutation_owner(prefix: str = "service") -> str:
        return f"{socket.gethostname()}:{os.getpid()}:{prefix}:{uuid.uuid4().hex[:12]}"

    def _claim_resumed_operation(
        self, coordinator: MemoryMutationCoordinator, record: Any, owner: str
    ) -> Any:
        """Claim an existing idempotent pending/failed operation or reject it."""
        if record.status == "failed":
            record = coordinator.store.retry_operation(record.operation_id)
            if record is None:
                raise StaleOperationError(record.operation_id if record else "unknown", "missing")
        if record.status != "pending":
            raise StaleOperationError(record.operation_id, f"operation_status_{record.status}")
        claimed = coordinator.claim(
            record.operation_id, owner=owner, lease_seconds=self.mutation_lease_seconds
        )
        if claimed is None:
            raise StaleOperationError(record.operation_id, "claim_failed")
        return claimed

    async def _restore_latest_committed(
        self,
        memory_id: str,
        collection: str,
        owner: Optional[str],
        coordinator: MemoryMutationCoordinator,
    ) -> None:
        """Restore Qdrant/cache to the last committed snapshot after a stale write.

        The stale operation itself is rejected by the mutation store; this
        best-effort recovery avoids leaving the rejected payload as the visible
        memory when a lease expired mid-write.
        """
        try:
            latest = coordinator.restore_latest_committed(memory_id)
            tombstoned = coordinator.is_tombstoned(memory_id)
            if tombstoned or (isinstance(latest, dict) and latest.get("deleted") is True):
                self.qdrant.delete(collection_name=collection, ids=[memory_id])
                self.retriever.remove_from_corpus([memory_id], collection, user_id=owner)
                await self._delete_memory_cache(memory_id)
                return
            if isinstance(latest, dict) and latest.get("id") and latest.get("text"):
                restored = Memory(**latest)
                vector = self.embedder.encode_single(restored.text)
                self.qdrant.upsert(
                    collection_name=collection,
                    id=restored.id,
                    vector=vector,
                    payload=restored.model_dump(mode="json"),
                )
                self.retriever.update_in_corpus(
                    restored.id, restored.text, collection, user_id=restored.user_id
                )
                await self._set_memory_cache(restored.id, restored.model_dump(mode="json"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not restore committed snapshot for %s: %s", memory_id, exc)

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
        cache_generation: int = 0,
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
            "cache_generation": int(cache_generation),
            "schema": 3,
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

    def _note_cache_success(self) -> None:
        if getattr(self, "_cache_outage_warned", False):
            self._cache_outage_warned = False
            logger.info("Redis cache operations recovered")

    def _note_cache_failure(self, operation: str, exc: Exception) -> None:
        """Log cache outages once at warning level without leaking details."""
        if not getattr(self, "_cache_outage_warned", False):
            self._cache_outage_warned = True
            logger.warning(
                "Redis cache %s failed (%s); continuing with durable/vector fallback",
                operation,
                type(exc).__name__,
            )
        else:
            logger.debug("Redis cache %s still unavailable (%s)", operation, type(exc).__name__)

    async def _cache_get(self, key: str) -> Any:
        try:
            value = await self.redis.store.get(key)
            self._note_cache_success()
            return value
        except Exception as exc:  # noqa: BLE001 - cache is disposable
            self._note_cache_failure("read", exc)
            return None

    async def _cache_set(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> bool:
        try:
            await self.redis.store.set(key, value, ttl_seconds=ttl_seconds)
            self._note_cache_success()
            return True
        except Exception as exc:  # noqa: BLE001 - cache is disposable
            self._note_cache_failure("write", exc)
            return False

    async def _cache_get_memory(self, memory_id: str) -> Optional[dict[str, Any]]:
        try:
            value = await self.redis.get_memory(memory_id)
            self._note_cache_success()
            return cast(Optional[dict[str, Any]], value)
        except Exception as exc:  # noqa: BLE001 - cache is disposable
            self._note_cache_failure("memory read", exc)
            return None

    def _bump_local_bm25_version(self, user_id: str) -> int:
        versions = getattr(self, "_local_bm25_write_versions", None)
        if versions is None:
            versions = {}
            self._local_bm25_write_versions = versions
        lock = getattr(self, "_local_bm25_write_versions_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._local_bm25_write_versions_lock = lock
        with lock:
            version = int(versions.get(user_id, 0)) + 1
            versions[user_id] = version
            return version

    def _local_bm25_version(self, user_id: str) -> int:
        versions = getattr(self, "_local_bm25_write_versions", None)
        if versions is None:
            return 0
        lock = getattr(self, "_local_bm25_write_versions_lock", None)
        if lock is None:
            return int(versions.get(user_id, 0))
        with lock:
            return int(versions.get(user_id, 0))

    async def _mark_bm25_dirty(self, user_id: str) -> int:
        """Advance the tenant's monotonic BM25 write version in Redis.

        Key: ``hippocampai:bm25_write_version:{user_id}``
        Value: strictly increasing integer counter (not wall-clock time), so
        clock skew and same-millisecond writes cannot leave a stale index
        considered fresh on another worker. If Redis is unavailable the write
        still succeeds using a process-local monotonic fallback; other workers
        converge through durable mutation-store versions.
        """
        key = f"hippocampai:bm25_write_version:{user_id}"
        store = self.redis.store
        try:
            incr = getattr(store, "incr", None)
            if callable(incr):
                value = int(await incr(key))
                self._note_cache_success()
                return value
            # Fallback for legacy/custom cache backends without atomic INCR.
            previous_raw = await store.get(key)
            try:
                previous = int(previous_raw) if previous_raw is not None else 0
            except (TypeError, ValueError):
                previous = 0
            version = previous + 1
            await store.set(key, str(version))
            self._note_cache_success()
            return version
        except Exception as exc:  # noqa: BLE001 - cache outage must not fail writes
            self._note_cache_failure("bm25 version bump", exc)
            return self._bump_local_bm25_version(user_id)

    def _update_service_graph(self, memory: Memory, vector: np.ndarray) -> None:
        """Maintain optional graph state for REST/service parity with the SDK."""
        if self.graph is None or self.entity_recognizer is None:
            return
        try:
            if memory.id in self.graph.graph:
                self.graph.remove_memory(memory.id)
            self.graph.add_memory(
                memory.id,
                memory.user_id,
                {
                    "node_type": "memory",
                    "type": memory.type.value,
                    "created_at": memory.created_at.isoformat(),
                },
                embedding=vector,
            )
            for entity in self.entity_recognizer.extract_entities(memory.text):
                self.graph.add_entity(entity)
                self.graph.link_memory_to_entity(
                    memory.id, entity.entity_id, confidence=entity.confidence
                )
            for relationship in self.entity_recognizer.extract_relationships(memory.text, []):
                self.graph.link_entities(relationship)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Service graph update failed for %s: %s", memory.id, exc)

    async def _write_cache_version(self, memory_id: str) -> None:
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is None:
            return
        key = f"hippocampai:memory_cache_version:{memory_id}"
        try:
            version = coordinator.store.get_current_version(memory_id)
            await self.redis.store.set(key, str(version), ttl_seconds=self.redis.cache_ttl)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not write cache version for %s: %s", memory_id, exc)

    async def _set_memory_cache(self, memory_id: str, payload: dict[str, Any]) -> None:
        try:
            await self.redis.set_memory(memory_id, payload)
            await self._write_cache_version(memory_id)
            self._note_cache_success()
        except Exception as exc:  # noqa: BLE001 - cache is disposable; durable stores hold truth
            self._note_cache_failure("memory cache write", exc)

    async def _delete_memory_cache(self, memory_id: str) -> None:
        try:
            await self.redis.delete_memory(memory_id)
            await self.redis.store.delete(f"hippocampai:memory_cache_version:{memory_id}")
            self._note_cache_success()
        except Exception as exc:  # noqa: BLE001 - cache is disposable
            self._note_cache_failure("memory cache delete", exc)

    def _durable_cache_generation(self) -> int:
        coordinator = getattr(self, "mutation_coordinator", None)
        control = getattr(coordinator, "control_store", None) if coordinator is not None else None
        if control is None:
            return 0
        try:
            return int(control.get_cache_generation("query"))
        except Exception:  # noqa: BLE001
            return 0

    @staticmethod
    def _cache_content_matches(payload: dict[str, Any], cached: dict[str, Any]) -> bool:
        if not isinstance(payload, dict) or not isinstance(cached, dict):
            return False
        if "text" in payload and payload.get("text") != cached.get("text"):
            return False
        try:
            from hippocampai.client import _CACHE_CONTENT_FIELDS, _cache_content_version
        except Exception:  # noqa: BLE001
            return False
        fields = tuple(field for field in _CACHE_CONTENT_FIELDS if field in payload)
        if fields and _cache_content_version(payload, fields) != _cache_content_version(
            cached, fields
        ):
            return False
        return True

    def _cached_payload_matches_live(self, cached: dict[str, Any]) -> bool:
        qdrant = getattr(self, "qdrant", None)
        if qdrant is None:
            return True
        getter = getattr(qdrant, "get", None)
        if not callable(getter):
            return True
        memory_id = str(cached.get("id") or "")
        if not memory_id:
            return False
        for collection in [qdrant.collection_facts, qdrant.collection_prefs]:
            try:
                try:
                    point = getter(collection_name=collection, id=memory_id)
                except TypeError:
                    point = getter(collection, memory_id)
            except Exception:  # noqa: BLE001 - storage outage fails closed to durable lookup
                return False
            if not point:
                continue
            payload = point.get("payload") if isinstance(point, dict) else None
            if not isinstance(payload, dict):
                return False
            if not is_active_payload(payload):
                return False
            return self._cache_content_matches(payload, cached)
        return False

    def _cached_recall_matches_live(
        self, results: list[RetrievalResult], user_id: str
    ) -> bool:
        if not results:
            return True
        qdrant = getattr(self, "qdrant", None)
        if qdrant is None:
            return True
        get_many = getattr(qdrant, "get_many", None)
        getter = getattr(qdrant, "get", None)
        if not callable(get_many) and not callable(getter):
            return True
        grouped: dict[str, list[str]] = {}
        for result in results:
            try:
                collection = result.memory.collection_name(
                    qdrant.collection_facts, qdrant.collection_prefs
                )
            except Exception:  # noqa: BLE001
                return False
            grouped.setdefault(collection, []).append(result.memory.id)
        live_payloads: dict[str, dict[str, Any]] = {}
        try:
            for collection, ids in grouped.items():
                if callable(get_many):
                    points = cast(Any, get_many)(collection, ids)
                else:
                    points = []
                    if not callable(getter):
                        return True
                    resolved_getter = cast(Any, getter)
                    for point_id in ids:
                        try:
                            point = resolved_getter(
                                collection_name=collection, id=point_id
                            )
                        except TypeError:
                            point = resolved_getter(collection, point_id)
                        if point:
                            points.append(point)
                for point in points or []:
                    if not isinstance(point, dict):
                        continue
                    payload = point.get("payload")
                    point_id = str(point.get("id") or "")
                    if point_id and isinstance(payload, dict):
                        live_payloads[point_id] = payload
        except Exception:  # noqa: BLE001 - outage fails closed to durable retrieval
            return False
        for result in results:
            memory = result.memory
            payload = live_payloads.get(memory.id)
            if (
                not isinstance(payload, dict)
                or not is_active_payload(payload)
                or payload.get("user_id") != user_id
                or payload.get("user_id") != memory.user_id
                or payload.get("session_id") != memory.session_id
                or payload.get("text") != memory.text
            ):
                return False
            try:
                memory_dump = memory.model_dump(mode="json")
            except Exception:  # noqa: BLE001
                return False
            if not self._cache_content_matches(payload, memory_dump):
                return False
        return True

    async def _cached_memory_is_current(self, memory_id: str) -> bool:
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is None:
            return True
        try:
            raw = await self.redis.store.get(f"hippocampai:memory_cache_version:{memory_id}")
            if raw is None:
                return False
            return int(raw) == coordinator.store.get_current_version(memory_id)
        except Exception:  # noqa: BLE001
            return False

    def _visibility_excluded_ids(self, user_id: str, memory_ids: list[str]) -> set[str]:
        """Candidate-scoped tombstone + TMS visibility checks (no full-history load)."""
        ids = [str(mid) for mid in memory_ids]
        if not ids:
            return set()
        excluded: set[str] = set()
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is not None:
            try:
                excluded |= coordinator.store.get_tombstoned_ids_among(ids, user_id)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Tombstone candidate check failed: %s", exc)
        truth = getattr(self, "truth_maintenance", None)
        if truth is not None:
            checker = getattr(truth, "get_inactive_ids_among", None)
            try:
                if callable(checker):
                    excluded |= checker(ids)
                else:
                    for memory_id in ids:
                        belief = truth.get_belief_by_memory(memory_id)
                        if belief is not None and belief.state.value != "active":
                            excluded.add(memory_id)
            except Exception as exc:  # noqa: BLE001
                logger.debug("TMS candidate check failed: %s", exc)
        return excluded

    def _durable_write_version(self, user_id: str) -> float:
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is None:
            return 0.0
        try:
            return float(coordinator.store.get_user_write_version(user_id))
        except Exception:  # noqa: BLE001
            return 0.0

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
        self._update_service_graph(memory, vector)
        await self._set_memory_cache(memory.id, memory.model_dump(mode="json"))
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
        if not isinstance(text, str) or len(text) > self.max_memory_text_chars:
            raise ValueError(
                "Memory text exceeds configured maximum of "
                f"{self.max_memory_text_chars} characters"
            )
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
        attach_hierarchy_metadata(
            memory,
            content_policy={
                "dense_embedding_window_tokens": getattr(
                    self.config, "embed_max_seq_length", None
                )
                if hasattr(self, "config")
                else None,
                "graph_extraction_max_chars": getattr(
                    self.config, "graph_extraction_max_chars", None
                )
                if hasattr(self, "config")
                else None,
            },
        )

        coordinator = getattr(self, "mutation_coordinator", None)
        durable_operation_id: Optional[str] = None
        mutation_owner = self._mutation_owner("create")
        fencing_token: Optional[int] = None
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
                claim_owner=mutation_owner,
                lease_seconds=self.mutation_lease_seconds,
            )
            durable_operation_id = record.operation_id
            if not created:
                if record.status == "completed" and isinstance(record.result, dict):
                    return Memory(**record.result)
                if record.status == "compensated":
                    raise TombstonedMemoryError(
                        f"Memory {record.memory_id} was deleted before replay"
                    )
                if record.status == "stale":
                    raise StaleOperationError(record.operation_id, "stale_create_replay")
                memory.id = record.memory_id
                claimed = self._claim_resumed_operation(coordinator, record, mutation_owner)
                mutation_owner = claimed.lease_owner or mutation_owner
                fencing_token = claimed.fencing_token
            else:
                fencing_token = record.fencing_token
            if coordinator.is_tombstoned(memory.id):
                coordinator.store.compensate_operation(
                    record.operation_id, "tombstoned_before_create"
                )
                raise TombstonedMemoryError(f"Memory {memory.id} is durably deleted")

        try:
            semaphore = getattr(self, "_ingestion_semaphore", None)
            if semaphore is not None:
                await semaphore.acquire()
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
            finally:
                if semaphore is not None:
                    semaphore.release()
        except Exception as exc:
            if coordinator is not None and durable_operation_id is not None:
                try:
                    coordinator.fail(
                        durable_operation_id,
                        str(exc),
                        retryable=True,
                        fencing_token=fencing_token,
                        owner=mutation_owner,
                    )
                except StaleOperationError:
                    pass
            raise

        if coordinator is not None and durable_operation_id is not None:
            result_json = stored.model_dump(mode="json")
            try:
                if stored.id == memory.id:
                    coordinator.complete(
                        durable_operation_id,
                        result=result_json,
                        mark_version={
                            "memory_id": stored.id,
                            "user_id": stored.user_id,
                            "collection": collection,
                            "create": True,
                        },
                        fencing_token=fencing_token,
                        owner=mutation_owner,
                    )
                else:
                    coordinator.complete(
                        durable_operation_id,
                        result=result_json,
                        fencing_token=fencing_token,
                        owner=mutation_owner,
                    )
                    if coordinator.store.get_current_version(stored.id) == 0:
                        coordinator.store.set_created_version(stored.id, stored.user_id)
            except StaleOperationError:
                await self._restore_latest_committed(
                    memory.id,
                    memory.collection_name(
                        self.qdrant.collection_facts, self.qdrant.collection_prefs
                    ),
                    stored.user_id,
                    coordinator,
                )
                raise
        self._index_provenance_references(stored)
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
        from hippocampai.pipeline.quality import apply_poisoning_guard

        poisoned = apply_poisoning_guard(memory)

        # Encode at most once unless explicit resolution changes the stored text.
        vector = self.embedder.encode_single(text)
        # Check duplicates
        if check_duplicate and not poisoned:
            existing, should_continue = await self._handle_duplicate_check(
                memory, user_id, metadata, vector
            )
            if not should_continue:
                return cast(Memory, existing)

        # Check for conflicts
        if check_conflicts and self.enable_conflict_resolution and not poisoned:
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

    @staticmethod
    def _parse_access_datetime(value: Any) -> Optional[datetime]:
        if value is None or isinstance(value, datetime):
            return value
        try:
            parsed = datetime.fromisoformat(str(value))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed
        except ValueError:
            return None

    def _read_access_stat(self, memory_id: str) -> Optional[dict[str, Any]]:
        store = getattr(self, "lifecycle_store", None)
        if store is not None:
            try:
                record = store.get("memory_access", memory_id)
                if isinstance(record, dict):
                    return record
            except Exception as exc:  # noqa: BLE001
                logger.debug("Access stat read failed for %s: %s", memory_id, exc)
        fallback = getattr(self, "_access_stats_fallback", None)
        if fallback is None:
            return None
        lock = getattr(self, "_access_stats_lock", None)
        if lock is None:
            record = fallback.get(memory_id)
            return dict(record) if record is not None else None
        with lock:
            record = fallback.get(memory_id)
            return dict(record) if record is not None else None

    def _mutate_access_stat(
        self, memory_id: str, mutator: Any, *, user_id: Optional[str] = None
    ) -> dict[str, Any]:
        store = getattr(self, "lifecycle_store", None)
        if store is not None:
            return cast(
                dict[str, Any],
                store.update("memory_access", memory_id, mutator, user_id=user_id),
            )
        fallback = getattr(self, "_access_stats_fallback", None)
        if fallback is None:
            fallback = {}
            self._access_stats_fallback = fallback
        lock = getattr(self, "_access_stats_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._access_stats_lock = lock
        with lock:
            existing = fallback.get(memory_id)
            updated = mutator(dict(existing) if existing is not None else None)
            fallback[memory_id] = updated
            return dict(updated)

    def _delete_access_stat(self, memory_id: str) -> None:
        store = getattr(self, "lifecycle_store", None)
        if store is not None:
            try:
                store.delete("memory_access", memory_id)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Access stat delete failed for %s: %s", memory_id, exc)
        fallback = getattr(self, "_access_stats_fallback", None)
        if fallback is None:
            return
        lock = getattr(self, "_access_stats_lock", None)
        if lock is None:
            fallback.pop(memory_id, None)
            return
        with lock:
            fallback.pop(memory_id, None)

    def _apply_access_stat(self, memory: Memory) -> Memory:
        """Overlay durable access statistics on a returned in-memory snapshot."""
        record = self._read_access_stat(memory.id)
        if record:
            try:
                stats_count = int(record.get("access_count", 0))
                if stats_count > memory.access_count:
                    memory.access_count = stats_count
            except (TypeError, ValueError):
                pass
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
        # Try Redis cache first, but only when the cached snapshot matches the
        # durable generation and live Qdrant content/visibility state.
        cached = await self._cache_get_memory(memory_id)
        if (
            cached
            and await self._cached_memory_is_current(memory_id)
            and self._cached_payload_matches_live(cached)
        ):
            memory = Memory(**cached)
            if cached.get("is_deleted") or memory.metadata.get("retracted"):
                return None
            if track_access and self.enable_lifecycle_management:
                # Increment access count asynchronously without mutating the returned object
                memory_copy = memory.model_copy(deep=True)
                memory_copy.access_count += 1
                asyncio.create_task(self._update_memory_access(memory_copy))
            return self._apply_access_stat(memory)

        # Fall back to vector store
        # Try both collections
        for collection in [self.qdrant.collection_facts, self.qdrant.collection_prefs]:
            try:
                point = self.qdrant.get(collection_name=collection, id=memory_id)
                if point:
                    payload = point["payload"]
                    if payload.get("is_deleted") or (payload.get("metadata") or {}).get(
                        "retracted"
                    ):
                        continue
                    memory = Memory(**payload)

                    if track_access and self.enable_lifecycle_management:
                        # Update access metrics asynchronously using a copy
                        memory_copy = memory.model_copy(deep=True)
                        memory_copy.access_count += 1
                        asyncio.create_task(self._update_memory_access(memory_copy))

                    # Cache in Redis without in-place mutations
                    await self._set_memory_cache(memory_id, memory.model_dump(mode="json"))
                    return self._apply_access_stat(memory)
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
        if text is not None and (
            not isinstance(text, str) or len(text) > self.max_memory_text_chars
        ):
            raise ValueError(
                "Memory text exceeds configured maximum of "
                f"{self.max_memory_text_chars} characters"
            )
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
        mutation_owner = self._mutation_owner("update")
        fencing_token: Optional[int] = None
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
            coordinator.store.check_version(memory_id, expected_version)
            existing = None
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
                    raise IdempotencyConflictError("Idempotency key belongs to a different memory")
                claimed = self._claim_resumed_operation(coordinator, existing, mutation_owner)
                durable_operation_id = claimed.operation_id
                mutation_owner = claimed.lease_owner or mutation_owner
                fencing_token = claimed.fencing_token

        # Update fields (only the target memory object; durable reservation is atomic below)
        text_changed = text is not None and text != memory.text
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
        attach_hierarchy_metadata(
            memory,
            content_policy={
                "dense_embedding_window_tokens": getattr(
                    self.config, "embed_max_seq_length", None
                )
                if hasattr(self, "config")
                else None,
                "graph_extraction_max_chars": getattr(
                    self.config, "graph_extraction_max_chars", None
                )
                if hasattr(self, "config")
                else None,
            },
        )

        # Update in vector store
        collection = memory.collection_name(
            self.qdrant.collection_facts, self.qdrant.collection_prefs
        )
        if coordinator is not None and durable_operation_id is None:
            payload = {
                "memory": memory.model_dump(mode="json"),
                "collection": collection,
            }
            record, _ = coordinator.begin(
                user_id=memory.user_id,
                memory_id=memory_id,
                operation="update",
                payload=payload,
                idempotency_key=idempotency_key,
                operation_id=operation_id,
                request_digest=request_digest,
                expected_version=expected_version,
                claim_owner=mutation_owner,
                lease_seconds=self.mutation_lease_seconds,
            )
            durable_operation_id = record.operation_id
            fencing_token = record.fencing_token

        # Re-embed only when text changed; payload-only updates avoid model calls.
        vector = self.embedder.encode_single(memory.text) if text_changed else None
        try:
            if vector is not None:
                self.qdrant.upsert(
                    collection_name=collection,
                    id=memory.id,
                    vector=vector,
                    payload=memory.model_dump(mode="json"),
                )
                self._update_service_graph(memory, vector)
            elif not self.qdrant.update(
                collection_name=collection,
                id=memory.id,
                payload=memory.model_dump(mode="json"),
            ):
                raise RuntimeError(f"Qdrant did not update memory {memory.id}")

            # Update cache
            await self._set_memory_cache(memory.id, memory.model_dump(mode="json"))
            await self._mark_bm25_dirty(memory.user_id)
        except Exception as exc:
            if coordinator is not None and durable_operation_id is not None:
                try:
                    coordinator.fail(
                        durable_operation_id,
                        str(exc),
                        retryable=True,
                        fencing_token=fencing_token,
                        owner=mutation_owner,
                    )
                except StaleOperationError:
                    await self._restore_latest_committed(
                        memory_id, collection, memory.user_id, coordinator
                    )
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
                await self._delete_memory_cache(memory_id)
                return None
            try:
                coordinator.complete(
                    durable_operation_id,
                    result=memory.model_dump(mode="json"),
                    mark_version={
                        "memory_id": memory.id,
                        "user_id": memory.user_id,
                        "collection": collection,
                        "deleted": False,
                        "create": False,
                    },
                    fencing_token=fencing_token,
                    owner=mutation_owner,
                )
            except StaleOperationError:
                await self._restore_latest_committed(
                    memory_id, collection, memory.user_id, coordinator
                )
                raise

        self._index_provenance_references(memory)
        if text_changed:
            lineage_result = self.invalidate_derived_memories(
                memory.user_id, memory.id, delete_when_invalid=False
            )
            for child_id, child_payload in lineage_result.get("updated_payloads", {}).items():
                try:
                    await self._set_memory_cache(child_id, child_payload)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Derived memory cache refresh failed for %s: %s", child_id, exc)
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
        *,
        deletion_mode: Optional[DeletionMode] = None,
        purge_snapshots: bool = False,
    ) -> bool:
        """Delete a memory through a durable staged workflow.

        Every stage (visibility revocation/tombstone, vector delete, lexical
        index delete, lifecycle artifact cleanup, mutation snapshot scrub,
        cache invalidation, backup implication recording and verification) is
        persisted and idempotent so interrupted deletions can be resumed.
        """
        coordinator = getattr(self, "mutation_coordinator", None)
        mode = deletion_mode or DeletionMode.from_reason(reason)
        if coordinator is not None and coordinator.is_tombstoned(memory_id):
            if idempotency_key:
                tombstone = coordinator.get_tombstone(memory_id)
                owner_for_lookup = user_id or (tombstone.user_id if tombstone is not None else None)
                if owner_for_lookup:
                    if user_id and tombstone is not None and tombstone.user_id != user_id:
                        return False
                    existing = coordinator.store.get_operation_by_idempotency(
                        owner_for_lookup, idempotency_key
                    )
                    if (
                        existing is not None
                        and existing.memory_id == memory_id
                        and existing.status == "completed"
                    ):
                        return True
            return False

        lock = await _memory_lock_manager.acquire(memory_id)
        try:
            memory = await self.get_memory(memory_id, track_access=False)
            collection: Optional[str] = None
            if not memory:
                # Logically deleted/retracted records are hidden from normal
                # retrieval but remain deletable (and upgradable to hard forget).
                for candidate in (
                    self.qdrant.collection_facts,
                    self.qdrant.collection_prefs,
                ):
                    point = self.qdrant.get(candidate, memory_id)
                    if not point:
                        continue
                    payload = point.get("payload") or {}
                    owner = payload.get("user_id")
                    if user_id and owner != user_id:
                        logger.warning(
                            "Unauthorized delete attempt for memory %s by user %s",
                            memory_id,
                            user_id,
                        )
                        return False
                    try:
                        memory = Memory(**payload)
                    except Exception:  # noqa: BLE001
                        memory = Memory(
                            id=memory_id,
                            text=str(payload.get("text", "") or ""),
                            user_id=str(owner or user_id or "unknown"),
                            session_id=payload.get("session_id"),
                            type=payload.get("type", "fact"),
                            metadata={},
                        )
                    memory.id = memory_id
                    collection = candidate
                    break
            if not memory:
                return False
            if user_id and memory.user_id != user_id:
                logger.warning(
                    "Unauthorized delete attempt for memory %s by user %s", memory_id, user_id
                )
                return False

            if collection is None:
                collection = memory.collection_name(
                    self.qdrant.collection_facts, self.qdrant.collection_prefs
                )
            durable_operation_id: Optional[str] = None
            mutation_owner = self._mutation_owner("delete")
            fencing_token: Optional[int] = None
            if coordinator is not None:
                request_data = {
                    "op": "delete",
                    "memory_id": memory_id,
                    "user_id": memory.user_id,
                    "expected_version": expected_version,
                    "reason": reason,
                    "mode": mode.value,
                }
                request_digest = request_hash(request_data)
                coordinator.store.check_version(memory_id, expected_version)
                existing = None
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
                    claimed = self._claim_resumed_operation(coordinator, existing, mutation_owner)
                    durable_operation_id = claimed.operation_id
                    mutation_owner = claimed.lease_owner or mutation_owner
                    fencing_token = claimed.fencing_token
                if durable_operation_id is None:
                    payload = {
                        "memory": memory.model_dump(mode="json"),
                        "collection": collection,
                        "reason": reason,
                        "mode": mode.value,
                    }
                    record, _ = coordinator.begin(
                        user_id=memory.user_id,
                        memory_id=memory_id,
                        operation="delete",
                        payload=payload,
                        idempotency_key=idempotency_key,
                        operation_id=operation_id,
                        request_digest=request_digest,
                        expected_version=expected_version,
                        claim_owner=mutation_owner,
                        lease_seconds=self.mutation_lease_seconds,
                        tombstone_reason=reason,
                        tombstone_metadata={
                            "expected_version": expected_version,
                            "reason": reason,
                            "mode": mode.value,
                            "content_scrubbed": False,
                        },
                    )
                    durable_operation_id = record.operation_id
                    fencing_token = record.fencing_token

            try:
                workflow_state = await self._run_deletion_workflow(
                    memory=memory,
                    collection=collection,
                    mode=mode,
                    reason=reason,
                    purge_snapshots=purge_snapshots,
                    active_operation_id=durable_operation_id,
                )
            except Exception as exc:
                if coordinator is not None and durable_operation_id is not None:
                    try:
                        coordinator.fail(
                            durable_operation_id,
                            str(exc),
                            retryable=True,
                            fencing_token=fencing_token,
                            owner=mutation_owner,
                        )
                    except StaleOperationError:
                        pass
                raise

            if coordinator is not None and durable_operation_id is not None:
                try:
                    coordinator.complete(
                        durable_operation_id,
                        result={
                            "deleted": True,
                            "memory_id": memory_id,
                            "reason": reason,
                            "mode": mode.value,
                            "workflow_status": workflow_state.get("status"),
                        },
                        mark_version={
                            "memory_id": memory_id,
                            "user_id": memory.user_id,
                            "collection": collection,
                            "deleted": True,
                            "create": False,
                        },
                        fencing_token=fencing_token,
                        owner=mutation_owner,
                    )
                except StaleOperationError:
                    await self._restore_latest_committed(
                        memory_id, collection, memory.user_id, coordinator
                    )
                    return False
            if mode is DeletionMode.HARD_FORGET:
                try:
                    self._get_deletion_workflows().scrub_metadata(memory_id)
                except Exception:  # noqa: BLE001
                    logger.debug("Deletion workflow metadata scrub skipped for %s", memory_id)
            logger.info("Deleted memory %s (mode=%s)", memory_id, mode.value)
            return True
        finally:
            await _memory_lock_manager.release(memory_id, lock)

    async def forget_memory(
        self,
        memory_id: str,
        user_id: Optional[str] = None,
        raise_on_error: bool = False,
        purge_snapshots: bool = True,
    ) -> bool:
        """Hard-forget a memory, purge snapshots and scrub durable snapshots.

        A memory already tombstoned by an earlier normal delete can still be
        upgraded to hard forget; its remaining snapshots/artifacts are scrubbed
        and verified without requiring the live point to still exist.
        """
        try:
            coordinator = getattr(self, "mutation_coordinator", None)
            if coordinator is not None and coordinator.is_tombstoned(memory_id):
                tombstone = coordinator.get_tombstone(memory_id)
                owner = user_id or (tombstone.user_id if tombstone is not None else None)
                if user_id and tombstone is not None and tombstone.user_id != user_id:
                    return False
                if not owner:
                    return False
                coordinator.store.scrub_memory(memory_id, owner)
                if purge_snapshots:
                    self.purge_snapshots()
                lifecycle_store = getattr(self, "lifecycle_store", None)
                if lifecycle_store is not None:
                    lifecycle_store.purge_memory_state(memory_id)
                try:
                    self.feedback_manager.remove_memory(memory_id)
                except Exception:  # noqa: BLE001
                    pass
                truth_maintenance = self.truth_maintenance
                if truth_maintenance is not None:
                    try:
                        truth_maintenance.forget_memory(
                            memory_id, reason="memory_hard_forgotten"
                        )
                    except Exception:  # noqa: BLE001
                        pass
                graph = self.graph
                if graph is not None:
                    try:
                        graph.remove_memory(memory_id)
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    self.retriever.remove_from_corpus(
                        [memory_id],
                        self.qdrant.collection_facts,
                        user_id=owner,
                    )
                    self.retriever.remove_from_corpus(
                        [memory_id],
                        self.qdrant.collection_prefs,
                        user_id=owner,
                    )
                    self.retriever.scrub_span_outbox(owner, memory_id, None)
                except Exception:  # noqa: BLE001
                    pass
                coordinator.store.set_tombstone_metadata(
                    memory_id,
                    {
                        "reason": "hard_forgotten",
                        "mode": DeletionMode.HARD_FORGET.value,
                        "content_scrubbed": True,
                    },
                )
                try:
                    self._get_deletion_workflows().scrub_metadata(memory_id)
                except Exception:  # noqa: BLE001
                    pass
                return True
            deleted = await self.delete_memory(
                memory_id,
                user_id=user_id,
                reason="hard_forgotten",
                deletion_mode=DeletionMode.HARD_FORGET,
                purge_snapshots=purge_snapshots,
            )
        except Exception:
            if raise_on_error:
                raise
            return False
        return bool(deleted)

    async def export_user_data(self, user_id: str) -> dict[str, Any]:
        """Export a portable snapshot of one user's memories and lifecycle state."""
        memories: list[dict[str, Any]] = []
        for collection in (self.qdrant.collection_facts, self.qdrant.collection_prefs):
            try:
                rows = self.qdrant.scroll(
                    collection_name=collection,
                    filters={"user_id": user_id},
                    limit=10000,
                    include_deleted=True,
                    include_archived=True,
                )
            except TypeError:
                rows = self.qdrant.scroll(
                    collection_name=collection,
                    filters={"user_id": user_id},
                    limit=10000,
                )
            memories.extend(
                {"collection": collection, **(row.get("payload") or {}), "id": str(row.get("id"))}
                for row in rows
                if (row.get("payload") or {}).get("user_id") in (None, user_id)
            )
        beliefs = (
            [
                belief.model_dump(mode="json")
                for belief in self.truth_maintenance.get_user_beliefs(user_id)
            ]
            if self.truth_maintenance is not None
            else []
        )
        feedback = [
            event.model_dump(mode="json")
            for event in self.feedback_manager.get_user_feedback_events(
                user_id, limit=10000
            )
        ]
        return {
            "schema": "hippocampai-user-export-v1",
            "user_id": user_id,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "memories": memories,
            "beliefs": beliefs,
            "feedback": feedback,
        }

    async def forget_user_data(
        self, user_id: str, *, purge_snapshots: bool = False
    ) -> dict[str, Any]:
        """Erase all memories and lifecycle artifacts for one user."""
        if not user_id:
            raise ValueError("user_id is required")
        memory_ids: set[str] = set()
        for collection in (self.qdrant.collection_facts, self.qdrant.collection_prefs):
            try:
                rows = self.qdrant.scroll(
                    collection_name=collection,
                    filters={"user_id": user_id},
                    limit=10000,
                    include_deleted=True,
                    include_archived=True,
                )
            except TypeError:
                rows = self.qdrant.scroll(
                    collection_name=collection,
                    filters={"user_id": user_id},
                    limit=10000,
                )
            for row in rows:
                payload = row.get("payload") or {}
                if payload.get("user_id") in (None, user_id):
                    memory_ids.add(str(row.get("id")))
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is not None:
            for tombstone in coordinator.list_tombstones(user_id=user_id):
                memory_ids.add(str(tombstone.memory_id))
        forgotten = 0
        failed = 0
        for memory_id in sorted(memory_ids):
            try:
                if await self.forget_memory(
                    memory_id, user_id=user_id, purge_snapshots=purge_snapshots
                ):
                    forgotten += 1
                else:
                    failed += 1
            except Exception:  # noqa: BLE001
                failed += 1
        lifecycle_removed = 0
        if self.lifecycle_store is not None:
            if hasattr(self.lifecycle_store, "delete_all_user_state"):
                lifecycle_removed = self.lifecycle_store.delete_all_user_state(user_id)
        try:
            await self._invalidate_user_query_cache(user_id)
        except Exception:  # noqa: BLE001
            pass
        return {
            "user_id": user_id,
            "memories_forgotten": forgotten,
            "memories_failed": failed,
            "lifecycle_rows_removed": lifecycle_removed,
        }

    def get_deletion_status(self, memory_id: str) -> Optional[dict[str, Any]]:
        """Return persistent staged-deletion progress for *memory_id*."""
        return self._get_deletion_workflows().status(memory_id)

    async def resume_deletion(
        self,
        memory_id: str,
        *,
        user_id: Optional[str] = None,
        purge_snapshots: bool = False,
    ) -> Optional[dict[str, Any]]:
        """Resume an interrupted staged deletion from the last completed stage."""
        workflows = self._get_deletion_workflows()
        state = workflows.status(memory_id)
        if state is None:
            return None
        owner = user_id or state.get("user_id")
        mode = DeletionMode(state.get("mode", DeletionMode.DELETION.value))
        reason = str(state.get("reason") or mode.value)
        memory_type = str(state.get("memory_type") or "fact")
        placeholder = Memory(
            id=memory_id,
            text="",
            user_id=owner or "unknown",
            session_id=state.get("session_id"),
            type=MemoryType(memory_type),
            metadata={},
        )
        collection = str(
            state.get("collection")
            or placeholder.collection_name(
                self.qdrant.collection_facts, self.qdrant.collection_prefs
            )
        )
        return await self._run_deletion_workflow(
            memory=placeholder,
            collection=collection,
            mode=mode,
            reason=reason,
            purge_snapshots=purge_snapshots,
            verify_text=False,
        )

    async def _run_deletion_workflow(
        self,
        *,
        memory: Memory,
        collection: str,
        mode: DeletionMode,
        reason: str,
        purge_snapshots: bool = False,
        verify_text: bool = True,
        active_operation_id: Optional[str] = None,
    ) -> dict[str, Any]:
        coordinator = getattr(self, "mutation_coordinator", None)
        workflows = self._get_deletion_workflows()
        owner = memory.user_id
        memory_id = memory.id

        async def stage_visibility() -> dict[str, Any]:
            tombstoned = bool(coordinator is not None and coordinator.is_tombstoned(memory_id))
            return {"tombstoned": tombstoned}

        async def stage_vector() -> dict[str, Any]:
            self.qdrant.delete(collection_name=collection, ids=[memory_id])
            return {"vector_deleted": True}

        async def stage_lexical() -> dict[str, Any]:
            self.retriever.remove_from_corpus([memory_id], collection, user_id=owner)
            scrubbed = (
                self.retriever.scrub_span_outbox(owner, memory_id, collection)
                if mode is DeletionMode.HARD_FORGET and owner
                else 0
            )
            await self._mark_bm25_dirty(owner)
            return {"lexical_removed": True, "span_outbox_scrubbed": int(scrubbed)}

        async def stage_lifecycle() -> dict[str, Any]:
            if self.truth_maintenance is not None:
                try:
                    self.truth_maintenance.forget_memory(memory_id, reason=f"memory_{reason}")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("TMS cleanup failed for memory %s: %s", memory_id, exc)
            try:
                self.feedback_manager.remove_memory(memory_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Feedback cleanup failed for memory %s: %s", memory_id, exc)
            self._delete_access_stat(memory_id)
            lifecycle_store = getattr(self, "lifecycle_store", None)
            if lifecycle_store is not None:
                try:
                    lifecycle_store.purge_memory_state(memory_id)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Lifecycle state purge failed for %s: %s", memory_id, exc)
            if self.graph is not None:
                try:
                    self.graph.remove_memory(memory_id)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Graph cleanup failed for %s: %s", memory_id, exc)
            try:
                lineage_result = self.invalidate_derived_memories(
                    owner,
                    memory_id,
                    delete_when_invalid=(mode is DeletionMode.HARD_FORGET),
                )
                for child_id, child_payload in lineage_result.get("updated_payloads", {}).items():
                    try:
                        await self._set_memory_cache(child_id, child_payload)
                    except Exception as exc:  # noqa: BLE001
                        logger.debug(
                            "Derived memory cache refresh failed for %s: %s", child_id, exc
                        )
                for child_id in lineage_result.get("deleted", []):
                    try:
                        await self._delete_memory_cache(str(child_id))
                    except Exception:  # noqa: BLE001
                        pass
                    if lifecycle_store is not None:
                        try:
                            lifecycle_store.purge_memory_state(str(child_id))
                        except Exception:  # noqa: BLE001
                            pass
                    for target in (
                        self.qdrant.collection_facts,
                        self.qdrant.collection_prefs,
                    ):
                        try:
                            self.retriever.remove_from_corpus(
                                [str(child_id)], target, user_id=owner
                            )
                        except Exception:  # noqa: BLE001
                            pass
                    if self.truth_maintenance is not None:
                        try:
                            self.truth_maintenance.forget_memory(
                                str(child_id), reason="derived_lineage_invalid"
                            )
                        except Exception:  # noqa: BLE001
                            pass
                    try:
                        self.feedback_manager.remove_memory(str(child_id))
                    except Exception:  # noqa: BLE001
                        pass
                self.scrub_provenance_references(owner, memory_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Provenance scrub failed for %s: %s", memory_id, exc)
            try:
                export_result = scrub_registered_exports(lifecycle_store, self, owner, memory_id)
            except Exception as exc:  # noqa: BLE001
                export_result = {"exports_scanned": 0, "records_removed": 0, "export_errors": 1}
                logger.warning("Export scrub failed for %s: %s", memory_id, exc)
            jobs_scrubbed = 0
            jobs_path = getattr(self, "_jobs_db_path", None)
            if jobs_path:
                try:
                    from hippocampai.jobs.queue import scrub_jobs_database

                    jobs_scrubbed = scrub_jobs_database(
                        jobs_path, memory_id, needle=memory.text or None
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Job payload scrub failed for %s: %s", memory_id, exc)
            callback_failures = 0
            for callback in list(getattr(self, "_artifact_cleanup_callbacks", [])):
                try:
                    callback(memory_id, memory, owner)
                except Exception as exc:  # noqa: BLE001
                    callback_failures += 1
                    logger.warning(
                        "Registered artifact cleanup failed for memory %s: %s",
                        memory_id,
                        exc,
                    )
            return {
                "artifacts_cleaned": True,
                "exports_scanned": int(export_result.get("exports_scanned", 0)),
                "export_records_removed": int(export_result.get("records_removed", 0)),
                "jobs_scrubbed": int(jobs_scrubbed),
                "callback_failures": int(callback_failures),
            }

        async def stage_mutations() -> dict[str, Any]:
            if coordinator is None:
                return {"scrubbed": True}
            counts = coordinator.store.scrub_memory(
                memory_id, owner, exclude_operation_id=active_operation_id
            )
            return {key: int(value) for key, value in counts.items()}

        async def stage_cache() -> dict[str, Any]:
            try:
                await self._delete_memory_cache(memory_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Cache cleanup failed for memory %s: %s", memory_id, exc)
            try:
                await self._invalidate_user_query_cache(owner)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Query cache cleanup failed for %s: %s", owner, exc)
            return {"cache_invalidated": True}

        async def stage_backups() -> dict[str, Any]:
            result: dict[str, Any] = {
                "immutable_backup_limitation": True,
                "external_export_limitation": True,
            }
            if purge_snapshots and mode is DeletionMode.HARD_FORGET:
                try:
                    snapshot_result = self.purge_snapshots()
                    result["snapshots_purged"] = len(snapshot_result.get("deleted", []))
                    result["snapshot_errors"] = len(snapshot_result.get("errors", []))
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError(f"Snapshot purge failed: {type(exc).__name__}") from exc
            return result

        async def stage_verify() -> dict[str, Any]:
            if coordinator is not None and not coordinator.is_tombstoned(memory_id):
                raise RuntimeError("Deletion tombstone is missing")
            getter = getattr(self.qdrant, "get", None)
            if callable(getter):
                if getter(collection, memory_id) is not None:
                    raise RuntimeError("Vector record still visible after deletion")
            if owner and not self.retriever.verify_span_deletion(owner, memory_id, collection):
                raise RuntimeError("Child-span deletion verification failed")
            if mode is DeletionMode.HARD_FORGET and verify_text and memory.text:
                if coordinator is not None:
                    refs = coordinator.store.find_content_references(
                        memory.text, memory_id=memory_id
                    )
                    if any(refs.values()):
                        raise RuntimeError(
                            "Durable mutation snapshots still contain forgotten text"
                        )
                lifecycle_store = getattr(self, "lifecycle_store", None)
                if lifecycle_store is not None and hasattr(
                    lifecycle_store, "find_content_references"
                ):
                    if (
                        lifecycle_store.find_content_references(
                            memory.text, user_id=owner, memory_id=memory_id
                        )
                        > 0
                    ):
                        raise RuntimeError("Lifecycle state still contains forgotten text")
            return {"verified": True}

        handlers = {
            "visibility_revoked": stage_visibility,
            "vector_deleted": stage_vector,
            "lexical_index_deleted": stage_lexical,
            "lifecycle_artifacts_cleaned": stage_lifecycle,
            "mutation_snapshots_scrubbed": stage_mutations,
            "cache_invalidated": stage_cache,
            "backup_implications_recorded": stage_backups,
            "verified": stage_verify,
        }
        backup_implications = {
            "immutable_backup_limitation": True,
            "external_export_limitation": True,
            "snapshots_purge_requested": bool(purge_snapshots and mode is DeletionMode.HARD_FORGET),
            "note": "Immutable backups and external exports are outside live-engine erasure",
        }
        return await workflows.run_async(
            memory_id,
            user_id=owner,
            mode=mode,
            handlers=handlers,
            metadata={
                "collection": collection,
                "session_id": memory.session_id,
                "reason": reason,
                "memory_type": memory.type.value
                if hasattr(memory.type, "value")
                else str(memory.type),
            },
            backup_implications=backup_implications,
        )

    async def soft_delete_memory(self, memory_id: str, user_id: str) -> bool:
        """Logically hide a memory while keeping its record restorable."""
        lock = await _memory_lock_manager.acquire(memory_id)
        try:
            memory = await self.get_memory(memory_id, track_access=False)
            if not memory or memory.user_id != user_id:
                return False
            coordinator = getattr(self, "mutation_coordinator", None)
            if coordinator is not None and coordinator.is_tombstoned(memory_id):
                return False
            collection = memory.collection_name(
                self.qdrant.collection_facts, self.qdrant.collection_prefs
            )
            if not self.qdrant.update(
                collection_name=collection,
                id=memory_id,
                payload={"is_deleted": True},
            ):
                return False
            await self._delete_memory_cache(memory_id)
            self.retriever.remove_from_corpus([memory_id], collection, user_id=user_id)
            await self._mark_bm25_dirty(user_id)
            await self._invalidate_user_query_cache(user_id)
            lifecycle_store = getattr(self, "lifecycle_store", None)
            record = {
                "memory_id": memory_id,
                "user_id": user_id,
                "mode": DeletionMode.LOGICAL.value,
                "reason": "logical_delete",
                "collection": collection,
                "deleted_at": datetime.now(timezone.utc).isoformat(),
            }
            if lifecycle_store is not None:
                lifecycle_store.put("deletion_visibility", memory_id, record, user_id=user_id)
            else:
                visibility = getattr(self, "_logical_deletions_fallback", None)
                if visibility is None:
                    visibility = {}
                    self._logical_deletions_fallback = visibility
                visibility[memory_id] = record
            return True
        finally:
            await _memory_lock_manager.release(memory_id, lock)

    async def restore_soft_deleted_memory(self, memory_id: str, user_id: str) -> bool:
        """Restore a logically deleted memory; hard-forgotten records stay blocked."""
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is not None and coordinator.is_tombstoned(memory_id):
            return False
        lock = await _memory_lock_manager.acquire(memory_id)
        try:
            lifecycle_store = getattr(self, "lifecycle_store", None)
            record = None
            if lifecycle_store is not None:
                record = lifecycle_store.get("deletion_visibility", memory_id)
            if record is None:
                fallback = getattr(self, "_logical_deletions_fallback", {})
                record = fallback.get(memory_id)
            if not record or record.get("user_id") != user_id:
                return False
            if record.get("mode") != DeletionMode.LOGICAL.value:
                return False
            collection = record.get("collection")
            point = self.qdrant.get(collection, memory_id) if collection else None
            if point is None:
                for candidate in (
                    self.qdrant.collection_facts,
                    self.qdrant.collection_prefs,
                ):
                    point = self.qdrant.get(candidate, memory_id)
                    if point is not None:
                        collection = candidate
                        break
            if point is None:
                return False
            if coordinator is not None and coordinator.is_tombstoned(memory_id):
                return False
            payload = point.get("payload") or {}
            if payload.get("user_id") != user_id:
                return False
            if not self.qdrant.update(
                collection_name=collection, id=memory_id, payload={"is_deleted": False}
            ):
                return False
            memory = Memory(**payload)
            memory.id = memory_id
            restored_payload = memory.model_dump(mode="json")
            restored_payload["is_deleted"] = False
            await self._set_memory_cache(memory_id, restored_payload)
            self.retriever.add_to_corpus(
                memory_id,
                memory.text,
                collection,
                user_id=user_id,
                payload=restored_payload,
            )
            await self._mark_bm25_dirty(user_id)
            await self._invalidate_user_query_cache(user_id)
            if lifecycle_store is not None:
                lifecycle_store.delete("deletion_visibility", memory_id)
            else:
                getattr(self, "_logical_deletions_fallback", {}).pop(memory_id, None)
            return True
        finally:
            await _memory_lock_manager.release(memory_id, lock)

    async def retract_memory(
        self, memory_id: str, user_id: str, reason: str = "retraction"
    ) -> bool:
        """Retract a belief/memory (hidden, tombstone-free, distinct from quarantine)."""
        lock = await _memory_lock_manager.acquire(memory_id)
        try:
            memory = await self.get_memory(memory_id, track_access=False)
            if not memory or memory.user_id != user_id:
                return False
            collection = memory.collection_name(
                self.qdrant.collection_facts, self.qdrant.collection_prefs
            )
            point = self.qdrant.get(collection, memory_id)
            if point is None:
                return False
            metadata = dict((point.get("payload") or {}).get("metadata") or {})
            metadata["retracted"] = True
            metadata["retraction_reason"] = reason
            if not self.qdrant.update(
                collection_name=collection,
                id=memory_id,
                payload={"metadata": metadata},
            ):
                return False
            await self._delete_memory_cache(memory_id)
            self.retriever.remove_from_corpus([memory_id], collection, user_id=user_id)
            await self._mark_bm25_dirty(user_id)
            await self._invalidate_user_query_cache(user_id)
            truth_maintenance = getattr(self, "truth_maintenance", None)
            if truth_maintenance is not None:
                try:
                    truth_maintenance.update_memory_belief(
                        memory_id,
                        text=memory.text,
                        confidence=memory.confidence,
                        user_id=user_id,
                        reason=f"memory_{reason}",
                    )
                    belief = truth_maintenance.get_belief_by_memory(memory_id)
                    if belief is not None:
                        truth_maintenance.revise_belief(
                            belief.belief_id, "retracted", reason=reason
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("TMS retraction failed for %s: %s", memory_id, exc)
            lifecycle_store = getattr(self, "lifecycle_store", None)
            record = {
                "memory_id": memory_id,
                "user_id": user_id,
                "mode": DeletionMode.RETRACTION.value,
                "reason": reason,
                "collection": collection,
                "retracted_at": datetime.now(timezone.utc).isoformat(),
            }
            if lifecycle_store is not None:
                lifecycle_store.put("deletion_visibility", memory_id, record, user_id=user_id)
            return True
        finally:
            await _memory_lock_manager.release(memory_id, lock)

    async def _invalidate_user_query_cache(self, user_id: str) -> int:
        """Delete tracked query-cache entries for a tenant (hard-forget cache cleanup)."""
        store = self.redis.store
        keys_key = f"hippocampai:query_cache_keys:{user_id}"
        try:
            keys = await store.smembers(keys_key)
        except Exception:  # noqa: BLE001
            keys = set()
        removed = 0
        for key in list(keys or []):
            try:
                if await store.delete(str(key)):
                    removed += 1
            except Exception:  # noqa: BLE001
                continue
        try:
            await store.delete(keys_key)
        except Exception:  # noqa: BLE001
            pass
        return removed

    def invalidate_derived_memories(
        self,
        owner: Optional[str],
        memory_id: str,
        *,
        delete_when_invalid: bool = False,
    ) -> dict[str, Any]:
        """Mark/delete derived memories whose evidence source changed or vanished."""
        if not owner or not memory_id:
            return {}
        from hippocampai.pipeline.lineage import invalidate_derived_memories

        try:
            index = self._get_provenance_index()
        except Exception:  # noqa: BLE001
            return {}
        return invalidate_derived_memories(
            index,
            owner,
            memory_id,
            collections=[self.qdrant.collection_facts, self.qdrant.collection_prefs],
            get_point=lambda collection, point_id: self.qdrant.get(collection, point_id),
            update_point=lambda collection, point_id, payload: bool(
                self.qdrant.update(collection_name=collection, id=point_id, payload=payload)
            ),
            delete_point=lambda collection, point_id: self.qdrant.delete(
                collection_name=collection, ids=[point_id]
            ),
            delete_when_invalid=delete_when_invalid,
            exempt_derived_ids=getattr(self, "_lineage_invalidation_exempt_ids", None),
        )

    def scrub_provenance_references(self, owner: Optional[str], memory_id: str) -> int:
        """Remove forgotten ID references using indexed reverse references."""
        if not owner:
            return 0
        from hippocampai.pipeline.provenance_tracker import ProvenanceTracker

        indexed = hasattr(self, "_provenance_index") or hasattr(self, "lifecycle_store")
        if indexed:
            index = self._get_provenance_index()
            removed = index.remove_memory(memory_id, owner)
            updated = 0
            for child_id in removed.get("children_to_scrub", []):
                for collection in [self.qdrant.collection_facts, self.qdrant.collection_prefs]:
                    point = self.qdrant.get(collection, child_id)
                    if not point:
                        continue
                    payload = dict(point.get("payload") or {})
                    metadata = dict(payload.get("metadata") or {})
                    if ProvenanceTracker.scrub_forgotten_references(metadata, [memory_id]):
                        payload["metadata"] = metadata
                        if self.qdrant.update(
                            collection_name=collection, id=child_id, payload=payload
                        ):
                            updated += 1
                    break
            return updated

        # Legacy fallback for callers constructed without lifecycle state.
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

    def rebuild_provenance_index(self, user_id: str) -> int:
        """Explicit one-time rebuild of reverse lineage references for legacy records."""

        index = self._get_provenance_index()
        rebuilt = 0
        for collection in [self.qdrant.collection_facts, self.qdrant.collection_prefs]:
            for point in self.qdrant.scroll_all(
                collection_name=collection, filters={"user_id": user_id}, page_size=1000
            ):
                payload = point.get("payload") or {}
                metadata = payload.get("metadata") or {}
                memory_id = str(point.get("id"))
                if memory_id and index.referenced_ids(memory_id, metadata):
                    index.record_memory(memory_id, user_id, metadata)
                    rebuilt += 1
        return rebuilt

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
        offset = max(0, int(offset))
        if limit <= 0:
            return []
        query_filter = dict(filters or {})
        include_quarantined = bool(query_filter.pop("include_quarantined", False))
        query_filter["user_id"] = user_id
        if memory_type:
            query_filter["type"] = memory_type
        wanted = limit + offset
        fetch_limit = max(wanted * 2, 32)
        memories: list[Memory] = []
        while True:
            candidates: list[Memory] = []
            for collection in [self.qdrant.collection_facts, self.qdrant.collection_prefs]:
                try:
                    results = self.qdrant.scroll(
                        collection_name=collection,
                        filters=query_filter,
                        limit=fetch_limit,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Error querying %s: %s", collection, exc)
                    continue
                for result in results:
                    payload = result["payload"]
                    memory = Memory(**payload)
                    if memory.user_id != user_id:
                        continue
                    if memory.metadata.get("retracted"):
                        continue
                    if not include_quarantined and memory.is_quarantined:
                        continue
                    if (
                        memory.metadata.get("lineage_invalid")
                        or memory.metadata.get("lineage_status") == "invalid"
                    ):
                        continue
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
                    candidates.append(memory)
            excluded = self._visibility_excluded_ids(user_id, [memory.id for memory in candidates])
            memories = [memory for memory in candidates if memory.id not in excluded]
            if len(memories) >= wanted or fetch_limit >= max(10000, wanted * 8):
                break
            fetch_limit *= 2
        memories.sort(key=lambda m: m.created_at, reverse=True)
        return memories[offset : offset + limit]

    async def batch_create_memories(
        self,
        memories: list[dict[str, Any]],
        check_duplicates: bool = True,
        *,
        idempotency_keys: Optional[list[Optional[str]]] = None,
        operation_ids: Optional[list[Optional[str]]] = None,
        batch_id: Optional[str] = None,
        continue_on_error: bool = False,
    ) -> list[Memory]:
        """Store non-duplicate memories using one precomputed embedding batch.

        When durable mutation coordination is configured, every item reserves
        its generation and is recorded in a durable batch progress row. Per-item
        idempotency keys (``idempotency_keys`` or item ``idempotency_key``) make
        retries safe. Item failures are explicit: by default any failure raises
        ``BatchPartialFailureError`` after recording successes/failures; pass
        ``continue_on_error=True`` to receive the successful subset. Detailed
        per-item outcomes are available via ``get_batch_status(batch_id)``.
        """
        result = await self._batch_create_detailed(
            memories,
            check_duplicates=check_duplicates,
            idempotency_keys=idempotency_keys,
            operation_ids=operation_ids,
            batch_id=batch_id,
            continue_on_error=continue_on_error,
        )
        if isinstance(result.get("_exception"), BatchPartialFailureError):
            raise result["_exception"]
        return cast(list[Memory], result["memories"])

    async def batch_create_memories_detailed(
        self,
        memories: list[dict[str, Any]],
        check_duplicates: bool = True,
        *,
        idempotency_keys: Optional[list[Optional[str]]] = None,
        operation_ids: Optional[list[Optional[str]]] = None,
        batch_id: Optional[str] = None,
        continue_on_error: bool = True,
    ) -> dict[str, Any]:
        """Batch create with explicit per-item success/skip/failure details."""
        return await self._batch_create_detailed(
            memories,
            check_duplicates=check_duplicates,
            idempotency_keys=idempotency_keys,
            operation_ids=operation_ids,
            batch_id=batch_id,
            continue_on_error=continue_on_error,
        )

    def get_batch_status(self, batch_id: str) -> Optional[dict[str, Any]]:
        """Return durable batch progress (or the in-process fallback when no store)."""
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is not None:
            return coordinator.store.get_batch(batch_id)
        progress = getattr(self, "_batch_progress_fallback", {}).get(batch_id)
        return dict(progress) if progress is not None else None

    async def _batch_create_detailed(
        self,
        memories: list[dict[str, Any]],
        *,
        check_duplicates: bool,
        idempotency_keys: Optional[list[Optional[str]]] = None,
        operation_ids: Optional[list[Optional[str]]] = None,
        batch_id: Optional[str] = None,
        continue_on_error: bool = False,
    ) -> dict[str, Any]:
        if not memories:
            return {
                "batch_id": batch_id,
                "status": "completed",
                "memories": [],
                "created": 0,
                "skipped": 0,
                "failed": 0,
                "errors": [],
            }
        count = len(memories)
        if idempotency_keys is not None and len(idempotency_keys) != count:
            raise ValueError("idempotency_keys must match the number of memories")
        if operation_ids is not None and len(operation_ids) != count:
            raise ValueError("operation_ids must match the number of memories")

        batch_id = batch_id or f"batch-{uuid.uuid4().hex}"
        coordinator = getattr(self, "mutation_coordinator", None)
        memory_objects: list[Memory] = []
        keys: list[Optional[str]] = []
        op_ids: list[Optional[str]] = []
        request_digests: list[str] = []
        for idx, mem_data in enumerate(memories):
            mem_kwargs: dict[str, Any] = {
                "text": mem_data["text"],
                "user_id": mem_data["user_id"],
                "type": MemoryType(mem_data.get("type", "fact")),
                "tags": mem_data.get("tags", []),
                "metadata": mem_data.get("metadata", {}),
            }
            if "session_id" in mem_data:
                mem_kwargs["session_id"] = mem_data["session_id"]
            if "importance" in mem_data:
                mem_kwargs["importance"] = mem_data["importance"]
            memory = Memory(**mem_kwargs)
            if mem_data.get("ttl_days"):
                memory.expires_at = datetime.now(timezone.utc) + timedelta(
                    days=mem_data["ttl_days"]
                )
            memory.calculate_size_metrics()
            memory_objects.append(memory)
            key = (
                idempotency_keys[idx]
                if idempotency_keys is not None
                else mem_data.get("idempotency_key")
            )
            op_id = (
                operation_ids[idx] if operation_ids is not None else mem_data.get("operation_id")
            )
            keys.append(str(key) if key is not None else None)
            op_ids.append(str(op_id) if op_id is not None else None)
            canonical_item = {
                "text": mem_data.get("text"),
                "user_id": mem_data.get("user_id"),
                "session_id": mem_data.get("session_id"),
                "type": mem_data.get("type", "fact"),
                "importance": mem_data.get("importance"),
                "tags": mem_data.get("tags"),
                "metadata": mem_data.get("metadata"),
                "ttl_days": mem_data.get("ttl_days"),
            }
            request_digests.append(request_hash({"op": "batch_create", "item": canonical_item}))

        users = {memory.user_id for memory in memory_objects}
        batch_user = next(iter(users)) if len(users) == 1 else "mixed"
        if coordinator is not None:
            coordinator.store.create_batch(batch_id, batch_user, count)
        else:
            fallback = getattr(self, "_batch_progress_fallback", None)
            if fallback is None:
                fallback = {}
                self._batch_progress_fallback = fallback
            fallback[batch_id] = {
                "batch_id": batch_id,
                "user_id": batch_user,
                "status": "in_progress",
                "total": count,
                "completed": 0,
                "failed": 0,
                "skipped": 0,
                "results": [],
                "errors": [],
            }

        # Embed once for the whole batch; duplicate checks and writes reuse these vectors.
        vectors = self.embedder.encode([memory.text for memory in memory_objects])

        async with AsyncExitStack() as stack:
            locks = [
                await stack.enter_async_context(self.qdrant.write_lock(user_id))
                for user_id in sorted(users)
            ]
            outcome = await self._store_batch(
                memory_objects,
                vectors,
                check_duplicates,
                locks,
                idempotency_keys=keys,
                operation_ids=op_ids,
                request_digests=request_digests,
                batch_id=batch_id,
                continue_on_error=continue_on_error,
            )

        errors = cast(list[dict[str, Any]], outcome.get("errors", []))
        created_memories = cast(list[Memory], outcome["memories"])
        result: dict[str, Any] = {
            "batch_id": batch_id,
            "status": outcome.get("status", "completed"),
            "memories": created_memories,
            "created": outcome.get("created", len(created_memories)),
            "skipped": outcome.get("skipped", 0),
            "failed": outcome.get("failed", len(errors)),
            "errors": errors,
        }
        if outcome.get("exception") is not None:
            result["_exception"] = outcome["exception"]
        return result

    def _record_batch_progress(
        self,
        coordinator: Optional[MemoryMutationCoordinator],
        batch_id: str,
        *,
        completed_delta: int = 0,
        failed_delta: int = 0,
        skipped_delta: int = 0,
        add_result: Optional[dict[str, Any]] = None,
        add_error: Optional[dict[str, Any]] = None,
        status: Optional[str] = None,
    ) -> None:
        if coordinator is not None:
            try:
                coordinator.store.update_batch(
                    batch_id,
                    completed_delta=completed_delta,
                    failed_delta=failed_delta,
                    skipped_delta=skipped_delta,
                    add_result=add_result,
                    add_error=add_error,
                    status=status,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not update batch progress %s: %s", batch_id, exc)
            return
        fallback = getattr(self, "_batch_progress_fallback", {}).get(batch_id)
        if fallback is None:
            return
        fallback["completed"] += completed_delta
        fallback["failed"] += failed_delta
        fallback["skipped"] += skipped_delta
        if add_result:
            fallback["results"].append(add_result)
        if add_error:
            fallback["errors"].append(add_error)
        if status:
            fallback["status"] = status

    async def _store_batch(
        self,
        memory_objects: list[Memory],
        vectors: np.ndarray,
        check_duplicates: bool,
        locks: list[WriteLock],
        *,
        idempotency_keys: Optional[list[Optional[str]]] = None,
        operation_ids: Optional[list[Optional[str]]] = None,
        request_digests: Optional[list[str]] = None,
        batch_id: Optional[str] = None,
        continue_on_error: bool = False,
    ) -> dict[str, Any]:
        """Coordinated, idempotent batch store with explicit partial failures."""
        keys = list(idempotency_keys or [None] * len(memory_objects))
        op_ids = list(operation_ids or [None] * len(memory_objects))
        digests = list(request_digests or [])
        coordinator = getattr(self, "mutation_coordinator", None)
        lease_seconds = float(getattr(self, "mutation_lease_seconds", 60.0))
        owner_prefix = self._mutation_owner("batch")
        batch_id = batch_id or f"batch-{uuid.uuid4().hex}"
        vector_list = [np.asarray(v) for v in vectors]
        batch_duplicates: Optional[dict[str, tuple[str, list[str]]]] = None
        if check_duplicates and hasattr(self.deduplicator, "check_duplicates_batch"):
            try:
                batch_duplicates = self.deduplicator.check_duplicates_batch(
                    memory_objects, vector_list
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Batch duplicate detection fell back to per-item: %s", exc)
                batch_duplicates = None
        for lock in locks:
            lock.ensure_held()

        created: list[Memory] = []
        already_completed: list[Memory] = []
        pending_writes: list[dict[str, Any]] = []
        skipped_count = 0
        failed_count = 0
        errors: list[dict[str, Any]] = []
        seen_identity: dict[str, Memory] = {}
        # Process in deterministic order; every item records durable progress.
        for index, (memory, vector, key, op_id) in enumerate(
            zip(memory_objects, vector_list, keys, op_ids)
        ):
            request_digest = (
                digests[index]
                if index < len(digests)
                else request_hash(
                    {
                        "op": "batch_create",
                        "item": memory.model_dump(
                            mode="json", exclude={"id", "created_at", "updated_at"}
                        ),
                    }
                )
            )
            owner = f"{owner_prefix}:{index}"
            # 0. Per-item idempotency takes precedence over duplicate detection so
            # a retried request replays its original durable operation.
            if coordinator is not None and key is not None:
                existing_record = coordinator.store.get_operation_by_idempotency(
                    memory.user_id, key
                )
                if existing_record is not None:
                    if existing_record.request_hash != request_digest:
                        failed_count += 1
                        error = {
                            "index": index,
                            "memory_id": existing_record.memory_id,
                            "error_type": "IdempotencyConflictError",
                            "error": "Idempotency key was reused with a different request payload",
                        }
                        errors.append(error)
                        self._record_batch_progress(
                            coordinator,
                            batch_id,
                            failed_delta=1,
                            add_error=error,
                            add_result={
                                "index": index,
                                "memory_id": existing_record.memory_id,
                                "status": "failed",
                            },
                        )
                        continue
                    if existing_record.status == "completed" and isinstance(
                        existing_record.result, dict
                    ):
                        try:
                            restored = Memory(**existing_record.result)
                        except Exception:
                            restored = memory
                        already_completed.append(restored)
                        self._record_batch_progress(
                            coordinator,
                            batch_id,
                            completed_delta=1,
                            add_result={
                                "index": index,
                                "memory_id": restored.id,
                                "status": "already_completed",
                            },
                        )
                        continue
                    if existing_record.status in {"stale", "compensated"}:
                        failed_count += 1
                        error = {
                            "index": index,
                            "memory_id": existing_record.memory_id,
                            "error_type": "StaleOperationError",
                            "error": f"operation_status_{existing_record.status}",
                        }
                        errors.append(error)
                        self._record_batch_progress(
                            coordinator,
                            batch_id,
                            failed_delta=1,
                            add_error=error,
                            add_result={
                                "index": index,
                                "memory_id": existing_record.memory_id,
                                "status": "stale",
                            },
                        )
                        continue
                    try:
                        claimed = self._claim_resumed_operation(coordinator, existing_record, owner)
                    except (OperationLeaseError, StaleOperationError) as exc:
                        failed_count += 1
                        error = {
                            "index": index,
                            "memory_id": existing_record.memory_id,
                            "error_type": type(exc).__name__,
                            "error": str(exc)[:300],
                        }
                        errors.append(error)
                        self._record_batch_progress(
                            coordinator,
                            batch_id,
                            failed_delta=1,
                            add_error=error,
                            add_result={
                                "index": index,
                                "memory_id": existing_record.memory_id,
                                "status": "failed",
                            },
                        )
                        continue
                    memory.id = claimed.memory_id
                    pending_writes.append(
                        {
                            "index": index,
                            "memory": memory,
                            "vector": vector,
                            "owner": claimed.lease_owner or owner,
                            "durable_id": claimed.operation_id,
                            "fencing_token": claimed.fencing_token,
                        }
                    )
                    continue

            # 1. Within-batch exact duplicates consume a result slot only once.
            if check_duplicates and memory.expires_at is None:
                snapshot = memory.model_dump(mode="json")
                identity_fields = {
                    field: snapshot.get(field)
                    for field in (
                        "text",
                        "user_id",
                        "type",
                        "session_id",
                        "agent_id",
                        "run_id",
                        "visibility",
                        "tags",
                        "metadata",
                        "importance",
                    )
                }
                identity_key = hashlib.sha256(
                    json.dumps(identity_fields, sort_keys=True, default=str).encode()
                ).hexdigest()
                first = seen_identity.get(identity_key)
                if first is not None:
                    skipped_count += 1
                    self._record_batch_progress(
                        coordinator,
                        batch_id,
                        skipped_delta=1,
                        add_result={
                            "index": index,
                            "memory_id": first.id,
                            "status": "skipped_duplicate_in_batch",
                        },
                    )
                    if key is not None and coordinator is not None:
                        owner = f"{owner_prefix}:duplicate:{index}"
                        try:
                            rec, _ = coordinator.begin(
                                user_id=memory.user_id,
                                memory_id=memory.id,
                                operation="create",
                                payload={
                                    "memory": memory.model_dump(mode="json"),
                                    "collection": memory.collection_name(
                                        self.qdrant.collection_facts,
                                        self.qdrant.collection_prefs,
                                    ),
                                },
                                idempotency_key=key,
                                operation_id=op_id,
                                request_digest=request_digest,
                                claim_owner=owner,
                                lease_seconds=lease_seconds,
                                batch_id=batch_id,
                            )
                            coordinator.complete(
                                rec.operation_id,
                                result=first.model_dump(mode="json"),
                                fencing_token=rec.fencing_token,
                                owner=owner,
                            )
                        except StaleOperationError:
                            pass
                    continue
                seen_identity[identity_key] = memory

            # 2. Persisted exact duplicate check reuses the precomputed vector.
            duplicate_of: Optional[Memory] = None
            if check_duplicates:
                if batch_duplicates is not None:
                    action, duplicate_ids = batch_duplicates.get(memory.id, ("store", []))
                else:
                    try:
                        action, duplicate_ids = self.deduplicator.check_duplicate(
                            memory, memory.user_id, vector=vector
                        )
                    except Exception as exc:  # noqa: BLE001
                        action, duplicate_ids = "store", []
                        logger.debug("Batch duplicate check failed for %s: %s", memory.id, exc)
                if action in ("skip", "update") and duplicate_ids:
                    candidate_id = duplicate_ids[0]
                    if coordinator is not None and coordinator.is_tombstoned(candidate_id):
                        duplicate_of = None
                    else:
                        existing_memory = await self.get_memory(candidate_id, track_access=False)
                        if existing_memory is not None and same_memory_identity(
                            memory, existing_memory.model_dump(mode="json")
                        ):
                            duplicate_of = existing_memory
            if duplicate_of is not None:
                skipped_count += 1
                self._record_batch_progress(
                    coordinator,
                    batch_id,
                    skipped_delta=1,
                    add_result={
                        "index": index,
                        "memory_id": duplicate_of.id,
                        "status": "skipped_duplicate_persisted",
                    },
                )
                if key is not None and coordinator is not None:
                    owner = f"{owner_prefix}:duplicate:{index}"
                    try:
                        rec, _ = coordinator.begin(
                            user_id=memory.user_id,
                            memory_id=memory.id,
                            operation="create",
                            payload={
                                "memory": memory.model_dump(mode="json"),
                                "collection": memory.collection_name(
                                    self.qdrant.collection_facts,
                                    self.qdrant.collection_prefs,
                                ),
                            },
                            idempotency_key=key,
                            operation_id=op_id,
                            request_digest=request_digest,
                            claim_owner=owner,
                            lease_seconds=lease_seconds,
                            batch_id=batch_id,
                        )
                        coordinator.complete(
                            rec.operation_id,
                            result=duplicate_of.model_dump(mode="json"),
                            fencing_token=rec.fencing_token,
                            owner=owner,
                        )
                    except StaleOperationError:
                        pass
                continue

            # 3. Reserve the item's generation and claim its operation lease.
            durable_id: Optional[str] = None
            fencing_token: Optional[int] = None
            if coordinator is not None:
                collection = memory.collection_name(
                    self.qdrant.collection_facts, self.qdrant.collection_prefs
                )
                payload = {
                    "memory": memory.model_dump(mode="json"),
                    "collection": collection,
                }
                try:
                    record, created_op = coordinator.begin(
                        user_id=memory.user_id,
                        memory_id=memory.id,
                        operation="create",
                        payload=payload,
                        idempotency_key=key,
                        operation_id=op_id,
                        request_digest=request_digest,
                        claim_owner=owner,
                        lease_seconds=lease_seconds,
                        batch_id=batch_id,
                    )
                except Exception as exc:  # noqa: BLE001
                    failed_count += 1
                    error = {
                        "index": index,
                        "memory_id": memory.id,
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:300],
                    }
                    errors.append(error)
                    self._record_batch_progress(
                        coordinator,
                        batch_id,
                        failed_delta=1,
                        add_error=error,
                        add_result={"index": index, "memory_id": memory.id, "status": "failed"},
                    )
                    continue
                durable_id = record.operation_id
                if not created_op:
                    if record.status == "completed" and isinstance(record.result, dict):
                        try:
                            restored = Memory(**record.result)
                        except Exception:
                            restored = memory
                        already_completed.append(restored)
                        self._record_batch_progress(
                            coordinator,
                            batch_id,
                            completed_delta=1,
                            add_result={
                                "index": index,
                                "memory_id": restored.id,
                                "status": "already_completed",
                            },
                        )
                        continue
                    if record.status in {"stale", "compensated"}:
                        failed_count += 1
                        error = {
                            "index": index,
                            "memory_id": memory.id,
                            "error_type": "StaleOperationError",
                            "error": f"operation_status_{record.status}",
                        }
                        errors.append(error)
                        self._record_batch_progress(
                            coordinator,
                            batch_id,
                            failed_delta=1,
                            add_error=error,
                            add_result={"index": index, "memory_id": memory.id, "status": "stale"},
                        )
                        continue
                    try:
                        claimed = self._claim_resumed_operation(coordinator, record, owner)
                    except (OperationLeaseError, StaleOperationError) as exc:
                        failed_count += 1
                        error = {
                            "index": index,
                            "memory_id": memory.id,
                            "error_type": type(exc).__name__,
                            "error": str(exc)[:300],
                        }
                        errors.append(error)
                        self._record_batch_progress(
                            coordinator,
                            batch_id,
                            failed_delta=1,
                            add_error=error,
                            add_result={"index": index, "memory_id": memory.id, "status": "failed"},
                        )
                        continue
                    durable_id = claimed.operation_id
                    owner = claimed.lease_owner or owner
                    fencing_token = claimed.fencing_token
                else:
                    fencing_token = record.fencing_token
                if coordinator.is_tombstoned(memory.id):
                    coordinator.store.compensate_operation(
                        record.operation_id, "tombstoned_before_batch_create"
                    )
                    failed_count += 1
                    error = {
                        "index": index,
                        "memory_id": memory.id,
                        "error_type": "TombstonedMemoryError",
                        "error": "tombstoned_before_batch_create",
                    }
                    errors.append(error)
                    self._record_batch_progress(
                        coordinator,
                        batch_id,
                        failed_delta=1,
                        add_error=error,
                        add_result={"index": index, "memory_id": memory.id, "status": "failed"},
                    )
                    continue
            pending_writes.append(
                {
                    "index": index,
                    "memory": memory,
                    "vector": vector,
                    "owner": owner,
                    "durable_id": durable_id,
                    "fencing_token": fencing_token,
                }
            )

        # 4. Bulk upsert per collection, falling back to per-item upserts so one
        # bad record does not fail unrelated items (explicit partial failure).
        by_collection: dict[str, list[dict[str, Any]]] = {}
        for item in pending_writes:
            memory = item["memory"]
            collection = memory.collection_name(
                self.qdrant.collection_facts, self.qdrant.collection_prefs
            )
            by_collection.setdefault(collection, []).append(item)

        for collection, items in by_collection.items():
            for lock in locks:
                lock.ensure_held()
            bulk_error: Optional[Exception] = None
            try:
                self.qdrant.bulk_upsert(
                    collection_name=collection,
                    ids=[item["memory"].id for item in items],
                    vectors=[item["vector"] for item in items],
                    payloads=[item["memory"].model_dump(mode="json") for item in items],
                )
            except Exception as exc:  # noqa: BLE001
                bulk_error = exc
            succeeded: list[dict[str, Any]] = []
            failed: list[tuple[dict[str, Any], Exception]] = []
            if bulk_error is None:
                succeeded = list(items)
            else:
                logger.warning(
                    "Batch bulk upsert failed for %s (%s); retrying %d item(s) individually",
                    collection,
                    type(bulk_error).__name__,
                    len(items),
                )
                for item in items:
                    try:
                        self.qdrant.upsert(
                            collection_name=collection,
                            id=item["memory"].id,
                            vector=item["vector"],
                            payload=item["memory"].model_dump(mode="json"),
                        )
                        succeeded.append(item)
                    except Exception as failure:  # noqa: BLE001
                        failed.append((item, failure))

            for item, failure_error in failed:
                memory = item["memory"]
                failed_count += 1
                error = {
                    "index": item["index"],
                    "memory_id": memory.id,
                    "error_type": type(failure_error).__name__,
                    "error": str(failure_error)[:300],
                }
                errors.append(error)
                if coordinator is not None and item["durable_id"] is not None:
                    try:
                        coordinator.fail(
                            item["durable_id"],
                            str(failure_error),
                            retryable=True,
                            fencing_token=item["fencing_token"],
                            owner=item["owner"],
                        )
                    except StaleOperationError:
                        pass
                self._record_batch_progress(
                    coordinator,
                    batch_id,
                    failed_delta=1,
                    add_error=error,
                    add_result={
                        "index": item["index"],
                        "memory_id": memory.id,
                        "status": "failed",
                    },
                )

            for item in succeeded:
                memory = item["memory"]
                if coordinator is not None and item["durable_id"] is not None:
                    try:
                        coordinator.complete(
                            item["durable_id"],
                            result=memory.model_dump(mode="json"),
                            mark_version={
                                "memory_id": memory.id,
                                "user_id": memory.user_id,
                                "collection": collection,
                                "create": True,
                                "deleted": False,
                            },
                            fencing_token=item["fencing_token"],
                            owner=item["owner"],
                        )
                    except StaleOperationError:
                        await self._restore_latest_committed(
                            memory.id, collection, memory.user_id, coordinator
                        )
                        failed_count += 1
                        error = {
                            "index": item["index"],
                            "memory_id": memory.id,
                            "error_type": "StaleOperationError",
                            "error": "stale_batch_complete",
                        }
                        errors.append(error)
                        self._record_batch_progress(
                            coordinator,
                            batch_id,
                            failed_delta=1,
                            add_error=error,
                            add_result={
                                "index": item["index"],
                                "memory_id": memory.id,
                                "status": "stale",
                            },
                        )
                        continue
                created.append(memory)
                self._record_batch_progress(
                    coordinator,
                    batch_id,
                    completed_delta=1,
                    add_result={
                        "index": item["index"],
                        "memory_id": memory.id,
                        "status": "created",
                    },
                )

        # 5. Cache + lexical index invalidation for created memories only.
        if created:
            try:
                await self.redis.batch_set_memories(
                    [(m.id, m.model_dump(mode="json")) for m in created]
                )
                for memory in created:
                    await self._write_cache_version(memory.id)
            except Exception as cache_exc:  # noqa: BLE001
                logger.warning("Batch cache update failed: %s", cache_exc)
            for user_id in {m.user_id for m in created}:
                try:
                    await self._mark_bm25_dirty(user_id)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Batch BM25 invalidation failed for %s: %s", user_id, exc)

        created.extend(already_completed)
        unique_created: dict[str, Memory] = {}
        for memory in created:
            unique_created.setdefault(memory.id, memory)
        created = list(unique_created.values())

        completed_total = len(created)
        status = (
            "completed"
            if failed_count == 0
            else ("partial" if completed_total or skipped_count else "failed")
        )
        self._record_batch_progress(coordinator, batch_id, status=status)
        exception: Optional[BatchPartialFailureError] = None
        if failed_count and not continue_on_error:
            exception = BatchPartialFailureError(batch_id, created, errors)

        logger.info(
            "Batch %s stored %d memories (skipped=%d, failed=%d) using precomputed embeddings",
            batch_id,
            len(created),
            skipped_count,
            failed_count,
        )
        return {
            "memories": created,
            "created": len(created),
            "skipped": skipped_count,
            "failed": failed_count,
            "errors": errors,
            "status": status,
            "exception": exception,
        }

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
        bm25_version_key = f"hippocampai:bm25_write_version:{user_id}"
        last_write_raw = await self._cache_get(bm25_version_key)
        try:
            cache_version = float(last_write_raw) if last_write_raw is not None else 0.0
        except (TypeError, ValueError):
            cache_version = 0.0
        durable_version = self._durable_write_version(user_id)
        local_version = float(self._local_bm25_version(user_id))
        last_write_version = max(cache_version, durable_version, local_version)
        cache_generation = self._durable_cache_generation()
        cache_key = self._generate_query_cache_key(
            query,
            user_id,
            session_id,
            k,
            filters,
            custom_weights,
            str(last_write_version),
            cache_generation,
        )

        cached_results = await self._cache_get(cache_key)
        if cached_results is not None:
            results = [RetrievalResult(**result) for result in cached_results]
            excluded_cached = self._visibility_excluded_ids(
                user_id, [result.memory.id for result in results]
            )
            if all(
                result.memory.user_id == user_id
                and result.memory.id not in excluded_cached
                and not result.memory.is_expired()
                and not result.memory.is_archived
                and not result.memory.metadata.get("retracted")
                and not result.memory.metadata.get("quarantined")
                and not result.memory.metadata.get("lineage_invalid")
                and result.memory.metadata.get("lineage_status") != "invalid"
                and (session_id is None or result.memory.session_id == session_id)
                for result in results
            ) and self._cached_recall_matches_live(results, user_id):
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

        profile_name = getattr(self.retriever, "profile", "balanced")
        search_mode = (
            SearchMode.GRAPH_HYBRID
            if profile_name == "deep"
            and getattr(self, "enable_graph_retrieval", False)
            and self.retriever.graph_retriever is not None
            else SearchMode.HYBRID
        )
        visibility_filter = lambda pairs: self._visibility_excluded_ids(  # noqa: E731
            user_id, [doc_id for doc_id, _payload in pairs]
        )
        results = await asyncio.to_thread(
            self.retriever.retrieve,
            query=query,
            user_id=user_id,
            session_id=session_id,
            k=k,
            filters=filters,
            weight_overrides=custom_weights,
            search_mode=search_mode,
            enable_reranking=getattr(self, "enable_reranking", True),
            visibility_filter=visibility_filter,
        )

        # Cache the results and track the key per tenant for hard-forget invalidation.
        serialized_results = [result.model_dump(mode="json") for result in results]
        await self._cache_set(cache_key, serialized_results, ttl_seconds=self.query_cache_ttl)
        try:
            sadd = getattr(self.redis.store, "sadd", None)
            if callable(sadd):
                await sadd(f"hippocampai:query_cache_keys:{user_id}", cache_key)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not track query cache key for %s: %s", user_id, exc)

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
            duplicate_ids = [
                str(did) for did in (duplicate_ids or []) if str(did) != str(memory.id)
            ]

            if action in ["skip", "update"] and duplicate_ids:
                duplicates_found.append(
                    {"memory_id": memory.id, "action": action, "duplicates": duplicate_ids}
                )

                if not dry_run and action == "skip":
                    # Keep a canonical survivor: only delete this record when a
                    # distinct duplicate exists; never delete the self-match.
                    await self.delete_memory(memory.id, user_id=user_id)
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
                from hippocampai.pipeline.safeguards import AutonomousActionGuard

                guard_decision = AutonomousActionGuard().check_consolidation(similar_group)
                if not guard_decision.allowed:
                    skipped.append(
                        {"memory_ids": group_ids, "reason": guard_decision.reason}
                    )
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

                    # Delete originals only after merged record persists. The
                    # newly stored merged memory is a replacement, not a derived
                    # child of the sources being deleted in this transaction.
                    group_deleted = 0
                    exempt = getattr(self, "_lineage_invalidation_exempt_ids", None)
                    created_exempt = exempt is None
                    if exempt is None:
                        exempt = set()
                        self._lineage_invalidation_exempt_ids = exempt
                    exempt.add(stored.id)
                    try:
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
                    finally:
                        exempt.discard(stored.id)
                        if created_exempt and not exempt:
                            try:
                                delattr(self, "_lineage_invalidation_exempt_ids")
                            except AttributeError:
                                pass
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
        expired_count = 0
        now = datetime.now(timezone.utc)
        filters = {"user_id": user_id} if user_id else {}
        seen: set[str] = set()
        for collection in [self.qdrant.collection_facts, self.qdrant.collection_prefs]:
            if hasattr(self.qdrant, "scroll_all"):
                results = self.qdrant.scroll_all(
                    collection_name=collection, filters=filters, page_size=1000
                )
            else:
                results = self.qdrant.scroll(
                    collection_name=collection, filters=filters, limit=100000
                )
            for result in results:
                memory_id = str(result.get("id") or "")
                payload = result.get("payload") or {}
                if not memory_id or memory_id in seen:
                    continue
                seen.add(memory_id)
                metadata = payload.get("metadata") or {}
                if (
                    metadata.get("pinned")
                    or metadata.get("protected")
                    or metadata.get("legal_hold")
                    or metadata.get("retention_protected")
                    or payload.get("is_archived")
                    or payload.get("is_deleted")
                ):
                    continue
                try:
                    memory = Memory(**payload)
                except Exception:  # noqa: BLE001
                    continue
                if memory.user_id and user_id and memory.user_id != user_id:
                    continue
                if memory.expires_at and now > memory.expires_at:
                    try:
                        if await self.delete_memory(memory_id, reason="expired"):
                            expired_count += 1
                    except Exception as exc:  # noqa: BLE001
                        logger.error("Failed to expire memory %s: %s", memory_id, exc)

        logger.info(f"Expired {expired_count} memories")
        return expired_count

    async def reconcile_span_index(
        self, *, limit: int = 50, owner: Optional[str] = None
    ) -> dict[str, Any]:
        """Retry durable child-span index outbox operations (thread offloaded)."""
        retriever = getattr(self, "retriever", None)
        reconcile = getattr(retriever, "reconcile_span_index", None)
        if not callable(reconcile):
            return {"checked": 0, "unsupported": True}
        return await asyncio.to_thread(reconcile, limit=limit, owner=owner)

    def span_index_status(
        self, user_id: str, collection: Optional[str] = None
    ) -> dict[str, Any]:
        retriever = getattr(self, "retriever", None)
        status = getattr(retriever, "span_index_status", None)
        if not callable(status):
            return {"ready": True, "backend": "none"}
        return status(user_id, collection)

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
                    await self._set_memory_cache(memory.id, memory.model_dump(mode="json"))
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
                            "collection": payload.get("collection"),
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
                    await self._delete_memory_cache(record.memory_id)
                    await self._mark_bm25_dirty(record.user_id)
                    coordinator.complete(
                        record.operation_id,
                        result={"deleted": True, "memory_id": record.memory_id},
                        mark_version={
                            "memory_id": record.memory_id,
                            "user_id": record.user_id,
                            "collection": payload.get("collection"),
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
        """Record access/temperature in the lifecycle statistics repository only.

        This intentionally never writes a full memory snapshot back to Qdrant or
        the cache: concurrent text/trust/deletion/metadata updates and deletes
        must not be overwritten or resurrected by background read tracking.
        """
        try:
            coordinator = getattr(self, "mutation_coordinator", None)
            if coordinator is not None and coordinator.is_tombstoned(memory.id):
                return
            collection = memory.collection_name(
                self.qdrant.collection_facts, self.qdrant.collection_prefs
            )
            if self.qdrant.get(collection, memory.id) is None:
                return
            now = datetime.now(timezone.utc)
            created_at = memory.created_at
            if created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=timezone.utc)

            def _update(existing: Optional[dict[str, Any]]) -> dict[str, Any]:
                if existing is None:
                    access_count = max(1, int(memory.access_count or 0))
                    current_tier = None
                else:
                    try:
                        access_count = int(existing.get("access_count", 0)) + 1
                    except (TypeError, ValueError):
                        access_count = 1
                    current_tier = existing.get("tier")
                temperature = self.lifecycle_manager.calculate_temperature(
                    memory_id=memory.id,
                    created_at=created_at,
                    access_count=access_count,
                    last_access=now,
                    importance=memory.importance,
                )
                tier = current_tier or temperature.tier.value
                return {
                    "memory_id": memory.id,
                    "user_id": memory.user_id,
                    "access_count": access_count,
                    "last_access": now.isoformat(),
                    "tier": tier,
                    "recommended_tier": temperature.tier.value,
                    "temperature": temperature.temperature_score,
                    "lifecycle": temperature.model_dump(mode="json"),
                    "updated_at": now.isoformat(),
                }

            record = self._mutate_access_stat(memory.id, _update, user_id=memory.user_id)
            if coordinator is not None and coordinator.is_tombstoned(memory.id):
                self._delete_access_stat(memory.id)
                return
            # Persist only access metadata (never a full snapshot) so retention
            # policies/listing can honor min_access_count without risking
            # overwriting concurrent text/trust changes or resurrecting deletes.
            self.qdrant.update(
                collection_name=collection,
                id=memory.id,
                payload={
                    "access_count": int(record.get("access_count", 1)),
                    "last_accessed_at": str(record.get("last_access") or now.isoformat()),
                },
            )
            previous_tier = memory.metadata.get("lifecycle", {}).get("tier")
            if previous_tier:
                try:
                    current_tier = MemoryTier(previous_tier)
                    recommended = MemoryTier(record.get("recommended_tier", current_tier.value))
                    if self.lifecycle_manager.should_migrate(current_tier, recommended):
                        logger.info(
                            "Memory %s tier change: %s -> %s (temp: %.1f)",
                            memory.id,
                            current_tier.value,
                            recommended.value,
                            float(record.get("temperature", 0.0)),
                        )
                except ValueError:
                    pass
            logger.debug(
                "Updated memory %s access: count=%s, temp=%.1f",
                memory.id,
                record.get("access_count"),
                float(record.get("temperature", 0.0)),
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
        stat = self._read_access_stat(memory_id)
        access_count = memory.access_count
        last_access: Optional[datetime] = self._parse_access_datetime(
            memory.metadata.get("lifecycle", {}).get("last_tier_update")
        )
        if stat:
            try:
                access_count = max(access_count, int(stat.get("access_count", 0)))
            except (TypeError, ValueError):
                pass
            last_access = self._parse_access_datetime(stat.get("last_access")) or last_access

        temperature = self.lifecycle_manager.calculate_temperature(
            memory_id=memory.id,
            created_at=memory.created_at,
            access_count=access_count,
            last_access=last_access,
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
        await self._set_memory_cache(memory.id, memory_data)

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
            memory_data = await self._cache_get_memory(memory_id)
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
