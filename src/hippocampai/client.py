"""Main MemoryClient - public API."""

import hashlib
import json
import logging
import os
import socket
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Literal, Optional, cast
from uuid import uuid4

import numpy as np

from hippocampai.adapters.factory import create_llm
from hippocampai.adapters.llm_base import BaseLLM
from hippocampai.config import Config, get_config
from hippocampai.consistency import (
    DeletionMode,
    DeletionWorkflowStore,
    LifecycleStateStore,
    MemoryMutationCoordinator,
    ProvenanceReferenceIndex,
    request_hash,
)
from hippocampai.consistency.errors import StaleOperationError
from hippocampai.consistency.forgetting import scrub_registered_exports
from hippocampai.core.contracts import create_engine_repositories, resolve_lexical_db_path
from hippocampai.embed.embedder import get_embedder
from hippocampai.graph import RelationType
from hippocampai.graph.knowledge_graph import KnowledgeGraph
from hippocampai.hierarchy import attach_hierarchy_metadata, backfill_hierarchy_payloads
from hippocampai.models.agent import (
    Agent,
    AgentPermission,
    AgentRole,
    MemoryVisibility,
    PermissionType,
    Run,
)
from hippocampai.models.memory import Memory, MemoryType, RetrievalResult, is_active_payload
from hippocampai.models.search import SearchMode
from hippocampai.models.session import Session, SessionSearchResult, SessionStatus
from hippocampai.multiagent import MultiAgentManager
from hippocampai.pipeline.consolidate import MemoryConsolidator
from hippocampai.pipeline.conversation_memory import ConversationSummary, ConversationTurn
from hippocampai.pipeline.dedup import MemoryDeduplicator, same_memory_identity
from hippocampai.pipeline.entity_recognition import (
    Entity,
    EntityRecognizer,
    EntityRelationship,
    EntityType,
)
from hippocampai.pipeline.extractor import MemoryExtractor
from hippocampai.pipeline.fact_extraction import ExtractedFact, FactExtractionPipeline
from hippocampai.pipeline.importance import ImportanceScorer
from hippocampai.pipeline.insights import (
    BehaviorChange,
    HabitScore,
    InsightAnalyzer,
    Pattern,
    PreferenceDrift,
    Trend,
)
from hippocampai.pipeline.memory_merge import MergeCandidate, MergeResult
from hippocampai.pipeline.semantic_clustering import MemoryCluster, SemanticCategorizer
from hippocampai.pipeline.smart_updater import SmartMemoryUpdater
from hippocampai.pipeline.summarization import SessionSummary, Summarizer, SummaryStyle
from hippocampai.pipeline.temporal import ScheduledMemory, TemporalAnalyzer, Timeline, TimeRange
from hippocampai.retention.policies import RetentionPolicyManager
from hippocampai.retrieval.rerank import Reranker
from hippocampai.retrieval.retriever import HybridRetriever
from hippocampai.session import SessionManager
from hippocampai.storage import MemoryKVStore
from hippocampai.telemetry import LLMInvocation, MemoryTrace, OperationType, get_telemetry
from hippocampai.utils.context_injection import ContextInjector
from hippocampai.vector.qdrant_store import QdrantStore
from hippocampai.vector.write_lock import WriteLock, WriteLockError
from hippocampai.versioning import AuditEntry, ChangeType, MemoryVersionControl

if TYPE_CHECKING:
    from hippocampai.context.models import ContextPack
    from hippocampai.models.bitemporal import (
        BiTemporalFact,
        BiTemporalQueryResult,
    )
    from hippocampai.storage.bitemporal_store import BiTemporalStore

logger = logging.getLogger(__name__)


class MemoryOwnerConflictError(PermissionError):
    """A write to a caller-chosen memory id that belongs to another user, or to no known owner."""


PresetType = Literal["local", "cloud", "production", "development"]
_CACHE_CONTENT_FIELDS = (
    "text",
    "user_id",
    "session_id",
    "type",
    "importance",
    "confidence",
    "tags",
    "metadata",
    "expires_at",
)


def _canonical_cache_content(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _canonical_cache_content(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_cache_content(item) for item in value]
    if isinstance(value, set):
        return sorted(
            (_canonical_cache_content(item) for item in value),
            key=lambda item: json.dumps(item, sort_keys=True, default=str),
        )
    if hasattr(value, "value") and not isinstance(value, (str, int, float, bool)):
        return _canonical_cache_content(getattr(value, "value"))
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).hex()
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _cache_content_version(data: dict[str, Any], fields: tuple[str, ...]) -> str:
    selected = {field: _canonical_cache_content(data.get(field)) for field in fields}
    encoded = json.dumps(
        selected, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _apply_config_overrides(
    config: Config,
    qdrant_url: Optional[str],
    qdrant_api_key: Optional[str],
    collection_facts: Optional[str],
    collection_prefs: Optional[str],
    embed_model: Optional[str],
    embed_quantized: Optional[bool],
    reranker_model: Optional[str],
    bm25_backend: Optional[str],
    llm_provider: Optional[str],
    llm_model: Optional[str],
    hnsw_M: Optional[int],
    ef_construction: Optional[int],
    ef_search: Optional[int],
    weights: Optional[dict[str, float]],
    half_lives: Optional[dict[str, int]],
    allow_cloud: Optional[bool],
) -> None:
    """Apply parameter overrides to config."""
    overrides = {
        "qdrant_url": qdrant_url,
        "qdrant_api_key": qdrant_api_key,
        "collection_facts": collection_facts,
        "collection_prefs": collection_prefs,
        "embed_model": embed_model,
        "reranker_model": reranker_model,
        "bm25_backend": bm25_backend,
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "hnsw_m": hnsw_M,
        "ef_construction": ef_construction,
        "ef_search": ef_search,
    }
    for attr, value in overrides.items():
        if value is not None:
            setattr(config, attr, value)

    if embed_quantized is not None:
        config.embed_quantized = embed_quantized
    if allow_cloud is not None:
        config.allow_cloud = allow_cloud
    if weights:
        config.weight_sim = weights.get("sim", config.weight_sim)
        config.weight_rerank = weights.get("rerank", config.weight_rerank)
        config.weight_recency = weights.get("recency", config.weight_recency)
        config.weight_importance = weights.get("importance", config.weight_importance)
    if half_lives:
        _hl_prefs = half_lives.get("preference", half_lives.get("goal", half_lives.get("habit")))
        if _hl_prefs is not None:
            config.half_life_prefs = _hl_prefs
        _hl_facts = half_lives.get("fact", half_lives.get("context"))
        if _hl_facts is not None:
            config.half_life_facts = _hl_facts
        if "event" in half_lives:
            config.half_life_events = half_lives["event"]
        if "procedural" in half_lives:
            config.half_life_procedural = half_lives["procedural"]
        if "prospective" in half_lives:
            config.half_life_prospective = half_lives["prospective"]


def _initialize_llm(config: Config) -> Optional[BaseLLM]:
    """Initialize the selected provider using the shared policy."""
    return create_llm(config)


class MemoryClient:
    """Production-ready memory client with hybrid retrieval."""

    def __init__(
        self,
        qdrant_url: Optional[str] = None,
        qdrant_api_key: Optional[str] = None,
        collection_facts: Optional[str] = None,
        collection_prefs: Optional[str] = None,
        embed_model: Optional[str] = None,
        embed_quantized: Optional[bool] = None,
        reranker_model: Optional[str] = None,
        bm25_backend: Optional[str] = None,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        hnsw_M: Optional[int] = None,
        ef_construction: Optional[int] = None,
        ef_search: Optional[int] = None,
        weights: Optional[dict[str, float]] = None,
        half_lives: Optional[dict[str, int]] = None,
        allow_cloud: Optional[bool] = None,
        config: Optional[Config] = None,
        enable_telemetry: Optional[bool] = None,
        user_auth: Optional[bool] = None,
        api_key: Optional[str] = None,
    ):
        """Initialize memory client.

        Args:
            user_auth: Whether to use authentication (None = auto-detect from env, False = local mode, True = remote mode)
            api_key: API key for authentication (if None, will check HIPPOCAMPAI_API_KEY env var)
        """
        self.config = (config or get_config()).model_copy(deep=True)
        if enable_telemetry is None:
            enable_telemetry = bool(getattr(self.config, "enable_telemetry", True))
        self.telemetry = get_telemetry(enabled=enable_telemetry)

        # Authentication setup
        import os

        self.user_auth = (
            user_auth
            if user_auth is not None
            else os.getenv("HIPPOCAMPAI_USER_AUTH", "false").lower() == "true"
        )
        self.api_key = api_key or os.getenv("HIPPOCAMPAI_API_KEY")

        if self.user_auth and not self.api_key:
            logger.warning(
                "user_auth=True but no API key provided. Set api_key parameter or HIPPOCAMPAI_API_KEY environment variable."
            )

        # Override config with params
        _apply_config_overrides(
            self.config,
            qdrant_url,
            qdrant_api_key,
            collection_facts,
            collection_prefs,
            embed_model,
            embed_quantized,
            reranker_model,
            bm25_backend,
            llm_provider,
            llm_model,
            hnsw_M,
            ef_construction,
            ef_search,
            weights,
            half_lives,
            allow_cloud,
        )

        # Initialize components
        self._query_result_cache: OrderedDict[str, tuple[float, list[Any]]] = OrderedDict()
        self._query_result_cache_lock = threading.RLock()
        self._query_result_cache_max = max(
            16, min(int(getattr(self.config, "local_cache_max_entries", 10000)), 2048)
        )
        self._query_result_cache_ttl = 60.0
        self.mutation_coordinator: Optional[MemoryMutationCoordinator] = None
        self.lifecycle_store: Optional[LifecycleStateStore] = None
        if getattr(self.config, "enable_mutation_coordination", True):
            try:
                mutation_store, lifecycle_store = create_engine_repositories(self.config)
                self.mutation_coordinator = MemoryMutationCoordinator(mutation_store)
                self.lifecycle_store = lifecycle_store
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Durable lifecycle state unavailable (db_type=%s, sqlite path %s): %s",
                    getattr(self.config, "db_type", "sqlite"),
                    self.config.sqlite_path,
                    type(exc).__name__,
                )
        self._deletion_workflows = DeletionWorkflowStore(self.lifecycle_store)
        self._provenance_index = ProvenanceReferenceIndex(self.lifecycle_store)

        self.qdrant = QdrantStore(
            url=self.config.qdrant_url,
            api_key=self.config.qdrant_api_key,
            collection_facts=self.config.collection_facts,
            collection_prefs=self.config.collection_prefs,
            dimension=self.config.embed_dimension,
            hnsw_m=self.config.hnsw_m,
            ef_construction=self.config.ef_construction,
            ef_search=self.config.ef_search,
        )

        if str(getattr(self.config, "embedding_provider", "local")).lower() in {
            "openai",
            "openai-compatible",
        }:
            from hippocampai.embed.embedder import create_embedder

            self.embedder = create_embedder(self.config)
        else:
            self.embedder = get_embedder(
                model_name=self.config.embed_model,
                batch_size=self.config.embed_batch_size,
                quantized=self.config.embed_quantized,
                dimension=self.config.embed_dimension,
                max_seq_length=getattr(self.config, "embed_max_seq_length", 512),
                device=getattr(self.config, "embed_device", None),
            )

        self.reranker = Reranker(
            model_name=self.config.reranker_model,
            cache_ttl=self.config.rerank_cache_ttl,
            batch_size=getattr(self.config, "rerank_batch_size", 32),
            concurrency=getattr(self.config, "rerank_concurrency", 1),
            device=getattr(self.config, "rerank_device", None),
            queue_timeout_ms=getattr(self.config, "rerank_queue_timeout_ms", 50.0),
            max_pair_tokens=getattr(self.config, "rerank_max_pair_tokens", 128),
            preload=bool(getattr(self.config, "rerank_preload", False)),
            backend=getattr(self.config, "rerank_backend", "torch"),
            int8=bool(getattr(self.config, "rerank_int8", False)),
            max_query_chars=int(getattr(self.config, "rerank_max_query_chars", 160)),
            fast_max_length=getattr(self.config, "rerank_fast_max_length", None),
        )

        lexical_db_path = resolve_lexical_db_path(self.config)
        from hippocampai.hierarchy.span_index import build_span_vector_index

        span_index = build_span_vector_index(self.config, self.qdrant, self.embedder)
        self.span_index = span_index

        self.retriever = HybridRetriever(
            qdrant_store=self.qdrant,
            embedder=self.embedder,
            reranker=self.reranker,
            top_k_qdrant=self.config.top_k_qdrant,
            top_k_final=self.config.top_k_final,
            rrf_k=self.config.rrf_k,
            weights=self.config.get_weights(),
            half_lives=self.config.get_half_lives(),
            max_per_session=self.config.retrieval_max_per_session,
            max_per_type=self.config.retrieval_max_per_type,
            rerank_max_candidates=self.config.rerank_max_candidates,
            balanced_rerank_max_candidates=getattr(
                self.config, "rerank_balanced_max_candidates", 20
            ),
            bm25_max_tenants=self.config.bm25_max_tenants,
            bm25_rebuild_page_size=self.config.bm25_rebuild_page_size,
            search_workers=self.config.retrieval_search_workers,
            bm25_backend=getattr(self.config, "bm25_backend", "auto"),
            bm25_max_bytes=getattr(self.config, "bm25_max_bytes", 64 * 1024 * 1024),
            bm25_max_documents=getattr(self.config, "bm25_max_documents", 200000),
            profile=getattr(self.config, "retrieval_profile", "balanced"),
            lexical_db_path=lexical_db_path,
            lexical_cache_kib=int(getattr(self.config, "lexical_cache_kib", 32768)),
            span_index=span_index,
            rerank_gating=bool(getattr(self.config, "rerank_gating", True)),
            rerank_exact_bypass=bool(getattr(self.config, "rerank_exact_bypass", True)),
            rerank_deadline_ms=float(getattr(self.config, "rerank_deadline_ms", 150.0)),
            rerank_queue_timeout_ms=float(
                getattr(self.config, "rerank_queue_timeout_ms", 50.0)
            ),
            rerank_max_pair_tokens=int(getattr(self.config, "rerank_max_pair_tokens", 256)),
            rerank_pre_confidence_threshold=getattr(
                self.config, "rerank_pre_confidence_threshold", None
            ),
            excerpt_max_chars=int(
                getattr(self.config, "retrieval_excerpt_max_chars", 1800)
            ),
            query_max_chars=int(getattr(self.config, "query_max_chars", 4096)),
            query_max_tokens=int(getattr(self.config, "query_max_tokens", 512)),
            multi_hop_max_subqueries=int(
                getattr(self.config, "multi_hop_max_subqueries", 3)
            ),
            multi_hop_entity_hop=bool(
                getattr(self.config, "multi_hop_entity_hop", True)
            ),
            multi_hop_temporal_expansion=bool(
                getattr(self.config, "multi_hop_temporal_expansion", False)
            ),
            session_neighbor_candidates=bool(
                getattr(self.config, "retrieval_session_neighbor_candidates", False)
            ),
            evidence_diversity_threshold=float(
                getattr(self.config, "evidence_diversity_threshold", 0.98)
            ),
            candidate_prune_limit=int(
                getattr(self.config, "retrieval_candidate_prune_limit", 0)
            ),
            adaptive_rerank_escalation=bool(
                getattr(self.config, "adaptive_rerank_escalation", True)
            ),
            rerank_escalation_candidates=int(
                getattr(self.config, "rerank_escalation_candidates", 12)
            ),
            rerank_escalation_max_candidates=int(
                getattr(self.config, "rerank_escalation_max_candidates", 32)
            ),
            facts_collection_weight=float(
                getattr(self.config, "retrieval_facts_weight", 1.0)
            ),
            prefs_collection_weight=float(
                getattr(self.config, "retrieval_prefs_weight", 1.0)
            ),
            span_sync_mode=str(
                getattr(self.config, "span_index_sync_mode", "background")
            ),
            span_sync_queue_size=int(
                getattr(self.config, "span_index_sync_queue_size", 64)
            ),
            span_sync_max_batches=int(
                getattr(self.config, "span_index_sync_max_batches", 2)
            ),
            span_sync_step_budget_ms=int(
                getattr(self.config, "span_index_sync_step_budget_ms", 500)
            ),
            span_sync_wait_timeout_ms=int(
                getattr(self.config, "span_index_sync_wait_timeout_ms", 0)
            ),
            span_query_max_parents=int(
                getattr(self.config, "span_index_query_max_parents", 24)
            ),
            span_query_max_spans_per_parent=int(
                getattr(self.config, "span_index_query_max_spans_per_parent", 4)
            ),
            span_query_min_score=float(
                getattr(self.config, "span_index_query_min_score", 0.0)
            ),
            # graph_retriever and feedback_manager are wired after their initialization below
        )
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is not None:
            self.retriever.configure_lexical_sync(coordinator.store)

        # LLM (optional)
        self.llm = _initialize_llm(self.config)

        # Pipeline
        self.extractor = MemoryExtractor(llm=self.llm, mode="hybrid")
        self.deduplicator = MemoryDeduplicator(
            qdrant_store=self.qdrant, embedder=self.embedder, reranker=self.reranker
        )
        self.consolidator = MemoryConsolidator(llm=self.llm)
        self.scorer = ImportanceScorer(llm=self.llm)
        self.smart_updater = SmartMemoryUpdater(
            llm=self.llm, similarity_threshold=0.85, embedder=self.embedder
        )
        self.categorizer = SemanticCategorizer(llm=self.llm)
        self.temporal_analyzer = TemporalAnalyzer(llm=self.llm)  # Temporal reasoning
        self.insight_analyzer = InsightAnalyzer(llm=self.llm)  # Cross-session insights

        # Intelligence modules
        self.fact_extractor = FactExtractionPipeline(llm=self.llm)
        self.entity_recognizer = EntityRecognizer(llm=self.llm)
        self.summarizer = Summarizer(llm=self.llm)

        # Advanced Features
        self.graph = KnowledgeGraph()  # Enhanced with entity and fact support
        self.graph.register_dirty_callback(self._maybe_persist_graph)

        # Feature 3: Graph-Aware Retrieval
        if self.config.enable_graph_retrieval:
            from hippocampai.retrieval.graph_retriever import GraphRetriever

            self.graph_retriever: Optional["GraphRetriever"] = GraphRetriever(
                graph=self.graph,
                entity_recognizer=self.entity_recognizer,
                max_depth=self.config.graph_retrieval_max_depth,
            )
            self.retriever.graph_retriever = self.graph_retriever
        else:
            self.graph_retriever = None

        # Feature 1: Memory Relevance Feedback
        from hippocampai.feedback.feedback_manager import FeedbackManager

        self.feedback_manager = FeedbackManager(
            feedback_window_days=self.config.feedback_window_days,
            state_store=getattr(self, "lifecycle_store", None),
        )

        def _feedback_memory_valid(memory_id: str, user_id: str) -> bool:
            coordinator = getattr(self, "mutation_coordinator", None)
            if coordinator is not None and coordinator.is_tombstoned(memory_id):
                return False
            for collection in (self.config.collection_facts, self.config.collection_prefs):
                point = self.qdrant.get(collection, memory_id)
                if not point:
                    continue
                payload = point.get("payload") or {}
                if payload.get("user_id") != user_id:
                    return False
                if not is_active_payload(payload):
                    return False
                return True
            return False

        self.feedback_manager.set_memory_validator(_feedback_memory_valid)
        self.retriever.feedback_manager = self.feedback_manager

        # Feature 2: Memory Triggers
        from hippocampai.triggers.trigger_manager import TriggerManager

        self.trigger_manager = TriggerManager(
            webhook_timeout=self.config.trigger_webhook_timeout,
        )

        # Feature 4: Procedural Memory
        from hippocampai.procedural.procedural_memory import ProceduralMemoryManager

        self.procedural = ProceduralMemoryManager(
            max_rules=self.config.procedural_rule_max_count,
            llm=self.llm if self.config.enable_procedural_memory else None,
        )

        # Feature 7: Prospective Memory
        from hippocampai.prospective.prospective_memory import ProspectiveMemoryManager

        self.prospective = ProspectiveMemoryManager(
            max_intents_per_user=self.config.prospective_max_intents_per_user,
            eval_interval_seconds=self.config.prospective_eval_interval_seconds,
            llm=self.llm if self.config.enable_prospective_memory else None,
        )

        # Feature 6: Embedding Model Migration
        from hippocampai.embed.migration import EmbeddingMigrationManager

        self.migration_manager = EmbeddingMigrationManager(
            qdrant_store=self.qdrant,
            embedder=self.embedder,
            config=self.config,
        )

        self.version_control = MemoryVersionControl()
        self.kv_store = MemoryKVStore(cache_ttl=300)  # 5 min cache
        self.retention_manager = RetentionPolicyManager(
            qdrant_store=self.qdrant,
            delete_callback=self.delete_memory,
            state_store=getattr(self, "lifecycle_store", None),
        )
        self.context_injector = ContextInjector()
        self.multiagent = MultiAgentManager()  # Multi-agent support

        # NEW: Conflict Resolution & Provenance Tracking
        from hippocampai.pipeline.conflict_resolution import (
            ConflictResolutionStrategy,
            MemoryConflictResolver,
        )
        from hippocampai.pipeline.provenance_tracker import ProvenanceTracker

        self.conflict_resolver = MemoryConflictResolver(
            embedder=self.embedder,
            llm=self.llm,
            default_strategy=ConflictResolutionStrategy.TEMPORAL,
            similarity_threshold=0.75,
            contradiction_threshold=0.85,
        )
        self.provenance_tracker = ProvenanceTracker(llm=self.llm)

        # Truth Maintenance System
        self.truth_maintenance: Optional["TruthMaintenanceSystem"] = None
        if self.config.enable_truth_maintenance and self.conflict_resolver:
            from hippocampai.pipeline.truth_maintenance import TruthMaintenanceSystem

            self.truth_maintenance = TruthMaintenanceSystem(
                conflict_resolver=self.conflict_resolver,
                config=self.config,
                state_store=getattr(self, "lifecycle_store", None),
            )

        # NEW: Memory Lifecycle Management
        from hippocampai.pipeline.memory_lifecycle import LifecycleConfig, MemoryLifecycleManager

        self.lifecycle_manager = MemoryLifecycleManager(config=LifecycleConfig())

        # NEW: Memory Health & Quality Monitoring
        from hippocampai.pipeline.memory_health import MemoryHealthMonitor
        from hippocampai.pipeline.memory_observability import MemoryObservabilityMonitor
        from hippocampai.pipeline.temporal_enhancement import EnhancedTemporalAnalyzer

        self.health_monitor = MemoryHealthMonitor(
            qdrant_store=self.qdrant,
            embedder=self.embedder,
            stale_threshold_days=180,
            near_duplicate_threshold=0.85,
            exact_duplicate_threshold=0.95,
        )
        self.enhanced_temporal = EnhancedTemporalAnalyzer(
            default_half_life_days=90,
            freshness_window_days=30,
        )
        self.observability = MemoryObservabilityMonitor(
            enable_profiling=enable_telemetry,
            slow_query_threshold_ms=1000.0,
            track_access_patterns=True,
        )

        # NEW: Conversation-Aware Memory & Merge Engine
        from hippocampai.pipeline.conversation_memory import ConversationMemoryManager
        from hippocampai.pipeline.memory_merge import MemoryMergeEngine

        self.conversation_manager = ConversationMemoryManager(
            llm=self.llm,
        )
        self.merge_engine = MemoryMergeEngine(
            similarity_threshold=0.85,
            auto_merge_threshold=0.7,
        )

        # NEW: Memory Operations
        from hippocampai.pipeline.memory_operations import MemoryOperations

        self.memory_ops = MemoryOperations()

        # NEW: Adaptive Learning Engine
        from hippocampai.pipeline.adaptive_learning import AdaptiveLearningEngine

        self.adaptive_learning = AdaptiveLearningEngine(
            access_history_limit=10000,
            pattern_analysis_window_days=30,
        )

        # Session Management
        self.session_manager = SessionManager(
            qdrant_store=self.qdrant,
            embedder=self.embedder,
            llm=self.llm,
            collection_name=getattr(self.config, "collection_sessions", "hippocampai_sessions"),
        )

        # Scheduler (optional)
        self.scheduler = None
        if enable_telemetry and self.config.enable_scheduler:
            from hippocampai.scheduler import MemoryScheduler

            self.scheduler = MemoryScheduler(client=self, config=self.config)

        logger.info("MemoryClient initialized with advanced features and session management")

    def _get_auth_headers(self) -> dict[str, str]:
        """Get authentication headers for API requests.

        Returns:
            Dict with authentication headers
        """
        headers: dict[str, str] = {}

        if not self.user_auth:
            headers["X-User-Auth"] = "false"
            return headers

        # Auth required
        if not self.api_key:
            # Fail fast to avoid sending misleading auth headers
            raise RuntimeError(
                "Authentication enabled but no API key provided. "
                "Set api_key or HIPPOCAMPAI_API_KEY."
            )

        headers["X-User-Auth"] = "true"
        headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @classmethod
    def from_preset(cls, preset: PresetType, **overrides: Any) -> "MemoryClient":
        """Create MemoryClient from preset configuration.

        Available presets:
        - "local": Ollama + local Qdrant (fully self-hosted)
        - "cloud": OpenAI + local Qdrant (cloud LLM, local vector DB)
        - "production": Optimized settings for production workloads
        - "development": Fast settings for development/testing
        """
        if preset == "local":
            config = Config(
                qdrant_url="http://localhost:6333",
                llm_provider="ollama",
                llm_model="qwen2.5:7b-instruct",
                embed_model="BAAI/bge-small-en-v1.5",
                allow_cloud=False,
            )
        elif preset == "cloud":
            config = Config(
                qdrant_url="http://localhost:6333",
                llm_provider="openai",
                llm_model="gpt-4o-mini",
                embed_model="BAAI/bge-small-en-v1.5",
                allow_cloud=True,
            )
        elif preset == "production":
            config = Config(
                qdrant_url="http://localhost:6333",
                hnsw_m=64,  # Higher quality
                ef_construction=512,
                ef_search=256,
                top_k_qdrant=500,  # More candidates
                top_k_final=50,
                weight_sim=0.50,
                weight_rerank=0.30,  # More emphasis on reranking
                weight_recency=0.10,
                weight_importance=0.10,
            )
        else:  # "development"
            config = Config(
                qdrant_url="http://localhost:6333",
                hnsw_m=16,  # Faster
                ef_construction=100,
                ef_search=50,
                top_k_qdrant=50,  # Fewer candidates
                top_k_final=10,
                embed_quantized=True,  # Faster embeddings
            )

        # Apply overrides
        for key, value in dict.items(overrides):
            if hasattr(config, key):
                setattr(config, key, value)

        return cls(config=config)

    # ============================================
    # REMEMBER HELPER METHODS
    # ============================================

    def _create_initial_memory(
        self,
        text: str,
        user_id: str,
        session_id: Optional[str],
        type: str,
        importance: Optional[float],
        tags: Optional[list[str]],
        ttl_days: Optional[int],
        agent_id: Optional[str],
        run_id: Optional[str],
        visibility: Optional[str],
        *,
        metadata: Optional[dict[str, Any]] = None,
        confidence: Optional[float] = None,
        created_at: Optional[datetime] = None,
        updated_at: Optional[datetime] = None,
        memory_id: Optional[str] = None,
    ) -> Memory:
        """Create and enrich initial memory object."""
        expires_at = None
        if ttl_days is not None:
            expires_at = datetime.now(timezone.utc) + timedelta(days=ttl_days)

        extra: dict[str, Any] = {}
        if metadata is not None:
            extra["metadata"] = dict(metadata)
        if confidence is not None:
            extra["confidence"] = confidence
        if created_at is not None:
            extra["created_at"] = created_at
        if updated_at is not None:
            extra["updated_at"] = updated_at
        if memory_id is not None:
            if not str(memory_id).strip():
                raise ValueError("memory_id must not be blank")
            extra["id"] = str(memory_id)

        memory = Memory(
            text=text,
            user_id=user_id,
            session_id=session_id,
            type=MemoryType(type),
            importance=(importance if importance is not None else self.scorer.score(text, type)),
            tags=list(tags or []),
            expires_at=expires_at,
            agent_id=agent_id,
            run_id=run_id,
            visibility=visibility or MemoryVisibility.PRIVATE.value,
            **extra,
        )

        # Auto-enrich with semantic categorization
        memory = self.categorizer.enrich_memory_with_categories(memory)
        from hippocampai.pipeline.quality import apply_poisoning_guard

        apply_poisoning_guard(memory)
        memory.calculate_size_metrics()
        attach_hierarchy_metadata(
            memory,
            content_policy={
                "dense_embedding_window_tokens": getattr(
                    self.config, "embed_max_seq_length", None
                ),
                "graph_extraction_max_chars": getattr(
                    self.config, "graph_extraction_max_chars", None
                ),
            },
        )
        return memory

    def _handle_smart_update(
        self,
        memory: Memory,
        trace_id: str,
        user_id: str,
    ) -> tuple[Memory, Optional[str]]:
        """Handle smart update with similar memories.

        Returns:
            Tuple of (possibly updated memory, action taken or None if should continue)
        """
        self.telemetry.add_event(trace_id, "smart_update_check", status="in_progress")
        existing_memories = self.get_memories(user_id, limit=100, raise_on_error=True)
        similar = self.categorizer.find_similar_memories(
            memory, existing_memories, similarity_threshold=0.85
        )

        if not similar:
            self.telemetry.add_event(trace_id, "smart_update_check", status="success", action="new")
            return memory, None

        existing_memory = similar[0][0]
        decision = self.smart_updater.should_update_memory(existing_memory, memory.text)

        self.telemetry.add_event(
            trace_id,
            "smart_update_check",
            status="success",
            action=decision.action,
            reason=decision.reason,
        )

        if decision.action == "skip":
            updated_existing = self.smart_updater.update_confidence(
                existing_memory, "reinforcement"
            )
            reinforced = self.update_memory(
                memory_id=existing_memory.id,
                confidence=updated_existing.confidence,
                raise_on_error=True,
            )
            if reinforced is None:  # deleted since it was listed, so store the new text
                return memory, None
            logger.info(f"Skipping similar memory: {decision.reason}")
            return reinforced, "skip"

        if decision.action in ("update", "merge") and decision.merged_memory:
            # Overwrite the existing record in place. If the write fails, the old
            # memory is still there.
            updated = self.update_memory(
                memory_id=existing_memory.id,
                text=decision.merged_memory.text,
                importance=decision.merged_memory.importance,
                tags=decision.merged_memory.tags,
                confidence=decision.merged_memory.confidence,
                raise_on_error=True,
            )
            if updated is None:  # deleted since it was listed, so store the new text
                return memory, None
            logger.info(f"Smart {decision.action} of existing memory: {decision.reason}")
            return updated, "update"

        return memory, None

    def write_lock(self, user_id: str) -> WriteLock:
        """Keep other writers, on any machine, from adding memories for a user.

        ``remember()`` takes this lock itself and it is not reentrant, so do not call
        ``remember()`` while holding it.
        """
        return self.qdrant.write_lock(user_id)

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

    def _ensure_write_barrier_open(self) -> None:
        """Fail writes while a coordinated backup/restore barrier is active."""
        coordinator = getattr(self, "mutation_coordinator", None)
        control = getattr(coordinator, "control_store", None) if coordinator is not None else None
        if control is None:
            control = getattr(self, "_write_barrier_control_store", None)
            if control is None:
                from hippocampai.consistency.control_store import ControlStore

                control = ControlStore.for_config(self.config)
                self._write_barrier_control_store = control
        control.ensure_writes_allowed()

    @staticmethod
    def _mutation_owner(prefix: str = "client") -> str:
        return f"{socket.gethostname()}:{os.getpid()}:{prefix}:{uuid4().hex[:12]}"

    def _visibility_excluded_ids(self, user_id: str, memory_ids: list[str]) -> set[str]:
        """Candidate-scoped tombstone + TMS visibility checks (no full history load)."""
        ids = [str(mid) for mid in memory_ids]
        if not ids:
            return set()
        excluded: set[str] = set()
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is not None:
            try:
                excluded |= coordinator.store.get_tombstoned_ids_among(ids, user_id)
            except Exception:  # noqa: BLE001
                pass
        truth = getattr(self, "truth_maintenance", None)
        if truth is not None:
            try:
                checker = getattr(truth, "get_inactive_ids_among", None)
                if callable(checker):
                    excluded |= checker(ids)
                else:
                    for memory_id in ids:
                        belief = truth.get_belief_by_memory(memory_id)
                        if belief is not None and belief.state.value != "active":
                            excluded.add(memory_id)
            except Exception:  # noqa: BLE001
                pass
        return excluded

    def reconcile_span_index(
        self, *, limit: int = 50, owner: Optional[str] = None
    ) -> dict[str, Any]:
        """Retry durable child-span index outbox operations."""
        retriever = getattr(self, "retriever", None)
        reconcile = getattr(retriever, "reconcile_span_index", None)
        if not callable(reconcile):
            return {"checked": 0, "unsupported": True}
        return reconcile(limit=limit, owner=owner)

    def span_index_status(
        self, user_id: str, collection: Optional[str] = None
    ) -> dict[str, Any]:
        """Return explicit child-span indexing readiness for a tenant/scope."""
        retriever = getattr(self, "retriever", None)
        status = getattr(retriever, "span_index_status", None)
        if not callable(status):
            return {"ready": True, "backend": "none"}
        return status(user_id, collection)

    def _restore_latest_committed_sync(
        self,
        memory_id: str,
        collection: str,
        owner: Optional[str],
        coordinator: MemoryMutationCoordinator,
    ) -> None:
        """Best-effort restoration of the last committed snapshot after a stale write."""
        try:
            latest = coordinator.restore_latest_committed(memory_id)
            if coordinator.is_tombstoned(memory_id) or (
                isinstance(latest, dict) and latest.get("deleted") is True
            ):
                self.qdrant.delete(collection_name=collection, ids=[memory_id])
                self.retriever.remove_from_corpus([memory_id], collection, user_id=owner)
                self.kv_store.delete_memory(memory_id)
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
                    restored.id,
                    restored.text,
                    collection,
                    user_id=restored.user_id,
                    payload=restored.model_dump(mode="json"),
                )
                self.kv_store.set_memory(restored.id, restored.model_dump(mode="json"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not restore committed snapshot for %s: %s", memory_id, exc)

    def _clear_recreated_collection_lexical(self) -> None:
        consume = getattr(self.qdrant, "consume_created_collections", None)
        retriever = getattr(self, "retriever", None)
        if not callable(consume) or retriever is None:
            return
        created = consume()
        if created and hasattr(retriever, "clear_recreated_collections"):
            retriever.clear_recreated_collections(created)

    # A fixed number of id lock keys, so the lock collection doesn't grow by one
    # point for every caller-chosen id.
    PRESERVED_ID_LOCK_BUCKETS = 256

    @classmethod
    def preserved_id_lock_key(cls, memory_id: str) -> str:
        """The lock key that guards writes to a caller-chosen memory id.

        Ids are bucketed into a fixed set of keys. Spellings of the same UUID share
        a bucket, since the canonical value is used.
        """
        try:
            value = uuid.UUID(str(memory_id)).int
        except ValueError:
            value = int.from_bytes(
                hashlib.sha256(str(memory_id).encode("utf-8")).digest()[:8], "big"
            )
        return f"import-preserved-id:{value % cls.PRESERVED_ID_LOCK_BUCKETS}"

    def _require_id_owner(
        self, memory_id: str, user_id: str, payload: Optional[dict[str, Any]] = None
    ) -> None:
        """Refuse a write to ``memory_id`` unless its stored point is ``user_id``'s.

        Reads the raw points, so deleted and retracted memories count. A point with
        no owner, or a lookup that fails, is refused too (fail closed). A missing
        point is fine. ``payload`` skips the read when the caller already has it.
        """
        payloads: list[dict[str, Any]] = []
        if payload is not None:
            payloads.append(payload)
        else:
            for collection in (self.config.collection_facts, self.config.collection_prefs):
                try:
                    point = self.qdrant.get(
                        collection_name=collection, id=memory_id, raise_on_error=True
                    )
                except Exception as e:
                    raise MemoryOwnerConflictError(
                        f"Could not check the owner of memory id {memory_id}: {e}"
                    ) from e
                if point:
                    payloads.append(point.get("payload") or {})
        for stored in payloads:
            owner = stored.get("user_id")
            if owner is None or str(owner) == "" or str(owner) != str(user_id):
                raise MemoryOwnerConflictError(
                    f"Memory id {memory_id} already belongs to another user or has no "
                    "known owner"
                )

    def _store_unless_duplicate(
        self,
        memory: Memory,
        trace_id: str,
        user_id: str,
        lock: WriteLock,
        vector: np.ndarray,
        id_lock: Optional[WriteLock] = None,
    ) -> tuple[Memory, Optional[str]]:
        """Store a new memory or return an exact, active same-scope duplicate.

        ``id_lock`` is given when the caller chose the memory id (import with
        preserved ids). The stored point's owner is then checked under both locks
        and the write refused if it belongs to another user or to no known owner.
        """
        self.telemetry.add_event(trace_id, "deduplication_check", status="in_progress")
        dedup_action, dup_ids = self.deduplicator.check_duplicate(memory, user_id, vector)
        self.telemetry.add_event(
            trace_id,
            "deduplication_check",
            status="success",
            action=dedup_action,
            duplicates=len(dup_ids),
        )
        if dedup_action in ("skip", "update") and dup_ids:
            existing = self.get_memory(dup_ids[0], raise_on_error=True)
            if existing is not None and same_memory_identity(
                memory, existing.model_dump(mode="json")
            ):
                self.telemetry.end_trace(
                    trace_id, status="skipped", result={"existing_id": existing.id}
                )
                return existing, None

        lock.ensure_held()
        if id_lock is not None:
            id_lock.ensure_held()
            self._require_id_owner(memory.id, str(memory.user_id))
        collection: str = memory.collection_name(
            self.config.collection_facts, self.config.collection_prefs
        )
        coordinator = getattr(self, "mutation_coordinator", None)
        durable_operation_id: Optional[str] = None
        mutation_owner = self._mutation_owner("remember")
        fencing_token: Optional[int] = None
        lease_seconds = float(
            getattr(getattr(self, "config", None), "mutation_lease_seconds", 60.0)
        )
        if coordinator is not None:
            coordinator.ensure_not_tombstoned(memory.id)
            payload = {
                "memory": memory.model_dump(mode="json"),
                "collection": collection,
            }
            record, _ = coordinator.begin(
                user_id=memory.user_id,
                memory_id=memory.id,
                operation="create",
                payload=payload,
                request_digest=request_hash({"op": "create", **payload}),
                claim_owner=mutation_owner,
                lease_seconds=lease_seconds,
            )
            durable_operation_id = record.operation_id
            fencing_token = record.fencing_token
        try:
            # Both locks must still be ours at the write itself.
            lock.ensure_held()
            if id_lock is not None:
                id_lock.ensure_held()
            collection = self._store_memory_in_qdrant(memory, trace_id, vector)
            self._clear_recreated_collection_lexical()
            self.retriever.add_to_corpus(
                memory.id,
                memory.text,
                collection,
                user_id=memory.user_id,
                payload=memory.model_dump(mode="json"),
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
                    result=memory.model_dump(mode="json"),
                    mark_version={
                        "memory_id": memory.id,
                        "user_id": memory.user_id,
                        "collection": collection,
                        "create": True,
                        "deleted": False,
                    },
                    fencing_token=fencing_token,
                    owner=mutation_owner,
                )
            except StaleOperationError:
                self._restore_latest_committed_sync(
                    memory.id, collection, memory.user_id, coordinator
                )
                raise
            self.retriever.finalize_lexical_write(memory.user_id)
        self._index_provenance_references(memory)
        return memory, collection

    def _store_memory_in_qdrant(self, memory: Memory, trace_id: str, vector: np.ndarray) -> str:
        """Store memory in Qdrant and return collection name."""
        collection: str = memory.collection_name(
            self.config.collection_facts, self.config.collection_prefs
        )

        self.telemetry.add_event(trace_id, "vector_store", status="in_progress")
        payload = memory.model_dump(mode="json")
        payload["embed_model"] = self.config.embed_model
        self.qdrant.upsert(
            collection_name=collection,
            id=memory.id,
            vector=vector,
            payload=payload,
        )
        self.telemetry.add_event(trace_id, "vector_store", status="success", collection=collection)

        logger.info(f"Stored memory: {memory.id}, type={memory.type}")
        return collection

    def _update_knowledge_graph(self, memory: Memory, vector: np.ndarray) -> None:
        """Extract entities, facts, and relationships and populate the KnowledgeGraph.

        This method is called after storing a memory in Qdrant. Failures here
        must not break the remember() flow.
        """
        try:
            # 1. Add memory node (with embedding for similarity-based relationship suggestion)
            metadata = {
                "node_type": "memory",
                "type": memory.type.value,
                "created_at": memory.created_at.isoformat(),
            }
            self.graph.add_memory(memory.id, memory.user_id, metadata, embedding=vector)

            max_graph_chars = int(
                getattr(self.config, "graph_extraction_max_chars", 2000) or 0
            )
            graph_text = memory.text[:max_graph_chars] if max_graph_chars > 0 else memory.text

            # 2. Extract and add entities
            entities = self.entity_recognizer.extract_entities(graph_text)
            for entity in entities:
                self.graph.add_entity(entity)
                self.graph.link_memory_to_entity(
                    memory.id, entity.entity_id, confidence=entity.confidence
                )

            # 3. Extract and add relationships between entities
            relationships = self.entity_recognizer.extract_relationships(graph_text, entities)
            for rel in relationships:
                self.graph.link_entities(rel)

            # 4. Extract and add facts
            facts = self.fact_extractor.extract_facts(graph_text, memory.id)
            for fact in facts:
                fact_id = f"fact_{hash(fact.fact) % 10**10}"
                self.graph.add_fact(fact, fact_id=fact_id)
                self.graph.link_memory_to_fact(memory.id, fact_id, confidence=fact.confidence)

            # 5. Link memory to topics via tags
            for tag in memory.tags:
                self.graph.link_memory_to_topic(memory.id, tag)

            # 6. Auto-persist if interval elapsed
            self._maybe_persist_graph()

            logger.debug(
                f"Knowledge graph updated for memory {memory.id}: "
                f"{len(entities)} entities, {len(relationships)} relationships, "
                f"{len(facts)} facts"
            )
        except Exception as e:
            logger.warning(f"Knowledge graph update failed for memory {memory.id}: {e}")

    def _maybe_persist_graph(self) -> None:
        """Persist the knowledge graph if the auto-save interval has elapsed."""
        import time

        now = time.time()
        if not hasattr(self, "_last_graph_save"):
            self._last_graph_save = 0.0

        if now - self._last_graph_save >= self.config.graph_auto_save_interval:
            try:
                from hippocampai.graph.graph_persistence import save

                save(self.graph, self.config.graph_persistence_path)
                self._last_graph_save = now
            except Exception as e:
                logger.warning(f"Graph persistence failed: {e}")

    def _apply_conflict_resolution(
        self,
        resolution: Any,
        conflict: Any,
        memory: Memory,
        user_id: str,
        resolution_strategy: str,
    ) -> Memory:
        """Apply a single conflict resolution and return updated memory."""
        if resolution.action in ["keep_first", "keep_second"]:
            for mem_id in resolution.deleted_memory_ids:
                self.delete_memory(mem_id, user_id)
                logger.info(f"Auto-resolve: Deleted conflicting memory {mem_id}")

            if memory.id in resolution.deleted_memory_ids and resolution.updated_memory:
                return resolution.updated_memory

        elif resolution.action == "merge" and resolution.updated_memory:
            self._apply_merge_resolution(resolution, memory, user_id, conflict, resolution_strategy)
            return resolution.updated_memory

        elif resolution.action in ["flag", "keep_both"]:
            self._flag_conflicting_memories(conflict)

        return memory

    def _apply_merge_resolution(
        self,
        resolution: Any,
        memory: Memory,
        user_id: str,
        conflict: Any,
        resolution_strategy: str,
    ) -> None:
        """Apply merge resolution for conflicting memories."""
        try:
            merged_collection = resolution.updated_memory.collection_name(
                self.config.collection_facts,
                self.config.collection_prefs,
            )
            merged_vector = self.embedder.encode_single(resolution.updated_memory.text)
            merged_payload = resolution.updated_memory.model_dump(mode="json")

            self.qdrant.upsert(
                collection_name=merged_collection,
                id=resolution.updated_memory.id,
                vector=merged_vector,
                payload=merged_payload,
            )

            for mem_id in resolution.deleted_memory_ids:
                self.delete_memory(mem_id, user_id)

            logger.info(
                f"Auto-resolve: Merged into memory {resolution.updated_memory.id}, "
                f"deleted {len(resolution.deleted_memory_ids)} memories"
            )

            self.provenance_tracker.track_merge(
                memory,
                [conflict.memory_1, conflict.memory_2],
                merge_strategy=resolution_strategy,
            )
        except Exception as merge_err:
            logger.error(f"Auto-resolve merge failed, originals preserved: {merge_err}")

    def _flag_conflicting_memories(self, conflict: Any) -> None:
        """Flag both memories for manual review."""
        if conflict.memory_1.metadata.get("has_conflict"):
            self.update_memory(conflict.memory_1.id, metadata=conflict.memory_1.metadata)
        if conflict.memory_2.metadata.get("has_conflict"):
            self.update_memory(conflict.memory_2.id, metadata=conflict.memory_2.metadata)
        logger.info(
            f"Auto-resolve: Flagged memories for review "
            f"({conflict.memory_1.id}, {conflict.memory_2.id})"
        )

    def _track_memory_creation(
        self,
        memory: Memory,
        user_id: str,
        session_id: Optional[str],
        tags: Optional[list[str]],
        auto_resolve_conflicts: bool,
        success: bool = True,
        error: Optional[str] = None,
    ) -> None:
        """Track memory creation event."""
        if not getattr(self.telemetry, "enabled", True):
            return
        try:
            from hippocampai.monitoring.memory_tracker import (
                MemoryEventSeverity,
                MemoryEventType,
                get_tracker,
            )

            tracker = get_tracker()
            tracker.track_event(
                memory_id=memory.id if success else "unknown",
                user_id=user_id,
                event_type=MemoryEventType.CREATED,
                severity=MemoryEventSeverity.INFO if success else MemoryEventSeverity.ERROR,
                metadata={
                    "type": memory.type.value if success else "",
                    "importance": memory.importance if success else 0,
                    "session_id": session_id,
                    "tags": tags or [],
                    "auto_resolved": auto_resolve_conflicts,
                },
                success=success,
                error_message=error,
            )
        except Exception as track_err:
            logger.warning(f"Failed to track memory creation: {track_err}")

    def _track_prometheus_metrics(self, memory: Memory) -> None:
        """Track Prometheus metrics for memory creation."""
        try:
            from hippocampai.monitoring.prometheus_metrics import (
                memories_created_total,
                memory_operations_total,
                memory_size_bytes,
            )

            memory_operations_total.labels(operation="create", status="success").inc()
            memories_created_total.labels(memory_type=memory.type.value).inc()
            memory_size_bytes.labels(memory_type=memory.type.value).observe(
                len(memory.text.encode("utf-8"))
            )
        except Exception as metrics_err:
            logger.warning(f"Failed to track Prometheus metrics: {metrics_err}")

    def remember(
        self,
        text: str,
        user_id: str,
        session_id: Optional[str] = None,
        type: str = "fact",
        importance: Optional[float] = None,
        tags: Optional[list[str]] = None,
        ttl_days: Optional[int] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        visibility: Optional[str] = None,
        auto_resolve_conflicts: bool = False,
        resolution_strategy: str = "temporal",
    ) -> Memory:
        """Store a memory. See ``_remember_record`` for full options."""
        return self._remember_record(
            text=text,
            user_id=user_id,
            session_id=session_id,
            type=type,
            importance=importance,
            tags=tags,
            ttl_days=ttl_days,
            agent_id=agent_id,
            run_id=run_id,
            visibility=visibility,
            auto_resolve_conflicts=auto_resolve_conflicts,
            resolution_strategy=resolution_strategy,
        )

    def _remember_record(
        self,
        text: str,
        user_id: str,
        session_id: Optional[str] = None,
        type: str = "fact",
        importance: Optional[float] = None,
        tags: Optional[list[str]] = None,
        ttl_days: Optional[int] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        visibility: Optional[str] = None,
        auto_resolve_conflicts: bool = False,
        resolution_strategy: str = "temporal",
        *,
        metadata: Optional[dict[str, Any]] = None,
        confidence: Optional[float] = None,
        created_at: Optional[datetime] = None,
        updated_at: Optional[datetime] = None,
        memory_id: Optional[str] = None,
    ) -> Memory:
        """
        Store a memory with optional automatic conflict resolution.

        The trailing keyword-only ``metadata``, ``confidence``, ``created_at``,
        ``updated_at`` and ``memory_id`` arguments are used by portable
        restore/import callers to preserve exported record fields.

        Args:
            text: Memory text content
            user_id: User identifier
            session_id: Optional session identifier
            type: Memory type (fact, preference, goal, habit, event, context)
            importance: Importance score (0-10), auto-calculated if None
            tags: Optional tags for categorization
            ttl_days: Time-to-live in days, None for no expiration
            agent_id: Optional agent identifier for multi-agent systems
            run_id: Optional run identifier
            visibility: Memory visibility (private, shared, public)
            auto_resolve_conflicts: If True, automatically detect and resolve conflicts (default: False)
            resolution_strategy: Strategy for auto-resolution - "temporal" (latest wins),
                                "confidence" (higher confidence wins), "importance" (higher importance wins),
                                "auto_merge" (LLM merges both), "keep_both" (flag both) (default: "temporal")

        Returns:
            Memory object (may be merged/updated if conflicts were auto-resolved)

        Example:
            >>> # Basic usage (no auto-resolve)
            >>> memory = client.remember("I love coffee", user_id="alice")

            >>> # With auto-resolve (Mem0-style)
            >>> memory = client.remember(
            ...     "I hate coffee now",
            ...     user_id="alice",
            ...     auto_resolve_conflicts=True,
            ...     resolution_strategy="temporal"  # Latest wins
            ... )

            >>> # Auto-merge to preserve history
            >>> memory = client.remember(
            ...     "I work at Facebook",
            ...     user_id="alice",
            ...     auto_resolve_conflicts=True,
            ...     resolution_strategy="auto_merge"  # Merges with existing
            ... )
        """
        max_text_chars = int(getattr(self.config, "max_memory_text_chars", 1_000_000))
        if not isinstance(text, str) or len(text) > max_text_chars:
            raise ValueError(
                f"Memory text exceeds configured maximum of {max_text_chars} characters"
            )
        self._ensure_write_barrier_open()
        trace_id = self.telemetry.start_trace(
            operation=OperationType.REMEMBER,
            user_id=user_id,
            session_id=session_id,
            memory_type=type,
            text_length=len(text),
        )

        try:
            # Create and enrich memory
            self.telemetry.add_event(trace_id, "semantic_enrichment", status="in_progress")
            memory = self._create_initial_memory(
                text,
                user_id,
                session_id,
                type,
                importance,
                tags,
                ttl_days,
                agent_id,
                run_id,
                visibility,
                metadata=metadata,
                confidence=confidence,
                created_at=created_at,
                updated_at=updated_at,
                memory_id=memory_id,
            )
            logger.info(f"Enrichment completed for text '{memory.text[:50]}'")
            self.telemetry.add_event(trace_id, "semantic_enrichment", status="success")
            self.telemetry.track_memory_size(memory.text_length, memory.token_count)

            # Encode the final enriched text once, outside the storage lease.
            self.telemetry.add_event(trace_id, "embedding", status="in_progress")
            vector = self.embedder.encode_single(memory.text)
            self.telemetry.add_event(trace_id, "embedding", status="success")
            with self.write_lock(user_id) as lock:
                if memory_id is None:
                    memory, collection = self._store_unless_duplicate(
                        memory, trace_id, user_id, lock, vector
                    )
                else:
                    # A caller-chosen id can already belong to someone else.
                    # Lock order everywhere: the owner's lock first, then the id's lock.
                    with self.write_lock(self.preserved_id_lock_key(memory.id)) as id_lock:
                        memory, collection = self._store_unless_duplicate(
                            memory, trace_id, user_id, lock, vector, id_lock=id_lock
                        )
            if collection is None:
                return memory

            # Update knowledge graph (real-time incremental)
            if self.config.enable_realtime_graph:
                self._update_knowledge_graph(memory, vector)

            # Auto-resolve conflicts if enabled
            if auto_resolve_conflicts:
                memory = self._auto_resolve_memory_conflicts(
                    memory, trace_id, user_id, resolution_strategy
                )

            # Evaluate belief in Truth Maintenance System
            if self.truth_maintenance:
                try:
                    self.truth_maintenance.evaluate_belief(
                        memory_id=memory.id,
                        text=text,
                        user_id=user_id,
                        confidence=importance / 10.0 if importance is not None else 0.5,
                        justification_type="direct_observation",
                    )
                except Exception as tms_err:
                    logger.warning(f"TMS belief evaluation failed: {tms_err}")

            self.telemetry.end_trace(
                trace_id,
                status="success",
                result={
                    "memory_id": memory.id,
                    "collection": collection,
                    "auto_resolved": auto_resolve_conflicts,
                },
            )

            # Track events and metrics
            self._track_memory_creation(memory, user_id, session_id, tags, auto_resolve_conflicts)
            self._track_prometheus_metrics(memory)

            # Evaluate triggers
            if self.config.enable_triggers:
                try:
                    from hippocampai.triggers.trigger_manager import TriggerEvent

                    self.trigger_manager.evaluate_triggers(
                        event=TriggerEvent.ON_REMEMBER,
                        memory_data=memory.model_dump(mode="json"),
                        user_id=user_id,
                    )
                except Exception as trigger_err:
                    logger.warning(f"Trigger evaluation failed: {trigger_err}")

            return memory
        except Exception as e:
            self.telemetry.end_trace(trace_id, status="error", result={"error": str(e)})
            self._track_memory_creation(
                Memory(text=text, user_id=user_id, type=MemoryType(type)),
                user_id,
                session_id,
                tags,
                auto_resolve_conflicts,
                success=False,
                error=str(e),
            )
            raise

    def _auto_resolve_memory_conflicts(
        self,
        memory: Memory,
        trace_id: str,
        user_id: str,
        resolution_strategy: str,
    ) -> Memory:
        """Auto-resolve conflicts for a newly stored memory."""
        self.telemetry.add_event(trace_id, "auto_conflict_resolution", status="in_progress")

        recalled_results = self.recall(query=memory.text, user_id=user_id, k=10)
        other_memories = [res.memory for res in recalled_results if res.memory.id != memory.id]

        conflicts = self.conflict_resolver.detect_conflicts(
            memory, other_memories, check_llm=(self.llm is not None)
        )

        if not conflicts:
            self.telemetry.add_event(
                trace_id, "auto_conflict_resolution", status="success", conflicts_found=0
            )
            return memory

        logger.info(
            f"Auto-resolve: Found {len(conflicts)} conflict(s) for memory {memory.id}, "
            f"using strategy '{resolution_strategy}'"
        )

        from hippocampai.pipeline.conflict_resolution import ConflictResolutionStrategy

        for conflict in conflicts:
            try:
                resolution = self.conflict_resolver.resolve_conflict(
                    conflict, strategy=ConflictResolutionStrategy(resolution_strategy)
                )
                memory = self._apply_conflict_resolution(
                    resolution, conflict, memory, user_id, resolution_strategy
                )
            except Exception as e:
                logger.error(f"Auto-resolve failed for conflict: {e}")

        self.telemetry.add_event(
            trace_id,
            "auto_conflict_resolution",
            status="success",
            conflicts_found=len(conflicts),
            strategy=resolution_strategy,
        )
        return memory

    def _sync_query_cache_key(
        self,
        query: str,
        user_id: str,
        session_id: Optional[str],
        k: int,
        filters: Optional[dict[str, Any]],
        durable_version: float,
        cache_generation: int = 0,
    ) -> Optional[str]:
        if durable_version <= 0:
            return None
        profile_name = getattr(self.retriever, "profile", "balanced")
        payload = {
            "query": query,
            "user_id": user_id,
            "session_id": session_id,
            "k": int(k),
            "filters": filters or {},
            "profile": profile_name,
            "enable_reranking": bool(getattr(self.config, "enable_reranking", True)),
            "weights": self.config.get_weights(),
            "version": durable_version,
            "cache_generation": int(cache_generation),
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
        ).hexdigest()
        return f"sync-query:{user_id}:{digest}"

    def _sync_query_cache_get(
        self, key: str, *, user_id: str
    ) -> Optional[list[RetrievalResult]]:
        now = time.monotonic()
        with self._query_result_cache_lock:
            entry = self._query_result_cache.get(key)
            if entry is None:
                return None
            expires_at, serialized_results = entry
            if expires_at <= now:
                self._query_result_cache.pop(key, None)
                return None
            self._query_result_cache.move_to_end(key)
        try:
            results = [RetrievalResult(**result) for result in serialized_results]
        except Exception:  # noqa: BLE001 - corrupt cache entry falls through
            with self._query_result_cache_lock:
                self._query_result_cache.pop(key, None)
            return None
        excluded = self._visibility_excluded_ids(
            user_id, [result.memory.id for result in results]
        )
        if not all(
            result.memory.user_id == user_id
            and result.memory.id not in excluded
            and not result.memory.is_expired()
            and not result.memory.is_archived
            and not result.memory.metadata.get("retracted")
            and not result.memory.metadata.get("quarantined")
            and not result.memory.metadata.get("lineage_invalid")
            and result.memory.metadata.get("lineage_status") != "invalid"
            for result in results
        ):
            with self._query_result_cache_lock:
                self._query_result_cache.pop(key, None)
            return None
        if not self._sync_query_cache_live_state_matches(results, user_id=user_id):
            with self._query_result_cache_lock:
                self._query_result_cache.pop(key, None)
            return None
        return results

    def _sync_query_cache_live_state_matches(
        self, results: list[RetrievalResult], *, user_id: str
    ) -> bool:
        """Re-validate cached hits against current durable Qdrant payload state.

        Write-version keys catch API mutations; this bounded live check also
        catches lifecycle/expiry payload changes made by maintenance paths or
        outside the coordinator so cached results never resurrect inactive
        memories.
        """
        qdrant = getattr(self, "qdrant", None)
        if qdrant is None or not results:
            return qdrant is not None and not results
        grouped: dict[str, list[str]] = {}
        for result in results:
            try:
                collection = result.memory.collection_name(
                    self.config.collection_facts, self.config.collection_prefs
                )
            except Exception:  # noqa: BLE001 - unvalidatable hit fails closed
                return False
            grouped.setdefault(collection, []).append(result.memory.id)
        live_payloads: dict[str, dict[str, Any]] = {}
        try:
            for collection, ids in grouped.items():
                points = qdrant.get_many(collection, ids)
                for point in points:
                    payload = point.get("payload")
                    point_id = str(point.get("id") or "")
                    if point_id and isinstance(payload, dict):
                        live_payloads[point_id] = payload
        except Exception:  # noqa: BLE001 - storage unavailable fails closed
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
                or "text" not in payload
            ):
                return False
            mem_type = memory.type.value if hasattr(memory.type, "value") else str(memory.type)
            if str(payload.get("type") or "fact") != mem_type:
                return False
            from hippocampai.utils.time import parse_iso_datetime

            live_updated = payload.get("updated_at")
            if live_updated is not None and parse_iso_datetime(
                str(live_updated)
            ) != memory.updated_at:
                return False
            live_expires = payload.get("expires_at")
            cached_expires = memory.expires_at
            if (live_expires is None) != (cached_expires is None):
                return False
            if live_expires is not None and parse_iso_datetime(
                str(live_expires)
            ) != parse_iso_datetime(str(cached_expires)):
                return False
            try:
                memory_dump = memory.model_dump(mode="json")
            except Exception:  # noqa: BLE001 - unvalidatable cached memory fails closed
                return False
            # Content version: compare all content-bearing fields present on the
            # live payload against the cached memory snapshot (independent of
            # updated_at timestamps, which out-of-band edits can omit/reuse).
            live_fields = tuple(
                field for field in _CACHE_CONTENT_FIELDS if field in payload
            )
            if live_fields and _cache_content_version(
                payload, live_fields
            ) != _cache_content_version(memory_dump, live_fields):
                return False
        return True

    def _sync_query_cache_set(
        self, key: str, results: list[RetrievalResult], *, version: float
    ) -> None:
        try:
            serialized_results = [result.model_dump(mode="json") for result in results]
        except Exception:  # noqa: BLE001 - uncacheable results are returned directly
            return
        expires_at = time.monotonic() + self._query_result_cache_ttl
        with self._query_result_cache_lock:
            self._query_result_cache[key] = (expires_at, serialized_results)
            self._query_result_cache.move_to_end(key)
            while len(self._query_result_cache) > self._query_result_cache_max:
                self._query_result_cache.popitem(last=False)

    def recall(
        self,
        query: str,
        user_id: str,
        session_id: Optional[str] = None,
        k: int = 5,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[RetrievalResult]:
        """Retrieve memories."""
        # Start telemetry trace
        trace_id = self.telemetry.start_trace(
            operation=OperationType.RECALL,
            user_id=user_id,
            session_id=session_id,
            query=query,
            k=k,
        )

        durable_version = 0.0
        cache_generation = 0
        query_cache_key: Optional[str] = None
        try:
            # Rebuild BM25 if needed (sync client is single-process; no Redis
            # version check required pass last_write_ts=0.0 so only None-check fires)
            coordinator = getattr(self, "mutation_coordinator", None)
            if coordinator is not None:
                try:
                    durable_version = float(coordinator.store.get_user_write_version(user_id))
                except Exception:  # noqa: BLE001
                    durable_version = 0.0
                control_store = getattr(coordinator, "control_store", None)
                if control_store is not None:
                    try:
                        cache_generation = int(control_store.get_cache_generation("query"))
                    except Exception:  # noqa: BLE001
                        cache_generation = 0
            query_cache_key = self._sync_query_cache_key(
                query,
                user_id,
                session_id,
                k,
                filters,
                durable_version,
                cache_generation,
            )
            if query_cache_key is not None:
                cached_results = self._sync_query_cache_get(query_cache_key, user_id=user_id)
                if cached_results is not None:
                    self.telemetry.end_trace(
                        trace_id,
                        status="success",
                        result={"count": len(cached_results), "k": k, "cache": "hit"},
                    )
                    return cached_results[:k]
            if self.retriever.needs_bm25_rebuild(user_id, durable_version):
                self.telemetry.add_event(trace_id, "bm25_rebuild", status="in_progress")
                self.retriever.rebuild_bm25(user_id, durable_version)
                self.telemetry.add_event(trace_id, "bm25_rebuild", status="success")

            self.telemetry.add_event(trace_id, "hybrid_retrieval", status="in_progress")
            profile_name = getattr(self.retriever, "profile", "balanced")
            search_mode = (
                SearchMode.GRAPH_HYBRID
                if profile_name == "deep"
                and self.config.enable_graph_retrieval
                and self.graph_retriever is not None
                else SearchMode.HYBRID
            )
            visibility_filter = lambda pairs: self._visibility_excluded_ids(  # noqa: E731
                user_id, [str(doc_id) for doc_id, _payload in pairs]
            )
            results = cast(
                list[Any],
                self.retriever.retrieve(
                    query=query,
                    user_id=user_id,
                    session_id=session_id,
                    k=k,
                    filters=filters,
                    search_mode=search_mode,
                    enable_reranking=getattr(self.config, "enable_reranking", True),
                    visibility_filter=visibility_filter,
                ),
            )[:k]
            self.telemetry.add_event(
                trace_id, "hybrid_retrieval", status="success", results_count=len(results)
            )

            logger.info(f"Retrieved {len(results)} memories for user {user_id}")
            self.telemetry.end_trace(
                trace_id, status="success", result={"count": len(results), "k": k}
            )

            # Track search event for each retrieved memory when telemetry is
            # enabled. Building a Pydantic event per result is measurable
            # per-query overhead in latency-sensitive retrieval.
            if getattr(self.telemetry, "enabled", True):
                try:
                    from hippocampai.monitoring.memory_tracker import (
                        MemoryEventSeverity,
                        MemoryEventType,
                        get_tracker,
                    )

                    tracker = get_tracker()
                    for rank, result in enumerate(results, start=1):
                        tracker.track_event(
                            memory_id=result.memory_id
                            if hasattr(result, "memory_id")
                            else str(result.id)
                            if hasattr(result, "id")
                            else "unknown",
                            user_id=user_id,
                            event_type=MemoryEventType.SEARCHED,
                            severity=MemoryEventSeverity.DEBUG,
                            metadata={
                                "query": query,
                                "score": result.score if hasattr(result, "score") else None,
                                "rank": rank,
                            },
                            success=True,
                        )
                except Exception as track_err:
                    logger.warning(f"Failed to track search events: {track_err}")

            # Track Prometheus metrics
            try:
                from hippocampai.monitoring.prometheus_metrics import (
                    search_requests_total,
                    search_results_count,
                )

                search_requests_total.labels(search_type="hybrid", status="success").inc()
                search_results_count.observe(len(results))
            except Exception as metrics_err:
                logger.warning(f"Failed to track Prometheus search metrics: {metrics_err}")

            # Evaluate prospective memory intents against this recall query
            if self.config.enable_prospective_memory:
                try:
                    triggered_intents = self.prospective.evaluate_context(
                        user_id=user_id,
                        context_text=query,
                    )
                    prospective_results: list[RetrievalResult] = []
                    for intent in triggered_intents:
                        prospective_memory = Memory(
                            text=f"[Prospective] {intent.intent_text}: {intent.action_description}",
                            user_id=user_id,
                            type=MemoryType.PROSPECTIVE,
                            importance=float(intent.priority),
                            tags=intent.tags,
                            metadata={"prospective_intent_id": intent.id},
                        )
                        prospective_results.append(
                            RetrievalResult(
                                memory=prospective_memory,
                                score=float(intent.priority) / 10.0,
                                breakdown={"source": "prospective"},
                            )
                        )
                    if prospective_results:
                        # Triggered reminders share the same top-k budget as memories.
                        results = sorted(
                            [*results, *prospective_results],
                            key=lambda item: item.score,
                            reverse=True,
                        )[:k]
                        logger.info(
                            "Prospective memory: %d intent(s) triggered for user %s",
                            len(prospective_results),
                            user_id,
                        )
                except Exception as prosp_err:
                    logger.warning(f"Prospective memory evaluation failed: {prosp_err}")

            if query_cache_key is not None and durable_version > 0:
                self._sync_query_cache_set(
                    query_cache_key, results, version=durable_version
                )
            return results
        except Exception as e:
            self.telemetry.end_trace(trace_id, status="error", result={"error": str(e)})
            raise

    def rate_recall(
        self,
        memory_id: str,
        user_id: str,
        feedback_type: str,
        query: str = "",
    ) -> dict[str, Any]:
        """Rate a recalled memory for relevance feedback.

        Args:
            memory_id: ID of the memory being rated.
            user_id: User providing feedback.
            feedback_type: One of "relevant", "not_relevant", "partially_relevant", "outdated".
            query: The query that produced this memory.

        Returns:
            Dict with memory_id, feedback_type, and score.
        """
        from hippocampai.feedback.feedback_manager import FeedbackType

        ft = FeedbackType(feedback_type)
        event = self.feedback_manager.record_feedback(
            memory_id=memory_id,
            user_id=user_id,
            feedback_type=ft,
            query=query,
        )
        with self._query_result_cache_lock:
            self._query_result_cache.clear()
        return {
            "memory_id": memory_id,
            "feedback_type": event.feedback_type.value,
            "score": event.score,
        }

    def extract_from_conversation(
        self, conversation: str, user_id: str, session_id: Optional[str] = None
    ) -> list[Memory]:
        """Extract memories from conversation."""
        # Start telemetry trace
        trace_id = self.telemetry.start_trace(
            operation=OperationType.EXTRACT,
            user_id=user_id,
            session_id=session_id,
            conversation_length=len(conversation),
        )

        try:
            self.telemetry.add_event(trace_id, "extraction", status="in_progress")
            memories: list[Memory] = self.extractor.extract(conversation, user_id, session_id)
            self.telemetry.add_event(
                trace_id, "extraction", status="success", extracted_count=len(memories)
            )

            # Store each
            stored_count = 0
            for mem in memories:
                self.remember(
                    text=mem.text,
                    user_id=mem.user_id,
                    session_id=mem.session_id,
                    type=mem.type.value,
                    importance=mem.importance,
                    tags=mem.tags,
                )
                stored_count += 1

            logger.info(f"Extracted and stored {stored_count} memories from conversation")
            self.telemetry.end_trace(
                trace_id,
                status="success",
                result={"extracted": len(memories), "stored": stored_count},
            )
            return memories
        except Exception as e:
            self.telemetry.end_trace(trace_id, status="error", result={"error": str(e)})
            raise

    # Telemetry Access Methods
    def get_telemetry_metrics(self) -> dict[str, Any]:
        """Get telemetry metrics summary."""
        metrics: dict[str, Any] = self.telemetry.get_metrics_summary()
        return metrics

    def get_recent_operations(
        self, limit: int = 10, operation: Optional[str] = None
    ) -> list[MemoryTrace]:
        """Get recent memory operations with traces."""
        from hippocampai.telemetry import OperationType

        op_type = OperationType(operation) if operation else None
        traces: list[MemoryTrace] = self.telemetry.get_recent_traces(limit=limit, operation=op_type)
        return traces

    def export_telemetry(self, trace_ids: Optional[list[str]] = None) -> list[dict]:
        """Export telemetry data for external analysis."""
        traces: list[dict] = self.telemetry.export_traces(trace_ids=trace_ids)
        return traces

    # LLM Usage Tracing Access Methods
    def get_llm_usage_summary(self, group_by: str = "provider") -> dict[str, dict[str, Any]]:
        """Aggregate LLM tokens/cost/retries/fallbacks by an attribution
        dimension, e.g. "workflow_id", "agent_id", "tool_name", "provider"."""
        summary: dict[str, dict[str, Any]] = self.telemetry.get_llm_usage_summary(group_by=group_by)
        return summary

    def get_recent_llm_invocations(self, limit: int = 10, **filters: Any) -> list[LLMInvocation]:
        """Get recent logical LLM invocations (each with its upstream
        attempts), optionally filtered by attribute (workflow_id, provider,
        status, ...)."""
        invocations: list[LLMInvocation] = self.telemetry.get_recent_llm_invocations(
            limit=limit, **filters
        )
        return invocations

    def export_llm_invocations(self, invocation_ids: Optional[list[str]] = None) -> list[dict]:
        """Export LLM invocations (with nested upstream attempts) for
        external analysis."""
        invocations: list[dict] = self.telemetry.export_llm_invocations(
            invocation_ids=invocation_ids
        )
        return invocations

    def export_telemetry_otlp(
        self,
        endpoint: Optional[str] = None,
        headers: Optional[dict[str, str]] = None,
        *,
        include_llm_invocations: bool = True,
        timeout: float = 10.0,
    ) -> Any:
        """Export memory traces (and LLM invocations) to an OTLP/HTTP endpoint."""
        from hippocampai.telemetry_export import export_otlp

        invocations = self.telemetry.export_llm_invocations() if include_llm_invocations else None
        return export_otlp(
            self.telemetry.export_traces(),
            invocations,
            endpoint=endpoint,
            headers=headers,
            timeout=timeout,
            service_version=getattr(self.config, "version", None)
            or getattr(self.config, "embed_model_version", None),
        )

    def export_metrics_otlp(
        self,
        endpoint: Optional[str] = None,
        headers: Optional[dict[str, str]] = None,
        *,
        timeout: float = 10.0,
    ) -> Any:
        """Export Prometheus metrics to an OTLP/HTTP metrics collector."""
        from hippocampai.monitoring.prometheus_metrics import generate_latest
        from hippocampai.telemetry_export import export_metrics_otlp

        try:
            metrics_text = generate_latest().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001 - prometheus_client unavailable
            metrics_text = ""
        return export_metrics_otlp(
            metrics_text,
            endpoint=endpoint,
            headers=headers,
            timeout=timeout,
            service_version=getattr(self.config, "version", None)
            or getattr(self.config, "embed_model_version", None),
        )

    def export_telemetry_langfuse(
        self,
        host: Optional[str] = None,
        public_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        *,
        include_llm_invocations: bool = True,
        timeout: float = 10.0,
    ) -> Any:
        """Export memory and LLM telemetry to Langfuse's OTLP endpoint."""
        from hippocampai.telemetry_export import export_langfuse

        invocations = self.telemetry.export_llm_invocations() if include_llm_invocations else None
        return export_langfuse(
            self.telemetry.export_traces(),
            invocations,
            host=host,
            public_key=public_key,
            secret_key=secret_key,
            timeout=timeout,
        )

    def get_memory_statistics(self, user_id: str) -> dict[str, Any]:
        """Get memory size and usage statistics for a user.

        Args:
            user_id: User ID to get statistics for

        Returns:
            Dictionary with memory statistics including size metrics
        """
        memories = self.get_memories(user_id, limit=10000)

        if not memories:
            return {
                "total_memories": 0,
                "total_characters": 0,
                "total_tokens": 0,
                "avg_memory_size_chars": 0,
                "avg_memory_size_tokens": 0,
                "largest_memory_chars": 0,
                "smallest_memory_chars": 0,
            }

        total_chars = sum(m.text_length for m in memories)
        total_tokens = sum(m.token_count for m in memories)
        char_sizes = [m.text_length for m in memories]

        return {
            "total_memories": len(memories),
            "total_characters": total_chars,
            "total_tokens": total_tokens,
            "avg_memory_size_chars": total_chars / len(memories),
            "avg_memory_size_tokens": total_tokens / len(memories),
            "largest_memory_chars": max(char_sizes),
            "smallest_memory_chars": min(char_sizes),
            "by_type": self._get_size_by_type(memories),
        }

    def _get_size_by_type(self, memories: list[Memory]) -> dict[str, dict[str, Any]]:
        """Get size statistics grouped by memory type."""
        by_type = {}
        for mem in memories:
            type_name = mem.type.value
            if type_name not in by_type:
                by_type[type_name] = {
                    "count": 0,
                    "total_chars": 0,
                    "total_tokens": 0,
                }
            by_type[type_name]["count"] += 1
            by_type[type_name]["total_chars"] += mem.text_length
            by_type[type_name]["total_tokens"] += mem.token_count

        # Calculate averages
        for type_name in by_type:
            count = by_type[type_name]["count"]
            by_type[type_name]["avg_chars"] = int(by_type[type_name]["total_chars"] / count)
            by_type[type_name]["avg_tokens"] = int(by_type[type_name]["total_tokens"] / count)

        return by_type

    def _find_memory_in_collections(
        self, memory_id: str, trace_id: str, raise_on_error: bool = False
    ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        """Find memory in collections and return (memory_data, collection_name)."""
        for coll in [self.config.collection_facts, self.config.collection_prefs]:
            self.telemetry.add_event(trace_id, f"fetch_from_{coll}", status="in_progress")
            memory_data = self.qdrant.get(coll, memory_id, raise_on_error=raise_on_error)
            if memory_data:
                self.telemetry.add_event(trace_id, f"fetch_from_{coll}", status="success")
                return memory_data, coll
            self.telemetry.add_event(trace_id, f"fetch_from_{coll}", status="not_found")
        return None, None

    def _apply_memory_updates(
        self,
        memory: Memory,
        text: Optional[str],
        importance: Optional[float],
        tags: Optional[list[str]],
        metadata: Optional[dict[str, Any]],
        expires_at: Optional[datetime],
        trace_id: str,
        confidence: Optional[float] = None,
        replace_metadata: bool = False,
    ) -> Optional[list[float]]:
        """Apply updates to memory and return new vector if text changed."""
        vector = None
        if text is not None:
            changed = text != memory.text
            memory.text = text
            memory.calculate_size_metrics()
            self.telemetry.track_memory_size(memory.text_length, memory.token_count)
            if changed:
                self.telemetry.add_event(trace_id, "re_embedding", status="in_progress")
                vector = self.embedder.encode_single(text)
                self.telemetry.add_event(trace_id, "re_embedding", status="success")

        if importance is not None:
            memory.importance = importance
        if tags is not None:
            memory.tags = tags
        if metadata is not None:
            if replace_metadata:
                memory.metadata = dict(metadata)
            else:
                memory.metadata.update(metadata)
        if expires_at is not None:
            memory.expires_at = expires_at
        if confidence is not None:
            memory.confidence = confidence

        memory.updated_at = datetime.now(timezone.utc)
        attach_hierarchy_metadata(
            memory,
            content_policy={
                "dense_embedding_window_tokens": getattr(
                    getattr(self, "config", None), "embed_max_seq_length", None
                ),
                "graph_extraction_max_chars": getattr(
                    getattr(self, "config", None), "graph_extraction_max_chars", None
                ),
            },
        )
        return vector.tolist() if vector is not None else None

    def _track_memory_update_event(
        self,
        memory_id: str,
        user_id: str,
        text: Optional[str],
        importance: Optional[float],
        tags: Optional[list[str]],
        metadata: Optional[dict[str, Any]],
        expires_at: Optional[datetime],
    ) -> None:
        """Track memory update event."""
        try:
            from hippocampai.monitoring.memory_tracker import (
                MemoryEventSeverity,
                MemoryEventType,
                get_tracker,
            )

            field_map = {
                "text": text,
                "importance": importance,
                "tags": tags,
                "metadata": metadata,
                "expires_at": expires_at,
            }
            updated_fields = [name for name, val in field_map.items() if val is not None]

            tracker = get_tracker()
            tracker.track_event(
                memory_id=memory_id,
                user_id=user_id,
                event_type=MemoryEventType.UPDATED,
                severity=MemoryEventSeverity.INFO,
                metadata={"updated_fields": updated_fields},
                success=True,
            )
        except Exception as track_err:
            logger.warning(f"Failed to track memory update: {track_err}")

    def update_memory(
        self,
        memory_id: str,
        text: Optional[str] = None,
        importance: Optional[float] = None,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        expires_at: Optional[datetime] = None,
        confidence: Optional[float] = None,
        raise_on_error: bool = False,
    ) -> Optional[Memory]:
        """Update an existing memory. See ``_update_memory_record`` for options."""
        return self._update_memory_record(
            memory_id=memory_id,
            text=text,
            importance=importance,
            tags=tags,
            metadata=metadata,
            expires_at=expires_at,
            confidence=confidence,
            raise_on_error=raise_on_error,
        )

    def _update_memory_record(
        self,
        memory_id: str,
        text: Optional[str] = None,
        importance: Optional[float] = None,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        expires_at: Optional[datetime] = None,
        confidence: Optional[float] = None,
        raise_on_error: bool = False,
        *,
        replace_metadata: bool = False,
        expected_owner: Optional[str] = None,
    ) -> Optional[Memory]:
        """Update an existing memory.

        With ``expected_owner`` (used by import and rollback with preserved ids),
        the update holds that owner's write lock and then the memory id's lock,
        re-reads the stored point under both, and raises
        :class:`MemoryOwnerConflictError` unless the point belongs to that owner.
        """
        kwargs: dict[str, Any] = {
            "text": text,
            "importance": importance,
            "tags": tags,
            "metadata": metadata,
            "expires_at": expires_at,
            "confidence": confidence,
            "raise_on_error": raise_on_error,
            "replace_metadata": replace_metadata,
        }
        if expected_owner is None:
            return self._update_memory_record_impl(memory_id, **kwargs)
        owner = str(expected_owner)
        # Lock order everywhere: the owner's lock first, then the id's lock.
        with self.write_lock(owner) as owner_lock:
            with self.write_lock(self.preserved_id_lock_key(memory_id)) as id_lock:
                return self._update_memory_record_impl(
                    memory_id, owner_guard=(owner, owner_lock, id_lock), **kwargs
                )

    def _update_memory_record_impl(
        self,
        memory_id: str,
        text: Optional[str] = None,
        importance: Optional[float] = None,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        expires_at: Optional[datetime] = None,
        confidence: Optional[float] = None,
        raise_on_error: bool = False,
        *,
        replace_metadata: bool = False,
        owner_guard: Optional[tuple[str, WriteLock, WriteLock]] = None,
    ) -> Optional[Memory]:
        """Update an existing memory.

        Returns None if the memory does not exist. A failed update also returns None,
        unless ``raise_on_error`` is set. ``replace_metadata`` replaces the metadata
        dict instead of merging into it (used by portable restore/rollback).
        """
        if text is not None and (
            not isinstance(text, str)
            or len(text) > int(getattr(self.config, "max_memory_text_chars", 1_000_000))
        ):
            max_text_chars = int(getattr(self.config, "max_memory_text_chars", 1_000_000))
            raise ValueError(
                f"Memory text exceeds configured maximum of {max_text_chars} characters"
            )
        self._ensure_write_barrier_open()
        trace_id = self.telemetry.start_trace(
            operation=OperationType.UPDATE,
            user_id="system",
            memory_id=memory_id,
        )

        try:
            coordinator = getattr(self, "mutation_coordinator", None)
            if coordinator is not None and coordinator.is_tombstoned(memory_id):
                logger.warning(f"Memory {memory_id} is durably deleted")
                self.telemetry.end_trace(trace_id, status="error", result={"error": "not_found"})
                return None
            # Find memory in collections
            memory_data, collection = self._find_memory_in_collections(
                memory_id, trace_id, raise_on_error=raise_on_error
            )
            if not memory_data or collection is None:
                logger.warning(f"Memory {memory_id} not found")
                self.telemetry.end_trace(trace_id, status="error", result={"error": "not_found"})
                return None
            raw_payload = memory_data.get("payload") or {}
            if owner_guard is not None:
                self._require_id_owner(memory_id, owner_guard[0], raw_payload)
            raw_metadata = raw_payload.get("metadata") or {}
            lifecycle_store = getattr(self, "lifecycle_store", None)
            visibility = None
            if lifecycle_store is not None:
                try:
                    visibility = lifecycle_store.get("deletion_visibility", memory_id)
                except Exception:  # noqa: BLE001
                    visibility = None
            if (
                raw_payload.get("is_deleted")
                or raw_payload.get("is_archived")
                or (isinstance(raw_metadata, dict) and raw_metadata.get("retracted"))
                or (
                    isinstance(visibility, dict)
                    and visibility.get("mode")
                    in {DeletionMode.LOGICAL.value, DeletionMode.RETRACTION.value}
                )
            ):
                logger.warning(f"Memory {memory_id} is logically deleted/retracted")
                self.telemetry.end_trace(trace_id, status="error", result={"error": "not_found"})
                return None

            # Parse and update memory
            memory = Memory(**memory_data["payload"])
            previous_snapshot = memory.model_dump(mode="json")
            vector = self._apply_memory_updates(
                memory,
                text,
                importance,
                tags,
                metadata,
                expires_at,
                trace_id,
                confidence,
                replace_metadata=replace_metadata,
            )

            durable_operation_id: Optional[str] = None
            mutation_owner = self._mutation_owner("update")
            fencing_token: Optional[int] = None
            lease_seconds = float(
                getattr(getattr(self, "config", None), "mutation_lease_seconds", 60.0)
            )
            if coordinator is not None:
                update_payload = {
                    "memory": memory.model_dump(mode="json"),
                    "collection": collection,
                }
                record, _ = coordinator.begin(
                    user_id=memory.user_id,
                    memory_id=memory_id,
                    operation="update",
                    payload=update_payload,
                    request_digest=request_hash({"op": "update", **update_payload}),
                    claim_owner=mutation_owner,
                    lease_seconds=lease_seconds,
                )
                durable_operation_id = record.operation_id
                fencing_token = record.fencing_token

            # Update in Qdrant
            self.telemetry.add_event(trace_id, "update_vector_store", status="in_progress")
            try:
                if owner_guard is not None:
                    # Both locks must still be ours at the write itself.
                    owner_guard[1].ensure_held()
                    owner_guard[2].ensure_held()
                if vector is not None:
                    self.qdrant.upsert(
                        collection_name=collection,
                        id=memory_id,
                        vector=np.array(vector),
                        payload=memory.model_dump(mode="json"),
                    )
                elif not self.qdrant.update(
                    collection_name=collection,
                    id=memory_id,
                    payload=memory.model_dump(mode="json"),
                ):
                    raise RuntimeError(f"Qdrant did not update memory {memory_id}")
                if text is not None:
                    self.retriever.update_in_corpus(
                        memory_id,
                        memory.text,
                        collection,
                        user_id=memory.user_id,
                        payload=memory.model_dump(mode="json"),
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
                        self._restore_latest_committed_sync(
                            memory_id, collection, memory.user_id, coordinator
                        )
                raise
            self.telemetry.add_event(trace_id, "update_vector_store", status="success")
            self.kv_store.set_memory(memory.id, memory.model_dump(mode="json"))
            if coordinator is not None and durable_operation_id is not None:
                if coordinator.is_tombstoned(memory_id):
                    try:
                        self.qdrant.delete(collection_name=collection, ids=[memory_id])
                    except Exception as cleanup_exc:  # noqa: BLE001
                        logger.warning(
                            "Failed to remove stale upsert for %s: %s", memory_id, cleanup_exc
                        )
                    coordinator.store.compensate_operation(
                        durable_operation_id, "tombstoned_during_update"
                    )
                    self.kv_store.delete_memory(memory_id)
                    self.telemetry.end_trace(
                        trace_id, status="error", result={"error": "not_found"}
                    )
                    return None
                try:
                    coordinator.complete(
                        durable_operation_id,
                        result=memory.model_dump(mode="json"),
                        mark_version={
                            "memory_id": memory.id,
                            "user_id": memory.user_id,
                            "collection": collection,
                            "create": False,
                            "deleted": False,
                        },
                        fencing_token=fencing_token,
                        owner=mutation_owner,
                    )
                except StaleOperationError:
                    self._restore_latest_committed_sync(
                        memory_id, collection, memory.user_id, coordinator
                    )
                    raise
            self._index_provenance_references(memory)
            if text is not None and text != previous_snapshot.get("text"):
                self.invalidate_derived_memories(
                    memory.user_id, memory.id, delete_when_invalid=False
                )
            if self.truth_maintenance:
                self.truth_maintenance.update_memory_belief(
                    memory.id,
                    text=memory.text,
                    confidence=memory.confidence,
                    user_id=memory.user_id,
                    reason="memory_updated",
                )
            if self.version_control:
                if not self.version_control.get_version_history(memory.id):
                    self.version_control.create_version(
                        memory.id,
                        previous_snapshot,
                        created_by=memory.user_id,
                        change_summary="before first update",
                    )
                self.version_control.create_version(
                    memory.id,
                    memory.model_dump(mode="json"),
                    created_by=memory.user_id,
                    change_summary="memory updated",
                )
                updated_fields = [
                    name
                    for name, value in (
                        ("text", text),
                        ("importance", importance),
                        ("tags", tags),
                        ("metadata", metadata),
                        ("expires_at", expires_at),
                        ("confidence", confidence),
                    )
                    if value is not None
                ]
                self.version_control.add_audit_entry(
                    memory.id,
                    ChangeType.UPDATED,
                    user_id=memory.user_id,
                    metadata={"fields": updated_fields},
                )

            logger.info(f"Updated memory: {memory_id}")
            updated_count = len(
                [
                    x
                    for x in [text, importance, tags, metadata, expires_at, confidence]
                    if x is not None
                ]
            )
            self.telemetry.end_trace(
                trace_id,
                status="success",
                result={"memory_id": memory_id, "updated_fields": updated_count},
            )

            # Track events and metrics
            self._track_memory_update_event(
                memory_id, memory.user_id, text, importance, tags, metadata, expires_at
            )
            try:
                from hippocampai.monitoring.prometheus_metrics import memory_operations_total

                memory_operations_total.labels(operation="update", status="success").inc()
            except Exception as metrics_err:
                logger.warning(f"Failed to track Prometheus update metrics: {metrics_err}")

            # Evaluate triggers for update
            if self.config.enable_triggers:
                try:
                    from hippocampai.triggers.trigger_manager import TriggerEvent as _TE

                    self.trigger_manager.evaluate_triggers(
                        event=_TE.ON_UPDATE,
                        memory_data=memory.model_dump(mode="json"),
                        user_id=memory.user_id,
                    )
                except Exception as trigger_err:
                    logger.warning(f"Trigger evaluation failed on update: {trigger_err}")

            return memory

        except Exception as e:
            logger.error(f"Failed to update memory {memory_id}: {e}")
            self.telemetry.end_trace(trace_id, status="error", result={"error": str(e)})
            if raise_on_error or isinstance(e, (MemoryOwnerConflictError, WriteLockError)):
                raise
            return None

    def forget_memory_artifacts(
        self,
        memory_id: str,
        memory: Optional[Memory] = None,
        user_id: Optional[str] = None,
        *,
        delete_when_invalid: bool = False,
    ) -> None:
        """Best-effort cleanup of derived state owned by this client instance.

        Used by the self-hosted API service (which shares Qdrant/metadata with a
        lazily constructed MemoryClient used by graph/session/prospective routes)
        after a memory delete or tombstone.
        """
        self._forget_memory_artifacts(
            memory_id, memory, user_id, delete_when_invalid=delete_when_invalid
        )
        try:
            self.telemetry.forget_memory(
                memory_id, forgotten_texts=[memory.text] if memory is not None else None
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Telemetry cleanup failed for deleted memory %s: %s", memory_id, exc)

    def _forget_memory_artifacts(
        self,
        memory_id: str,
        memory: Optional[Memory],
        user_id: Optional[str],
        *,
        delete_when_invalid: bool = False,
    ) -> None:
        """Invalidate every derived store/cache that can retain a deleted memory."""
        owner = memory.user_id if memory is not None else user_id
        session_id = memory.session_id if memory is not None else None

        try:
            self.kv_store.delete_memory(memory_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cache cleanup failed for deleted memory %s: %s", memory_id, exc)

        retriever = getattr(self, "retriever", None)
        if retriever is not None and owner:
            qdrant = getattr(self, "qdrant", None)
            facts_collection = str(
                getattr(qdrant, "collection_facts", None)
                or getattr(self.config, "collection_facts", "hippocampai_facts")
            )
            prefs_collection = str(
                getattr(qdrant, "collection_prefs", None)
                or getattr(self.config, "collection_prefs", "hippocampai_prefs")
            )
            targets: list[str]
            if memory is not None:
                try:
                    targets = [
                        memory.collection_name(facts_collection, prefs_collection)
                    ]
                except Exception:  # noqa: BLE001
                    targets = [facts_collection, prefs_collection]
            else:
                targets = [facts_collection, prefs_collection]
            for target in targets:
                try:
                    retriever.remove_from_corpus([memory_id], target, user_id=owner)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Derived lexical/span cleanup failed for deleted memory %s: %s",
                        memory_id,
                        exc,
                    )
            try:
                retriever.scrub_span_outbox(owner, memory_id, None)
            except Exception:  # noqa: BLE001
                pass

        lifecycle_store = getattr(self, "lifecycle_store", None)
        if lifecycle_store is not None:
            try:
                lifecycle_store.purge_memory_state(memory_id)
                lifecycle_store.delete("deletion_visibility", memory_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Lifecycle state cleanup failed for %s: %s", memory_id, exc)

        try:
            self.graph.remove_memory(memory_id)
            from pathlib import Path

            graph_path = getattr(self.config, "graph_persistence_path", None)
            if graph_path and Path(graph_path).exists():
                from hippocampai.graph.graph_persistence import save as save_graph

                save_graph(self.graph, graph_path)
                import time

                self._last_graph_save = time.time()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Graph cleanup failed for deleted memory %s: %s", memory_id, exc)

        if self.truth_maintenance is not None:
            try:
                self.truth_maintenance.forget_memory(memory_id, reason="memory_deleted")
            except Exception as exc:  # noqa: BLE001
                logger.warning("TMS cleanup failed for deleted memory %s: %s", memory_id, exc)

        try:
            self.feedback_manager.remove_memory(memory_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Feedback cleanup failed for deleted memory %s: %s", memory_id, exc)

        try:
            self.prospective.forget_memory(memory_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Prospective cleanup failed for deleted memory %s: %s", memory_id, exc)

        if session_id and self.session_manager is not None:
            try:
                self.session_manager.invalidate_derived_for_memory(
                    session_id, memory_id, user_id=memory.user_id if memory is not None else user_id
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Session derived-content cleanup failed for deleted memory %s: %s",
                    memory_id,
                    exc,
                )

        try:
            self.multiagent.forget_memory(memory_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Multi-agent cleanup failed for deleted memory %s: %s", memory_id, exc)

        try:
            bitemporal_store = getattr(self, "_bitemporal_store", None)
            if bitemporal_store is not None:
                bitemporal_store.forget_memory(memory_id, user_id=owner)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Bi-temporal cleanup failed for deleted memory %s: %s", memory_id, exc)

        try:
            lineage_result = self.invalidate_derived_memories(
                owner, memory_id, delete_when_invalid=delete_when_invalid
            )
            for child_id in (lineage_result or {}).get("deleted", []):
                try:
                    self.kv_store.delete_memory(str(child_id))
                except Exception:  # noqa: BLE001
                    pass
                lifecycle_store = getattr(self, "lifecycle_store", None)
                if lifecycle_store is not None:
                    try:
                        lifecycle_store.purge_memory_state(str(child_id))
                    except Exception:  # noqa: BLE001
                        pass
                if retriever is not None and owner:
                    for target in (
                        self.config.collection_facts,
                        self.config.collection_prefs,
                    ):
                        try:
                            retriever.remove_from_corpus(
                                [str(child_id)], target, user_id=owner
                            )
                        except Exception:  # noqa: BLE001
                            pass
                truth_maintenance = getattr(self, "truth_maintenance", None)
                if truth_maintenance is not None:
                    try:
                        truth_maintenance.forget_memory(
                            str(child_id), reason="derived_lineage_invalid"
                        )
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    self.feedback_manager.remove_memory(str(child_id))
                except Exception:  # noqa: BLE001
                    pass
            self._scrub_provenance_references(owner, memory_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Provenance cleanup failed for deleted memory %s: %s", memory_id, exc)

        purged_versions = 0
        if self.version_control is not None:
            try:
                purged_versions = self.version_control.purge_memory(memory_id)
                self.version_control.add_audit_entry(
                    memory_id,
                    ChangeType.DELETED,
                    user_id=owner,
                    metadata={
                        "forgotten": True,
                        "purged_versions": purged_versions,
                        "session_derived_invalidated": bool(session_id),
                    },
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Version/audit cleanup failed for deleted memory %s: %s", memory_id, exc
                )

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
            collections=[self.config.collection_facts, self.config.collection_prefs],
            get_point=lambda collection, point_id: self.qdrant.get(collection, point_id),
            update_point=lambda collection, point_id, payload: bool(
                self.qdrant.update(collection_name=collection, id=point_id, payload=payload)
            ),
            delete_point=lambda collection, point_id: self.qdrant.delete(
                collection_name=collection, ids=[point_id]
            ),
            cache_payload=lambda point_id, payload: self.kv_store.set_memory(point_id, payload),
            delete_when_invalid=delete_when_invalid,
            exempt_derived_ids=set(getattr(self, "_lineage_invalidation_exempt_ids", set())),
        )

    def _scrub_provenance_references(self, owner: Optional[str], memory_id: str) -> int:
        """Remove forgotten memory IDs from remaining memories' lineage metadata."""
        if not owner or self.provenance_tracker is None:
            return 0
        from hippocampai.pipeline.provenance_tracker import ProvenanceTracker

        indexed = hasattr(self, "_provenance_index") or hasattr(self, "lifecycle_store")
        if indexed:
            index = self._get_provenance_index()
            removed = index.remove_memory(memory_id, owner)
            updated = 0
            for child_id in removed.get("children_to_scrub", []):
                for collection in [self.config.collection_facts, self.config.collection_prefs]:
                    point = self.qdrant.get(collection, child_id)
                    if not point:
                        continue
                    payload = dict(point.get("payload") or {})
                    metadata = dict(payload.get("metadata") or {})
                    if ProvenanceTracker.scrub_forgotten_references(metadata, [memory_id]):
                        payload["metadata"] = metadata
                        if self.qdrant.update(
                            collection_name=collection,
                            id=str(child_id),
                            payload=payload,
                        ):
                            updated += 1
                            try:
                                self.kv_store.set_memory(str(child_id), payload)
                            except Exception:  # noqa: BLE001
                                logger.debug("Could not refresh cache for %s", child_id)
                    break
            return updated

        # Legacy fallback for callers constructed without durable lifecycle state.
        updated = 0
        for collection in [self.config.collection_facts, self.config.collection_prefs]:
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
                if self.provenance_tracker.scrub_forgotten_references(metadata, [memory_id]):
                    payload["metadata"] = metadata
                    if self.qdrant.update(
                        collection_name=collection,
                        id=str(point["id"]),
                        payload=payload,
                    ):
                        updated += 1
                        try:
                            self.kv_store.set_memory(str(point["id"]), payload)
                        except Exception:  # noqa: BLE001
                            logger.debug("Could not refresh cache for %s", point["id"])
        return updated

    def rebuild_provenance_index(self, user_id: str) -> int:
        """Explicit one-time rebuild of reverse lineage references for legacy records."""
        index = self._get_provenance_index()
        rebuilt = 0
        for collection in [self.config.collection_facts, self.config.collection_prefs]:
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

    def delete_memory(
        self, memory_id: str, user_id: Optional[str] = None, raise_on_error: bool = False
    ) -> bool:
        """Delete a memory by ID through the durable staged deletion workflow.

        Returns False if the memory does not exist or belongs to someone other than
        ``user_id``. A failed delete also returns False, unless ``raise_on_error`` is set.
        """
        return self._delete_memory(
            memory_id,
            user_id=user_id,
            raise_on_error=raise_on_error,
            reason="deleted",
        )

    def _delete_memory(
        self,
        memory_id: str,
        user_id: Optional[str] = None,
        raise_on_error: bool = False,
        reason: str = "deleted",
        *,
        deletion_mode: Optional[DeletionMode] = None,
        purge_snapshots: bool = False,
    ) -> bool:
        """Delete implementation with durable mode and staged workflow."""
        trace_id = self.telemetry.start_trace(
            operation=OperationType.DELETE,
            user_id=user_id or "system",
            memory_id=memory_id,
        )
        mode = deletion_mode or DeletionMode.from_reason(reason)
        self._ensure_write_barrier_open()
        try:
            coordinator = getattr(self, "mutation_coordinator", None)
            if coordinator is not None and coordinator.is_tombstoned(memory_id):
                logger.warning(f"Memory {memory_id} is already durably deleted")
                self.telemetry.end_trace(trace_id, status="error", result={"error": "not_found"})
                return False
            deleted = False
            deleted_memory: Optional[Memory] = None
            for coll in [self.config.collection_facts, self.config.collection_prefs]:
                self.telemetry.add_event(trace_id, f"delete_from_{coll}", status="in_progress")
                memory_data = self.qdrant.get(coll, memory_id, raise_on_error=raise_on_error)
                if memory_data:
                    if user_id and memory_data["payload"].get("user_id") != user_id:
                        logger.warning(
                            "User %s attempted to delete memory %s owned by %s",
                            user_id,
                            memory_id,
                            memory_data["payload"].get("user_id"),
                        )
                        self.telemetry.end_trace(
                            trace_id, status="error", result={"error": "unauthorized"}
                        )
                        return False
                    try:
                        deleted_memory = Memory(**memory_data["payload"])
                    except Exception:
                        deleted_memory = None
                    delete_owner = (
                        deleted_memory.user_id
                        if deleted_memory is not None
                        else str(memory_data["payload"].get("user_id") or "unknown")
                    )
                    durable_operation_id: Optional[str] = None
                    mutation_owner = self._mutation_owner("delete")
                    fencing_token: Optional[int] = None
                    lease_seconds = float(
                        getattr(getattr(self, "config", None), "mutation_lease_seconds", 60.0)
                    )
                    if coordinator is not None:
                        delete_memory_dump = (
                            deleted_memory.model_dump(mode="json")
                            if deleted_memory is not None
                            else memory_data["payload"]
                        )
                        delete_payload = {
                            "memory": delete_memory_dump,
                            "collection": coll,
                            "reason": reason,
                            "mode": mode.value,
                        }
                        record, _ = coordinator.begin(
                            user_id=delete_owner,
                            memory_id=memory_id,
                            operation="delete",
                            payload=delete_payload,
                            request_digest=request_hash({"op": "delete", **delete_payload}),
                            claim_owner=mutation_owner,
                            lease_seconds=lease_seconds,
                            tombstone_reason=reason,
                            tombstone_metadata={
                                "reason": reason,
                                "mode": mode.value,
                                "content_scrubbed": False,
                            },
                        )
                        durable_operation_id = record.operation_id
                        fencing_token = record.fencing_token
                    try:
                        workflow_state = self._run_deletion_workflow_sync(
                            memory=deleted_memory
                            or Memory(id=memory_id, text="", user_id=delete_owner, type="fact"),
                            collection=coll,
                            mode=mode,
                            reason=reason,
                            purge_snapshots=purge_snapshots,
                            verify_text=deleted_memory is not None,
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
                                    "user_id": delete_owner,
                                    "collection": coll,
                                    "deleted": True,
                                    "create": False,
                                },
                                fencing_token=fencing_token,
                                owner=mutation_owner,
                            )
                        except StaleOperationError:
                            self._restore_latest_committed_sync(
                                memory_id, coll, delete_owner, coordinator
                            )
                            return False
                    deleted = True
                    self.telemetry.add_event(trace_id, f"delete_from_{coll}", status="success")
                    break
                self.telemetry.add_event(trace_id, f"delete_from_{coll}", status="not_found")

            if deleted:
                if mode is DeletionMode.HARD_FORGET:
                    try:
                        self._get_deletion_workflows().scrub_metadata(memory_id)
                    except Exception:  # noqa: BLE001
                        logger.debug("Deletion workflow metadata scrub skipped for %s", memory_id)
                logger.info(f"Deleted memory: {memory_id}")
                self.telemetry.end_trace(
                    trace_id, status="success", result={"memory_id": memory_id}
                )
                try:
                    from hippocampai.monitoring.memory_tracker import (
                        MemoryEventSeverity,
                        MemoryEventType,
                        get_tracker,
                    )

                    tracker = get_tracker()
                    tracker.track_event(
                        memory_id=memory_id,
                        user_id=user_id or "system",
                        event_type=MemoryEventType.DELETED,
                        severity=MemoryEventSeverity.INFO,
                        metadata={},
                        success=True,
                    )
                except Exception as track_err:
                    logger.warning(f"Failed to track memory deletion: {track_err}")
                try:
                    from hippocampai.monitoring.prometheus_metrics import (
                        memory_operations_total,
                    )

                    memory_operations_total.labels(operation="delete", status="success").inc()
                except Exception as metrics_err:
                    logger.warning(f"Failed to track Prometheus delete metrics: {metrics_err}")
                if self.config.enable_triggers:
                    try:
                        from hippocampai.triggers.trigger_manager import TriggerEvent as _TE

                        self.trigger_manager.evaluate_triggers(
                            event=_TE.ON_DELETE,
                            memory_data={"id": memory_id, "user_id": user_id or "system"},
                            user_id=user_id or "system",
                        )
                    except Exception as trigger_err:
                        logger.warning(f"Trigger evaluation failed on delete: {trigger_err}")
                return True
            logger.warning(f"Memory {memory_id} not found")
            self.telemetry.end_trace(trace_id, status="error", result={"error": "not_found"})
            return False
        except Exception as e:
            logger.error(f"Failed to delete memory {memory_id}: {e}")
            self.telemetry.end_trace(trace_id, status="error", result={"error": str(e)})
            if raise_on_error:
                raise
            return False

    def forget_memory(
        self,
        memory_id: str,
        user_id: Optional[str] = None,
        raise_on_error: bool = False,
        purge_snapshots: bool = True,
    ) -> bool:
        """Hard-forget a memory and verify erasure from live engine storage layers.

        Qdrant snapshots are purged by default because collection snapshots are
        not tenant-scoped and could otherwise resurrect forgotten content. Set
        ``purge_snapshots=False`` only when snapshots are managed separately.
        Immutable backups and external exports are explicitly recorded as outside
        live-engine erasure; see ``docs/FORGETTING.md``.
        """
        if "delete_memory" in getattr(self, "__dict__", {}):
            deleted = self.delete_memory(memory_id, user_id=user_id, raise_on_error=raise_on_error)
            if deleted and purge_snapshots:
                self.purge_snapshots()
            return bool(deleted)
        return self._delete_memory(
            memory_id,
            user_id=user_id,
            raise_on_error=raise_on_error,
            reason="hard_forgotten",
            deletion_mode=DeletionMode.HARD_FORGET,
            purge_snapshots=purge_snapshots,
        )

    def export_user_data(self, user_id: str) -> dict[str, Any]:
        """Export a portable snapshot of one user's memories and lifecycle state."""
        exported_at = datetime.now(timezone.utc).isoformat()
        exported_memories: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for collection in (self.config.collection_facts, self.config.collection_prefs):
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
                memory_id = str(row.get("id") or payload.get("id") or "")
                if not memory_id or memory_id in seen_ids:
                    continue
                if payload.get("user_id") not in (None, user_id):
                    continue
                seen_ids.add(memory_id)
                exported_memories.append(
                    {"collection": collection, **payload, "id": memory_id}
                )
        beliefs: list[dict[str, Any]] = []
        truth_maintenance = getattr(self, "truth_maintenance", None)
        if truth_maintenance is not None:
            try:
                beliefs = [
                    belief.model_dump(mode="json")
                    for belief in truth_maintenance.get_user_beliefs(user_id)
                ]
            except Exception:  # noqa: BLE001
                beliefs = []
        feedback: list[dict[str, Any]] = []
        if getattr(self, "feedback_manager", None) is not None:
            try:
                feedback = [
                    event.model_dump(mode="json")
                    for event in self.feedback_manager.get_user_feedback_events(
                        user_id, limit=10000
                    )
                ]
            except Exception:  # noqa: BLE001
                feedback = []
        graph: dict[str, Any] = {}
        try:
            graph = self.graph.export_to_dict(user_id=user_id)
        except Exception:  # noqa: BLE001
            graph = {}
        bitemporal: list[dict[str, Any]] = []
        try:
            store = self._get_bitemporal_store()
            facts = store.qdrant.scroll_all(
                collection_name=store.collection_name,
                filters={"user_id": user_id},
                page_size=1000,
            )
            bitemporal = [point.get("payload") or {} for point in facts]
        except Exception:  # noqa: BLE001
            bitemporal = []
        return {
            "schema": "hippocampai-user-export-v1",
            "user_id": user_id,
            "exported_at": exported_at,
            "memories": exported_memories,
            "beliefs": beliefs,
            "feedback": feedback,
            "graph": graph,
            "bitemporal_facts": bitemporal,
        }

    def forget_user_data(
        self, user_id: str, *, purge_snapshots: bool = False
    ) -> dict[str, Any]:
        """Erase all memories and lifecycle artifacts for one user (GDPR-style).

        Enumerates active, soft-deleted, archived and tombstoned IDs, hard-forgets
        each memory, then clears user-scoped lifecycle state, feedback, graph,
        bitemporal facts and telemetry. Returns verified counts for auditing.
        """
        if not user_id:
            raise ValueError("user_id is required")
        self._ensure_write_barrier_open()
        memory_ids: set[str] = set()
        for collection in (self.config.collection_facts, self.config.collection_prefs):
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
                if payload.get("user_id") not in (None, user_id):
                    continue
                memory_id = str(row.get("id") or payload.get("id") or "")
                if memory_id:
                    memory_ids.add(memory_id)
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is not None:
            for tombstone in coordinator.list_tombstones(user_id=user_id):
                memory_ids.add(str(tombstone.memory_id))
        forgotten = 0
        failed = 0
        for memory_id in sorted(memory_ids):
            try:
                if self._delete_memory(
                    memory_id,
                    user_id=user_id,
                    raise_on_error=False,
                    reason="hard_forgotten",
                    deletion_mode=DeletionMode.HARD_FORGET,
                    purge_snapshots=purge_snapshots,
                ):
                    forgotten += 1
                else:
                    # Already-tombstoned IDs still need snapshot scrubbing.
                    if coordinator is not None and coordinator.is_tombstoned(memory_id):
                        coordinator.store.scrub_memory(memory_id, user_id)
                        forgotten += 1
                    else:
                        failed += 1
            except Exception:  # noqa: BLE001
                failed += 1
        try:
            self.retriever.remove_from_corpus(list(memory_ids), self.config.collection_facts, user_id=user_id)
            self.retriever.remove_from_corpus(list(memory_ids), self.config.collection_prefs, user_id=user_id)
        except Exception:  # noqa: BLE001
            pass
        lifecycle_removed = 0
        lifecycle_store = getattr(self, "lifecycle_store", None)
        if lifecycle_store is not None:
            try:
                if hasattr(lifecycle_store, "delete_all_user_state"):
                    lifecycle_removed = lifecycle_store.delete_all_user_state(user_id)
                else:
                    for namespace in (
                        "memory_access",
                        "feedback",
                        "feedback_events",
                        "tms_belief",
                        "tms_contradiction",
                        "deletion_visibility",
                    ):
                        lifecycle_removed += lifecycle_store.delete_user(namespace, user_id)
            except Exception:  # noqa: BLE001
                pass
        truth_maintenance = getattr(self, "truth_maintenance", None)
        if truth_maintenance is not None:
            for memory_id in memory_ids:
                try:
                    truth_maintenance.forget_memory(memory_id, reason="user_hard_forgotten")
                except Exception:  # noqa: BLE001
                    pass
        if getattr(self, "feedback_manager", None) is not None:
            for memory_id in memory_ids:
                try:
                    self.feedback_manager.remove_memory(memory_id)
                except Exception:  # noqa: BLE001
                    pass
        bitemporal_removed = 0
        try:
            bitemporal_removed = self._get_bitemporal_store().forget_user(user_id)
        except Exception:  # noqa: BLE001
            pass
        if getattr(self, "telemetry", None) is not None:
            try:
                self.telemetry.forget_user(user_id)
            except Exception:  # noqa: BLE001
                pass
        try:
            self.kv_store.delete_user(user_id)
        except Exception:  # noqa: BLE001
            pass
        return {
            "user_id": user_id,
            "memories_forgotten": forgotten,
            "memories_failed": failed,
            "lifecycle_rows_removed": lifecycle_removed,
            "bitemporal_facts_removed": bitemporal_removed,
        }

    def get_deletion_status(self, memory_id: str) -> Optional[dict[str, Any]]:
        """Return persistent staged-deletion progress for *memory_id*."""
        return self._get_deletion_workflows().status(memory_id)

    def resume_deletion(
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
        owner = user_id or state.get("user_id") or "unknown"
        mode = DeletionMode(state.get("mode", DeletionMode.DELETION.value))
        reason = str(state.get("reason") or mode.value)
        collection = str(state.get("collection") or self.config.collection_facts)
        placeholder = Memory(
            id=memory_id,
            text="",
            user_id=owner,
            session_id=state.get("session_id"),
            type=state.get("memory_type") or "fact",
            metadata={},
        )
        return self._run_deletion_workflow_sync(
            memory=placeholder,
            collection=collection,
            mode=mode,
            reason=reason,
            purge_snapshots=purge_snapshots,
            verify_text=False,
        )

    def _run_deletion_workflow_sync(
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
        needle = memory.text if verify_text and memory.text else None

        def stage_visibility() -> dict[str, Any]:
            tombstoned = bool(coordinator is not None and coordinator.is_tombstoned(memory_id))
            try:
                self.kv_store.delete_memory(memory_id)
            except Exception:  # noqa: BLE001
                pass
            return {"tombstoned": tombstoned, "visibility_revoked": True}

        def stage_vector() -> dict[str, Any]:
            self.qdrant.delete(collection_name=collection, ids=[memory_id])
            return {"vector_deleted": True}

        def stage_lexical() -> dict[str, Any]:
            self.retriever.remove_from_corpus([memory_id], collection, user_id=owner)
            scrubbed = (
                self.retriever.scrub_span_outbox(owner, memory_id, collection)
                if mode is DeletionMode.HARD_FORGET and owner
                else 0
            )
            return {"lexical_removed": True, "span_outbox_scrubbed": int(scrubbed)}

        def stage_lifecycle() -> dict[str, Any]:
            self.forget_memory_artifacts(
                memory_id,
                memory,
                owner,
                delete_when_invalid=(mode is DeletionMode.HARD_FORGET),
            )
            try:
                self.telemetry.forget_memory(
                    memory_id, forgotten_texts=[memory.text] if memory.text else None
                )
                if mode is DeletionMode.HARD_FORGET and owner:
                    self.telemetry.forget_user(owner)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Telemetry cleanup failed for deleted memory %s: %s", memory_id, exc)
            lifecycle_store = getattr(self, "lifecycle_store", None)
            try:
                export_result = scrub_registered_exports(lifecycle_store, self, owner, memory_id)
            except Exception as exc:  # noqa: BLE001
                export_result = {"exports_scanned": 0, "records_removed": 0, "export_errors": 1}
                logger.warning("Export scrub failed for %s: %s", memory_id, exc)
            jobs_scrubbed = 0
            jobs_path = getattr(getattr(self, "config", None), "jobs_sqlite_path", None)
            if jobs_path:
                try:
                    from hippocampai.jobs.queue import scrub_jobs_database

                    jobs_scrubbed = scrub_jobs_database(jobs_path, memory_id, needle=needle or None)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Job payload scrub failed for %s: %s", memory_id, exc)
            return {
                "artifacts_cleaned": True,
                "exports_scanned": int(export_result.get("exports_scanned", 0)),
                "export_records_removed": int(export_result.get("records_removed", 0)),
                "jobs_scrubbed": int(jobs_scrubbed),
            }

        def stage_mutations() -> dict[str, Any]:
            if coordinator is None:
                return {"scrubbed": True}
            counts = coordinator.store.scrub_memory(
                memory_id, owner, exclude_operation_id=active_operation_id
            )
            return {key: int(value) for key, value in counts.items()}

        def stage_cache() -> dict[str, Any]:
            try:
                self.kv_store.delete_memory(memory_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Cache cleanup failed for deleted memory %s: %s", memory_id, exc)
            return {"cache_invalidated": True}

        def stage_backups() -> dict[str, Any]:
            result: dict[str, Any] = {
                "immutable_backup_limitation": True,
                "external_export_limitation": True,
            }
            if purge_snapshots and mode is DeletionMode.HARD_FORGET:
                snapshot_result = self.purge_snapshots()
                for error in snapshot_result.get("errors", []):
                    logger.warning("Snapshot purge failed during forget: %s", error)
                result["snapshots_purged"] = len(snapshot_result.get("deleted", []))
                result["snapshot_errors"] = len(snapshot_result.get("errors", []))
            return result

        def stage_verify() -> dict[str, Any]:
            if coordinator is not None and not coordinator.is_tombstoned(memory_id):
                raise RuntimeError("Deletion tombstone is missing")
            getter = getattr(self.qdrant, "get", None)
            if callable(getter) and getter(collection, memory_id) is not None:
                raise RuntimeError("Vector record still visible after deletion")
            if owner and not self.retriever.verify_span_deletion(owner, memory_id, collection):
                raise RuntimeError("Child-span deletion verification failed")
            if getattr(self, "kv_store", None) is not None:
                if self.kv_store.get_memory(memory_id) is not None:
                    raise RuntimeError("In-process cache still contains forgotten memory")
            graph = getattr(self, "graph", None)
            if graph is not None and memory_id in getattr(graph, "graph", {}):
                raise RuntimeError("Knowledge graph still contains forgotten memory node")
            tms = getattr(self, "truth_maintenance", None)
            if tms is not None and tms.get_belief_by_memory(memory_id) is not None:
                raise RuntimeError("Truth maintenance still contains forgotten belief")
            feedback = getattr(self, "feedback_manager", None)
            if feedback is not None and feedback.get_feedback_events(memory_id, user_id=owner):
                raise RuntimeError("Feedback store still contains forgotten memory events")
            version_control = getattr(self, "version_control", None)
            if version_control is not None and version_control.get_version_history(memory_id):
                raise RuntimeError("Version history still contains forgotten memory content")
            if mode is DeletionMode.HARD_FORGET and needle:
                if coordinator is not None:
                    refs = coordinator.store.find_content_references(needle, memory_id=memory_id)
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
                            needle, user_id=owner, memory_id=memory_id
                        )
                        > 0
                    ):
                        raise RuntimeError("Lifecycle state still contains forgotten text")
                telemetry = getattr(self, "telemetry", None)
                if telemetry is not None and telemetry.enabled:
                    import json as _json

                    traces_blob = _json.dumps(
                        {
                            "traces": telemetry.traces,
                            "invocations": telemetry.llm_invocations,
                        },
                        default=str,
                    )
                    if needle in traces_blob:
                        raise RuntimeError("Telemetry still contains forgotten content")
                if graph is not None and hasattr(graph, "graph"):
                    import json as _json

                    graph_blob = _json.dumps(
                        {
                            "nodes": list(graph.graph.nodes(data=True)),
                            "edges": list(graph.graph.edges(data=True)),
                        },
                        default=str,
                    )
                    if needle in graph_blob:
                        raise RuntimeError("Knowledge graph still contains forgotten content")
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
        return workflows.run(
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

    def soft_delete_memory(self, memory_id: str, user_id: str) -> bool:
        """Logically hide a memory while keeping it restorable."""
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is not None and coordinator.is_tombstoned(memory_id):
            return False
        for collection in [self.config.collection_facts, self.config.collection_prefs]:
            point = self.qdrant.get(collection, memory_id)
            if not point:
                continue
            payload = point.get("payload") or {}
            if payload.get("user_id") != user_id:
                return False
            if not self.qdrant.update(
                collection_name=collection, id=memory_id, payload={"is_deleted": True}
            ):
                return False
            self.kv_store.delete_memory(memory_id)
            self.retriever.remove_from_corpus([memory_id], collection, user_id=user_id)
            record = {
                "memory_id": memory_id,
                "user_id": user_id,
                "mode": DeletionMode.LOGICAL.value,
                "reason": "logical_delete",
                "collection": collection,
                "deleted_at": datetime.now(timezone.utc).isoformat(),
            }
            lifecycle_store = getattr(self, "lifecycle_store", None)
            if lifecycle_store is not None:
                lifecycle_store.put("deletion_visibility", memory_id, record, user_id=user_id)
            else:
                fallback = getattr(self, "_logical_deletions_fallback", None)
                if fallback is None:
                    fallback = {}
                    self._logical_deletions_fallback = fallback
                fallback[memory_id] = record
            return True
        return False

    def restore_soft_deleted_memory(self, memory_id: str, user_id: str) -> bool:
        """Restore a logically deleted memory; durably forgotten IDs stay blocked."""
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is not None and coordinator.is_tombstoned(memory_id):
            return False
        record = None
        lifecycle_store = getattr(self, "lifecycle_store", None)
        if lifecycle_store is not None:
            record = lifecycle_store.get("deletion_visibility", memory_id)
        if record is None:
            record = getattr(self, "_logical_deletions_fallback", {}).get(memory_id)
        if not record or record.get("user_id") != user_id:
            return False
        if record.get("mode") != DeletionMode.LOGICAL.value:
            return False
        collection = record.get("collection")
        point = self.qdrant.get(collection, memory_id) if collection else None
        if point is None:
            for candidate in [self.config.collection_facts, self.config.collection_prefs]:
                point = self.qdrant.get(candidate, memory_id)
                if point is not None:
                    collection = candidate
                    break
        if point is None or (point.get("payload") or {}).get("user_id") != user_id:
            return False
        if not self.qdrant.update(
            collection_name=collection, id=memory_id, payload={"is_deleted": False}
        ):
            return False
        payload = dict(point.get("payload") or {})
        payload["is_deleted"] = False
        self.kv_store.set_memory(memory_id, payload)
        self.retriever.add_to_corpus(
            memory_id,
            str(payload.get("text", "")),
            collection,
            user_id=user_id,
            payload=payload,
        )
        if lifecycle_store is not None:
            lifecycle_store.delete("deletion_visibility", memory_id)
        else:
            getattr(self, "_logical_deletions_fallback", {}).pop(memory_id, None)
        return True

    def retract_memory(self, memory_id: str, user_id: str, reason: str = "retraction") -> bool:
        """Retract a memory/belief without creating a deletion tombstone."""
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is not None and coordinator.is_tombstoned(memory_id):
            return False
        for collection in [self.config.collection_facts, self.config.collection_prefs]:
            point = self.qdrant.get(collection, memory_id)
            if not point:
                continue
            payload = dict(point.get("payload") or {})
            if payload.get("user_id") != user_id:
                return False
            metadata = dict(payload.get("metadata") or {})
            metadata["retracted"] = True
            metadata["retraction_reason"] = reason
            if not self.qdrant.update(
                collection_name=collection,
                id=memory_id,
                payload={"metadata": metadata},
            ):
                return False
            self.kv_store.delete_memory(memory_id)
            self.retriever.remove_from_corpus([memory_id], collection, user_id=user_id)
            truth_maintenance = getattr(self, "truth_maintenance", None)
            if truth_maintenance is not None:
                try:
                    belief = truth_maintenance.get_belief_by_memory(memory_id)
                    if belief is not None:
                        truth_maintenance.revise_belief(
                            belief.belief_id, "retracted", reason=reason
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("TMS retraction failed for %s: %s", memory_id, exc)
            record = {
                "memory_id": memory_id,
                "user_id": user_id,
                "mode": DeletionMode.RETRACTION.value,
                "reason": reason,
                "collection": collection,
                "retracted_at": datetime.now(timezone.utc).isoformat(),
            }
            lifecycle_store = getattr(self, "lifecycle_store", None)
            if lifecycle_store is not None:
                lifecycle_store.put("deletion_visibility", memory_id, record, user_id=user_id)
            return True
        return False

    def consistency_status(self) -> dict[str, Any]:
        """Return durable mutation outbox/tombstone/version statistics."""
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is None:
            return {"enabled": False}
        return {"enabled": True, **coordinator.status()}

    def list_tombstones(self, user_id: Optional[str] = None) -> list[dict[str, Any]]:
        """List durable deletion tombstones."""
        coordinator = getattr(self, "mutation_coordinator", None)
        return coordinator.list_tombstones(user_id=user_id) if coordinator is not None else []

    def list_consistency_operations(
        self,
        *,
        status: Optional[str] = None,
        user_id: Optional[str] = None,
        memory_id: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List durable mutation outbox operations."""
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

    def prune_consistency_history(
        self,
        *,
        operations_older_than_days: Optional[int] = None,
        tombstones_older_than_days: Optional[int] = None,
    ) -> dict[str, Any]:
        """Prune terminal mutation outbox rows and optional expired tombstones."""
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is None:
            return {"enabled": False, "pruned_operations": 0, "pruned_tombstones": 0}
        op_days = (
            operations_older_than_days
            if operations_older_than_days is not None
            else int(getattr(self.config, "mutation_retention_days", 30))
        )
        tomb_days = (
            tombstones_older_than_days
            if tombstones_older_than_days is not None
            else int(getattr(self.config, "tombstone_retention_days", 0))
        )
        pruned_ops = coordinator.store.prune_terminal_operations(op_days) if op_days > 0 else 0
        pruned_tombstones = coordinator.store.prune_tombstones(tomb_days) if tomb_days > 0 else 0
        return {
            "enabled": True,
            "pruned_operations": pruned_ops,
            "pruned_tombstones": pruned_tombstones,
            "operations_older_than_days": op_days,
            "tombstones_older_than_days": tomb_days,
        }

    def reconcile_pending_mutations(self, limit: int = 100) -> dict[str, Any]:
        """Replay pending durable mutations into Qdrant/cache without resurrection."""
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

        def _replay(record: Any) -> dict[str, Any]:
            payload = record.payload
            if record.operation in {"create", "update"}:
                memory_data = payload.get("memory") if isinstance(payload, dict) else None
                if not isinstance(memory_data, dict):
                    raise ValueError("Pending mutation payload missing memory snapshot")
                memory = Memory(**memory_data)
                collection = (payload.get("collection") if isinstance(payload, dict) else None) or (
                    memory.collection_name(
                        self.config.collection_facts, self.config.collection_prefs
                    )
                )
                vector = self.embedder.encode_single(memory.text)
                self.qdrant.upsert(
                    collection_name=collection,
                    id=memory.id,
                    vector=vector,
                    payload=memory.model_dump(mode="json"),
                )
                self.retriever.add_to_corpus(
                    memory.id, memory.text, collection, user_id=memory.user_id
                )
                kv_store = getattr(self, "kv_store", None)
                if kv_store is not None:
                    try:
                        kv_store.set_memory(memory.id, memory.model_dump(mode="json"))
                    except Exception:  # noqa: BLE001
                        logger.debug("Cache replay skipped for %s", memory.id)
                is_new = (
                    record.operation == "create"
                    and coordinator.store.get_current_version(memory.id) == 0
                )
                return {
                    "result": memory.model_dump(mode="json"),
                    "_mark_version": {
                        "memory_id": memory.id,
                        "user_id": memory.user_id,
                        "create": is_new,
                        "deleted": False,
                    },
                }
            if record.operation == "delete":
                memory_data = payload.get("memory") if isinstance(payload, dict) else None
                collection = payload.get("collection") if isinstance(payload, dict) else None
                if not collection and isinstance(memory_data, dict):
                    collection = Memory(**memory_data).collection_name(
                        self.config.collection_facts, self.config.collection_prefs
                    )
                if not collection:
                    raise ValueError("Delete replay payload missing collection")
                self.qdrant.delete(collection_name=collection, ids=[record.memory_id])
                self.retriever.remove_from_corpus(
                    [record.memory_id], collection, user_id=record.user_id
                )
                kv_store = getattr(self, "kv_store", None)
                if kv_store is not None:
                    try:
                        kv_store.delete_memory(record.memory_id)
                    except Exception:  # noqa: BLE001
                        logger.debug("Cache delete replay skipped for %s", record.memory_id)
                return {
                    "result": {"deleted": True, "memory_id": record.memory_id},
                    "_mark_version": {
                        "memory_id": record.memory_id,
                        "user_id": record.user_id,
                        "create": False,
                        "deleted": True,
                    },
                }
            raise ValueError(f"Unsupported pending operation: {record.operation}")

        outcome: dict[str, Any] = coordinator.reconcile_pending(_replay, limit=limit)
        return outcome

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
        """Create a deterministic retention policy on this client."""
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
        """List retention policies configured on this client."""
        return self.retention_manager.get_policies(user_id=user_id, enabled_only=enabled_only)

    def get_retention_policy(self, policy_id: str) -> Optional[Any]:
        """Get a retention policy by ID."""
        return self.retention_manager.get_policy(policy_id)

    def update_retention_policy(self, policy_id: str, **updates: Any) -> Optional[Any]:
        """Update a retention policy by ID."""
        return self.retention_manager.update_policy(policy_id, **updates)

    def delete_retention_policy(self, policy_id: str) -> bool:
        """Delete a retention policy by ID."""
        return self.retention_manager.delete_policy(policy_id)

    def apply_retention_policies(
        self, user_id: Optional[str] = None, dry_run: bool = False
    ) -> dict[str, Any]:
        """Evaluate/apply retention policies with explainable decisions and full invalidation."""
        return self.retention_manager.apply_policies(user_id=user_id, dry_run=dry_run)

    def get_retention_statistics(self) -> dict[str, Any]:
        """Get retention policy statistics."""
        return self.retention_manager.get_statistics()

    def quarantine_memory(
        self,
        memory_id: str,
        *,
        user_id: Optional[str] = None,
        reason: str = "policy_violation",
        raise_on_error: bool = False,
    ) -> Optional[Memory]:
        """Hide a memory from retrieval/listings behind trust/quarantine metadata."""
        memory = self.get_memory(memory_id, raise_on_error=raise_on_error)
        if memory is None or (user_id and memory.user_id != user_id):
            return None
        trust = (
            dict(memory.metadata.get("trust") or {})
            if isinstance(memory.metadata.get("trust"), dict)
            else {}
        )
        now = datetime.now(timezone.utc).isoformat()
        trust.update({"quarantined": True, "reason": reason, "quarantined_at": now})
        return self.update_memory(
            memory_id,
            metadata={
                "quarantined": True,
                "quarantine_reason": reason,
                "quarantined_at": now,
                "trust": trust,
            },
            raise_on_error=raise_on_error,
        )

    def release_memory(
        self,
        memory_id: str,
        *,
        user_id: Optional[str] = None,
        reason: str = "manual_release",
        raise_on_error: bool = False,
    ) -> Optional[Memory]:
        """Release a quarantined memory back into normal retrieval/listings."""
        memory = self.get_memory(memory_id, raise_on_error=raise_on_error)
        if memory is None or (user_id and memory.user_id != user_id):
            return None
        trust = (
            dict(memory.metadata.get("trust") or {})
            if isinstance(memory.metadata.get("trust"), dict)
            else {}
        )
        now = datetime.now(timezone.utc).isoformat()
        trust.update({"quarantined": False, "reason": reason, "released_at": now})
        return self.update_memory(
            memory_id,
            metadata={
                "quarantined": False,
                "quarantine_reason": None,
                "released_at": now,
                "trust": trust,
            },
            raise_on_error=raise_on_error,
        )

    def preload_reranker(self) -> dict[str, Any]:
        """Load/warm the configured reranker before latency-sensitive recall."""
        reranker = getattr(self, "reranker", None)
        if reranker is None or not hasattr(reranker, "preload"):
            return {"ready": False, "reason": "reranker unavailable"}
        ready = bool(reranker.preload())
        stats = reranker.stats() if hasattr(reranker, "stats") else {}
        return {"ready": ready, **stats}

    def get_memory(self, memory_id: str, raise_on_error: bool = False) -> Optional[Memory]:
        """
        Get a single memory by ID.

        Args:
            memory_id: Memory identifier
            raise_on_error: Raise if the lookup fails instead of returning None

        Returns:
            Memory object if found, None otherwise

        Example:
            >>> memory = client.get_memory("abc123")
            >>> if memory:
            ...     print(f"Found: {memory.text}")
        """
        try:
            coordinator = getattr(self, "mutation_coordinator", None)
            if coordinator is not None and coordinator.is_tombstoned(memory_id):
                return None
            # Try facts collection first
            result = self.qdrant.get(
                collection_name=self.config.collection_facts,
                id=memory_id,
                raise_on_error=raise_on_error,
            )
            if result:
                payload = result["payload"]
                if payload.get("is_deleted") or (payload.get("metadata") or {}).get("retracted"):
                    return None
                return Memory(**payload)

            # Try prefs collection
            result = self.qdrant.get(
                collection_name=self.config.collection_prefs,
                id=memory_id,
                raise_on_error=raise_on_error,
            )
            if result:
                payload = result["payload"]
                if payload.get("is_deleted") or (payload.get("metadata") or {}).get("retracted"):
                    return None
                return Memory(**payload)

            return None
        except Exception as e:
            logger.error(f"Error retrieving memory {memory_id}: {e}")
            if raise_on_error:
                raise
            return None

    def get_memory_hierarchy(
        self, memory_id: str, user_id: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        """Return the canonical hierarchy descriptor for a stored memory."""
        memory = self.get_memory(memory_id)
        if memory is None:
            return None
        if user_id is not None and memory.user_id != user_id:
            return None
        hierarchy = getattr(memory, "hierarchy", None)
        if hierarchy is None and isinstance(memory.metadata, dict):
            hierarchy = memory.metadata.get("hierarchy")
        return hierarchy if isinstance(hierarchy, dict) else None

    def backfill_hierarchy(
        self,
        user_id: Optional[str] = None,
        *,
        dry_run: bool = False,
        batch_size: int = 1000,
    ) -> dict[str, int]:
        """Backfill canonical hierarchy metadata on existing memory payloads."""
        collections = [
            self.config.collection_facts,
            self.config.collection_prefs,
        ]
        return backfill_hierarchy_payloads(
            self.qdrant,
            collections,
            user_id=user_id,
            dry_run=dry_run,
            page_size=max(1, int(batch_size)),
        )


    def get_memories(
        self,
        user_id: str,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 100,
        raise_on_error: bool = False,
    ) -> list[Memory]:
        """Get memories with advanced filtering (without semantic search), newest first.

        This preserves the long-standing SDK signature; use
        :meth:`get_memories_paginated` to request an offset page.
        """
        return self._get_memories_page(
            user_id=user_id,
            filters=filters,
            limit=limit,
            raise_on_error=raise_on_error,
            offset=0,
        )

    def get_memories_paginated(
        self,
        user_id: str,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 100,
        raise_on_error: bool = False,
        offset: int = 0,
    ) -> list[Memory]:
        """Get one offset page of memories with advanced filtering, newest first."""
        return self._get_memories_page(
            user_id=user_id,
            filters=filters,
            limit=limit,
            raise_on_error=raise_on_error,
            offset=offset,
        )

    def _get_memories_page(
        self,
        user_id: str,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 100,
        raise_on_error: bool = False,
        offset: int = 0,
    ) -> list[Memory]:
        """Internal offset-aware implementation for get_memories wrappers.

        Args:
            user_id: User ID to filter by
            filters: Optional filters:
                - type: Memory type (str or list)
                - tags: Tags to filter by (str or list)
                - session_id: Session ID
                - min_importance: Minimum importance score
                - max_importance: Maximum importance score
                - include_expired: Include expired memories (default: False)
            limit: Maximum number of memories to return
            raise_on_error: Raise if the query fails instead of returning an empty list

        Returns:
            List of Memory objects
        """

        # Start telemetry trace
        trace_id = self.telemetry.start_trace(
            operation=OperationType.GET,
            user_id=user_id,
            filters=filters,
            limit=limit,
        )

        try:
            from hippocampai.utils.time import parse_iso_datetime

            filters = dict(filters or {})
            include_expired = filters.pop("include_expired", False)
            include_quarantined = filters.pop("include_quarantined", False)
            min_importance = filters.pop("min_importance", None)
            max_importance = filters.pop("max_importance", None)
            session_id_filter = filters.pop("session_id", None)
            created_after = filters.pop("created_after", None)
            created_before = filters.pop("created_before", None)

            # Session scope narrows the user's memories; it must never widen
            # the query to a different user's data.
            qdrant_filters = {"user_id": user_id}
            if session_id_filter:
                qdrant_filters["session_id"] = session_id_filter

            if "type" in filters:
                qdrant_filters["type"] = filters["type"]
            if "tags" in filters:
                qdrant_filters["tags"] = filters["tags"]

            def matches(memory: Memory) -> bool:
                """Apply the filters that are not part of the Qdrant query."""
                if not include_expired and memory.is_expired():
                    return False
                if (
                    memory.metadata.get("lineage_invalid")
                    or memory.metadata.get("lineage_status") == "invalid"
                ):
                    return False
                if not include_quarantined and memory.is_quarantined:
                    return False
                if (
                    memory.metadata.get("lineage_invalid")
                    or memory.metadata.get("lineage_status") == "invalid"
                ):
                    return False
                if min_importance is not None and memory.importance < min_importance:
                    return False
                if max_importance is not None and memory.importance > max_importance:
                    return False
                if created_after is not None:
                    lower = (
                        created_after
                        if isinstance(created_after, datetime)
                        else parse_iso_datetime(str(created_after))
                    )
                    if memory.created_at < lower:
                        return False
                if created_before is not None:
                    upper = (
                        created_before
                        if isinstance(created_before, datetime)
                        else parse_iso_datetime(str(created_before))
                    )
                    if memory.created_at > upper:
                        return False
                return True

            # Fetch the newest matches from both collections
            offset = max(0, int(offset))
            wanted = limit + offset
            memories: list[Memory] = []
            for coll in [self.config.collection_facts, self.config.collection_prefs]:
                self.telemetry.add_event(trace_id, f"fetch_from_{coll}", status="in_progress")
                fetch_limit = wanted
                while True:
                    results = self.qdrant.scroll(
                        collection_name=coll,
                        filters=qdrant_filters,
                        limit=fetch_limit,
                        newest_first=True,
                    )
                    matching = [m for m in (Memory(**d["payload"]) for d in results) if matches(m)]
                    if len(matching) >= wanted or len(results) < fetch_limit:
                        break
                    # Filtered-out memories used up part of the limit, so look further back
                    fetch_limit *= 4
                memories.extend(matching)
                self.telemetry.add_event(
                    trace_id, f"fetch_from_{coll}", status="success", count=len(results)
                )

            excluded = self._visibility_excluded_ids(user_id, [memory.id for memory in memories])
            memories = [memory for memory in memories if memory.id not in excluded]
            # Sort by creation date (most recent first)
            memories.sort(key=lambda m: m.created_at, reverse=True)
            memories = memories[offset : offset + limit]

            logger.info(f"Retrieved {len(memories)} memories for user {user_id}")
            self.telemetry.end_trace(trace_id, status="success", result={"count": len(memories)})
            return memories

        except Exception as e:
            logger.error(f"Failed to get memories: {e}")
            self.telemetry.end_trace(trace_id, status="error", result={"error": str(e)})
            if raise_on_error:
                raise
            return []

    def expire_memories(self, user_id: Optional[str] = None) -> int:
        """Remove expired memories.

        Args:
            user_id: Optional user ID to filter by (if None, expires for all users)

        Returns:
            Number of memories expired
        """

        # Start telemetry trace
        trace_id = self.telemetry.start_trace(
            operation=OperationType.EXPIRE,
            user_id=user_id or "all",
        )

        try:
            expired_count = 0
            filters = {"user_id": user_id} if user_id else {}

            seen_expired: set[str] = set()
            for coll in [self.config.collection_facts, self.config.collection_prefs]:
                self.telemetry.add_event(trace_id, f"scan_{coll}", status="in_progress")
                if hasattr(self.qdrant, "scroll_all"):
                    results = self.qdrant.scroll_all(
                        collection_name=coll, filters=filters, page_size=1000
                    )
                else:
                    results = self.qdrant.scroll(
                        collection_name=coll,
                        filters=filters,
                        limit=100000,
                    )

                expired_ids = []
                for data in results:
                    memory_id = str(data.get("id") or "")
                    payload = data.get("payload") or {}
                    if not memory_id or memory_id in seen_expired:
                        continue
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
                    if memory.is_expired():
                        seen_expired.add(memory_id)
                        expired_ids.append(memory_id)

                for memory_id in expired_ids:
                    if self._delete_memory(memory_id, user_id=user_id, reason="expired"):
                        expired_count += 1

                self.telemetry.add_event(
                    trace_id, f"scan_{coll}", status="success", expired=len(expired_ids)
                )

            logger.info(f"Expired {expired_count} memories")
            self.telemetry.end_trace(
                trace_id, status="success", result={"expired_count": expired_count}
            )
            return expired_count

        except Exception as e:
            logger.error(f"Failed to expire memories: {e}")
            self.telemetry.end_trace(trace_id, status="error", result={"error": str(e)})
            return 0

    # === BATCH OPERATIONS ===

    def add_memories(
        self,
        memories: list[dict[str, Any]],
        user_id: str,
        session_id: Optional[str] = None,
    ) -> list[Memory]:
        """Batch add multiple memories using batched embedding and bulk upsert.

        Preserves the single-record semantics (categorization, validation,
        exact-duplicate skipping, durable mutation reservations/versions,
        graph/TMS hooks and telemetry) while embedding the whole request once,
        performing one batched ANN duplicate lookup per collection, and writing
        all points in bounded bulk upserts. Use this path instead of repeated
        ``remember`` calls for ingestion workloads.
        """
        if not memories:
            return []
        self._ensure_write_barrier_open()
        trace_id = self.telemetry.start_trace(
            operation=OperationType.REMEMBER,
            user_id=user_id,
            session_id=session_id,
            batch_size=len(memories),
        )
        try:
            base_items: list[tuple[int, Memory, dict[str, Any]]] = []
            for idx, mem_data in enumerate(memories):
                item_user = str(mem_data.get("user_id") or user_id)
                memory = self._create_initial_memory(
                    text=mem_data.get("text", ""),
                    user_id=item_user,
                    session_id=mem_data.get("session_id", session_id),
                    type=mem_data.get("type", "fact"),
                    importance=mem_data.get("importance"),
                    tags=mem_data.get("tags"),
                    ttl_days=mem_data.get("ttl_days"),
                    agent_id=mem_data.get("agent_id"),
                    run_id=mem_data.get("run_id"),
                    visibility=mem_data.get("visibility"),
                    metadata=mem_data.get("metadata"),
                    confidence=mem_data.get("confidence"),
                )
                base_items.append((idx, memory, mem_data))

            memory_objects = [memory for _idx, memory, _data in base_items]
            # Overlap batched embedding with metadata snapshotting, identity
            # digests and request-digest preparation (pure CPU JSON/hash work).
            with ThreadPoolExecutor(max_workers=1) as embed_executor:
                embed_future = embed_executor.submit(
                    self.embedder.encode, [memory.text for memory in memory_objects]
                )
                prepared: list[
                    tuple[
                        int,
                        Memory,
                        dict[str, Any],
                        dict[str, Any],
                        dict[str, Any],
                        str,
                        Optional[str],
                        str,
                        str,
                    ]
                ] = []
                for idx, memory, mem_data in base_items:
                    snapshot = memory.model_dump(mode="json")
                    text_sha256 = hashlib.sha256(memory.text.encode("utf-8")).hexdigest()
                    identity_key: Optional[str] = None
                    if memory.expires_at is None:
                        identity_fields = {
                            field: snapshot.get(field)
                            for field in (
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
                        identity_fields["text_sha256"] = text_sha256
                        identity_key = hashlib.sha256(
                            json.dumps(
                                identity_fields, sort_keys=True, default=str
                            ).encode()
                        ).hexdigest()
                    collection = memory.collection_name(
                        self.config.collection_facts, self.config.collection_prefs
                    )
                    request_digest = request_hash(
                        {
                            "op": "create",
                            "memory_id": memory.id,
                            "user_id": memory.user_id,
                            "collection": collection,
                            "text_sha256": text_sha256,
                        }
                    )
                    # The durable ledger stores only the canonical memory
                    # snapshot; the regenerable hierarchy descriptor remains in
                    # Qdrant/lexical payloads. Restore/replay rebuilds excerpts
                    # deterministically from raw text, cutting mutation-log
                    # write amplification for long session memories.
                    ledger_snapshot = (
                        {k: v for k, v in snapshot.items() if k != "hierarchy"}
                        if "hierarchy" in snapshot
                        else snapshot
                    )
                    prepared.append(
                        (
                            idx,
                            memory,
                            mem_data,
                            snapshot,
                            ledger_snapshot,
                            text_sha256,
                            identity_key,
                            collection,
                            request_digest,
                        )
                    )
                vectors = embed_future.result()
            vector_list = [np.asarray(vector) for vector in vectors]
            if len(vector_list) != len(memory_objects):
                raise RuntimeError("Batch embedder returned unexpected vector count")

            dup_map: dict[str, tuple[str, list[str]]] = {}
            if hasattr(self.deduplicator, "check_duplicates_batch"):
                try:
                    dup_map = self.deduplicator.check_duplicates_batch(
                        memory_objects, vector_list
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Batch duplicate detection fell back to per-item: %s", exc)
                    dup_map = {}

            results: list[Optional[Memory]] = [None] * len(memories)
            seen_identity: dict[str, Memory] = {}
            pending: list[dict[str, Any]] = []
            coordinator = getattr(self, "mutation_coordinator", None)
            lease_seconds = float(
                getattr(getattr(self, "config", None), "mutation_lease_seconds", 60.0)
            )
            batch_owner = self._mutation_owner("batch")
            for (
                idx,
                memory,
                mem_data,
                snapshot,
                ledger_snapshot,
                text_sha256,
                identity_key,
                collection,
                request_digest,
            ) in prepared:
                if identity_key is not None:
                    existing_in_batch = seen_identity.get(identity_key)
                    if existing_in_batch is not None:
                        results[idx] = existing_in_batch
                        continue
                    seen_identity[identity_key] = memory

                matched = dup_map.get(memory.id)
                if matched is None:
                    try:
                        matched = self.deduplicator.check_duplicate(
                            memory, memory.user_id, vector_list[idx]
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("Duplicate check failed for %s: %s", memory.id, exc)
                        matched = ("store", [])
                action, duplicate_ids = matched
                if action in ("skip", "update") and duplicate_ids:
                    candidate_id = duplicate_ids[0]
                    if coordinator is not None and coordinator.is_tombstoned(candidate_id):
                        duplicate_of = None
                    else:
                        duplicate_of = self.get_memory(candidate_id, raise_on_error=True)
                    if duplicate_of is not None and same_memory_identity(
                        memory, duplicate_of.model_dump(mode="json")
                    ):
                        results[idx] = duplicate_of
                        continue

                collection = collection or memory.collection_name(
                    self.config.collection_facts, self.config.collection_prefs
                )
                # Coordinator batch reservation validates tombstones once for the
                # whole batch in one durable query (instead of one SQLite
                # connection per item) before any operation is reserved.
                pending.append(
                    {
                        "slot": idx,
                        "memory": memory,
                        "snapshot": snapshot,
                        "ledger_snapshot": ledger_snapshot,
                        "vector": vector_list[idx],
                        "collection": collection,
                        "owner": batch_owner,
                        "durable_id": None,
                        "fencing_token": None,
                        "importance_arg": mem_data.get("importance"),
                        "request_digest": request_digest,
                    }
                )

            if pending and coordinator is not None:
                batch_requests: list[dict[str, Any]] = []
                for item in pending:
                    memory = item["memory"]
                    payload = {
                        "memory": item["ledger_snapshot"],
                        "collection": item["collection"],
                    }
                    batch_requests.append(
                        {
                            "user_id": memory.user_id,
                            "memory_id": memory.id,
                            "payload": payload,
                            "request_digest": item["request_digest"],
                            "claim_owner": item["owner"],
                            "lease_seconds": lease_seconds,
                        }
                    )
                batch_records = coordinator.begin_create_many(batch_requests)
                for item, record in zip(pending, batch_records, strict=True):
                    item["durable_id"] = record.operation_id
                    item["fencing_token"] = record.fencing_token

            users = {item["memory"].user_id for item in pending}
            succeeded: list[dict[str, Any]] = []
            if pending:
                with ExitStack() as stack:
                    for lock_user in sorted(users):
                        stack.enter_context(self.write_lock(lock_user))
                    by_collection: dict[str, list[dict[str, Any]]] = {}
                    for item in pending:
                        by_collection.setdefault(item["collection"], []).append(item)
                    failed_items: list[tuple[dict[str, Any], Exception]] = []
                    for collection, items in by_collection.items():
                        payloads: list[dict[str, Any]] = [
                            {
                                **item["snapshot"],
                                "embed_model": self.config.embed_model,
                            }
                            for item in items
                        ]
                        bulk_failed: Optional[Exception] = None
                        try:
                            self.qdrant.bulk_upsert(
                                collection_name=collection,
                                ids=[item["memory"].id for item in items],
                                vectors=[item["vector"] for item in items],
                                payloads=payloads,
                            )
                        except Exception as exc:  # noqa: BLE001
                            bulk_failed = exc
                        if bulk_failed is None:
                            succeeded.extend(items)
                        else:
                            logger.warning(
                                "Batch bulk upsert failed for %s (%s); retrying items individually",
                                collection,
                                type(bulk_failed).__name__,
                            )
                            for item in items:
                                try:
                                    self.qdrant.upsert(
                                        collection_name=collection,
                                        id=item["memory"].id,
                                        vector=item["vector"],
                                        payload={**item["snapshot"], "embed_model": self.config.embed_model},
                                    )
                                    succeeded.append(item)
                                except Exception as item_error:  # noqa: BLE001
                                    failed_items.append((item, item_error))
                    if coordinator is not None:
                        completion_items = [
                            item
                            for item in succeeded
                            if item["durable_id"] is not None
                        ]
                        if completion_items:
                            completions = []
                            for item in completion_items:
                                memory = item["memory"]
                                completions.append(
                                    {
                                        "operation_id": item["durable_id"],
                                        "result": item["ledger_snapshot"],
                                        "mark_version": {
                                            "memory_id": memory.id,
                                            "user_id": memory.user_id,
                                            "collection": item["collection"],
                                            "create": True,
                                            "deleted": False,
                                        },
                                        "fencing_token": item["fencing_token"],
                                        "owner": item["owner"],
                                    }
                                )
                            try:
                                coordinator.complete_many(completions)
                            except Exception:
                                # Preserve per-item stale/lease semantics and
                                # restore committed snapshots on stale failure.
                                for item, completion in zip(
                                    completion_items, completions, strict=True
                                ):
                                    memory = item["memory"]
                                    collection = item["collection"]
                                    try:
                                        coordinator.complete(
                                            completion["operation_id"],
                                            result=completion["result"],
                                            mark_version=completion["mark_version"],
                                            fencing_token=completion["fencing_token"],
                                            owner=completion["owner"],
                                        )
                                    except StaleOperationError:
                                        self._restore_latest_committed_sync(
                                            memory.id, collection, memory.user_id, coordinator
                                        )
                                        raise
                    for item in succeeded:
                        results[item["slot"]] = item["memory"]

                    if failed_items:
                        for item, failed_exc in failed_items:
                            if coordinator is not None and item["durable_id"] is not None:
                                try:
                                    coordinator.fail(
                                        item["durable_id"],
                                        str(failed_exc),
                                        retryable=True,
                                        fencing_token=item["fencing_token"],
                                        owner=item["owner"],
                                    )
                                except StaleOperationError:
                                    pass
                        raise failed_items[0][1]

            created_memories: list[Memory] = [
                memory for memory in results if memory is not None
            ]
            if succeeded:
                self._clear_recreated_collection_lexical()
                self.retriever.add_many_to_corpus(
                    [
                        (
                            item["memory"].id,
                            item["memory"].text,
                            item["collection"],
                            item["memory"].user_id,
                            {
                                **item["snapshot"],
                                "embed_model": self.config.embed_model,
                            },
                        )
                        for item in succeeded
                    ]
                )
                for uid in sorted({str(item["memory"].user_id) for item in succeeded}):
                    self.retriever.finalize_lexical_write(uid)
                for item in succeeded:
                    memory = item["memory"]
                    # New UUID memories without lineage references need no
                    # provenance record/read; only link-bearing writes update
                    # the reverse-reference index.
                    metadata = getattr(memory, "metadata", None)
                    if isinstance(metadata, dict):
                        try:
                            refs = self._get_provenance_index().referenced_ids(
                                memory.id, metadata
                            )
                        except Exception:  # noqa: BLE001
                            refs = set()
                        if refs:
                            self._index_provenance_references(memory)
                    if self.config.enable_realtime_graph:
                        self._update_knowledge_graph(memory, item["vector"])
                    if self.truth_maintenance:
                        try:
                            importance_arg = item["importance_arg"]
                            self.truth_maintenance.evaluate_belief(
                                memory_id=memory.id,
                                text=memory.text,
                                user_id=memory.user_id,
                                confidence=(
                                    importance_arg / 10.0 if importance_arg is not None else 0.5
                                ),
                                justification_type="direct_observation",
                            )
                        except Exception as tms_err:  # noqa: BLE001
                            logger.warning(f"TMS belief evaluation failed: {tms_err}")
                    self._track_memory_creation(
                        memory, memory.user_id, session_id, memory.tags, False
                    )
                    self._track_prometheus_metrics(memory)
                    if self.config.enable_triggers:
                        try:
                            from hippocampai.triggers.trigger_manager import TriggerEvent

                            self.trigger_manager.evaluate_triggers(
                                event=TriggerEvent.ON_REMEMBER,
                                memory_data=item["snapshot"],
                                user_id=memory.user_id,
                            )
                        except Exception as trigger_err:  # noqa: BLE001
                            logger.warning(f"Trigger evaluation failed: {trigger_err}")
            else:
                # Persisted duplicates are still returned to the caller.
                for _idx, memory, _data, _snapshot, *_rest in prepared:
                    if results[_idx] is None:
                        results[_idx] = memory
                created_memories = [memory for memory in results if memory is not None]

            self.telemetry.end_trace(
                trace_id,
                status="success",
                result={
                    "created": len(succeeded),
                    "returned": len(created_memories),
                },
            )
            return created_memories
        except Exception as e:
            self.telemetry.end_trace(trace_id, status="error", result={"error": str(e)})
            raise

    def delete_memories(self, memory_ids: list[str], user_id: Optional[str] = None) -> int:
        """Batch delete multiple memories.

        Args:
            memory_ids: List of memory IDs to delete
            user_id: Optional user ID for authorization

        Returns:
            Number of memories successfully deleted
        """
        trace_id = self.telemetry.start_trace(
            operation=OperationType.DELETE,
            user_id=user_id or "system",
            batch_size=len(memory_ids),
        )

        deleted_count = 0

        try:
            for memory_id in memory_ids:
                if self.delete_memory(memory_id, user_id):
                    deleted_count += 1

            self.telemetry.end_trace(trace_id, status="success", result={"deleted": deleted_count})
            return deleted_count

        except Exception as e:
            self.telemetry.end_trace(trace_id, status="error", result={"error": str(e)})
            raise

    # === GRAPH OPERATIONS ===

    def add_relationship(
        self,
        source_id: str,
        target_id: str,
        relation_type: RelationType,
        weight: float = 1.0,
    ) -> bool:
        """Add a relationship between two memories.

        Args:
            source_id: Source memory ID
            target_id: Target memory ID
            relation_type: Type of relationship
            weight: Relationship weight/strength

        Returns:
            True if successful
        """
        # Add audit entry
        if self.version_control:
            self.version_control.add_audit_entry(
                memory_id=source_id,
                change_type=ChangeType.RELATIONSHIP_ADDED,
                metadata={"target_id": target_id, "relation_type": relation_type.value},
            )

        result: bool = self.graph.add_relationship(source_id, target_id, relation_type, weight)
        return result

    def get_related_memories(
        self,
        memory_id: str,
        relation_types: Optional[list[RelationType]] = None,
        max_depth: int = 1,
    ) -> list[tuple]:
        """Get memories related to a given memory.

        Args:
            memory_id: Source memory ID
            relation_types: Filter by specific relation types
            max_depth: How many hops to traverse

        Returns:
            List of (memory_id, relation_type, weight) tuples
        """
        return cast(
            list[tuple], self.graph.get_related_memories(memory_id, relation_types, max_depth)
        )

    def get_memory_clusters(self, user_id: str) -> list[set]:
        """Find clusters of related memories.

        Args:
            user_id: User ID to filter by

        Returns:
            List of memory ID sets (clusters)
        """
        return cast(list[set], self.graph.get_clusters(user_id))

    def export_graph_to_json(
        self, file_path: str, user_id: Optional[str] = None, indent: int = 2
    ) -> str:
        """Export memory graph to a JSON file for persistence.

        Args:
            file_path: Path where the JSON file will be saved
            user_id: Optional user ID to export only a specific user's graph
            indent: JSON indentation level (default: 2)

        Returns:
            The file path where the graph was saved

        Example:
            >>> client.export_graph_to_json("memory_graph.json")
            >>> client.export_graph_to_json("alice_graph.json", user_id="alice")
        """
        path: str = self.graph.export_to_json(file_path, user_id, indent)
        return path

    def import_graph_from_json(self, file_path: str, merge: bool = True) -> dict:
        """Import memory graph from a JSON file.

        Args:
            file_path: Path to the JSON file to import
            merge: If True, merge with existing graph; if False, replace existing graph

        Returns:
            Dictionary with import statistics including:
            - file_path: Path that was imported
            - nodes_before/after: Node counts before and after import
            - edges_before/after: Edge counts before and after import
            - nodes_imported: Number of nodes in the imported file
            - edges_imported: Number of edges in the imported file
            - merged: Whether the graph was merged or replaced

        Raises:
            FileNotFoundError: If the file doesn't exist
            ValueError: If the file contains invalid graph format

        Example:
            >>> stats = client.import_graph_from_json("memory_graph.json")
            >>> print(f"Imported {stats['nodes_imported']} nodes")
            >>> stats = client.import_graph_from_json("backup.json", merge=False)
        """
        stats: dict[Any, Any] = self.graph.import_from_json(file_path, merge)
        return stats

    # === VERSION CONTROL ===

    def get_memory_history(self, memory_id: str) -> list:
        """Get version history for a memory.

        Args:
            memory_id: Memory ID

        Returns:
            List of MemoryVersion objects
        """
        return cast(list, self.version_control.get_version_history(memory_id))

    def rollback_memory(self, memory_id: str, version_number: int) -> Optional[Memory]:
        """Rollback memory to a previous version.

        Args:
            memory_id: Memory ID
            version_number: Version to rollback to

        Returns:
            Updated Memory object or None
        """
        data = self.version_control.rollback(memory_id, version_number)
        if data:
            # Update the memory
            return self.update_memory(
                memory_id=memory_id,
                text=data.get("text"),
                importance=data.get("importance"),
                tags=data.get("tags"),
            )

        return None

    # === AUDIT TRAIL ===

    def get_audit_trail(
        self,
        memory_id: Optional[str] = None,
        user_id: Optional[str] = None,
        change_type: Optional[ChangeType] = None,
        limit: int = 100,
    ) -> list[AuditEntry]:
        """Get audit trail entries.

        Args:
            memory_id: Filter by memory ID
            user_id: Filter by user ID
            change_type: Filter by change type
            limit: Maximum entries to return

        Returns:
            List of AuditEntry objects
        """
        entries: list[Any] = self.version_control.get_audit_trail(
            memory_id, user_id, change_type, limit
        )
        return entries

    # === MEMORY ACCESS TRACKING ===

    def track_memory_access(self, memory_id: str, user_id: str) -> None:
        """Track memory access by updating only access metadata (no stale snapshot).

        Concurrent text/trust/deletion updates must never be overwritten by a
        read-triggered full-payload write, and deleted/retracted memories must
        not be resurrected or reinforced.
        """
        coordinator = getattr(self, "mutation_coordinator", None)
        if coordinator is not None and coordinator.is_tombstoned(memory_id):
            return
        for coll in [self.config.collection_facts, self.config.collection_prefs]:
            memory_data = self.qdrant.get(coll, memory_id)
            if not memory_data:
                continue
            payload = memory_data.get("payload") or {}
            if payload.get("user_id") not in (None, user_id):
                return
            if not is_active_payload(payload):
                return
            access_count = int(payload.get("access_count") or 0) + 1
            last_accessed_at = datetime.now(timezone.utc).isoformat()
            self.qdrant.update(
                coll,
                memory_id,
                {"access_count": access_count, "last_accessed_at": last_accessed_at},
            )
            if self.version_control:
                self.version_control.add_audit_entry(
                    memory_id=memory_id,
                    change_type=ChangeType.ACCESSED,
                    user_id=user_id,
                )
            return

    # === SNAPSHOT MANAGEMENT ===

    def create_snapshot(self, collection: str = "facts") -> str:
        """Create a snapshot of a memory collection.

        Args:
            collection: "facts" or "prefs"

        Returns:
            Snapshot name/ID
        """
        coll_name = (
            self.config.collection_facts if collection == "facts" else self.config.collection_prefs
        )

        snapshot_name: str = self.qdrant.create_snapshot(coll_name)
        logger.info(f"Created snapshot: {snapshot_name} for collection {coll_name}")
        return snapshot_name

    def purge_snapshots(self, collection: Optional[str] = None) -> dict[str, Any]:
        """Delete stored snapshots after retention/forgetting cleanup.

        Args:
            collection: "facts", "prefs", or None for both collections.

        Returns:
            Dictionary with deleted snapshot names and errors per collection.
        """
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

    # === CONTEXT INJECTION ===

    def inject_context(
        self,
        prompt: str,
        query: str,
        user_id: str,
        k: int = 5,
        template: str = "default",
    ) -> str:
        """Inject relevant memories into a prompt.

        Args:
            prompt: Original prompt/query
            query: Query to find relevant memories
            user_id: User ID
            k: Number of memories to inject
            template: Formatting template

        Returns:
            Prompt with injected context
        """
        # Retrieve relevant memories
        results = self.recall(query, user_id, k=k)

        # Track access
        for result in results:
            self.track_memory_access(result.memory.id, user_id)

        # Inject into prompt
        self.context_injector.template = template
        injected_prompt: str = self.context_injector.inject_retrieval_results(prompt, results)
        return injected_prompt

    # === ADVANCED FILTERS ===

    def get_memories_advanced(
        self,
        user_id: str,
        filters: Optional[dict[str, Any]] = None,
        sort_by: str = "created_at",  # created_at, importance, access_count
        sort_order: str = "desc",
        limit: int = 100,
    ) -> list[Memory]:
        """Get memories with advanced filtering and sorting.

        Args:
            user_id: User ID
            filters: Advanced filters (supports all get_memories filters plus metadata filters)
            sort_by: Field to sort by
            sort_order: "asc" or "desc"
            limit: Maximum results

        Returns:
            List of Memory objects
        """
        # Get base memories
        memories = self.get_memories(user_id, filters, limit=limit * 2)  # Get more for sorting

        # Apply metadata filters if provided
        if filters and "metadata" in filters:
            metadata_filters = filters["metadata"]
            filtered_memories = []

            for mem in memories:
                match = True
                for key, value in metadata_filters.items():
                    if key not in mem.metadata or mem.metadata[key] != value:
                        match = False
                        break
                if match:
                    filtered_memories.append(mem)

            memories = filtered_memories

        # Sort
        reverse = sort_order == "desc"
        if sort_by == "importance":
            memories.sort(key=lambda m: m.importance, reverse=reverse)
        elif sort_by == "access_count":
            memories.sort(key=lambda m: m.access_count, reverse=reverse)
        else:  # created_at
            memories.sort(key=lambda m: m.created_at, reverse=reverse)

        return memories[:limit]

    # === SCHEDULER METHODS ===

    def start_scheduler(self) -> None:
        """Start the background scheduler for memory maintenance tasks."""
        if self.scheduler:
            self.scheduler.start()
            logger.info("Background scheduler started")
        else:
            logger.warning(
                "Scheduler not initialized (enable_scheduler=False or enable_telemetry=False)"
            )

    def stop_scheduler(self) -> None:
        """Stop the background scheduler."""
        if self.scheduler:
            self.scheduler.stop()
            logger.info("Background scheduler stopped")

    def get_scheduler_status(self) -> dict[Any, Any]:
        """Get scheduler status and job information."""
        if self.scheduler:
            status: dict[Any, Any] = self.scheduler.get_job_status()
            return status
        return {"status": "not_initialized", "jobs": []}

    def _build_consolidation_plans(
        self,
        similarity_threshold: float = 0.85,
        user_id: Optional[str] = None,
        *,
        use_llm: bool = True,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Build consolidation plans without mutating storage."""
        consolidator = self.consolidator if use_llm else MemoryConsolidator(llm=None)
        all_memories: list[Memory] = []
        for coll in [self.config.collection_facts, self.config.collection_prefs]:
            results = self.qdrant.scroll(
                collection_name=coll,
                filters={"user_id": user_id} if user_id else {},
                limit=10000,
            )
            for data in results:
                memory = Memory(**data["payload"])
                if memory.is_expired() or memory.is_archived:
                    continue
                if user_id is not None and memory.user_id != user_id:
                    continue
                all_memories.append(memory)

        by_user: dict[str, list[Memory]] = {}
        for memory in all_memories:
            by_user.setdefault(memory.user_id, []).append(memory)

        plans: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        for owner, memories in by_user.items():
            if len(memories) < 2:
                continue
            for cluster in self._find_similar_clusters(memories, similarity_threshold):
                if len(cluster) < 2:
                    continue
                cluster_ids = [memory.id for memory in cluster]
                from hippocampai.pipeline.safeguards import AutonomousActionGuard

                guard_decision = AutonomousActionGuard().check_consolidation(cluster)
                if not guard_decision.allowed:
                    skipped.append(
                        {
                            "user_id": owner,
                            "memory_ids": cluster_ids,
                            "reason": guard_decision.reason,
                        }
                    )
                    continue
                consolidated = consolidator.consolidate(cluster)
                if consolidated is None:
                    skipped.append(
                        {
                            "user_id": owner,
                            "memory_ids": cluster_ids,
                            "reason": "consolidation_failed",
                        }
                    )
                    continue
                plans.append(
                    {
                        "user_id": owner,
                        "cluster": cluster,
                        "consolidated": consolidated,
                        "memory_ids": cluster_ids,
                        "tokens_before": sum(
                            memory.token_count or Memory.estimate_tokens(memory.text)
                            for memory in cluster
                        ),
                        "tokens_after": Memory.estimate_tokens(consolidated.text),
                    }
                )
        return plans, skipped

    def preview_consolidation(
        self,
        similarity_threshold: float = 0.85,
        user_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Preview consolidation decisions, evidence and provenance without writes."""
        plans, skipped = self._build_consolidation_plans(
            similarity_threshold, user_id, use_llm=False
        )
        return {
            "dry_run": True,
            "clusters_found": len(plans),
            "would_consolidate": len(plans),
            "clusters": [
                {
                    "user_id": plan["user_id"],
                    "memory_ids": plan["memory_ids"],
                    "merged_text": plan["consolidated"].text,
                    "merged_type": plan["consolidated"].type.value,
                    "importance": plan["consolidated"].importance,
                    "tags": plan["consolidated"].tags,
                    "tokens_before": plan["tokens_before"],
                    "tokens_after": plan["tokens_after"],
                    "provenance": plan["consolidated"].metadata,
                    "decision": "consolidate",
                }
                for plan in plans
            ],
            "skipped": skipped,
        }

    def consolidate_all_memories(
        self,
        similarity_threshold: float = 0.85,
        dry_run: bool = False,
        user_id: Optional[str] = None,
    ) -> int:
        """Consolidate similar memories with evidence preservation and safe ordering.

        Args:
            similarity_threshold: Minimum similarity score to consider memories for consolidation
            dry_run: Preview and count eligible clusters without changing storage
            user_id: Optional owner scope; when omitted, all users are processed

        Returns:
            Number of memory clusters consolidated (or eligible when dry_run=True)
        """
        consolidated_count = 0

        try:
            plans, _ = self._build_consolidation_plans(
                similarity_threshold, user_id, use_llm=not dry_run
            )
            if dry_run:
                return len(plans)

            for plan in plans:
                owner = plan["user_id"]
                cluster = plan["cluster"]
                consolidated = plan["consolidated"]
                old_ids = [memory.id for memory in cluster]

                # Store the merged memory first with a temporary identity, then
                # attach provenance metadata. Originals are deleted only after
                # the merged record and provenance are durably persisted.
                try:
                    stored = self.remember(
                        text=consolidated.text,
                        user_id=consolidated.user_id,
                        session_id=consolidated.session_id,
                        type=consolidated.type.value,
                        importance=consolidated.importance,
                        tags=consolidated.tags,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Consolidation store failed for user %s: %s", owner, exc)
                    continue
                if stored is None:
                    continue

                reused_source = stored.id in old_ids
                try:
                    updated = self.update_memory(
                        stored.id,
                        importance=consolidated.importance,
                        tags=consolidated.tags,
                        metadata=dict(consolidated.metadata),
                        raise_on_error=False,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Consolidation provenance update failed: %s", exc)
                    updated = None
                if updated is None:
                    if not reused_source:
                        try:
                            self.delete_memory(stored.id, user_id=owner)
                        except Exception as rollback_exc:  # noqa: BLE001
                            logger.warning(
                                "Rollback of unprovenanced consolidated memory %s failed: %s",
                                stored.id,
                                rollback_exc,
                            )
                    logger.warning(
                        "Preserved originals for user %s because provenance update failed", owner
                    )
                    continue

                to_delete = [memory_id for memory_id in old_ids if memory_id != stored.id]
                deleted = 0
                if to_delete:
                    exempt = getattr(self, "_lineage_invalidation_exempt_ids", None)
                    created_exempt = exempt is None
                    if exempt is None:
                        exempt = set()
                        self._lineage_invalidation_exempt_ids = exempt
                    exempt.add(stored.id)
                    try:
                        deleted = self.delete_memories(to_delete, owner)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Consolidation cleanup failed for user %s: %s", owner, exc)
                        deleted = 0
                    finally:
                        exempt.discard(stored.id)
                        if created_exempt and not exempt:
                            try:
                                delattr(self, "_lineage_invalidation_exempt_ids")
                            except AttributeError:
                                pass
                if to_delete and deleted != len(to_delete):
                    logger.warning(
                        "Consolidation partially cleaned user %s: %d/%d originals deleted",
                        owner,
                        deleted,
                        len(to_delete),
                    )
                    continue

                consolidated_count += 1
                logger.info(
                    "Consolidated %d memories for user %s (strategy=%s)",
                    len(cluster),
                    owner,
                    consolidated.metadata.get("consolidation_strategy", "unknown"),
                )

            logger.info("Total consolidation completed: %d clusters", consolidated_count)
            return consolidated_count

        except Exception as e:
            logger.error(f"Consolidation failed: {e}", exc_info=True)
            return consolidated_count

    def _find_similar_clusters(
        self, memories: list[Memory], threshold: float = 0.85
    ) -> list[list[Memory]]:
        """Find clusters of similar memories.

        Args:
            memories: List of memories to cluster
            threshold: Similarity threshold

        Returns:
            List of memory clusters
        """
        if len(memories) < 2:
            return []

        clusters = []
        processed = set()

        for i, mem1 in enumerate(memories):
            if mem1.id in processed:
                continue

            # Start new cluster
            cluster = [mem1]
            processed.add(mem1.id)

            # Find similar memories
            for mem2 in memories[i + 1 :]:
                if mem2.id in processed:
                    continue

                # Check if same type
                if mem1.type != mem2.type:
                    continue

                # Calculate similarity using reranker
                try:
                    score = self.reranker.rerank_single(mem1.text, mem2.text)
                    if score >= threshold:
                        cluster.append(mem2)
                        processed.add(mem2.id)
                except Exception as e:
                    logger.warning(f"Reranking failed: {e}")
                    continue

            if len(cluster) > 1:
                clusters.append(cluster)

        return clusters

    def apply_importance_decay(self) -> int:
        """Apply importance decay to all memories based on age.

        This method is called by the scheduler for periodic decay.

        Returns:
            Number of memories updated
        """
        updated_count = 0

        try:
            now = datetime.now(timezone.utc)

            # Get half-lives from config
            half_lives = self.config.get_half_lives()

            # Process all memories
            for coll in [self.config.collection_facts, self.config.collection_prefs]:
                results = self.qdrant.scroll(
                    collection_name=coll,
                    filters={},
                    limit=10000,
                )

                for data in results:
                    memory = Memory(**data["payload"])

                    # Calculate age in days
                    age_days = (now - memory.created_at).total_seconds() / 86400

                    # Get half-life for memory type
                    half_life = half_lives.get(memory.type.value, 30)

                    # Calculate decay factor: importance * (0.5 ^ (age / half_life))
                    decay_factor = 0.5 ** (age_days / half_life)
                    new_importance = memory.importance * decay_factor

                    # Only update if decay is significant (> 0.1 change)
                    if abs(memory.importance - new_importance) > 0.1:
                        self.update_memory(
                            memory_id=memory.id,
                            importance=new_importance,
                        )
                        updated_count += 1

            logger.info(f"Importance decay completed: {updated_count} memories updated")

        except Exception as e:
            logger.error("Importance decay failed: %s", e, exc_info=True)

        # Single exit point satisfies S3516
        return updated_count

    # === SESSION MANAGEMENT ===

    def create_session(
        self,
        user_id: str,
        title: Optional[str] = None,
        parent_session_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        tags: Optional[list[str]] = None,
    ) -> Session:
        """Create a new conversation session.

        Args:
            user_id: User ID
            title: Optional session title
            parent_session_id: Optional parent session for hierarchical sessions
            metadata: Optional metadata
            tags: Optional tags

        Returns:
            Created Session object
        """
        return self.session_manager.create_session(
            user_id=user_id,
            title=title,
            parent_session_id=parent_session_id,
            metadata=metadata,
            tags=tags,
        )

    def get_session(self, session_id: str) -> Optional[Session]:
        """Get session by ID.

        Args:
            session_id: Session ID

        Returns:
            Session object or None if not found
        """
        return self.session_manager.get_session(session_id)

    def update_session(
        self,
        session_id: str,
        title: Optional[str] = None,
        summary: Optional[str] = None,
        status: Optional[SessionStatus] = None,
        metadata: Optional[dict[str, Any]] = None,
        tags: Optional[list[str]] = None,
    ) -> Optional[Session]:
        """Update session fields.

        Args:
            session_id: Session ID
            title: Optional new title
            summary: Optional summary
            status: Optional status
            metadata: Optional metadata to merge
            tags: Optional tags

        Returns:
            Updated Session or None if not found
        """
        return self.session_manager.update_session(
            session_id=session_id,
            title=title,
            summary=summary,
            status=status,
            metadata=metadata,
            tags=tags,
        )

    def track_session_message(
        self,
        session_id: str,
        text: str,
        user_id: str,
        type: str = "fact",
        importance: Optional[float] = None,
        tags: Optional[list[str]] = None,
        auto_boundary_detect: bool = True,
    ) -> Optional[Session]:
        """Track a message in a session and optionally detect boundaries.

        Args:
            session_id: Session ID
            text: Message text
            user_id: User ID
            type: Memory type
            importance: Optional importance score
            tags: Optional tags
            auto_boundary_detect: Whether to auto-detect session boundaries

        Returns:
            Updated Session or new Session if boundary detected
        """
        # Check for session boundary
        if auto_boundary_detect:
            boundary_detected, reason = self.session_manager.detect_session_boundary(
                session_id, text
            )
            if boundary_detected:
                logger.info(f"Session boundary detected: {reason}. Creating new session.")
                # Complete old session
                self.complete_session(session_id)
                # Create new session
                new_session = self.session_manager.create_session(
                    user_id=user_id,
                    title=f"Session continued from {session_id[:8]}",
                    parent_session_id=session_id,
                    metadata={"boundary_reason": reason, "previous_session": session_id},
                )
                session_id = new_session.id

        # Store memory
        memory = self.remember(
            text=text,
            user_id=user_id,
            session_id=session_id,
            type=type,
            importance=importance,
            tags=tags,
        )

        # Track in session
        session = self.session_manager.track_message(session_id, memory, auto_extract=True)

        return session

    def complete_session(self, session_id: str, generate_summary: bool = True) -> Optional[Session]:
        """Complete a session and generate summary.

        Args:
            session_id: Session ID
            generate_summary: Whether to generate summary

        Returns:
            Completed Session or None
        """
        return self.session_manager.complete_session(session_id, generate_summary)

    def search_sessions(
        self,
        query: str,
        user_id: Optional[str] = None,
        k: int = 10,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[SessionSearchResult]:
        """Search sessions by semantic similarity.

        Args:
            query: Search query
            user_id: Optional user ID filter
            k: Number of results
            filters: Optional filters (status, tags, etc.)

        Returns:
            List of SessionSearchResult objects
        """
        results: list[Any] = self.session_manager.search_sessions(query, user_id, k, filters)
        return results

    def get_user_sessions(
        self,
        user_id: str,
        status: Optional[SessionStatus] = None,
        limit: int = 50,
    ) -> list[Session]:
        """Get sessions for a user.

        Args:
            user_id: User ID
            status: Optional status filter
            limit: Maximum results

        Returns:
            List of Session objects sorted by date
        """
        sessions: list[Any] = self.session_manager.get_user_sessions(user_id, status, limit)
        return sessions

    def get_session_memories(self, session_id: str, limit: int = 100) -> list[Memory]:
        """Get all memories for a session.

        Args:
            session_id: Session ID
            limit: Maximum number of memories

        Returns:
            List of Memory objects
        """
        session = self.get_session(session_id)
        if session is None:
            return []
        return self.get_memories(
            user_id=session.user_id, filters={"session_id": session_id}, limit=limit
        )

    def get_child_sessions(self, parent_session_id: str) -> list[Session]:
        """Get child sessions of a parent session.

        Args:
            parent_session_id: Parent session ID

        Returns:
            List of child Session objects
        """
        children: list[Any] = self.session_manager.get_child_sessions(parent_session_id)
        return children

    def summarize_session(self, session_id: str, force: bool = False) -> Optional[str]:
        """Generate summary for a session.

        Args:
            session_id: Session ID
            force: Force re-summarization

        Returns:
            Generated summary or None
        """
        summary: Optional[str] = self.session_manager.summarize_session(session_id, force)
        return summary

    def extract_session_facts(self, session_id: str, force: bool = False) -> list:
        """Extract key facts from session.

        Args:
            session_id: Session ID
            force: Force re-extraction

        Returns:
            List of SessionFact objects
        """
        return cast(list, self.session_manager.extract_session_facts(session_id, force))

    def extract_session_entities(self, session_id: str, force: bool = False) -> dict[str, Any]:
        """Extract entities from session.

        Args:
            session_id: Session ID
            force: Force re-extraction

        Returns:
            Dictionary of entity_name -> Entity
        """
        entities: dict[str, Any] = self.session_manager.extract_session_entities(session_id, force)
        return entities

    def get_session_statistics(self, session_id: str) -> dict[str, Any]:
        """Get statistics for a session.

        Args:
            session_id: Session ID

        Returns:
            Dictionary with session statistics
        """
        stats: dict[str, Any] = self.session_manager.get_session_statistics(session_id)
        return stats

    def delete_session(self, session_id: str) -> bool:
        """Delete a session.

        Args:
            session_id: Session ID

        Returns:
            True if deleted successfully
        """
        deleted: bool = self.session_manager.delete_session(session_id)
        return deleted

    # === SMART MEMORY UPDATES & CLUSTERING ===

    def reconcile_user_memories(self, user_id: str) -> list[Memory]:
        """Reconcile and resolve conflicts in user's memories.

        Args:
            user_id: User ID

        Returns:
            List of reconciled memories
        """
        memories = self.get_memories(user_id, limit=1000)
        if not memories:
            return []

        reconciled: list[Any] = self.smart_updater.reconcile_memories(memories, user_id)

        logger.info(
            f"Reconciled {len(memories)} memories into {len(reconciled)} for user {user_id}"
        )
        return reconciled

    def cluster_user_memories(self, user_id: str, max_clusters: int = 10) -> list[MemoryCluster]:
        """Cluster user's memories by topics.

        Args:
            user_id: User ID
            max_clusters: Maximum number of clusters

        Returns:
            List of MemoryCluster objects
        """
        memories = self.get_memories(user_id, limit=1000)
        if not memories:
            return []

        clusters: list[Any] = self.categorizer.cluster_memories(memories, max_clusters=max_clusters)

        logger.info(
            f"Clustered {len(memories)} memories into {len(clusters)} topics for user {user_id}"
        )
        return clusters

    def suggest_memory_tags(self, memory: Memory, max_tags: int = 5) -> list[str]:
        """Suggest tags for a memory.

        Args:
            memory: Memory to suggest tags for
            max_tags: Maximum number of tags

        Returns:
            List of suggested tags
        """
        tags: list[str] = self.categorizer.suggest_tags(memory, max_tags=max_tags)
        return tags

    def refine_memory_quality(
        self, memory_id: str, context: Optional[str] = None
    ) -> Optional[Memory]:
        """Refine a memory's text quality using LLM.

        Args:
            memory_id: Memory ID to refine
            context: Optional context for refinement

        Returns:
            Refined memory or None if not found
        """
        # Fetch memory
        for coll in [self.config.collection_facts, self.config.collection_prefs]:
            memory_data = self.qdrant.get(coll, memory_id)
            if memory_data:
                memory = Memory(**memory_data["payload"])

                # Refine
                refined = self.smart_updater.refine_memory(memory, context)

                # Update if changed
                if refined.text != memory.text:
                    return self.update_memory(
                        memory_id=memory_id,
                        text=refined.text,
                        importance=refined.importance,
                    )

                return memory

        return None

    def detect_topic_shift(self, user_id: str, window_size: int = 10) -> Optional[str]:
        """Detect if there's been a shift in conversation topics.

        Args:
            user_id: User ID
            window_size: Number of recent memories to analyze

        Returns:
            New dominant topic if shift detected, None otherwise
        """
        recent_memories = self.get_memories(user_id, limit=window_size * 2)
        if not recent_memories:
            return None

        # Sort by creation time
        recent_memories.sort(key=lambda m: m.created_at)

        topic: Optional[str] = self.categorizer.detect_topic_shift(
            recent_memories, window_size=window_size
        )
        return topic

    # === MULTI-AGENT SUPPORT ===

    def create_agent(
        self,
        name: str,
        user_id: str,
        role: AgentRole = AgentRole.ASSISTANT,
        description: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Agent:
        """Create a new agent with its own memory space.

        Args:
            name: Agent name
            user_id: User ID owning the agent
            role: Agent role (assistant, specialist, coordinator, observer)
            description: Optional description
            metadata: Optional metadata

        Returns:
            Created Agent object

        Example:
            >>> agent = client.create_agent("Research Assistant", "alice", role=AgentRole.SPECIALIST)
        """
        agent: Agent = self.multiagent.create_agent(name, user_id, role, description, metadata)
        return agent

    def get_agent(self, agent_id: str) -> Optional[Agent]:
        """Get agent by ID."""
        return self.multiagent.get_agent(agent_id)

    def list_agents(self, user_id: Optional[str] = None) -> list[Agent]:
        """List all agents, optionally filtered by user."""
        agents: list[Any] = self.multiagent.list_agents(user_id)
        return agents

    def update_agent(
        self,
        agent_id: str,
        name: Optional[str] = None,
        description: Optional[str] = None,
        role: Optional[AgentRole] = None,
        metadata: Optional[dict[str, Any]] = None,
        is_active: Optional[bool] = None,
    ) -> Optional[Agent]:
        """Update agent properties."""
        return self.multiagent.update_agent(agent_id, name, description, role, metadata, is_active)

    def delete_agent(self, agent_id: str) -> bool:
        """Delete an agent and its associated data."""
        deleted: bool = self.multiagent.delete_agent(agent_id)
        return deleted

    def create_run(
        self,
        agent_id: str,
        user_id: str,
        name: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Run:
        """Create a new run for an agent.

        Runs organize memories in a User → Agent → Run hierarchy.

        Args:
            agent_id: Agent ID
            user_id: User ID
            name: Optional run name
            metadata: Optional metadata

        Returns:
            Created Run object

        Example:
            >>> run = client.create_run(agent.id, "alice", name="Research Session 1")
            >>> memory = client.remember("Key finding", "alice", agent_id=agent.id, run_id=run.id)
        """
        run: Run = self.multiagent.create_run(agent_id, user_id, name, metadata)
        return run

    def get_run(self, run_id: str) -> Optional[Run]:
        """Get run by ID."""
        return self.multiagent.get_run(run_id)

    def list_runs(self, agent_id: Optional[str] = None, user_id: Optional[str] = None) -> list[Run]:
        """List runs, optionally filtered by agent or user."""
        runs: list[Any] = self.multiagent.list_runs(agent_id, user_id)
        return runs

    def complete_run(self, run_id: str, status: str = "completed") -> Optional[Run]:
        """Mark a run as completed."""
        return self.multiagent.complete_run(run_id, status)

    def grant_agent_permission(
        self,
        granter_agent_id: str,
        grantee_agent_id: str,
        permissions: set[PermissionType],
        memory_filters: Optional[dict[str, Any]] = None,
        expires_at: Optional[datetime] = None,
    ) -> AgentPermission:
        """Grant permission for one agent to access another's memories.

        Args:
            granter_agent_id: Agent granting permission
            grantee_agent_id: Agent receiving permission
            permissions: Set of permissions (READ, WRITE, SHARE, DELETE)
            memory_filters: Optional filters for which memories to share
            expires_at: Optional expiration datetime

        Returns:
            Created AgentPermission object

        Example:
            >>> # Allow agent2 to read agent1's memories
            >>> perm = client.grant_agent_permission(
            ...     agent1.id,
            ...     agent2.id,
            ...     {PermissionType.READ}
            ... )
        """
        return self.multiagent.grant_permission(
            granter_agent_id, grantee_agent_id, permissions, memory_filters, expires_at
        )

    def revoke_agent_permission(self, permission_id: str) -> bool:
        """Revoke an agent permission."""
        revoked: bool = self.multiagent.revoke_permission(permission_id)
        return revoked

    def check_agent_permission(
        self, agent_id: str, target_agent_id: str, permission: PermissionType
    ) -> bool:
        """Check if an agent has permission to access another agent's memories."""
        has_permission: bool = self.multiagent.check_permission(
            agent_id, target_agent_id, permission
        )
        return has_permission

    def list_agent_permissions(
        self,
        granter_agent_id: Optional[str] = None,
        grantee_agent_id: Optional[str] = None,
    ) -> list[AgentPermission]:
        """List permissions, optionally filtered."""
        permissions: list[Any] = self.multiagent.list_permissions(
            granter_agent_id, grantee_agent_id
        )
        return permissions

    def transfer_memory(
        self,
        memory_id: str,
        source_agent_id: str,
        target_agent_id: str,
        transfer_type: str = "copy",
    ) -> Optional[Any]:
        """Transfer a memory from one agent to another.

        Args:
            memory_id: Memory ID to transfer
            source_agent_id: Source agent ID
            target_agent_id: Target agent ID
            transfer_type: "copy", "move", or "share"

        Returns:
            MemoryTransfer record or None if not allowed

        Example:
            >>> # Copy a memory from agent1 to agent2
            >>> transfer = client.transfer_memory(memory.id, agent1.id, agent2.id, "copy")
        """
        # Get the memory
        for coll in [self.config.collection_facts, self.config.collection_prefs]:
            memory_data = self.qdrant.get(coll, memory_id)
            if memory_data:
                memory = Memory(**memory_data["payload"])

                # Transfer
                transfer = self.multiagent.transfer_memory(
                    memory, source_agent_id, target_agent_id, transfer_type
                )

                if transfer and transfer_type in ["copy", "share"]:
                    # Create copy for target agent
                    copied = memory.model_copy(deep=True)
                    copied.id = str(uuid4())
                    copied.agent_id = target_agent_id
                    copied.metadata["transferred_from"] = source_agent_id
                    copied.metadata["transfer_type"] = transfer_type

                    # Store copied memory
                    collection = memory.collection_name(
                        self.config.collection_facts, self.config.collection_prefs
                    )
                    vector = self.embedder.encode_single(copied.text)
                    self.qdrant.upsert(
                        collection_name=collection,
                        id=copied.id,
                        vector=vector,
                        payload=copied.model_dump(mode="json"),
                    )

                    # If move, delete original
                    if transfer_type == "move":
                        self.delete_memory(memory_id, memory.user_id)

                return transfer

        return None

    def get_agent_memories(
        self,
        agent_id: str,
        requesting_agent_id: Optional[str] = None,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 100,
    ) -> list[Memory]:
        """Get memories for an agent, respecting permissions.

        Args:
            agent_id: Agent whose memories to retrieve
            requesting_agent_id: Agent requesting access (for permission check)
            filters: Optional additional filters
            limit: Maximum memories to return

        Returns:
            List of accessible Memory objects

        Example:
            >>> # Get agent1's own memories
            >>> memories = client.get_agent_memories(agent1.id)
            >>>
            >>> # Get agent1's memories from agent2's perspective (filtered by permissions)
            >>> memories = client.get_agent_memories(agent1.id, requesting_agent_id=agent2.id)
        """
        # Get agent to verify user_id
        agent = self.multiagent.get_agent(agent_id)
        if not agent:
            return []

        # Get all memories for the user
        filters = dict(filters or {})
        filters["agent_id"] = agent_id

        if not requesting_agent_id or requesting_agent_id == agent_id:
            memories: list[Memory] = self.get_memories(agent.user_id, filters=filters, limit=limit)
            return memories

        # Another agent is asking: apply its permissions before the limit, so
        # memories it can't see (private ones, or ones outside a grant's
        # memory_filters) don't use up the limit and hide older ones it can see.
        if limit <= 0:
            return []
        page_size = max(limit, 100)
        accessible: list[Memory] = []
        offset = 0
        while len(accessible) < limit:
            page = self.get_memories_paginated(
                agent.user_id, filters=filters, limit=page_size, offset=offset
            )
            accessible.extend(
                self.multiagent.filter_accessible_memories(
                    requesting_agent_id, page, PermissionType.READ
                )
            )
            if len(page) < page_size:
                break
            offset += page_size

        return accessible[:limit]

    def get_agent_stats(self, agent_id: str) -> Optional[Any]:
        """Get memory statistics for an agent.

        Returns:
            AgentMemoryStats object with detailed statistics
        """
        agent = self.multiagent.get_agent(agent_id)
        if not agent:
            return None

        memories = self.get_memories(agent.user_id, limit=10000)
        return self.multiagent.get_agent_stats(agent_id, memories)

    # === TEMPORAL REASONING ===

    def get_memories_by_time_range(
        self,
        user_id: str,
        time_range: Optional[TimeRange] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 100,
    ) -> list[Memory]:
        """Get memories within a specific time range.

        Args:
            user_id: User ID
            time_range: Predefined time range (e.g., LAST_WEEK, THIS_MONTH)
            start_time: Custom start time (if time_range not specified)
            end_time: Custom end time (if time_range not specified)
            filters: Additional filters
            limit: Maximum memories to return

        Returns:
            List of memories within time range

        Example:
            >>> # Get memories from last week
            >>> memories = client.get_memories_by_time_range("alice", time_range=TimeRange.LAST_WEEK)
            >>>
            >>> # Get memories from custom date range
            >>> from datetime import datetime, timedelta, timezone
            >>> start = datetime.now(timezone.utc) - timedelta(days=7)
            >>> end = datetime.now(timezone.utc)
            >>> memories = client.get_memories_by_time_range("alice", start_time=start, end_time=end)
        """
        # Get all memories
        all_memories = self.get_memories(user_id, filters=filters, limit=limit * 2)

        # Filter by time range
        filtered: list[Any] = self.temporal_analyzer.filter_by_time_range(
            all_memories, time_range, start_time, end_time
        )

        return filtered[:limit]

    def build_memory_narrative(
        self, user_id: str, time_range: Optional[TimeRange] = None, title: Optional[str] = None
    ) -> str:
        """Build a chronological narrative from user's memories.

        Args:
            user_id: User ID
            time_range: Optional time range filter
            title: Optional narrative title

        Returns:
            Formatted chronological narrative

        Example:
            >>> narrative = client.build_memory_narrative("alice", TimeRange.LAST_MONTH, "My Month")
            >>> print(narrative)
        """
        memories = self.get_memories(user_id, limit=1000)

        if time_range:
            memories = self.temporal_analyzer.filter_by_time_range(memories, time_range)

        narrative: str = self.temporal_analyzer.build_chronological_narrative(memories, title)
        return narrative

    def create_memory_timeline(
        self,
        user_id: str,
        title: str = "Memory Timeline",
        time_range: Optional[TimeRange] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> Timeline:
        """Create a timeline of user's memories.

        Args:
            user_id: User ID
            title: Timeline title
            time_range: Optional predefined time range
            start_time: Optional custom start time
            end_time: Optional custom end time

        Returns:
            Timeline object with temporal events

        Example:
            >>> timeline = client.create_memory_timeline("alice", "Last Week", TimeRange.LAST_WEEK)
            >>> print(f"Timeline has {len(timeline.events)} events")
            >>> print(f"Duration: {timeline.get_duration()}")
        """
        memories = self.get_memories(user_id, limit=1000)

        if time_range:
            memories = self.temporal_analyzer.filter_by_time_range(memories, time_range)
        elif start_time and end_time:
            memories = self.temporal_analyzer.filter_by_time_range(
                memories, None, start_time, end_time
            )

        return self.temporal_analyzer.create_timeline(
            memories, user_id, title, start_time, end_time
        )

    def analyze_event_sequences(self, user_id: str, max_gap_hours: int = 24) -> list[list[Memory]]:
        """Identify sequences of related events in memories.

        Args:
            user_id: User ID
            max_gap_hours: Maximum time gap to consider events related

        Returns:
            List of event sequences (each is a list of memories)

        Example:
            >>> sequences = client.analyze_event_sequences("alice", max_gap_hours=6)
            >>> for i, seq in enumerate(sequences):
            >>>     print(f"Sequence {i+1}: {len(seq)} related events")
        """
        memories = self.get_memories(user_id, limit=1000)
        sequences: list[list[Any]] = self.temporal_analyzer.analyze_event_sequences(
            memories, max_gap_hours
        )
        return sequences

    def schedule_memory(
        self,
        text: str,
        user_id: str,
        scheduled_for: datetime,
        type: str = "fact",
        tags: Optional[list[str]] = None,
        recurrence: Optional[str] = None,
        reminder_offset: Optional[int] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ScheduledMemory:
        """Schedule a memory for future creation.

        Args:
            text: Memory text
            user_id: User ID
            scheduled_for: When to create the memory
            type: Memory type
            tags: Optional tags
            recurrence: Optional recurrence ("daily", "weekly", "monthly")
            reminder_offset: Minutes before scheduled_for to trigger
            metadata: Optional metadata

        Returns:
            ScheduledMemory object

        Example:
            >>> from datetime import datetime, timedelta, timezone
            >>> tomorrow = datetime.now(timezone.utc) + timedelta(days=1)
            >>> scheduled = client.schedule_memory(
            >>>     "Follow up on project",
            >>>     "alice",
            >>>     tomorrow,
            >>>     recurrence="daily"
            >>> )
        """
        return self.temporal_analyzer.schedule_memory(
            text=text,
            user_id=user_id,
            scheduled_for=scheduled_for,
            type=MemoryType(type),
            tags=tags,
            recurrence=recurrence,
            reminder_offset=reminder_offset,
            metadata=metadata,
        )

    def get_due_scheduled_memories(self) -> list[ScheduledMemory]:
        """Get scheduled memories that are due for creation.

        Returns:
            List of due scheduled memories

        Example:
            >>> due = client.get_due_scheduled_memories()
            >>> for scheduled in due:
            >>>     memory = client.remember(scheduled.text, scheduled.user_id)
            >>>     client.trigger_scheduled_memory(scheduled.id)
        """
        due: list[Any] = self.temporal_analyzer.get_due_scheduled_memories()
        return due

    def trigger_scheduled_memory(self, scheduled_id: str) -> bool:
        """Mark a scheduled memory as triggered.

        Args:
            scheduled_id: Scheduled memory ID

        Returns:
            True if triggered successfully
        """
        triggered: bool = self.temporal_analyzer.trigger_scheduled_memory(scheduled_id)
        return triggered

    def get_temporal_summary(self, user_id: str) -> dict[str, Any]:
        """Get temporal statistics for user's memories.

        Args:
            user_id: User ID

        Returns:
            Dictionary with temporal statistics

        Example:
            >>> stats = client.get_temporal_summary("alice")
            >>> print(f"Time span: {stats['time_span_days']} days")
            >>> print(f"Peak activity: {stats['peak_activity_hour']}")
        """
        memories = self.get_memories(user_id, limit=10000)
        summary: dict[str, Any] = self.temporal_analyzer.get_temporal_summary(memories, user_id)
        return summary

    # === CROSS-SESSION INSIGHTS ===

    def detect_patterns(
        self, user_id: str, session_ids: Optional[list[str]] = None
    ) -> list[Pattern]:
        """Detect behavioral patterns across memories and sessions.

        Args:
            user_id: User ID
            session_ids: Optional list of session IDs to analyze

        Returns:
            List of detected patterns

        Example:
            >>> patterns = client.detect_patterns("alice")
            >>> for pattern in patterns[:5]:
            >>>     print(f"{pattern.pattern_type}: {pattern.description}")
            >>>     print(f"  Confidence: {pattern.confidence:.2f}")
            >>>     print(f"  Occurrences: {pattern.occurrences}")
        """
        memories = self.get_memories(user_id, limit=10000)

        # Get sessions if IDs provided
        sessions: Optional[list[Session]] = None
        if session_ids:
            sessions_list = [self.session_manager.get_session(sid) for sid in session_ids]
            sessions = [s for s in sessions_list if s is not None]

        patterns: list[Any] = self.insight_analyzer.detect_patterns(memories, user_id, sessions)
        return patterns

    def track_behavior_changes(
        self,
        user_id: str,
        comparison_days: int = 30,
    ) -> list[BehaviorChange]:
        """Track changes in user behavior between time periods.

        Args:
            user_id: User ID
            comparison_days: Days to use for comparison (compares recent vs older)

        Returns:
            List of detected behavior changes

        Example:
            >>> changes = client.track_behavior_changes("alice", comparison_days=30)
            >>> for change in changes:
            >>>     print(f"{change.change_type.value}: {change.description}")
            >>>     print(f"  Confidence: {change.confidence:.2f}")
        """
        all_memories = self.get_memories(user_id, limit=10000)

        # Split into old and new periods
        cutoff = datetime.now(timezone.utc) - timedelta(days=comparison_days)
        old_memories = [m for m in all_memories if m.created_at < cutoff]
        new_memories = [m for m in all_memories if m.created_at >= cutoff]

        changes: list[Any] = self.insight_analyzer.track_behavior_changes(
            old_memories, new_memories, user_id
        )
        return changes

    def analyze_preference_drift(
        self, user_id: str, category: Optional[str] = None
    ) -> list[PreferenceDrift]:
        """Analyze how user preferences have changed over time.

        Args:
            user_id: User ID
            category: Optional category to filter

        Returns:
            List of preference drift analyses

        Example:
            >>> drifts = client.analyze_preference_drift("alice")
            >>> for drift in drifts:
            >>>     print(f"Category: {drift.category}")
            >>>     print(f"  Original: {drift.original_preference}")
            >>>     print(f"  Current: {drift.current_preference}")
            >>>     print(f"  Drift score: {drift.drift_score:.2f}")
        """
        memories = self.get_memories(user_id, limit=10000)
        drifts: list[Any] = self.insight_analyzer.analyze_preference_drift(
            memories, user_id, category
        )
        return drifts

    def detect_habits(self, user_id: str, min_occurrences: int = 5) -> list[HabitScore]:
        """Detect and score potential habits from user's memories.

        Args:
            user_id: User ID
            min_occurrences: Minimum occurrences to consider as habit

        Returns:
            List of habit scores (sorted by score)

        Example:
            >>> habits = client.detect_habits("alice", min_occurrences=5)
            >>> for habit in habits[:3]:
            >>>     print(f"Behavior: {habit.behavior}")
            >>>     print(f"  Habit score: {habit.habit_score:.2f}")
            >>>     print(f"  Status: {habit.status}")
            >>>     print(f"  Frequency: {habit.frequency} times")
            >>>     print(f"  Consistency: {habit.consistency:.2f}")
        """
        memories = self.get_memories(user_id, limit=10000)
        habits: list[Any] = self.insight_analyzer.detect_habit_formation(
            memories, user_id, min_occurrences
        )
        return habits

    def analyze_trends(self, user_id: str, window_days: int = 30) -> list[Trend]:
        """Analyze long-term trends in user behavior.

        Args:
            user_id: User ID
            window_days: Analysis window in days

        Returns:
            List of trends

        Example:
            >>> trends = client.analyze_trends("alice", window_days=30)
            >>> for trend in trends:
            >>>     print(f"Category: {trend.category}")
            >>>     print(f"  Trend: {trend.trend_type} ({trend.direction})")
            >>>     print(f"  Strength: {trend.strength:.2f}")
        """
        memories = self.get_memories(user_id, limit=10000)
        trends: list[Any] = self.insight_analyzer.analyze_trends(memories, user_id, window_days)
        return trends

    # === INTELLIGENCE FEATURES ===

    def extract_facts(
        self,
        text: str,
        source: str = "text",
        user_id: Optional[str] = None,
    ) -> list[ExtractedFact]:
        """Extract structured facts from text.

        Args:
            text: Input text to extract facts from
            source: Source identifier (e.g., "conversation", "document")
            user_id: Optional user ID for context

        Returns:
            List of ExtractedFact objects

        Example:
            >>> facts = client.extract_facts(
            ...     "John works at Google in San Francisco. He studied Computer Science at MIT.",
            ...     source="profile"
            ... )
            >>> for fact in facts:
            ...     print(f"{fact.category.value}: {fact.fact}")
        """
        facts: list[Any] = self.fact_extractor.extract_facts(text, source, user_id)
        return facts

    def extract_facts_from_conversation(
        self,
        conversation: str,
        user_id: str,
        session_id: Optional[str] = None,
    ) -> list[ExtractedFact]:
        """Extract facts from a multi-turn conversation.

        Args:
            conversation: Full conversation text
            user_id: User ID
            session_id: Optional session ID

        Returns:
            List of ExtractedFact objects

        Example:
            >>> conversation = '''
            ... User: I'm a software engineer at Tesla
            ... Assistant: That's great! How long have you been there?
            ... User: About 2 years now
            ... '''
            >>> facts = client.extract_facts_from_conversation(conversation, "alice")
        """
        facts: list[Any] = self.fact_extractor.extract_from_conversation(
            conversation, user_id, session_id
        )
        return facts

    def extract_entities(
        self,
        text: str,
        context: Optional[dict[str, Any]] = None,
    ) -> list[Entity]:
        """Extract named entities from text.

        Args:
            text: Input text
            context: Optional context (memory_id, user_id, etc.)

        Returns:
            List of Entity objects

        Example:
            >>> entities = client.extract_entities(
            ...     "Elon Musk founded SpaceX in California in 2002"
            ... )
            >>> for entity in entities:
            ...     print(f"{entity.type.value}: {entity.text}")
        """
        entities: list[Any] = self.entity_recognizer.extract_entities(text, context)
        return entities

    def extract_relationships(
        self,
        text: str,
        entities: Optional[list[Entity]] = None,
    ) -> list[EntityRelationship]:
        """Extract relationships between entities.

        Args:
            text: Input text
            entities: Previously extracted entities (optional)

        Returns:
            List of EntityRelationship objects

        Example:
            >>> relationships = client.extract_relationships(
            ...     "Steve Jobs worked at Apple and lived in California"
            ... )
            >>> for rel in relationships:
            ...     print(f"{rel.relation_type.value}: confidence {rel.confidence}")
        """
        relationships: list[Any] = self.entity_recognizer.extract_relationships(text, entities)
        return relationships

    def get_entity_profile(self, entity_id: str) -> Optional[Any]:
        """Get complete profile for an entity.

        Args:
            entity_id: Entity ID

        Returns:
            EntityProfile object or None

        Example:
            >>> profile = client.get_entity_profile("person_john_doe")
            >>> if profile:
            ...     print(f"Name: {profile.canonical_name}")
            ...     print(f"Mentions: {profile.mention_count}")
            ...     print(f"Aliases: {profile.aliases}")
        """
        return self.entity_recognizer.get_entity_profile(entity_id)

    def search_entities(
        self,
        query: str,
        entity_type: Optional[EntityType] = None,
        min_mentions: int = 1,
    ) -> list[Any]:
        """Search for entities by name.

        Args:
            query: Search query
            entity_type: Optional entity type filter
            min_mentions: Minimum number of mentions

        Returns:
            List of EntityProfile objects

        Example:
            >>> # Search for all people named "John"
            >>> results = client.search_entities("john", entity_type=EntityType.PERSON)
            >>>
            >>> # Search for frequently mentioned entities
            >>> results = client.search_entities("tesla", min_mentions=5)
        """
        results: list[Any] = self.entity_recognizer.search_entities(
            query, entity_type, min_mentions
        )
        return results

    def summarize_conversation(
        self,
        messages: list[dict[str, Any]],
        session_id: str = "unknown",
        style: SummaryStyle = SummaryStyle.CONCISE,
        entities: Optional[list[str]] = None,
    ) -> SessionSummary:
        """Generate summary for a conversation.

        Args:
            messages: List of message dictionaries with 'role' and 'content'
            session_id: Session identifier
            style: Summary style (concise, detailed, bullet_points, etc.)
            entities: Pre-extracted entities (optional)

        Returns:
            SessionSummary object

        Example:
            >>> messages = [
            ...     {"role": "user", "content": "I need help with Python"},
            ...     {"role": "assistant", "content": "I'd be happy to help!"},
            ... ]
            >>> summary = client.summarize_conversation(
            ...     messages,
            ...     session_id="session_123",
            ...     style=SummaryStyle.BULLET_POINTS
            ... )
            >>> print(summary.summary)
            >>> print(f"Topics: {summary.topics}")
            >>> print(f"Action items: {summary.action_items}")
        """
        summary: SessionSummary = self.summarizer.summarize_session(
            messages, session_id, style, entities
        )
        return summary

    def create_rolling_summary(
        self,
        messages: list[dict[str, Any]],
        window_size: int = 10,
        style: SummaryStyle = SummaryStyle.CONCISE,
    ) -> str:
        """Create rolling summary of recent messages.

        Args:
            messages: All messages
            window_size: Number of recent messages to summarize
            style: Summary style

        Returns:
            Summary text

        Example:
            >>> summary = client.create_rolling_summary(messages, window_size=5)
        """
        rolling_summary: str = self.summarizer.create_rolling_summary(messages, window_size, style)
        return rolling_summary

    def extract_conversation_insights(
        self,
        messages: list[dict[str, Any]],
        user_id: str,
    ) -> dict[str, Any]:
        """Extract insights from conversation.

        Args:
            messages: Conversation messages
            user_id: User identifier

        Returns:
            Dictionary with insights including decisions, learning points, patterns

        Example:
            >>> insights = client.extract_conversation_insights(messages, "alice")
            >>> print(f"Topics: {insights['topics']}")
            >>> print(f"Sentiment: {insights['sentiment']}")
            >>> print(f"Key decisions: {insights['key_decisions']}")
        """
        insights: dict[str, Any] = self.summarizer.extract_insights(messages, user_id)
        return insights

    # === KNOWLEDGE GRAPH OPERATIONS ===

    def add_entity_to_graph(
        self,
        entity: Entity,
        metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """Add an entity node to the knowledge graph.

        Args:
            entity: Entity object
            metadata: Additional metadata

        Returns:
            Node ID for the entity

        Example:
            >>> entities = client.extract_entities("Steve Jobs founded Apple")
            >>> for entity in entities:
            ...     node_id = client.add_entity_to_graph(entity)
        """
        node_id: str = self.graph.add_entity(entity, metadata)
        return node_id

    def add_fact_to_graph(
        self,
        fact: ExtractedFact,
        fact_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """Add a fact node to the knowledge graph.

        Args:
            fact: ExtractedFact object
            fact_id: Optional custom fact ID
            metadata: Additional metadata

        Returns:
            Node ID for the fact

        Example:
            >>> facts = client.extract_facts("John works at Google")
            >>> for fact in facts:
            ...     node_id = client.add_fact_to_graph(fact)
        """
        fact_node_id: str = self.graph.add_fact(fact, fact_id, metadata)
        return fact_node_id

    def link_memory_to_entity(
        self,
        memory_id: str,
        entity_id: str,
        relation_type: RelationType = RelationType.RELATED_TO,
        confidence: float = 0.9,
    ) -> bool:
        """Link a memory to an entity in the knowledge graph.

        Args:
            memory_id: Memory node ID
            entity_id: Entity ID
            relation_type: Type of relationship
            confidence: Confidence score

        Returns:
            True if successful

        Example:
            >>> # Extract entities and link to memory
            >>> entities = client.extract_entities(memory.text)
            >>> for entity in entities:
            ...     client.add_entity_to_graph(entity)
            ...     client.link_memory_to_entity(memory.id, entity.entity_id)
        """
        linked: bool = self.graph.link_memory_to_entity(
            memory_id, entity_id, relation_type, confidence
        )
        return linked

    def link_memory_to_fact(
        self,
        memory_id: str,
        fact_id: str,
        confidence: float = 0.9,
    ) -> bool:
        """Link a memory to a fact extracted from it.

        Args:
            memory_id: Memory node ID
            fact_id: Fact ID
            confidence: Confidence score

        Returns:
            True if successful
        """
        fact_linked: bool = self.graph.link_memory_to_fact(memory_id, fact_id, confidence)
        return fact_linked

    def get_entity_memories(self, entity_id: str) -> list[str]:
        """Get all memories mentioning an entity.

        Args:
            entity_id: Entity ID

        Returns:
            List of memory IDs

        Example:
            >>> memory_ids = client.get_entity_memories("person_john_doe")
            >>> for mem_id in memory_ids:
            ...     # Fetch and process memories
            ...     pass
        """
        memory_ids: list[str] = self.graph.get_entity_memories(entity_id)
        return memory_ids

    def get_entity_facts(self, entity_id: str) -> list[str]:
        """Get all facts about an entity.

        Args:
            entity_id: Entity ID

        Returns:
            List of fact IDs

        Example:
            >>> fact_ids = client.get_entity_facts("organization_google")
        """
        fact_ids: list[str] = self.graph.get_entity_facts(entity_id)
        return fact_ids

    def get_entity_connections(
        self,
        entity_id: str,
        max_distance: int = 2,
    ) -> dict[str, list[tuple]]:
        """Find all entities connected to a given entity.

        Args:
            entity_id: Source entity ID
            max_distance: Maximum distance (hops) to search

        Returns:
            Dictionary mapping relation types to lists of (entity_id, distance) tuples

        Example:
            >>> connections = client.get_entity_connections("person_john_doe", max_distance=2)
            >>> for relation_type, entities in connections.items():
            ...     print(f"{relation_type}: {len(entities)} connected entities")
        """
        connections: dict[str, list[tuple[Any, ...]]] = self.graph.find_entity_connections(
            entity_id, max_distance
        )
        return connections

    def get_knowledge_subgraph(
        self,
        center_id: str,
        radius: int = 2,
        include_types: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Get a subgraph around a central node.

        Args:
            center_id: Central node ID (memory, entity, or fact)
            radius: How many hops to include
            include_types: Filter by node types (e.g., ["entity", "fact"])

        Returns:
            Subgraph data with nodes and edges

        Example:
            >>> subgraph = client.get_knowledge_subgraph("person_john_doe", radius=2)
            >>> print(f"Nodes: {len(subgraph['nodes'])}")
            >>> print(f"Edges: {len(subgraph['edges'])}")
        """
        from hippocampai.graph.knowledge_graph import NodeType

        node_types = None
        if include_types:
            node_types = [NodeType(t) for t in include_types]

        subgraph: dict[str, Any] = self.graph.get_knowledge_subgraph(center_id, radius, node_types)
        return subgraph

    def get_entity_timeline(self, entity_id: str) -> list[dict[str, Any]]:
        """Get chronological timeline of facts and memories about an entity.

        Args:
            entity_id: Entity ID

        Returns:
            List of timeline events sorted by time

        Example:
            >>> timeline = client.get_entity_timeline("person_john_doe")
            >>> for event in timeline:
            ...     print(f"{event['timestamp']}: {event['type']} - {event.get('text', '')}")
        """
        timeline: list[dict[str, Any]] = self.graph.get_entity_timeline(entity_id)
        return timeline

    def infer_knowledge(self, user_id: Optional[str] = None) -> list[dict[str, Any]]:
        """Infer new facts from existing knowledge graph patterns.

        Args:
            user_id: Optional user ID to limit inference

        Returns:
            List of inferred facts with confidence scores

        Example:
            >>> inferred = client.infer_knowledge(user_id="alice")
            >>> for fact in inferred:
            ...     print(f"{fact['fact']} (confidence: {fact['confidence']:.2f})")
            ...     print(f"  Rule: {fact['rule']}")
        """
        llm = self.llm if self.config.graph_extraction_mode == "llm" else None
        inferred_facts: list[dict[str, Any]] = self.graph.infer_new_facts(user_id, llm=llm)
        return inferred_facts

    def check_graph_qdrant_drift(
        self,
        user_id: str,
        collection_name: Optional[str] = None,
        limit: int = 1000,
    ) -> dict[str, Any]:
        """Compare memory IDs in the knowledge graph against Qdrant for a user.

        Reports which IDs exist in one store but not the other without making
        any writes.  Useful as a health-check to detect silent divergence
        between the in-memory graph and vector storage.

        Args:
            user_id: The user whose memories to compare.
            collection_name: Qdrant collection to query. Defaults to
                ``config.collection_facts``.
            limit: Maximum number of Qdrant points to fetch per scroll call.

        Returns:
            Dict with keys:
            - ``user_id`` – the queried user.
            - ``graph_only`` – sorted list of IDs in the graph but not Qdrant.
            - ``qdrant_only`` – sorted list of IDs in Qdrant but not the graph.
            - ``synced`` – count of IDs present in both stores.
            - ``drift_detected`` – True when the two stores have diverged.
            - ``checked_at`` – ISO-8601 timestamp of when the check ran.
        """
        from datetime import timezone

        collection = collection_name or self.config.collection_facts

        # Graph memory IDs for this user (memory-typed nodes only)
        graph_memory_ids: set[str] = set()
        for nid in self.graph._user_graphs.get(user_id, set()):
            node_data = self.graph.graph.nodes.get(nid, {})
            if node_data.get("node_type") == "memory":
                graph_memory_ids.add(nid)

        # Qdrant point IDs for this user (point ID == memory.id)
        qdrant_points = self.qdrant.scroll(
            collection_name=collection,
            filters={"user_id": user_id},
            limit=limit,
        )
        qdrant_ids: set[str] = {p["id"] for p in qdrant_points}

        graph_only = sorted(graph_memory_ids - qdrant_ids)
        qdrant_only = sorted(qdrant_ids - graph_memory_ids)
        synced = len(graph_memory_ids & qdrant_ids)
        drift = bool(graph_only or qdrant_only)

        if drift:
            logger.warning(
                f"Graph/Qdrant drift detected for user {user_id}: "
                f"{len(graph_only)} graph-only, {len(qdrant_only)} qdrant-only"
            )

        return {
            "user_id": user_id,
            "graph_only": graph_only,
            "qdrant_only": qdrant_only,
            "synced": synced,
            "drift_detected": drift,
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }

    def enrich_memory_with_intelligence(
        self,
        memory: Memory,
        add_to_graph: bool = True,
    ) -> dict[str, Any]:
        """Enrich a memory with facts, entities, and add to knowledge graph.

        This is a convenience method that extracts facts and entities from a memory
        and optionally adds them to the knowledge graph.

        Args:
            memory: Memory object to enrich
            add_to_graph: Whether to add extracted information to knowledge graph

        Returns:
            Dictionary with extracted facts, entities, and relationships

        Example:
            >>> memory = client.remember("Steve Jobs founded Apple in California", "alice")
            >>> enrichment = client.enrich_memory_with_intelligence(memory)
            >>> print(f"Facts: {len(enrichment['facts'])}")
            >>> print(f"Entities: {len(enrichment['entities'])}")
            >>> print(f"Relationships: {len(enrichment['relationships'])}")
        """
        # Extract facts
        facts = self.fact_extractor.extract_facts(
            memory.text,
            source=f"memory_{memory.id}",
            user_id=memory.user_id,
        )

        # Extract entities
        entities = self.entity_recognizer.extract_entities(
            memory.text,
            context={"memory_id": memory.id, "user_id": memory.user_id},
        )

        # Extract relationships
        relationships = self.entity_recognizer.extract_relationships(memory.text, entities)

        # Add to knowledge graph if requested
        if add_to_graph:
            # Add entities
            for entity in entities:
                try:
                    self.graph.add_entity(entity)
                    # Link memory to entity
                    self.graph.link_memory_to_entity(memory.id, entity.entity_id)
                except Exception as e:
                    logger.warning(f"Failed to add entity to graph: {e}")

            # Add facts
            for fact in facts:
                try:
                    fact_id = f"fact_{hash(fact.fact) % 10**10}"
                    self.graph.add_fact(fact, fact_id)
                    # Link memory to fact
                    self.graph.link_memory_to_fact(memory.id, fact_id)

                    # Link facts to entities they mention
                    for entity_name in fact.entities:
                        # Try to find matching entity
                        for entity in entities:
                            if entity.text.lower() == entity_name.lower():
                                self.graph.link_fact_to_entity(fact_id, entity.entity_id)
                                break
                except Exception as e:
                    logger.warning(f"Failed to add fact to graph: {e}")

            # Add entity relationships
            for relationship in relationships:
                try:
                    self.graph.link_entities(relationship)
                except Exception as e:
                    logger.warning(f"Failed to add relationship to graph: {e}")

        return {
            "facts": facts,
            "entities": entities,
            "relationships": relationships,
            "graph_updated": add_to_graph,
        }

    # === CONFLICT RESOLUTION ===

    def detect_memory_conflicts(
        self,
        user_id: str,
        check_llm: bool = True,
        memory_type: Optional[str] = None,
    ) -> list:
        """
        Detect conflicts in user's memories.

        Args:
            user_id: User ID to check memories for
            check_llm: Whether to use LLM for deep contradiction analysis (slower but more accurate)
            memory_type: Optional memory type filter

        Returns:
            List of MemoryConflict objects

        Example:
            >>> conflicts = client.detect_memory_conflicts("alice", check_llm=True)
            >>> print(f"Found {len(conflicts)} conflicts")
            >>> for conflict in conflicts:
            ...     print(f"{conflict.conflict_type}: {conflict.memory_1.text} vs {conflict.memory_2.text}")
        """
        # Get user memories
        memories = self.get_memories(user_id, limit=1000)

        # Filter by type if specified
        if memory_type:
            memories = [m for m in memories if m.type == memory_type]

        if not memories:
            return []

        # Detect conflicts
        conflicts: list[Any] = self.conflict_resolver.batch_detect_conflicts(
            memories, check_llm=check_llm
        )

        logger.info(f"Detected {len(conflicts)} conflicts for user {user_id}")
        return conflicts

    def resolve_memory_conflict(
        self,
        conflict_id: str,
        strategy: Optional[str] = None,
        apply_resolution: bool = True,
    ) -> dict[str, Any]:
        """
        Resolve a specific memory conflict.

        Args:
            conflict_id: Conflict ID to resolve
            strategy: Resolution strategy ("temporal", "confidence", "importance", "user_review", "auto_merge", "keep_both")
            apply_resolution: Whether to apply the resolution (update/delete memories)

        Returns:
            Dictionary with resolution details

        Example:
            >>> conflicts = client.detect_memory_conflicts("alice")
            >>> resolution = client.resolve_memory_conflict(
            ...     conflicts[0].id,
            ...     strategy="temporal",
            ...     apply_resolution=True
            ... )
            >>> print(resolution["action"])  # "keep_second", "keep_first", "merge", etc.
        """
        # Note: In a real implementation, you'd store conflicts in a database
        # For now, this is a placeholder showing the API structure
        logger.warning("resolve_memory_conflict requires conflict storage - implement as needed")

        return {
            "conflict_id": conflict_id,
            "strategy": strategy,
            "applied": apply_resolution,
            "note": "Conflict storage not yet implemented - conflicts are detected on-demand",
        }

    def auto_resolve_conflicts(
        self,
        user_id: str,
        strategy: str = "temporal",
        memory_type: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Automatically detect and resolve all conflicts for a user.

        Args:
            user_id: User ID
            strategy: Default resolution strategy
            memory_type: Optional memory type filter

        Returns:
            Dictionary with resolution summary

        Example:
            >>> result = client.auto_resolve_conflicts("alice", strategy="confidence")
            >>> print(f"Resolved {result['resolved_count']} conflicts")
            >>> print(f"Deleted {result['deleted_count']} memories")
        """
        from hippocampai.pipeline.conflict_resolution import ConflictResolutionStrategy

        # Get conflicts
        conflicts = self.detect_memory_conflicts(user_id, check_llm=True, memory_type=memory_type)

        if not conflicts:
            return {
                "user_id": user_id,
                "conflicts_found": 0,
                "resolved_count": 0,
                "deleted_count": 0,
                "merged_count": 0,
            }

        # Resolve each conflict
        resolved_count = 0
        deleted_ids = []
        merged_count = 0

        for conflict in conflicts:
            try:
                resolution = self.conflict_resolver.resolve_conflict(
                    conflict, strategy=ConflictResolutionStrategy(strategy)
                )

                if resolution.action in ["keep_first", "keep_second"]:
                    # Delete the loser
                    for mem_id in resolution.deleted_memory_ids:
                        self.delete_memory(mem_id)
                        deleted_ids.append(mem_id)
                    resolved_count += 1

                elif resolution.action == "merge":
                    # Create merged memory, delete originals
                    if resolution.updated_memory:
                        # Use `add` with auto_resolve_conflicts=False to prevent recursion
                        self.add(
                            text=resolution.updated_memory.text,
                            user_id=user_id,
                            type=resolution.updated_memory.type.value,
                            importance=resolution.updated_memory.importance,
                            auto_resolve_conflicts=False,
                        )
                        for mem_id in resolution.deleted_memory_ids:
                            self.delete_memory(mem_id)
                            deleted_ids.append(mem_id)
                        merged_count += 1
                        resolved_count += 1

                elif resolution.action == "flag":
                    # Update memories with conflict flags
                    if conflict.memory_1.metadata.get("has_conflict"):
                        self.update_memory(
                            conflict.memory_1.id, metadata=conflict.memory_1.metadata
                        )
                    if conflict.memory_2.metadata.get("has_conflict"):
                        self.update_memory(
                            conflict.memory_2.id, metadata=conflict.memory_2.metadata
                        )

            except Exception as e:
                logger.error(f"Failed to resolve conflict: {e}")

        return {
            "user_id": user_id,
            "conflicts_found": len(conflicts),
            "resolved_count": resolved_count,
            "deleted_count": len(deleted_ids),
            "merged_count": merged_count,
            "deleted_memory_ids": deleted_ids,
        }

    # === PROVENANCE & LINEAGE ===

    def track_memory_provenance(
        self,
        memory: Memory,
        source: str = "conversation",
        parent_ids: Optional[list[str]] = None,
        citations: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """
        Initialize or update provenance tracking for a memory.

        Args:
            memory: Memory to track
            source: Source of memory ("conversation", "api_direct", "inference", "merge", "import")
            parent_ids: Parent memory IDs if derived
            citations: List of citation dicts

        Returns:
            Dictionary with lineage information

        Example:
            >>> memory = client.remember("John works at Google", user_id="alice")
            >>> lineage = client.track_memory_provenance(
            ...     memory,
            ...     source="conversation",
            ...     citations=[{"source_type": "message", "source_text": "User mentioned..."}]
            ... )
        """
        from hippocampai.models.provenance import Citation, MemorySource

        # Convert citations
        citation_objects = []
        if citations:
            for cit in citations:
                citation_objects.append(
                    Citation(
                        source_type=cit.get("source_type", "external"),
                        source_id=cit.get("source_id"),
                        source_url=cit.get("source_url"),
                        source_text=cit.get("source_text"),
                        confidence=cit.get("confidence", 1.0),
                    )
                )

        # Initialize lineage
        lineage = self.provenance_tracker.init_lineage(
            memory=memory,
            source=MemorySource(source),
            created_by=memory.user_id,
            parent_ids=parent_ids,
            citations=citation_objects,
        )

        # Update memory in storage
        self.update_memory(memory.id, metadata=memory.metadata)

        lineage_data: dict[str, Any] = lineage.model_dump()
        return lineage_data

    def get_memory_lineage(self, memory_id: str) -> Optional[dict[str, Any]]:
        """
        Get complete lineage information for a memory.

        Args:
            memory_id: Memory ID

        Returns:
            Lineage dict or None if not found

        Example:
            >>> lineage = client.get_memory_lineage(memory_id)
            >>> print(f"Source: {lineage['source']}")
            >>> print(f"Parents: {lineage['parent_memory_ids']}")
            >>> print(f"Transformations: {len(lineage['transformations'])}")
        """
        # Try to get memory from both collections
        memory_data = None
        for coll in [self.config.collection_facts, self.config.collection_prefs]:
            memory_data = self.qdrant.get(coll, memory_id)
            if memory_data:
                break

        if not memory_data:
            return None

        memory = Memory(**memory_data["payload"])

        if "lineage" in memory.metadata:
            lineage: Optional[dict[str, Any]] = memory.metadata["lineage"]
            return lineage

        return None

    def get_memory_provenance_chain(self, memory_id: str) -> Optional[dict[str, Any]]:
        """
        Build complete provenance chain for a memory (including ancestors).

        Args:
            memory_id: Memory ID

        Returns:
            Provenance chain dict or None

        Example:
            >>> chain = client.get_memory_provenance_chain(memory_id)
            >>> print(f"Chain length: {chain['total_generations']}")
            >>> print(f"Root memories: {chain['root_memory_ids']}")
            >>> for link in chain['chain']:
            ...     print(f"  - {link['memory_id']}: {link['source']}")
        """
        # Get all memories for user (needed to build full chain)
        memory_data = None
        memory = None

        for coll in [self.config.collection_facts, self.config.collection_prefs]:
            memory_data = self.qdrant.get(coll, memory_id)
            if memory_data:
                memory = Memory(**memory_data["payload"])
                break

        if not memory:
            return None

        # Get all user memories for chain building
        all_memories_list = self.get_memories(memory.user_id, limit=1000)
        all_memories = {m.id: m for m in all_memories_list}

        # Build chain
        chain = self.provenance_tracker.build_provenance_chain(memory, all_memories)

        chain_dict: Optional[dict[str, Any]] = chain.model_dump()
        return chain_dict

    def assess_memory_quality(
        self, memory_id: str, use_llm: bool = True
    ) -> Optional[dict[str, Any]]:
        """
        Assess quality of a memory.

        Args:
            memory_id: Memory ID
            use_llm: Whether to use LLM for assessment (more accurate)

        Returns:
            Quality metrics dict or None

        Example:
            >>> quality = client.assess_memory_quality(memory_id, use_llm=True)
            >>> print(f"Overall score: {quality['overall_score']}")
            >>> print(f"Specificity: {quality['specificity']}")
            >>> print(f"Verifiability: {quality['verifiability']}")
        """
        # Get memory
        memory = None
        for coll in [self.config.collection_facts, self.config.collection_prefs]:
            memory_data = self.qdrant.get(coll, memory_id)
            if memory_data:
                memory = Memory(**memory_data["payload"])
                break

        if not memory:
            return None

        # Assess quality
        quality_metrics = self.provenance_tracker.assess_quality(memory, use_llm=use_llm)

        # Store in memory metadata
        memory.metadata["quality_metrics"] = quality_metrics.model_dump()
        memory.metadata["quality_assessed_at"] = datetime.now(timezone.utc).isoformat()
        self.update_memory(memory_id, metadata=memory.metadata)

        metrics_dict: Optional[dict[str, Any]] = quality_metrics.model_dump()
        return metrics_dict

    def add_memory_citation(
        self,
        memory_id: str,
        source_type: str,
        source_id: Optional[str] = None,
        source_url: Optional[str] = None,
        source_text: Optional[str] = None,
        confidence: float = 1.0,
    ) -> Optional[dict[str, Any]]:
        """
        Add a citation to a memory.

        Args:
            memory_id: Memory ID
            source_type: Type of source ("conversation", "document", "url", "memory", "external")
            source_id: Source identifier
            source_url: Source URL
            source_text: Excerpt from source
            confidence: Confidence in citation (0-1)

        Returns:
            Updated lineage dict or None

        Example:
            >>> lineage = client.add_memory_citation(
            ...     memory_id,
            ...     source_type="url",
            ...     source_url="https://example.com/article",
            ...     source_text="According to the article...",
            ...     confidence=0.95
            ... )
        """
        # Get memory
        memory = None
        for coll in [self.config.collection_facts, self.config.collection_prefs]:
            memory_data = self.qdrant.get(coll, memory_id)
            if memory_data:
                memory = Memory(**memory_data["payload"])
                break

        if not memory:
            return None

        # Add citation
        lineage = self.provenance_tracker.add_citation(
            memory=memory,
            source_type=source_type,
            source_id=source_id,
            source_url=source_url,
            source_text=source_text,
            confidence=confidence,
        )

        # Update memory
        self.update_memory(memory_id, metadata=memory.metadata)

        lineage_dict: Optional[dict[str, Any]] = lineage.model_dump()
        return lineage_dict

    def extract_memory_citations(
        self, memory_id: str, context: Optional[str] = None
    ) -> list[dict[str, Any]]:
        """
        Extract potential citations from memory text using LLM.

        Args:
            memory_id: Memory ID
            context: Optional context for citation extraction

        Returns:
            List of citation dicts

        Example:
            >>> citations = client.extract_memory_citations(memory_id, context="User said...")
            >>> for cit in citations:
            ...     print(f"{cit['source_type']}: {cit['source_text']}")
        """
        # Get memory
        memory = None
        for coll in [self.config.collection_facts, self.config.collection_prefs]:
            memory_data = self.qdrant.get(coll, memory_id)
            if memory_data:
                memory = Memory(**memory_data["payload"])
                break

        if not memory:
            return []

        # Extract citations
        citations = self.provenance_tracker.extract_citations(memory, context=context)

        return [cit.model_dump() for cit in citations]

    def get_derived_memories(self, memory_id: str) -> list[Memory]:
        """
        Get all memories derived from a specific memory.

        Args:
            memory_id: Parent memory ID

        Returns:
            List of derived memories

        Example:
            >>> derived = client.get_derived_memories(parent_memory_id)
            >>> print(f"Found {len(derived)} derived memories")
        """
        # Get the parent memory to find user_id
        parent_memory = None
        for coll in [self.config.collection_facts, self.config.collection_prefs]:
            memory_data = self.qdrant.get(coll, memory_id)
            if memory_data:
                parent_memory = Memory(**memory_data["payload"])
                break

        if not parent_memory:
            return []

        # Search through user's memories
        all_memories = self.get_memories(parent_memory.user_id, limit=1000)

        # Filter to only those with this parent
        derived = []
        for memory in all_memories:
            lineage_data = memory.metadata.get("lineage", {})
            parent_ids = lineage_data.get("parent_memory_ids", [])
            if memory_id in parent_ids:
                derived.append(memory)

        return derived

    # ============================================================================
    # MEMORY HEALTH & QUALITY MONITORING
    # ============================================================================

    def get_memory_health_score(
        self,
        user_id: str,
        include_stale_detection: bool = True,
        include_duplicate_detection: bool = True,
    ) -> dict[str, Any]:
        """
        Calculate comprehensive health score for user's memory store.

        Args:
            user_id: User identifier
            include_stale_detection: Run stale memory detection
            include_duplicate_detection: Run duplicate clustering

        Returns:
            Health score dict with overall and component scores

        Example:
            >>> health = client.get_memory_health_score("user123")
            >>> print(f"Overall health: {health['overall_score']}/100")
            >>> print(f"Recommendations: {health['recommendations']}")
        """
        health_score = self.health_monitor.calculate_health_score(
            user_id=user_id,
            include_stale_detection=include_stale_detection,
            include_duplicate_detection=include_duplicate_detection,
        )
        health_data: dict[str, Any] = health_score.model_dump()
        return health_data

    def detect_stale_memories(self, user_id: str) -> list[dict[str, Any]]:
        """
        Detect potentially stale/outdated memories.

        Args:
            user_id: User identifier

        Returns:
            List of stale memory dicts with reasons

        Example:
            >>> stale = client.detect_stale_memories("user123")
            >>> for mem in stale[:5]:
            ...     print(f"{mem['text'][:50]}... - {mem['staleness_reason']}")
        """
        stale_memories = self.health_monitor.detect_stale_memories(user_id)
        return [m.model_dump() for m in stale_memories]

    def detect_duplicate_clusters(
        self,
        user_id: str,
        min_cluster_size: int = 2,
    ) -> list[dict[str, Any]]:
        """
        Detect clusters of duplicate/similar memories.

        Args:
            user_id: User identifier
            min_cluster_size: Minimum cluster size to report

        Returns:
            List of duplicate cluster dicts

        Example:
            >>> clusters = client.detect_duplicate_clusters("user123")
            >>> for cluster in clusters:
            ...     print(f"Cluster: {len(cluster['memory_ids'])} duplicates")
            ...     print(f"Representative: {cluster['representative_text']}")
        """
        clusters = self.health_monitor.detect_duplicate_clusters(
            user_id=user_id,
            min_cluster_size=min_cluster_size,
        )
        return [c.model_dump() for c in clusters]

    def detect_near_duplicates(
        self,
        user_id: str,
        suggest_merge: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Detect near-duplicate pairs with merge suggestions.

        Args:
            user_id: User identifier
            suggest_merge: Generate merge suggestions

        Returns:
            List of near-duplicate warning dicts

        Example:
            >>> warnings = client.detect_near_duplicates("user123")
            >>> for warning in warnings[:3]:
            ...     print(f"Similarity: {warning['similarity_score']:.2f}")
            ...     print(f"Suggestion: {warning['merge_suggestion']}")
        """
        warnings = self.health_monitor.detect_near_duplicates(
            user_id=user_id,
            suggest_merge=suggest_merge,
        )
        return [w.model_dump() for w in warnings]

    def analyze_memory_coverage(self, user_id: str) -> dict[str, Any]:
        """
        Analyze memory coverage across topics and types.

        Args:
            user_id: User identifier

        Returns:
            Coverage report dict

        Example:
            >>> coverage = client.analyze_memory_coverage("user123")
            >>> print(f"Topics: {coverage['topic_distribution']}")
            >>> print(f"Well covered: {coverage['well_covered_topics']}")
            >>> print(f"Gaps: {coverage['coverage_gaps']}")
        """
        report = self.health_monitor.analyze_coverage(user_id)
        coverage_data: dict[str, Any] = report.model_dump()
        return coverage_data

    # ============================================================================
    # ENHANCED TEMPORAL FEATURES
    # ============================================================================

    def calculate_memory_freshness(
        self,
        memory: Memory,
        reference_date: Optional[datetime] = None,
    ) -> dict[str, Any]:
        """
        Calculate comprehensive freshness score for a memory.

        Args:
            memory: Memory to score
            reference_date: Reference date (defaults to now)

        Returns:
            Freshness score dict with breakdown

        Example:
            >>> memory = client.get_memories("user123", limit=1)[0]
            >>> freshness = client.calculate_memory_freshness(memory)
            >>> print(f"Freshness: {freshness['freshness_score']:.2f}")
            >>> print(f"Age: {freshness['age_days']} days")
        """
        score = self.enhanced_temporal.calculate_freshness_score(
            memory=memory,
            reference_date=reference_date,
        )
        freshness_data: dict[str, Any] = score.model_dump()
        return freshness_data

    def apply_time_decay(
        self,
        memory: Memory,
        decay_type: str = "exponential",
        reference_date: Optional[datetime] = None,
    ) -> float:
        """
        Apply time decay function to memory importance.

        Args:
            memory: Memory to decay
            decay_type: Type of decay (exponential, linear, logarithmic, step)
            reference_date: Reference date

        Returns:
            Decayed importance score

        Example:
            >>> memory = client.get_memories("user123", limit=1)[0]
            >>> decayed = client.apply_time_decay(memory, decay_type="exponential")
            >>> print(f"Original: {memory.importance}, Decayed: {decayed:.2f}")
        """
        decay_function = self.enhanced_temporal.decay_functions.get(decay_type)
        if not decay_function:
            logger.warning(f"Unknown decay type: {decay_type}, using default")
            decay_function = None

        decayed: float = self.enhanced_temporal.apply_time_decay(
            memory=memory,
            decay_function=decay_function,
            reference_date=reference_date,
        )
        return decayed

    def get_adaptive_time_window(
        self,
        query: str,
        user_id: str,
        context_type: str = "relevant",
    ) -> dict[str, Any]:
        """
        Get auto-adjusted temporal context window for query.

        Args:
            query: Query text
            user_id: User identifier
            context_type: Type of context (recent, relevant, seasonal)

        Returns:
            Temporal window dict

        Example:
            >>> window = client.get_adaptive_time_window("recent updates", "user123")
            >>> print(f"Window: {window['window_size_days']} days")
            >>> print(f"From: {window['start_date']} to: {window['end_date']}")
        """
        memories = self.get_memories(user_id, limit=1000)
        window = self.enhanced_temporal.get_adaptive_context_window(
            query=query,
            memories=memories,
            context_type=context_type,
        )
        window_data: dict[str, Any] = window.model_dump()
        return window_data

    def forecast_memory_patterns(
        self,
        user_id: str,
        forecast_days: int = 30,
    ) -> list[dict[str, Any]]:
        """
        Predict future memory patterns based on historical data.

        Args:
            user_id: User identifier
            forecast_days: Days to forecast ahead

        Returns:
            List of forecast dicts

        Example:
            >>> forecasts = client.forecast_memory_patterns("user123", forecast_days=30)
            >>> for forecast in forecasts:
            ...     print(f"Type: {forecast['forecast_type']}")
            ...     print(f"Predictions: {forecast['predictions']}")
        """
        memories = self.get_memories(user_id, limit=1000)
        forecasts = self.enhanced_temporal.forecast_memory_patterns(
            memories=memories,
            forecast_days=forecast_days,
        )
        return [f.model_dump() for f in forecasts]

    def predict_future_patterns(
        self,
        user_id: str,
        pattern_type: str = "recurring",
    ) -> list[dict[str, Any]]:
        """
        Predict when patterns might recur.

        Args:
            user_id: User identifier
            pattern_type: Type of pattern (recurring, seasonal)

        Returns:
            List of pattern prediction dicts

        Example:
            >>> predictions = client.predict_future_patterns("user123", "recurring")
            >>> for pred in predictions:
            ...     print(f"{pred['description']}")
            ...     print(f"Next occurrence: {pred['predicted_date']}")
        """
        memories = self.get_memories(user_id, limit=1000)
        predictions = self.enhanced_temporal.predict_future_patterns(
            memories=memories,
            pattern_type=pattern_type,
        )
        return [p.model_dump() for p in predictions]

    # ============================================================================
    # DEBUGGING & OBSERVABILITY
    # ============================================================================

    def explain_retrieval(
        self,
        query: str,
        results: list[RetrievalResult],
    ) -> list[dict[str, Any]]:
        """
        Explain why each memory was retrieved and ranked.

        Args:
            query: Original query
            results: Retrieved results

        Returns:
            List of explanation dicts

        Example:
            >>> results = client.search_memories("user123", "python tips")
            >>> explanations = client.explain_retrieval("python tips", results)
            >>> for exp in explanations:
            ...     print(f"Rank {exp['rank']}: {exp['explanation']}")
        """
        explanations = self.observability.explain_retrieval(
            query=query,
            results=results,
        )
        return [e.model_dump() for e in explanations]

    def visualize_similarity_scores(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: int = 10,
    ) -> dict[str, Any]:
        """
        Create visualization data for similarity scores.

        Args:
            query: Query text
            results: Retrieval results
            top_k: Number of top results to visualize

        Returns:
            Visualization data dict

        Example:
            >>> results = client.search_memories("user123", "python")
            >>> viz = client.visualize_similarity_scores("python", results)
            >>> print(f"Score distribution: {viz['score_distribution']}")
            >>> print(f"Avg score: {viz['avg_score']:.2f}")
        """
        viz = self.observability.visualize_similarity_scores(
            query=query,
            results=results,
            top_k=top_k,
        )
        viz_data: dict[str, Any] = viz.model_dump()
        return viz_data

    def generate_access_heatmap(
        self,
        user_id: str,
        time_period_days: int = 30,
    ) -> dict[str, Any]:
        """
        Generate heatmap of memory access patterns.

        Args:
            user_id: User identifier
            time_period_days: Time period to analyze

        Returns:
            Access heatmap dict

        Example:
            >>> heatmap = client.generate_access_heatmap("user123", time_period_days=30)
            >>> print(f"Peak hours: {heatmap['peak_hours']}")
            >>> print(f"Hot memories: {heatmap['hot_memories']}")
            >>> print(f"Access by type: {heatmap['access_by_type']}")
        """
        memories = self.get_memories(user_id, limit=1000)
        heatmap = self.observability.generate_access_heatmap(
            user_id=user_id,
            memories=memories,
            time_period_days=time_period_days,
        )
        heatmap_data: dict[str, Any] = heatmap.model_dump()
        return heatmap_data

    def profile_query_performance(
        self,
        query: str,
        user_id: str,
        k: int = 5,
    ) -> dict[str, Any]:
        """
        Profile query performance with detailed timing breakdown.

        Args:
            query: Query text
            user_id: User identifier
            k: Number of results to retrieve

        Returns:
            Performance profile dict with timings and bottlenecks

        Example:
            >>> profile = client.profile_query_performance(
            ...     "recent work",
            ...     user_id="alice",
            ...     k=10
            ... )
            >>> print(f"Total time: {profile['total_time_ms']:.2f}ms")
            >>> print(f"Bottlenecks: {profile['bottlenecks']}")
            >>> print(f"Recommendations: {profile['recommendations']}")
        """
        import time

        start_time = time.time()
        stage_timings = {}

        # Vector search
        vec_start = time.time()
        results = self.recall(query, user_id=user_id, k=k)
        stage_timings["vector_search"] = (time.time() - vec_start) * 1000

        # Calculate total time
        total_time_ms = (time.time() - start_time) * 1000

        # Identify bottlenecks
        bottlenecks = []
        if stage_timings.get("vector_search", 0) > 500:
            bottlenecks.append("vector_search_slow")

        # Generate recommendations
        recommendations = []
        if total_time_ms > 1000:
            recommendations.append("Consider using Redis caching")
        if stage_timings.get("vector_search", 0) > 500:
            recommendations.append("Optimize vector index or reduce search space")

        return {
            "query": query,
            "total_time_ms": total_time_ms,
            "stage_timings": stage_timings,
            "memory_count": len(results),
            "vector_search_ms": stage_timings.get("vector_search"),
            "bottlenecks": bottlenecks,
            "recommendations": recommendations,
        }

    def get_adaptive_context_window(
        self,
        query: str,
        user_id: str,
        context_type: str = "relevant",
    ) -> dict[str, Any]:
        """
        Get adaptive temporal context window based on query.

        Args:
            query: Query text
            user_id: User identifier
            context_type: Type of context (recent, relevant, seasonal)

        Returns:
            Temporal context window dict

        Example:
            >>> window = client.get_adaptive_context_window(
            ...     "recent meetings",
            ...     user_id="alice",
            ...     context_type="recent"
            ... )
            >>> print(f"Window size: {window['window_size_days']} days")
            >>> print(f"Start: {window['start_date']}")
            >>> print(f"Confidence: {window['confidence']}")
        """
        # Get user memories for analysis
        memories = self.get_memories(user_id, limit=1000)

        # Use enhanced temporal analyzer
        window = self.enhanced_temporal.get_adaptive_context_window(
            query=query,
            memories=memories,
            context_type=context_type,
        )

        window_result: dict[str, Any] = window.model_dump()
        return window_result

    def get_performance_snapshot(self) -> dict[str, Any]:
        """
        Get current performance snapshot.

        Returns:
            Performance snapshot dict

        Example:
            >>> snapshot = client.get_performance_snapshot()
            >>> print(f"Avg query time: {snapshot['avg_query_time_ms']:.2f}ms")
            >>> print(f"Performance score: {snapshot['performance_score']:.1f}/100")
        """
        snapshot = self.observability.get_performance_snapshot()
        snapshot_data: dict[str, Any] = snapshot.model_dump()
        return snapshot_data

    def get_performance_report(self) -> dict[str, Any]:
        """
        Generate comprehensive performance report.

        Returns:
            Performance report dict

        Example:
            >>> report = client.get_performance_report()
            >>> print(f"Slowest queries: {report['slowest_queries']}")
            >>> print(f"Bottlenecks: {report['common_bottlenecks']}")
            >>> print(f"Recommendations: {report['recommendations']}")
        """
        report: dict[str, Any] = self.observability.generate_performance_report()
        return report

    def identify_slow_queries(
        self,
        threshold_ms: Optional[float] = None,
    ) -> list[dict[str, Any]]:
        """
        Identify queries that exceeded performance threshold.

        Args:
            threshold_ms: Custom threshold (uses default if None)

        Returns:
            List of slow query profile dicts

        Example:
            >>> slow = client.identify_slow_queries(threshold_ms=500)
            >>> for query in slow[:5]:
            ...     print(f"Query: {query['query']}")
            ...     print(f"Time: {query['total_time_ms']:.2f}ms")
            ...     print(f"Bottlenecks: {query['bottlenecks']}")
        """
        slow_queries = self.observability.identify_slow_queries(threshold_ms)
        return [q.model_dump() for q in slow_queries]

    # ========================================================================
    # Memory Lifecycle & Tiering
    # ========================================================================

    def get_memory_temperature(self, memory_id: str) -> Optional[dict[str, Any]]:
        """
        Get temperature metrics for a memory.

        Returns lifecycle information including:
        - Current tier (hot/warm/cold/archived/hibernated)
        - Temperature score (0-100)
        - Access frequency and recency
        - Recommended tier based on access patterns

        Args:
            memory_id: Memory identifier

        Returns:
            Dictionary with temperature metrics or None if not found

        Example:
            >>> temp = client.get_memory_temperature("mem_123")
            >>> print(f"Tier: {temp['tier']}")
            >>> print(f"Temperature: {temp['temperature_score']:.1f}")
            >>> print(f"Access frequency: {temp['access_frequency']:.2f}/day")
        """
        try:
            # Get memory from storage
            memory = self.get_memory(memory_id)
            if not memory:
                return None

            # Calculate temperature
            temperature = self.lifecycle_manager.calculate_temperature(
                memory_id=memory.id,
                created_at=memory.created_at,
                access_count=memory.access_count,
                last_access=memory.updated_at,
                importance=memory.importance,
            )

            # Return as dictionary
            return {
                "memory_id": temperature.memory_id,
                "tier": temperature.tier.value,
                "temperature_score": temperature.temperature_score,
                "access_frequency": temperature.access_frequency,
                "recency_score": temperature.recency_score,
                "importance_weight": temperature.importance_weight,
                "access_count": temperature.access_count,
                "days_since_creation": temperature.days_since_creation,
                "days_since_last_access": temperature.days_since_last_access,
                "last_access": temperature.last_access.isoformat()
                if temperature.last_access
                else None,
                "created_at": temperature.created_at.isoformat(),
            }
        except Exception as e:
            logger.error(f"Failed to get memory temperature: {e}")
            return None

    def migrate_memory_tier(self, memory_id: str, target_tier: str) -> dict[str, Any]:
        """
        Manually migrate a memory to a specific storage tier.

        Tiers:
        - hot: Frequently accessed, cached in Redis + Vector DB
        - warm: Occasionally accessed, in Vector DB
        - cold: Rarely accessed, in Vector DB
        - archived: Very old, compressed in Vector DB
        - hibernated: Extremely old, highly compressed

        Args:
            memory_id: Memory identifier
            target_tier: Target tier (hot, warm, cold, archived, hibernated)

        Returns:
            Migration result dictionary

        Raises:
            ValueError: If tier is invalid or memory not found

        Example:
            >>> result = client.migrate_memory_tier("mem_123", "archived")
            >>> print(f"Migrated to: {result['target_tier']}")
        """
        from hippocampai.pipeline.memory_lifecycle import MemoryTier

        try:
            # Validate tier
            target_tier_enum = MemoryTier(target_tier.lower())

            # Get memory from storage
            memory = self.get_memory(memory_id)
            if not memory:
                raise ValueError(f"Memory {memory_id} not found")

            # Update metadata with new tier
            memory_data = memory.model_dump()
            if "metadata" not in memory_data:
                memory_data["metadata"] = {}
            if "lifecycle" not in memory_data["metadata"]:
                memory_data["metadata"]["lifecycle"] = {}

            memory_data["metadata"]["lifecycle"]["tier"] = target_tier_enum.value
            memory_data["metadata"]["lifecycle"]["last_tier_update"] = datetime.now(
                timezone.utc
            ).isoformat()

            # Update in vector store
            collection = (
                self.qdrant.collection_facts
                if memory.type == MemoryType.FACT
                else self.qdrant.collection_prefs
            )
            self.qdrant.update(
                collection_name=collection,
                id=memory.id,
                payload=memory_data,
            )

            logger.info(f"Migrated memory {memory_id} to tier {target_tier_enum.value}")

            return {
                "memory_id": memory_id,
                "target_tier": target_tier_enum.value,
                "migrated": True,
            }
        except Exception as e:
            logger.error(f"Failed to migrate memory tier: {e}")
            raise

    def get_tier_statistics(self, user_id: str) -> dict[str, Any]:
        """
        Get statistics about memory tiers for a user.

        Returns:
        - Total memories and size
        - Distribution across tiers
        - Average temperature per tier
        - Lifecycle configuration

        Args:
            user_id: User identifier

        Returns:
            Dictionary with tier statistics

        Example:
            >>> stats = client.get_tier_statistics("user123")
            >>> print(f"Total memories: {stats['total_memories']}")
            >>> for tier, count in stats['tier_counts'].items():
            ...     print(f"{tier}: {count} memories")
        """
        try:
            # Get all memories for user
            memories = self.get_memories(user_id=user_id, limit=10000)

            # Initialize statistics
            tier_counts: dict[str, int] = {}
            tier_temperatures: dict[str, list[float]] = {}
            total_size = 0
            total_accesses = 0

            # Process each memory
            for memory in memories:
                # Calculate temperature
                temperature = self.lifecycle_manager.calculate_temperature(
                    memory_id=memory.id,
                    created_at=memory.created_at,
                    access_count=memory.access_count,
                    last_access=memory.updated_at,
                    importance=memory.importance,
                )

                # Update tier counts
                tier = temperature.tier.value
                tier_counts[tier] = tier_counts.get(tier, 0) + 1

                # Track temperature scores
                if tier not in tier_temperatures:
                    tier_temperatures[tier] = []
                tier_temperatures[tier].append(temperature.temperature_score)

                # Update totals
                total_accesses += memory.access_count
                # Estimate size (text length)
                total_size += len(memory.text.encode("utf-8"))

            # Calculate average temperatures per tier
            tier_average_temperatures = {
                tier: sum(temps) / len(temps) if temps else 0.0
                for tier, temps in tier_temperatures.items()
            }

            return {
                "user_id": user_id,
                "total_memories": len(memories),
                "total_size_bytes": total_size,
                "total_accesses": total_accesses,
                "tier_counts": tier_counts,
                "tier_average_temperatures": tier_average_temperatures,
            }
        except Exception as e:
            logger.error(f"Failed to get tier statistics: {e}")
            return {}

    # Conversation-Aware Memory Methods

    def add_conversation_turn(
        self,
        conversation_id: str,
        speaker: str,
        text: str,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        role: str = "user",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ConversationTurn:
        """
        Add a turn to a conversation and track it.

        Args:
            conversation_id: Unique conversation identifier
            speaker: Name of the speaker
            text: Content of the turn
            user_id: Optional user identifier (defaults to conversation_id)
            session_id: Optional session identifier
            role: Speaker role (user, assistant, system, participant)
            metadata: Optional metadata

        Returns:
            Parsed conversation turn

        Example:
            ```python
            client = MemoryClient()

            # Add user turn
            turn = client.add_conversation_turn(
                conversation_id="conv_123",
                speaker="Alice",
                text="What's the weather like today?",
                role="user"
            )

            # Add assistant turn
            turn = client.add_conversation_turn(
                conversation_id="conv_123",
                speaker="Bot",
                text="It's sunny and 72°F",
                role="assistant"
            )
            ```
        """
        from hippocampai.pipeline.conversation_memory import SpeakerRole

        try:
            role_enum = SpeakerRole(role.upper())
        except ValueError:
            role_enum = SpeakerRole.USER

        user_id = user_id or conversation_id
        session_id = session_id or conversation_id

        turn = self.conversation_manager.parse_turn(
            text=text,
            speaker=speaker,
            role=role_enum,
            conversation_id=conversation_id,
            metadata=metadata,
        )

        self.conversation_manager.add_turn(
            conversation_id=conversation_id,
            session_id=session_id,
            user_id=user_id,
            turn=turn,
        )

        logger.info(f"Added conversation turn {turn.turn_id} to {conversation_id} by {speaker}")

        return turn

    def get_conversation_summary(
        self, conversation_id: str, use_llm: bool = True
    ) -> Optional[ConversationSummary]:
        """
        Get a multi-level summary of a conversation.

        Args:
            conversation_id: Conversation identifier
            use_llm: Whether to use LLM for better summarization

        Returns:
            Conversation summary with key points, decisions, action items, etc.

        Example:
            ```python
            client = MemoryClient()

            # Get conversation summary
            summary = client.get_conversation_summary("conv_123")

            print(f"Total turns: {summary.total_turns}")
            print(f"Key points: {summary.key_points}")
            print(f"Decisions: {summary.decisions}")
            print(f"Action items: {summary.action_items}")
            print(f"Unresolved questions: {summary.unresolved_questions}")
            ```
        """
        summary = self.conversation_manager.summarize_conversation(
            conversation_id=conversation_id, use_llm=use_llm
        )

        if summary:
            logger.info(
                f"Generated summary for conversation {conversation_id}: "
                f"{summary.total_turns} turns, {len(summary.key_points)} key points"
            )

        return summary

    def extract_conversation_memories(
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

        Example:
            ```python
            client = MemoryClient()

            # Add conversation turns
            client.add_conversation_turn("conv_123", "Alice", "I love pizza", role="user")
            client.add_conversation_turn("conv_123", "Bot", "Great! What toppings?", role="assistant")
            client.add_conversation_turn("conv_123", "Alice", "Pepperoni and mushrooms", role="user")

            # Extract memories from conversation
            memories = client.extract_conversation_memories(
                conversation_id="conv_123",
                user_id="alice_123"
            )

            print(f"Extracted {len(memories)} memories")
            ```
        """
        try:
            summary = self.get_conversation_summary(conversation_id=conversation_id, use_llm=True)

            if not summary:
                logger.warning(f"No summary available for conversation {conversation_id}")
                return []

            created_memories = []

            # Create memory from key points
            for idx, point in enumerate(summary.key_points):
                tags = list(summary.topics_discussed) if auto_tag else []
                tags.append(f"conversation:{conversation_id}")

                memory = self.add(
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
                tags = list(summary.topics_discussed) if auto_tag else []
                tags.extend(["decision", f"conversation:{conversation_id}"])

                memory = self.add(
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
                tags = list(summary.topics_discussed) if auto_tag else []
                tags.extend(["action_item", f"conversation:{conversation_id}"])

                memory = self.add(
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

    def suggest_memory_merges(self, user_id: str, limit: int = 100) -> list[MergeCandidate]:
        """
        Suggest memory merges based on similarity.

        Args:
            user_id: User identifier
            limit: Maximum number of memories to analyze

        Returns:
            List of merge candidates with similarity scores and conflicts

        Example:
            ```python
            client = MemoryClient()

            # Get merge suggestions
            candidates = client.suggest_memory_merges(user_id="user_123", limit=50)

            for candidate in candidates:
                print(f"Merge cluster: {candidate.memory_ids}")
                print(f"Similarity: {candidate.similarity_score}")
                print(f"Conflicts: {len(candidate.conflicts)}")
                print(f"Quality gain: {candidate.estimated_quality_gain}")
            ```
        """
        try:
            # Get recent memories
            memories = self.search(query="", user_id=user_id, k=limit, filters={})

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

            # Calculate similarity matrix using embeddings
            import numpy as np

            similarity_matrix: dict[tuple[str, str], float] = {}
            for i, mem1 in enumerate(memory_dicts):
                mem1_text = str(mem1["text"])
                mem1_id = str(mem1["id"])
                emb1 = self.embedder.encode_single(mem1_text)
                for j, mem2 in enumerate(memory_dicts):
                    if i < j:
                        mem2_text = str(mem2["text"])
                        mem2_id = str(mem2["id"])
                        emb2 = self.embedder.encode_single(mem2_text)
                        similarity = float(
                            np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
                        )
                        similarity_matrix[(mem1_id, mem2_id)] = similarity

            # Get merge suggestions
            candidates: list[Any] = self.merge_engine.suggest_merges(
                memories=memory_dicts, similarity_matrix=similarity_matrix
            )

            logger.info(f"Found {len(candidates)} merge candidates for user {user_id}")

            return candidates

        except Exception as e:
            logger.error(f"Failed to suggest merges for user {user_id}: {e}")
            return []

    def merge_memories(
        self,
        memory_ids: list[str],
        user_id: str,
        strategy: str = "combine",
        manual_resolutions: Optional[dict[str, Any]] = None,
    ) -> Optional[MergeResult]:
        """
        Merge multiple memories into one.

        Args:
            memory_ids: List of memory IDs to merge
            user_id: User identifier
            strategy: Merge strategy (newest, highest_confidence, longest, combine, manual)
            manual_resolutions: Manual conflict resolutions

        Returns:
            Merge result with merged memory ID and metrics

        Example:
            ```python
            client = MemoryClient()

            # Merge memories
            result = client.merge_memories(
                memory_ids=["mem_1", "mem_2"],
                user_id="user_123",
                strategy="combine"
            )

            print(f"Merged into: {result.merged_memory_id}")
            print(f"Conflicts resolved: {result.conflicts_resolved}")
            print(f"Quality before: {result.quality_before}")
            print(f"Quality after: {result.quality_after}")
            ```
        """
        from hippocampai.pipeline.memory_merge import MergeStrategy

        try:
            strategy_enum = MergeStrategy(strategy.lower())
        except ValueError:
            strategy_enum = MergeStrategy.COMBINE

        try:
            if len(memory_ids) < 2:
                logger.warning("Need at least 2 memories to merge")
                return None

            # Fetch memories
            memories = []
            for mem_id in memory_ids:
                mem = self.get(memory_id=mem_id)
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
                strategy=strategy_enum,
                user_id=user_id,
                manual_resolutions=manual_resolutions,
            )

            if result.success:
                # Create the merged memory
                merged_data = result.rollback_data.get("merged_memory", {})

                merged_memory = self.add(
                    text=merged_data["text"],
                    user_id=user_id,
                    memory_type=merged_data["type"],
                    importance=merged_data["importance"],
                    tags=merged_data["tags"],
                    metadata=merged_data.get("metadata", {}),
                )

                # Delete original memories
                for mem_id in memory_ids:
                    self.delete(memory_id=mem_id)

                # Update result with actual merged memory ID
                result.merged_memory_id = merged_memory.id

                logger.info(
                    f"Successfully merged {len(memory_ids)} memories into {merged_memory.id}"
                )

            return result

        except Exception as e:
            logger.error(f"Failed to merge memories: {e}")
            return None

    def preview_memory_merge(
        self,
        memory_ids: list[str],
        user_id: str,
        strategy: str = "combine",
    ) -> Optional[dict[str, Any]]:
        """
        Preview what a memory merge would look like without executing it.

        Args:
            memory_ids: List of memory IDs to preview merge
            user_id: User identifier
            strategy: Optional merge strategy

        Returns:
            Preview of merged memory with conflicts and quality metrics

        Example:
            ```python
            client = MemoryClient()

            # Preview merge
            preview = client.preview_memory_merge(
                memory_ids=["mem_1", "mem_2"],
                user_id="user_123"
            )

            print(preview["preview_text"])
            print(f"Conflicts: {preview['conflicts']}")
            print(f"Estimated quality: {preview['estimated_quality']}")
            ```
        """
        from hippocampai.pipeline.memory_merge import MergeStrategy

        try:
            strategy_enum = MergeStrategy(strategy.lower())
        except ValueError:
            strategy_enum = MergeStrategy.COMBINE

        try:
            if len(memory_ids) < 2:
                return None

            # Fetch memories
            memories = []
            for mem_id in memory_ids:
                mem = self.get(memory_id=mem_id)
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
            preview: Optional[dict[str, Any]] = self.merge_engine.preview_merge(
                memories=memories, strategy=strategy_enum
            )

            logger.info(f"Generated merge preview for {len(memory_ids)} memories")

            return preview

        except Exception as e:
            logger.error(f"Failed to preview merge: {e}")
            return None

    # Memory Operations Methods

    def clone_memory(
        self,
        memory_id: str,
        new_user_id: Optional[str] = None,
        preserve_timestamps: bool = False,
        tag_additions: Optional[list[str]] = None,
        metadata_overrides: Optional[dict[str, Any]] = None,
    ) -> Optional[Memory]:
        """
        Clone a memory with optional modifications.

        Args:
            memory_id: ID of memory to clone
            new_user_id: Optional new user ID for clone
            preserve_timestamps: Keep original created/updated timestamps
            tag_additions: Additional tags to add to clone
            metadata_overrides: Metadata fields to override

        Returns:
            Cloned memory

        Example:
            ```python
            client = MemoryClient()

            # Clone memory to another user
            cloned = client.clone_memory(
                memory_id="mem_123",
                new_user_id="user_456",
                tag_additions=["cloned"],
                metadata_overrides={"source": "cloned_from_user_123"}
            )

            print(f"Cloned to: {cloned.id}")
            ```
        """
        from hippocampai.pipeline.memory_operations import CloneOptions

        try:
            # Get original memory
            original = self.get(memory_id=memory_id)
            if not original:
                logger.error(f"Memory {memory_id} not found")
                return None

            # Convert to dict
            memory_dict = {
                "id": original.id,
                "text": original.text,
                "user_id": original.user_id,
                "session_id": original.session_id,
                "type": original.type.value,
                "importance": original.importance,
                "confidence": original.confidence,
                "tags": original.tags,
                "metadata": original.metadata,
                "created_at": original.created_at,
                "updated_at": original.updated_at,
            }

            # Create clone options
            options = CloneOptions(
                preserve_timestamps=preserve_timestamps,
                new_user_id=new_user_id,
                tag_additions=tag_additions or [],
                metadata_overrides=metadata_overrides or {},
            )

            # Clone memory
            cloned_dict = self.memory_ops.clone_memory(memory_dict, options)

            # Create in store
            cloned_memory = self.add(
                text=cloned_dict["text"],
                user_id=cloned_dict["user_id"],
                session_id=cloned_dict.get("session_id"),
                memory_type=cloned_dict["type"],
                importance=cloned_dict["importance"],
                tags=cloned_dict["tags"],
                metadata=cloned_dict["metadata"],
            )

            logger.info(f"Cloned memory {memory_id} to {cloned_memory.id}")

            cloned_result: Memory = cloned_memory
            return cloned_result

        except Exception as e:
            logger.error(f"Failed to clone memory {memory_id}: {e}")
            return None

    def create_memory_template(
        self,
        template_name: str,
        text_template: str,
        default_importance: float = 5.0,
        default_type: str = "fact",
        default_tags: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """
        Create a reusable memory template.

        Args:
            template_name: Name of the template
            text_template: Text with {variable} placeholders
            default_importance: Default importance score
            default_type: Default memory type
            default_tags: Default tags

        Returns:
            Template dict

        Example:
            ```python
            client = MemoryClient()

            # Create template
            template = client.create_memory_template(
                template_name="greeting",
                text_template="User {name} prefers to be greeted as {greeting}",
                default_importance=6.0,
                default_tags=["preference", "greeting"]
            )

            # Use template
            memory = client.instantiate_template(
                template=template,
                variables={"name": "Alice", "greeting": "Dr. Smith"},
                user_id="user_123"
            )
            ```
        """
        template: dict[str, Any] = self.memory_ops.create_template_memory(
            template_name=template_name,
            text_template=text_template,
            default_importance=default_importance,
            default_type=default_type,
            default_tags=default_tags or [],
        )

        logger.info(f"Created memory template: {template_name}")

        return template

    def instantiate_template(
        self,
        template: dict[str, Any],
        variables: dict[str, str],
        user_id: str,
        session_id: Optional[str] = None,
        overrides: Optional[dict[str, Any]] = None,
    ) -> Memory:
        """
        Create a memory from a template.

        Args:
            template: Template dict from create_memory_template
            variables: Variables to fill in template
            user_id: User ID for new memory
            session_id: Optional session ID
            overrides: Override default template values

        Returns:
            Created memory
        """
        memory_dict = self.memory_ops.instantiate_template(
            template=template,
            variables=variables,
            user_id=user_id,
            session_id=session_id,
            overrides=overrides,
        )

        # Create in store
        memory = self.add(
            text=memory_dict["text"],
            user_id=memory_dict["user_id"],
            session_id=memory_dict.get("session_id"),
            memory_type=memory_dict["type"],
            importance=memory_dict["importance"],
            tags=memory_dict["tags"],
            metadata=memory_dict["metadata"],
        )

        logger.info(f"Instantiated template {template['template_name']}: {memory.id}")

        return memory

    def batch_update_memories(
        self,
        user_id: str,
        filters: Optional[dict[str, Any]] = None,
        set_importance: Optional[float] = None,
        adjust_importance: Optional[float] = None,
        add_tags: Optional[list[str]] = None,
        remove_tags: Optional[list[str]] = None,
        set_metadata: Optional[dict[str, Any]] = None,
        archive: bool = False,
    ) -> Any:
        """
        Batch update memories matching filter criteria.

        Args:
            user_id: User ID
            filters: Filter criteria dict
            set_importance: Set importance to this value
            adjust_importance: Add/subtract from importance
            add_tags: Tags to add
            remove_tags: Tags to remove
            set_metadata: Metadata to set/update
            archive: Whether to archive matched memories

        Returns:
            Batch update result

        Example:
            ```python
            client = MemoryClient()

            # Boost importance of all work-related memories
            result = client.batch_update_memories(
                user_id="user_123",
                filters={"tags_include": ["work"]},
                adjust_importance=1.0,
                add_tags=["prioritized"]
            )

            print(f"Updated {result.total_updated} memories")
            ```
        """
        from hippocampai.pipeline.memory_operations import (
            ArchivalReason,
            BatchUpdateFilter,
            BatchUpdateOperation,
        )

        try:
            # Get memories
            all_memories = self.search(query="", user_id=user_id, k=10000, filters={})

            # Convert to dicts
            memory_dicts = []
            for mem in all_memories:
                memory_dicts.append(
                    {
                        "id": mem.id,
                        "text": mem.text,
                        "user_id": mem.user_id,
                        "session_id": mem.session_id,
                        "type": mem.type.value,
                        "importance": mem.importance,
                        "confidence": mem.confidence,
                        "tags": mem.tags,
                        "metadata": mem.metadata,
                        "created_at": mem.created_at,
                        "updated_at": mem.updated_at,
                    }
                )

            # Build filter
            filter_criteria = BatchUpdateFilter(user_ids=[user_id])
            if filters:
                for key, value in filters.items():
                    setattr(filter_criteria, key, value)

            # Build operation
            operation = BatchUpdateOperation(
                set_importance=set_importance,
                adjust_importance=adjust_importance,
                add_tags=add_tags or [],
                remove_tags=remove_tags or [],
                set_metadata=set_metadata or {},
                archive=archive,
                archive_reason=ArchivalReason.MANUAL if archive else None,
            )

            # Execute batch update
            result = self.memory_ops.batch_update(
                memories=memory_dicts,
                filter_criteria=filter_criteria,
                operation=operation,
            )

            # Update in store
            for memory_dict in memory_dicts:
                memory_id = str(memory_dict["id"])
                if memory_id in result.updated_memory_ids:
                    # Update the memory
                    self.update(
                        memory_id=memory_id,
                        text=memory_dict["text"],
                        importance=memory_dict["importance"],
                        tags=memory_dict["tags"],
                        metadata=memory_dict["metadata"],
                    )

            logger.info(
                f"Batch update: {result.total_updated} memories updated in {result.execution_time_ms:.2f}ms"
            )

            return result

        except Exception as e:
            logger.error(f"Failed to batch update memories: {e}")
            return None

    def schedule_memory_maintenance(
        self,
        action: str,
        interval_hours: int,
        filters: Optional[dict[str, Any]] = None,
    ) -> Any:
        """
        Schedule automatic memory maintenance.

        Args:
            action: Type of maintenance (refresh_embeddings, update_metadata, etc.)
            interval_hours: Hours between executions
            filters: Optional filter criteria

        Returns:
            Maintenance schedule

        Example:
            ```python
            client = MemoryClient()

            # Schedule daily importance recalculation
            schedule = client.schedule_memory_maintenance(
                action="recalculate_importance",
                interval_hours=24
            )

            print(f"Scheduled {schedule.action} every {schedule.interval_hours}h")
            ```
        """
        from hippocampai.pipeline.memory_operations import (
            BatchUpdateFilter,
            MaintenanceAction,
            MaintenanceSchedule,
        )

        try:
            action_enum = MaintenanceAction(action.lower())
        except ValueError:
            logger.error(f"Invalid maintenance action: {action}")
            return None

        filter_criteria = None
        if filters:
            filter_criteria = BatchUpdateFilter(**filters)

        schedule = MaintenanceSchedule(
            action=action_enum,
            interval_hours=interval_hours,
            next_run=datetime.now(timezone.utc),
            filter_criteria=filter_criteria,
        )

        scheduled = self.memory_ops.schedule_maintenance(schedule)

        logger.info(f"Scheduled {action} maintenance every {interval_hours} hours")

        return scheduled

    def archive_memories(
        self,
        user_id: str,
        stale_threshold_days: Optional[int] = None,
        low_importance_threshold: Optional[float] = None,
        dry_run: bool = True,
    ) -> Any:
        """
        Archive old or low-value memories.

        Args:
            user_id: User ID
            stale_threshold_days: Archive if not updated in N days
            low_importance_threshold: Archive if importance below this
            dry_run: Preview without actually archiving

        Returns:
            Batch update result with archival stats

        Example:
            ```python
            client = MemoryClient()

            # Preview archival
            result = client.archive_memories(
                user_id="user_123",
                stale_threshold_days=180,
                low_importance_threshold=2.0,
                dry_run=True
            )

            print(f"Would archive {result.total_matched} memories")

            # Execute archival
            result = client.archive_memories(
                user_id="user_123",
                stale_threshold_days=180,
                low_importance_threshold=2.0,
                dry_run=False
            )
            ```
        """
        from hippocampai.pipeline.memory_operations import ArchivalPolicy, ArchivalReason

        try:
            # Get memories
            all_memories = self.search(query="", user_id=user_id, k=10000, filters={})

            # Convert to dicts
            memory_dicts = []
            for mem in all_memories:
                memory_dicts.append(
                    {
                        "id": mem.id,
                        "text": mem.text,
                        "user_id": mem.user_id,
                        "importance": mem.importance,
                        "confidence": mem.confidence,
                        "tags": mem.tags,
                        "metadata": mem.metadata,
                        "created_at": mem.created_at,
                        "updated_at": mem.updated_at,
                        "access_count": getattr(mem, "access_count", 0),
                    }
                )

            # Create policy
            policy = ArchivalPolicy(
                name="manual_archival",
                stale_threshold_days=stale_threshold_days,
                low_importance_threshold=low_importance_threshold,
                archive_reason=ArchivalReason.RETENTION_POLICY,
                dry_run=dry_run,
            )

            # Apply policy
            result = self.memory_ops.apply_archival_policies(
                memories=memory_dicts, policies=[policy]
            )

            if not dry_run:
                # Update archived memories in store
                for memory_dict in memory_dicts:
                    if (
                        memory_dict.get("archived")
                        and memory_dict["id"] in result.archived_memory_ids
                    ):
                        # Ensure metadata is a dict
                        if not isinstance(memory_dict.get("metadata"), dict):
                            memory_dict["metadata"] = {}
                        metadata = memory_dict["metadata"]
                        if isinstance(metadata, dict):
                            metadata["archived"] = True
                            archived_at = memory_dict.get("archived_at", datetime.now(timezone.utc))
                            if isinstance(archived_at, datetime):
                                metadata["archived_at"] = archived_at.isoformat()
                            else:
                                metadata["archived_at"] = datetime.now(timezone.utc).isoformat()
                            self.update(
                                memory_id=str(memory_dict["id"]),
                                metadata=metadata,
                            )
                            for archived_collection in (
                                self.config.collection_facts,
                                self.config.collection_prefs,
                            ):
                                if self.qdrant.get(
                                    archived_collection, str(memory_dict["id"])
                                ):
                                    self.qdrant.update(
                                        archived_collection,
                                        str(memory_dict["id"]),
                                        {
                                            "is_archived": True,
                                            "metadata": metadata,
                                        },
                                    )
                                    break

            mode = "DRY RUN: " if dry_run else ""
            logger.info(f"{mode}Archived {result.total_archived} memories for user {user_id}")

            return result

        except Exception as e:
            logger.error(f"Failed to archive memories: {e}")
            return None

    def garbage_collect_memories(
        self,
        user_id: str,
        policy: str = "moderate",
        min_age_days: int = 30,
        dry_run: bool = True,
    ) -> Any:
        """
        Garbage collect low-value memories.

        Args:
            user_id: User ID
            policy: GC policy (aggressive, moderate, conservative)
            min_age_days: Minimum age before considering for GC
            dry_run: Preview without actually deleting

        Returns:
            Garbage collection result

        Example:
            ```python
            client = MemoryClient()

            # Preview GC
            result = client.garbage_collect_memories(
                user_id="user_123",
                policy="moderate",
                min_age_days=90,
                dry_run=True
            )

            print(f"Would collect {result.total_collected} memories")
            print(f"Space reclaimed: {result.space_reclaimed_bytes} bytes")

            # Execute GC
            result = client.garbage_collect_memories(
                user_id="user_123",
                policy="moderate",
                min_age_days=90,
                dry_run=False
            )
            ```
        """
        from hippocampai.pipeline.memory_operations import (
            GarbageCollectionConfig,
            GarbageCollectionPolicy,
        )

        try:
            policy_enum = GarbageCollectionPolicy(policy.lower())
        except ValueError:
            logger.error(f"Invalid GC policy: {policy}")
            return None

        try:
            # Get memories
            all_memories = self.search(query="", user_id=user_id, k=10000, filters={})

            # Convert to dicts
            memory_dicts = []
            for mem in all_memories:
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
                        "access_count": getattr(mem, "access_count", 0),
                    }
                )

            # Create GC config
            config = GarbageCollectionConfig(
                policy=policy_enum, min_age_days=min_age_days, dry_run=dry_run
            )

            # Execute GC
            result = self.memory_ops.garbage_collect(memories=memory_dicts, config=config)

            if not dry_run:
                # Delete collected memories
                for mem_id in result.collected_memory_ids:
                    self.delete(memory_id=mem_id)

            mode = "DRY RUN: " if dry_run else ""
            logger.info(
                f"{mode}Garbage collected {result.total_collected} memories "
                f"({result.space_reclaimed_bytes} bytes)"
            )

            return result

        except Exception as e:
            logger.error(f"Failed to garbage collect memories: {e}")
            return None

    # Adaptive Learning Methods

    def record_memory_access(
        self,
        memory_id: str,
        access_type: str = "read",
        context: Optional[str] = None,
        co_accessed_ids: Optional[list[str]] = None,
        relevance_score: Optional[float] = None,
    ) -> None:
        """
        Record a memory access event for learning patterns.

        Args:
            memory_id: Memory that was accessed
            access_type: Type of access (read, update, search, etc.)
            context: Optional context or query that led to access
            co_accessed_ids: Other memories accessed in same request
            relevance_score: Relevance score if from search

        Example:
            ```python
            client = MemoryClient()

            # Record access when searching
            memories = client.search("pizza toppings", user_id="user_123")
            for mem in memories:
                client.record_memory_access(
                    memory_id=mem.id,
                    access_type="search",
                    context="pizza toppings",
                    relevance_score=mem.score
                )
            ```
        """
        from hippocampai.pipeline.adaptive_learning import AccessEvent

        event = AccessEvent(
            memory_id=memory_id,
            timestamp=datetime.now(timezone.utc),
            access_type=access_type,
            context=context,
            co_accessed_ids=co_accessed_ids or [],
            relevance_score=relevance_score,
        )

        self.adaptive_learning.record_access(event)

        logger.debug(f"Recorded {access_type} access for memory {memory_id}")

    def analyze_memory_access_pattern(self, memory_id: str, force_refresh: bool = False) -> Any:
        """
        Analyze access pattern for a memory.

        Args:
            memory_id: Memory to analyze
            force_refresh: Force new analysis even if cached

        Returns:
            Access pattern analysis

        Example:
            ```python
            client = MemoryClient()

            analysis = client.analyze_memory_access_pattern("mem_123")

            print(f"Pattern: {analysis.pattern_type}")
            print(f"Frequency: {analysis.access_frequency} times/day")
            print(f"Trend: {analysis.trend}")
            print(f"Co-occurring memories: {analysis.co_occurring_memories}")
            ```
        """
        analysis = self.adaptive_learning.analyze_access_pattern(
            memory_id, force_refresh=force_refresh
        )

        if analysis:
            logger.info(
                f"Access pattern for {memory_id}: {analysis.pattern_type.value} "
                f"({analysis.access_frequency:.2f} accesses/day, {analysis.trend} trend)"
            )

        return analysis

    def get_refresh_recommendations(self, user_id: str, limit: int = 20) -> list:
        """
        Get recommendations for memories that should be refreshed.

        Args:
            user_id: User identifier
            limit: Maximum recommendations to return

        Returns:
            List of refresh recommendations, sorted by priority

        Example:
            ```python
            client = MemoryClient()

            recommendations = client.get_refresh_recommendations("user_123", limit=10)

            for rec in recommendations:
                print(f"Memory {rec.memory_id}:")
                print(f"  Priority: {rec.priority}")
                print(f"  Reason: {rec.reason}")
                print(f"  Staleness: {rec.staleness_score:.2f}")
                print(f"  Suggested sources: {rec.suggested_sources}")
            ```
        """
        try:
            # Get user memories
            memories = self.search(query="", user_id=user_id, k=1000, filters={})

            recommendations = []

            for mem in memories:
                # Get or analyze access pattern
                pattern = self.adaptive_learning.analyze_access_pattern(mem.id)

                # Get refresh recommendation
                rec = self.adaptive_learning.recommend_refresh(
                    memory_id=mem.id,
                    current_importance=mem.importance,
                    last_updated=mem.updated_at,
                    access_pattern=pattern,
                )

                if rec:
                    recommendations.append(rec)

            # Sort by priority
            priority_order = {
                "critical": 0,
                "high": 1,
                "medium": 2,
                "low": 3,
            }
            recommendations.sort(
                key=lambda r: (
                    priority_order.get(r.priority.value, 99),
                    -r.staleness_score,
                )
            )

            logger.info(
                f"Generated {len(recommendations)} refresh recommendations for user {user_id}"
            )

            return recommendations[:limit]

        except Exception as e:
            logger.error(f"Failed to get refresh recommendations: {e}")
            return []

    def get_compression_recommendations(self, user_id: str, limit: int = 20) -> list:
        """
        Get recommendations for adaptive memory compression.

        Args:
            user_id: User identifier
            limit: Maximum recommendations to return

        Returns:
            List of compression recommendations, sorted by space savings

        Example:
            ```python
            client = MemoryClient()

            recommendations = client.get_compression_recommendations("user_123")

            total_savings = sum(r.estimated_space_savings for r in recommendations)
            print(f"Potential space savings: {total_savings} bytes")

            for rec in recommendations:
                print(f"Memory {rec.memory_id}:")
                print(f"  {rec.current_level} -> {rec.recommended_level}")
                print(f"  Reason: {rec.reason}")
                print(f"  Savings: {rec.estimated_space_savings} bytes")
            ```
        """
        try:
            # Get user memories
            memories = self.search(query="", user_id=user_id, k=1000, filters={})

            recommendations = []

            for mem in memories:
                # Calculate age
                age_days = (datetime.now(timezone.utc) - mem.created_at).total_seconds() / 86400

                # Get current compression level from metadata
                from hippocampai.pipeline.adaptive_learning import CompressionLevel

                current_compression = CompressionLevel(
                    mem.metadata.get("compression_level", "none")
                )

                # Get or analyze access pattern
                pattern = self.adaptive_learning.analyze_access_pattern(mem.id)

                # Get compression recommendation
                rec = self.adaptive_learning.recommend_compression(
                    memory_id=mem.id,
                    current_importance=mem.importance,
                    age_days=int(age_days),
                    text_length=len(mem.text),
                    current_compression=current_compression,
                    access_pattern=pattern,
                )

                if rec:
                    recommendations.append(rec)

            # Sort by space savings
            recommendations.sort(key=lambda r: r.estimated_space_savings, reverse=True)

            total_savings = sum(r.estimated_space_savings for r in recommendations)

            logger.info(
                f"Generated {len(recommendations)} compression recommendations "
                f"for user {user_id} (potential {total_savings} bytes savings)"
            )

            return recommendations[:limit]

        except Exception as e:
            logger.error(f"Failed to get compression recommendations: {e}")
            return []

    def apply_compression_recommendation(
        self, memory_id: str, compression_level: str
    ) -> Optional[Memory]:
        """
        Apply compression to a memory.

        Args:
            memory_id: Memory to compress
            compression_level: Compression level (none, light, moderate, aggressive, archived)

        Returns:
            Updated memory

        Example:
            ```python
            client = MemoryClient()

            # Get recommendations
            recs = client.get_compression_recommendations("user_123")

            # Apply first recommendation
            if recs:
                compressed = client.apply_compression_recommendation(
                    recs[0].memory_id,
                    recs[0].recommended_level.value
                )
            ```
        """
        from hippocampai.pipeline.adaptive_learning import CompressionLevel

        try:
            compression_enum = CompressionLevel(compression_level.lower())
        except ValueError:
            logger.error(f"Invalid compression level: {compression_level}")
            return None

        try:
            # Get memory
            memory = self.get(memory_id=memory_id)
            if not memory:
                return None

            # Apply compression based on level
            compressed_text = memory.text

            if compression_enum == CompressionLevel.LIGHT:
                # Light: Remove redundant whitespace, minor cleanup
                compressed_text = " ".join(memory.text.split())

            elif compression_enum == CompressionLevel.MODERATE:
                # Moderate: Summarize if LLM available
                if self.llm:
                    target_length = len(memory.text) // 2
                    prompt = f"Summarize the following text in approximately {target_length} characters:\n\n{memory.text}"
                    compressed_text = self.llm.generate(prompt, max_tokens=target_length // 4)
                else:
                    # Truncate to 50%
                    compressed_text = memory.text[: len(memory.text) // 2] + "..."

            elif compression_enum == CompressionLevel.AGGRESSIVE:
                # Aggressive: Heavy summarization
                if self.llm:
                    target_length = len(memory.text) // 3
                    prompt = f"Provide a brief summary of the following text in approximately {target_length} characters:\n\n{memory.text}"
                    compressed_text = self.llm.generate(prompt, max_tokens=target_length // 4)
                else:
                    # Truncate to 30%
                    compressed_text = memory.text[: len(memory.text) // 3] + "..."

            elif compression_enum == CompressionLevel.ARCHIVED:
                # Archived: Minimal representation
                compressed_text = memory.text[:100] + "... [archived]"

            # Update memory
            memory.metadata["compression_level"] = compression_level
            memory.metadata["original_length"] = len(memory.text)
            memory.metadata["compressed_at"] = datetime.now(timezone.utc).isoformat()

            updated = self.update(
                memory_id=memory_id,
                text=compressed_text,
                metadata=memory.metadata,
            )

            logger.info(
                f"Compressed memory {memory_id} to {compression_level} level "
                f"({len(memory.text)} -> {len(compressed_text)} bytes)"
            )

            return updated

        except Exception as e:
            logger.error(f"Failed to apply compression: {e}")
            return None

    def get_access_statistics(self) -> dict[str, Any]:
        """
        Get overall access statistics and patterns.

        Returns:
            Dictionary with access statistics

        Example:
            ```python
            client = MemoryClient()

            stats = client.get_access_statistics()

            print(f"Total accesses: {stats['total_access_events']}")
            print(f"Unique memories: {stats['unique_memories_accessed']}")
            print(f"Top accessed: {stats['top_accessed_memories'][:5]}")
            print(f"Top contexts: {stats['top_access_contexts'][:5]}")
            ```
        """
        stats: dict[str, Any] = self.adaptive_learning.get_access_statistics()

        logger.info(
            f"Access statistics: {stats['total_access_events']} events, "
            f"{stats['unique_memories_accessed']} unique memories"
        )

        return stats

    # Convenience method aliases for common operations
    def add(self, **kwargs: Any) -> Memory:
        """Alias for remember() method."""
        return self.remember(**kwargs)

    def search(self, **kwargs: Any) -> list[Memory]:
        """Alias for recall() method."""
        results = self.recall(**kwargs)
        return [r.memory for r in results]

    def get(self, memory_id: str, **kwargs: Any) -> Optional[Memory]:
        """Alias for get_memory() method."""
        return self.get_memory(memory_id=memory_id, **kwargs)

    def delete(self, memory_id: str, **kwargs: Any) -> bool:
        """Alias for delete_memory() method."""
        return self.delete_memory(memory_id=memory_id, **kwargs)

    def update(self, memory_id: str, **kwargs: Any) -> Optional[Memory]:
        """Alias for update_memory() method."""
        return self.update_memory(memory_id=memory_id, **kwargs)

    # =========================================================================
    # Bi-temporal Fact Tracking
    # =========================================================================

    def _get_bitemporal_store(self) -> "BiTemporalStore":
        """Get or create the bi-temporal store (lazy initialization)."""
        if not hasattr(self, "_bitemporal_store"):
            from hippocampai.storage.bitemporal_store import BiTemporalStore

            self._bitemporal_store = BiTemporalStore(qdrant_store=self.qdrant)
        return self._bitemporal_store

    def store_bitemporal_fact(
        self,
        text: str,
        user_id: str,
        entity_id: Optional[str] = None,
        property_name: Optional[str] = None,
        event_time: Optional[datetime] = None,
        valid_from: Optional[datetime] = None,
        valid_to: Optional[datetime] = None,
        confidence: float = 0.9,
        source: str = "conversation",
        metadata: Optional[dict[str, Any]] = None,
    ) -> "BiTemporalFact":
        """Store a fact with bi-temporal tracking.

        Bi-temporal facts track two time dimensions:
        - event_time: When the fact occurred/was stated
        - valid_time: [valid_from, valid_to) interval when fact is true
        - system_time: When HippocampAI recorded it (automatic)

        Args:
            text: The fact content
            user_id: User ID
            entity_id: Optional entity this fact is about
            property_name: Optional property name (e.g., "employer")
            event_time: When the fact occurred (default: now)
            valid_from: Start of validity (default: now)
            valid_to: End of validity (None = still valid)
            confidence: Confidence score (0.0-1.0)
            source: Source of the fact
            metadata: Additional metadata

        Returns:
            The stored BiTemporalFact

        Example:
            ```python
            # Store a fact about employment
            fact = client.store_bitemporal_fact(
                text="Alice works at Google",
                user_id="alice",
                entity_id="alice",
                property_name="employer",
                valid_from=datetime(2023, 1, 1),
            )

            # Later, update when she changes jobs
            client.revise_bitemporal_fact(
                original_fact_id=fact.id,
                new_text="Alice works at Microsoft",
                user_id="alice",
                reason="job_change",
            )
            ```
        """
        from hippocampai.models.bitemporal import BiTemporalFact

        now = datetime.now(timezone.utc)

        fact = BiTemporalFact(
            text=text,
            user_id=user_id,
            entity_id=entity_id,
            property_name=property_name,
            event_time=event_time or now,
            valid_from=valid_from or now,
            valid_to=valid_to,
            system_time=now,
            confidence=confidence,
            source=source,
            metadata=metadata or {},
        )

        # Generate embedding
        vector = self.embedder.encode_single(text)

        # Store
        store = self._get_bitemporal_store()
        stored_fact = store.store_fact(fact, vector.tolist())

        logger.info(
            f"Stored bi-temporal fact: {stored_fact.id} "
            f"(entity={entity_id}, property={property_name})"
        )

        return stored_fact

    def revise_bitemporal_fact(
        self,
        original_fact_id: str,
        new_text: str,
        user_id: str,
        new_valid_from: Optional[datetime] = None,
        new_valid_to: Optional[datetime] = None,
        reason: str = "correction",
        confidence: float = 0.9,
        metadata: Optional[dict[str, Any]] = None,
    ) -> "BiTemporalFact":
        """Revise an existing bi-temporal fact.

        Creates a new version that supersedes the original without deleting history.

        Args:
            original_fact_id: ID of the fact to revise
            new_text: New fact content
            user_id: User ID
            new_valid_from: New validity start (default: now)
            new_valid_to: New validity end (None = still valid)
            reason: Reason for revision
            confidence: Confidence score
            metadata: Additional metadata

        Returns:
            The new fact version

        Example:
            ```python
            # Original fact
            fact = client.store_bitemporal_fact(
                text="Alice is 25 years old",
                user_id="alice",
                entity_id="alice",
                property_name="age",
            )

            # One year later, revise
            new_fact = client.revise_bitemporal_fact(
                original_fact_id=fact.id,
                new_text="Alice is 26 years old",
                user_id="alice",
                reason="birthday",
            )
            ```
        """
        from hippocampai.models.bitemporal import FactRevision

        revision = FactRevision(
            original_fact_id=original_fact_id,
            new_text=new_text,
            new_valid_from=new_valid_from,
            new_valid_to=new_valid_to,
            reason=reason,
            confidence=confidence,
            metadata=metadata or {},
        )

        # Generate embedding for new text
        vector = self.embedder.encode_single(new_text)

        store = self._get_bitemporal_store()
        new_fact = store.revise_fact(revision, vector.tolist(), user_id)

        logger.info(
            f"Revised bi-temporal fact: {original_fact_id} -> {new_fact.id} (reason={reason})"
        )

        return new_fact

    def retract_bitemporal_fact(
        self,
        fact_id: str,
        reason: str = "retracted",
    ) -> bool:
        """Retract a bi-temporal fact (mark as invalid without deleting).

        Args:
            fact_id: ID of the fact to retract
            reason: Reason for retraction

        Returns:
            True if retracted successfully
        """
        store = self._get_bitemporal_store()
        result = store.retract_fact(fact_id, reason)

        if result:
            logger.info(f"Retracted bi-temporal fact: {fact_id} (reason={reason})")
        else:
            logger.warning(f"Failed to retract bi-temporal fact: {fact_id}")

        return result

    def query_bitemporal_facts(
        self,
        user_id: str,
        query: Optional[str] = None,
        entity_id: Optional[str] = None,
        property_name: Optional[str] = None,
        as_of_system_time: Optional[datetime] = None,
        valid_at: Optional[datetime] = None,
        valid_from: Optional[datetime] = None,
        valid_to: Optional[datetime] = None,
        include_superseded: bool = False,
        include_retracted: bool = False,
        limit: int = 100,
    ) -> "BiTemporalQueryResult":
        """Query bi-temporal facts with temporal filters.

        Supports three query modes:
        1. Current: Get currently valid facts (default)
        2. As-of system time: What did we believe at time T?
        3. Valid-time range: What was valid during [start, end]?

        Args:
            user_id: User ID
            query: Optional semantic search query
            entity_id: Filter by entity
            property_name: Filter by property
            as_of_system_time: Query as of this system time
            valid_at: Point-in-time validity check
            valid_from: Valid-time range start
            valid_to: Valid-time range end
            include_superseded: Include superseded facts
            include_retracted: Include retracted facts
            limit: Maximum results

        Returns:
            BiTemporalQueryResult with matching facts

        Example:
            ```python
            # Get currently valid facts
            result = client.query_bitemporal_facts(user_id="alice")

            # What did we believe last month?
            result = client.query_bitemporal_facts(
                user_id="alice",
                as_of_system_time=datetime(2024, 11, 1),
            )

            # What was valid during Q1 2024?
            result = client.query_bitemporal_facts(
                user_id="alice",
                valid_from=datetime(2024, 1, 1),
                valid_to=datetime(2024, 4, 1),
            )

            # Get employment history for Alice
            result = client.query_bitemporal_facts(
                user_id="alice",
                entity_id="alice",
                property_name="employer",
                include_superseded=True,  # Show all versions
            )
            ```
        """
        from hippocampai.models.bitemporal import BiTemporalQuery

        bt_query = BiTemporalQuery(
            user_id=user_id,
            entity_id=entity_id,
            property_name=property_name,
            text_query=query,
            as_of_system_time=as_of_system_time,
            valid_at=valid_at,
            valid_from=valid_from,
            valid_to=valid_to,
            include_superseded=include_superseded,
            include_retracted=include_retracted,
            limit=limit,
        )

        # Generate query vector if semantic search requested
        query_vector = None
        if query:
            query_vector = self.embedder.encode_single(query).tolist()

        store = self._get_bitemporal_store()
        result = store.query(bt_query, query_vector)

        logger.debug(
            f"Bi-temporal query returned {len(result.facts)} facts "
            f"(user={user_id}, as_of={as_of_system_time})"
        )

        return result

    def get_bitemporal_fact(self, fact_id: str) -> Optional["BiTemporalFact"]:
        """Get a single bi-temporal fact version by its storage ID."""
        store = self._get_bitemporal_store()
        return store.get_fact_by_id(fact_id)

    def get_bitemporal_fact_history(
        self, fact_id: str, user_id: Optional[str] = None
    ) -> list["BiTemporalFact"]:
        """Get all versions of a logical fact (optionally tenant-scoped).

        Args:
            fact_id: The logical fact ID
            user_id: Optional tenant scope; recommended when fact IDs are shared

        Returns:
            All versions sorted by system_time

        Example:
            ```python
            # Get history of Alice's employer
            history = client.get_bitemporal_fact_history(fact_id="...")
            for version in history:
                print(f"{version.system_time}: {version.text} "
                      f"(valid: {version.valid_from} - {version.valid_to})")
            ```
        """
        store = self._get_bitemporal_store()
        return store.get_fact_history(fact_id, user_id=user_id)

    def get_latest_valid_fact(
        self,
        user_id: str,
        entity_id: Optional[str] = None,
        property_name: Optional[str] = None,
    ) -> Optional["BiTemporalFact"]:
        """Get the latest valid fact for an entity/property.

        Args:
            user_id: User ID
            entity_id: Entity ID
            property_name: Property name

        Returns:
            Latest valid fact or None

        Example:
            ```python
            # Get Alice's current employer
            fact = client.get_latest_valid_fact(
                user_id="alice",
                entity_id="alice",
                property_name="employer",
            )
            if fact:
                print(f"Alice works at: {fact.text}")
            ```
        """
        store = self._get_bitemporal_store()
        return store.get_latest_valid_fact(user_id, entity_id, property_name)

    # =========================================================================
    # Automated Context Assembly
    # =========================================================================

    def assemble_context(
        self,
        query: str,
        user_id: str,
        session_id: Optional[str] = None,
        token_budget: int = 4000,
        max_items: int = 20,
        recency_bias: float = 0.3,
        entity_focus: Optional[list[str]] = None,
        type_filter: Optional[list[str]] = None,
        min_relevance: float = 0.1,
        allow_summaries: bool = True,
        include_citations: bool = True,
        deduplicate: bool = True,
        time_range_days: Optional[int] = None,
    ) -> "ContextPack":
        """Assemble a context pack for LLM prompts.

        This is the main entry point for automated context assembly.
        Instead of manually retrieving and selecting memories, use this
        method to get a ready-to-use context pack.

        Args:
            query: User query to find relevant context for
            user_id: User ID
            session_id: Optional session ID for session-scoped context
            token_budget: Maximum tokens for context (default: 4000)
            max_items: Maximum memory items (default: 20)
            recency_bias: Weight for recent memories 0-1 (default: 0.3)
            entity_focus: Optional entities to prioritize
            type_filter: Optional memory types to include
            min_relevance: Minimum relevance score 0-1 (default: 0.1)
            allow_summaries: Allow summarization when budget exceeded (default: True)
            include_citations: Include memory IDs as citations (default: True)
            deduplicate: Remove duplicate memories (default: True)
            time_range_days: Optional limit to memories from last N days

        Returns:
            ContextPack with assembled context

        Example:
            ```python
            # Basic usage
            pack = client.assemble_context(
                query="What are my coffee preferences?",
                user_id="alice",
            )
            prompt = f"{pack.final_context_text}\\n\\nUser: {query}"

            # With constraints
            pack = client.assemble_context(
                query="Recent work updates",
                user_id="alice",
                token_budget=2000,
                type_filter=["fact", "event"],
                time_range_days=7,
            )

            # Access structured data
            print(f"Selected {len(pack.selected_items)} memories")
            print(f"Citations: {pack.citations}")
            print(f"Dropped {len(pack.dropped_items)} items")
            ```
        """
        from hippocampai.context.assembler import ContextAssembler
        from hippocampai.context.models import ContextConstraints

        constraints = ContextConstraints(
            token_budget=token_budget,
            max_items=max_items,
            recency_bias=recency_bias,
            entity_focus=entity_focus,
            type_filter=type_filter,
            min_relevance=min_relevance,
            allow_summaries=allow_summaries,
            include_citations=include_citations,
            deduplicate=deduplicate,
            time_range_days=time_range_days,
        )

        assembler = ContextAssembler(client=self)
        pack = assembler.assemble_context(
            query=query,
            user_id=user_id,
            session_id=session_id,
            constraints=constraints,
        )

        logger.info(
            f"Assembled context: {len(pack.selected_items)} items, "
            f"{pack.total_tokens} tokens (budget: {token_budget})"
        )

        return pack

    # ------------------------------------------------------------------
    # Prospective Memory convenience methods
    # ------------------------------------------------------------------

    def create_prospective_intent(
        self,
        user_id: str,
        intent_text: str,
        trigger_type: str = "event_based",
        action_description: str = "",
        **kwargs: Any,
    ) -> Any:
        """Create a prospective memory intent.

        Args:
            user_id: User identifier.
            intent_text: What to remember to do.
            trigger_type: 'time_based', 'event_based', or 'hybrid'.
            action_description: Description of the action to perform.
            **kwargs: Additional fields passed to ProspectiveMemoryManager.create_intent().

        Returns:
            ProspectiveIntent object.
        """
        if not self.prospective:
            raise RuntimeError("Prospective memory not enabled")
        from hippocampai.prospective.prospective_memory import ProspectiveTriggerType

        tt = ProspectiveTriggerType(trigger_type)
        return self.prospective.create_intent(
            user_id=user_id,
            intent_text=intent_text,
            trigger_type=tt,
            action_description=action_description,
            **kwargs,
        )

    def parse_prospective_intent(self, user_id: str, text: str) -> Any:
        """Parse natural language into a prospective intent.

        Args:
            user_id: User identifier.
            text: Natural language description of the intent.

        Returns:
            ProspectiveIntent object.
        """
        if not self.prospective:
            raise RuntimeError("Prospective memory not enabled")
        return self.prospective.create_intent_from_natural_language(user_id=user_id, text=text)

    def list_prospective_intents(self, user_id: str, status: Optional[str] = None) -> list[Any]:
        """List prospective intents for a user.

        Args:
            user_id: User identifier.
            status: Optional status filter ('pending', 'triggered', 'completed', 'expired', 'cancelled').

        Returns:
            List of ProspectiveIntent objects.
        """
        if not self.prospective:
            raise RuntimeError("Prospective memory not enabled")
        from hippocampai.prospective.prospective_memory import ProspectiveStatus

        s = ProspectiveStatus(status) if status else None
        return self.prospective.list_intents(user_id=user_id, status=s)

    def get_prospective_intent(self, intent_id: str) -> Optional[Any]:
        """Get a prospective intent by ID.

        Args:
            intent_id: Intent identifier.

        Returns:
            ProspectiveIntent or None.
        """
        if not self.prospective:
            raise RuntimeError("Prospective memory not enabled")
        return self.prospective.get_intent(intent_id=intent_id)

    def cancel_prospective_intent(self, intent_id: str, user_id: str) -> Any:
        """Cancel a prospective intent.

        Args:
            intent_id: Intent identifier.
            user_id: User identifier (must match intent owner).

        Returns:
            Updated ProspectiveIntent or None.
        """
        if not self.prospective:
            raise RuntimeError("Prospective memory not enabled")
        return self.prospective.cancel_intent(intent_id=intent_id, user_id=user_id)

    def complete_prospective_intent(self, intent_id: str, user_id: str) -> Any:
        """Mark a prospective intent as completed.

        Args:
            intent_id: Intent identifier.
            user_id: User identifier (must match intent owner).

        Returns:
            Updated ProspectiveIntent or None.
        """
        if not self.prospective:
            raise RuntimeError("Prospective memory not enabled")
        return self.prospective.complete_intent(intent_id=intent_id, user_id=user_id)

    def evaluate_prospective_context(
        self,
        user_id: str,
        context_text: str,
        context_embedding: Optional[list[float]] = None,
    ) -> list[Any]:
        """Evaluate context against pending prospective intents.

        Args:
            user_id: User identifier.
            context_text: Text of the current context/query.
            context_embedding: Optional embedding vector for similarity matching.

        Returns:
            List of triggered ProspectiveIntent objects.
        """
        if not self.prospective:
            raise RuntimeError("Prospective memory not enabled")
        return self.prospective.evaluate_context(
            user_id=user_id,
            context_text=context_text,
            context_embedding=context_embedding,
        )

    # ------------------------------------------------------------------
    # Truth Maintenance System methods
    # ------------------------------------------------------------------

    def evaluate_belief(
        self,
        memory_id: str,
        text: str,
        user_id: str,
        confidence: float = 1.0,
        justification_type: str = "direct_observation",
        source_memory_ids: Optional[list[str]] = None,
    ) -> Any:
        """Evaluate and register a belief from a memory in the TMS.

        Args:
            memory_id: Memory identifier.
            text: Text content of the belief.
            user_id: User identifier.
            confidence: Confidence score (0-1).
            justification_type: How the belief was justified.
            source_memory_ids: IDs of memories that support this belief.

        Returns:
            BeliefRecord object.
        """
        if not self.truth_maintenance:
            raise RuntimeError("Truth maintenance system not enabled")
        return self.truth_maintenance.evaluate_belief(
            memory_id=memory_id,
            text=text,
            user_id=user_id,
            confidence=confidence,
            justification_type=justification_type,
            source_memory_ids=source_memory_ids,
        )

    def get_belief_state(self, memory_id: str) -> Optional[Any]:
        """Get the belief state for a memory.

        Args:
            memory_id: Memory identifier.

        Returns:
            BeliefRecord or None.
        """
        if not self.truth_maintenance:
            raise RuntimeError("Truth maintenance system not enabled")
        return self.truth_maintenance.get_belief_by_memory(memory_id=memory_id)

    def revise_belief(
        self,
        belief_id: str,
        new_state: str,
        reason: str = "",
        triggered_by: Optional[str] = None,
    ) -> Any:
        """Revise a belief's state in the TMS.

        Args:
            belief_id: Belief identifier.
            new_state: New state ('active', 'retracted', 'suspended', 'contradicted').
            reason: Reason for the revision.
            triggered_by: ID of the belief that triggered this revision.

        Returns:
            BeliefRevision object.
        """
        if not self.truth_maintenance:
            raise RuntimeError("Truth maintenance system not enabled")
        return self.truth_maintenance.revise_belief(
            belief_id=belief_id,
            new_state=new_state,
            reason=reason,
            triggered_by=triggered_by,
        )

    def get_contradictions(self, user_id: str, include_resolved: bool = False) -> list[Any]:
        """Get contradictions for a user's beliefs.

        Args:
            user_id: User identifier.
            include_resolved: Whether to include resolved contradictions.

        Returns:
            List of ContradictionLink objects.
        """
        if not self.truth_maintenance:
            raise RuntimeError("Truth maintenance system not enabled")
        return self.truth_maintenance.get_contradictions(
            user_id=user_id, include_resolved=include_resolved
        )

    def get_belief_history(self, belief_id: str) -> list[Any]:
        """Get revision history for a belief.

        Args:
            belief_id: Belief identifier.

        Returns:
            List of BeliefRevision objects.
        """
        if not self.truth_maintenance:
            raise RuntimeError("Truth maintenance system not enabled")
        return self.truth_maintenance.get_belief_history(belief_id=belief_id)

    def resolve_contradiction(
        self,
        link_id: str,
        winning_belief_id: str,
        strategy: str = "manual",
    ) -> Any:
        """Resolve a contradiction by choosing a winning belief.

        The losing belief is retracted.

        Args:
            link_id: ID of the ContradictionLink to resolve.
            winning_belief_id: ID of the belief that should remain ACTIVE.
            strategy: Description of the resolution strategy used.

        Returns:
            Updated ContradictionLink object.

        Raises:
            RuntimeError: If truth maintenance system is not enabled.
            ValueError: If link_id or winning_belief_id is not found.
        """
        if not self.truth_maintenance:
            raise RuntimeError("Truth maintenance system not enabled")
        return self.truth_maintenance.resolve_contradiction(
            link_id=link_id,
            winning_belief_id=winning_belief_id,
            strategy=strategy,
        )
