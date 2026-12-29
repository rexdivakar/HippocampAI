"""Canonical engine settings and repository contracts shared by all entrypoints.

The synchronous SDK, asynchronous client, local/remote backends, REST service and
MCP server all derive retrieval/lifecycle behavior from these settings and the
same durable mutation/lifecycle repository contracts, so configuration flags
such as TOP_K_QDRANT, RRF_K, graph retrieval and truth maintenance cannot drift
between interfaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Protocol, runtime_checkable

from hippocampai.consistency.lifecycle_store import LifecycleStateStore
from hippocampai.consistency.store import MutationStore


@dataclass(frozen=True)
class RetrievalSettings:
    """Canonical retrieval policy derived from Config or explicit values."""

    top_k_qdrant: int = 80
    top_k_final: int = 20
    rrf_k: int = 60
    max_per_session: int = 0
    max_per_type: int = 0
    rerank_max_candidates: int = 100
    balanced_rerank_max_candidates: int = 20
    bm25_max_tenants: int = 32
    bm25_rebuild_page_size: int = 1000
    search_workers: int = 2
    profile: str = "balanced"
    bm25_backend: str = "auto"
    bm25_max_bytes: int = 64 * 1024 * 1024
    bm25_max_documents: int = 200000
    rerank_gating: bool = True
    rerank_exact_bypass: bool = True
    rerank_deadline_ms: float = 150.0
    rerank_queue_timeout_ms: float = 50.0
    rerank_max_pair_tokens: int = 64
    rerank_pre_confidence_threshold: float | None = None
    query_max_chars: int = 4096
    query_max_tokens: int = 512
    multi_hop_max_subqueries: int = 3
    multi_hop_entity_hop: bool = True
    multi_hop_temporal_expansion: bool = False
    session_neighbor_candidates: bool = False
    evidence_diversity_threshold: float = 0.98
    candidate_prune_limit: int = 0
    adaptive_rerank_escalation: bool = True
    rerank_escalation_candidates: int = 12
    rerank_escalation_max_candidates: int = 32
    facts_collection_weight: float = 1.0
    prefs_collection_weight: float = 1.0
    span_sync_mode: str = "background"
    span_sync_queue_size: int = 64
    span_sync_max_batches: int = 2
    span_sync_step_budget_ms: int = 500
    span_sync_wait_timeout_ms: int = 0
    span_query_max_parents: int = 24
    span_query_max_spans_per_parent: int = 4
    span_query_min_score: float = 0.0
    span_rebuild_page_size: int = 64
    span_embed_batch_spans: int = 64
    span_embed_batch_chars: int = 8192
    weights: dict[str, float] | None = None
    half_lives: dict[str, int] | None = None

    def retriever_kwargs(self) -> dict[str, Any]:
        return {
            "top_k_qdrant": self.top_k_qdrant,
            "top_k_final": self.top_k_final,
            "rrf_k": self.rrf_k,
            "max_per_session": self.max_per_session,
            "max_per_type": self.max_per_type,
            "rerank_max_candidates": self.rerank_max_candidates,
            "balanced_rerank_max_candidates": self.balanced_rerank_max_candidates,
            "bm25_max_tenants": self.bm25_max_tenants,
            "bm25_rebuild_page_size": self.bm25_rebuild_page_size,
            "search_workers": self.search_workers,
            "profile": self.profile,
            "bm25_backend": self.bm25_backend,
            "bm25_max_bytes": self.bm25_max_bytes,
            "bm25_max_documents": self.bm25_max_documents,
            "rerank_gating": self.rerank_gating,
            "rerank_exact_bypass": self.rerank_exact_bypass,
            "rerank_deadline_ms": self.rerank_deadline_ms,
            "rerank_queue_timeout_ms": self.rerank_queue_timeout_ms,
            "rerank_max_pair_tokens": self.rerank_max_pair_tokens,
            "rerank_pre_confidence_threshold": self.rerank_pre_confidence_threshold,
            "query_max_chars": self.query_max_chars,
            "query_max_tokens": self.query_max_tokens,
            "multi_hop_max_subqueries": self.multi_hop_max_subqueries,
            "multi_hop_entity_hop": self.multi_hop_entity_hop,
            "multi_hop_temporal_expansion": self.multi_hop_temporal_expansion,
            "session_neighbor_candidates": self.session_neighbor_candidates,
            "evidence_diversity_threshold": self.evidence_diversity_threshold,
            "candidate_prune_limit": self.candidate_prune_limit,
            "adaptive_rerank_escalation": self.adaptive_rerank_escalation,
            "rerank_escalation_candidates": self.rerank_escalation_candidates,
            "rerank_escalation_max_candidates": self.rerank_escalation_max_candidates,
            "facts_collection_weight": self.facts_collection_weight,
            "prefs_collection_weight": self.prefs_collection_weight,
            "span_sync_mode": self.span_sync_mode,
            "span_sync_queue_size": self.span_sync_queue_size,
            "span_sync_max_batches": self.span_sync_max_batches,
            "span_sync_step_budget_ms": self.span_sync_step_budget_ms,
            "span_sync_wait_timeout_ms": self.span_sync_wait_timeout_ms,
            "span_query_max_parents": self.span_query_max_parents,
            "span_query_max_spans_per_parent": self.span_query_max_spans_per_parent,
            "span_query_min_score": self.span_query_min_score,
            "weights": self.weights,
            "half_lives": self.half_lives,
        }

    @classmethod
    def from_config(cls, config: Any) -> "RetrievalSettings":
        weights = config.get_weights() if hasattr(config, "get_weights") else None
        half_lives = config.get_half_lives() if hasattr(config, "get_half_lives") else None
        return cls(
            top_k_qdrant=int(getattr(config, "top_k_qdrant", 80)),
            top_k_final=int(getattr(config, "top_k_final", 20)),
            rrf_k=int(getattr(config, "rrf_k", 60)),
            max_per_session=int(getattr(config, "retrieval_max_per_session", 0)),
            max_per_type=int(getattr(config, "retrieval_max_per_type", 0)),
            rerank_max_candidates=int(getattr(config, "rerank_max_candidates", 100)),
            balanced_rerank_max_candidates=int(
                getattr(config, "rerank_balanced_max_candidates", 20)
            ),
            bm25_max_tenants=int(getattr(config, "bm25_max_tenants", 32)),
            bm25_rebuild_page_size=int(getattr(config, "bm25_rebuild_page_size", 1000)),
            search_workers=int(getattr(config, "retrieval_search_workers", 2)),
            profile=str(getattr(config, "retrieval_profile", "balanced")),
            bm25_backend=str(getattr(config, "bm25_backend", "auto")),
            bm25_max_bytes=int(getattr(config, "bm25_max_bytes", 64 * 1024 * 1024)),
            bm25_max_documents=int(getattr(config, "bm25_max_documents", 200000)),
            rerank_gating=bool(getattr(config, "rerank_gating", True)),
            rerank_exact_bypass=bool(getattr(config, "rerank_exact_bypass", True)),
            rerank_deadline_ms=float(getattr(config, "rerank_deadline_ms", 150.0)),
            rerank_queue_timeout_ms=float(getattr(config, "rerank_queue_timeout_ms", 50.0)),
            rerank_max_pair_tokens=int(getattr(config, "rerank_max_pair_tokens", 64)),
            rerank_pre_confidence_threshold=getattr(
                config, "rerank_pre_confidence_threshold", None
            ),
            query_max_chars=int(getattr(config, "query_max_chars", 4096)),
            query_max_tokens=int(getattr(config, "query_max_tokens", 512)),
            multi_hop_max_subqueries=int(getattr(config, "multi_hop_max_subqueries", 3)),
            multi_hop_entity_hop=bool(getattr(config, "multi_hop_entity_hop", True)),
            multi_hop_temporal_expansion=bool(
                getattr(config, "multi_hop_temporal_expansion", False)
            ),
            session_neighbor_candidates=bool(
                getattr(config, "retrieval_session_neighbor_candidates", False)
            ),
            evidence_diversity_threshold=float(
                getattr(config, "evidence_diversity_threshold", 0.98)
            ),
            candidate_prune_limit=int(
                getattr(config, "retrieval_candidate_prune_limit", 0)
            ),
            adaptive_rerank_escalation=bool(
                getattr(config, "adaptive_rerank_escalation", True)
            ),
            rerank_escalation_candidates=int(
                getattr(config, "rerank_escalation_candidates", 12)
            ),
            rerank_escalation_max_candidates=int(
                getattr(config, "rerank_escalation_max_candidates", 32)
            ),
            facts_collection_weight=float(
                getattr(config, "retrieval_facts_weight", 1.0)
            ),
            prefs_collection_weight=float(
                getattr(config, "retrieval_prefs_weight", 1.0)
            ),
            span_sync_mode=str(getattr(config, "span_index_sync_mode", "background")),
            span_sync_queue_size=int(
                getattr(config, "span_index_sync_queue_size", 64)
            ),
            span_sync_max_batches=int(
                getattr(config, "span_index_sync_max_batches", 2)
            ),
            span_sync_step_budget_ms=int(
                getattr(config, "span_index_sync_step_budget_ms", 500)
            ),
            span_sync_wait_timeout_ms=int(
                getattr(config, "span_index_sync_wait_timeout_ms", 0)
            ),
            span_query_max_parents=int(
                getattr(config, "span_index_query_max_parents", 24)
            ),
            span_query_max_spans_per_parent=int(
                getattr(config, "span_index_query_max_spans_per_parent", 4)
            ),
            span_query_min_score=float(
                getattr(config, "span_index_query_min_score", 0.0)
            ),
            weights=weights,
            half_lives=half_lives,
        )


@dataclass(frozen=True)
class SpanIndexSettings:
    """Canonical child-span vector index configuration for every entrypoint."""

    enabled: bool = False
    backend: str = "qdrant"
    db_path: str | None = None
    state_db_path: str | None = None
    collection: str | None = None
    model_id: str | None = None
    min_span_chars: int = 1
    sync_mode: str = "background"
    sync_queue_size: int = 64
    sync_max_batches: int = 2
    sync_step_budget_ms: int = 500
    sync_wait_timeout_ms: int = 0
    rebuild_page_size: int = 64
    embed_batch_spans: int = 64
    embed_batch_chars: int = 8192
    query_max_parents: int = 24
    query_max_spans_per_parent: int = 4
    query_min_score: float = 0.0
    coordination_backend: str = "auto"

    @classmethod
    def from_config(cls, config: Any) -> "SpanIndexSettings":
        return cls(
            enabled=bool(getattr(config, "enable_span_vectors", False)),
            backend=str(getattr(config, "span_vector_backend", "qdrant") or "qdrant"),
            db_path=getattr(config, "span_vector_db_path", None),
            state_db_path=getattr(config, "span_vector_state_db_path", None),
            collection=getattr(config, "span_vector_collection", None),
            model_id=getattr(config, "span_vector_model_id", None),
            min_span_chars=int(getattr(config, "span_vector_min_span_chars", 1) or 1),
            sync_mode=str(getattr(config, "span_index_sync_mode", "background")),
            sync_queue_size=int(getattr(config, "span_index_sync_queue_size", 64)),
            sync_max_batches=int(getattr(config, "span_index_sync_max_batches", 2)),
            sync_step_budget_ms=int(
                getattr(config, "span_index_sync_step_budget_ms", 500)
            ),
            sync_wait_timeout_ms=int(
                getattr(config, "span_index_sync_wait_timeout_ms", 0)
            ),
            rebuild_page_size=int(getattr(config, "span_index_rebuild_page_size", 64)),
            embed_batch_spans=int(getattr(config, "span_index_embed_batch_spans", 64)),
            embed_batch_chars=int(getattr(config, "span_index_embed_batch_chars", 8192)),
            query_max_parents=int(getattr(config, "span_index_query_max_parents", 24)),
            query_max_spans_per_parent=int(
                getattr(config, "span_index_query_max_spans_per_parent", 4)
            ),
            query_min_score=float(getattr(config, "span_index_query_min_score", 0.0)),
            coordination_backend=str(
                getattr(config, "span_index_coordination_backend", "auto")
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "backend": self.backend,
            "db_path": self.db_path,
            "state_db_path": self.state_db_path,
            "collection": self.collection,
            "model_id": self.model_id,
            "min_span_chars": self.min_span_chars,
            "sync_mode": self.sync_mode,
            "sync_queue_size": self.sync_queue_size,
            "sync_max_batches": self.sync_max_batches,
            "sync_step_budget_ms": self.sync_step_budget_ms,
            "sync_wait_timeout_ms": self.sync_wait_timeout_ms,
            "rebuild_page_size": self.rebuild_page_size,
            "embed_batch_spans": self.embed_batch_spans,
            "embed_batch_chars": self.embed_batch_chars,
            "query_max_parents": self.query_max_parents,
            "query_max_spans_per_parent": self.query_max_spans_per_parent,
            "query_min_score": self.query_min_score,
            "coordination_backend": self.coordination_backend,
        }


def resolve_lexical_db_path(config: Any) -> Optional[str]:
    """Resolve the persistent lexical SQLite path for the configured namespace.

    Uses ``LEXICAL_DB_PATH`` when set; otherwise derives a deterministic path
    beside the metadata SQLite DB scoped to the facts/prefs collection names so
    test/benchmark namespaces and production collections do not share state.
    """
    explicit = getattr(config, "lexical_db_path", None)
    if explicit:
        return str(explicit)
    sqlite_path = str(getattr(config, "sqlite_path", "") or "")
    if not sqlite_path or sqlite_path == ":memory:":
        return None
    import hashlib
    from pathlib import Path

    facts = str(getattr(config, "collection_facts", "hippocampai_facts"))
    prefs = str(getattr(config, "collection_prefs", "hippocampai_prefs"))
    digest = hashlib.sha256(f"{facts}|{prefs}".encode()).hexdigest()[:12]
    base = Path(sqlite_path).expanduser()
    return str(base.parent / f"hippocampai_lexical_{digest}.db")


@dataclass(frozen=True)
class EngineSettings:
    """Canonical lifecycle + retrieval + mutation configuration for an engine."""

    retrieval: RetrievalSettings
    enable_truth_maintenance: bool = False
    enable_graph_retrieval: bool = True
    graph_retrieval_max_depth: int = 2
    enable_mutation_coordination: bool = True
    enable_reranking: bool = True
    rerank_batch_size: int = 32
    rerank_concurrency: int = 1
    rerank_device: str | None = None
    rerank_preload: bool = False
    rerank_backend: str = "torch"
    rerank_int8: bool = False
    max_concurrent_ingestions: int = 64
    max_memory_text_chars: int = 1_000_000
    query_cache_ttl: int = 60
    lexical_db_path: str | None = None
    lexical_cache_kib: int = 32768
    deployment_profile: str = "auto"
    span_index: SpanIndexSettings = SpanIndexSettings()

    @classmethod
    def from_config(cls, config: Any) -> "EngineSettings":
        return cls(
            retrieval=RetrievalSettings.from_config(config),
            enable_truth_maintenance=bool(getattr(config, "enable_truth_maintenance", False)),
            enable_graph_retrieval=bool(getattr(config, "enable_graph_retrieval", True)),
            graph_retrieval_max_depth=int(getattr(config, "graph_retrieval_max_depth", 2)),
            enable_mutation_coordination=bool(
                getattr(config, "enable_mutation_coordination", True)
            ),
            enable_reranking=bool(getattr(config, "enable_reranking", True)),
            rerank_batch_size=int(getattr(config, "rerank_batch_size", 32)),
            rerank_concurrency=int(getattr(config, "rerank_concurrency", 1)),
            rerank_device=getattr(config, "rerank_device", None),
            rerank_preload=bool(getattr(config, "rerank_preload", False)),
            rerank_backend=str(getattr(config, "rerank_backend", "torch")),
            rerank_int8=bool(getattr(config, "rerank_int8", False)),
            max_concurrent_ingestions=int(getattr(config, "max_concurrent_ingestions", 64)),
            max_memory_text_chars=int(getattr(config, "max_memory_text_chars", 1_000_000)),
            query_cache_ttl=int(getattr(config, "redis_cache_ttl", 60)),
            lexical_db_path=resolve_lexical_db_path(config),
            lexical_cache_kib=int(getattr(config, "lexical_cache_kib", 32768)),
            deployment_profile=str(getattr(config, "deployment_profile", "auto")),
            span_index=SpanIndexSettings.from_config(config),
        )

    def retrieval_kwargs(self) -> dict[str, Any]:
        return self.retrieval.retriever_kwargs()

    def service_kwargs(self) -> dict[str, Any]:
        """Keyword arguments shared by REST service construction and SDK parity."""
        retrieval = self.retrieval
        return {
            "weights": retrieval.weights,
            "half_lives": retrieval.half_lives,
            "top_k_qdrant": retrieval.top_k_qdrant,
            "top_k_final": retrieval.top_k_final,
            "rrf_k": retrieval.rrf_k,
            "retrieval_max_per_session": retrieval.max_per_session,
            "retrieval_max_per_type": retrieval.max_per_type,
            "rerank_max_candidates": retrieval.rerank_max_candidates,
            "rerank_balanced_max_candidates": retrieval.balanced_rerank_max_candidates,
            "bm25_max_tenants": retrieval.bm25_max_tenants,
            "bm25_rebuild_page_size": retrieval.bm25_rebuild_page_size,
            "retrieval_search_workers": retrieval.search_workers,
            "bm25_backend": retrieval.bm25_backend,
            "bm25_max_bytes": retrieval.bm25_max_bytes,
            "bm25_max_documents": retrieval.bm25_max_documents,
            "rerank_gating": retrieval.rerank_gating,
            "rerank_exact_bypass": retrieval.rerank_exact_bypass,
            "rerank_deadline_ms": retrieval.rerank_deadline_ms,
            "rerank_queue_timeout_ms": retrieval.rerank_queue_timeout_ms,
            "rerank_max_pair_tokens": retrieval.rerank_max_pair_tokens,
            "rerank_pre_confidence_threshold": retrieval.rerank_pre_confidence_threshold,
            "query_max_chars": retrieval.query_max_chars,
            "span_sync_mode": retrieval.span_sync_mode,
            "span_sync_queue_size": retrieval.span_sync_queue_size,
            "span_sync_max_batches": retrieval.span_sync_max_batches,
            "span_sync_step_budget_ms": retrieval.span_sync_step_budget_ms,
            "span_sync_wait_timeout_ms": retrieval.span_sync_wait_timeout_ms,
            "span_query_max_parents": retrieval.span_query_max_parents,
            "span_query_max_spans_per_parent": retrieval.span_query_max_spans_per_parent,
            "span_query_min_score": retrieval.span_query_min_score,
            "query_max_tokens": retrieval.query_max_tokens,
            "multi_hop_max_subqueries": retrieval.multi_hop_max_subqueries,
            "multi_hop_entity_hop": retrieval.multi_hop_entity_hop,
            "evidence_diversity_threshold": retrieval.evidence_diversity_threshold,
            "candidate_prune_limit": retrieval.candidate_prune_limit,
            "adaptive_rerank_escalation": retrieval.adaptive_rerank_escalation,
            "rerank_escalation_candidates": retrieval.rerank_escalation_candidates,
            "rerank_escalation_max_candidates": retrieval.rerank_escalation_max_candidates,
            "facts_collection_weight": retrieval.facts_collection_weight,
            "prefs_collection_weight": retrieval.prefs_collection_weight,
            "profile": retrieval.profile,
            "enable_reranking": self.enable_reranking,
            "max_concurrent_ingestions": self.max_concurrent_ingestions,
            "max_memory_text_chars": self.max_memory_text_chars,
            "lexical_db_path": self.lexical_db_path,
            "lexical_cache_kib": self.lexical_cache_kib,
            "enable_truth_maintenance": self.enable_truth_maintenance,
            "enable_graph_retrieval": self.enable_graph_retrieval,
            "graph_retrieval_max_depth": self.graph_retrieval_max_depth,
            "query_cache_ttl": self.query_cache_ttl,
        }


@runtime_checkable
class MutationRepository(Protocol):
    """Durable mutation/outbox/tombstone repository contract (SQLite or PostgreSQL)."""

    def begin_operation(self, **kwargs: Any) -> Any: ...
    def claim_operation(
        self, operation_id: str, owner: str, lease_seconds: float = 60.0
    ) -> Any: ...
    def complete_operation(self, operation_id: str, result: Any = None, **kwargs: Any) -> Any: ...
    def fail_operation(self, operation_id: str, error: str, **kwargs: Any) -> Any: ...
    def is_tombstoned(self, memory_id: str) -> bool: ...
    def scrub_memory(self, memory_id: str, user_id: Optional[str] = None, **kwargs: Any) -> Any: ...
    def stats(self) -> dict[str, Any]: ...


@runtime_checkable
class LifecycleRepository(Protocol):
    """Durable feedback/TMS/retention/deletion-state JSON repository contract."""

    def put(
        self,
        namespace: str,
        key: str,
        payload: dict[str, Any],
        *,
        user_id: Optional[str] = None,
    ) -> None: ...
    def get(self, namespace: str, key: str) -> Optional[dict[str, Any]]: ...
    def update(
        self,
        namespace: str,
        key: str,
        mutator: Any,
        *,
        user_id: Optional[str] = None,
    ) -> dict[str, Any]: ...
    def list(
        self, namespace: str, *, user_id: Optional[str] = None
    ) -> dict[str, dict[str, Any]]: ...
    def delete(self, namespace: str, key: str) -> bool: ...


def create_engine_repositories(config: Any) -> tuple[MutationStore, LifecycleStateStore]:
    """Construct the canonical durable repositories for a configuration."""
    from hippocampai.consistency import create_lifecycle_state_store, create_mutation_store

    return create_mutation_store(config), create_lifecycle_state_store(config)


__all__ = [
    "EngineSettings",
    "LifecycleRepository",
    "MutationRepository",
    "RetrievalSettings",
    "SpanIndexSettings",
    "create_engine_repositories",
]
