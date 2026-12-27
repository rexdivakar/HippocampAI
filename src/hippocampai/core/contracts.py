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

    top_k_qdrant: int = 200
    top_k_final: int = 20
    rrf_k: int = 60
    max_per_session: int = 0
    max_per_type: int = 0
    rerank_max_candidates: int = 100
    bm25_max_tenants: int = 32
    bm25_rebuild_page_size: int = 1000
    search_workers: int = 2
    profile: str = "balanced"
    bm25_backend: str = "rank-bm25"
    bm25_max_bytes: int = 64 * 1024 * 1024
    bm25_max_documents: int = 200000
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
            "bm25_max_tenants": self.bm25_max_tenants,
            "bm25_rebuild_page_size": self.bm25_rebuild_page_size,
            "search_workers": self.search_workers,
            "profile": self.profile,
            "bm25_backend": self.bm25_backend,
            "bm25_max_bytes": self.bm25_max_bytes,
            "bm25_max_documents": self.bm25_max_documents,
            "weights": self.weights,
            "half_lives": self.half_lives,
        }

    @classmethod
    def from_config(cls, config: Any) -> "RetrievalSettings":
        weights = config.get_weights() if hasattr(config, "get_weights") else None
        half_lives = config.get_half_lives() if hasattr(config, "get_half_lives") else None
        return cls(
            top_k_qdrant=int(getattr(config, "top_k_qdrant", 200)),
            top_k_final=int(getattr(config, "top_k_final", 20)),
            rrf_k=int(getattr(config, "rrf_k", 60)),
            max_per_session=int(getattr(config, "retrieval_max_per_session", 0)),
            max_per_type=int(getattr(config, "retrieval_max_per_type", 0)),
            rerank_max_candidates=int(getattr(config, "rerank_max_candidates", 100)),
            bm25_max_tenants=int(getattr(config, "bm25_max_tenants", 32)),
            bm25_rebuild_page_size=int(getattr(config, "bm25_rebuild_page_size", 1000)),
            search_workers=int(getattr(config, "retrieval_search_workers", 2)),
            profile=str(getattr(config, "retrieval_profile", "balanced")),
            bm25_backend=str(getattr(config, "bm25_backend", "rank-bm25")),
            bm25_max_bytes=int(getattr(config, "bm25_max_bytes", 64 * 1024 * 1024)),
            bm25_max_documents=int(getattr(config, "bm25_max_documents", 200000)),
            weights=weights,
            half_lives=half_lives,
        )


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
    max_concurrent_ingestions: int = 64
    query_cache_ttl: int = 60
    deployment_profile: str = "auto"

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
            max_concurrent_ingestions=int(getattr(config, "max_concurrent_ingestions", 64)),
            query_cache_ttl=int(getattr(config, "redis_cache_ttl", 60)),
            deployment_profile=str(getattr(config, "deployment_profile", "auto")),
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
            "bm25_max_tenants": retrieval.bm25_max_tenants,
            "bm25_rebuild_page_size": retrieval.bm25_rebuild_page_size,
            "retrieval_search_workers": retrieval.search_workers,
            "bm25_backend": retrieval.bm25_backend,
            "bm25_max_bytes": retrieval.bm25_max_bytes,
            "bm25_max_documents": retrieval.bm25_max_documents,
            "profile": retrieval.profile,
            "enable_reranking": self.enable_reranking,
            "max_concurrent_ingestions": self.max_concurrent_ingestions,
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
    "create_engine_repositories",
]
