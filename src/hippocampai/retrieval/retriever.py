"""Hybrid retriever with two-stage ranking."""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import RLock
from typing import TYPE_CHECKING, Any, Callable, Optional, cast

import numpy as np

from hippocampai.embed.embedder import Embedder
from hippocampai.models.memory import Memory, RetrievalResult, is_active_payload
from hippocampai.models.search import SearchMode
from hippocampai.retrieval.bm25 import BM25Retriever
from hippocampai.retrieval.fts5 import SQLiteFTS5Retriever, fts5_available
from hippocampai.retrieval.identifiers import (
    augment_ranking_with_identifiers,
    exact_identifier_score,
    extract_identifiers,
)
from hippocampai.retrieval.rerank import Reranker
from hippocampai.retrieval.router import QueryRouter
from hippocampai.retrieval.rrf import reciprocal_rank_fusion
from hippocampai.utils.scoring import fuse_scores, recency_score
from hippocampai.utils.time import parse_iso_datetime
from hippocampai.vector.qdrant_store import QdrantStore

if TYPE_CHECKING:
    from hippocampai.feedback.feedback_manager import FeedbackManager
    from hippocampai.retrieval.graph_retriever import GraphRetriever

logger = logging.getLogger(__name__)

try:
    from hippocampai.monitoring.prometheus_metrics import retrieval_stage_duration_seconds
except Exception:  # pragma: no cover - optional Prometheus dependency
    retrieval_stage_duration_seconds = None


def _observe_retrieval_stage(stage: str, started_at: float) -> None:
    metric = retrieval_stage_duration_seconds
    if metric is None:
        return
    try:
        metric.labels(stage=stage).observe(max(0.0, time.perf_counter() - started_at))
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not record retrieval stage metric %s: %s", stage, exc)


class QueryIntentDetector:
    """Detect query intent and return per-query scoring weight multipliers.

    Supports three intent signals:
    - Temporal: query asks about recent/latest state → boost recency weight
    - Preference: query asks about likes/preferences → boost importance weight
    - Factual: default; no adjustment

    Multipliers are applied on top of the base weights inside retrieve().
    The final weights are still normalised by fuse_scores, so the absolute
    values do not need to sum to 1.
    """

    TEMPORAL_TOKENS = frozenset(
        {
            "recently",
            "recent",
            "latest",
            "today",
            "yesterday",
            "now",
            "current",
            "currently",
            "last",
            "just",
            "new",
            "newest",
            "updated",
        }
    )
    PREFERENCE_TOKENS = frozenset(
        {
            "prefer",
            "preference",
            "like",
            "likes",
            "love",
            "loves",
            "favorite",
            "favourite",
            "enjoy",
            "enjoys",
            "want",
            "wanted",
        }
    )

    def detect(self, query: str) -> dict[str, float]:
        """Return weight multipliers keyed by scoring component.

        Returns an empty dict when no intent is detected (no adjustment).
        """
        tokens = set(query.lower().split())
        adjustments: dict[str, float] = {}

        if tokens & self.TEMPORAL_TOKENS:
            adjustments["recency"] = 2.0  # double the recency contribution

        if tokens & self.PREFERENCE_TOKENS:
            adjustments["importance"] = 1.5  # boost importance for pref queries

        return adjustments


RETRIEVAL_PROFILES = ("fast", "balanced", "deep")


@dataclass
class _TenantBM25:
    """In-memory lexical state isolated to one tenant."""

    corpus_facts: list[tuple[str, str]]
    corpus_prefs: list[tuple[str, str]]
    bm25_facts: Optional[Any]
    bm25_prefs: Optional[Any]
    version: float = 0.0
    bytes_estimate: int = 0
    doc_count: int = 0

    def recompute_size(self) -> None:
        self.doc_count = len(self.corpus_facts) + len(self.corpus_prefs)
        self.bytes_estimate = sum(
            len(doc_id) + len(text.encode("utf-8")) + 64
            for doc_id, text in (*self.corpus_facts, *self.corpus_prefs)
        )


class HybridRetriever:
    """Hybrid retriever: BM25 + Embeddings → RRF → Qdrant topK → CrossEncoder → Final."""

    def __init__(
        self,
        qdrant_store: QdrantStore,
        embedder: Embedder,
        reranker: Reranker,
        top_k_qdrant: int = 200,
        top_k_final: int = 20,
        rrf_k: int = 60,
        weights: Optional[dict[str, float]] = None,
        half_lives: Optional[dict[str, int]] = None,
        graph_retriever: Optional[GraphRetriever] = None,
        feedback_manager: Optional[FeedbackManager] = None,
        max_per_session: int = 0,
        max_per_type: int = 0,
        rerank_max_candidates: int = 100,
        bm25_max_tenants: int = 32,
        bm25_rebuild_page_size: int = 1000,
        search_workers: int = 1,
        bm25_backend: str = "rank-bm25",
        bm25_max_bytes: int = 64 * 1024 * 1024,
        bm25_max_documents: int = 200000,
        profile: str = "balanced",
    ):
        self.qdrant = qdrant_store
        self.embedder = embedder
        self.reranker = reranker
        self.router = QueryRouter()
        self.top_k_qdrant = top_k_qdrant
        self.top_k_final = top_k_final
        self.rrf_k = rrf_k
        self.graph_retriever = graph_retriever
        self.feedback_manager = feedback_manager
        self.max_per_session = max(0, int(max_per_session))
        self.max_per_type = max(0, int(max_per_type))
        # Bound cross-encoder work per query. 0 disables the cap (legacy).
        self.rerank_max_candidates = max(0, int(rerank_max_candidates))
        self.bm25_max_tenants = max(1, int(bm25_max_tenants))
        self.bm25_rebuild_page_size = max(1, int(bm25_rebuild_page_size))
        self.bm25_backend = str(bm25_backend or "rank-bm25").strip().lower()
        self.bm25_max_bytes = max(1, int(bm25_max_bytes))
        self.bm25_max_documents = max(1, int(bm25_max_documents))
        self.profile = profile if profile in RETRIEVAL_PROFILES else "balanced"
        # Optional bounded concurrency across independent collection searches.
        self.search_workers = max(1, int(search_workers))
        self._executor: Optional[ThreadPoolExecutor] = None
        self._executor_lock = RLock()
        self._intent_detector = QueryIntentDetector()

        self.weights = weights or {
            "sim": 0.55,
            "rerank": 0.20,
            "recency": 0.15,
            "importance": 0.10,
            "feedback": 0.10,
        }

        self.half_lives = half_lives or {
            "preference": 90,
            "goal": 90,
            "habit": 90,
            "fact": 30,
            "event": 14,
            "context": 30,
        }

        # BM25 indices are cached per tenant so switching users does not force a
        # Qdrant scroll/rebuild. The legacy singular attributes below always
        # mirror the currently active tenant for backward compatibility.
        self.bm25_facts: Optional[BM25Retriever] = None
        self.bm25_prefs: Optional[BM25Retriever] = None
        self.corpus_facts: list[tuple[str, str]] = []  # [(id, text), ...]
        self.corpus_prefs: list[tuple[str, str]] = []
        self._bm25_dirty: bool = False  # True when corpus was appended but BM25 not rebuilt
        # Last write version applied to each tenant index. Used to detect
        # cross-worker staleness via Redis write-version counters.
        self._bm25_last_rebuild: dict[str, float] = {}
        self._bm25_owner: Optional[str] = None
        self._bm25_cache: "OrderedDict[str, _TenantBM25]" = OrderedDict()
        self._bm25_cache_bytes = 0
        self._bm25_cache_docs = 0
        self._bm25_lock = RLock()

    def _activate(self, user_id: str, state: _TenantBM25) -> None:
        """Expose a cached tenant state through the legacy active attributes."""
        self._bm25_owner = user_id
        self.corpus_facts = state.corpus_facts
        self.corpus_prefs = state.corpus_prefs
        self.bm25_facts = state.bm25_facts
        self.bm25_prefs = state.bm25_prefs
        self._bm25_last_rebuild[user_id] = state.version
        self._bm25_dirty = False

    def _remove_cached_tenant(self, user_id: str) -> None:
        victim = self._bm25_cache.pop(user_id, None)
        if victim is None:
            return
        self._bm25_cache_bytes = max(0, self._bm25_cache_bytes - victim.bytes_estimate)
        self._bm25_cache_docs = max(0, self._bm25_cache_docs - victim.doc_count)

    def _refresh_cached_size(self, state: _TenantBM25) -> None:
        old_bytes, old_docs = state.bytes_estimate, state.doc_count
        state.recompute_size()
        self._bm25_cache_bytes = max(0, self._bm25_cache_bytes - old_bytes + state.bytes_estimate)
        self._bm25_cache_docs = max(0, self._bm25_cache_docs - old_docs + state.doc_count)

    def _store_tenant(self, user_id: str, state: _TenantBM25) -> None:
        cache = self._bm25_cache
        if user_id in cache:
            self._remove_cached_tenant(user_id)
        state.recompute_size()
        cache[user_id] = state
        cache.move_to_end(user_id)
        self._bm25_cache_bytes += state.bytes_estimate
        self._bm25_cache_docs += state.doc_count
        # Always keep the active tenant; evict LRU tenants beyond tenant/byte/doc budgets.
        while len(cache) > 1 and (
            len(cache) > self.bm25_max_tenants
            or self._bm25_cache_bytes > self.bm25_max_bytes
            or self._bm25_cache_docs > self.bm25_max_documents
        ):
            victim = next((key for key in cache if key != user_id), None)
            if victim is None:
                break
            self._remove_cached_tenant(victim)
        self._activate(user_id, state)

    def _active_state(self) -> Optional[_TenantBM25]:
        if self._bm25_owner is None:
            return None
        return self._bm25_cache.get(self._bm25_owner)

    def _scroll_for_rebuild(self, collection_name: str, user_id: str) -> list[dict]:
        scroll_all = getattr(type(self.qdrant), "scroll_all", None)
        if callable(scroll_all):
            return self.qdrant.scroll_all(
                collection_name=collection_name,
                filters={"user_id": user_id},
                page_size=self.bm25_rebuild_page_size,
            )
        # Compatibility with lightweight test stores implementing one-shot scroll.
        return self.qdrant.scroll(
            collection_name=collection_name,
            filters={"user_id": user_id},
            limit=10000,
        )

    def _build_lexical_index(self, corpus: list[tuple[str, str]]) -> Optional[Any]:
        if not corpus:
            return None
        backend = self.bm25_backend
        if backend in {"fts5", "auto"} and fts5_available():
            return SQLiteFTS5Retriever(corpus, max_documents=self.bm25_max_documents)
        return BM25Retriever([text for _, text in corpus])

    @staticmethod
    def _supports_incremental(index: Any) -> bool:
        return all(
            callable(getattr(index, method, None))
            for method in ("add_document", "update_document", "remove_document")
        )

    def _get_executor(self) -> ThreadPoolExecutor:
        with self._executor_lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=self.search_workers, thread_name_prefix="retrieval"
                )
            return self._executor

    def rebuild_bm25(self, user_id: str, write_version: Optional[float] = None) -> None:
        """Rebuild and cache BM25 indices for *user_id* from Qdrant."""
        with self._bm25_lock:
            facts_data = self._scroll_for_rebuild(self.qdrant.collection_facts, user_id)
            prefs_data = self._scroll_for_rebuild(self.qdrant.collection_prefs, user_id)

            corpus_facts = [
                (d["id"], d["payload"]["text"])
                for d in facts_data
                if d["payload"].get("user_id") == user_id and is_active_payload(d["payload"])
            ]
            corpus_prefs = [
                (d["id"], d["payload"]["text"])
                for d in prefs_data
                if d["payload"].get("user_id") == user_id and is_active_payload(d["payload"])
            ]
            state = _TenantBM25(
                corpus_facts=corpus_facts,
                corpus_prefs=corpus_prefs,
                bm25_facts=self._build_lexical_index(corpus_facts),
                bm25_prefs=self._build_lexical_index(corpus_prefs),
                version=float(write_version) if write_version is not None else 0.0,
                bytes_estimate=0,
                doc_count=0,
            )
            self._store_tenant(user_id, state)
            logger.info(
                f"Rebuilt BM25: user={user_id} facts={len(corpus_facts)}, prefs={len(corpus_prefs)}"
            )

    def add_to_corpus(
        self, memory_id: str, text: str, collection: str, user_id: Optional[str] = None
    ) -> None:
        """Append a new memory to the BM25 corpus/index for its tenant.

        For owner-scoped calls only an index already built/cached for that owner is
        updated; other owners' writes are picked up from Qdrant on their next
        recall. Legacy unscoped calls target the active legacy attributes.
        """
        with self._bm25_lock:
            if user_id is not None:
                state = self._bm25_cache.get(user_id)
                if state is None:
                    return
            else:
                state = self._active_state()
            if state is not None:
                corpus = (
                    state.corpus_facts
                    if collection == self.qdrant.collection_facts
                    else state.corpus_prefs
                )
                index = (
                    state.bm25_facts
                    if collection == self.qdrant.collection_facts
                    else state.bm25_prefs
                )
                if not any(mid == memory_id for mid, _ in corpus):
                    corpus.append((memory_id, text))
                    if index is not None and self._supports_incremental(index):
                        index.add_document(memory_id, text)
                    else:
                        self._reindex_state(state, collection)
                self._refresh_cached_size(state)
                if state is self._active_state():
                    self._bm25_dirty = False
                return
            # Legacy unscoped path (no cached tenant).
            if collection == self.qdrant.collection_facts:
                if not any(mid == memory_id for mid, _ in self.corpus_facts):
                    self.corpus_facts.append((memory_id, text))
            else:
                if not any(mid == memory_id for mid, _ in self.corpus_prefs):
                    self.corpus_prefs.append((memory_id, text))
            self._reindex_legacy(collection)

    def _write_target(self, user_id: Optional[str]) -> tuple[Optional[_TenantBM25], bool]:
        """Return (cached tenant state, whether legacy personal fields are allowed)."""
        if user_id is not None:
            return self._bm25_cache.get(user_id), False
        return self._active_state(), self._active_state() is None

    def update_in_corpus(
        self,
        memory_id: str,
        text: str,
        collection: str,
        user_id: Optional[str] = None,
    ) -> None:
        """Replace a memory's text in the BM25 corpus after it changed in Qdrant."""
        with self._bm25_lock:
            state, legacy = self._write_target(user_id)
            if state is None and not legacy:
                return
            corpus = (
                (
                    state.corpus_facts
                    if collection == self.qdrant.collection_facts
                    else state.corpus_prefs
                )
                if state is not None
                else self._corpus_for(collection)
            )
            for idx, (mid, _) in enumerate(corpus):
                if mid == memory_id:
                    corpus[idx] = (memory_id, text)
                    if state is not None:
                        index = (
                            state.bm25_facts
                            if collection == self.qdrant.collection_facts
                            else state.bm25_prefs
                        )
                        if index is not None and self._supports_incremental(index):
                            index.update_document(memory_id, text)
                        else:
                            self._reindex_state(state, collection)
                        self._refresh_cached_size(state)
                    else:
                        self._reindex_legacy(collection)
                    return

    def remove_from_corpus(
        self,
        memory_ids: list[str],
        collection: str,
        user_id: Optional[str] = None,
    ) -> None:
        """Drop memories from the BM25 corpus after they were deleted from Qdrant."""
        with self._bm25_lock:
            state, legacy = self._write_target(user_id)
            if state is None and not legacy:
                return
            corpus = (
                (
                    state.corpus_facts
                    if collection == self.qdrant.collection_facts
                    else state.corpus_prefs
                )
                if state is not None
                else self._corpus_for(collection)
            )
            removed = set(memory_ids)
            remaining = [entry for entry in corpus if entry[0] not in removed]
            if len(remaining) != len(corpus):
                if state is not None:
                    index = (
                        state.bm25_facts
                        if collection == self.qdrant.collection_facts
                        else state.bm25_prefs
                    )
                    corpus[:] = remaining
                    if index is not None and self._supports_incremental(index):
                        for memory_id in removed:
                            index.remove_document(memory_id)
                    else:
                        self._reindex_state(state, collection)
                    self._refresh_cached_size(state)
                else:
                    corpus[:] = remaining
                    self._reindex_legacy(collection)

    def _corpus_for(self, collection: str) -> list[tuple[str, str]]:
        if collection == self.qdrant.collection_facts:
            return self.corpus_facts
        return self.corpus_prefs

    def _reindex_state(self, state: _TenantBM25, collection: str) -> None:
        """Rebuild one cached tenant's lexical index for a collection."""
        if collection == self.qdrant.collection_facts:
            state.bm25_facts = self._build_lexical_index(state.corpus_facts)
            if state is self._active_state():
                self.bm25_facts = state.bm25_facts
        else:
            state.bm25_prefs = self._build_lexical_index(state.corpus_prefs)
            if state is self._active_state():
                self.bm25_prefs = state.bm25_prefs
        self._refresh_cached_size(state)
        if state is self._active_state():
            self._bm25_dirty = False

    def _reindex_legacy(self, collection: str) -> None:
        """Rebuild legacy active attributes before the first tenant rebuild."""
        if self._bm25_owner is None and self.bm25_facts is None and self.bm25_prefs is None:
            return
        index = self._build_lexical_index(self._corpus_for(collection))
        if collection == self.qdrant.collection_facts:
            self.bm25_facts = index
        else:
            self.bm25_prefs = index
        self._bm25_dirty = False  # corpus and index are in sync

    def needs_bm25_rebuild(self, user_id: str, last_write_ts: float = 0.0) -> bool:
        """Return True if the cached BM25 index for *user_id* must be rebuilt.

        Triggers when the tenant has no cached index yet, or when the supplied
        write version (typically from ``hippocampai:bm25_write_version:{user_id}``)
        is newer than the version the cached index was built from.
        """
        with self._bm25_lock:
            state = self._bm25_cache.get(user_id)
            if state is None:
                return True
            return last_write_ts > state.version

    def _route_to_collections(self, query: str) -> list[str]:
        """Use routing as an ordering hint, not a hard recall boundary."""
        facts, prefs = self.qdrant.collection_facts, self.qdrant.collection_prefs
        return [prefs, facts] if self.router.route(query) == "prefs" else [facts, prefs]

    def _perform_bm25_search(
        self,
        collection: str,
        query: str,
        user_id: str,
        top_k: Optional[int] = None,
        identifiers: Optional[list[str]] = None,
    ) -> list[tuple[str, float]]:
        """Search the cached lexical index for *user_id* with exact identifier matching."""
        limit = max(1, int(top_k or self.top_k_qdrant))
        with self._bm25_lock:
            state = self._bm25_cache.get(user_id)
            if state is None:
                self.rebuild_bm25(user_id)
                state = self._bm25_cache.get(user_id)
            else:
                self._bm25_cache.move_to_end(user_id)
                self._activate(user_id, state)
            if state is None:
                return []
            if collection == self.qdrant.collection_facts:
                index, corpus = state.bm25_facts, state.corpus_facts
            else:
                index, corpus = state.bm25_prefs, state.corpus_prefs
            if index is None:
                return []
            search_ids = getattr(index, "search_with_ids", None)
            if callable(search_ids):
                ranking = search_ids(query, top_k=limit)
            else:
                ranking = [
                    (corpus[idx][0], score)
                    for idx, score in index.search(query, top_k=limit)
                    if 0 <= idx < len(corpus)
                ]
            if identifiers is None:
                identifiers = extract_identifiers(query)
            if identifiers:
                ranking = augment_ranking_with_identifiers(ranking, corpus, identifiers, limit)
            return ranking[:limit]

    @staticmethod
    def _matches_filters(payload: dict, filters: dict) -> bool:
        """Enforce scope on every hydrated candidate, including lexical-only hits."""
        if not is_active_payload(payload):
            return False
        for field in ("user_id", "session_id", "type"):
            if field in filters and payload.get(field) != filters[field]:
                return False
        if "tags" in filters:
            tags = filters["tags"]
            tags = [tags] if isinstance(tags, str) else tags
            if not set(tags).intersection(payload.get("tags") or []):
                return False
        return True

    def _fuse_rankings(
        self,
        vector_ranking: list[tuple[str, float]],
        bm25_ranking: list[tuple[str, float]],
        search_mode: SearchMode,
        graph_ranking: Optional[list[tuple[str, float]]] = None,
        *,
        depth: Optional[int] = None,
    ) -> list[tuple[str, float]]:
        """Fuse rankings based on search mode with normalized, active-arm RRF."""
        fusion_depth = max(1, int(depth or self.top_k_qdrant))
        if search_mode == SearchMode.GRAPH_HYBRID:
            rankings: list[list[tuple[str, float]]] = []
            if vector_ranking:
                rankings.append(vector_ranking)
            if bm25_ranking:
                rankings.append(bm25_ranking)
            if graph_ranking:
                rankings.append(graph_ranking)
            if rankings:
                return cast(
                    list[tuple[str, float]],
                    reciprocal_rank_fusion(rankings, k=fusion_depth, c=self.rrf_k, normalize=True),
                )
            return []
        if search_mode == SearchMode.HYBRID and vector_ranking and bm25_ranking:
            return cast(
                list[tuple[str, float]],
                reciprocal_rank_fusion(
                    [vector_ranking, bm25_ranking],
                    k=fusion_depth,
                    c=self.rrf_k,
                    normalize=True,
                ),
            )
        if search_mode == SearchMode.VECTOR_ONLY and vector_ranking:
            return vector_ranking
        if search_mode == SearchMode.KEYWORD_ONLY and bm25_ranking:
            return bm25_ranking
        return vector_ranking if vector_ranking else bm25_ranking

    def _feedback_score(self, payload: dict, doc_id: Optional[str]) -> float:
        """Return user-scoped feedback score, or neutral 0.5 when unavailable."""
        if self.feedback_manager is None or doc_id is None:
            return 0.5
        return float(
            self.feedback_manager.get_memory_feedback_score(doc_id, user_id=payload.get("user_id"))
        )

    def _feedback_scores_bulk(self, doc_ids: list[str], user_id: str) -> dict[str, float]:
        """Prefetch feedback scores in one durable read when supported."""
        if self.feedback_manager is None or not doc_ids:
            return {}
        bulk = getattr(self.feedback_manager, "get_memory_feedback_scores", None)
        if not callable(bulk):
            return {}
        try:
            return {str(k): float(v) for k, v in bulk(doc_ids, user_id=user_id).items()}
        except Exception as exc:  # noqa: BLE001
            logger.debug("Bulk feedback score lookup failed: %s", exc)
            return {}

    def _compute_final_score(
        self,
        payload: dict,
        sim_score: float,
        rerank_score: float,
        enable_reranking: bool,
        doc_id: Optional[str] = None,
        graph_score: float = 0.0,
        effective_weights: Optional[dict[str, float]] = None,
        exact_score: float = 0.0,
        feedback_score: Optional[float] = None,
    ) -> tuple[float, float, float, float, float]:
        """Compute calibrated final score and component scores (single feedback-read)."""
        importance_norm = payload.get("importance", 5.0) / 10.0
        created_at = parse_iso_datetime(payload["created_at"])
        mem_type = payload.get("type", "fact")
        half_life = self.half_lives.get(mem_type, 30)
        recency = recency_score(created_at, half_life)

        # Calibrate cosine/vector scores to [0, 1] for cross-arm score fusion.
        calibrated_sim = max(0.0, min(1.0, float(sim_score)))
        rerank_norm = (rerank_score + 10) / 20
        rerank_norm = max(0, min(1, rerank_norm))

        if feedback_score is None:
            feedback_score = self._feedback_score(payload, doc_id)

        weights = effective_weights if effective_weights is not None else self.weights
        if not enable_reranking:
            weights = {**weights, "rerank": 0.0}
        final_score = fuse_scores(
            sim=calibrated_sim,
            rerank=rerank_norm,
            recency=recency,
            importance=importance_norm,
            weights=weights,
            graph=max(0.0, min(1.0, float(graph_score))),
            feedback=feedback_score,
        )
        if exact_score > 0:
            final_score = min(1.0, final_score + 0.15 * min(1.0, exact_score))
        return final_score, rerank_norm, recency, importance_norm, feedback_score

    def _search_collection(
        self,
        collection: str,
        query: str,
        query_vector: Optional[list[float]],
        final_filters: dict,
        search_mode: SearchMode,
        candidate_limit: Optional[int] = None,
        identifiers: Optional[list[str]] = None,
    ) -> list[tuple[str, dict]]:
        """Search a single collection and return candidates."""
        limit = max(1, int(candidate_limit or self.top_k_qdrant))
        vector_results: list[dict] = []
        vector_ranking: list[tuple[str, float]] = []
        if (
            search_mode in [SearchMode.HYBRID, SearchMode.VECTOR_ONLY, SearchMode.GRAPH_HYBRID]
            and query_vector is not None
        ):
            stage_start = time.perf_counter()
            vector_arr = np.array(query_vector) if isinstance(query_vector, list) else query_vector
            vector_results = self.qdrant.search(
                collection_name=collection,
                vector=vector_arr,
                limit=limit,
                filters=final_filters,
            )
            vector_ranking = [(r["id"], r["score"]) for r in vector_results]
            _observe_retrieval_stage("vector_search", stage_start)

        bm25_ranking: list[tuple[str, float]] = []
        if search_mode in [SearchMode.HYBRID, SearchMode.KEYWORD_ONLY, SearchMode.GRAPH_HYBRID]:
            stage_start = time.perf_counter()
            bm25_ranking = self._perform_bm25_search(
                collection,
                query,
                final_filters["user_id"],
                top_k=limit,
                identifiers=identifiers,
            )
            _observe_retrieval_stage("bm25_search", stage_start)

        # Hydrate lexical-only hits in one round trip, not one request per candidate.
        stage_start = time.perf_counter()
        id_to_result = {
            r["id"]: r for r in vector_results if self._matches_filters(r["payload"], final_filters)
        }
        missing = [doc_id for doc_id, _ in bm25_ranking if doc_id not in id_to_result]
        if missing:
            for result in self.qdrant.get_many(collection, missing):
                if self._matches_filters(result["payload"], final_filters):
                    id_to_result[result["id"]] = result
        _observe_retrieval_stage("hydrate", stage_start)

        vector_ranking = [(i, score) for i, score in vector_ranking if i in id_to_result]
        bm25_ranking = [(i, score) for i, score in bm25_ranking if i in id_to_result]
        if not vector_ranking and not bm25_ranking:
            return []

        stage_start = time.perf_counter()
        hybrid = search_mode in (SearchMode.HYBRID, SearchMode.GRAPH_HYBRID)
        if hybrid:
            rankings = [ranking for ranking in (vector_ranking, bm25_ranking) if ranking]
            fused = reciprocal_rank_fusion(rankings, k=limit, c=self.rrf_k, normalize=True)
        else:
            fused = self._fuse_rankings(vector_ranking, bm25_ranking, search_mode, depth=limit)
            if search_mode == SearchMode.KEYWORD_ONLY and bm25_ranking:
                fused = [(i, 1.0 / rank) for rank, (i, _) in enumerate(fused, start=1)]
        _observe_retrieval_stage("fusion", stage_start)

        return [
            (doc_id, {**id_to_result[doc_id], "score": float(score)})
            for doc_id, score in fused[:limit]
            if doc_id in id_to_result
        ]

    def _search_collections(
        self,
        collections: list[str],
        query: str,
        query_vector_tolist: Optional[list[float]],
        final_filters: dict,
        search_mode: SearchMode,
        candidate_limit: Optional[int] = None,
        identifiers: Optional[list[str]] = None,
    ) -> list[list[tuple[str, dict]]]:
        """Search collections with a reused bounded executor while preserving order."""
        if self.search_workers <= 1 or len(collections) <= 1:
            return [
                self._search_collection(
                    collection,
                    query,
                    query_vector_tolist,
                    final_filters,
                    search_mode,
                    candidate_limit=candidate_limit,
                    identifiers=identifiers,
                )
                for collection in collections
            ]
        executor = self._get_executor()
        futures = [
            executor.submit(
                self._search_collection,
                collection,
                query,
                query_vector_tolist,
                final_filters,
                search_mode,
                candidate_limit,
                identifiers,
            )
            for collection in collections
        ]
        return [future.result() for future in futures]

    def _profile_budget(self, k: int, profile: Optional[str] = None) -> tuple[int, int, int]:
        """Return (candidate_limit, initial_rerank_cap, escalation_cap).

        ``0`` for a rerank cap means no cap (legacy configuration). Profiles:
        fast = cheap top-k, balanced = bounded initial rerank with escalation,
        deep = full configured candidate/rerank budgets.
        """
        selected = profile if profile in RETRIEVAL_PROFILES else self.profile
        configured_cap = self.rerank_max_candidates
        if selected == "fast":
            candidate_limit = min(self.top_k_qdrant, max(20, k * 8))
            cap = min(configured_cap, 10) if configured_cap > 0 else 10
            initial = min(cap, max(5, k * 2))
            escalation = min(configured_cap, 20) if configured_cap > 0 else 20
            return max(1, candidate_limit), initial, escalation
        if selected == "deep":
            cap = configured_cap
            initial = cap if cap > 0 else 0
            return max(1, self.top_k_qdrant), initial, cap
        # balanced
        candidate_limit = max(1, self.top_k_qdrant)
        cap = min(configured_cap, 20) if configured_cap > 0 else 0
        initial = min(cap, max(10, k * 2)) if cap > 0 else 0
        return candidate_limit, initial, cap

    @staticmethod
    def _is_multi_session_query(query: str) -> bool:
        text = (query or "").casefold()
        cues = (
            "both ",
            "compare",
            "difference between",
            "across sessions",
            "timeline",
            "before and after",
            "all sessions",
            "which session",
            "how many sessions",
        )
        return any(cue in text for cue in cues)

    @staticmethod
    def _should_escalate_rerank(reranked: list[tuple[str, str, float, float]]) -> bool:
        if len(reranked) < 2:
            return False
        scores = sorted((item[3] for item in reranked), reverse=True)
        top, second = float(scores[0]), float(scores[1])
        confidence = max(0.0, min(1.0, (top + 10.0) / 20.0))
        margin = (top - second) / 20.0
        return confidence < 0.6 or margin < 0.05

    def retrieve(
        self,
        query: str,
        user_id: str,
        session_id: Optional[str] = None,
        k: int = 5,
        filters: Optional[dict] = None,
        search_mode: SearchMode = SearchMode.HYBRID,
        enable_reranking: bool = True,
        enable_score_breakdown: bool = True,
        weight_overrides: Optional[dict[str, float]] = None,
        max_per_session: Optional[int] = None,
        max_per_type: Optional[int] = None,
        *,
        profile: Optional[str] = None,
        visibility_filter: Optional[Callable[[list[tuple[str, dict]]], set[str]]] = None,
    ) -> list[RetrievalResult]:
        """Hybrid retrieval with adaptive profiles, bounded rerank and replenishment."""
        if k <= 0:
            return []
        collections = self._route_to_collections(query)

        base_weights = {**self.weights, **(weight_overrides or {})}
        intent_adjustments = self._intent_detector.detect(query)
        if intent_adjustments:
            effective_weights = {
                key: value * intent_adjustments.get(key, 1.0) for key, value in base_weights.items()
            }
            logger.debug("Intent adjustments for query: %s", intent_adjustments)
        else:
            effective_weights = base_weights

        candidate_limit, initial_rerank, escalation_cap = self._profile_budget(k, profile)
        identifiers = extract_identifiers(query)

        query_vector = None
        if search_mode in [SearchMode.HYBRID, SearchMode.VECTOR_ONLY, SearchMode.GRAPH_HYBRID]:
            stage_start = time.perf_counter()
            query_vector = self.embedder.encode_single(query)
            _observe_retrieval_stage("embedding", stage_start)

        graph_scores: dict[str, float] = {}
        if search_mode == SearchMode.GRAPH_HYBRID and self.graph_retriever is not None:
            stage_start = time.perf_counter()
            graph_results = self.graph_retriever.search(
                query=query,
                user_id=user_id,
                top_k=max(candidate_limit, self.top_k_qdrant),
            )
            graph_scores = dict(graph_results)
            _observe_retrieval_stage("graph_search", stage_start)

        base_filters = {"user_id": user_id}
        if session_id:
            base_filters["session_id"] = session_id
        final_filters = {**filters, **base_filters} if filters else base_filters
        vector_list: Optional[list[float]] = (
            query_vector.tolist() if query_vector is not None else None
        )

        max_replenish_budget = min(max(self.top_k_qdrant * 4, candidate_limit), 2000)
        all_candidates: list[tuple[str, dict]] = []
        replenish_rounds = 0
        while True:
            collection_results = self._search_collections(
                collections,
                query,
                vector_list,
                final_filters,
                search_mode,
                candidate_limit=candidate_limit,
                identifiers=identifiers,
            )
            all_candidates = []
            for candidates in collection_results:
                all_candidates.extend(
                    candidate
                    for candidate in candidates
                    if is_active_payload(candidate[1]["payload"])
                )

            if search_mode == SearchMode.GRAPH_HYBRID and graph_scores:
                stage_start = time.perf_counter()
                existing_ids = {candidate[0] for candidate in all_candidates}
                missing_graph_ids = [mid for mid in graph_scores if mid not in existing_ids]
                for collection in collections:
                    if not missing_graph_ids:
                        break
                    found_ids: set[str] = set()
                    for result in self.qdrant.get_many(collection, missing_graph_ids):
                        doc_id = str(result.get("id", ""))
                        payload = result.get("payload")
                        if (
                            doc_id
                            and payload
                            and self._matches_filters(payload, final_filters)
                            and is_active_payload(payload)
                        ):
                            all_candidates.append((doc_id, {**result, "id": doc_id, "score": 0.0}))
                            found_ids.add(doc_id)
                    missing_graph_ids = [mid for mid in missing_graph_ids if mid not in found_ids]
                _observe_retrieval_stage("graph_hydrate", stage_start)

            if visibility_filter is not None and all_candidates:
                excluded = visibility_filter(
                    [(doc_id, payload) for doc_id, payload in all_candidates]
                )
                if excluded:
                    all_candidates = [
                        candidate for candidate in all_candidates if candidate[0] not in excluded
                    ]
                    for doc_id in excluded:
                        graph_scores.pop(doc_id, None)

            if (
                visibility_filter is None
                or len(all_candidates) >= k
                or candidate_limit >= max_replenish_budget
                or replenish_rounds >= 2
            ):
                break
            candidate_limit = min(max_replenish_budget, candidate_limit * 2)
            replenish_rounds += 1

        if not all_candidates:
            return []

        # Exact duplicate chunks must not consume rerank/result slots; keep the
        # highest-fused representative and record the merged ids for audit.
        rerank_input: list[tuple[str, str, float]] = []
        duplicate_ids_by_doc: dict[str, list[str]] = {}
        seen_text: dict[str, int] = {}
        for cand in all_candidates:
            text = cand[1]["payload"]["text"]
            norm = " ".join(text.split()).casefold()
            existing_index = seen_text.get(norm)
            if existing_index is not None:
                keep_id, _keep_text, keep_score = rerank_input[existing_index]
                duplicate_ids_by_doc.setdefault(keep_id, []).append(cand[0])
                if cand[1]["score"] > keep_score:
                    rerank_input[existing_index] = (cand[0], text, cand[1]["score"])
                    duplicate_ids_by_doc.setdefault(cand[0], []).extend(
                        [keep_id, *duplicate_ids_by_doc.pop(keep_id, [])]
                    )
                    seen_text[norm] = existing_index
                continue
            seen_text[norm] = len(rerank_input)
            rerank_input.append((cand[0], text, cand[1]["score"]))

        if enable_reranking:
            stage_start = time.perf_counter()
            ordered = sorted(
                rerank_input,
                key=lambda item: (
                    exact_identifier_score(identifiers, item[1]),
                    item[2],
                ),
                reverse=True,
            )
            selected_count = initial_rerank if initial_rerank > 0 else len(ordered)
            selected_input = ordered[:selected_count]
            reranked = (
                self.reranker.rerank(query, selected_input, top_k=len(selected_input))
                if selected_input
                else []
            )
            reranked = [tuple(item) for item in reranked]
            if (
                reranked
                and escalation_cap > len(selected_input)
                and len(selected_input) < len(ordered)
                and self._should_escalate_rerank(reranked)
            ):
                extra_limit = min(escalation_cap, len(ordered))
                extra_input = ordered[len(selected_input) : extra_limit]
                if extra_input:
                    extra_reranked = [
                        tuple(item)
                        for item in self.reranker.rerank(query, extra_input, top_k=len(extra_input))
                    ]
                    reranked.extend(extra_reranked)
            _observe_retrieval_stage("rerank", stage_start)
        else:
            reranked = [(doc_id, text, score, 0.0) for doc_id, text, score in rerank_input]

        results: list[RetrievalResult] = []
        stage_start = time.perf_counter()
        candidate_map = {candidate[0]: candidate[1]["payload"] for candidate in all_candidates}
        feedback_scores = self._feedback_scores_bulk([doc_id for doc_id, *_ in reranked], user_id)
        for doc_id, text, sim_score, rerank_score in reranked:
            payload = candidate_map.get(doc_id)
            if payload is None:
                continue
            exact_score = exact_identifier_score(identifiers, text) if identifiers else 0.0
            (
                final_score,
                rerank_norm,
                recency,
                importance_norm,
                feedback_score,
            ) = self._compute_final_score(
                payload,
                sim_score,
                rerank_score,
                enable_reranking,
                doc_id=doc_id,
                graph_score=graph_scores.get(doc_id, 0.0),
                effective_weights=effective_weights,
                exact_score=exact_score,
                feedback_score=feedback_scores.get(doc_id),
            )

            mem_type = payload.get("type", "fact")
            created_at = parse_iso_datetime(payload["created_at"])
            memory = Memory(
                id=doc_id,
                text=text,
                user_id=payload["user_id"],
                session_id=payload.get("session_id"),
                type=mem_type,
                importance=payload.get("importance", 5.0),
                confidence=payload.get("confidence", 0.9),
                tags=payload.get("tags", []),
                created_at=created_at,
                updated_at=parse_iso_datetime(payload["updated_at"]),
                expires_at=payload.get("expires_at"),
                access_count=payload.get("access_count", 0),
                metadata=payload.get("metadata", {}),
            )

            breakdown: dict[str, Any] = {}
            if enable_score_breakdown:
                breakdown = {
                    "sim": sim_score,
                    "rerank": rerank_norm if enable_reranking else 0.0,
                    "recency": recency,
                    "importance": importance_norm,
                    "feedback": feedback_score,
                    "graph": graph_scores.get(doc_id, 0.0),
                    "exact": exact_score,
                    "final": final_score,
                    "search_mode": search_mode.value,
                    "reranking_enabled": enable_reranking,
                    "intent_adjustments": intent_adjustments,
                    "profile": profile if profile in RETRIEVAL_PROFILES else self.profile,
                }
                if duplicate_ids_by_doc.get(doc_id):
                    breakdown["duplicate_ids"] = sorted(set(duplicate_ids_by_doc[doc_id]))

            if session_id is None or memory.session_id == session_id:
                results.append(
                    RetrievalResult(memory=memory, score=final_score, breakdown=breakdown)
                )

        _observe_retrieval_stage("scoring", stage_start)

        results.sort(key=lambda result: result.score, reverse=True)
        session_cap = self.max_per_session if max_per_session is None else int(max_per_session)
        if (
            session_cap <= 0
            and self._is_multi_session_query(query)
            and len({result.memory.session_id for result in results}) > 1
        ):
            # Comparative/multi-session questions need evidence across sessions
            # instead of several redundant chunks from one session.
            session_cap = max(1, (k + 1) // 2)
        type_cap = self.max_per_type if max_per_type is None else int(max_per_type)
        if session_cap > 0 or type_cap > 0:
            diversified: list[RetrievalResult] = []
            session_counts: dict[str, int] = {}
            type_counts: dict[str, int] = {}
            for result in results:
                session_key = result.memory.session_id or "__none__"
                type_key = (
                    result.memory.type.value
                    if hasattr(result.memory.type, "value")
                    else str(result.memory.type)
                )
                if session_cap > 0 and session_counts.get(session_key, 0) >= session_cap:
                    continue
                if type_cap > 0 and type_counts.get(type_key, 0) >= type_cap:
                    continue
                diversified.append(result)
                session_counts[session_key] = session_counts.get(session_key, 0) + 1
                type_counts[type_key] = type_counts.get(type_key, 0) + 1
            results = diversified
        final_limit = k if self.top_k_final <= 0 else min(k, self.top_k_final)
        return results[:final_limit]
