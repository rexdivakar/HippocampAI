"""Hybrid retriever with two-stage ranking."""

from __future__ import annotations

import hashlib
import logging
import re
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from threading import RLock
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence, cast

import numpy as np

from hippocampai.embed.embedder import Embedder
from hippocampai.models.memory import Memory, RetrievalResult, is_active_payload
from hippocampai.models.search import SearchMode
from hippocampai.retrieval.bm25 import BM25Retriever
from hippocampai.retrieval.calibration import default_pre_rerank_calibrator
from hippocampai.retrieval.fts5 import SQLiteFTS5Retriever, fts5_available
from hippocampai.retrieval.identifiers import (
    augment_ranking_with_identifiers,
    exact_identifier_score,
    extract_identifiers,
)
from hippocampai.retrieval.lexical_store import (
    LexicalCheckpointConflict,
    PersistentLexicalStore,
)
from hippocampai.retrieval.query_plan import (
    analyze_query,
    choose_evidence_aware_order,
    resolve_entity_aliases,
    temporal_match_score,
)
from hippocampai.retrieval.rerank import Reranker, RerankTimeoutError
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
    from hippocampai.monitoring.prometheus_metrics import (
        observe_retrieval_candidates,
        observe_span_index_status,
        observe_span_index_sync_duration,
        record_deletion_verification,
        record_retrieval_rerank_skipped,
        retrieval_stage_duration_seconds,
    )
except Exception:  # pragma: no cover - optional Prometheus dependency
    retrieval_stage_duration_seconds = None
    observe_retrieval_candidates = None
    observe_span_index_status = None
    observe_span_index_sync_duration = None
    record_deletion_verification = None
    record_retrieval_rerank_skipped = None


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


RETRIEVAL_PROFILES = ("fast", "balanced", "deep", "automatic")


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
    identifier_index_facts: dict[str, set[str]] = dataclass_field(default_factory=dict)
    identifier_index_prefs: dict[str, set[str]] = dataclass_field(default_factory=dict)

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
        top_k_qdrant: int = 80,
        top_k_final: int = 20,
        rrf_k: int = 60,
        weights: Optional[dict[str, float]] = None,
        half_lives: Optional[dict[str, int]] = None,
        graph_retriever: Optional[GraphRetriever] = None,
        feedback_manager: Optional[FeedbackManager] = None,
        max_per_session: int = 0,
        max_per_type: int = 0,
        rerank_max_candidates: int = 100,
        balanced_rerank_max_candidates: int = 20,
        bm25_max_tenants: int = 32,
        bm25_rebuild_page_size: int = 1000,
        search_workers: int = 1,
        bm25_backend: str = "rank-bm25",
        bm25_max_bytes: int = 64 * 1024 * 1024,
        bm25_max_documents: int = 200000,
        profile: str = "balanced",
        lexical_db_path: Optional[str] = None,
        lexical_cache_kib: int = 32768,
        rerank_gating: bool = True,
        rerank_exact_bypass: bool = True,
        rerank_deadline_ms: float = 150.0,
        rerank_queue_timeout_ms: float = 50.0,
        rerank_max_pair_tokens: int = 64,
        rerank_pre_confidence_threshold: Optional[float] = None,
        calibration_path: Optional[str] = None,
        session_neighbor_boost: float = 0.15,
        session_neighbor_radius: int = 2,
        session_neighbor_decay: float = 0.9,
        session_neighbor_candidates: bool = False,
        session_neighbor_candidate_weight: float = 0.85,
        excerpt_max_chars: int = 1800,
        span_index: Optional[Any] = None,
        query_max_chars: int = 4096,
        query_max_tokens: int = 512,
        multi_hop_max_subqueries: int = 3,
        multi_hop_entity_hop: bool = True,
        multi_hop_temporal_expansion: bool = False,
        evidence_diversity_threshold: float = 0.98,
        candidate_prune_limit: int = 0,
        facts_collection_weight: float = 1.0,
        prefs_collection_weight: float = 1.0,
        enable_facet_expansion: bool = False,
        span_sync_mode: str = "background",
        span_sync_queue_size: int = 64,
        span_sync_max_batches: int = 2,
        span_sync_step_budget_ms: int = 500,
        span_sync_wait_timeout_ms: int = 0,
        span_query_max_parents: int = 24,
        span_query_max_spans_per_parent: int = 4,
        span_query_min_score: float = 0.0,
        adaptive_rerank_escalation: bool = True,
        rerank_escalation_candidates: int = 12,
        rerank_escalation_max_candidates: int = 32,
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
        self.balanced_rerank_max_candidates = max(
            0, int(balanced_rerank_max_candidates)
        )
        self.bm25_max_tenants = max(1, int(bm25_max_tenants))
        self.bm25_rebuild_page_size = max(1, int(bm25_rebuild_page_size))
        self.bm25_backend = str(bm25_backend or "rank-bm25").strip().lower()
        self.bm25_max_bytes = max(1, int(bm25_max_bytes))
        self.bm25_max_documents = max(1, int(bm25_max_documents))
        self.profile = profile if profile in RETRIEVAL_PROFILES else "balanced"
        self._mutation_store: Optional[Any] = None
        self._lexical_store: Optional[PersistentLexicalStore] = None
        self.rerank_gating = bool(rerank_gating)
        self.rerank_exact_bypass = bool(rerank_exact_bypass)
        self.rerank_deadline_ms = max(0.0, float(rerank_deadline_ms))
        self.rerank_queue_timeout_ms = max(0.0, float(rerank_queue_timeout_ms))
        self.rerank_max_pair_tokens = max(16, int(rerank_max_pair_tokens))
        self.rerank_pre_confidence_threshold = rerank_pre_confidence_threshold
        self.session_neighbor_boost = max(0.0, float(session_neighbor_boost))
        self.session_neighbor_radius = max(0, int(session_neighbor_radius))
        self.session_neighbor_decay = max(0.0, min(1.0, float(session_neighbor_decay)))
        self.session_neighbor_candidates = bool(session_neighbor_candidates)
        self.session_neighbor_candidate_weight = max(
            0.0, min(1.0, float(session_neighbor_candidate_weight))
        )
        self.excerpt_max_chars = max(0, int(excerpt_max_chars))
        self._span_index = span_index
        self.query_max_chars = max(64, int(query_max_chars))
        self.query_max_tokens = max(16, int(query_max_tokens))
        self.multi_hop_max_subqueries = max(1, min(6, int(multi_hop_max_subqueries)))
        self.multi_hop_entity_hop = bool(multi_hop_entity_hop)
        self.multi_hop_temporal_expansion = bool(multi_hop_temporal_expansion)
        self.evidence_diversity_threshold = max(
            0.5, min(1.0, float(evidence_diversity_threshold))
        )
        self.candidate_prune_limit = max(0, int(candidate_prune_limit))
        self.facts_collection_weight = max(0.1, min(4.0, float(facts_collection_weight)))
        self.prefs_collection_weight = max(0.1, min(4.0, float(prefs_collection_weight)))
        self.enable_facet_expansion = bool(enable_facet_expansion)
        mode = str(span_sync_mode or "background").strip().lower()
        self.span_sync_mode = mode if mode in {"background", "sync", "off"} else "background"
        self.span_sync_queue_size = max(1, int(span_sync_queue_size))
        self.span_sync_max_batches = max(1, int(span_sync_max_batches))
        self.span_sync_step_budget_ms = max(10, int(span_sync_step_budget_ms))
        self.span_sync_wait_timeout_ms = max(0, int(span_sync_wait_timeout_ms))
        self.span_query_max_parents = max(1, min(128, int(span_query_max_parents)))
        self.span_query_max_spans_per_parent = max(
            1, min(16, int(span_query_max_spans_per_parent))
        )
        self.span_query_min_score = max(0.0, min(1.0, float(span_query_min_score)))
        self.adaptive_rerank_escalation = bool(adaptive_rerank_escalation)
        self.rerank_escalation_candidates = max(1, int(rerank_escalation_candidates))
        self.rerank_escalation_max_candidates = max(
            1, int(rerank_escalation_max_candidates)
        )
        self._span_inline_failed_users: set[str] = set()
        if span_index is not None and hasattr(span_index, "sync_queue_size"):
            try:
                span_index.sync_queue_size = self.span_sync_queue_size
                span_index.sync_max_batches = self.span_sync_max_batches
                span_index.sync_step_budget_seconds = self.span_sync_step_budget_ms / 1000.0
            except Exception:  # noqa: BLE001
                pass
        self.last_span_sync: dict[str, Any] = {}
        self.last_subquery_fusion: dict[str, Any] = {}
        if calibration_path:
            from hippocampai.retrieval.calibration import CalibrationArtifact, PreRerankCalibrator

            artifact = CalibrationArtifact.load(calibration_path)
            self._calibrator = PreRerankCalibrator(artifact)
        else:
            self._calibrator = default_pre_rerank_calibrator()
        qdrant_client = getattr(getattr(qdrant_store, "client", None), "_client", None)
        in_memory_qdrant = getattr(qdrant_client, "location", None) == ":memory:"
        if (
            lexical_db_path
            and not in_memory_qdrant
            and self.bm25_backend in {"auto", "fts5"}
            and fts5_available()
        ):
            self._lexical_store = PersistentLexicalStore(
                lexical_db_path,
                max_documents=self.bm25_max_documents,
                cache_kib=lexical_cache_kib,
            )
        self.last_lexical_sync: dict[str, Any] = {
            "mode": "persistent" if self._lexical_store is not None else "in_memory",
            "bootstrap_scrolls": 0,
            "event_batches": 0,
            "changed_ids": 0,
            "fetch_failures": 0,
            "version_gap_fallbacks": 0,
            "in_band_initializations": 0,
        }
        # Optional bounded concurrency across independent collection searches.
        self.search_workers = max(1, int(search_workers))
        self._executor: Optional[ThreadPoolExecutor] = None
        self._executor_lock = RLock()
        self._io_executor: Optional[ThreadPoolExecutor] = None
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

    @staticmethod
    def _build_identifier_index(corpus: list[tuple[str, str]]) -> dict[str, set[str]]:
        index: dict[str, set[str]] = {}
        for doc_id, text in corpus:
            for identifier in extract_identifiers(text):
                index.setdefault(identifier, set()).add(doc_id)
        return index

    @staticmethod
    def _update_identifier_index(
        index: dict[str, set[str]], doc_id: str, text: Optional[str]
    ) -> None:
        # Remove prior postings for this doc by checking identifiers present in
        # the doc's bounded extraction; callers pass old/new text via helpers.
        if text is None:
            return
        for identifier in extract_identifiers(text):
            index.setdefault(identifier, set()).add(doc_id)

    def _remove_identifier_postings(
        self, state: _TenantBM25, collection: str, doc_id: str, old_text: str
    ) -> None:
        index = (
            state.identifier_index_facts
            if collection == self.qdrant.collection_facts
            else state.identifier_index_prefs
        )
        for identifier in extract_identifiers(old_text):
            docs = index.get(identifier)
            if docs is not None:
                docs.discard(doc_id)
                if not docs:
                    index.pop(identifier, None)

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

    def configure_lexical_sync(self, mutation_store: Optional[Any] = None) -> None:
        """Attach the durable mutation store used for incremental lexical change sync."""
        self._mutation_store = mutation_store

    def close_lexical_store(self) -> None:
        store = getattr(self, "_lexical_store", None)
        if store is not None:
            store.close()
            self._lexical_store = None
        span_index = getattr(self, "_span_index", None)
        if span_index is not None and hasattr(span_index, "close"):
            try:
                span_index.close()
            except Exception:  # noqa: BLE001
                logger.debug("Could not close span vector index", exc_info=True)
            self._span_index = None

    def reset_persistent_lexical(self, user_id: Optional[str] = None) -> None:
        """Clear persisted lexical state for a tenant (test/benchmark/rebuild helper)."""
        store = self._lexical_store
        if store is None:
            return
        if user_id is None:
            # Used by disposable benchmark clients; safe only for dedicated DB files.
            try:
                store._conn.execute("BEGIN IMMEDIATE")
                store._conn.execute("DELETE FROM lexical_fts")
                store._conn.execute("DELETE FROM lexical_docs")
                store._conn.execute("DELETE FROM lexical_identifiers")
                store._conn.execute("DELETE FROM lexical_sync_state")
                store._conn.execute("INSERT INTO lexical_fts(lexical_fts) VALUES('rebuild')")
                store._conn.commit()
            except Exception:  # noqa: BLE001
                store._conn.rollback()
        else:
            store.delete_user(user_id)
        span_index = getattr(self, "_span_index", None)
        if span_index is not None:
            try:
                if user_id is None:
                    span_index.clear()
                else:
                    span_index.delete_user(user_id)
            except Exception:  # noqa: BLE001
                logger.warning("Could not clear span vectors during lexical reset", exc_info=True)

    def _fetch_points_for_lexical(
        self, collections: list[str], ids: list[str]
    ) -> tuple[dict[str, tuple[str, dict[str, Any]]], bool]:
        """Fetch changed points in bounded batches.

        Returns ``(found, all_fetches_succeeded)``. A failed collection fetch
        must never be interpreted as confirmed point deletion: callers abort
        synchronization without advancing the durable lexical checkpoint.
        """
        found: dict[str, tuple[str, dict[str, Any]]] = {}
        unique_ids = list(dict.fromkeys(str(item) for item in ids if item))
        for start in range(0, len(unique_ids), 256):
            chunk = unique_ids[start : start + 256]
            for collection in collections:
                try:
                    results = self.qdrant.get_many(collection, chunk)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Lexical recovery fetch failed for %s; keeping checkpoint: %s",
                        collection,
                        exc,
                    )
                    self.last_lexical_sync["fetch_failures"] += 1
                    return found, False
                for result in results:
                    doc_id = str(result.get("id") or "")
                    payload = result.get("payload")
                    if doc_id and isinstance(payload, dict):
                        found[doc_id] = (collection, payload)
        return found, True

    def _bootstrap_persistent_lexical(self, user_id: str, current_version: int) -> bool:
        collections = [self.qdrant.collection_facts, self.qdrant.collection_prefs]
        docs_by_collection: dict[str, list[tuple[str, str, dict[str, Any]]]] = {
            collection: [] for collection in collections
        }
        for collection in collections:
            try:
                points = self._scroll_for_rebuild(collection, user_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Lexical bootstrap failed for %s: %s", collection, exc)
                return False
            self.last_lexical_sync["bootstrap_scrolls"] += 1
            for point in points:
                payload = point.get("payload") or {}
                if payload.get("user_id") != user_id or not is_active_payload(payload):
                    continue
                text = payload.get("text")
                doc_id = str(point.get("id") or payload.get("id") or "")
                if doc_id and isinstance(text, str):
                    docs_by_collection[collection].append((doc_id, text, payload))
        store = self._lexical_store
        assert store is not None
        try:
            store.replace_all_corpora(
                user_id,
                docs_by_collection,
                applied_version=current_version,
            )
            if self._has_legacy_span_index():
                span_index = getattr(self, "_span_index", None)
                if span_index is not None:
                    try:
                        span_index.delete_user(user_id)
                        span_items = [
                            (doc_id, text, collection, user_id, payload)
                            for collection, docs in docs_by_collection.items()
                            for doc_id, text, payload in docs
                        ]
                        self._index_span_vectors_batch(span_items)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Span vector bootstrap failed for %s: %s", user_id, exc)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Persistent lexical bootstrap apply failed for %s: %s", user_id, exc)
            return False

    def _sync_persistent_lexical(self, user_id: str) -> None:
        """Bring the persistent lexical index up to date incrementally (no corpus scans)."""
        store = self._lexical_store
        if store is None:
            return
        durable = self._mutation_store
        try:
            state = store.get_sync_state(user_id)
            if not state["initialized"]:
                current = 0
                if durable is not None and hasattr(durable, "get_user_write_version"):
                    try:
                        current = int(durable.get_user_write_version(user_id))
                    except Exception:  # noqa: BLE001
                        current = 0
                self._bootstrap_persistent_lexical(user_id, current)
                store.warm()
                return
            store.warm()
            if durable is None or not hasattr(durable, "get_change_events_since"):
                return
            current = int(durable.get_user_write_version(user_id))
            applied = int(state["applied_version"])
            if current <= applied:
                return
            collections = [self.qdrant.collection_facts, self.qdrant.collection_prefs]
            batches = 0
            while applied < current and batches < 64:
                events = durable.get_change_events_since(user_id, applied, limit=1000)
                if not events:
                    if not self._bootstrap_persistent_lexical(user_id, current):
                        return
                    return
                first_version = int(events[0]["version"])
                if first_version != applied + 1:
                    # A gap means earlier events were pruned/legacy data exists;
                    # fall back to one explicit bootstrap snapshot.
                    self.last_lexical_sync["version_gap_fallbacks"] += 1
                    self._bootstrap_persistent_lexical(user_id, current)
                    return
                deleted: list[tuple[str, Optional[str]]] = []
                # Group changed memory IDs by their recorded collection so recovery
                # fetches one bounded batch per collection instead of both blindly.
                changed_by_collection: dict[Optional[str], list[str]] = {}
                expected_version = applied + 1
                for event in events:
                    event_version = int(event["version"])
                    if event_version != expected_version:
                        # Duplicate/out-of-order/gapped mutation versions cannot
                        # be safely checkpointed incrementally.
                        logger.warning(
                            "Non-contiguous lexical mutation versions for %s: expected %d, got %d",
                            user_id,
                            expected_version,
                            event_version,
                        )
                        self.last_lexical_sync["version_gap_fallbacks"] += 1
                        self._bootstrap_persistent_lexical(user_id, current)
                        return
                    expected_version += 1
                    memory_id = str(event["memory_id"])
                    collection = event.get("collection")
                    if event.get("deleted"):
                        deleted.append((memory_id, collection))
                    else:
                        bucket = changed_by_collection.setdefault(collection, [])
                        if memory_id not in bucket:
                            bucket.append(memory_id)
                last_version = expected_version - 1
                upserts: dict[str, list[tuple[str, str, dict[str, Any]]]] = {}
                changed_count = 0
                for event_collection, changed_ids in changed_by_collection.items():
                    fetch_collections = (
                        [event_collection] if event_collection else collections
                    )
                    found, fetch_ok = self._fetch_points_for_lexical(
                        fetch_collections, changed_ids
                    )
                    if not fetch_ok:
                        # Do not convert uncertain fetches into deletes or advance
                        # the checkpoint. The next recall retries from the same
                        # durable applied_version.
                        return
                    changed_count += len(changed_ids)
                    for memory_id in changed_ids:
                        point = found.get(memory_id)
                        if point is None:
                            deleted.append((memory_id, event_collection))
                            continue
                        collection_name, payload = point
                        if not is_active_payload(payload) or payload.get("user_id") != user_id:
                            deleted.append((memory_id, collection_name))
                            continue
                        text = payload.get("text")
                        if not isinstance(text, str):
                            deleted.append((memory_id, collection_name))
                            continue
                        bucket_docs = upserts.setdefault(collection_name, [])
                        if not any(existing_id == memory_id for existing_id, _, _ in bucket_docs):
                            bucket_docs.append((memory_id, text, payload))
                self.last_lexical_sync["event_batches"] += 1
                self.last_lexical_sync["changed_ids"] += changed_count
                try:
                    store.apply_changes(
                        user_id,
                        deletes=deleted,
                        upserts=upserts,
                        applied_version=last_version,
                        expected_previous_version=applied,
                        allow_initialize=False,
                    )
                except LexicalCheckpointConflict as exc:
                    # Another process advanced/rewrote the shared lexical
                    # checkpoint concurrently. Documents and checkpoint rolled
                    # back together; the next recall reloads state and retries.
                    logger.warning(
                        "Lexical checkpoint conflict for %s at version %d: %s",
                        user_id,
                        applied,
                        exc,
                    )
                    return
                applied = last_version
                batches += 1
                if self._has_legacy_span_index():
                    for deleted_id, deleted_collection in deleted:
                        self._delete_span_vectors(
                            [deleted_id], deleted_collection, user_id
                        )
                    span_items = [
                        (doc_id, text, collection_name, user_id, payload)
                        for collection_name, docs in upserts.items()
                        for doc_id, text, payload in docs
                    ]
                    if span_items:
                        self._index_span_vectors_batch(span_items)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Persistent lexical sync failed for %s: %s", user_id, exc)

    def search_lexical_stats(self, user_id: Optional[str] = None) -> dict[str, Any]:
        store = self._lexical_store
        if store is None:
            return {"backend": self.bm25_backend, "persistent": False}
        stats = store.stats()
        if user_id:
            stats.update(store.get_sync_state(user_id))
        return stats

    def rebuild_bm25(self, user_id: str, write_version: Optional[float] = None) -> None:
        """Rebuild/catch up lexical state for *user_id* (persistent: incremental)."""
        if self._lexical_store is not None:
            self._sync_persistent_lexical(user_id)
            # Keep the legacy singular corpus attributes mirroring the active
            # tenant for backward compatibility with callers/tests.
            with self._bm25_lock:
                store = self._lexical_store
                self._bm25_owner = user_id
                self.corpus_facts = (
                    store.list_documents(user_id, self.qdrant.collection_facts)
                    if store is not None
                    else []
                )
                self.corpus_prefs = (
                    store.list_documents(user_id, self.qdrant.collection_prefs)
                    if store is not None
                    else []
                )
                self._bm25_dirty = False
            return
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
                identifier_index_facts=self._build_identifier_index(corpus_facts),
                identifier_index_prefs=self._build_identifier_index(corpus_prefs),
            )
            self._store_tenant(user_id, state)
            logger.info(
                f"Rebuilt BM25: user={user_id} facts={len(corpus_facts)}, prefs={len(corpus_prefs)}"
            )

    def clear_recreated_collections(self, collections: set[str] | list[str]) -> int:
        """Drop derived lexical rows for Qdrant collections recreated externally."""
        store = self._lexical_store
        if store is None:
            return 0
        removed = 0
        for collection in sorted({str(name) for name in collections if name}):
            try:
                removed += store.delete_collection(collection)
            except Exception as exc:  # noqa: BLE001 - next sync can still bootstrap
                logger.warning(
                    "Could not clear lexical rows for recreated collection %s: %s",
                    collection,
                    exc,
                )
        return removed

    def finalize_lexical_write(self, user_id: str) -> bool:
        """Optionally initialize an empty tenant lexical checkpoint after a write.

        Never advances an existing checkpoint past mutation events and never
        initializes a tenant unless the lexical snapshot provably matches the
        complete durable mutation history and Qdrant's active point count.
        Existing initialized tenants are left to contiguous event sync on recall;
        legacy/unverifiable tenants fall back to a full bootstrap. Returns True
        only when a fresh checkpoint was initialized.
        """
        store = self._lexical_store
        durable = self._mutation_store
        if store is None or durable is None:
            return False
        if not (
            hasattr(durable, "get_user_write_version")
            and hasattr(durable, "get_change_events_since")
        ):
            return False
        count_filtered = getattr(self.qdrant, "count_filtered", None)
        if not callable(count_filtered):
            return False
        state = store.get_sync_state(user_id)
        if state["initialized"]:
            return False
        try:
            current = int(durable.get_user_write_version(user_id))
            if current <= 0:
                return False
            events = durable.get_change_events_since(user_id, 0, limit=min(current + 1, 5001))
            if len(events) != current:
                return False
            collections = [
                self.qdrant.collection_facts,
                self.qdrant.collection_prefs,
            ]
            expected_ids: dict[str, set[str]] = {collection: set() for collection in collections}
            expected_version = 1
            for event in events:
                if int(event.get("version") or 0) != expected_version:
                    return False
                expected_version += 1
                if event.get("deleted") or event.get("operation") not in {"create", "update"}:
                    return False
                collection = str(event.get("collection") or "")
                if collection not in expected_ids:
                    return False
                expected_ids[collection].add(str(event.get("memory_id") or ""))
            if sum(len(ids) for ids in expected_ids.values()) != current:
                return False
            local_ids: dict[str, set[str]] = {}
            for collection in collections:
                local_ids[collection] = {
                    doc_id
                    for doc_id, _text in store.list_documents(user_id, collection)
                }
                if local_ids[collection] != expected_ids[collection]:
                    return False
            qdrant_counts: dict[str, int] = {}
            count_raw = getattr(self.qdrant, "count_filtered_raw", None)
            for collection in collections:
                if callable(count_raw):
                    qdrant_counts[collection] = int(
                        count_raw(collection, {"user_id": user_id}, exact=True)
                    )
                else:
                    qdrant_counts[collection] = int(
                        count_filtered(collection, {"user_id": user_id}, exact=True)
                    )
                if qdrant_counts[collection] != len(local_ids[collection]):
                    return False
            if sum(qdrant_counts.values()) <= 0:
                return False
            initialized = store.initialize_checkpoint_if_uninitialized(
                user_id, applied_version=current
            )
            if initialized:
                self.last_lexical_sync["in_band_initializations"] = (
                    int(self.last_lexical_sync.get("in_band_initializations", 0)) + 1
                )
                self._finalize_span_checkpoint(user_id, current)
            return initialized
        except Exception as exc:  # noqa: BLE001 - fallback bootstrap remains correct
            logger.warning("Could not verify fresh lexical checkpoint for %s: %s", user_id, exc)
            return False

    def _finalize_span_checkpoint(self, user_id: str, applied_version: int) -> bool:
        """Initialize fresh span scope checkpoints after verified inline writes."""
        span_index = getattr(self, "_span_index", None)
        initializer = getattr(span_index, "initialize_scope_checkpoint", None)
        if not callable(initializer):
            return False
        if user_id in self._span_inline_failed_users:
            return False
        initialized_any = False
        for collection in (
            self.qdrant.collection_facts,
            self.qdrant.collection_prefs,
        ):
            try:
                if initializer(user_id, collection, applied_version):
                    initialized_any = True
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "Could not initialize span checkpoint for %s/%s: %s",
                    user_id,
                    collection,
                    exc,
                )
        return initialized_any

    def _has_legacy_span_index(self) -> bool:
        span_index = getattr(self, "_span_index", None)
        return span_index is not None and not callable(getattr(span_index, "sync_tenant", None))

    def _sync_persistent_spans(self, user_id: str) -> dict[str, Any]:
        """Advance independent durable child-span index checkpoints off recall path.

        Background mode coalesces bounded per-tenant sync tasks and never
        triggers a rebuild synchronously in recall. Explicit ``sync`` mode is
        retained for compatibility/tests; ``off`` disables recall-triggered
        maintenance. Parent retrieval always remains available as the
        deterministic fallback while derived child spans are unavailable.
        """
        span_index = getattr(self, "_span_index", None)
        sync_tenant = getattr(span_index, "sync_tenant", None)
        if not callable(sync_tenant):
            return {}
        durable = getattr(self, "_mutation_store", None)
        if durable is None:
            return {}
        if self.span_sync_mode == "off":
            self.last_span_sync = {"mode": "off", "scheduled": False}
            return self.last_span_sync
        collections = [self.qdrant.collection_facts, self.qdrant.collection_prefs]
        try:
            request_sync = getattr(span_index, "request_sync", None)
            if callable(request_sync) and self.span_sync_mode == "background":
                result = request_sync(
                    user_id,
                    collections,
                    durable,
                    self.embedder.encode,
                    fetch_points=self._fetch_points_for_lexical,
                    scroll_fn=None,
                    lease_seconds=30.0,
                    max_batches=self.span_sync_max_batches,
                    wait_timeout=(
                        self.span_sync_wait_timeout_ms / 1000.0
                        if self.span_sync_wait_timeout_ms > 0
                        else None
                    ),
                )
                self.last_span_sync = dict(result or {})
                return self.last_span_sync
            results = sync_tenant(
                user_id,
                collections,
                durable,
                self.embedder.encode,
                fetch_points=self._fetch_points_for_lexical,
                scroll_fn=None,
                lease_seconds=30.0,
                max_batches=self.span_sync_max_batches,
                owner=None,
            )
            self.last_span_sync = dict(results or {})
        except Exception as exc:  # noqa: BLE001 - derived index never breaks recall
            logger.warning("Persistent span index sync failed for %s: %s", user_id, exc)
            self.last_span_sync = {"error": str(exc)}
        return self.last_span_sync

    def _index_span_vectors_batch(
        self, items: Sequence[tuple[Any, ...]]
    ) -> int:
        """Best-effort batch indexing of child-span vectors for multi-span memories.

        Single-span records need no extra child index because their parent dense
        vector already represents the identical span. The batch path passes
        parent version/text digest metadata for stale-write validation and
        batches stale-span cleanup for ineligible/inactive updates; failures are
        tracked per user so fresh-tenant checkpoint finalization is skipped.
        """
        span_index = self._span_index
        if span_index is None or not items:
            return 0
        prepared: list[tuple[Any, ...]] = []
        prepared_users: set[str] = set()
        affected_users: set[str] = set()
        delete_scopes: dict[tuple[str, str], list[str]] = {}
        for raw_item in items:
            if len(raw_item) >= 5:
                memory_id, text, collection, user_id, payload = raw_item[:5]
            else:
                memory_id, text, collection, user_id = raw_item[:4]
                payload = None
            if user_id is None:
                continue
            uid = str(user_id)
            col = str(collection)
            affected_users.add(uid)
            hierarchy: Optional[dict[str, Any]] = None
            if isinstance(payload, dict) and is_active_payload(payload):
                raw_hierarchy = payload.get("hierarchy")
                if isinstance(raw_hierarchy, dict):
                    hierarchy = raw_hierarchy
                else:
                    metadata = payload.get("metadata")
                    hierarchy = (
                        metadata.get("hierarchy")
                        if isinstance(metadata, dict)
                        else None
                    )
            nodes = hierarchy.get("nodes") if isinstance(hierarchy, dict) else None
            if (
                not isinstance(payload, dict)
                or not is_active_payload(payload)
                or not isinstance(hierarchy, dict)
                or not isinstance(nodes, list)
                or len(nodes) < 2
            ):
                delete_scopes.setdefault((uid, col), []).append(str(memory_id))
                continue
            parent_version = payload.get("updated_at") or payload.get("created_at")
            prepared.append(
                (
                    uid,
                    col,
                    str(memory_id),
                    str(text),
                    hierarchy,
                    str(parent_version) if parent_version is not None else None,
                )
            )
            prepared_users.add(uid)
        failed_users: set[str] = set()
        span_count = 0
        if prepared:
            try:
                counts = span_index.upsert_memory_spans_batch(
                    prepared, self.embedder.encode
                )
                span_count = sum(counts.values())
            except Exception as exc:  # noqa: BLE001 - optional derived index, lexical is source of truth
                failed_users.update(prepared_users)
                logger.warning("Span vector indexing failed (ignored): %s", exc)
        if delete_scopes:
            batch_delete = getattr(span_index, "delete_memories_batch", None)
            for (uid, col), memory_ids in delete_scopes.items():
                try:
                    if callable(batch_delete):
                        batch_delete(uid, col, memory_ids)
                    else:
                        for memory_id in memory_ids:
                            span_index.delete_memory(uid, memory_id, col)
                except Exception as exc:  # noqa: BLE001
                    failed_users.add(uid)
                    logger.warning(
                        "Span vector cleanup failed (ignored) for %s/%s: %s",
                        uid,
                        col,
                        exc,
                    )
        for uid in affected_users:
            if uid in failed_users:
                # Failures stay marked until a full durable sync/rebuild proves
                # recovery; a later unrelated cleanup success must not clear an
                # earlier incomplete inline write.
                self._span_inline_failed_users.add(uid)
        return span_count

    def _delete_span_vectors(
        self, memory_ids: list[str], collection: Optional[str], user_id: Optional[str]
    ) -> None:
        span_index = self._span_index
        if span_index is None or not user_id:
            return
        for memory_id in memory_ids:
            try:
                span_index.delete_memory(str(user_id), str(memory_id), collection)
            except Exception:  # noqa: BLE001
                logger.warning("Span vector deletion failed for %s", memory_id)

    def verify_span_deletion(
        self, user_id: str, memory_id: str, collection: Optional[str]
    ) -> bool:
        """Check durable child-span deletion verification when supported."""
        span_index = getattr(self, "_span_index", None)
        if span_index is None:
            return True
        state = getattr(span_index, "state", None)
        checker = getattr(state, "is_deletion_verified", None)
        if not callable(checker):
            return True
        targets = [collection] if collection else [
            self.qdrant.collection_facts,
            self.qdrant.collection_prefs,
        ]
        verified = all(
            checker(str(user_id), str(target), str(memory_id))
            for target in targets
            if target
        )
        if record_deletion_verification is not None:
            try:
                record_deletion_verification(
                    "span_deletion", verified, "verification_mismatch"
                )
            except Exception:  # noqa: BLE001
                pass
        return verified

    def scrub_span_outbox(
        self, user_id: str, memory_id: str, collection: Optional[str]
    ) -> int:
        """Remove pending child-span work for hard-forgotten memories."""
        span_index = getattr(self, "_span_index", None)
        state = getattr(span_index, "state", None)
        scrub = getattr(state, "scrub_memory", None)
        if not callable(scrub):
            return 0
        try:
            result = scrub(str(user_id), str(memory_id), collection)
            return int(result.get("outbox_scrubbed", 0))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Span outbox scrub failed for %s: %s", memory_id, exc)
            return 0

    def reconcile_span_index(self, *, limit: int = 50, owner: Optional[str] = None) -> dict[str, Any]:
        """Retry pending child-span outbox operations and verify deletions."""
        span_index = getattr(self, "_span_index", None)
        reconcile = getattr(span_index, "reconcile_outbox", None)
        if not callable(reconcile):
            return {"checked": 0, "unsupported": True}
        durable = getattr(self, "_mutation_store", None)
        started = time.perf_counter()
        try:
            result = reconcile(
                self.embedder.encode,
                owner=owner,
                limit=max(1, int(limit)),
                tombstones=durable,
            )
        except Exception:
            if observe_span_index_sync_duration is not None:
                try:
                    observe_span_index_sync_duration(
                        time.perf_counter() - started, "all", "failure"
                    )
                except Exception:  # noqa: BLE001
                    pass
            raise
        if observe_span_index_sync_duration is not None:
            try:
                outcome = (
                    "incomplete"
                    if result.get("checked") and not result.get("completed") and result.get("failed")
                    else ("success" if result.get("checked") else "unchanged")
                )
                observe_span_index_sync_duration(
                    time.perf_counter() - started, "all", outcome
                )
            except Exception:  # noqa: BLE001
                pass
        return result

    def span_index_status(self, user_id: str, collection: Optional[str] = None) -> dict[str, Any]:
        span_index = getattr(self, "_span_index", None)
        status_fn = getattr(span_index, "indexing_status", None)
        if not callable(status_fn):
            return {"ready": True, "backend": getattr(span_index, "backend", "none")}
        targets = [collection] if collection else [
            self.qdrant.collection_facts,
            self.qdrant.collection_prefs,
        ]
        statuses = {
            str(target): status_fn(
                str(user_id), str(target), durable=getattr(self, "_mutation_store", None)
            )
            for target in targets
            if target
        }
        ready = all(bool(item.get("ready")) for item in statuses.values()) if statuses else True
        status = {
            "ready": ready,
            "backend": getattr(span_index, "backend", "unknown"),
            "scopes": statuses,
        }
        if observe_span_index_status is not None:
            try:
                observe_span_index_status(status)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Could not record span index status metric: %s", exc)
        return status

    def _search_span_vector_candidates(
        self,
        all_candidates: list[tuple[str, dict]],
        query_vector: Optional[list[float]],
        final_filters: dict,
        collections: list[str],
        *,
        k: int,
    ) -> dict[str, list[dict[str, Any]]]:
        """Search child spans and merge missing parent memories into candidates."""
        span_index = self._span_index
        if span_index is None or query_vector is None:
            return {}
        user_id = str(final_filters.get("user_id") or "")
        if not user_id:
            return {}
        hits_by_doc: dict[str, list[dict[str, Any]]] = {}
        parent_scores: dict[str, float] = {}
        missing_by_collection: dict[str, list[str]] = {}
        existing_ids = {doc_id for doc_id, _payload in all_candidates}
        try:
            for collection in collections:
                parents = span_index.search_parent_spans(
                    user_id,
                    collection,
                    query_vector,
                    top_k_parents=min(
                        max(k * 2, 8), self.span_query_max_parents
                    ),
                    max_spans_per_parent=self.span_query_max_spans_per_parent,
                    min_score=self.span_query_min_score,
                )
                for parent in parents:
                    memory_id = str(parent.get("memory_id") or "")
                    spans = parent.get("spans")
                    if not memory_id or not isinstance(spans, list) or not spans:
                        continue
                    hits_by_doc[memory_id] = spans
                    cosine = max(0.0, min(1.0, float(parent.get("score", 0.0))))
                    parent_scores[memory_id] = max(
                        parent_scores.get(memory_id, 0.0), min(1.0, 0.4 + 0.6 * cosine)
                    )
                    if memory_id not in existing_ids:
                        missing_by_collection.setdefault(collection, []).append(memory_id)
            for collection, missing_ids in missing_by_collection.items():
                if not missing_ids:
                    continue
                try:
                    points = self.qdrant.get_many(collection, missing_ids)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Span vector parent hydration failed: %s", exc)
                    continue
                for result in points:
                    doc_id = str(result.get("id") or "")
                    payload = result.get("payload")
                    if (
                        doc_id
                        and isinstance(payload, dict)
                        and self._matches_filters(payload, final_filters)
                        and is_active_payload(payload)
                        and doc_id not in existing_ids
                    ):
                        existing_ids.add(doc_id)
                        all_candidates.append(
                            (
                                doc_id,
                                {
                                    "id": doc_id,
                                    "payload": payload,
                                    "score": parent_scores.get(doc_id, 0.4),
                                },
                            )
                        )
            # Validate every span hint against current hydrated parent text:
            # stale child spans (parent updated/deleted or offset/hash mismatch)
            # are discarded so evidence-preserving parent retrieval remains the
            # deterministic fallback and stale pointers are never surfaced.
            payload_by_doc: dict[str, dict[str, Any]] = {}
            for doc_id, candidate in all_candidates:
                payload = candidate.get("payload")
                if isinstance(payload, dict):
                    payload_by_doc[str(doc_id)] = payload
            validated_hits: dict[str, list[dict[str, Any]]] = {}
            for memory_id, spans in hits_by_doc.items():
                payload = payload_by_doc.get(memory_id)
                if not isinstance(payload, dict) or not self._matches_filters(
                    payload, final_filters
                ) or not is_active_payload(payload):
                    continue
                text = payload.get("text")
                if not isinstance(text, str) or not text:
                    continue
                parent_digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                good_spans: list[dict[str, Any]] = []
                for span in spans:
                    if not isinstance(span, dict):
                        continue
                    start = span.get("char_start")
                    end = span.get("char_end")
                    if (
                        not isinstance(start, int)
                        or not isinstance(end, int)
                        or start < 0
                        or end <= start
                        or end > len(text)
                    ):
                        continue
                    expected_parent = span.get("parent_text_sha256")
                    if expected_parent and str(expected_parent) != parent_digest:
                        continue
                    expected_parent_version = span.get("parent_version")
                    actual_parent_version = payload.get("updated_at") or payload.get(
                        "created_at"
                    )
                    if (
                        expected_parent_version
                        and actual_parent_version is not None
                        and str(expected_parent_version) != str(actual_parent_version)
                    ):
                        continue
                    expected_slice = span.get("text_sha256")
                    if expected_slice and (
                        hashlib.sha256(
                            text[start:end].encode("utf-8")
                        ).hexdigest()
                        != str(expected_slice)
                    ):
                        continue
                    good_spans.append(span)
                if good_spans:
                    validated_hits[memory_id] = good_spans
            hits_by_doc = validated_hits
        except Exception as exc:  # noqa: BLE001
            logger.warning("Span vector search failed (ignored): %s", exc)
            return {}
        return hits_by_doc

    def add_many_to_corpus(
        self,
        items: list[Any],
    ) -> None:
        """Append many newly stored memories, batching persistent lexical writes.

        Items are ``(id, text, collection, user_id)`` or
        ``(id, text, collection, user_id, payload_snapshot)``. Local writes never
        advance the checkpoint directly; callers may follow with
        ``finalize_lexical_write`` for safe fresh-tenant initialization.
        """
        if not items:
            return
        parsed: list[tuple[str, str, str, Optional[str], Optional[dict[str, Any]]]] = []
        for item in items:
            if len(item) >= 5:
                memory_id, text, collection, user_id, payload = item[:5]
            else:
                memory_id, text, collection, user_id = item[:4]
                payload = None
            parsed.append((memory_id, text, collection, user_id, payload))
        if self._lexical_store is not None:
            grouped: dict[tuple[str, str], list[tuple[str, str, Optional[dict[str, Any]]]]] = {}
            for memory_id, text, collection, user_id, payload in parsed:
                if user_id is None:
                    continue
                grouped.setdefault((user_id, collection), []).append(
                    (memory_id, text, payload)
                )
            touched_users: set[str] = set()
            for (user_id, collection), docs in grouped.items():
                touched_users.add(user_id)
                for start in range(0, len(docs), 500):
                    self._lexical_store.upsert_many(
                        user_id, collection, docs[start : start + 500]
                    )
                if self._bm25_owner == user_id:
                    corpus = self._corpus_for(collection)
                    existing_ids = {doc_id for doc_id, _ in corpus}
                    for memory_id, text, _payload in docs:
                        if memory_id not in existing_ids:
                            corpus.append((memory_id, text))
            if self._span_index is not None:
                self._index_span_vectors_batch(parsed)
            return
        for memory_id, text, collection, user_id, payload in parsed:
            self.add_to_corpus(
                memory_id, text, collection, user_id=user_id, payload=payload
            )

    def add_to_corpus(
        self,
        memory_id: str,
        text: str,
        collection: str,
        user_id: Optional[str] = None,
        payload: Optional[dict[str, Any]] = None,
    ) -> None:
        """Append a new memory to the BM25 corpus/index for its tenant.

        For owner-scoped calls only an index already built/cached for that owner is
        updated; other owners' writes are picked up from Qdrant on their next
        recall. Legacy unscoped calls target the active legacy attributes.
        """
        if self._span_index is not None and user_id is not None:
            self._delete_span_vectors([memory_id], collection, user_id)
            if payload is not None:
                self._index_span_vectors_batch(
                    [(memory_id, text, collection, user_id, payload)]
                )
        if self._lexical_store is not None and user_id is not None:
            self._lexical_store.upsert(user_id, collection, memory_id, text, payload)
            if self._bm25_owner == user_id:
                with self._bm25_lock:
                    corpus = self._corpus_for(collection)
                    if not any(mid == memory_id for mid, _ in corpus):
                        corpus.append((memory_id, text))
            return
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
                    ident_index = (
                        state.identifier_index_facts
                        if collection == self.qdrant.collection_facts
                        else state.identifier_index_prefs
                    )
                    self._update_identifier_index(ident_index, memory_id, text)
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
        payload: Optional[dict[str, Any]] = None,
    ) -> None:
        """Replace a memory's text in the BM25 corpus after it changed in Qdrant."""
        if self._span_index is not None and user_id is not None:
            self._delete_span_vectors([memory_id], collection, user_id)
            if payload is not None:
                self._index_span_vectors_batch(
                    [(memory_id, text, collection, user_id, payload)]
                )
        if self._lexical_store is not None and user_id is not None:
            self._lexical_store.upsert(user_id, collection, memory_id, text, None)
            if self._bm25_owner == user_id:
                with self._bm25_lock:
                    corpus = self._corpus_for(collection)
                    for idx, (mid, _old) in enumerate(corpus):
                        if mid == memory_id:
                            corpus[idx] = (memory_id, text)
                            break
            return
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
            for idx, (mid, old_text) in enumerate(corpus):
                if mid == memory_id:
                    corpus[idx] = (memory_id, text)
                    if state is not None:
                        self._remove_identifier_postings(state, collection, memory_id, old_text)
                        ident_index = (
                            state.identifier_index_facts
                            if collection == self.qdrant.collection_facts
                            else state.identifier_index_prefs
                        )
                        self._update_identifier_index(ident_index, memory_id, text)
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
        if self._span_index is not None and user_id is not None:
            self._delete_span_vectors(memory_ids, collection, user_id)
        if self._lexical_store is not None and user_id is not None:
            for memory_id in memory_ids:
                self._lexical_store.delete(user_id, memory_id, collection)
            if self._bm25_owner == user_id:
                with self._bm25_lock:
                    corpus = self._corpus_for(collection)
                    removed_ids = set(memory_ids)
                    corpus[:] = [entry for entry in corpus if entry[0] not in removed_ids]
            return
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
                    for mid, old_text in corpus:
                        if mid in removed:
                            self._remove_identifier_postings(state, collection, mid, old_text)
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
            state.identifier_index_facts = self._build_identifier_index(state.corpus_facts)
            if state is self._active_state():
                self.bm25_facts = state.bm25_facts
        else:
            state.bm25_prefs = self._build_lexical_index(state.corpus_prefs)
            state.identifier_index_prefs = self._build_identifier_index(state.corpus_prefs)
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
        if self._lexical_store is not None:
            return False
        with self._bm25_lock:
            state = self._bm25_cache.get(user_id)
            if state is None:
                return True
            return last_write_ts > state.version

    def _route_to_collections(self, query: str) -> list[str]:
        """Route to the primary collection(s); ambiguous queries search both."""
        facts, prefs = self.qdrant.collection_facts, self.qdrant.collection_prefs
        route = self.router.route(query)
        if route == "prefs":
            return [prefs]
        if route == "facts":
            return [facts]
        return [facts, prefs]

    def _unsearched_collections(self, query: str, searched: list[str]) -> list[str]:
        """Return remaining collections to try only when primary recall is sparse."""
        all_collections = [self.qdrant.collection_facts, self.qdrant.collection_prefs]
        return [collection for collection in all_collections if collection not in searched]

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
        if self._lexical_store is not None:
            if identifiers is None:
                identifiers = extract_identifiers(query)
            rows = self._lexical_store.search(
                user_id, collection, query, top_k=limit, identifiers=identifiers
            )
            return [(row["doc_id"], float(row["score"])) for row in rows]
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
                ident_index = (
                    state.identifier_index_facts
                    if collection == self.qdrant.collection_facts
                    else state.identifier_index_prefs
                )
                matched_counts: dict[str, int] = {}
                for identifier in identifiers:
                    for doc_id in ident_index.get(identifier, set()):
                        matched_counts[doc_id] = matched_counts.get(doc_id, 0) + 1
                if matched_counts:
                    existing_scores = dict(ranking)
                    exact_rows = sorted(
                        (
                            (count / max(1, len(identifiers)), doc_id, existing_scores.get(doc_id, 0.0))
                            for doc_id, count in matched_counts.items()
                        ),
                        key=lambda item: (-item[0], -item[2], item[1]),
                    )
                    exact_ids = {doc_id for _, doc_id, _ in exact_rows}
                    boosted = [
                        (doc_id, max(base, exact) + exact)
                        for exact, doc_id, base in exact_rows
                    ]
                    remainder = [
                        (doc_id, score) for doc_id, score in ranking if doc_id not in exact_ids
                    ]
                    ranking = boosted + remainder
                else:
                    ranking = augment_ranking_with_identifiers(
                        ranking, corpus, identifiers, limit
                    )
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
            # Exact identifiers/quoted phrases are a high-precision signal and
            # must be able to override a semantically similar decoy that lacks
            # the identifier.
            final_score = min(1.0, final_score + 0.35 * min(1.0, exact_score))
        return final_score, rerank_norm, recency, importance_norm, feedback_score

    def _get_io_executor(self) -> ThreadPoolExecutor:
        with self._executor_lock:
            if self._io_executor is None:
                self._io_executor = ThreadPoolExecutor(
                    max_workers=max(2, self.search_workers),
                    thread_name_prefix="retrieval-vector",
                )
            return self._io_executor

    def _vector_only_search(
        self,
        collection: str,
        query_vector: list[float],
        limit: int,
        final_filters: dict,
        include_payload: bool = True,
    ) -> list[dict]:
        vector_arr = np.array(query_vector) if isinstance(query_vector, list) else query_vector
        if not include_payload:
            try:
                return self.qdrant.search(
                    collection_name=collection,
                    vector=vector_arr,
                    limit=limit,
                    filters=final_filters,
                    with_payload=False,
                )
            except TypeError:
                pass
        return self.qdrant.search(
            collection_name=collection,
            vector=vector_arr,
            limit=limit,
            filters=final_filters,
        )

    def _fuse_collection_rankings(
        self,
        vector_ranking: list[tuple[str, float]],
        bm25_ranking: list[tuple[str, float]],
        search_mode: SearchMode,
        limit: int,
    ) -> list[tuple[str, float]]:
        hybrid = search_mode in (SearchMode.HYBRID, SearchMode.GRAPH_HYBRID)
        if hybrid:
            rankings = [ranking for ranking in (vector_ranking, bm25_ranking) if ranking]
            return reciprocal_rank_fusion(rankings, k=limit, c=self.rrf_k, normalize=True)
        fused = self._fuse_rankings(vector_ranking, bm25_ranking, search_mode, depth=limit)
        if search_mode == SearchMode.KEYWORD_ONLY and bm25_ranking:
            fused = [(i, 1.0 / rank) for rank, (i, _) in enumerate(fused, start=1)]
        return fused

    def _precompute_deferred_lexical(
        self,
        collection: str,
        query: str,
        identifiers: list[str],
        final_filters: dict,
        limit: int,
    ) -> Optional[tuple[list[tuple[str, float]], set[str]]]:
        """Run deferred lexical ranking concurrently with query embedding."""
        store = self._lexical_store
        if store is None:
            return None
        stage_start = time.perf_counter()
        try:
            rows = store.search(
                final_filters["user_id"],
                collection,
                query,
                top_k=limit,
                identifiers=identifiers,
                include_payload=False,
            )
            ranking: list[tuple[str, float]] = []
            exact_ids: set[str] = set()
            for row in rows:
                doc_id = str(row["doc_id"])
                ranking.append((doc_id, float(row["score"])))
                if float(row.get("exact", 0.0) or 0.0) > 0:
                    exact_ids.add(doc_id)
            return ranking, exact_ids
        except Exception as exc:  # noqa: BLE001 - fallback search retries normally
            logger.warning(
                "Deferred lexical precompute failed for %s: %s", collection, exc
            )
            return None
        finally:
            _observe_retrieval_stage("bm25_search", stage_start)

    def _search_collection(
        self,
        collection: str,
        query: str,
        query_vector: Optional[list[float]],
        final_filters: dict,
        search_mode: SearchMode,
        candidate_limit: Optional[int] = None,
        identifiers: Optional[list[str]] = None,
        lexical_query: Optional[str] = None,
        hydrate_limit: Optional[int] = None,
        deferred_lexical_precomputed: Optional[
            tuple[list[tuple[str, float]], set[str]]
        ] = None,
    ) -> list[tuple[str, dict]]:
        """Search a single collection and return candidates."""
        limit = max(1, int(candidate_limit or self.top_k_qdrant))
        lexical_text = lexical_query or query
        vector_results: list[dict] = []
        vector_ranking: list[tuple[str, float]] = []
        needs_vector = (
            search_mode in [SearchMode.HYBRID, SearchMode.VECTOR_ONLY, SearchMode.GRAPH_HYBRID]
            and query_vector is not None
        )
        needs_lexical = search_mode in [
            SearchMode.HYBRID,
            SearchMode.KEYWORD_ONLY,
            SearchMode.GRAPH_HYBRID,
        ]
        # Vector ANN runs synchronously on this collection's worker. Overlapping
        # it with SQLite FTS lookup via extra threads increased tail latency via
        # GIL/HTTP contention; collection-level parallelism (when multiple
        # routed collections are searched) still uses the bounded executor.
        if needs_vector and query_vector is not None:
            stage_start = time.perf_counter()
            try:
                try:
                    vector_results = self._vector_only_search(
                        collection,
                        query_vector,
                        limit,
                        final_filters,
                        self._lexical_store is None,
                    )
                except Exception as exc:  # noqa: BLE001 - degrade to lexical on vector outage
                    logger.warning(
                        "Vector search failed for %s; continuing degraded: %s",
                        collection,
                        exc,
                    )
                    vector_results = []
            finally:
                _observe_retrieval_stage("vector_search", stage_start)
            vector_ranking = [(r["id"], r["score"]) for r in vector_results]

        deferred_lexical = bool(
            deferred_lexical_precomputed is not None
            or (
                self._lexical_store is not None
                and needs_lexical
                and getattr(self._lexical_store, "supports_deferred_search", False)
                and set(final_filters.keys()) <= {"user_id"}
            )
        )
        bm25_ranking: list[tuple[str, float]] = []
        lexical_payload_by_id: dict[str, dict] = {}
        exact_lexical_ids: set[str] = set()
        if needs_lexical and deferred_lexical_precomputed is not None:
            bm25_ranking, exact_lexical_ids = deferred_lexical_precomputed
        elif needs_lexical:
            stage_start = time.perf_counter()
            try:
                if self._lexical_store is not None:
                    if identifiers is None:
                        identifiers = extract_identifiers(query)
                    search_kwargs: dict[str, Any] = {
                        "top_k": limit,
                        "identifiers": identifiers,
                    }
                    if deferred_lexical:
                        search_kwargs["include_payload"] = False
                    lexical_rows = self._lexical_store.search(
                        final_filters["user_id"],
                        collection,
                        lexical_text,
                        **search_kwargs,
                    )
                    for row in lexical_rows:
                        doc_id = str(row["doc_id"])
                        score = float(row["score"])
                        if deferred_lexical:
                            bm25_ranking.append((doc_id, score))
                            if float(row.get("exact", 0.0) or 0.0) > 0:
                                exact_lexical_ids.add(doc_id)
                            continue
                        payload = row.get("payload")
                        if isinstance(payload, dict) and self._matches_filters(payload, final_filters):
                            bm25_ranking.append((doc_id, score))
                            lexical_payload_by_id[doc_id] = payload
                        elif not isinstance(payload, dict):
                            # Snapshot unavailable (legacy/edge mutation); hydrate below.
                            bm25_ranking.append((doc_id, score))
                else:
                    bm25_ranking = self._perform_bm25_search(
                        collection,
                        lexical_text,
                        final_filters["user_id"],
                        top_k=limit,
                        identifiers=identifiers,
                    )
            except Exception as exc:  # noqa: BLE001 - degrade to vector on lexical outage
                logger.warning(
                    "Lexical search failed for %s; continuing degraded: %s",
                    collection,
                    exc,
                )
            _observe_retrieval_stage("bm25_search", stage_start)

        # Hydrate candidates from the persistent lexical snapshot (vector ANN is
        # requested without payloads to cut network/JSON overhead), falling back
        # to one bounded Qdrant get_many only for missing snapshots.
        stage_start = time.perf_counter()
        id_to_result: dict[str, dict] = {}
        fused: list[tuple[str, float]] = []
        if deferred_lexical:
            if not vector_ranking and not bm25_ranking:
                _observe_retrieval_stage("hydrate", stage_start)
                return []
            fused = self._fuse_collection_rankings(
                vector_ranking, bm25_ranking, search_mode, limit
            )
            depth = limit if hydrate_limit is None else max(1, int(hydrate_limit))
            depth = min(limit, depth)
            selected_ids = [doc_id for doc_id, _score in fused[:depth]]
            if exact_lexical_ids:
                selected_set = set(selected_ids)
                for doc_id in sorted(exact_lexical_ids):
                    if doc_id not in selected_set:
                        selected_ids.append(doc_id)
                        selected_set.add(doc_id)
            lexical_snapshot_by_id: dict[str, dict] = {}
            if selected_ids:
                lexical_snapshot_by_id.update(
                    self._lexical_store.get_payload_many(  # type: ignore[union-attr]
                        final_filters["user_id"], collection, selected_ids
                    )
                )
            missing_deferred = [
                doc_id
                for doc_id in selected_ids
                if not isinstance(lexical_snapshot_by_id.get(doc_id), dict)
            ]
            if missing_deferred:
                try:
                    for result in self.qdrant.get_many(collection, missing_deferred):
                        payload = result.get("payload")
                        if isinstance(payload, dict):
                            lexical_snapshot_by_id[str(result["id"])] = payload
                except Exception as exc:  # noqa: BLE001 - keep snapshots already hydrated
                    logger.warning(
                        "Candidate hydration failed for %s; keeping available candidates: %s",
                        collection,
                        exc,
                    )
            for doc_id in selected_ids:
                payload = lexical_snapshot_by_id.get(doc_id)
                if isinstance(payload, dict) and self._matches_filters(
                    payload, final_filters
                ):
                    id_to_result[doc_id] = {
                        "id": doc_id,
                        "payload": payload,
                        "score": 0.0,
                    }
            vector_ranking = [(i, score) for i, score in vector_ranking if i in id_to_result]
            bm25_ranking = [(i, score) for i, score in bm25_ranking if i in id_to_result]
            if not vector_ranking and not bm25_ranking:
                _observe_retrieval_stage("hydrate", stage_start)
                return []
            if len(id_to_result) != len(selected_ids):
                fused = self._fuse_collection_rankings(
                    vector_ranking, bm25_ranking, search_mode, limit
                )
        else:
            lexical_snapshot_by_id = dict(lexical_payload_by_id)
            if self._lexical_store is not None and vector_results:
                vector_ids = [
                    str(r["id"])
                    for r in vector_results
                    if not isinstance(r.get("payload"), dict)
                ]
                if vector_ids:
                    lexical_snapshot_by_id.update(
                        self._lexical_store.get_payload_many(
                            final_filters["user_id"], collection, vector_ids
                        )
                    )
            for result in vector_results:
                payload = result.get("payload")
                if isinstance(payload, dict) and self._matches_filters(payload, final_filters):
                    id_to_result[str(result["id"])] = {**result, "payload": payload}
            for doc_id, payload in lexical_snapshot_by_id.items():
                if doc_id not in id_to_result and self._matches_filters(payload, final_filters):
                    id_to_result[doc_id] = {
                        "id": doc_id,
                        "payload": payload,
                        "score": 0.0,
                    }
            vector_without_payload = [
                str(r["id"])
                for r in vector_results
                if not isinstance(r.get("payload"), dict)
                and str(r["id"]) not in lexical_snapshot_by_id
            ]
            missing = list(
                dict.fromkeys(
                    vector_without_payload
                    + [
                        doc_id
                        for doc_id, _ in bm25_ranking
                        if doc_id not in id_to_result and doc_id not in lexical_snapshot_by_id
                    ]
                )
            )
            if missing:
                try:
                    for result in self.qdrant.get_many(collection, missing):
                        if self._matches_filters(result["payload"], final_filters):
                            id_to_result[result["id"]] = result
                except Exception as exc:  # noqa: BLE001 - keep snapshots already hydrated
                    logger.warning(
                        "Candidate hydration failed for %s; keeping available candidates: %s",
                        collection,
                        exc,
                    )
            vector_ranking = [(i, score) for i, score in vector_ranking if i in id_to_result]
            bm25_ranking = [(i, score) for i, score in bm25_ranking if i in id_to_result]
            if not vector_ranking and not bm25_ranking:
                _observe_retrieval_stage("hydrate", stage_start)
                return []
        _observe_retrieval_stage("hydrate", stage_start)

        stage_start = time.perf_counter()
        if not fused:
            fused = self._fuse_collection_rankings(
                vector_ranking, bm25_ranking, search_mode, limit
            )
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
        lexical_query: Optional[str] = None,
        hydrate_limit: Optional[int] = None,
        deferred_lexical_by_collection: Optional[
            dict[str, Optional[tuple[list[tuple[str, float]], set[str]]]]
        ] = None,
    ) -> list[list[tuple[str, dict]]]:
        """Search collections with a reused bounded executor while preserving order."""
        precomputed = deferred_lexical_by_collection or {}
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
                    lexical_query=lexical_query,
                    hydrate_limit=hydrate_limit,
                    deferred_lexical_precomputed=precomputed.get(collection),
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
                lexical_query,
                hydrate_limit,
                precomputed.get(collection),
            )
            for collection in collections
        ]
        return [future.result() for future in futures]

    def _collection_score_weight(self, collection: str) -> float:
        if collection == self.qdrant.collection_facts:
            return self.facts_collection_weight
        if collection == self.qdrant.collection_prefs:
            return self.prefs_collection_weight
        return 1.0

    def _apply_collection_weights(
        self,
        collection_results: list[list[tuple[str, dict]]],
        collections: list[str],
    ) -> None:
        for collection, candidates in zip(collections, collection_results):
            weight = self._collection_score_weight(collection)
            if abs(weight - 1.0) <= 1e-12:
                continue
            for _doc_id, result in candidates:
                score = result.get("score")
                if isinstance(score, (int, float)):
                    result["score"] = float(score) * weight

    def _profile_budget(
        self, k: int, profile: Optional[str] = None, plan: Optional[Any] = None
    ) -> tuple[int, int, int]:
        """Return (candidate_limit, initial_rerank_cap, escalation_cap).

        Fast is a low-fanout dense/exact path that skips graph/rerank work;
        balanced performs adaptive hybrid retrieval with confidence-gated,
        single-pass reranking; deep keeps the configured quality budgets and
        bounded multihop/graph expansion. A cap of ``0`` means no cap.
        """
        selected = profile if profile in RETRIEVAL_PROFILES else self.profile
        if selected == "automatic":
            selected = "balanced"
        configured_cap = self.rerank_max_candidates
        if selected == "fast":
            candidate_limit = min(self.top_k_qdrant, max(10, k * 4))
            return max(1, candidate_limit), 0, 0
        if selected == "deep":
            cap = configured_cap
            initial = cap if cap > 0 else 0
            return max(1, self.top_k_qdrant), initial, 0
        # balanced: latency/quality default. Rerank at most the profile budget
        # (default 20, capped further by RERANK_MAX_CANDIDATES) with a floor of
        # 3*k (minimum 10) for small k; unreranked candidates remain as
        # backfill after model-scored candidates.
        candidate_limit = max(1, self.top_k_qdrant)
        if self.balanced_rerank_max_candidates > 0:
            cap = self.balanced_rerank_max_candidates
            if configured_cap > 0:
                cap = min(configured_cap, cap)
        else:
            cap = min(configured_cap, 60) if configured_cap > 0 else 0
        if plan is not None and getattr(plan, "requires_deeper_rerank", False):
            deeper_cap = min(configured_cap, 60) if configured_cap > 0 else cap
            cap = max(cap, deeper_cap)
        initial = min(cap, max(10, k * 3)) if cap > 0 else 0
        return candidate_limit, initial, 0

    def _expand_multihop_candidates(
        self,
        all_candidates: list[tuple[str, dict]],
        plan: Any,
        query: str,
        final_filters: dict,
        search_mode: SearchMode,
        collections: list[str],
        candidate_limit: int,
        identifiers: list[str],
        provenance: dict[str, list[str]],
        hydrate_limit: Optional[int] = None,
    ) -> int:
        """Run bounded independent subquery/entity-conditioned searches + RRF fusion.

        Decomposed queries are not merely concatenated into one embedding: each
        bounded variant is embedded/searched independently, candidate rankings
        are fused by RRF, and alias-resolved evidence can trigger a bounded
        second-hop entity-conditioned search. Provenance labels are retained so
        result breakdowns show which sub-queries supported each document.
        """
        if not (
            getattr(plan, "multi_hop", False)
            or (
                self.enable_facet_expansion
                and bool(getattr(plan, "aggregation", False))
            )
        ):
            return 0
        max_variants = max(1, int(self.multi_hop_max_subqueries))
        seen_texts: set[str] = {query.casefold()}
        variants: list[tuple[str, str]] = []

        def _add_variant(label: str, text: str) -> None:
            candidate = " ".join((text or "").split()).strip()
            if not candidate:
                return
            folded = candidate.casefold()
            if folded in seen_texts:
                return
            seen_texts.add(folded)
            variants.append((label, candidate))

        subqueries = [
            part.strip()
            for part in (plan.subqueries[1:] if len(plan.subqueries) > 1 else [])
            if part and part.strip()
        ]
        # Entity + content-focus facets for aggregative multi-evidence
        # questions are opt-in: a full LoCoMo diagnostic with feature enabled by
        # default regressed recall (~-0.5pt) and increased P95 (~+70ms), so the
        # planner records facets but retrieval does not execute them unless the
        # explicit opt-in flag is enabled for controlled experiments.
        facet_variants = (
            [
                str(item)
                for item in (getattr(plan, "facet_queries", None) or [])
                if item
            ][:max_variants]
            if (
                self.enable_facet_expansion
                or (
                    getattr(plan, "comparison", False)
                    and len(getattr(plan, "entities", []) or []) >= 2
                )
            )
            else []
        )
        for index, facet in enumerate(facet_variants):
            _add_variant(
                f"compare_entity:{index + 1}"
                if getattr(plan, "comparison", False)
                and not self.enable_facet_expansion
                else f"facet:{index + 1}",
                facet,
            )
        for index, subquery in enumerate(subqueries[:max_variants]):
            if len(variants) >= max_variants:
                break
            variant_text = subquery
            if (
                self.multi_hop_entity_hop
                and self.multi_hop_temporal_expansion
                and plan.entities
                and getattr(plan, "has_pronouns", False)
                and re.search(
                    r"\b(?:she|he|they|her|his|their|them|him)\b",
                    subquery,
                    re.IGNORECASE,
                )
            ):
                entity = str(plan.entities[0])
                substituted = re.sub(
                    r"\b(?:she|he|they|her|his|their|them|him)\b",
                    entity,
                    subquery,
                    flags=re.IGNORECASE,
                )
                if substituted != subquery:
                    variant_text = substituted
            _add_variant(f"subquery:{index + 1}", variant_text)
            if not self.multi_hop_entity_hop or not plan.entities:
                continue
            lowered = variant_text.casefold()
            matched_entities = [
                entity for entity in plan.entities if entity.casefold() in lowered
            ]
            if not matched_entities and (plan.has_pronouns or index > 0):
                for entity in plan.entities[:2]:
                    _add_variant(
                        f"subquery:{index + 1}+entity:{entity}",
                        f"{variant_text} {entity}",
                    )
                    if len(variants) >= max_variants:
                        break
        # Genuine independent decomposition variants are only issued when the
        # query actually splits into distinct subqueries; comparison queries
        # without decomposition stay on the main hybrid path (avoiding duplicate
        # entity+full-query searches that measured no recall gain but inflated
        # P95). Alias-resolved second-hop searches below can still add bounded
        # entity-conditioned evidence when candidates reveal a fuller name.
        bounded_variants = variants[:max_variants]
        if not bounded_variants:
            self.last_subquery_fusion = {
                "variants": [],
                "arms": 1,
                "new_candidates": 0,
            }
            return 0

        initial_ids = {doc_id for doc_id, _payload in all_candidates}
        payload_by_id: dict[str, dict] = {
            doc_id: payload for doc_id, payload in all_candidates
        }
        main_sorted = sorted(
            all_candidates,
            key=lambda item: float(item[1].get("score", 0.0)),
            reverse=True,
        )
        rankings: list[list[tuple[str, float]]] = [
            [
                (doc_id, float(payload.get("score", 0.0)))
                for doc_id, payload in main_sorted
            ]
        ]
        for doc_id, _payload in main_sorted:
            provenance.setdefault(doc_id, []).append("main")

        new_candidates = 0
        executed: list[str] = []
        variant_max_score: dict[str, float] = {}
        variant_needs_vector = search_mode in (
            SearchMode.HYBRID,
            SearchMode.VECTOR_ONLY,
            SearchMode.GRAPH_HYBRID,
        )
        variant_limit = max(1, min(candidate_limit, max(20, candidate_limit // 2 + 10)))
        variant_hydrate_limit = (
            min(variant_limit, hydrate_limit) if hydrate_limit is not None else variant_limit
        )

        def _batch_embed_variant_texts(
            variant_items: list[tuple[str, str]],
        ) -> Optional[list[Optional[list[float]]]]:
            if not variant_needs_vector or not variant_items:
                return None
            texts = [text for _label, text in variant_items]
            encode_batch = getattr(self.embedder, "encode", None)
            if len(texts) > 1 and callable(encode_batch):
                embed_start = time.perf_counter()
                try:
                    embedded = encode_batch(texts)
                    rows = list(embedded)
                    if len(rows) == len(texts):
                        _observe_retrieval_stage("subquery_embedding", embed_start)
                        return [
                            row.tolist() if hasattr(row, "tolist") else list(row)
                            if row is not None
                            else None
                            for row in rows
                        ]
                except Exception as exc:  # noqa: BLE001 - fall back to single encode
                    logger.debug("Batched subquery embedding failed: %s", exc)
            vectors: list[Optional[list[float]]] = []
            for text in texts:
                embed_start = time.perf_counter()
                try:
                    embedded_single = self.embedder.encode_single(text)
                    vectors.append(
                        embedded_single.tolist() if embedded_single is not None else None
                    )
                except Exception as exc:  # noqa: BLE001 - degrade vector arm
                    logger.warning("Subquery embedding failed; continuing degraded: %s", exc)
                    vectors.append(None)
                finally:
                    _observe_retrieval_stage("subquery_embedding", embed_start)
            return vectors

        def _run_variant(
            label: str,
            text: str,
            *,
            precomputed_vector: Optional[list[float]] = None,
            has_precomputed: bool = False,
        ) -> int:
            nonlocal new_candidates
            vector_for_query: Optional[list[float]] = None
            if variant_needs_vector:
                if has_precomputed:
                    vector_for_query = precomputed_vector
                else:
                    embed_start = time.perf_counter()
                    try:
                        embedded = self.embedder.encode_single(text)
                        vector_for_query = (
                            embedded.tolist() if embedded is not None else None
                        )
                    except Exception as exc:  # noqa: BLE001 - degrade vector arm
                        logger.warning(
                            "Subquery embedding failed; continuing degraded: %s", exc
                        )
                        vector_for_query = None
                    _observe_retrieval_stage("subquery_embedding", embed_start)
            variant_identifiers = extract_identifiers(text) or identifiers
            search_start = time.perf_counter()
            collection_results = self._search_collections(
                collections,
                text,
                vector_for_query,
                final_filters,
                search_mode,
                candidate_limit=variant_limit,
                identifiers=variant_identifiers,
                lexical_query=text,
                hydrate_limit=variant_hydrate_limit,
            )
            self._apply_collection_weights(collection_results, collections)
            _observe_retrieval_stage("subquery_search", search_start)
            found: dict[str, dict] = {}
            for candidates in collection_results:
                for doc_id, payload in candidates:
                    if not is_active_payload(payload.get("payload")):
                        continue
                    found[doc_id] = payload
            ordered_found = sorted(
                found.items(),
                key=lambda item: float(item[1].get("score", 0.0)),
                reverse=True,
            )
            rankings.append(
                [
                    (doc_id, float(payload.get("score", 0.0)))
                    for doc_id, payload in ordered_found
                ]
            )
            for doc_id, payload in ordered_found:
                labels = provenance.setdefault(doc_id, [])
                if label not in labels:
                    labels.append(label)
                raw_variant_score = float(payload.get("score", 0.0))
                variant_max_score[doc_id] = max(
                    variant_max_score.get(doc_id, 0.0), raw_variant_score
                )
                if doc_id not in payload_by_id:
                    payload_by_id[doc_id] = payload
                    all_candidates.append(
                        (doc_id, {**payload, "score": 0.0})
                    )
                    new_candidates += 1
            executed.append(label)
            return len(ordered_found)

        first_hop_vectors = _batch_embed_variant_texts(bounded_variants)
        for index, (label, text) in enumerate(bounded_variants):
            if first_hop_vectors is not None:
                _run_variant(
                    label,
                    text,
                    precomputed_vector=first_hop_vectors[index],
                    has_precomputed=True,
                )
            else:
                _run_variant(label, text)

        # Bounded entity-conditioned second hop using aliases resolved from
        # first-hop evidence (e.g. Caroline -> Caroline Smith).
        alias_variants: list[tuple[str, str]] = []
        if self.multi_hop_entity_hop and plan.entities:
            score_by_id = {
                doc_id: float(payload.get("score", 0.0))
                for doc_id, payload in all_candidates
            }
            ranked_ids = sorted(
                payload_by_id,
                key=lambda doc_id: score_by_id.get(doc_id, 0.0),
                reverse=True,
            )[:40]
            candidate_texts = []
            for doc_id in ranked_ids:
                wrapper = payload_by_id.get(doc_id)
                if not isinstance(wrapper, dict):
                    continue
                inner = (
                    wrapper.get("payload")
                    if isinstance(wrapper.get("payload"), dict)
                    else wrapper
                )
                if isinstance(inner, dict):
                    candidate_texts.append(str(inner.get("text") or ""))
            aliases = resolve_entity_aliases(plan.entities, candidate_texts)
            known_folded = {str(entity).casefold() for entity in plan.entities}
            for entity, canonical in aliases.items():
                folded = str(canonical).casefold()
                if folded in known_folded:
                    continue
                known_folded.add(folded)
                base_query = next(
                    (
                        sub
                        for sub in subqueries
                        if str(entity).casefold() not in sub.casefold()
                    ),
                    subqueries[0] if subqueries else query,
                )
                before = len(variants)
                _add_variant(f"alias:{canonical}", f"{base_query} {canonical}")
                if len(variants) > before:
                    alias_variants.append(variants[-1])
                if len(alias_variants) >= 2:
                    break
        bounded_alias_variants = alias_variants[:2]
        alias_vectors = _batch_embed_variant_texts(bounded_alias_variants)
        for index, (label, text) in enumerate(bounded_alias_variants):
            if alias_vectors is not None:
                _run_variant(
                    label,
                    text,
                    precomputed_vector=alias_vectors[index],
                    has_precomputed=True,
                )
            else:
                _run_variant(label, text)

        # Evidence fusion: normalized RRF over main + independent variant
        # rankings, preserving main score tiers while rewarding consensus.
        fused = reciprocal_rank_fusion(
            rankings,
            k=max(1, int(candidate_limit)),
            c=self.rrf_k,
            normalize=True,
        )
        consensus = {doc_id: float(score) for doc_id, score in fused}
        for index, (doc_id, payload) in enumerate(all_candidates):
            old_score = float(payload.get("score", 0.0))
            consensus_score = consensus.get(doc_id, 0.0)
            if doc_id in initial_ids:
                fused_score = old_score
            else:
                arms_supported = len(provenance.get(doc_id, []))
                fused_score = min(
                    1.0,
                    max(
                        consensus_score,
                        0.85 * variant_max_score.get(doc_id, 0.0),
                    )
                    + 0.04 * max(0, arms_supported - 1),
                )
            payload["score"] = fused_score
            all_candidates[index] = (doc_id, {**payload, "score": fused_score})
        self.last_subquery_fusion = {
            "variants": executed,
            "arms": len(rankings),
            "new_candidates": new_candidates,
            "total_candidates": len(all_candidates),
            "second_hop_aliases": [label for label, _ in alias_variants],
        }
        return new_candidates

    def _resolve_profile(
        self, query: str, profile: Optional[str] = None, plan: Optional[Any] = None
    ) -> str:
        """Resolve requested profile; ``automatic`` selects per-query adaptively.

        Automatic sends comparison/multi-session/multi-hop and temporal/update
        queries to deeper retrieval; exact identifier lookups go to the fast
        dense/identifier path; everything else uses balanced adaptive hybrid.
        """
        selected = profile if profile in RETRIEVAL_PROFILES else self.profile
        if selected != "automatic":
            return selected
        text = (query or "").casefold()
        plan_multi_hop = bool(
            plan is not None
            and (
                getattr(plan, "comparison", False)
                or (
                    getattr(plan, "multi_hop", False)
                    and len(getattr(plan, "subqueries", []) or []) > 1
                )
            )
        )
        if plan_multi_hop or self._is_multi_session_query(query) or any(
            cue in text
            for cue in (
                "when did",
                "how long",
                "how many days",
                "changed from",
                "updated to",
                "latest value",
                "previously",
                "before and after",
            )
        ):
            return "deep"
        if extract_identifiers(query):
            return "fast"
        return "balanced"

    def _expand_session_neighbor_candidates(
        self,
        all_candidates: list[tuple[str, dict]],
        final_filters: dict,
        collections: list[str],
        *,
        anchor_limit: int = 3,
    ) -> int:
        """Hydrate adjacent-turn candidates around top multi-turn session hits.

        Lexical/vector candidate pools can omit an adjacent turn that supplies
        the answer context (e.g. a user/assistant pair or follow-up detail).
        This fetches at most ``2 * anchor_limit`` neighbours from the durable
        lexical store and gives them a decayed inherited candidate score so they
        compete for the existing bounded rerank slots without increasing the
        rerank pair budget. Single-record sessions (session-mode datasets) are
        untouched.
        """
        store = self._lexical_store
        if store is None or not all_candidates or anchor_limit <= 0:
            return 0
        user_id = str(final_filters.get("user_id") or "")
        if not user_id:
            return 0
        existing_ids = {doc_id for doc_id, _ in all_candidates}
        ranked = sorted(
            all_candidates,
            key=lambda item: float(item[1].get("score", 0.0)),
            reverse=True,
        )
        anchors: list[tuple[str, str, float]] = []
        seen_sessions: set[str] = set()
        for doc_id, result in ranked:
            payload = result.get("payload")
            if not isinstance(payload, dict):
                continue
            session_id = payload.get("session_id")
            if not isinstance(session_id, str) or not session_id:
                continue
            if session_id in seen_sessions:
                continue
            seen_sessions.add(session_id)
            anchors.append((doc_id, session_id, float(result.get("score", 0.0))))
            if len(anchors) >= anchor_limit:
                break
        if not anchors:
            return 0
        added = 0
        for anchor_id, session_id, anchor_score in anchors:
            for collection in collections:
                neighbors = store.session_neighbors(
                    user_id,
                    collection,
                    session_id,
                    {anchor_id},
                    radius=1,
                    limit=4,
                )
                if not neighbors:
                    continue
                for row in neighbors:
                    doc_id = str(row["doc_id"])
                    if doc_id in existing_ids:
                        continue
                    payload = row.get("payload")
                    if (
                        not isinstance(payload, dict)
                        or not self._matches_filters(payload, final_filters)
                        or not is_active_payload(payload)
                    ):
                        continue
                    distance = max(1, int(row.get("distance", 1)))
                    inherited = anchor_score * (
                        self.session_neighbor_candidate_weight ** distance
                    )
                    existing_ids.add(doc_id)
                    all_candidates.append(
                        (
                            doc_id,
                            {
                                "id": doc_id,
                                "payload": payload,
                                "score": max(0.0, min(1.0, inherited)),
                            },
                        )
                    )
                    added += 1
                break
        return added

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

    @staticmethod
    def _pre_rerank_features(
        query: str,
        identifiers: list[str],
        ordered: list[tuple[str, str, float]],
    ) -> dict[str, float]:
        if not ordered:
            return {
                name: 0.0
                for name in (
                    "top_score",
                    "margin",
                    "exact_match",
                    "query_coverage",
                    "identifier_presence",
                )
            }
        top_id, top_text, top_score_raw = ordered[0]
        top_score = max(0.0, min(1.0, float(top_score_raw)))
        second_score = max(0.0, min(1.0, float(ordered[1][2]))) if len(ordered) > 1 else 0.0
        margin = max(0.0, min(1.0, top_score - second_score))
        exact_match = exact_identifier_score(identifiers, top_text)
        query_tokens = {
            token for token in re.findall(r"[a-z0-9]+", (query or "").casefold()) if len(token) >= 3
        }
        text_tokens = set(re.findall(r"[a-z0-9]+", (top_text or "").casefold()))
        coverage = len(query_tokens & text_tokens) / len(query_tokens) if query_tokens else 0.0
        return {
            "top_score": round(top_score, 6),
            "margin": round(margin, 6),
            "exact_match": round(float(exact_match), 6),
            "query_coverage": round(float(coverage), 6),
            "identifier_presence": round(min(1.0, len(identifiers) / 3.0), 6),
        }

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
        plan = analyze_query(
            query,
            max_chars=self.query_max_chars,
            max_tokens=self.query_max_tokens,
            include_temporal_chain=self.multi_hop_temporal_expansion,
        )
        query = plan.original
        if not query:
            return []
        effective_profile = self._resolve_profile(query, profile, plan)
        rerank_was_requested = enable_reranking
        routed_collections = self._route_to_collections(query)
        if effective_profile == "fast":
            # Fast path stays on the routed collection for minimum latency.
            primary_collections = routed_collections
            fallback_collections = self._unsearched_collections(query, primary_collections)
        else:
            # Balanced/deep search both typed collections up front: automatic
            # categorization may store factual content in prefs (or preference
            # content in facts), so primary-only routing can systematically miss
            # evidence when the routed collection is non-empty but wrong.
            primary_collections = routed_collections + self._unsearched_collections(
                query, routed_collections
            )
            fallback_collections = []
        empty_check = getattr(self.qdrant, "is_collection_empty", None)
        if callable(empty_check) and (primary_collections or fallback_collections):
            # TTL-cached emptiness check prevents per-query fanout into empty
            # typed collections while still allowing fallback when the routed
            # primary has no data yet.
            primary_collections = [
                collection for collection in primary_collections if not empty_check(collection)
            ]
            fallback_collections = [
                collection
                for collection in self._unsearched_collections(query, primary_collections)
                if not empty_check(collection)
            ]
            if not primary_collections and fallback_collections:
                primary_collections = fallback_collections[:1]
                fallback_collections = self._unsearched_collections(
                    query, primary_collections
                )
            if not primary_collections and not fallback_collections:
                return []
        if effective_profile == "fast":
            # Fast path skips graph and cross-encoder; keep dense retrieval plus
            # exact lexical identifiers for low-latency lookups.
            enable_reranking = False

        base_weights = {**self.weights, **(weight_overrides or {})}
        intent_adjustments = self._intent_detector.detect(query)
        if intent_adjustments:
            effective_weights = {
                key: value * intent_adjustments.get(key, 1.0) for key, value in base_weights.items()
            }
            logger.debug("Intent adjustments for query: %s", intent_adjustments)
        else:
            effective_weights = base_weights
        if plan.knowledge_update:
            effective_weights = {
                **effective_weights,
                "recency": max(float(effective_weights.get("recency", 0.0)), 0.06),
            }

        candidate_limit, initial_rerank, escalation_cap = self._profile_budget(
            k, effective_profile, plan
        )
        # Deferred lexical hydration only materializes the bounded finalist page
        # that can survive global candidate pruning/rerank escalation. When
        # candidate pruning is explicitly disabled, hydrate the full fused page.
        if self.candidate_prune_limit <= 0:
            base_hydrate_limit = candidate_limit
        else:
            base_hydrate_limit = max(
                1,
                int(k),
                int(initial_rerank),
                int(self.candidate_prune_limit),
                int(self.rerank_escalation_max_candidates)
                if self.adaptive_rerank_escalation
                else 0,
            )
        hydrate_limit = min(candidate_limit, base_hydrate_limit)
        identifiers = extract_identifiers(query)

        query_vector = None
        embedding_stage_start: Optional[float] = None
        embedding_future: Any = None
        if search_mode in [SearchMode.HYBRID, SearchMode.VECTOR_ONLY, SearchMode.GRAPH_HYBRID]:
            embedding_stage_start = time.perf_counter()
            embedding_text = (
                plan.lexical_query
                if plan.multi_hop
                and not getattr(plan, "temporal_chain", False)
                and plan.lexical_query
                and plan.lexical_query != query
                else query
            )
            # Overlap query encoding with lexical sync/ranking work below; the
            # vector is awaited only before Qdrant/search-stage consumers need it.
            embedding_future = self._get_io_executor().submit(
                self.embedder.encode_single, embedding_text
            )

        graph_scores: dict[str, float] = {}
        graph_top_k = min(candidate_limit, max(k * 4, 20))
        if (
            search_mode == SearchMode.GRAPH_HYBRID
            and self.graph_retriever is not None
            and effective_profile != "fast"
            and graph_top_k > 0
        ):
            stage_start = time.perf_counter()
            try:
                graph_results = self.graph_retriever.search(
                    query=query,
                    user_id=user_id,
                    top_k=graph_top_k,
                )
                graph_scores = dict(graph_results)
            except Exception as exc:  # noqa: BLE001 - optional graph failure degrades
                logger.warning("Graph retrieval failed; continuing degraded: %s", exc)
                graph_scores = {}
            _observe_retrieval_stage("graph_search", stage_start)

        base_filters = {"user_id": user_id}
        if session_id:
            base_filters["session_id"] = session_id
        final_filters = {**filters, **base_filters} if filters else base_filters

        if self._lexical_store is not None:
            stage_start = time.perf_counter()
            self._sync_persistent_lexical(user_id)
            _observe_retrieval_stage("lexical_sync", stage_start)
        if callable(getattr(self._span_index, "sync_tenant", None)):
            stage_start = time.perf_counter()
            sync_result = self._sync_persistent_spans(user_id)
            _observe_retrieval_stage("span_index_sync", stage_start)
            if observe_span_index_sync_duration is not None:
                try:
                    sync_error = bool(sync_result.get("error")) if isinstance(sync_result, dict) else False
                    focused = sync_result.get("mode") == "off" if isinstance(sync_result, dict) else False
                    observe_span_index_sync_duration(
                        time.perf_counter() - stage_start,
                        "all",
                        "failure" if sync_error else ("skipped" if focused else "success"),
                    )
                except Exception:  # noqa: BLE001
                    pass

        lexical_precomputed: dict[str, Optional[tuple[list[tuple[str, float]], set[str]]]] = {}
        lexical_futures: list[tuple[str, Any]] = []
        needs_lexical_mode = search_mode in (
            SearchMode.HYBRID,
            SearchMode.KEYWORD_ONLY,
            SearchMode.GRAPH_HYBRID,
        )
        if (
            self._lexical_store is not None
            and needs_lexical_mode
            and getattr(self._lexical_store, "supports_deferred_search", False)
            and set(final_filters.keys()) <= {"user_id"}
        ):
            lexical_text_for_search = (
                plan.lexical_query
                if plan.multi_hop and plan.lexical_query
                else query
            )
            io_executor = self._get_io_executor()
            for collection in primary_collections:
                lexical_futures.append(
                    (
                        collection,
                        io_executor.submit(
                            self._precompute_deferred_lexical,
                            collection,
                            lexical_text_for_search,
                            identifiers,
                            final_filters,
                            candidate_limit,
                        ),
                    )
                )

        if embedding_future is not None and embedding_stage_start is not None:
            query_vector = embedding_future.result()
            _observe_retrieval_stage("embedding", embedding_stage_start)

        for collection, future in lexical_futures:
            try:
                lexical_precomputed[collection] = future.result()
            except Exception as exc:  # noqa: BLE001 - fallback search recomputes lexical
                logger.warning("Deferred lexical precompute failed for %s: %s", collection, exc)
                lexical_precomputed[collection] = None

        vector_list: Optional[list[float]] = (
            query_vector.tolist() if query_vector is not None else None
        )
        max_replenish_budget = min(max(self.top_k_qdrant * 4, candidate_limit), 2000)
        all_candidates: list[tuple[str, dict]] = []
        span_hits_by_doc: dict[str, list[dict[str, Any]]] = {}
        subquery_provenance: dict[str, list[str]] = {}
        replenish_rounds = 0
        while True:
            round_hydrate_limit = min(
                candidate_limit,
                base_hydrate_limit * (replenish_rounds + 1),
            )
            collection_results = self._search_collections(
                primary_collections,
                query,
                vector_list,
                final_filters,
                search_mode,
                candidate_limit=candidate_limit,
                identifiers=identifiers,
                lexical_query=(plan.lexical_query if plan.multi_hop and not getattr(plan, "temporal_chain", False) else None),
                hydrate_limit=round_hydrate_limit,
                deferred_lexical_by_collection=(
                    lexical_precomputed if replenish_rounds == 0 else None
                ),
            )
            self._apply_collection_weights(collection_results, primary_collections)
            all_candidates = []
            searched_collections = list(primary_collections)
            for candidates in collection_results:
                all_candidates.extend(
                    candidate
                    for candidate in candidates
                    if is_active_payload(candidate[1]["payload"])
                )
            # Search the secondary collection only when the routed primary was
            # empty or returned only weak/sparse candidates (avoid unconditional
            # dual fanout while retaining fallback when routing is wrong).
            primary_top_score = max(
                (float(candidate[1].get("score", 0.0)) for candidate in all_candidates),
                default=0.0,
            )
            needs_fallback = not all_candidates or (
                len(all_candidates) < k and primary_top_score < 0.2
            )
            if fallback_collections and needs_fallback:
                fallback_results = self._search_collections(
                    fallback_collections,
                    query,
                    vector_list,
                    final_filters,
                    search_mode,
                    candidate_limit=max(candidate_limit, k),
                    identifiers=identifiers,
                    lexical_query=(plan.lexical_query if plan.multi_hop and not getattr(plan, "temporal_chain", False) else None),
                    hydrate_limit=max(hydrate_limit, min(max(candidate_limit, k), base_hydrate_limit)),
                )
                self._apply_collection_weights(fallback_results, fallback_collections)
                searched_collections.extend(fallback_collections)
                for candidates in fallback_results:
                    all_candidates.extend(
                        candidate
                        for candidate in candidates
                        if is_active_payload(candidate[1]["payload"])
                    )

            facet_enabled = bool(
                self.enable_facet_expansion and getattr(plan, "aggregation", False)
            )
            if (
                replenish_rounds == 0
                and effective_profile != "fast"
                and (plan.multi_hop or facet_enabled)
                and (len(plan.subqueries) > 1 or plan.comparison or plan.entities)
            ):
                stage_start = time.perf_counter()
                self._expand_multihop_candidates(
                    all_candidates,
                    plan,
                    query,
                    final_filters,
                    search_mode,
                    searched_collections,
                    candidate_limit,
                    identifiers,
                    subquery_provenance,
                    hydrate_limit=hydrate_limit,
                )
                _observe_retrieval_stage("subquery_fusion", stage_start)

            if (
                self.session_neighbor_candidates
                and self._lexical_store is not None
                and not (
                    max_per_session is not None
                    or self.max_per_session > 0
                    or max_per_type is not None
                    or self.max_per_type > 0
                )
            ):
                stage_start = time.perf_counter()
                self._expand_session_neighbor_candidates(
                    all_candidates,
                    final_filters,
                    searched_collections,
                    anchor_limit=4 if getattr(plan, "multi_hop", False) else 3,
                )
                _observe_retrieval_stage("session_neighbor_expand", stage_start)

            if (
                self._span_index is not None
                and vector_list is not None
                and search_mode in (SearchMode.HYBRID, SearchMode.VECTOR_ONLY)
            ):
                stage_start = time.perf_counter()
                span_hits_by_doc = self._search_span_vector_candidates(
                    all_candidates,
                    vector_list,
                    final_filters,
                    searched_collections,
                    k=k,
                )
                _observe_retrieval_stage("span_vector_search", stage_start)

            if search_mode == SearchMode.GRAPH_HYBRID and graph_scores:
                stage_start = time.perf_counter()
                existing_ids = {candidate[0] for candidate in all_candidates}
                missing_graph_ids = [mid for mid in graph_scores if mid not in existing_ids]
                for collection in searched_collections:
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
                        span_hits_by_doc.pop(doc_id, None)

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
        duplicate_sources_by_doc: dict[str, list[dict[str, Any]]] = {}
        seen_text: dict[str, int] = {}
        for cand in all_candidates:
            text = cand[1]["payload"]["text"]
            norm = " ".join(text.split()).casefold()
            existing_index = seen_text.get(norm)
            if existing_index is not None:
                keep_id, _keep_text, keep_score = rerank_input[existing_index]
                duplicate_ids_by_doc.setdefault(keep_id, []).append(cand[0])
                duplicate_sources_by_doc.setdefault(keep_id, []).append(
                    {
                        "id": cand[0],
                        "session_id": cand[1]["payload"].get("session_id"),
                        "provenance": cand[1]["payload"].get("metadata", {}).get(
                            "provenance"
                        )
                        if isinstance(cand[1]["payload"].get("metadata"), dict)
                        else None,
                    }
                )
                if cand[1]["score"] > keep_score:
                    rerank_input[existing_index] = (cand[0], text, cand[1]["score"])
                    moved = [keep_id, *duplicate_ids_by_doc.pop(keep_id, [])]
                    duplicate_ids_by_doc.setdefault(cand[0], []).extend(moved)
                    keep_payload: dict[str, Any] = next(
                        (
                            candidate[1]["payload"]
                            for candidate in all_candidates
                            if candidate[0] == keep_id
                        ),
                        {},
                    )
                    keep_metadata = keep_payload.get("metadata")
                    moved_sources = [
                        {
                            "id": keep_id,
                            "session_id": keep_payload.get("session_id"),
                            "provenance": keep_metadata.get("provenance")
                            if isinstance(keep_metadata, dict)
                            else None,
                        },
                        *duplicate_sources_by_doc.pop(keep_id, []),
                    ]
                    duplicate_sources_by_doc.setdefault(cand[0], []).extend(moved_sources)
                    seen_text[norm] = existing_index
                continue
            seen_text[norm] = len(rerank_input)
            rerank_input.append((cand[0], text, cand[1]["score"]))

        if observe_retrieval_candidates is not None:
            try:
                observe_retrieval_candidates("fused", len(all_candidates))
                observe_retrieval_candidates("rerank", len(rerank_input))
            except Exception:  # noqa: BLE001
                pass
        requested_reranking = rerank_was_requested
        reranked_by_model: set[str] = set()
        rerank_applied = False
        rerank_calls = 0
        rerank_pairs = 0
        rerank_skipped: Optional[str] = None if requested_reranking else "disabled"
        pre_rerank_confidence: Optional[float] = None
        pre_rerank_features: dict[str, float] = {}
        gate_threshold: Optional[float] = None
        ordered = sorted(
            rerank_input,
            key=lambda item: (
                exact_identifier_score(identifiers, item[1]),
                item[2],
            ),
            reverse=True,
        )
        candidate_prune_dropped = 0
        if self.candidate_prune_limit > 0 and len(ordered) > self.candidate_prune_limit:
            keep_limit = max(
                self.candidate_prune_limit,
                int(k),
                int(initial_rerank),
                int(self.rerank_escalation_max_candidates),
            )
            if len(ordered) > keep_limit:
                candidate_prune_dropped = len(ordered) - keep_limit
                ordered = ordered[:keep_limit]
        feedback_scores_future: Any = None
        feedback_candidate_ids = [doc_id for doc_id, *_ in ordered]
        if self.feedback_manager is not None and feedback_candidate_ids:
            # Overlap the durable bulk feedback read with cross-encoder work.
            feedback_scores_future = self._get_io_executor().submit(
                self._feedback_scores_bulk,
                feedback_candidate_ids,
                user_id,
            )
        if requested_reranking and effective_profile == "fast":
            rerank_skipped = "fast_profile"
        elif requested_reranking and ordered:
            stage_start = time.perf_counter()
            escalated = False
            pre_rerank_features = self._pre_rerank_features(query, identifiers, ordered)
            pre_rerank_confidence = self._calibrator.predict(pre_rerank_features)
            gate_threshold = (
                self.rerank_pre_confidence_threshold
                if self.rerank_pre_confidence_threshold is not None
                else self._calibrator.threshold()
            )
            top_fused_text = max(rerank_input, key=lambda item: item[2])[1]
            fused_top_exact = (
                exact_identifier_score(identifiers, top_fused_text) if identifiers else 0.0
            )
            if self.rerank_gating:
                if (
                    self.rerank_exact_bypass
                    and fused_top_exact >= 1.0
                    and pre_rerank_features.get("exact_match", 0.0) >= 1.0
                    and (pre_rerank_confidence is None or pre_rerank_confidence >= 0.5)
                ):
                    rerank_skipped = "exact_match"
                elif pre_rerank_confidence is not None and pre_rerank_confidence >= gate_threshold:
                    rerank_skipped = "calibrated_confidence"
            if rerank_skipped is None:
                selected_count = initial_rerank if initial_rerank > 0 else len(ordered)
                if self.rerank_max_candidates > 0:
                    selected_count = min(selected_count, self.rerank_max_candidates)
                selected_count = max(1, min(len(ordered), selected_count))
                selected_input = ordered[:selected_count]
                deadline = (
                    time.perf_counter() + self.rerank_deadline_ms / 1000.0
                    if self.rerank_deadline_ms > 0
                    else None
                )
                try:
                    rerank_calls = 1
                    rerank_pairs = len(selected_input)
                    budget_fn = getattr(self.reranker, "rerank_with_budget", None)
                    pair_token_budget = self.rerank_max_pair_tokens
                    if callable(budget_fn):
                        raw_reranked = budget_fn(
                            query,
                            selected_input,
                            top_k=len(selected_input),
                            deadline=deadline,
                            max_pairs=selected_count,
                            max_pair_tokens=pair_token_budget,
                            queue_timeout_ms=self.rerank_queue_timeout_ms,
                        )
                    else:
                        raw_reranked = self.reranker.rerank(
                            query, selected_input, top_k=len(selected_input)
                        )
                    reranked = [tuple(item) for item in raw_reranked]
                    reranked_by_model = {str(item[0]) for item in reranked}
                    # Preserve candidates that were not included in the bounded
                    # cross-encoder batch (or omitted by a partial reranker)
                    # instead of silently dropping the candidate tail. They keep
                    # their fused score and receive zero rerank contribution.
                    reranked_ids = {item[0] for item in reranked}
                    for doc_id, text, score in ordered:
                        if doc_id not in reranked_ids:
                            reranked.append((doc_id, text, score, 0.0))
                            reranked_ids.add(doc_id)
                    escalated = False
                    if (
                        self.adaptive_rerank_escalation
                        and selected_count < len(ordered)
                        and (
                            bool(getattr(plan, "entities", None))
                            or getattr(plan, "multi_hop", False)
                            or getattr(plan, "aggregation", False)
                            or getattr(plan, "comparison", False)
                            or getattr(plan, "has_pronouns", False)
                            or getattr(plan, "knowledge_update", False)
                        )
                        and self._should_escalate_rerank(
                            [tuple(item) for item in reranked if item[0] in reranked_by_model]
                        )
                    ):
                        if deadline is None or time.perf_counter() < deadline:
                            extra_count = min(
                                self.rerank_escalation_candidates,
                                max(
                                    0,
                                    self.rerank_escalation_max_candidates - selected_count,
                                ),
                                len(ordered) - selected_count,
                            )
                            extra_input = ordered[
                                selected_count : selected_count + extra_count
                            ]
                            if extra_input:
                                try:
                                    rerank_calls += 1
                                    rerank_pairs += len(extra_input)
                                    if callable(budget_fn):
                                        raw_extra = budget_fn(
                                            query,
                                            extra_input,
                                            top_k=len(extra_input),
                                            deadline=deadline,
                                            max_pairs=len(extra_input),
                                            max_pair_tokens=pair_token_budget,
                                            queue_timeout_ms=self.rerank_queue_timeout_ms,
                                        )
                                    else:
                                        raw_extra = self.reranker.rerank(
                                            query,
                                            extra_input,
                                            top_k=len(extra_input),
                                        )
                                    extra_scored = {
                                        str(item[0]): tuple(item) for item in raw_extra
                                    }
                                    if extra_scored:
                                        reranked = [
                                            extra_scored.get(item[0], item)
                                            if item[0] in extra_scored
                                            else item
                                            for item in reranked
                                        ]
                                        reranked_by_model.update(extra_scored)
                                        escalated = True
                                except RerankTimeoutError:
                                    # Keep the first bounded pass; escalation is optional.
                                    escalated = False
                    rerank_applied = True
                except RerankTimeoutError:
                    reranked = [(doc_id, text, score, 0.0) for doc_id, text, score in ordered]
                    rerank_skipped = "deadline_timeout"
                requested_reranking = rerank_applied
            _observe_retrieval_stage("rerank", stage_start)
        if not rerank_applied:
            reranked = [(doc_id, text, score, 0.0) for doc_id, text, score in ordered]
            if requested_reranking and rerank_skipped is None:
                rerank_skipped = "disabled"
        if rerank_skipped is not None and record_retrieval_rerank_skipped is not None:
            try:
                record_retrieval_rerank_skipped(rerank_skipped)
            except Exception:  # noqa: BLE001
                pass

        results: list[RetrievalResult] = []
        stage_start = time.perf_counter()
        candidate_map = {candidate[0]: candidate[1]["payload"] for candidate in all_candidates}
        if feedback_scores_future is not None:
            try:
                feedback_scores = feedback_scores_future.result()
            except Exception:  # noqa: BLE001 - faulty feedback degrades scoring
                feedback_scores = self._feedback_scores_bulk(
                    [doc_id for doc_id, *_ in reranked], user_id
                )
        else:
            feedback_scores = self._feedback_scores_bulk(
                [doc_id for doc_id, *_ in reranked], user_id
            )
        entity_aliases: dict[str, str] = {}
        if plan.entities and reranked:
            entity_aliases = resolve_entity_aliases(
                plan.entities,
                [str(item[1]) for item in reranked[:60]],
            )
        canonical_aliases = sorted(
            {canonical.casefold() for canonical in entity_aliases.values() if canonical}
        )
        for doc_id, text, sim_score, rerank_score in reranked:
            payload = candidate_map.get(doc_id)
            if payload is None:
                continue
            exact_score = exact_identifier_score(identifiers, text) if identifiers else 0.0
            is_reranked = doc_id in reranked_by_model
            # Tail candidates preserved after a bounded rerank are backfill
            # only: they must never receive a neutral rerank contribution that
            # lets them outrank model-scored candidates.
            reranking_this_candidate = rerank_applied and is_reranked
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
                reranking_this_candidate,
                doc_id=doc_id,
                graph_score=graph_scores.get(doc_id, 0.0),
                effective_weights=effective_weights,
                exact_score=exact_score,
                feedback_score=feedback_scores.get(doc_id),
            )

            temporal_bonus = 0.0
            scoring_temporal_terms = plan.scoring_temporal_terms
            if scoring_temporal_terms:
                temporal_bonus = 0.02 * temporal_match_score(scoring_temporal_terms, text)
                if temporal_bonus > 0:
                    final_score = min(1.0, final_score + temporal_bonus)
            entity_alias_bonus = 0.0
            if canonical_aliases:
                lowered_text = text.casefold()
                matched_aliases = sum(
                    1 for canonical in canonical_aliases if canonical in lowered_text
                )
                if matched_aliases:
                    entity_alias_bonus = min(0.04, 0.02 * matched_aliases)
                    final_score = min(1.0, final_score + entity_alias_bonus)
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
                hierarchy=payload.get("hierarchy"),
            )

            breakdown: dict[str, Any] = {}
            if enable_score_breakdown:
                breakdown = {
                    "sim": sim_score,
                    "rerank": rerank_norm if reranking_this_candidate else 0.0,
                    "recency": recency,
                    "importance": importance_norm,
                    "feedback": feedback_score,
                    "graph": graph_scores.get(doc_id, 0.0),
                    "exact": exact_score,
                    "final": final_score,
                    "search_mode": search_mode.value,
                    "reranking_enabled": rerank_applied,
                    "reranked": is_reranked,
                    "reranking_requested": requested_reranking or rerank_skipped != "disabled",
                    "rerank_skipped": rerank_skipped,
                    "rerank_calls": rerank_calls,
                    "rerank_pairs": rerank_pairs,
                    "rerank_escalated": bool(locals().get("escalated", False)),
                    "candidate_prune_limit": self.candidate_prune_limit,
                    "candidate_prune_dropped": candidate_prune_dropped,
                    "pre_rerank_confidence": pre_rerank_confidence,
                    "pre_rerank_features": pre_rerank_features,
                    "rerank_gate_threshold": gate_threshold,
                    "intent_adjustments": intent_adjustments,
                    "profile": effective_profile,
                    "query_plan": plan.summary(),
                    "temporal_bonus": temporal_bonus,
                    "entity_aliases": entity_aliases,
                    "entity_alias_bonus": entity_alias_bonus,
                }
                if subquery_provenance.get(doc_id):
                    breakdown["subquery_matches"] = list(
                        dict.fromkeys(subquery_provenance[doc_id])
                    )
                if plan.multi_hop and self.last_subquery_fusion:
                    breakdown["multi_hop_fusion"] = {
                        key: value
                        for key, value in self.last_subquery_fusion.items()
                        if key != "provenance"
                    }
                span_evidence = span_hits_by_doc.get(doc_id)
                if span_evidence:
                    breakdown["span_evidence"] = span_evidence
                if duplicate_ids_by_doc.get(doc_id):
                    breakdown["duplicate_ids"] = sorted(set(duplicate_ids_by_doc[doc_id]))
                    breakdown["duplicate_sources"] = duplicate_sources_by_doc.get(
                        doc_id, []
                    )

            if session_id is None or memory.session_id == session_id:
                results.append(
                    RetrievalResult(memory=memory, score=final_score, breakdown=breakdown)
                )

        _observe_retrieval_stage("scoring", stage_start)

        if rerank_applied:
            # Keep model-reranked candidates in their rerank order first and use
            # the preserved fused tail only as backfill for requested top-k.
            results.sort(
                key=lambda result: (
                    result.memory.id in reranked_by_model,
                    result.score,
                ),
                reverse=True,
            )
        else:
            results.sort(key=lambda result: result.score, reverse=True)

        # Hierarchical session neighbourhood expansion: adjacent turns give
        # question context around an answer turn (e.g. "after the charity
        # race"). Propagate a bounded score bonus from top hits to their
        # adjacent turns in the same session, while preserving rerank tiers.
        explicit_caps = (
            max_per_session is not None
            or self.max_per_session > 0
            or max_per_type is not None
            or self.max_per_type > 0
        )
        if (
            len(results) > 1
            and self.session_neighbor_boost > 0
            and self.session_neighbor_radius > 0
            and not explicit_caps
        ):
            session_groups: dict[str, list[tuple[str, str]]] = {}
            for candidate_id, payload in candidate_map.items():
                sid = payload.get("session_id")
                if not isinstance(sid, str) or not sid:
                    continue
                created = str(payload.get("created_at") or "")
                session_groups.setdefault(sid, []).append((created, candidate_id))
            neighbor_bonus: dict[str, float] = {}
            top_sources = [r for r in results[:5]]
            for parent_rank, parent in enumerate(top_sources):
                sid = parent.memory.session_id
                group = session_groups.get(sid) if sid else None
                if not group or len(group) < 2:
                    continue
                ordered_ids = [
                    doc_id for _created, doc_id in sorted(group, key=lambda item: (item[0], item[1]))
                ]
                try:
                    pos = ordered_ids.index(parent.memory.id)
                except ValueError:
                    continue
                weight = self.session_neighbor_boost if parent_rank < 3 else self.session_neighbor_boost * (2.0 / 3.0)
                for distance in range(1, self.session_neighbor_radius + 1):
                    decay = weight * (self.session_neighbor_decay ** (distance - 1))
                    for neighbor_pos in (pos - distance, pos + distance):
                        if neighbor_pos < 0 or neighbor_pos >= len(ordered_ids):
                            continue
                        neighbor_id = ordered_ids[neighbor_pos]
                        if neighbor_id == parent.memory.id:
                            continue
                        bonus = parent.score * decay
                        if bonus > neighbor_bonus.get(neighbor_id, 0.0):
                            neighbor_bonus[neighbor_id] = bonus
            if neighbor_bonus:
                boosted: list[RetrievalResult] = []
                for result in results:
                    bonus = neighbor_bonus.get(result.memory.id)
                    if bonus is not None:
                        result.score = min(1.0, result.score + bonus)
                        if enable_score_breakdown:
                            result.breakdown["neighbor_boost"] = bonus
                    boosted.append(result)
                results = boosted
                if rerank_applied:
                    results.sort(
                        key=lambda result: (
                            result.memory.id in reranked_by_model,
                            result.score,
                        ),
                        reverse=True,
                    )
                else:
                    results.sort(key=lambda result: result.score, reverse=True)
        final_limit = k if self.top_k_final <= 0 else min(k, self.top_k_final)
        session_cap = self.max_per_session if max_per_session is None else int(max_per_session)
        distinct_sessions = {result.memory.session_id for result in results}
        multi_session_query = self._is_multi_session_query(query) or plan.comparison
        soft_diversify = (
            max_per_session is None
            and self.max_per_session <= 0
            and len(distinct_sessions) > 1
            and multi_session_query
        )
        if soft_diversify:
            # Soft session diversification keeps one best chunk per session by
            # default (or ceil(k/2) for comparison queries) so duplicate chunks
            # do not crowd out other evidence; overflow candidates backfill if
            # there are not enough distinct sessions to fill the result page.
            # Explicit max_per_session overrides (including 0) remain strict.
            session_cap = max(1, (k + 1) // 2)
        type_cap = self.max_per_type if max_per_type is None else int(max_per_type)
        if (
            len(results) > 1
            and all(result.memory.text and result.memory.text.strip() for result in results)
        ):
            # Evidence-aware diversity: preserve ranking tiers while avoiding
            # near-duplicate excerpts and enforcing soft session diversity.
            result_by_id = {result.memory.id: result for result in results}
            ordered_evidence = choose_evidence_aware_order(
                [
                    (result.memory.id, result.memory.text, result.score)
                    for result in results
                ],
                max_per_session=session_cap if session_cap > 0 else 0,
                session_by_id={
                    result.memory.id: result.memory.session_id for result in results
                },
                similarity_threshold=self.evidence_diversity_threshold,
            )
            if len(ordered_evidence) < len(results) and enable_score_breakdown:
                dropped_ids = set(result_by_id) - {
                    doc_id for doc_id, _text, _score in ordered_evidence
                }
                for doc_id in dropped_ids:
                    if doc_id in result_by_id:
                        result_by_id[doc_id].breakdown["dropped_near_duplicate"] = True
            ordered_results = [
                result_by_id[doc_id]
                for doc_id, _text, _score in ordered_evidence
                if doc_id in result_by_id
            ]
            if ordered_results:
                results = ordered_results
        if session_cap > 0 or type_cap > 0:
            diversified: list[RetrievalResult] = []
            overflow: list[RetrievalResult] = []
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
                    overflow.append(result)
                    continue
                if type_cap > 0 and type_counts.get(type_key, 0) >= type_cap:
                    continue
                diversified.append(result)
                session_counts[session_key] = session_counts.get(session_key, 0) + 1
                type_counts[type_key] = type_counts.get(type_key, 0) + 1
            if soft_diversify and len(diversified) < final_limit:
                for result in overflow:
                    if len(diversified) >= final_limit:
                        break
                    type_key = (
                        result.memory.type.value
                        if hasattr(result.memory.type, "value")
                        else str(result.memory.type)
                    )
                    if type_cap > 0 and type_counts.get(type_key, 0) >= type_cap:
                        continue
                    diversified.append(result)
                    type_counts[type_key] = type_counts.get(type_key, 0) + 1
            results = diversified
        results = results[:final_limit]
        if self.excerpt_max_chars > 0 and results:
            results = self._apply_result_excerpts(
                results,
                query,
                candidate_map,
                enable_score_breakdown=enable_score_breakdown,
                span_hits_by_doc=span_hits_by_doc,
            )
        return results

    def _result_excerpt_budget(
        self, result_index: int, *, assistant_intent: bool
    ) -> int:
        """Per-ranked-result excerpt character budget within one query.

        Role-aware message packing leaves unused characters inside the
        configured per-result budget, so bounded reallocation to the highest
        ranked results recovers long answer turns without raising the global
        context budget. Adaptive expansion is only applied for normal-sized
        configured budgets (default 1800) so tiny test/assembly budgets remain
        strict per-result caps.
        """
        base = max(0, int(self.excerpt_max_chars))
        if base < 1200:
            return base
        rank = result_index + 1
        if rank > 5:
            # Keep the configured context budget focused on the top-ranked
            # result page: deep-tail excerpts stay compact while top evidence
            # can claim long answer turns (default context mean <= 4096).
            return min(base, 600)
        if assistant_intent:
            if rank == 1:
                return max(base, 6000)
            if rank == 2:
                return max(base, 3600)
            return base
        if rank == 1:
            return max(base, 4200)
        if rank == 2:
            return max(base, 2100)
        return base

    def _apply_result_excerpts(
        self,
        results: list[RetrievalResult],
        query: str,
        candidate_map: dict[str, dict[str, Any]],
        *,
        enable_score_breakdown: bool = True,
        span_hits_by_doc: Optional[dict[str, list[dict[str, Any]]]] = None,
    ) -> list[RetrievalResult]:
        """Bound final returned text with canonical or deterministic span excerpts.

        Lexical snapshots intentionally omit the derived hierarchy descriptor so
        candidate hydration stays small. If a returned long memory already has a
        validated hierarchy (direct Qdrant payload path), it is used; otherwise
        deterministic character spans are rebuilt from the raw text using the
        same canonical range builder, avoiding a per-query hierarchy payload
        fetch. Full stored descriptors remain available via
        ``get_memory_hierarchy``/backfill.
        """
        if not any(
            len(result.memory.text) > self.excerpt_max_chars for result in results
        ):
            return results
        from hippocampai.hierarchy import (
            _assistant_recall_intent,
            select_hierarchy_excerpt,
            select_text_hierarchy_excerpt,
        )

        assistant_intent = _assistant_recall_intent(query)
        for result_index, result in enumerate(results):
            text = result.memory.text
            max_chars = self._result_excerpt_budget(
                result_index, assistant_intent=assistant_intent
            )
            # Leave short non-selected-result memories untouched; only long
            # session texts are excerpted or compacted.
            if len(text) <= (
                max_chars if result_index < 5 else self.excerpt_max_chars
            ):
                continue
            payload = candidate_map.get(result.memory.id) or {
                "id": result.memory.id,
                "text": text,
                "session_id": result.memory.session_id,
                "hierarchy": result.memory.hierarchy,
            }
            if not payload.get("hierarchy") and isinstance(result.memory.hierarchy, dict):
                payload = {**payload, "hierarchy": result.memory.hierarchy}
            preferred_span_ids: list[str] = []
            preferred_span_ranges: list[dict[str, Any]] = []
            if span_hits_by_doc:
                for span in span_hits_by_doc.get(result.memory.id, [])[
                    : self.span_query_max_spans_per_parent
                ]:
                    if span.get("span_id"):
                        preferred_span_ids.append(str(span["span_id"]))
                    start = span.get("char_start")
                    end = span.get("char_end")
                    if (
                        not isinstance(start, int)
                        or not isinstance(end, int)
                        or start < 0
                        or end <= start
                        or end > len(text)
                    ):
                        continue
                    expected_hash = span.get("text_sha256")
                    if expected_hash and (
                        hashlib.sha256(text[start:end].encode("utf-8")).hexdigest()
                        != str(expected_hash)
                    ):
                        continue
                    preferred_span_ranges.append(
                        {
                            "span_id": str(span.get("span_id") or ""),
                            "char_start": start,
                            "char_end": end,
                            "text_sha256": expected_hash,
                            "parent_version": span.get("parent_version"),
                            "parent_text_sha256": span.get("parent_text_sha256"),
                        }
                    )
            selection = None
            if isinstance(payload.get("hierarchy"), dict):
                selection = select_hierarchy_excerpt(
                    payload,
                    query,
                    max_chars,
                    preferred_span_ids=preferred_span_ids or None,
                    preferred_span_ranges=preferred_span_ranges or None,
                )
            if selection is not None:
                display_text, hierarchy_excerpt = selection
            else:
                rebuilt = select_text_hierarchy_excerpt(
                    result.memory.id,
                    text,
                    query,
                    max_chars,
                    user_id=result.memory.user_id,
                    session_id=result.memory.session_id,
                    preferred_span_ids=preferred_span_ids or None,
                    preferred_span_ranges=preferred_span_ranges or None,
                )
                if rebuilt is not None:
                    display_text, hierarchy_excerpt = rebuilt
                else:
                    display_text = Reranker._truncate_for_query(
                        query, text, max_chars
                    )
                    hierarchy_excerpt = {"fallback": "query_window_no_hierarchy"}
            result.memory.text = display_text
            if isinstance(payload.get("hierarchy"), dict):
                result.memory.hierarchy = payload["hierarchy"]
            if hasattr(result.memory, "calculate_size_metrics"):
                result.memory.calculate_size_metrics()
            if enable_score_breakdown:
                result.breakdown["excerpted"] = True
                result.breakdown["original_text_chars"] = len(text)
                result.breakdown["hierarchy_excerpt"] = hierarchy_excerpt
        return results
