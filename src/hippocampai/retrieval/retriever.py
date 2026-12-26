"""Hybrid retriever with two-stage ranking."""

from __future__ import annotations

import logging
import time
from threading import RLock
from typing import TYPE_CHECKING, Optional, cast

import numpy as np

from hippocampai.embed.embedder import Embedder
from hippocampai.models.memory import Memory, RetrievalResult, is_active_payload
from hippocampai.models.search import SearchMode
from hippocampai.retrieval.bm25 import BM25Retriever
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

        # BM25 indices: rebuilt from Qdrant on first recall(), then updated
        # incrementally via add_to_corpus() on every remember().
        self.bm25_facts: Optional[BM25Retriever] = None
        self.bm25_prefs: Optional[BM25Retriever] = None
        self.corpus_facts: list[tuple[str, str]] = []  # [(id, text), ...]
        self.corpus_prefs: list[tuple[str, str]] = []
        self._bm25_dirty: bool = False  # True when corpus was appended but BM25 not rebuilt
        # Per-user timestamp of the last rebuild. Used to detect cross-worker
        # staleness: if a Redis-tracked write timestamp is newer than this value
        # the index must be rebuilt before the next search.
        self._bm25_last_rebuild: dict[str, float] = {}
        self._bm25_owner: Optional[str] = None
        self._bm25_lock = RLock()

    def rebuild_bm25(self, user_id: str) -> None:
        """Rebuild BM25 indices for a user."""
        with self._bm25_lock:
            rebuild_started = time.time()
            # Fetch all memories for user
            facts_data = self.qdrant.scroll(
                collection_name=self.qdrant.collection_facts,
                filters={"user_id": user_id},
                limit=10000,
            )
            prefs_data = self.qdrant.scroll(
                collection_name=self.qdrant.collection_prefs,
                filters={"user_id": user_id},
                limit=10000,
            )

            self._bm25_owner = None
            self.corpus_facts = [
                (d["id"], d["payload"]["text"])
                for d in facts_data
                if d["payload"].get("user_id") == user_id and is_active_payload(d["payload"])
            ]
            self.corpus_prefs = [
                (d["id"], d["payload"]["text"])
                for d in prefs_data
                if d["payload"].get("user_id") == user_id and is_active_payload(d["payload"])
            ]

            # Always reset the BM25 index to match the rebuilt corpus.
            # If corpus is empty, set to None so _perform_bm25_search skips it
            # rather than returning stale indices that are out of range.
            if self.corpus_facts:
                self.bm25_facts = BM25Retriever([text for _, text in self.corpus_facts])
            else:
                self.bm25_facts = None
            if self.corpus_prefs:
                self.bm25_prefs = BM25Retriever([text for _, text in self.corpus_prefs])
            else:
                self.bm25_prefs = None

            self._bm25_owner = user_id
            self._bm25_last_rebuild = {user_id: rebuild_started}
            logger.info(
                f"Rebuilt BM25: facts={len(self.corpus_facts)}, prefs={len(self.corpus_prefs)}"
            )
            self._bm25_dirty = False

    def add_to_corpus(
        self, memory_id: str, text: str, collection: str, user_id: Optional[str] = None
    ) -> None:
        """Append a new memory to the BM25 corpus and rebuild the index.

        Called after every successful remember() so that newly stored memories
        are immediately searchable via keyword lookup without requiring a full
        Qdrant scroll on the next recall().

        For owner-scoped calls, only update an index already built for that
        owner. Other owners' writes are picked up from Qdrant on their next
        recall. Legacy unscoped calls are retained for compatibility; candidate
        payload ownership is still verified when retrieving.
        """
        with self._bm25_lock:
            if user_id is not None and user_id != self._bm25_owner:
                # Never append another user's document to the active index.
                return
            if collection == self.qdrant.collection_facts:
                # Avoid duplicate entries (e.g. if the same memory is stored twice)
                if not any(mid == memory_id for mid, _ in self.corpus_facts):
                    self.corpus_facts.append((memory_id, text))
            else:
                if not any(mid == memory_id for mid, _ in self.corpus_prefs):
                    self.corpus_prefs.append((memory_id, text))
            self._reindex_corpus(collection)

    def update_in_corpus(self, memory_id: str, text: str, collection: str) -> None:
        """Replace a memory's text in the BM25 corpus after it changed in Qdrant.

        Does nothing if the memory is not in the corpus, which may hold another user's
        memories or not have been built yet.
        """
        with self._bm25_lock:
            corpus = self._corpus_for(collection)
            for idx, (mid, _) in enumerate(corpus):
                if mid == memory_id:
                    corpus[idx] = (memory_id, text)
                    self._reindex_corpus(collection)
                    return

    def remove_from_corpus(self, memory_ids: list[str], collection: str) -> None:
        """Drop memories from the BM25 corpus after they were deleted from Qdrant."""
        with self._bm25_lock:
            removed = set(memory_ids)
            corpus = self._corpus_for(collection)
            remaining = [entry for entry in corpus if entry[0] not in removed]
            if len(remaining) != len(corpus):
                corpus[:] = remaining
                self._reindex_corpus(collection)

    def _corpus_for(self, collection: str) -> list[tuple[str, str]]:
        if collection == self.qdrant.collection_facts:
            return self.corpus_facts
        return self.corpus_prefs

    def _reindex_corpus(self, collection: str) -> None:
        """Rebuild one collection's BM25 index from its corpus.

        Skipped until the first rebuild_bm25(). After that, a missing index means the
        collection was empty, so it is created here once there is something to index.
        """
        if self._bm25_owner is None and self.bm25_facts is None and self.bm25_prefs is None:
            return
        texts = [text for _, text in self._corpus_for(collection)]
        index = BM25Retriever(texts) if texts else None
        if collection == self.qdrant.collection_facts:
            self.bm25_facts = index
        else:
            self.bm25_prefs = index
        self._bm25_dirty = False  # corpus and index are in sync

    def needs_bm25_rebuild(self, user_id: str, last_write_ts: float = 0.0) -> bool:
        """Return True if the BM25 index for *user_id* must be rebuilt.

        Triggers a rebuild when:
        - The index has never been built for this user (bm25_facts is None).
        - A write timestamp newer than our last rebuild was recorded in Redis,
          meaning another worker ingested a memory that this worker doesn't know
          about yet.

        Args:
            user_id: The user whose index is being checked.
            last_write_ts: Unix timestamp of the most recent write for this user,
                typically read from ``hippocampai:bm25_write_ts:{user_id}`` in Redis.
                Pass 0.0 when Redis is unavailable (falls back to None-check only).
        """
        with self._bm25_lock:
            if self._bm25_owner != user_id:
                return True
            return last_write_ts > self._bm25_last_rebuild.get(user_id, 0.0)

    def _route_to_collections(self, query: str) -> list[str]:
        """Use routing as an ordering hint, not a hard recall boundary."""
        facts, prefs = self.qdrant.collection_facts, self.qdrant.collection_prefs
        return [prefs, facts] if self.router.route(query) == "prefs" else [facts, prefs]

    def _perform_bm25_search(
        self, collection: str, query: str, user_id: str
    ) -> list[tuple[str, float]]:
        """Read the correct user's corpus atomically, even on concurrent recall."""
        with self._bm25_lock:
            if self._bm25_owner != user_id:
                self.rebuild_bm25(user_id)
            if collection == self.qdrant.collection_facts:
                index, corpus = self.bm25_facts, self.corpus_facts
            else:
                index, corpus = self.bm25_prefs, self.corpus_prefs
            if index is None:
                return []
            return [
                (corpus[idx][0], score)
                for idx, score in index.search(query, top_k=self.top_k_qdrant)
            ]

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
    ) -> list[tuple[str, float]]:
        """Fuse rankings based on search mode."""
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
                    reciprocal_rank_fusion(rankings, k=self.rrf_k),
                )
            return []
        if search_mode == SearchMode.HYBRID and vector_ranking and bm25_ranking:
            return cast(
                list[tuple[str, float]],
                reciprocal_rank_fusion([vector_ranking, bm25_ranking], k=self.rrf_k),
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

    def _compute_final_score(
        self,
        payload: dict,
        sim_score: float,
        rerank_score: float,
        enable_reranking: bool,
        doc_id: Optional[str] = None,
        graph_score: float = 0.0,
        effective_weights: Optional[dict[str, float]] = None,
    ) -> tuple[float, float, float, float]:
        """Compute final score and component scores.

        Args:
            effective_weights: Per-query weight overrides (from intent detection).
                               Falls back to self.weights when None.
        """
        importance_norm = payload.get("importance", 5.0) / 10.0
        created_at = parse_iso_datetime(payload["created_at"])
        mem_type = payload.get("type", "fact")
        half_life = self.half_lives.get(mem_type, 30)
        recency = recency_score(created_at, half_life)

        rerank_norm = (rerank_score + 10) / 20
        rerank_norm = max(0, min(1, rerank_norm))

        feedback_score = self._feedback_score(payload, doc_id)

        weights = effective_weights if effective_weights is not None else self.weights
        if not enable_reranking:
            weights = {**weights, "rerank": 0.0}
        final_score = fuse_scores(
            sim=sim_score,
            rerank=rerank_norm,
            recency=recency,
            importance=importance_norm,
            weights=weights,
            graph=graph_score,
            feedback=feedback_score,
        )
        return final_score, rerank_norm, recency, importance_norm

    def _search_collection(
        self,
        collection: str,
        query: str,
        query_vector: Optional[list[float]],
        final_filters: dict,
        search_mode: SearchMode,
    ) -> list[tuple[str, dict]]:
        """Search a single collection and return candidates."""
        # Perform vector search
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
                limit=self.top_k_qdrant,
                filters=final_filters,
            )
            vector_ranking = [(r["id"], r["score"]) for r in vector_results]
            _observe_retrieval_stage("vector_search", stage_start)

        # Perform BM25 search
        bm25_ranking: list[tuple[str, float]] = []
        if search_mode in [SearchMode.HYBRID, SearchMode.KEYWORD_ONLY, SearchMode.GRAPH_HYBRID]:
            stage_start = time.perf_counter()
            bm25_ranking = self._perform_bm25_search(collection, query, final_filters["user_id"])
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

        # Filter before fusion; inaccessible or expired points must not affect rank.
        vector_ranking = [(i, score) for i, score in vector_ranking if i in id_to_result]
        bm25_ranking = [(i, score) for i, score in bm25_ranking if i in id_to_result]
        if not vector_ranking and not bm25_ranking:
            return []

        # Hybrid rank scores must actually reach the final scorer. Raw BM25 and
        # cosine scores are not on a common scale. Normalize RRF by its theoretical
        # maximum; for a single lexical list, use reciprocal rank.
        stage_start = time.perf_counter()
        hybrid = search_mode in (SearchMode.HYBRID, SearchMode.GRAPH_HYBRID)
        if hybrid:
            rankings = [ranking for ranking in (vector_ranking, bm25_ranking) if ranking]
            fused = reciprocal_rank_fusion(rankings, k=self.rrf_k)
            maximum = 2.0 / 61.0
            fused = [(i, score / maximum) for i, score in fused]
        else:
            fused = self._fuse_rankings(vector_ranking, bm25_ranking, search_mode)
            if bm25_ranking and not vector_ranking:
                fused = [(i, 1.0 / rank) for rank, (i, _) in enumerate(fused, start=1)]
        _observe_retrieval_stage("fusion", stage_start)

        return [
            (doc_id, {**id_to_result[doc_id], "score": float(score)})
            for doc_id, score in fused[: self.top_k_qdrant]
            if doc_id in id_to_result
        ]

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
    ) -> list[RetrievalResult]:
        """
        Hybrid retrieval with two-stage ranking.

        Flow:
        1. Route query to collections
        2. BM25 + Vector → RRF → top 200 (or vector-only/keyword-only based on search_mode)
        3. CrossEncoder rerank → top 20 (if enable_reranking=True)
        4. Score fusion → final K

        Args:
            query: Search query
            user_id: User ID
            session_id: Optional session ID
            k: Number of results to return
            filters: Optional filters
            search_mode: Search mode (hybrid, vector_only, keyword_only)
            enable_reranking: Enable cross-encoder reranking
            enable_score_breakdown: Include score breakdown in results
        """
        collections = self._route_to_collections(query)

        # Detect query intent and build effective weights for this query.
        # Intent detection multiplies specific weight components (e.g. recency
        # for temporal queries, importance for preference queries).
        # fuse_scores auto-normalises so the absolute sum does not need to be 1.
        base_weights = {**self.weights, **(weight_overrides or {})}
        intent_adjustments = self._intent_detector.detect(query)
        if intent_adjustments:
            effective_weights = {
                k: v * intent_adjustments.get(k, 1.0) for k, v in base_weights.items()
            }
            logger.debug(f"Intent adjustments for query: {intent_adjustments}")
        else:
            effective_weights = base_weights

        # Embed query (only if needed for vector search)
        query_vector = None
        if search_mode in [SearchMode.HYBRID, SearchMode.VECTOR_ONLY, SearchMode.GRAPH_HYBRID]:
            stage_start = time.perf_counter()
            query_vector = self.embedder.encode_single(query)
            _observe_retrieval_stage("embedding", stage_start)

        # Graph retrieval scores (used for GRAPH_HYBRID score fusion)
        graph_scores: dict[str, float] = {}
        if search_mode == SearchMode.GRAPH_HYBRID and self.graph_retriever is not None:
            stage_start = time.perf_counter()
            graph_results = self.graph_retriever.search(
                query=query,
                user_id=user_id,
                top_k=self.top_k_qdrant,
            )
            graph_scores = dict(graph_results)
            _observe_retrieval_stage("graph_search", stage_start)

        # Construct filters
        base_filters = {"user_id": user_id}
        if session_id:
            base_filters["session_id"] = session_id
        final_filters = {**filters, **base_filters} if filters else base_filters

        # Search all collections
        all_candidates: list[tuple[str, dict]] = []
        for collection in collections:
            vector_list: Optional[list[float]] = (
                query_vector.tolist() if query_vector is not None else None
            )
            candidates = self._search_collection(
                collection, query, vector_list, final_filters, search_mode
            )
            # Expired and archived memories stay in Qdrant until they are purged
            all_candidates.extend(c for c in candidates if is_active_payload(c[1]["payload"]))

        if not all_candidates:
            return []

        # Stage 2: Cross-encoder rerank (if enabled)
        rerank_input = [
            (cand[0], cand[1]["payload"]["text"], cand[1]["score"]) for cand in all_candidates
        ]

        if enable_reranking:
            stage_start = time.perf_counter()
            reranked = self.reranker.rerank(query, rerank_input, top_k=len(rerank_input))
            _observe_retrieval_stage("rerank", stage_start)
        else:
            # Skip reranking, use original scores
            reranked = [(doc_id, text, score, 0.0) for doc_id, text, score in rerank_input]

        # Score fusion uses effective_weights (intent-adjusted) per query
        results = []
        stage_start = time.perf_counter()
        # Build a fast lookup map to avoid O(n²) scan
        candidate_map = {c[0]: c[1]["payload"] for c in all_candidates}
        for doc_id, text, sim_score, rerank_score in reranked:
            payload = candidate_map.get(doc_id)
            if payload is None:
                continue
            final_score, rerank_norm, recency, importance_norm = self._compute_final_score(
                payload,
                sim_score,
                rerank_score,
                enable_reranking,
                doc_id=doc_id,
                graph_score=graph_scores.get(doc_id, 0.0),
                effective_weights=effective_weights,
            )
            feedback_score = self._feedback_score(payload, doc_id)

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

            breakdown = {}
            if enable_score_breakdown:
                breakdown = {
                    "sim": sim_score,
                    "rerank": rerank_norm if enable_reranking else 0.0,
                    "recency": recency,
                    "importance": importance_norm,
                    "feedback": feedback_score,
                    "graph": graph_scores.get(doc_id, 0.0),
                    "final": final_score,
                    "search_mode": search_mode.value,
                    "reranking_enabled": enable_reranking,
                    "intent_adjustments": intent_adjustments,
                }

            if session_id is None or memory.session_id == session_id:
                results.append(
                    RetrievalResult(memory=memory, score=final_score, breakdown=breakdown)
                )

        _observe_retrieval_stage("scoring", stage_start)

        # Sort and apply optional deterministic diversity caps before top k.
        results.sort(key=lambda r: r.score, reverse=True)
        session_cap = self.max_per_session if max_per_session is None else int(max_per_session)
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
        return results[:k]
