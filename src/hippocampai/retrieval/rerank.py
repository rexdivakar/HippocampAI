"""CrossEncoder reranker with caching."""

import hashlib
import logging

from sentence_transformers import CrossEncoder

from hippocampai.utils.cache import get_cache
from hippocampai.utils.model_loading import load_model_local_first

logger = logging.getLogger(__name__)


class Reranker:
    def __init__(
        self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", cache_ttl: int = 86400
    ):
        self.model_name = model_name
        self.model = load_model_local_first(CrossEncoder, model_name)
        self.cache = get_cache(ttl=cache_ttl)
        logger.info(f"Loaded reranker: {model_name}")

    def rerank(
        self, query: str, candidates: list[tuple[str, str, float]], top_k: int = 20
    ) -> list[tuple[str, str, float, float]]:
        """
        Rerank candidates using CrossEncoder.

        Args:
            query: Search query
            candidates: [(id, text, orig_score), ...]
            top_k: Number of top results to return

        Returns:
            [(id, text, orig_score, rerank_score), ...]
        """
        if not candidates:
            return []

        # Scope cache by model and document contents, not only ID. Text edits
        # must invalidate the previous score and models must not share scores.
        query_hash = hashlib.sha256(
            (self.model_name + "\0" + query).encode()
        ).hexdigest()
        cache_keys = [
            f"rerank:{query_hash}:{hashlib.sha256(text.encode()).hexdigest()}"
            for _, text, _ in candidates
        ]
        results = []

        # Try cache first
        cached_scores = {}
        uncached_pairs = []
        uncached_indices = []

        for idx, (_doc_id, text, _orig_score) in enumerate(candidates):
            cache_key = cache_keys[idx]
            cached = self.cache.get(cache_key)
            if cached is not None:
                cached_scores[idx] = cached
            else:
                uncached_pairs.append([query, text])
                uncached_indices.append(idx)

        # Compute uncached scores
        if uncached_pairs:
            scores = self.model.predict(uncached_pairs)
            for i, score in enumerate(scores):
                idx = uncached_indices[i]
                cache_key = cache_keys[idx]
                self.cache.set(cache_key, float(score))
                cached_scores[idx] = float(score)

        # Build results
        for idx, (doc_id, text, orig_score) in enumerate(candidates):
            rerank_score = cached_scores[idx]
            results.append((doc_id, text, orig_score, rerank_score))

        # Sort by rerank score
        results.sort(key=lambda x: x[3], reverse=True)
        return results[:top_k]

    def rerank_single(self, text1: str, text2: str) -> float:
        """
        Compute similarity score between two texts using CrossEncoder.

        Args:
            text1: First text
            text2: Second text

        Returns:
            Similarity score (higher is more similar)
        """
        # Create cache key from both texts
        cache_key = "rerank-single:" + hashlib.sha256(
            repr((self.model_name, text1, text2)).encode()
        ).hexdigest()
        cached = self.cache.get(cache_key)
        if cached is not None:
            return float(cached)

        # Compute score
        score = float(self.model.predict([[text1, text2]])[0])
        self.cache.set(cache_key, score)
        return score
