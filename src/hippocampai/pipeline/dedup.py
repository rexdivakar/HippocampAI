"""Memory deduplicator using embeddings + reranker."""

import logging
from typing import Any, Literal, Optional

import numpy as np

from hippocampai.embed.embedder import Embedder
from hippocampai.models.memory import Memory
from hippocampai.retrieval.rerank import Reranker
from hippocampai.vector.qdrant_store import QdrantStore

logger = logging.getLogger(__name__)


def same_memory_identity(memory: Memory, payload: dict[str, Any]) -> bool:
    """Only suppress an exact, active, same-scope memory with matching write attributes.

    Similar embeddings are candidate discovery, not proof of factual equality.
    TTL writes are deliberately retained rather than silently losing a new expiry.
    """
    if payload.get("is_deleted") or payload.get("is_archived"):
        return False
    if memory.expires_at is not None or payload.get("expires_at") is not None:
        return False
    incoming = memory.model_dump(mode="json")
    for field in ("text", "user_id", "type", "session_id", "agent_id", "run_id", "visibility"):
        if incoming.get(field) != payload.get(field):
            return False
    return (
        incoming.get("tags", []) == payload.get("tags", [])
        and incoming.get("metadata", {}) == payload.get("metadata", {})
        and incoming.get("importance") == payload.get("importance")
    )


class MemoryDeduplicator:
    """Deduplicate memories using semantic similarity."""

    def __init__(
        self,
        qdrant_store: QdrantStore,
        embedder: Embedder,
        reranker: Reranker,
        similarity_threshold: float = 0.88,
    ):
        self.qdrant = qdrant_store
        self.embedder = embedder
        self.reranker = reranker
        self.threshold = similarity_threshold

    def check_duplicate(
        self, new_memory: Memory, user_id: str, vector: Optional[np.ndarray] = None
    ) -> tuple[Literal["store", "skip", "update"], list[str]]:
        """Use ANN only to find candidates; suppress exact identity matches only."""
        if new_memory.user_id != user_id:
            raise ValueError("Memory owner must match deduplication scope")
        collection = new_memory.collection_name(
            self.qdrant.collection_facts, self.qdrant.collection_prefs
        )
        if vector is None:
            vector = self.embedder.encode_single(new_memory.text)
        candidates = self.qdrant.search(
            collection_name=collection,
            vector=vector,
            limit=10,
            filters={"user_id": user_id},
        )
        for candidate in candidates:
            payload = candidate.get("payload")
            candidate_id = str(candidate.get("id") or "")
            payload_id = str(payload.get("id") or "") if isinstance(payload, dict) else ""
            if candidate_id == str(new_memory.id) or payload_id == str(new_memory.id):
                continue
            if (
                isinstance(payload, dict)
                and candidate_id
                and same_memory_identity(new_memory, payload)
            ):
                return "skip", [candidate_id]
        return "store", []

    def check_duplicates_batch(
        self, memories: list[Memory], vectors: list[np.ndarray]
    ) -> dict[str, tuple[str, list[str]]]:
        """Batch ANN duplicate lookup grouped by tenant/collection (one call per group)."""
        results: dict[str, tuple[str, list[str]]] = {}
        groups: dict[tuple[str, str], list[tuple[Memory, np.ndarray]]] = {}
        for memory, vector in zip(memories, vectors):
            collection = memory.collection_name(
                self.qdrant.collection_facts, self.qdrant.collection_prefs
            )
            groups.setdefault((memory.user_id, collection), []).append((memory, vector))
        count_filtered = getattr(self.qdrant, "count_filtered", None)
        for (user_id, collection), entries in groups.items():
            if callable(count_filtered):
                try:
                    if count_filtered(collection, {"user_id": user_id}, exact=True) == 0:
                        for memory, _vector in entries:
                            results[memory.id] = ("store", [])
                        continue
                except Exception:  # noqa: BLE001 - fall through to ANN dedup
                    pass
            try:
                candidate_lists = self.qdrant.search_batch(
                    collection_name=collection,
                    vectors=[np.asarray(vec) for _, vec in entries],
                    limit=10,
                    filters={"user_id": user_id},
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Batch duplicate search failed, falling back: %s", exc)
                for memory, vector in entries:
                    results[memory.id] = self.check_duplicate(memory, user_id, vector)
                continue
            for (memory, _vector), candidates in zip(entries, candidate_lists):
                matched: tuple[str, list[str]] = ("store", [])
                for candidate in candidates:
                    payload = candidate.get("payload")
                    candidate_id = str(candidate.get("id") or "")
                    payload_id = (
                        str(payload.get("id") or "") if isinstance(payload, dict) else ""
                    )
                    if candidate_id == str(memory.id) or payload_id == str(memory.id):
                        continue
                    if (
                        isinstance(payload, dict)
                        and candidate_id
                        and same_memory_identity(memory, payload)
                    ):
                        matched = ("skip", [candidate_id])
                        break
                results[memory.id] = matched
        return results
