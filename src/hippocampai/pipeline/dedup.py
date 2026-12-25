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
            if (
                isinstance(payload, dict)
                and candidate.get("id")
                and same_memory_identity(new_memory, payload)
            ):
                return "skip", [candidate["id"]]
        return "store", []
