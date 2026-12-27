"""Local backend - wrapper for the existing MemoryClient implementation."""

import logging
from datetime import datetime, timezone
from typing import Any, Optional

from hippocampai.backends.base import BaseBackend
from hippocampai.models.memory import Memory, RetrievalResult

logger = logging.getLogger(__name__)


class LocalBackend(BaseBackend):
    """Local backend that wraps the existing MemoryClient implementation."""

    def __init__(self, **kwargs: Any):
        """
        Initialize local backend with MemoryClient.

        Args:
            **kwargs: Arguments passed to MemoryClient constructor
        """
        self._qdrant_url: Optional[str] = kwargs.get("qdrant_url")
        # Import here to avoid circular dependency
        try:
            from hippocampai.client import MemoryClient
        except ImportError as e:
            raise ImportError(
                "Failed to import MemoryClient. Make sure all dependencies are installed.\n"
                "Install with: pip install -e ."
            ) from e

        try:
            self._client = MemoryClient(**kwargs)
            logger.info("Initialized LocalBackend with MemoryClient")

            # Log connection details if available
            if hasattr(self._client, "config"):
                config = self._client.config
                logger.info(f"  Qdrant: {config.qdrant_url}")
                logger.info(f"  Redis: {config.redis_url}")
                logger.info(f"  LLM Provider: {config.llm_provider}")

        except Exception as e:
            error_msg = f"Failed to initialize local backend: {e}\n\n"
            error_msg += "Common issues:\n"
            error_msg += "1. Qdrant not running: docker run -p 6333:6333 qdrant/qdrant\n"
            error_msg += "2. Redis not running: docker run -p 6379:6379 redis:alpine\n"
            error_msg += "3. Ollama not running: docker run -p 11434:11434 ollama/ollama\n"
            error_msg += "4. Missing .env file: Create .env with QDRANT_URL, REDIS_URL, etc.\n"
            error_msg += "5. Start all services: docker-compose up -d\n"

            raise ConnectionError(error_msg) from e

    @property
    def qdrant_url(self) -> str:
        """Get the Qdrant URL from the underlying client config."""
        import os

        # Priority: stored URL > client config > environment > default
        if self._qdrant_url:
            return self._qdrant_url
        if hasattr(self._client, "config") and hasattr(self._client.config, "qdrant_url"):
            return self._client.config.qdrant_url
        return os.getenv("QDRANT_URL", "http://localhost:6333")

    def remember(
        self,
        text: str,
        user_id: str,
        session_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        tags: Optional[list[str]] = None,
        importance: Optional[float] = None,
        expires_at: Optional[datetime] = None,
        extract_entities: bool = False,
        extract_facts: bool = False,
        extract_relationships: bool = False,
        *,
        type: Optional[str] = None,
    ) -> Memory:
        """Store a memory using MemoryClient."""
        # Convert expires_at to ttl_days for MemoryClient
        ttl_days = None
        if expires_at:
            now = datetime.now(expires_at.tzinfo if expires_at.tzinfo else timezone.utc)
            delta = expires_at - now
            ttl_days = max(1, int(delta.total_seconds() / (24 * 3600)))

        # Determine memory type with automatic detection
        memory_type = type

        # Priority 1: Explicit type in metadata
        if memory_type is None and metadata and "type" in metadata and metadata["type"]:
            memory_type = metadata["type"]
            logger.debug(f"Using explicit type from metadata: {memory_type}")
        # Priority 2: Infer from tags
        elif tags:
            type_mapping = {
                "preference": "preference",
                "event": "event",
                "fact": "fact",
                "goal": "goal",
                "habit": "habit",
                "context": "context",
            }
            for tag in tags:
                if tag in type_mapping:
                    memory_type = type_mapping[tag]
                    logger.debug(f"Using type inferred from tag '{tag}': {memory_type}")
                    break

        # Priority 3: Automatic detection from text content (Agentic LLM-based with fallback)
        if not memory_type:
            try:
                # Use agentic classification for multi-step reasoning
                from hippocampai.utils.agentic_classifier import get_agentic_classifier

                agentic_classifier = get_agentic_classifier(use_cache=True)
                result = agentic_classifier.classify_with_details(text)
                memory_type = result.memory_type.value
                logger.info(
                    f"Agentic classification: {memory_type} (confidence: {result.confidence:.2f}, "
                    f"reasoning: {result.reasoning[:50]}...) for text: {text[:50]}..."
                )
            except Exception as e:
                logger.warning(f"Failed to auto-detect memory type: {e}. Using default: fact")
                memory_type = "fact"

        # Filter parameters that MemoryClient.remember() accepts
        memory_kwargs = {
            "text": text,
            "user_id": user_id,
            "session_id": session_id,
            "type": memory_type,  # MemoryClient uses 'type' parameter
            "importance": importance,
            "tags": tags,
            "ttl_days": ttl_days,
        }

        # Remove None values to use MemoryClient defaults
        filtered_kwargs = {k: v for k, v in memory_kwargs.items() if v is not None}

        # Extract required positional args with type casting
        text = str(filtered_kwargs.pop("text"))
        user_id = str(filtered_kwargs.pop("user_id"))

        # Build properly typed kwargs
        kwargs: dict[str, Any] = {}
        if "session_id" in filtered_kwargs:
            kwargs["session_id"] = (
                str(filtered_kwargs["session_id"])
                if filtered_kwargs["session_id"] is not None
                else None
            )
        if "type" in filtered_kwargs:
            kwargs["type"] = str(filtered_kwargs["type"])
        if "importance" in filtered_kwargs:
            importance_val = filtered_kwargs["importance"]
            if isinstance(importance_val, (int, float)) or (
                isinstance(importance_val, str) and importance_val.replace(".", "", 1).isdigit()
            ):
                kwargs["importance"] = float(importance_val) if importance_val is not None else None
        if "tags" in filtered_kwargs and isinstance(filtered_kwargs["tags"], list):
            kwargs["tags"] = [str(tag) for tag in filtered_kwargs["tags"]]
        if "ttl_days" in filtered_kwargs:
            ttl_val = filtered_kwargs["ttl_days"]
            if isinstance(ttl_val, (int, str)) and (
                str(ttl_val).isdigit() if isinstance(ttl_val, str) else True
            ):
                kwargs["ttl_days"] = int(ttl_val) if ttl_val is not None else None

        stored = self._client.remember(text, user_id, **kwargs)
        if stored is None:
            return stored
        updates: dict[str, Any] = {}
        metadata_updates = {key: value for key, value in (metadata or {}).items() if key != "type"}
        if metadata_updates:
            updates["metadata"] = metadata_updates
        if expires_at is not None:
            updates["expires_at"] = expires_at
        if updates:
            updated = self._client.update_memory(stored.id, **updates)
            if updated is not None:
                return updated
        return stored

    def recall(
        self,
        query: str,
        user_id: str,
        session_id: Optional[str] = None,
        limit: int = 10,
        filters: Optional[dict[str, Any]] = None,
        min_score: float = 0.0,
    ) -> list[RetrievalResult]:
        """Retrieve relevant memories using MemoryClient."""
        results: list[RetrievalResult] = self._client.recall(
            query=query,
            user_id=user_id,
            session_id=session_id,
            k=limit,  # MemoryClient uses 'k' parameter instead of 'limit'
            filters=filters,
        )
        return results

    def get_memory(self, memory_id: str) -> Optional[Memory]:
        """Get a memory by ID using MemoryClient."""
        try:
            return self._client.get_memory(memory_id)
        except Exception:
            return None

    def get_memories(
        self,
        user_id: str,
        session_id: Optional[str] = None,
        limit: int = 100,
        filters: Optional[dict[str, Any]] = None,
        min_importance: Optional[float] = None,
        after: Optional[datetime] = None,
        before: Optional[datetime] = None,
        offset: int = 0,
    ) -> list[Memory]:
        """Get memories using MemoryClient."""
        # Build filters for MemoryClient
        client_filters = {}
        if filters:
            client_filters.update(filters)
        if session_id:
            client_filters["session_id"] = session_id
        if min_importance is not None:
            client_filters["min_importance"] = min_importance

        if after is not None:
            client_filters["created_after"] = after
        if before is not None:
            client_filters["created_before"] = before
        memories: list[Memory] = self._client.get_memories_paginated(
            user_id=user_id,
            filters=client_filters,
            limit=limit,
            offset=offset,
        )
        return memories

    def update_memory(
        self,
        memory_id: str,
        text: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        tags: Optional[list[str]] = None,
        importance: Optional[float] = None,
        expires_at: Optional[datetime] = None,
    ) -> Optional[Memory]:
        """Update a memory using MemoryClient."""
        return self._client.update_memory(
            memory_id=memory_id,
            text=text,
            metadata=metadata,
            tags=tags,
            importance=importance,
            expires_at=expires_at,
        )

    def delete_memory(self, memory_id: str) -> bool:
        """Delete a memory using MemoryClient."""
        result: bool = self._client.delete_memory(memory_id)
        return result

    # Additional abstract methods from BaseBackend
    def batch_remember(self, memories: list[dict[str, Any]]) -> list[Memory]:
        """Store multiple memories using the batched engine path.

        Items are grouped by owner/session so each group uses one embedding
        batch, one duplicate ANN batch and one bulk Qdrant upsert while the
        returned list preserves the caller's input order.
        """
        if not memories:
            return []
        groups: dict[tuple[str, Optional[str]], list[tuple[int, dict[str, Any]]]] = {}
        for idx, memory_data in enumerate(memories):
            if "user_id" not in memory_data:
                raise TypeError("batch_remember items require user_id")
            item_user = str(memory_data["user_id"])
            item_session = memory_data.get("session_id")
            groups.setdefault((item_user, item_session), []).append((idx, memory_data))
        ordered: list[Optional[Memory]] = [None] * len(memories)
        for (item_user, item_session), indexed_items in groups.items():
            payloads = []
            for _idx, data in indexed_items:
                item = dict(data)
                item.pop("user_id", None)
                item.pop("session_id", None)
                payloads.append(item)
            created = self._client.add_memories(
                payloads, user_id=item_user, session_id=item_session
            )
            for (idx, _data), memory in zip(indexed_items, created):
                ordered[idx] = memory
        return [memory for memory in ordered if memory is not None]

    def batch_create_memories(self, memories: list[dict[str, Any]]) -> list[Memory]:
        """Store multiple memories via the local engine (alias for batch_remember)."""
        return self.batch_remember(memories)

    def forget_memory(
        self,
        memory_id: str,
        user_id: Optional[str] = None,
        raise_on_error: bool = False,
        purge_snapshots: bool = True,
    ) -> bool:
        """Hard-forget through the canonical staged deletion workflow."""
        return bool(
            self._client.forget_memory(
                memory_id,
                user_id=user_id,
                raise_on_error=raise_on_error,
                purge_snapshots=purge_snapshots,
            )
        )

    def soft_delete_memory(self, memory_id: str, user_id: str) -> bool:
        return bool(self._client.soft_delete_memory(memory_id, user_id))

    def restore_soft_deleted_memory(self, memory_id: str, user_id: str) -> bool:
        return bool(self._client.restore_soft_deleted_memory(memory_id, user_id))

    def retract_memory(self, memory_id: str, user_id: str, reason: str = "retraction") -> bool:
        return bool(self._client.retract_memory(memory_id, user_id, reason))

    def get_batch_status(self, batch_id: str) -> Optional[dict[str, Any]]:
        getter = getattr(self._client, "get_batch_status", None)
        return getter(batch_id) if callable(getter) else None

    def batch_get_memories(self, memory_ids: list[str]) -> list[Memory]:
        """Get multiple memories by IDs."""
        results = []
        for memory_id in memory_ids:
            memory = self.get_memory(memory_id)
            if memory:
                results.append(memory)
        return results

    def batch_delete_memories(self, memory_ids: list[str]) -> bool:
        """Delete multiple memories."""
        try:
            for memory_id in memory_ids:
                self.delete_memory(memory_id)
            return True
        except Exception:
            return False

    def consolidate_memories(
        self, user_id: str, session_id: Optional[str] = None
    ) -> list[dict[str, Any]]:
        """Consolidate related memories."""
        # This would require implementing complex logic, for now return empty list
        return []

    def cleanup_expired_memories(self) -> int:
        """Remove expired memories."""
        # MemoryClient should handle this automatically, return 0 as placeholder
        return 0

    def get_memory_analytics(self, user_id: str) -> dict[str, Any]:
        """Get analytics for user's memories."""
        try:
            analytics: dict[str, Any] = self._client.get_memory_statistics(user_id)
            return analytics
        except Exception:
            return {}
