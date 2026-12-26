"""Async variants of MemoryClient operations.

This module provides asynchronous versions of core memory operations
for use in async applications and frameworks.
"""

import asyncio
import logging
from datetime import datetime
from typing import Any, Optional

from hippocampai.client import MemoryClient
from hippocampai.models.memory import Memory, RetrievalResult

logger = logging.getLogger(__name__)


class AsyncMemoryClient(MemoryClient):
    """Async-enabled MemoryClient with async variants of core operations."""

    async def remember_async(
        self,
        text: str,
        user_id: str,
        session_id: Optional[str] = None,
        type: str = "fact",
        importance: Optional[float] = None,
        tags: Optional[list[str]] = None,
        ttl_days: Optional[int] = None,
    ) -> Memory:
        """Store a memory asynchronously.

        This runs the synchronous remember() method in a thread pool executor
        to avoid blocking the event loop.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.remember(
                text=text,
                user_id=user_id,
                session_id=session_id,
                type=type,
                importance=importance,
                tags=tags,
                ttl_days=ttl_days,
            ),
        )

    async def recall_async(
        self,
        query: str,
        user_id: str,
        session_id: Optional[str] = None,
        k: int = 5,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[RetrievalResult]:
        """Retrieve memories asynchronously."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.recall(
                query=query,
                user_id=user_id,
                session_id=session_id,
                k=k,
                filters=filters,
            ),
        )

    async def update_memory_async(
        self,
        memory_id: str,
        text: Optional[str] = None,
        importance: Optional[float] = None,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        expires_at: Optional[datetime] = None,
    ) -> Optional[Memory]:
        """Update a memory asynchronously."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.update_memory(
                memory_id=memory_id,
                text=text,
                importance=importance,
                tags=tags,
                metadata=metadata,
                expires_at=expires_at,
            ),
        )

    async def delete_memory_async(self, memory_id: str, user_id: Optional[str] = None) -> bool:
        """Delete a memory asynchronously."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: self.delete_memory(memory_id, user_id))

    async def get_memories_async(
        self,
        user_id: str,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 100,
    ) -> list[Memory]:
        """Get memories asynchronously."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: self.get_memories(user_id, filters, limit))

    async def get_memories_paginated_async(
        self,
        user_id: str,
        filters: Optional[dict[str, Any]] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Memory]:
        """Get an offset page of memories asynchronously."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.get_memories_paginated(user_id, filters, limit, offset=offset),
        )

    async def extract_from_conversation_async(
        self, conversation: str, user_id: str, session_id: Optional[str] = None
    ) -> list[Memory]:
        """Extract memories from conversation asynchronously."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.extract_from_conversation(conversation, user_id, session_id),
        )

    async def add_memories_async(
        self,
        memories: list[dict[str, Any]],
        user_id: str,
        session_id: Optional[str] = None,
    ) -> list[Memory]:
        """Batch add memories asynchronously."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, lambda: self.add_memories(memories, user_id, session_id)
        )

    async def delete_memories_async(
        self, memory_ids: list[str], user_id: Optional[str] = None
    ) -> int:
        """Batch delete memories asynchronously."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: self.delete_memories(memory_ids, user_id))

    async def get_memory_statistics_async(self, user_id: str) -> dict[str, Any]:
        """Get memory statistics asynchronously."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: self.get_memory_statistics(user_id))

    async def inject_context_async(
        self,
        prompt: str,
        query: str,
        user_id: str,
        k: int = 5,
        template: str = "default",
    ) -> str:
        """Inject context asynchronously."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.inject_context(prompt, query, user_id, k, template),
        )

    async def get_memory_async(
        self, memory_id: str, raise_on_error: bool = False
    ) -> Optional[Memory]:
        """Get a single memory asynchronously."""
        return await asyncio.to_thread(self.get_memory, memory_id, raise_on_error=raise_on_error)

    async def forget_memory_async(
        self,
        memory_id: str,
        user_id: Optional[str] = None,
        raise_on_error: bool = False,
    ) -> bool:
        """Forget a memory with full derivation invalidation asynchronously."""
        return await asyncio.to_thread(
            self.forget_memory,
            memory_id,
            user_id=user_id,
            raise_on_error=raise_on_error,
        )

    async def assemble_context_async(
        self,
        query: str,
        user_id: str,
        session_id: Optional[str] = None,
        **constraints: Any,
    ) -> Any:
        """Assemble an LLM context pack asynchronously."""
        return await asyncio.to_thread(
            self.assemble_context,
            query=query,
            user_id=user_id,
            session_id=session_id,
            **constraints,
        )

    async def rate_recall_async(
        self,
        memory_id: str,
        user_id: str,
        feedback_type: str,
        query: str = "",
    ) -> dict[str, Any]:
        """Record relevance feedback asynchronously."""
        return await asyncio.to_thread(
            self.rate_recall,
            memory_id=memory_id,
            user_id=user_id,
            feedback_type=feedback_type,
            query=query,
        )

    async def get_memory_history_async(self, memory_id: str) -> list[Any]:
        """Get memory version history asynchronously."""
        return await asyncio.to_thread(self.get_memory_history, memory_id)

    async def rollback_memory_async(self, memory_id: str, version_number: int) -> Optional[Memory]:
        """Rollback a memory to a previous version asynchronously."""
        return await asyncio.to_thread(self.rollback_memory, memory_id, version_number)

    async def preview_consolidation_async(
        self,
        similarity_threshold: float = 0.85,
        user_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Preview consolidation decisions without writes or LLM calls."""
        return await asyncio.to_thread(
            self.preview_consolidation,
            similarity_threshold=similarity_threshold,
            user_id=user_id,
        )

    async def consolidate_all_memories_async(
        self,
        similarity_threshold: float = 0.85,
        dry_run: bool = False,
        user_id: Optional[str] = None,
    ) -> int:
        """Consolidate similar memories asynchronously."""
        return await asyncio.to_thread(
            self.consolidate_all_memories,
            similarity_threshold=similarity_threshold,
            dry_run=dry_run,
            user_id=user_id,
        )

    async def create_retention_policy_async(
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
        """Create a retention policy asynchronously."""
        return await asyncio.to_thread(
            self.create_retention_policy,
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

    async def list_retention_policies_async(
        self, user_id: Optional[str] = None, enabled_only: bool = True
    ) -> list[Any]:
        """List retention policies asynchronously."""
        return await asyncio.to_thread(
            self.list_retention_policies, user_id=user_id, enabled_only=enabled_only
        )

    async def delete_retention_policy_async(self, policy_id: str) -> bool:
        """Delete a retention policy asynchronously."""
        return await asyncio.to_thread(self.delete_retention_policy, policy_id)

    async def apply_retention_policies_async(
        self, user_id: Optional[str] = None, dry_run: bool = False
    ) -> dict[str, Any]:
        """Apply retention policies asynchronously."""
        return await asyncio.to_thread(
            self.apply_retention_policies, user_id=user_id, dry_run=dry_run
        )

    async def get_retention_statistics_async(self) -> dict[str, Any]:
        """Get retention policy statistics asynchronously."""
        return await asyncio.to_thread(self.get_retention_statistics)

    async def quarantine_memory_async(
        self,
        memory_id: str,
        *,
        user_id: Optional[str] = None,
        reason: str = "policy_violation",
        raise_on_error: bool = False,
    ) -> Optional[Memory]:
        """Quarantine a memory (hide from retrieval/listings) asynchronously."""
        return await asyncio.to_thread(
            self.quarantine_memory,
            memory_id,
            user_id=user_id,
            reason=reason,
            raise_on_error=raise_on_error,
        )

    async def release_memory_async(
        self,
        memory_id: str,
        *,
        user_id: Optional[str] = None,
        reason: str = "manual_release",
        raise_on_error: bool = False,
    ) -> Optional[Memory]:
        """Release a quarantined memory asynchronously."""
        return await asyncio.to_thread(
            self.release_memory,
            memory_id,
            user_id=user_id,
            reason=reason,
            raise_on_error=raise_on_error,
        )

    async def evaluate_belief_async(
        self,
        memory_id: str,
        text: str,
        user_id: str,
        confidence: float = 1.0,
        justification_type: str = "direct_observation",
        source_memory_ids: Optional[list[str]] = None,
    ) -> Any:
        """Evaluate a TMS belief asynchronously."""
        return await asyncio.to_thread(
            self.evaluate_belief,
            memory_id=memory_id,
            text=text,
            user_id=user_id,
            confidence=confidence,
            justification_type=justification_type,
            source_memory_ids=source_memory_ids,
        )

    async def get_belief_state_async(self, memory_id: str) -> Any:
        """Get a TMS belief state asynchronously."""
        return await asyncio.to_thread(self.get_belief_state, memory_id)

    async def revise_belief_async(
        self,
        belief_id: str,
        new_state: str,
        reason: str = "",
        triggered_by: Optional[str] = None,
    ) -> Any:
        """Revise a TMS belief state asynchronously."""
        return await asyncio.to_thread(
            self.revise_belief,
            belief_id=belief_id,
            new_state=new_state,
            reason=reason,
            triggered_by=triggered_by,
        )

    async def consistency_status_async(self) -> dict[str, Any]:
        """Get durable mutation coordination status asynchronously."""
        return await asyncio.to_thread(self.consistency_status)

    async def reconcile_pending_mutations_async(self, limit: int = 100) -> dict[str, Any]:
        """Replay pending durable mutations asynchronously."""
        return await asyncio.to_thread(self.reconcile_pending_mutations, limit=limit)

    async def reconcile_orphan_memories_async(
        self, user_id: Optional[str] = None, limit: int = 10000
    ) -> dict[str, Any]:
        """Purge tombstoned Qdrant records asynchronously."""
        return await asyncio.to_thread(self.reconcile_orphan_memories, user_id=user_id, limit=limit)
