"""Tiered storage manager for memory lifecycle."""

import hashlib
import logging
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Optional

from hippocampai.tiered.models import (
    CompressedMemory,
    MigrationStats,
    StorageTier,
    TierConfig,
    TierStats,
)

if TYPE_CHECKING:
    from hippocampai.client import MemoryClient
    from hippocampai.models.memory import Memory

logger = logging.getLogger(__name__)


class TieredStorageManager:
    """Manages tiered storage for memory optimization.

    Automatically migrates memories between tiers based on access
    patterns and age, applying compression to reduce storage costs.

    Example:
        >>> manager = TieredStorageManager(client)
        >>> stats = manager.migrate_tiers(user_id="alice")
        >>> print(f"Saved {stats.bytes_saved} bytes")
    """

    def __init__(
        self,
        client: "MemoryClient",
        config: Optional[TierConfig] = None,
    ):
        self.client = client
        self.config = config or TierConfig()
        self._compressed_store: dict[str, CompressedMemory] = {}

    def configure_tiers(
        self,
        hot_days: int = 30,
        warm_days: int = 90,
        cold_days: int = 365,
    ) -> None:
        """Configure tier transition thresholds."""
        self.config.hot_to_warm_days = hot_days
        self.config.warm_to_cold_days = warm_days
        self.config.cold_to_frozen_days = cold_days

    def get_tier(self, memory: "Memory") -> StorageTier:
        """Determine current tier for a memory."""
        # Check if already compressed
        tier_meta = memory.metadata.get("storage_tier")
        if tier_meta:
            return StorageTier(tier_meta)

        # Calculate based on last access
        days_since_access = (datetime.now(timezone.utc) - self._last_access(memory)).days

        if days_since_access < self.config.hot_to_warm_days:
            return StorageTier.HOT
        elif days_since_access < self.config.warm_to_cold_days:
            return StorageTier.WARM
        elif days_since_access < self.config.cold_to_frozen_days:
            return StorageTier.COLD
        else:
            return StorageTier.FROZEN

    def migrate_tiers(self, user_id: str) -> MigrationStats:
        """Migrate memories between tiers based on access patterns.

        This assigns and persists each memory's tier. It is not storage
        compaction: the original text is kept, because there is no durable
        archive to restore it from yet, so a demotion records the tier without
        reducing the stored size.

        Args:
            user_id: User ID to migrate

        Returns:
            Migration statistics
        """
        start_time = time.time()
        stats = MigrationStats()

        try:
            memories = self.client.get_memories(user_id, limit=100000)

            # StorageTier enum values are names ("hot"/"warm"/...), so
            # lexicographic string comparison would treat "frozen" < "hot"
            # as a promotion. Compare explicit lifecycle order instead.
            tier_rank = {
                StorageTier.HOT: 0,
                StorageTier.WARM: 1,
                StorageTier.COLD: 2,
                StorageTier.FROZEN: 3,
            }
            for memory in memories:
                try:
                    current_tier = self._stored_tier(memory)
                    target_tier = self._calculate_target_tier(memory)
                except Exception as e:
                    # One memory with a bad tier value or timestamp should not
                    # stop the rest of the user's memories from migrating.
                    stats.errors.append(f"Tier {memory.id}: {e}")
                    continue

                if tier_rank[target_tier] > tier_rank[current_tier]:
                    # Demote to colder tier. The listed memory can miss the
                    # access time that track_memory_access() keeps on the stored
                    # record, so check that before moving a memory someone has
                    # just used.
                    try:
                        recent = self._stored_last_accessed_at(memory)
                        if recent is not None:
                            target_tier = self._calculate_target_tier(memory, last_access=recent)
                    except Exception as e:
                        stats.errors.append(f"Tier {memory.id}: {e}")
                        continue
                    if tier_rank[target_tier] <= tier_rank[current_tier]:
                        continue
                    try:
                        self._demote_memory(memory, target_tier)
                    except Exception as e:
                        stats.errors.append(f"Demote {memory.id}: {e}")
                        continue
                    # Count every boundary the memory crossed, so HOT -> COLD
                    # adds to both hot_to_warm and warm_to_cold.
                    start, end = tier_rank[current_tier], tier_rank[target_tier]
                    if start < 1 <= end:
                        stats.hot_to_warm += 1
                    if start < 2 <= end:
                        stats.warm_to_cold += 1
                    if start < 3 <= end:
                        stats.cold_to_frozen += 1

                elif tier_rank[target_tier] < tier_rank[current_tier]:
                    # Promote to hotter tier (due to recent access)
                    try:
                        self._promote_memory(memory, target_tier)
                        stats.promoted += 1
                    except Exception as e:
                        stats.errors.append(f"Promote {memory.id}: {e}")

        except Exception as e:
            stats.errors.append(f"Migration failed: {e}")
            logger.error(f"Tier migration failed: {e}")

        stats.duration_seconds = time.time() - start_time
        logger.info(
            f"Tier migration complete: {stats.hot_to_warm} to warm, "
            f"{stats.warm_to_cold} to cold, {stats.promoted} promoted"
        )
        return stats

    @staticmethod
    def _as_utc(value: Any) -> Optional[datetime]:
        """Parse an access timestamp into an aware UTC datetime."""
        if not value:
            return None
        if isinstance(value, str):
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if not isinstance(value, datetime):
            return None
        if value.tzinfo is None:
            # Timestamps written without an offset are UTC in this codebase;
            # comparing a naive one with an aware "now" raises TypeError.
            value = value.replace(tzinfo=timezone.utc)
        return value

    def _last_access(self, memory: "Memory") -> datetime:
        """Most recent access time known for the memory, as aware UTC.

        Uses the newest recorded access (``metadata["last_accessed"]`` or a
        top-level ``last_accessed_at``, which ``track_memory_access()``
        writes), and ``updated_at`` only when neither is recorded.
        """
        accesses = [
            a
            for a in (
                self._as_utc(memory.metadata.get("last_accessed")),
                self._as_utc(getattr(memory, "last_accessed_at", None)),
            )
            if a is not None
        ]
        if accesses:
            return max(accesses)
        return self._as_utc(memory.updated_at) or datetime.now(timezone.utc)

    def _stored_last_accessed_at(self, memory: "Memory") -> Optional[datetime]:
        """``last_accessed_at`` from the stored record, if the client has one.

        ``track_memory_access()`` writes ``last_accessed_at`` at the top level
        of the stored payload, but the ``Memory`` model has no such field, so
        memories from ``get_memories()`` don't carry it.
        """
        qdrant = getattr(self.client, "qdrant", None)
        config = getattr(self.client, "config", None)
        if qdrant is None or config is None:
            return None
        try:
            collection = memory.collection_name(config.collection_facts, config.collection_prefs)
            data = qdrant.get(collection, memory.id)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Could not read stored access time for {memory.id}: {e}")
            return None
        payload = (data or {}).get("payload") or {}
        return self._as_utc(payload.get("last_accessed_at"))

    @staticmethod
    def _stored_tier(memory: "Memory") -> StorageTier:
        """Tier a memory is actually stored in.

        A memory that has never been migrated carries no ``storage_tier`` and
        still holds its full text, so it is in the hot tier. ``get_tier``
        estimates a tier from age for such memories, which is fine for
        reporting but can't be the starting point for a migration: the target
        tier is computed from the same age minus a retention bonus, so it is
        never colder than that estimate and untagged memories would never be
        demoted.
        """
        tier_meta = memory.metadata.get("storage_tier")
        return StorageTier(tier_meta) if tier_meta else StorageTier.HOT

    def _calculate_target_tier(
        self, memory: "Memory", last_access: Optional[datetime] = None
    ) -> StorageTier:
        """Calculate target tier based on access patterns."""
        # High importance memories stay hot longer
        importance_factor = memory.importance / 10.0

        # Frequently accessed memories stay hot
        access_count = memory.access_count or 0
        access_factor = min(1.0, access_count / 100)

        # Combine factors
        retention_bonus = int((importance_factor + access_factor) * 30)

        now = datetime.now(timezone.utc)
        accessed = self._last_access(memory)
        if last_access is not None and last_access > accessed:
            accessed = last_access
        days_since_access = (now - accessed).days - retention_bonus

        if days_since_access < self.config.hot_to_warm_days:
            return StorageTier.HOT
        elif days_since_access < self.config.warm_to_cold_days:
            return StorageTier.WARM
        elif days_since_access < self.config.cold_to_frozen_days:
            return StorageTier.COLD
        else:
            return StorageTier.FROZEN

    def _demote_memory(self, memory: "Memory", target_tier: StorageTier) -> None:
        """Demote memory to colder tier with compression."""
        # Compress based on target tier
        if target_tier == StorageTier.WARM:
            compressed_text = self._compress_warm(memory)
        elif target_tier == StorageTier.COLD:
            compressed_text = self._compress_cold(memory)
        else:
            compressed_text = self._compress_frozen(memory)

        # An earlier compression (apply_compression_recommendation) may have
        # shortened the text already and recorded the real original length.
        original_length = int(memory.metadata.get("original_length") or len(memory.text))

        # Store compressed version
        compressed = CompressedMemory(
            id=f"compressed_{memory.id}",
            original_id=memory.id,
            user_id=memory.user_id,
            tier=target_tier,
            summary=compressed_text,
            original_length=original_length,
            compressed_length=len(compressed_text),
            compression_ratio=len(compressed_text) / max(1, original_length),
            memory_type=memory.type.value if hasattr(memory.type, "value") else str(memory.type),
            importance=memory.importance,
            tags=memory.tags,
            created_at=memory.created_at.isoformat(),
            last_accessed=datetime.now(timezone.utc).isoformat(),
            access_count=memory.access_count or 0,
            original_hash=hashlib.sha256(memory.text.encode()).hexdigest(),
        )

        self._compressed_store[memory.id] = compressed

        # Keep demotion metadata-only until a durable original-text archive /
        # restore path exists. Overwriting stored text with a lossy summary here
        # would irreversibly discard memory content because _compressed_store is
        # process-local and restore_memory() is not yet backed by durable state.
        # Send only the keys this step sets: update_memory merges them into
        # the stored metadata, so metadata changed since get_memories() isn't
        # overwritten with the copy read at the start of the run. Keep an
        # original_length that an earlier compression already recorded.
        tier_metadata: dict[str, Any] = {
            "storage_tier": target_tier.value,
            "compressed": True,
            "compressed_preview_available": True,
        }
        if "original_length" not in memory.metadata:
            tier_metadata["original_length"] = len(memory.text)
        self._update_tier_metadata(memory.id, tier_metadata)

    def _promote_memory(self, memory: "Memory", target_tier: StorageTier) -> None:
        """Promote memory to hotter tier, restoring if needed."""
        # Check if we have original (for future restoration support)
        _ = self._compressed_store.get(memory.id)

        # Update tier metadata
        self._update_tier_metadata(
            memory.id,
            {
                "storage_tier": target_tier.value,
                "promoted_at": datetime.now(timezone.utc).isoformat(),
            },
        )

    def _update_tier_metadata(self, memory_id: str, metadata: dict[str, Any]) -> None:
        """Write tier metadata and fail loudly if the update didn't happen.

        ``update_memory()`` returns None on failure unless ``raise_on_error``
        is set, and a silent None would be counted as a successful move.
        """
        updated = self.client.update_memory(
            memory_id=memory_id, metadata=metadata, raise_on_error=True
        )
        if updated is None:
            raise LookupError(f"Memory {memory_id} was not updated")

    def _compress_warm(self, memory: "Memory") -> str:
        """Light compression for warm tier."""
        text: str = memory.text
        # Truncate very long memories
        if len(text) > 500:
            return text[:500] + "..."
        return text

    def _compress_cold(self, memory: "Memory") -> str:
        """Heavy compression for cold tier using LLM summarization."""
        if self.client.llm:
            try:
                prompt = f"Summarize this memory in 1-2 sentences:\n\n{memory.text[:1000]}"
                summary: str = self.client.llm.generate(prompt, max_tokens=100)
                return summary.strip()
            except Exception as e:
                logger.warning(f"LLM summarization failed: {e}")

        # Fallback: extract key sentences
        sentences = memory.text.split(". ")
        if len(sentences) > 2:
            return ". ".join(sentences[:2]) + "."
        result: str = memory.text[:200]
        return result

    def _compress_frozen(self, memory: "Memory") -> str:
        """Minimal compression for frozen tier."""
        # Just keep type and key metadata
        return f"[{memory.type}] {memory.text[:100]}..."

    def get_tier_stats(self, user_id: str) -> dict[StorageTier, TierStats]:
        """Get statistics for each tier.

        Each tier's ``stored_count`` and ``estimated_count`` say how many of its
        memories have a persisted tier and how many are only placed there by
        age. ``storage_bytes`` is the text as stored now, not a saving; see
        :class:`TierStats`.
        """
        stats = {tier: TierStats(tier=tier) for tier in StorageTier}

        memories = self.client.get_memories(user_id, limit=100000)
        for memory in memories:
            tier = self.get_tier(memory)
            stats[tier].memory_count += 1
            if memory.metadata.get("storage_tier"):
                stats[tier].stored_count += 1
            else:
                stats[tier].estimated_count += 1
            stats[tier].storage_bytes += len(memory.text.encode())

            oldest = stats[tier].oldest_memory
            if oldest is None or memory.created_at < oldest:
                stats[tier].oldest_memory = memory.created_at
            newest = stats[tier].newest_memory
            if newest is None or memory.created_at > newest:
                stats[tier].newest_memory = memory.created_at

        return stats

    def restore_memory(self, memory_id: str) -> Optional["Memory"]:
        """Restore a compressed memory to full fidelity.

        Note: Only possible if original was preserved.
        """
        compressed = self._compressed_store.get(memory_id)
        if not compressed or not compressed.can_restore:
            return None

        # Would need to restore from backup/archive
        logger.warning(f"Full restoration not available for {memory_id}")
        return None
