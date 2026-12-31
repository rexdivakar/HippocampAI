"""Retention policy manager for automatic memory cleanup."""

import inspect
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from hippocampai.consistency.lifecycle_store import LifecycleStateStore
from hippocampai.models.search import RetentionPolicy, accepts_as_of
from hippocampai.vector.qdrant_store import QdrantStore

logger = logging.getLogger(__name__)


class RetentionPolicyManager:
    """Manage retention policies and explainable, cleanup-safe memory deletion."""

    def __init__(
        self,
        qdrant_store: QdrantStore,
        delete_callback: Optional[Callable[[str], bool]] = None,
        state_store: Optional[LifecycleStateStore] = None,
    ):
        """
        Initialize retention policy manager.

        Args:
            qdrant_store: QdrantStore instance for memory operations
            delete_callback: Optional full-deletion callback (e.g. MemoryClient.delete_memory)
                used instead of direct Qdrant deletion so graph/TMS/caches/session derivations
                are invalidated consistently.
            state_store: Optional durable lifecycle state store for policies
        """
        self.qdrant = qdrant_store
        self._delete_callback = delete_callback
        self._state_store = state_store
        self._policies: dict[str, RetentionPolicy] = {}  # policy_id -> RetentionPolicy
        self._user_policies: dict[str, list[str]] = {}  # user_id -> [policy_ids]
        if state_store is not None:
            try:
                for policy_id, data in state_store.list("retention_policy").items():
                    try:
                        policy = RetentionPolicy(**data)
                    except Exception:  # noqa: BLE001
                        logger.warning("Skipping invalid persisted retention policy %s", policy_id)
                        continue
                    self._policies[policy.id] = policy
                    if policy.user_id:
                        self._user_policies.setdefault(policy.user_id, []).append(policy.id)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Could not load persisted retention policies: %s", type(exc).__name__
                )

    def _sync_from_store(self) -> None:
        """Refresh policies from durable state so processes share retention changes."""
        if self._state_store is None:
            return
        try:
            rows = self._state_store.list("retention_policy")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not refresh retention policies: %s", type(exc).__name__)
            return
        policies: dict[str, RetentionPolicy] = {}
        user_policies: dict[str, list[str]] = {}
        for policy_id, data in rows.items():
            try:
                policy = RetentionPolicy(**data)
            except Exception:  # noqa: BLE001
                continue
            policies[policy.id] = policy
            if policy.user_id:
                user_policies.setdefault(policy.user_id, []).append(policy.id)
        self._policies = policies
        self._user_policies = user_policies

    def _persist_policy(self, policy: RetentionPolicy) -> None:
        if self._state_store is None:
            return
        try:
            self._state_store.put(
                "retention_policy",
                policy.id,
                policy.model_dump(mode="json"),
                user_id=policy.user_id,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not persist retention policy %s: %s", policy.id, type(exc).__name__
            )

    def create_policy(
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
    ) -> RetentionPolicy:
        """
        Create a new retention policy.

        Args:
            name: Policy name
            retention_days: Days to retain memories
            user_id: User ID (None = global policy)
            memory_type: Memory type to apply to (None = all types)
            min_importance: Preserve memories with importance >= threshold
            min_access_count: Preserve memories accessed >= N times
            tags_to_preserve: Tags that prevent deletion
            enabled: Whether policy is active

        Returns:
            RetentionPolicy object
        """
        policy = RetentionPolicy(
            name=name,
            user_id=user_id,
            memory_type=memory_type,
            retention_days=retention_days,
            min_importance=min_importance,
            min_access_count=min_access_count,
            min_confidence=min_confidence,
            min_utility_score=min_utility_score,
            min_novelty_score=min_novelty_score,
            tags_to_preserve=tags_to_preserve or [],
            enabled=enabled,
        )

        self._policies[policy.id] = policy

        if user_id:
            if user_id not in self._user_policies:
                self._user_policies[user_id] = []
            self._user_policies[user_id].append(policy.id)

        self._persist_policy(policy)
        logger.info(f"Created retention policy '{name}' (retention: {retention_days} days)")
        return policy

    def get_policy(self, policy_id: str) -> Optional[RetentionPolicy]:
        """Get a policy by ID."""
        self._sync_from_store()
        return self._policies.get(policy_id)

    def get_policies(
        self, user_id: Optional[str] = None, enabled_only: bool = True
    ) -> list[RetentionPolicy]:
        """
        Get all policies, optionally filtered by user.

        Args:
            user_id: User ID to filter by (None = all policies)
            enabled_only: Only return enabled policies

        Returns:
            List of RetentionPolicy objects
        """
        self._sync_from_store()
        if user_id:
            policy_ids = self._user_policies.get(user_id, [])
            policies = [self._policies[pid] for pid in policy_ids if pid in self._policies]
        else:
            policies = list(self._policies.values())

        if enabled_only:
            policies = [p for p in policies if p.enabled]

        return policies

    def update_policy(
        self,
        policy_id: str,
        name: Optional[str] = None,
        retention_days: Optional[int] = None,
        min_importance: Optional[float] = None,
        min_access_count: Optional[int] = None,
        tags_to_preserve: Optional[list[str]] = None,
        min_confidence: Optional[float] = None,
        min_utility_score: Optional[float] = None,
        min_novelty_score: Optional[float] = None,
        enabled: Optional[bool] = None,
    ) -> Optional[RetentionPolicy]:
        """
        Update a retention policy.

        Returns:
            Updated policy or None if not found
        """
        self._sync_from_store()
        policy = self._policies.get(policy_id)
        if not policy:
            return None

        if name is not None:
            policy.name = name
        if retention_days is not None:
            policy.retention_days = retention_days
        if min_importance is not None:
            policy.min_importance = min_importance
        if min_access_count is not None:
            policy.min_access_count = min_access_count
        if min_confidence is not None:
            policy.min_confidence = min_confidence
        if min_utility_score is not None:
            policy.min_utility_score = min_utility_score
        if min_novelty_score is not None:
            policy.min_novelty_score = min_novelty_score
        if tags_to_preserve is not None:
            policy.tags_to_preserve = tags_to_preserve
        if enabled is not None:
            policy.enabled = enabled

        self._persist_policy(policy)
        logger.info(f"Updated retention policy {policy_id}")
        return policy

    def delete_policy(self, policy_id: str) -> bool:
        """
        Delete a retention policy.

        Returns:
            True if deleted, False if not found
        """
        self._sync_from_store()
        policy = self._policies.get(policy_id)
        if not policy:
            return False

        del self._policies[policy_id]

        # Remove from user index
        if policy.user_id and policy.user_id in self._user_policies:
            self._user_policies[policy.user_id] = [
                pid for pid in self._user_policies[policy.user_id] if pid != policy_id
            ]
        if self._state_store is not None:
            try:
                self._state_store.delete("retention_policy", policy_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Could not delete persisted retention policy %s: %s",
                    policy_id,
                    type(exc).__name__,
                )

        logger.info(f"Deleted retention policy {policy_id}")
        return True

    def _scan_policy_memories(
        self, collection: str, filters: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Fetch all policy-scoped memories with paginated fallback."""
        scroll_all = getattr(self.qdrant, "scroll_all", None)
        if callable(scroll_all):
            try:
                rows = scroll_all(
                    collection_name=collection,
                    filters=filters if filters else None,
                    page_size=1000,
                )
                if isinstance(rows, list):
                    return rows
            except Exception as exc:  # noqa: BLE001
                logger.debug("Paginated retention scan fallback for %s: %s", collection, exc)
        return self.qdrant.scroll(
            collection_name=collection,
            filters=filters if filters else None,
            limit=10000,
        )

    def _score_policy_memories(
        self, memories: list[dict[str, Any]], policy: Any
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Attach deterministic utility/novelty scores shared by sync/async paths."""
        from hippocampai.pipeline.quality import MemoryQualityScorer

        scorer = MemoryQualityScorer()
        payloads = [mem.get("payload") or {} for mem in memories]
        texts_by_user_id: dict[str, dict[str, str]] = {}
        for mem, payload in zip(memories, payloads):
            owner = str(payload.get("user_id") or "")
            texts_by_user_id.setdefault(owner, {})[str(mem.get("id"))] = str(
                payload.get("text") or ""
            )
        needs_quality = (
            policy.min_utility_score is not None or policy.min_novelty_score is not None
        )
        scored: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for mem, payload in zip(memories, payloads):
            scored_payload = payload
            if needs_quality:
                metadata = dict(payload.get("metadata") or {})
                owner = str(payload.get("user_id") or "")
                own_id = str(mem.get("id"))
                corpus = [
                    text
                    for other_id, text in texts_by_user_id.get(owner, {}).items()
                    if other_id != own_id and text
                ]
                quality = scorer.score_payload(payload, corpus_texts=corpus)
                metadata["utility_score"] = quality["utility_score"]
                metadata["novelty_score"] = quality["novelty_score"]
                scored_payload = {**payload, "metadata": metadata}
            scored.append((mem, scored_payload))
        return scored

    def apply_policies(
        self, user_id: Optional[str] = None, dry_run: bool = False
    ) -> dict[str, Any]:
        """
        Apply retention policies and delete expired memories.

        Args:
            user_id: Apply policies for specific user (None = all users)
            dry_run: If True, don't delete, just report what would be deleted

        Returns:
            Dictionary with deletion statistics
        """
        policies = self.get_policies(user_id=user_id, enabled_only=True)
        if not policies:
            logger.info("No enabled retention policies to apply")
            return {"deleted": 0, "policies_applied": 0}

        total_deleted = 0
        policies_applied = 0
        deleted_by_policy: dict[str, int] = {}
        decisions: list[dict[str, Any]] = []
        protected_count = 0
        failed_count = 0
        # A real run deletes a memory under the first policy that allows it, so
        # later policies never scan it again. A dry run deletes nothing, so it
        # has to skip those memories itself or it counts them once per policy.
        # Keyed by collection too, because deletes are collection-scoped and the
        # same point id can exist in both collections.
        dry_run_eligible: set[tuple[str, str]] = set()

        for policy in policies:
            logger.info(f"Applying retention policy '{policy.name}'")

            # Determine which collection to scan
            collections = []
            if policy.memory_type:
                # Specific type
                if policy.memory_type in {"preference", "goal", "habit"}:
                    collections = [self.qdrant.collection_prefs]
                else:
                    collections = [self.qdrant.collection_facts]
            else:
                # All types
                collections = [self.qdrant.collection_facts, self.qdrant.collection_prefs]

            policy_deleted = 0

            for collection in collections:
                # Build filters
                filters = {}
                if policy.user_id:
                    filters["user_id"] = policy.user_id
                if policy.memory_type:
                    filters["type"] = policy.memory_type

                memories = self._scan_policy_memories(collection, filters)
                if dry_run:
                    # Drop them before scoring too, so they don't count in the
                    # novelty corpus a later policy scores against.
                    memories = [
                        mem
                        for mem in memories
                        if (collection, str(mem["id"])) not in dry_run_eligible
                    ]
                scored_memories = self._score_policy_memories(memories, policy)
                to_delete_ids: list[str] = []
                for mem, payload in scored_memories:
                    quality = {
                        key: payload.get("metadata", {}).get(key)
                        for key in ("utility_score", "novelty_score")
                        if isinstance(payload.get("metadata"), dict)
                        and payload["metadata"].get(key) is not None
                    }
                    explanation = policy.explain(payload)
                    decision = {
                        "memory_id": mem["id"],
                        "user_id": payload.get("user_id"),
                        "type": payload.get("type"),
                        "policy_id": policy.id,
                        "policy_name": policy.name,
                        **explanation,
                    }
                    if quality:
                        decision.update(quality)
                    decisions.append(decision)
                    if explanation["reason"] == "pinned_or_protected":
                        protected_count += 1
                    if explanation["decision"] != "delete":
                        continue
                    if dry_run:
                        dry_run_eligible.add((collection, str(mem["id"])))
                    if self._delete_callback is not None:
                        if dry_run:
                            policy_deleted += 1
                            total_deleted += 1
                            continue
                        try:
                            deleted_result = self._delete_callback(str(mem["id"]))
                            if inspect.isawaitable(deleted_result):
                                if inspect.iscoroutine(deleted_result):
                                    deleted_result.close()
                                raise RuntimeError(
                                    "Async retention delete callback requires apply_policies_async"
                                )
                            deleted_ok = bool(deleted_result)
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "Retention delete callback failed for %s: %s", mem["id"], exc
                            )
                            deleted_ok = False
                        if deleted_ok:
                            policy_deleted += 1
                            total_deleted += 1
                        else:
                            failed_count += 1
                    else:
                        to_delete_ids.append(str(mem["id"]))

                if to_delete_ids:
                    if not dry_run:
                        self.qdrant.delete(collection_name=collection, ids=to_delete_ids)
                    policy_deleted += len(to_delete_ids)
                    total_deleted += len(to_delete_ids)
                    logger.info(
                        "%s %d memories from %s (policy: %s)",
                        "[DRY RUN] Would delete" if dry_run else "Deleted",
                        len(to_delete_ids),
                        collection,
                        policy.name,
                    )

            # Update policy statistics
            if not dry_run:
                policy.deleted_count += policy_deleted
                policy.last_run_at = datetime.now(timezone.utc)
                self._persist_policy(policy)

            deleted_by_policy[policy.name] = policy_deleted
            policies_applied += 1

        logger.info(
            "%s retention policies applied: %d policies, %d eligible memories (%d protected)",
            "[DRY RUN]" if dry_run else "Ran",
            policies_applied,
            total_deleted,
            protected_count,
        )

        return {
            "deleted": total_deleted,
            "policies_applied": policies_applied,
            "deleted_by_policy": deleted_by_policy,
            "dry_run": dry_run,
            "decisions": decisions,
            "protected_count": protected_count,
            "failed_count": failed_count,
        }

    async def apply_policies_async(
        self, user_id: Optional[str] = None, dry_run: bool = False
    ) -> dict[str, Any]:
        """Async equivalent of ``apply_policies`` supporting async delete callbacks.

        Used by API/service runtimes where full-deletion invalidation (cache,
        TMS, graph, sessions) is async and must be awaited before counting a
        memory as deleted.
        """
        policies = self.get_policies(user_id=user_id, enabled_only=True)
        if not policies:
            logger.info("No enabled retention policies to apply")
            return {"deleted": 0, "policies_applied": 0}

        total_deleted = 0
        policies_applied = 0
        deleted_by_policy: dict[str, int] = {}
        decisions: list[dict[str, Any]] = []
        protected_count = 0
        failed_count = 0
        # A real run deletes a memory under the first policy that allows it, so
        # later policies never scan it again. A dry run deletes nothing, so it
        # has to skip those memories itself or it counts them once per policy.
        # Keyed by collection too, because deletes are collection-scoped and the
        # same point id can exist in both collections.
        dry_run_eligible: set[tuple[str, str]] = set()

        for policy in policies:
            logger.info(f"Applying retention policy '{policy.name}'")

            collections = []
            if policy.memory_type:
                if policy.memory_type in {"preference", "goal", "habit"}:
                    collections = [self.qdrant.collection_prefs]
                else:
                    collections = [self.qdrant.collection_facts]
            else:
                collections = [self.qdrant.collection_facts, self.qdrant.collection_prefs]

            policy_deleted = 0
            for collection in collections:
                filters = {}
                if policy.user_id:
                    filters["user_id"] = policy.user_id
                if policy.memory_type:
                    filters["type"] = policy.memory_type

                memories = self._scan_policy_memories(collection, filters)
                if dry_run:
                    # Drop them before scoring too, so they don't count in the
                    # novelty corpus a later policy scores against.
                    memories = [
                        mem
                        for mem in memories
                        if (collection, str(mem["id"])) not in dry_run_eligible
                    ]
                scored_memories = self._score_policy_memories(memories, policy)
                to_delete_ids: list[str] = []
                for mem, payload in scored_memories:
                    quality = {
                        key: payload.get("metadata", {}).get(key)
                        for key in ("utility_score", "novelty_score")
                        if isinstance(payload.get("metadata"), dict)
                        and payload["metadata"].get(key) is not None
                    }
                    explanation = policy.explain(payload)
                    decision = {
                        "memory_id": mem["id"],
                        "user_id": payload.get("user_id"),
                        "type": payload.get("type"),
                        "policy_id": policy.id,
                        "policy_name": policy.name,
                        **explanation,
                    }
                    if quality:
                        decision.update(quality)
                    decisions.append(decision)
                    if explanation["reason"] == "pinned_or_protected":
                        protected_count += 1
                    if explanation["decision"] != "delete":
                        continue
                    if dry_run:
                        dry_run_eligible.add((collection, str(mem["id"])))
                    if self._delete_callback is not None:
                        if dry_run:
                            policy_deleted += 1
                            total_deleted += 1
                            continue
                        try:
                            deleted_result = self._delete_callback(str(mem["id"]))
                            if inspect.isawaitable(deleted_result):
                                deleted_result = await deleted_result
                            deleted_ok = bool(deleted_result)
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "Retention delete callback failed for %s: %s", mem["id"], exc
                            )
                            deleted_ok = False
                        if deleted_ok:
                            policy_deleted += 1
                            total_deleted += 1
                        else:
                            failed_count += 1
                    else:
                        to_delete_ids.append(str(mem["id"]))

                if to_delete_ids:
                    if not dry_run:
                        self.qdrant.delete(collection_name=collection, ids=to_delete_ids)
                    policy_deleted += len(to_delete_ids)
                    total_deleted += len(to_delete_ids)
                    logger.info(
                        "%s %d memories from %s (policy: %s)",
                        "[DRY RUN] Would delete" if dry_run else "Deleted",
                        len(to_delete_ids),
                        collection,
                        policy.name,
                    )

            if not dry_run:
                policy.deleted_count += policy_deleted
                policy.last_run_at = datetime.now(timezone.utc)
                self._persist_policy(policy)

            deleted_by_policy[policy.name] = policy_deleted
            policies_applied += 1

        logger.info(
            "%s retention policies applied: %d policies, %d eligible memories (%d protected)",
            "[DRY RUN]" if dry_run else "Ran",
            policies_applied,
            total_deleted,
            protected_count,
        )
        return {
            "deleted": total_deleted,
            "policies_applied": policies_applied,
            "deleted_by_policy": deleted_by_policy,
            "dry_run": dry_run,
            "decisions": decisions,
            "protected_count": protected_count,
            "failed_count": failed_count,
        }

    def get_expiring_memories(
        self, user_id: Optional[str] = None, days_threshold: int = 7
    ) -> list[dict[str, Any]]:
        """
        Get memories that will expire within threshold days.

        Args:
            user_id: User ID to filter by
            days_threshold: Days until expiration

        Returns:
            List of memory data with policy information
        """
        policies = self.get_policies(user_id=user_id, enabled_only=True)
        if not policies:
            return []

        # Earliest report per memory: apply_policies() deletes a memory under the
        # first policy that allows it, so later policies never get to it.
        expiring_by_id: dict[str, dict[str, Any]] = {}
        due_now: set[str] = set()

        for live_policy in policies:
            # Work from a snapshot so a concurrent update_policy() can't change
            # retention_days halfway through this policy's scan.
            policy = live_policy.model_copy()
            retention_days = policy.retention_days
            # Determine collections
            collections = []
            if policy.memory_type:
                if policy.memory_type in {"preference", "goal", "habit"}:
                    collections = [self.qdrant.collection_prefs]
                else:
                    collections = [self.qdrant.collection_facts]
            else:
                collections = [self.qdrant.collection_facts, self.qdrant.collection_prefs]

            for collection in collections:
                filters = {}
                if policy.user_id:
                    filters["user_id"] = policy.user_id
                if policy.memory_type:
                    filters["type"] = policy.memory_type

                memories = self._scan_policy_memories(collection, filters)

                # Check expiration
                for mem, payload in self._score_policy_memories(memories, policy):
                    created_at = payload.get("created_at")
                    if not created_at:
                        continue

                    from hippocampai.utils.time import parse_iso_datetime

                    if isinstance(created_at, str):
                        created_at = parse_iso_datetime(created_at)
                    if created_at.tzinfo is None:
                        created_at = created_at.replace(tzinfo=timezone.utc)

                    mem_id = str(mem["id"])
                    age_days = (datetime.now(timezone.utc) - created_at).days
                    days_until_expiration = retention_days - age_days

                    if days_until_expiration <= 0:
                        # Another policy may already make it eligible today; then
                        # the next run deletes it and no later expiry applies.
                        if policy.should_delete(payload):
                            due_now.add(mem_id)
                        continue

                    if days_until_expiration > days_threshold:
                        continue

                    # The memory is still inside its window today, so ask the policy
                    # whether it would delete it once the window ends.
                    expires_at = created_at + timedelta(days=retention_days)
                    if not self._would_delete_at(policy, payload, expires_at):
                        continue

                    current = expiring_by_id.get(mem_id)
                    if current and current["days_until_expiration"] <= days_until_expiration:
                        continue
                    expiring_by_id[mem_id] = {
                        "memory_id": mem["id"],
                        "text": payload.get("text", ""),
                        "user_id": payload.get("user_id"),
                        "type": payload.get("type"),
                        "importance": payload.get("importance", 5.0),
                        "days_until_expiration": days_until_expiration,
                        "policy_name": policy.name,
                    }

        expiring = [m for mid, m in expiring_by_id.items() if mid not in due_now]
        # Sort by days until expiration
        expiring.sort(key=lambda x: x["days_until_expiration"])
        return expiring

    @staticmethod
    def _would_delete_at(policy: RetentionPolicy, payload: dict[str, Any], when: datetime) -> bool:
        """Ask the policy about deletion at ``when``, tolerating older overrides."""
        if accepts_as_of(policy.should_delete):
            return bool(policy.should_delete(payload, as_of=when))
        # A subclass with the older should_delete(memory_data) signature can only
        # answer for the current time.
        return bool(policy.should_delete(payload))

    def get_statistics(self) -> dict:
        """Get retention policy statistics."""
        total_policies = len(self._policies)
        enabled_policies = sum(1 for p in self._policies.values() if p.enabled)
        total_deleted = sum(p.deleted_count for p in self._policies.values())

        return {
            "total_policies": total_policies,
            "enabled_policies": enabled_policies,
            "disabled_policies": total_policies - enabled_policies,
            "total_memories_deleted": total_deleted,
        }
