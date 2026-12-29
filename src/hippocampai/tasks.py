"""Celery tasks for distributed background processing."""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Optional, cast

from hippocampai.celery_app import celery_app
from hippocampai.config import Config
from hippocampai.consistency import create_lifecycle_state_store
from hippocampai.embed.embedder import Embedder
from hippocampai.jobs.checkpoints import GlobalJobCheckpoint, get_job_checkpoint_store
from hippocampai.models.memory import Memory
from hippocampai.retrieval.rerank import Reranker
from hippocampai.services.memory_service import MemoryManagementService
from hippocampai.storage.redis_store import AsyncMemoryKVStore
from hippocampai.vector.qdrant_store import QdrantStore

logger = logging.getLogger(__name__)

# Lazy initialization of services
_services: dict[str, Any] = {}


def get_service() -> MemoryManagementService:
    """Get or create the MemoryManagementService instance (singleton pattern)."""
    if "memory_service" not in _services:
        config = Config()

        # Initialize components
        qdrant_store = QdrantStore(
            url=config.qdrant_url,
            collection_facts=config.collection_facts,
            collection_prefs=config.collection_prefs,
            dimension=config.embed_dimension,
            hnsw_m=config.hnsw_m,
            ef_construction=config.ef_construction,
            ef_search=config.ef_search,
        )

        embedder = Embedder(
            model_name=config.embed_model,
            quantized=config.embed_quantized,
            batch_size=config.embed_batch_size,
        )

        reranker = Reranker(
            model_name=config.reranker_model,
            max_pair_tokens=getattr(config, "rerank_max_pair_tokens", 64),
            max_query_chars=getattr(config, "rerank_max_query_chars", 160),
            fast_max_length=getattr(config, "rerank_fast_max_length", None),
        )

        # Note: Redis store is required for memory service
        redis_store: Optional[AsyncMemoryKVStore] = None
        try:
            redis_store = AsyncMemoryKVStore(
                redis_url=config.redis_url,
                cache_ttl=config.redis_cache_ttl,
            )
        except Exception as e:
            logger.error(f"Redis store required but not available: {e}")
            raise RuntimeError("Redis store is required for memory service") from e

        lifecycle_store = None
        try:
            lifecycle_store = create_lifecycle_state_store(config)
        except Exception as exc:  # noqa: BLE001 - standalone without file-backed state
            logger.warning("Lifecycle checkpoint store unavailable: %s", exc)

        _services["memory_service"] = MemoryManagementService(
            qdrant_store=qdrant_store,
            embedder=embedder,
            reranker=reranker,
            redis_store=redis_store,
            lifecycle_store=lifecycle_store,
            retrieval_max_per_session=config.retrieval_max_per_session,
            retrieval_max_per_type=config.retrieval_max_per_type,
            rerank_max_candidates=config.rerank_max_candidates,
            rerank_balanced_max_candidates=getattr(
                config, "rerank_balanced_max_candidates", 20
            ),
            bm25_max_tenants=config.bm25_max_tenants,
            bm25_rebuild_page_size=config.bm25_rebuild_page_size,
            retrieval_search_workers=config.retrieval_search_workers,
        )

    return cast(MemoryManagementService, _services["memory_service"])


# ============================================================================
# Memory Operation Tasks
# ============================================================================


@celery_app.task(name="hippocampai.tasks.create_memory_task", bind=True, max_retries=3)
def create_memory_task(
    self: Any,
    text: str,
    user_id: str,
    memory_type: str = "fact",
    importance: Optional[float] = None,
    tags: Optional[list[str]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Create a memory asynchronously via Celery.

    Args:
        text: Memory text content
        user_id: User ID
        memory_type: Type of memory (fact, preference, goal, etc.)
        importance: Importance score (0-10)
        tags: List of tags
        metadata: Additional metadata

    Returns:
        Created memory as dict
    """
    try:
        service = get_service()

        # Since service methods are async, we need to handle this properly
        # For now, we'll use the synchronous wrapper
        import asyncio

        async def _create() -> Any:
            return await service.create_memory(
                text=text,
                user_id=user_id,
                memory_type=memory_type,
                importance=importance,
                tags=tags or [],
                metadata=metadata or {},
            )

        memory = asyncio.run(_create())

        logger.info(f"Task {self.request.id}: Created memory {memory.id} for user {user_id}")
        return {
            "id": memory.id,
            "text": memory.text,
            "user_id": memory.user_id,
            "type": memory.type.value,
            "importance": memory.importance,
        }

    except Exception as exc:
        logger.error(f"Task {self.request.id} failed: {exc}")
        raise self.retry(exc=exc, countdown=60)


@celery_app.task(name="hippocampai.tasks.batch_create_memories_task", bind=True, max_retries=3)
def batch_create_memories_task(
    self: Any,
    memories: list[dict[str, Any]],
    check_duplicates: bool = True,
) -> list[dict[str, Any]]:
    """
    Batch create memories asynchronously.

    Args:
        memories: List of memory data dictionaries
        check_duplicates: Whether to check for duplicates

    Returns:
        List of created memories
    """
    try:
        service = get_service()

        import asyncio

        async def _batch_create() -> Any:
            return await service.batch_create_memories(
                memories=memories,
                check_duplicates=check_duplicates,
            )

        created_memories = asyncio.run(_batch_create())

        logger.info(f"Task {self.request.id}: Created {len(created_memories)} memories in batch")
        return [
            {
                "id": m.id,
                "text": m.text,
                "user_id": m.user_id,
                "type": m.type.value,
            }
            for m in created_memories
        ]

    except Exception as exc:
        logger.error(f"Task {self.request.id} failed: {exc}")
        raise self.retry(exc=exc, countdown=60)


@celery_app.task(name="hippocampai.tasks.recall_memories_task", bind=True)
def recall_memories_task(
    self: Any,
    query: str,
    user_id: str,
    k: int = 5,
    filters: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """
    Recall memories asynchronously.

    Args:
        query: Search query
        user_id: User ID
        k: Number of results
        filters: Optional filters

    Returns:
        List of recalled memories with scores
    """
    try:
        service = get_service()

        import asyncio

        async def _recall() -> Any:
            return await service.recall_memories(
                query=query,
                user_id=user_id,
                k=k,
                filters=filters,
            )

        results = asyncio.run(_recall())

        logger.info(f"Task {self.request.id}: Recalled {len(results)} memories for user {user_id}")
        return [
            {
                "memory": {
                    "id": r.memory.id,
                    "text": r.memory.text,
                    "type": r.memory.type.value,
                },
                "score": r.score,
            }
            for r in results
        ]

    except Exception as exc:
        logger.error(f"Task {self.request.id} failed: {exc}")
        raise


@celery_app.task(name="hippocampai.tasks.update_memory_task", bind=True, max_retries=3)
def update_memory_task(
    self: Any,
    memory_id: str,
    user_id: str,
    updates: dict[str, Any],
) -> dict[str, Any]:
    """
    Update a memory asynchronously.

    Args:
        memory_id: Memory ID
        user_id: User ID
        updates: Dictionary of fields to update

    Returns:
        Updated memory
    """
    try:
        service = get_service()

        import asyncio

        async def _update() -> Any:
            return await service.update_memory(
                memory_id=memory_id,
                **updates,
            )

        updated_memory = asyncio.run(_update())

        if not updated_memory:
            raise Exception(f"Memory {memory_id} not found or could not be updated")

        logger.info(f"Task {self.request.id}: Updated memory {memory_id}")
        return {
            "id": updated_memory.id,
            "text": updated_memory.text,
            "importance": updated_memory.importance,
        }

    except Exception as exc:
        logger.error(f"Task {self.request.id} failed: {exc}")
        raise self.retry(exc=exc, countdown=60)


@celery_app.task(name="hippocampai.tasks.delete_memory_task", bind=True, max_retries=3)
def delete_memory_task(
    self: Any,
    memory_id: str,
    user_id: str,
) -> bool:
    """
    Delete a memory asynchronously.

    Args:
        memory_id: Memory ID
        user_id: User ID

    Returns:
        Success status
    """
    try:
        service = get_service()

        import asyncio

        async def _delete() -> Any:
            return await service.delete_memory(
                memory_id=memory_id,
                user_id=user_id,
            )

        success = asyncio.run(_delete())

        logger.info(f"Task {self.request.id}: Deleted memory {memory_id}")
        return cast(bool, success)

    except Exception as exc:
        logger.error(f"Task {self.request.id} failed: {exc}")
        raise self.retry(exc=exc, countdown=60)


# ============================================================================
# Scheduled Maintenance Tasks
# ============================================================================


def _list_user_ids(service: MemoryManagementService) -> list[str]:
    """Enumerate users with complete paginated collection scans."""
    user_ids: set[str] = set()
    qdrant = getattr(service, "qdrant", None)
    if qdrant is None:
        return []
    collections = [
        getattr(qdrant, "collection_facts", None),
        getattr(qdrant, "collection_prefs", None),
    ]
    for collection in [name for name in collections if name]:
        try:
            if hasattr(qdrant, "scroll_all"):
                points = qdrant.scroll_all(
                    collection_name=collection, page_size=1000
                )
            else:
                points = qdrant.scroll(collection_name=collection, limit=100000)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not enumerate users from %s: %s", collection, exc)
            continue
        for point in points:
            payload = point.get("payload") or {}
            user_id = payload.get("user_id")
            if user_id:
                user_ids.add(str(user_id))
    return sorted(user_ids)


def _flag(value: Any) -> bool:
    if callable(value):
        return bool(value())
    return bool(value)


def _protected_from_lifecycle(memory: Any) -> bool:
    metadata = getattr(memory, "metadata", None) or {}
    return bool(
        getattr(memory, "is_archived", False)
        or _flag(getattr(memory, "is_expired", False))
        or _flag(getattr(memory, "is_quarantined", False))
        or metadata.get("pinned")
        or metadata.get("protected")
        or metadata.get("legal_hold")
        or metadata.get("retention_protected")
    )


@celery_app.task(name="hippocampai.tasks.deduplicate_all_memories", bind=True)
def deduplicate_all_memories(self: Any) -> dict[str, int]:
    """Run canonical per-user deduplication with durable resume checkpoints."""
    try:
        service = get_service()
        logger.info("Starting global deduplication task")
        checkpoint = GlobalJobCheckpoint(
            "deduplicate_all_memories",
            get_job_checkpoint_store(service),
            run_id=getattr(getattr(self, "request", None), "id", None),
        )
        stats = {
            "deduplicated": 0,
            "kept": 0,
            "users": 0,
            "errors": 0,
            "resumed": bool(checkpoint.state.get("resumed")),
        }
        saved = checkpoint.state.get("stats") or {}
        for key in ("deduplicated", "kept", "users", "errors"):
            if isinstance(saved.get(key), (int, float)):
                stats[key] = int(saved[key])

        users = _list_user_ids(service)

        async def _run() -> None:
            for user_id in users:
                if checkpoint.is_completed(user_id):
                    continue
                try:
                    result = await service.deduplicate_user_memories(
                        user_id=user_id, dry_run=False
                    )
                    stats["users"] += 1
                    stats["deduplicated"] += int(result.get("memories_removed", 0))
                    stats["kept"] += max(
                        0,
                        int(result.get("total_memories", 0))
                        - int(result.get("memories_removed", 0)),
                    )
                    checkpoint.mark_user_complete(user_id, stats)
                except Exception as exc:  # noqa: BLE001
                    stats["errors"] += 1
                    checkpoint.update_stats(stats)
                    logger.warning("Deduplication failed for %s: %s", user_id, exc)

        asyncio.run(_run())
        logger.info(f"Task {self.request.id}: Deduplication pass finished - {stats}")
        return checkpoint.finish_if_complete(users, stats)
    except Exception as exc:
        logger.error(f"Task {self.request.id} failed: {exc}")
        raise


@celery_app.task(name="hippocampai.tasks.consolidate_all_memories", bind=True)
def consolidate_all_memories(self: Any) -> dict[str, int]:
    """Run canonical per-user consolidation with durable resume checkpoints."""
    try:
        service = get_service()
        logger.info("Starting global consolidation task")
        checkpoint = GlobalJobCheckpoint(
            "consolidate_all_memories",
            get_job_checkpoint_store(service),
            run_id=getattr(getattr(self, "request", None), "id", None),
        )
        stats = {
            "consolidated": 0,
            "original": 0,
            "users": 0,
            "errors": 0,
            "resumed": bool(checkpoint.state.get("resumed")),
        }
        saved = checkpoint.state.get("stats") or {}
        for key in ("consolidated", "original", "users", "errors"):
            if isinstance(saved.get(key), (int, float)):
                stats[key] = int(saved[key])

        users = _list_user_ids(service)

        async def _run() -> None:
            for user_id in users:
                if checkpoint.is_completed(user_id):
                    continue
                try:
                    result = await service.consolidate_memories(
                        user_id=user_id, dry_run=False
                    )
                    stats["users"] += 1
                    stats["consolidated"] += int(result.get("memories_consolidated", 0))
                    stats["original"] += int(result.get("deleted_originals", 0))
                    checkpoint.mark_user_complete(user_id, stats)
                except Exception as exc:  # noqa: BLE001
                    stats["errors"] += 1
                    checkpoint.update_stats(stats)
                    logger.warning("Consolidation failed for %s: %s", user_id, exc)

        asyncio.run(_run())
        logger.info(f"Task {self.request.id}: Consolidation pass finished - {stats}")
        return checkpoint.finish_if_complete(users, stats)
    except Exception as exc:
        logger.error(f"Task {self.request.id} failed: {exc}")
        raise


@celery_app.task(name="hippocampai.tasks.cleanup_expired_memories", bind=True)
def cleanup_expired_memories(self: Any) -> dict[str, int]:
    """Expire TTL memories per user through coordinated lifecycle deletion with checkpoints."""
    try:
        service = get_service()
        logger.info("Starting expired memories cleanup task")
        checkpoint = GlobalJobCheckpoint(
            "cleanup_expired_memories",
            get_job_checkpoint_store(service),
            run_id=getattr(getattr(self, "request", None), "id", None),
        )
        stats = {
            "deleted": int((checkpoint.state.get("stats") or {}).get("deleted", 0)),
            "users": int((checkpoint.state.get("stats") or {}).get("users", 0)),
            "errors": int((checkpoint.state.get("stats") or {}).get("errors", 0)),
            "resumed": bool(checkpoint.state.get("resumed")),
        }

        users = _list_user_ids(service)

        async def _run() -> None:
            if not users:
                # Compatibility for legacy/global service stubs without
                # collection enumeration.
                expired = await service.expire_memories()
                stats["deleted"] += int(expired or 0)
                return
            for user_id in users:
                if checkpoint.is_completed(user_id):
                    continue
                try:
                    expired = await service.expire_memories(user_id=user_id)
                    stats["deleted"] += int(expired or 0)
                    stats["users"] += 1
                    checkpoint.mark_user_complete(user_id, stats)
                except Exception as exc:  # noqa: BLE001
                    stats["errors"] += 1
                    checkpoint.update_stats(stats)
                    logger.warning("Expiration failed for %s: %s", user_id, exc)

        asyncio.run(_run())
        logger.info(
            f"Task {self.request.id}: Cleanup pass finished - {stats['deleted']} memories deleted"
        )
        if users:
            checkpoint.finish_if_complete(users, stats)
        else:
            checkpoint.finish(stats)
        return {"deleted": int(stats["deleted"])}
    except Exception as exc:
        logger.error(f"Task {self.request.id} failed: {exc}")
        raise


@celery_app.task(name="hippocampai.tasks.decay_memory_importance", bind=True)
def decay_memory_importance(self: Any) -> dict[str, int]:
    """Apply batched importance decay per user with checkpoints, preserving protected records."""
    try:
        service = get_service()
        logger.info("Starting importance decay task")
        now = datetime.now(timezone.utc)
        half_lives = getattr(getattr(service, "retriever", None), "half_lives", {}) or {}
        checkpoint = GlobalJobCheckpoint(
            "decay_memory_importance",
            get_job_checkpoint_store(service),
            run_id=getattr(getattr(self, "request", None), "id", None),
        )
        stats = {"decayed": 0, "protected": 0, "scanned": 0, "errors": 0,
                 "users": 0, "resumed": bool(checkpoint.state.get("resumed"))}
        saved = checkpoint.state.get("stats") or {}
        for key in ("decayed", "protected", "scanned", "errors", "users"):
            if isinstance(saved.get(key), (int, float)):
                stats[key] = int(saved[key])

        users = _list_user_ids(service)

        async def _run() -> None:
            for user_id in users:
                if checkpoint.is_completed(user_id):
                    continue
                seen: set[str] = set()
                for collection in [
                    service.qdrant.collection_facts,
                    service.qdrant.collection_prefs,
                ]:
                    if hasattr(service.qdrant, "scroll_all"):
                        points = service.qdrant.scroll_all(
                            collection_name=collection,
                            filters={"user_id": user_id},
                            page_size=1000,
                        )
                    else:
                        points = service.qdrant.scroll(
                            collection_name=collection,
                            filters={"user_id": user_id},
                            limit=10000,
                        )
                    for point in points:
                        payload = point.get("payload") or {}
                        memory_id = str(point.get("id") or payload.get("id") or "")
                        if not memory_id or memory_id in seen:
                            continue
                        if payload.get("user_id") and payload.get("user_id") != user_id:
                            continue
                        seen.add(memory_id)
                        stats["scanned"] += 1
                        try:
                            memory = Memory(**payload)
                        except Exception:  # noqa: BLE001
                            continue
                        if _protected_from_lifecycle(memory):
                            stats["protected"] += 1
                            continue
                        age_days = max(
                            0.0, (now - memory.created_at).total_seconds() / 86400
                        )
                        mem_type = (
                            memory.type.value
                            if hasattr(memory.type, "value")
                            else str(memory.type)
                        )
                        half_life = max(1, int(half_lives.get(mem_type, 30)))
                        decay_factor = 0.5 ** (age_days / half_life)
                        new_importance = max(0.0, memory.importance * decay_factor)
                        if abs(memory.importance - new_importance) <= 0.1:
                            continue
                        try:
                            updated = await service.update_memory(
                                memory_id=memory.id, importance=new_importance
                            )
                            if updated is not None:
                                stats["decayed"] += 1
                        except Exception as exc:  # noqa: BLE001
                            stats["errors"] += 1
                            logger.warning("Decay update failed for %s: %s", memory.id, exc)
                stats["users"] += 1
                checkpoint.mark_user_complete(user_id, stats)

        asyncio.run(_run())
        logger.info(f"Task {self.request.id}: Decay pass finished - {stats}")
        return checkpoint.finish_if_complete(users, stats)
    except Exception as exc:
        logger.error(f"Task {self.request.id} failed: {exc}")
        raise


@celery_app.task(name="hippocampai.tasks.create_collection_snapshots", bind=True)
def create_collection_snapshots(self: Any) -> dict[str, str]:
    """
    Create snapshots of all Qdrant collections.

    Returns:
        Snapshot names created
    """
    try:
        service = get_service()

        snapshots = {}

        for collection in [service.qdrant.collection_facts, service.qdrant.collection_prefs]:
            try:
                snapshot_name = service.qdrant.create_snapshot(collection)
                snapshots[collection] = snapshot_name
                logger.info(f"Created snapshot {snapshot_name} for {collection}")
            except Exception as e:
                logger.error(f"Error creating snapshot for {collection}: {e}")

        logger.info(f"Task {self.request.id}: Snapshots created - {snapshots}")
        return snapshots

    except Exception as exc:
        logger.error(f"Task {self.request.id} failed: {exc}")
        raise


# ============================================================================
# Utility Tasks
# ============================================================================


@celery_app.task(
    name="hippocampai.tasks.migrate_embeddings_task",
    bind=True,
    soft_time_limit=3600,
)
def migrate_embeddings_task(
    self: Any,
    migration_id: str,
) -> dict[str, Any]:
    """
    Re-embed all memories with a new embedding model.

    Runs as a long-lived Celery task with a 1-hour soft time limit.

    Args:
        migration_id: ID of the EmbeddingMigration to execute.

    Returns:
        Final migration status and counts.
    """
    try:
        from hippocampai.api.deps import get_memory_client

        client = get_memory_client()
        migration = client.migration_manager.run_migration(migration_id)

        logger.info(
            f"Task {self.request.id}: Migration {migration_id} finished "
            f"status={migration.status.value}, "
            f"migrated={migration.migrated_count}, failed={migration.failed_count}"
        )
        return {
            "migration_id": migration.id,
            "status": migration.status.value,
            "migrated_count": migration.migrated_count,
            "failed_count": migration.failed_count,
        }
    except Exception as exc:
        logger.error(f"Task {self.request.id} migration failed: {exc}")
        raise


@celery_app.task(name="hippocampai.tasks.consolidate_procedural_rules", bind=True)
def consolidate_procedural_rules(
    self: Any,
    user_id: str,
) -> dict[str, Any]:
    """
    Consolidate procedural rules for a user (merge redundant/contradicting rules).

    Args:
        user_id: User whose rules to consolidate.

    Returns:
        Statistics about consolidation.
    """
    try:
        from hippocampai.config import get_config
        from hippocampai.procedural.procedural_memory import ProceduralMemoryManager

        config = get_config()
        if not config.enable_procedural_memory:
            return {"status": "disabled"}

        manager = ProceduralMemoryManager(
            max_rules=config.procedural_rule_max_count,
        )
        rules = manager.consolidate_rules(user_id)

        logger.info(
            f"Task {self.request.id}: Consolidated procedural rules for {user_id}, "
            f"result={len(rules)} rules"
        )
        return {
            "user_id": user_id,
            "consolidated_count": len(rules),
        }
    except Exception as exc:
        logger.error(f"Task {self.request.id} failed: {exc}")
        raise


@celery_app.task(name="hippocampai.tasks.evaluate_prospective_triggers", bind=True)
def evaluate_prospective_triggers(self: Any) -> dict[str, Any]:
    """
    Evaluate time-based prospective memory intents.

    Returns:
        Statistics about triggered intents.
    """
    try:
        from hippocampai.config import get_config
        from hippocampai.prospective.prospective_memory import ProspectiveMemoryManager

        config = get_config()
        if not config.enable_prospective_memory:
            return {"status": "disabled"}

        manager = ProspectiveMemoryManager(
            max_intents_per_user=config.prospective_max_intents_per_user,
            eval_interval_seconds=config.prospective_eval_interval_seconds,
        )
        triggered = manager.evaluate_time_triggers()

        logger.info(
            f"Task {self.request.id}: Evaluated prospective triggers, "
            f"{len(triggered)} intent(s) fired"
        )
        return {
            "triggered_count": len(triggered),
            "triggered_ids": [i.id for i in triggered],
        }
    except Exception as exc:
        logger.error(f"Task {self.request.id} failed: {exc}")
        raise


@celery_app.task(name="hippocampai.tasks.expire_prospective_intents", bind=True)
def expire_prospective_intents(self: Any, user_id: Optional[str] = None) -> dict[str, Any]:
    """
    Expire stale prospective memory intents.

    Args:
        user_id: Optional user to scope expiration to.

    Returns:
        Number of expired intents.
    """
    try:
        from hippocampai.config import get_config
        from hippocampai.prospective.prospective_memory import ProspectiveMemoryManager

        config = get_config()
        if not config.enable_prospective_memory:
            return {"status": "disabled"}

        manager = ProspectiveMemoryManager(
            max_intents_per_user=config.prospective_max_intents_per_user,
        )
        expired_count = manager.expire_stale_intents(user_id=user_id)

        logger.info(f"Task {self.request.id}: Expired {expired_count} prospective intent(s)")
        return {"expired_count": expired_count}
    except Exception as exc:
        logger.error(f"Task {self.request.id} failed: {exc}")
        raise


@celery_app.task(name="hippocampai.tasks.health_check_task", bind=True)
def health_check_task(self: Any) -> dict[str, Any]:
    """
    Perform health checks on all services.

    Returns:
        Health status of each service (dict with bool values or error string)
    """
    try:
        service = get_service()

        health: dict[str, Any] = {
            "qdrant": False,
            "redis": False,
            "embedder": False,
        }

        # Check Qdrant
        try:
            service.qdrant.client.get_collections()
            health["qdrant"] = True
        except Exception as e:
            logger.error(f"Qdrant health check failed: {e}")

        # Check Redis
        if service.redis:
            try:
                import asyncio

                async def check_redis() -> Any:
                    if service.redis and service.redis.store._client:
                        return await service.redis.store._client.ping()
                    return False

                result = asyncio.run(check_redis())
                health["redis"] = bool(result)
            except Exception as e:
                logger.error(f"Redis health check failed: {e}")

        # Check Embedder
        try:
            service.embedder.encode(["test"])
            health["embedder"] = True
        except Exception as e:
            logger.error(f"Embedder health check failed: {e}")

        logger.info(f"Task {self.request.id}: Health check completed - {health}")
        return health

    except Exception as exc:
        logger.error(f"Task {self.request.id} failed: {exc}")
        return {"error": str(exc)}
