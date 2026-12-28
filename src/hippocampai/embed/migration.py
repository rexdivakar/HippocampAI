"""Embedding model migration with shadow collections, cutover and rollback."""

import logging
import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class MigrationStatus(str, Enum):
    """Status of an embedding migration."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    READY = "ready"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    ROLLED_BACK = "rolled_back"


class EmbeddingMigration(BaseModel):
    """Represents an embedding model migration job."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    old_model: str = ""
    old_dimension: int = 0
    new_model: str
    new_dimension: int
    status: MigrationStatus = MigrationStatus.PENDING
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    rolled_back_at: Optional[datetime] = None
    total_memories: int = 0
    migrated_count: int = 0
    failed_count: int = 0
    error: Optional[str] = None
    shadow_facts: Optional[str] = None
    shadow_prefs: Optional[str] = None
    backup_facts: Optional[str] = None
    backup_prefs: Optional[str] = None


class EmbeddingMigrationManager:
    """Manages safe embedding model migrations.

    Flow:
    1. Re-embed source collections into separate shadow collections created with
       the new vector dimension. Source collections are not modified.
    2. Record READY only after every batch succeeds.
    3. Cut over by switching the client/store/config collection names and
       embedder to the shadow model. Original collections remain as backups.
    4. Roll back before or after cutover by restoring the original collections
       and embedder. Shadow collections are removed when rolling back before
       cutover; after cutover they are retained so no post-cutover writes are
       silently destroyed.
    """

    def __init__(
        self,
        qdrant_store: Any,
        embedder: Any,
        config: Any,
    ) -> None:
        self.qdrant = qdrant_store
        self.embedder = embedder
        self.config = config
        self._migrations: dict[str, EmbeddingMigration] = {}

    @staticmethod
    def _collection_suffix(value: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_]+", "_", value).strip("_")[:48]

    def detect_model_change(self) -> bool:
        """Check if the configured embed model differs from stored memories."""
        try:
            results = self.qdrant.scroll(
                collection_name=self.qdrant.collection_facts,
                limit=1,
            )
            if not results:
                return False

            stored_model = results[0].get("payload", {}).get("embed_model", "")
            current_model = self.config.embed_model
            if stored_model and stored_model != current_model:
                logger.info(
                    f"Embedding model change detected: '{stored_model}' -> '{current_model}'"
                )
                return True
            return False
        except Exception as e:
            logger.warning(f"Model change detection failed: {e}")
            return False

    def start_migration(
        self,
        new_model: str,
        new_dimension: int,
    ) -> EmbeddingMigration:
        """Create a new migration job with isolated shadow collection names."""
        if not new_model or not new_model.strip():
            raise ValueError("new_model is required")
        if int(new_dimension) <= 0:
            raise ValueError("new_dimension must be > 0")

        active = [
            m
            for m in self._migrations.values()
            if m.status in (MigrationStatus.PENDING, MigrationStatus.IN_PROGRESS)
        ]
        if active:
            raise RuntimeError(
                f"Migration {active[0].id} is still running; wait or cancel it before starting another"
            )

        migration = EmbeddingMigration(
            old_model=self.config.embed_model,
            old_dimension=int(getattr(self.config, "embed_dimension", 0) or 0),
            new_model=new_model.strip(),
            new_dimension=int(new_dimension),
        )
        suffix = self._collection_suffix(migration.id)
        migration.shadow_facts = f"{self.qdrant.collection_facts}__shadow_{suffix}"
        migration.shadow_prefs = f"{self.qdrant.collection_prefs}__shadow_{suffix}"
        self._migrations[migration.id] = migration
        logger.info(
            f"Migration {migration.id} created: '{migration.old_model}' -> '{migration.new_model}' "
            f"(shadow={migration.shadow_facts})"
        )
        return migration

    def get_migration(self, migration_id: str) -> Optional[EmbeddingMigration]:
        """Get a migration by ID."""
        return self._migrations.get(migration_id)

    def cancel_migration(self, migration_id: str) -> bool:
        """Cancel a pending/running migration and remove its shadow collections."""
        migration = self._migrations.get(migration_id)
        if migration is None:
            return False
        if migration.status in (
            MigrationStatus.COMPLETED,
            MigrationStatus.CANCELLED,
            MigrationStatus.ROLLED_BACK,
        ):
            return False
        migration.status = MigrationStatus.CANCELLED
        self._delete_shadow_collections(migration)
        logger.info(f"Migration {migration_id} cancelled")
        return True

    def run_migration(self, migration_id: str) -> EmbeddingMigration:
        """Build shadow collections with the new embeddings without touching source data."""
        migration = self._migrations.get(migration_id)
        if migration is None:
            raise ValueError(f"Migration {migration_id} not found")
        if migration.status == MigrationStatus.CANCELLED:
            return migration

        migration.status = MigrationStatus.IN_PROGRESS
        migration.started_at = datetime.now(timezone.utc)
        migration.error = None
        migration.total_memories = 0
        migration.migrated_count = 0
        migration.failed_count = 0

        try:
            from hippocampai.embed.embedder import Embedder

            new_embedder = Embedder(
                model_name=migration.new_model,
                dimension=migration.new_dimension,
            )

            if not (migration.shadow_facts and migration.shadow_prefs):
                raise ValueError("Migration shadow collections are not configured")
            self.qdrant.ensure_collection(
                migration.shadow_facts, vector_size=migration.new_dimension
            )
            self.qdrant.ensure_collection(
                migration.shadow_prefs, vector_size=migration.new_dimension
            )

            for source_collection, shadow_collection in (
                (self.qdrant.collection_facts, migration.shadow_facts),
                (self.qdrant.collection_prefs, migration.shadow_prefs),
            ):
                self._migrate_collection_to_shadow(
                    migration, new_embedder, source_collection, shadow_collection
                )
                if migration.status == MigrationStatus.CANCELLED:
                    logger.info(f"Migration {migration_id} was cancelled during processing")
                    return migration

            if migration.failed_count:
                migration.status = MigrationStatus.FAILED
                migration.error = (
                    f"{migration.failed_count} memories failed to migrate to shadow collections"
                )
            else:
                migration.status = MigrationStatus.READY
            migration.completed_at = datetime.now(timezone.utc)
            logger.info(
                f"Migration {migration_id} shadow build finished: "
                f"migrated={migration.migrated_count}, failed={migration.failed_count}"
            )
        except Exception as e:
            migration.status = MigrationStatus.FAILED
            migration.error = str(e)
            migration.completed_at = datetime.now(timezone.utc)
            logger.error(f"Migration {migration_id} failed: {e}")

        return migration

    def _migrate_collection_to_shadow(
        self,
        migration: EmbeddingMigration,
        new_embedder: Any,
        source_collection: str,
        shadow_collection: str,
    ) -> None:
        points = self.qdrant.scroll_all(collection_name=source_collection, page_size=256)
        migration.total_memories += len(points)
        batch_size = 32

        for start in range(0, len(points), batch_size):
            if migration.status == MigrationStatus.CANCELLED:
                return
            batch = points[start : start + batch_size]
            texts: list[str] = []
            ids: list[str] = []
            payloads: list[dict[str, Any]] = []
            for point in batch:
                payload = dict(point.get("payload") or {})
                text = payload.get("text", "")
                if not text:
                    continue
                texts.append(text)
                ids.append(str(point["id"]))
                payload.update(
                    {
                        "embed_model": migration.new_model,
                        "embed_dimension": migration.new_dimension,
                        "embedding_migration_id": migration.id,
                        "embedding_source_collection": source_collection,
                    }
                )
                payloads.append(payload)

            if not texts:
                continue
            try:
                new_vectors = new_embedder.encode(texts)
                if hasattr(self.qdrant, "bulk_upsert"):
                    self.qdrant.bulk_upsert(
                        collection_name=shadow_collection,
                        ids=ids,
                        vectors=list(new_vectors),
                        payloads=payloads,
                    )
                else:  # pragma: no cover - lightweight test doubles
                    for doc_id, vector, payload in zip(ids, new_vectors, payloads):
                        self.qdrant.upsert(
                            collection_name=shadow_collection,
                            id=doc_id,
                            vector=vector,
                            payload=payload,
                        )
                migration.migrated_count += len(texts)
            except Exception as e:
                migration.failed_count += len(texts)
                logger.error(
                    f"Shadow batch migration failed for {source_collection}->{shadow_collection}: {e}"
                )

    def cutover_migration(self, migration_id: str) -> EmbeddingMigration:
        """Switch collections/embedder/config to the verified shadow collections."""
        migration = self._migrations.get(migration_id)
        if migration is None:
            raise ValueError(f"Migration {migration_id} not found")
        if migration.status != MigrationStatus.READY or migration.failed_count:
            raise ValueError(
                f"Migration {migration_id} is not ready for cutover "
                f"(status={migration.status.value}, failed={migration.failed_count})"
            )
        if not migration.shadow_facts or not migration.shadow_prefs:
            raise ValueError(f"Migration {migration_id} has no shadow collections")

        migration.backup_facts = self.qdrant.collection_facts
        migration.backup_prefs = self.qdrant.collection_prefs
        self._activate_embedder(migration.new_model, migration.new_dimension)

        self.qdrant.collection_facts = migration.shadow_facts
        self.qdrant.collection_prefs = migration.shadow_prefs
        self.config.collection_facts = migration.shadow_facts
        self.config.collection_prefs = migration.shadow_prefs
        self.config.embed_model = migration.new_model
        self.config.embed_dimension = migration.new_dimension
        migration.status = MigrationStatus.COMPLETED
        migration.completed_at = datetime.now(timezone.utc)
        logger.info(
            f"Migration {migration_id} cut over to {migration.shadow_facts} / {migration.shadow_prefs}"
        )
        return migration

    def rollback_migration(self, migration_id: str) -> EmbeddingMigration:
        """Restore the previous collections and embedder after a migration."""
        migration = self._migrations.get(migration_id)
        if migration is None:
            raise ValueError(f"Migration {migration_id} not found")
        if migration.status not in (
            MigrationStatus.READY,
            MigrationStatus.FAILED,
            MigrationStatus.CANCELLED,
            MigrationStatus.COMPLETED,
        ):
            raise ValueError(
                f"Migration {migration_id} cannot be rolled back from status {migration.status.value}"
            )

        if migration.status == MigrationStatus.COMPLETED:
            if migration.backup_facts and migration.backup_prefs:
                self.qdrant.collection_facts = migration.backup_facts
                self.qdrant.collection_prefs = migration.backup_prefs
                self.config.collection_facts = migration.backup_facts
                self.config.collection_prefs = migration.backup_prefs
            old_dimension = migration.old_dimension or int(
                getattr(self.config, "embed_dimension", 0) or 0
            )
            if migration.old_model:
                self._activate_embedder(migration.old_model, old_dimension)
                self.config.embed_model = migration.old_model
                self.config.embed_dimension = old_dimension
            # Retain shadow collections: writes accepted after cutover must not
            # be destroyed by a rollback. Operators can delete them explicitly.
        else:
            self._delete_shadow_collections(migration)

        migration.status = MigrationStatus.ROLLED_BACK
        migration.rolled_back_at = datetime.now(timezone.utc)
        logger.info(f"Migration {migration_id} rolled back")
        return migration

    def _activate_embedder(self, model_name: str, dimension: int) -> None:
        """Load the model and switch the shared embedder/config in place."""
        from hippocampai.embed.embedder import Embedder

        new_embedder = Embedder(model_name=model_name, dimension=dimension)
        if hasattr(self.embedder, "model"):
            self.embedder.model = new_embedder.model
            self.embedder.model_name = model_name
            self.embedder.dimension = dimension
        else:  # pragma: no cover - custom embedder doubles
            self.embedder = new_embedder

    def _delete_shadow_collections(self, migration: EmbeddingMigration) -> None:
        delete_collection = getattr(self.qdrant, "delete_collection", None)
        if not callable(delete_collection):
            return
        for name in (migration.shadow_facts, migration.shadow_prefs):
            if not name:
                continue
            try:
                delete_collection(name)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Could not remove shadow collection {name}: {e}")
