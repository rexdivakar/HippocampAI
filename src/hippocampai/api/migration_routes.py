"""REST endpoints for embedding model migration (admin-only)."""

import logging
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from hippocampai.api.deps import get_memory_client
from hippocampai.api.middleware import require_admin
from hippocampai.client import MemoryClient

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/v1/admin/embeddings", tags=["migration"], dependencies=[Depends(require_admin)]
)


class MigrationStartRequest(BaseModel):
    new_model: str
    new_dimension: int = 384
    auto_cutover: bool = False


class MigrationResponse(BaseModel):
    id: str
    old_model: str
    new_model: str
    status: str
    total_memories: int
    migrated_count: int
    failed_count: int
    error: Optional[str] = None
    shadow_facts: Optional[str] = None
    shadow_prefs: Optional[str] = None


def _migration_response(migration: Any) -> MigrationResponse:
    return MigrationResponse(
        id=migration.id,
        old_model=migration.old_model,
        new_model=migration.new_model,
        status=migration.status.value,
        total_memories=migration.total_memories,
        migrated_count=migration.migrated_count,
        failed_count=migration.failed_count,
        error=migration.error,
        shadow_facts=migration.shadow_facts,
        shadow_prefs=migration.shadow_prefs,
    )


@router.post("/migrate", response_model=MigrationResponse)
def start_migration(
    request: MigrationStartRequest,
    client: MemoryClient = Depends(get_memory_client),
) -> MigrationResponse:
    """Start an embedding migration that builds isolated shadow collections."""
    try:
        migration = client.migration_manager.start_migration(
            new_model=request.new_model,
            new_dimension=request.new_dimension,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    # Migration state is process-local today; run the shadow build in this
    # request's worker thread so cutover/rollback state remains consistent.
    migration = client.migration_manager.run_migration(migration.id)
    if request.auto_cutover and migration.status.value == "ready":
        migration = client.migration_manager.cutover_migration(migration.id)

    return _migration_response(migration)


@router.get("/migration/{migration_id}", response_model=MigrationResponse)
def get_migration_status(
    migration_id: str,
    client: MemoryClient = Depends(get_memory_client),
) -> MigrationResponse:
    """Check status of a migration."""
    migration = client.migration_manager.get_migration(migration_id)
    if migration is None:
        raise HTTPException(status_code=404, detail="Migration not found")

    return _migration_response(migration)


@router.post("/migration/{migration_id}/cutover", response_model=MigrationResponse)
def cutover_migration(
    migration_id: str,
    client: MemoryClient = Depends(get_memory_client),
) -> MigrationResponse:
    """Atomically switch the client to verified shadow collections."""
    try:
        migration = client.migration_manager.cutover_migration(migration_id)
    except ValueError as exc:
        status_code = 404 if "not found" in str(exc) else 409
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    return _migration_response(migration)


@router.post("/migration/{migration_id}/rollback", response_model=MigrationResponse)
def rollback_migration(
    migration_id: str,
    client: MemoryClient = Depends(get_memory_client),
) -> MigrationResponse:
    """Restore source collections/embedder from a safe shadow migration."""
    try:
        migration = client.migration_manager.rollback_migration(migration_id)
    except ValueError as exc:
        status_code = 404 if "not found" in str(exc) else 409
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    return _migration_response(migration)


@router.post("/migration/{migration_id}/cancel")
def cancel_migration(
    migration_id: str,
    client: MemoryClient = Depends(get_memory_client),
) -> dict[str, Any]:
    """Cancel a running migration."""
    cancelled = client.migration_manager.cancel_migration(migration_id)
    if not cancelled:
        raise HTTPException(
            status_code=404,
            detail="Migration not found or already completed/cancelled",
        )
    return {"success": True, "migration_id": migration_id, "status": "cancelled"}
