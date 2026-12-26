"""Admin diagnostics and reconciliation routes for durable memory consistency."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from hippocampai.api.async_app import get_service
from hippocampai.api.middleware import require_admin
from hippocampai.consistency import ConsistencyError
from hippocampai.services.memory_service import MemoryManagementService

router = APIRouter(
    prefix="/api/consistency",
    tags=["consistency"],
    dependencies=[Depends(require_admin)],
)


@router.get("/status")
async def consistency_status(
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Return durable mutation/tombstone/version counts."""
    return service.consistency_status()


@router.get("/operations")
async def list_operations(
    status: Optional[str] = Query(default=None),
    user_id: Optional[str] = Query(default=None),
    memory_id: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    service: MemoryManagementService = Depends(get_service),
) -> list[dict[str, Any]]:
    """List durable mutation outbox operations (sanitized payload metadata omitted)."""
    operations = service.list_consistency_operations(
        status=status, user_id=user_id, memory_id=memory_id, limit=limit
    )
    return [{k: v for k, v in item.items() if k != "payload"} for item in operations]


@router.get("/tombstones")
async def list_tombstones(
    user_id: Optional[str] = Query(default=None),
    limit: int = Query(default=1000, ge=1, le=10000),
    service: MemoryManagementService = Depends(get_service),
) -> list[dict[str, Any]]:
    """List durable deletion tombstones."""
    return service.list_tombstones(user_id=user_id, limit=limit)


@router.post("/reconcile")
async def reconcile_consistency(
    limit: int = Query(default=100, ge=1, le=1000),
    purge_orphans: bool = Query(default=False),
    user_id: Optional[str] = Query(default=None),
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    """Replay pending mutations and optionally purge tombstoned Qdrant orphans."""
    try:
        result = await service.reconcile_pending_mutations(limit=limit)
        if purge_orphans:
            result["orphans"] = service.reconcile_orphan_memories(user_id=user_id)
        return result
    except ConsistencyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Reconciliation failed: {exc}") from exc
