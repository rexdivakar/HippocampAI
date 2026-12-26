"""REST routes for durable lifecycle state: feedback, TMS and retention."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from hippocampai.api.async_app import get_service
from hippocampai.api.middleware import is_admin_request, require_admin
from hippocampai.api.tenant_scope import (
    authenticated_owner,
    require_memory_owner,
    require_owner,
)
from hippocampai.services.memory_service import MemoryManagementService

router = APIRouter(prefix="/api/lifecycle", tags=["lifecycle"])


def _dump(value: Any) -> dict[str, Any]:
    return value.model_dump(mode="json") if hasattr(value, "model_dump") else dict(value)


def _dump_list(values: list[Any]) -> list[dict[str, Any]]:
    return [_dump(value) for value in values]


class LifecycleFeedbackRequest(BaseModel):
    user_id: Optional[str] = None
    query: str = ""
    feedback_type: str


class BeliefEvaluateRequest(BaseModel):
    memory_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    justification_type: str = "direct_observation"
    source_memory_ids: list[str] = Field(default_factory=list)


class BeliefReviseRequest(BaseModel):
    new_state: str = Field(min_length=1)
    reason: str = ""
    triggered_by: Optional[str] = None


class ContradictionResolveRequest(BaseModel):
    winning_belief_id: str = Field(min_length=1)
    strategy: str = "manual"


class QuarantineRequest(BaseModel):
    reason: str = Field(default="policy_violation", min_length=1, max_length=500)


class RetentionPolicyCreateRequest(BaseModel):
    name: str = Field(min_length=1)
    retention_days: int = Field(ge=1)
    user_id: Optional[str] = None
    memory_type: Optional[str] = None
    min_importance: Optional[float] = None
    min_access_count: Optional[int] = Field(default=None, ge=0)
    tags_to_preserve: list[str] = Field(default_factory=list)
    min_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    min_utility_score: Optional[float] = Field(default=None, ge=0.0)
    min_novelty_score: Optional[float] = Field(default=None, ge=0.0)
    enabled: bool = True


class RetentionPolicyUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1)
    retention_days: Optional[int] = Field(default=None, ge=1)
    min_importance: Optional[float] = None
    min_access_count: Optional[int] = Field(default=None, ge=0)
    tags_to_preserve: Optional[list[str]] = None
    min_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    min_utility_score: Optional[float] = Field(default=None, ge=0.0)
    min_novelty_score: Optional[float] = Field(default=None, ge=0.0)
    enabled: Optional[bool] = None


async def _require_policy_access(request: Request, policy: Any, *, write: bool) -> None:
    actor = authenticated_owner(request, write=write)
    if actor is None:
        return
    if policy.user_id is None:
        if not await is_admin_request(request):
            raise HTTPException(status_code=403, detail="Global policy requires admin")
        return
    if policy.user_id != actor:
        raise HTTPException(status_code=404, detail="Retention policy not found")


def _require_belief_access(actor: Optional[str], belief: Any) -> None:
    if belief is None or (actor is not None and belief.user_id != actor):
        raise HTTPException(status_code=404, detail="Belief not found")


# ---------------------------------------------------------------------------
# Trust / quarantine controls
# ---------------------------------------------------------------------------


@router.post("/memories/{memory_id}/quarantine")
async def quarantine_lifecycle_memory(
    memory_id: str,
    payload: QuarantineRequest,
    request: Request,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    actor = authenticated_owner(request, write=True)
    memory = await service.get_memory(memory_id, track_access=False)
    if memory is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    if actor is not None:
        require_memory_owner(actor, memory)
    updated = await service.quarantine_memory(
        memory_id,
        user_id=actor,
        reason=payload.reason,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return _dump(updated)


@router.post("/memories/{memory_id}/release")
async def release_lifecycle_memory(
    memory_id: str,
    request: Request,
    reason: str = Query(default="manual_release", max_length=500),
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    actor = authenticated_owner(request, write=True)
    memory = await service.get_memory(memory_id, track_access=False)
    if memory is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    if actor is not None:
        require_memory_owner(actor, memory)
    updated = await service.release_memory(
        memory_id,
        user_id=actor,
        reason=reason,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return _dump(updated)


# ---------------------------------------------------------------------------
# Feedback
# ---------------------------------------------------------------------------


@router.post("/feedback/{memory_id}")
async def submit_lifecycle_feedback(
    memory_id: str,
    payload: LifecycleFeedbackRequest,
    request: Request,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    actor = authenticated_owner(request, write=True)
    effective_user = payload.user_id
    if actor is not None:
        if effective_user is not None:
            require_owner(actor, effective_user)
        memory = await service.get_memory(memory_id, track_access=False)
        require_memory_owner(actor, memory)
        effective_user = actor
    if not effective_user:
        raise HTTPException(status_code=400, detail="user_id is required")
    try:
        event = service.record_feedback(
            memory_id=memory_id,
            user_id=effective_user,
            feedback_type=payload.feedback_type,
            query=payload.query,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "memory_id": memory_id,
        "user_id": effective_user,
        "feedback_type": event.feedback_type.value,
        "score": event.score,
    }


@router.get("/feedback/stats")
async def get_lifecycle_feedback_stats(
    request: Request,
    user_id: str = Query(...),
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    actor = authenticated_owner(request, write=False)
    if actor is not None:
        require_owner(actor, user_id)
    return {"user_id": user_id, "stats": service.get_feedback_stats(user_id)}


@router.get("/feedback/{memory_id}")
async def get_lifecycle_feedback(
    memory_id: str,
    request: Request,
    user_id: Optional[str] = Query(default=None),
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    actor = authenticated_owner(request, write=False)
    if actor is not None:
        if user_id is not None:
            require_owner(actor, user_id)
        memory = await service.get_memory(memory_id, track_access=False)
        require_memory_owner(actor, memory)
        user_id = actor
    result = service.get_memory_feedback(memory_id, user_id=user_id)
    if result is None:
        return {"memory_id": memory_id, "score": 0.5, "event_count": 0}
    return {"memory_id": memory_id, **result}


# ---------------------------------------------------------------------------
# Truth maintenance (TMS)
# ---------------------------------------------------------------------------


@router.post("/tms/beliefs/evaluate")
async def evaluate_lifecycle_belief(
    payload: BeliefEvaluateRequest,
    request: Request,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    actor = authenticated_owner(request, write=True)
    effective_user = payload.user_id
    if actor is not None:
        require_owner(actor, effective_user)
        memory = await service.get_memory(payload.memory_id, track_access=False)
        require_memory_owner(actor, memory)
        effective_user = actor
    try:
        belief = service.evaluate_belief(
            memory_id=payload.memory_id,
            text=payload.text,
            user_id=effective_user,
            confidence=payload.confidence,
            justification_type=payload.justification_type,
            source_memory_ids=payload.source_memory_ids,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _dump(belief)


@router.get("/tms/beliefs/{memory_id}")
async def get_lifecycle_belief(
    memory_id: str,
    request: Request,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    actor = authenticated_owner(request, write=False)
    try:
        belief = service.get_belief_state(memory_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    _require_belief_access(actor, belief)
    return _dump(belief)


@router.post("/tms/beliefs/{belief_id}/revise")
async def revise_lifecycle_belief(
    belief_id: str,
    payload: BeliefReviseRequest,
    request: Request,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    actor = authenticated_owner(request, write=True)
    try:
        belief = service.get_belief(belief_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    _require_belief_access(actor, belief)
    try:
        revision = service.revise_belief(
            belief_id=belief_id,
            new_state=payload.new_state,
            reason=payload.reason,
            triggered_by=payload.triggered_by,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _dump(revision)


@router.get("/tms/beliefs/{belief_id}/history")
async def get_lifecycle_belief_history(
    belief_id: str,
    request: Request,
    service: MemoryManagementService = Depends(get_service),
) -> list[dict[str, Any]]:
    actor = authenticated_owner(request, write=False)
    try:
        belief = service.get_belief(belief_id)
        _require_belief_access(actor, belief)
        history = service.get_belief_history(belief_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return _dump_list(history)


@router.get("/tms/contradictions")
async def get_lifecycle_contradictions(
    request: Request,
    user_id: Optional[str] = Query(default=None),
    include_resolved: bool = Query(default=False),
    service: MemoryManagementService = Depends(get_service),
) -> list[dict[str, Any]]:
    actor = authenticated_owner(request, write=False)
    if actor is not None:
        if user_id is not None:
            require_owner(actor, user_id)
        user_id = actor
    if not user_id:
        raise HTTPException(status_code=400, detail="user_id is required")
    try:
        links = service.get_contradictions(user_id, include_resolved=include_resolved)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _dump_list(links)


@router.post("/tms/contradictions/{link_id}/resolve")
async def resolve_lifecycle_contradiction(
    link_id: str,
    payload: ContradictionResolveRequest,
    request: Request,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    actor = authenticated_owner(request, write=True)
    try:
        link = service.get_contradiction(link_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if link is None:
        raise HTTPException(status_code=404, detail="Contradiction not found")
    if actor is not None:
        belief_a = service.get_belief(link.belief_a_id)
        _require_belief_access(actor, belief_a)
        winning = service.get_belief(payload.winning_belief_id)
        _require_belief_access(actor, winning)
    try:
        resolved = service.resolve_contradiction(
            link_id=link_id,
            winning_belief_id=payload.winning_belief_id,
            strategy=payload.strategy,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _dump(resolved)


# ---------------------------------------------------------------------------
# Retention policies
# ---------------------------------------------------------------------------


@router.get("/retention/policies")
async def list_lifecycle_retention_policies(
    request: Request,
    user_id: Optional[str] = Query(default=None),
    enabled_only: bool = Query(default=True),
    service: MemoryManagementService = Depends(get_service),
) -> list[dict[str, Any]]:
    actor = authenticated_owner(request, write=False)
    if actor is not None:
        if user_id is not None:
            require_owner(actor, user_id)
        elif not await is_admin_request(request):
            user_id = actor
    policies = service.list_retention_policies(user_id=user_id, enabled_only=enabled_only)
    return _dump_list(policies)


@router.post("/retention/policies", status_code=201)
async def create_lifecycle_retention_policy(
    payload: RetentionPolicyCreateRequest,
    request: Request,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    actor = authenticated_owner(request, write=True)
    target_user = payload.user_id
    if actor is not None:
        if target_user is None:
            if not await is_admin_request(request):
                raise HTTPException(status_code=403, detail="Global policy requires admin")
        else:
            require_owner(actor, target_user)
            target_user = actor
    policy = service.create_retention_policy(
        name=payload.name,
        retention_days=payload.retention_days,
        user_id=target_user,
        memory_type=payload.memory_type,
        min_importance=payload.min_importance,
        min_access_count=payload.min_access_count,
        tags_to_preserve=payload.tags_to_preserve,
        min_confidence=payload.min_confidence,
        min_utility_score=payload.min_utility_score,
        min_novelty_score=payload.min_novelty_score,
        enabled=payload.enabled,
    )
    return _dump(policy)


@router.get("/retention/policies/{policy_id}")
async def get_lifecycle_retention_policy(
    policy_id: str,
    request: Request,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    policy = service.get_retention_policy(policy_id)
    if policy is None:
        raise HTTPException(status_code=404, detail="Retention policy not found")
    await _require_policy_access(request, policy, write=False)
    return _dump(policy)


@router.patch("/retention/policies/{policy_id}")
async def update_lifecycle_retention_policy(
    policy_id: str,
    payload: RetentionPolicyUpdateRequest,
    request: Request,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    policy = service.get_retention_policy(policy_id)
    if policy is None:
        raise HTTPException(status_code=404, detail="Retention policy not found")
    await _require_policy_access(request, policy, write=True)
    updates = payload.model_dump(exclude_unset=True)
    updated = service.update_retention_policy(policy_id, **updates)
    if updated is None:
        raise HTTPException(status_code=404, detail="Retention policy not found")
    return _dump(updated)


@router.delete("/retention/policies/{policy_id}")
async def delete_lifecycle_retention_policy(
    policy_id: str,
    request: Request,
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, bool]:
    policy = service.get_retention_policy(policy_id)
    if policy is None:
        raise HTTPException(status_code=404, detail="Retention policy not found")
    await _require_policy_access(request, policy, write=True)
    if not service.delete_retention_policy(policy_id):
        raise HTTPException(status_code=404, detail="Retention policy not found")
    return {"deleted": True}


@router.post("/retention/apply")
async def apply_lifecycle_retention_policies(
    request: Request,
    user_id: Optional[str] = Query(default=None),
    dry_run: bool = Query(default=False),
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    actor = authenticated_owner(request, write=True)
    if actor is not None:
        if user_id is not None:
            require_owner(actor, user_id)
        user_id = actor
    return await service.apply_retention_policies(user_id=user_id, dry_run=dry_run)


@router.get("/retention/stats", dependencies=[Depends(require_admin)])
async def get_lifecycle_retention_stats(
    service: MemoryManagementService = Depends(get_service),
) -> dict[str, Any]:
    return service.get_retention_statistics()
