"""REST endpoints for memory relevance feedback."""

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

from hippocampai.api.deps import get_memory_client
from hippocampai.api.tenant_scope import (
    authenticated_owner,
    require_memory_owner,
    require_owner,
)
from hippocampai.client import MemoryClient
from hippocampai.feedback.feedback_manager import FeedbackType

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["feedback"])


class FeedbackRequest(BaseModel):
    user_id: str
    query: str = ""
    feedback_type: str  # "relevant", "not_relevant", "partially_relevant", "outdated"


class FeedbackResponse(BaseModel):
    memory_id: str
    feedback_type: str
    score: float


class AggregatedScoreResponse(BaseModel):
    memory_id: str
    score: float
    event_count: int
    breakdown: dict[str, int]


class FeedbackStatsResponse(BaseModel):
    user_id: str
    stats: dict[str, int]


@router.post("/memories/{memory_id}/feedback", response_model=FeedbackResponse)
def submit_feedback(
    memory_id: str,
    payload: FeedbackRequest,
    request: Request,
    client: MemoryClient = Depends(get_memory_client),
) -> FeedbackResponse:
    """Submit feedback on a retrieved memory owned by the authenticated user."""
    try:
        ft = FeedbackType(payload.feedback_type)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid feedback_type: {payload.feedback_type}. "
            f"Must be one of: {[ft.value for ft in FeedbackType]}",
        )

    actor = authenticated_owner(request, write=True)
    effective_user_id = payload.user_id
    if actor is not None:
        require_owner(actor, payload.user_id)
        memory = client.get_memory(memory_id, raise_on_error=False)
        require_memory_owner(actor, memory)
        effective_user_id = actor

    event = client.feedback_manager.record_feedback(
        memory_id=memory_id,
        user_id=effective_user_id,
        feedback_type=ft,
        query=payload.query,
    )
    return FeedbackResponse(
        memory_id=memory_id,
        feedback_type=event.feedback_type.value,
        score=event.score,
    )


@router.get("/memories/{memory_id}/feedback")
def get_memory_feedback(
    memory_id: str,
    request: Request,
    client: MemoryClient = Depends(get_memory_client),
) -> dict[str, Any]:
    """Get aggregated feedback score for a memory owned by the authenticated user."""
    actor = authenticated_owner(request, write=False)
    if actor is not None:
        memory = client.get_memory(memory_id, raise_on_error=False)
        require_memory_owner(actor, memory)
    result = (
        client.feedback_manager.get_aggregated_score(memory_id, user_id=actor)
        if actor is not None
        else client.feedback_manager.get_aggregated_score(memory_id)
    )
    if result is None:
        return {"memory_id": memory_id, "score": 0.5, "event_count": 0}
    return {"memory_id": memory_id, **result}


@router.get("/feedback/stats")
def get_feedback_stats(
    request: Request,
    user_id: str = Query(...),
    client: MemoryClient = Depends(get_memory_client),
) -> FeedbackStatsResponse:
    """Get feedback statistics for the authenticated user only."""
    actor = authenticated_owner(request, write=False)
    if actor is not None:
        require_owner(actor, user_id)
    stats = client.feedback_manager.get_user_feedback_stats(user_id)
    return FeedbackStatsResponse(user_id=user_id, stats=stats)
