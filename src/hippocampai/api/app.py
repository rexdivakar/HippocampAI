"""FastAPI application."""

import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, Optional

import socketio
import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

from hippocampai.api.deps import get_memory_client
from hippocampai.api.runtime import (
    close_runtime_state,
    configure_websocket_runtime,
    initialize_audit_runtime,
    initialize_auth_runtime,
)
from hippocampai.api.tenant_scope import (
    owned_memory_ids,
    require_batch_create_users,
    require_memory_owner,
    require_read_user,
    require_write_user,
)
from hippocampai.api.websocket import sio
from hippocampai.client import MemoryClient
from hippocampai.config import get_config
from hippocampai.models.memory import Memory, RetrievalResult

# Load environment variables from .env file
env_path = Path(__file__).parent.parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Initialize deployment metadata/auth state for the legacy compatibility API.

    The canonical runtime is ``hippocampai.api.async_app``; this bridge keeps the
    legacy ``api.app`` entrypoint fail-closed and backed by the same SQLite/
    metadata auth bootstrap instead of silently authenticating against missing
    app state. Memory access remains lazy through ``get_memory_client`` and
    background/job processing is intentionally owned by the async app.
    """
    config = get_config()
    from hippocampai.deployment import validate_deployment_profile

    profile_report = validate_deployment_profile(config, api_server=True)
    if not profile_report.valid:
        raise RuntimeError(
            "Invalid deployment profile configuration: " + "; ".join(profile_report.errors)
        )
    for warning in profile_report.warnings:
        logger.warning("Deployment profile warning: %s", warning)
    application.state.deployment_profile = profile_report.resolved

    from hippocampai.storage.local_store import create_memory_kv_store

    cache_store = await create_memory_kv_store(
        redis_url=config.redis_url,
        cache_ttl=config.redis_cache_ttl,
        max_connections=config.redis_max_connections,
        min_idle=config.redis_min_idle,
        backend=config.cache_backend,
        max_entries=config.local_cache_max_entries,
        max_bytes=config.local_cache_max_bytes,
    )
    application.state.cache_store = cache_store
    application.state.cache_backend = cache_store.backend_name
    raw_redis_client = cache_store.raw_client

    try:
        await initialize_auth_runtime(application, config, raw_redis_client=raw_redis_client)
        await initialize_audit_runtime(application)
        configure_websocket_runtime(application)
        application.state.prometheus_enabled = False
        logger.info(
            "Legacy API bootstrap ready (profile=%s, db_type=%s, cache=%s)",
            profile_report.resolved,
            config.db_type,
            cache_store.backend_name,
        )
        yield
    finally:
        await cache_store.close()
        await close_runtime_state(application)


app = FastAPI(
    title="HippocampAI API",
    description="Autonomous memory engine with hybrid retrieval",
    version="0.6.1",
    lifespan=lifespan,
)

# Mount Socket.IO app
socket_app = socketio.ASGIApp(sio, app)

_config = get_config()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_config.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-User-Id", "X-API-Key"],
)

# Authentication middleware uses the same AuthMiddleware as async_app.py so
# both server entrypoints go through the same auth path.
try:
    from hippocampai.api.middleware import (
        AuthMiddleware,
        BodySizeLimitMiddleware,
        RequestCorrelationMiddleware,
    )

    app.add_middleware(AuthMiddleware)
    # Same order as async_app.py: added after AuthMiddleware so it runs first
    # and caps bodies before auth/tenant parsing reads them.
    app.add_middleware(BodySizeLimitMiddleware, max_body_bytes=_config.max_request_body_bytes)
    app.add_middleware(RequestCorrelationMiddleware)
    logger.info("AuthMiddleware registered")
except ImportError as e:
    logger.warning(f"Could not load AuthMiddleware: {e}")

# Include intelligence routes
try:
    from hippocampai.api.intelligence_routes import router as intelligence_router

    app.include_router(intelligence_router)
    logger.info("Intelligence routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load intelligence routes: {e}")

# Include admin routes
try:
    from hippocampai.api.admin_routes import router as admin_router

    app.include_router(admin_router)
    logger.info("Admin routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load admin routes: {e}")

# Include collaboration routes
try:
    from hippocampai.api.collaboration_routes import router as collaboration_router

    app.include_router(collaboration_router)
    logger.info("Collaboration routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load collaboration routes: {e}")

# Include prediction routes
try:
    from hippocampai.api.prediction_routes import router as prediction_router

    app.include_router(prediction_router)
    logger.info("Prediction routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load prediction routes: {e}")

# Include healing routes
try:
    from hippocampai.api.healing_routes import router as healing_router

    app.include_router(healing_router)
    logger.info("Healing routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load healing routes: {e}")

# Include consolidation routes (Sleep Phase)
try:
    from hippocampai.api.consolidation_routes import router as consolidation_router

    app.include_router(consolidation_router)
    logger.info("Consolidation routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load consolidation routes: {e}")

# Include dashboard routes
try:
    from hippocampai.api.dashboard_routes import router as dashboard_router

    app.include_router(dashboard_router)
    logger.info("Dashboard routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load dashboard routes: {e}")

# Include auth/session routes
try:
    from hippocampai.api.auth_routes import router as auth_router

    app.include_router(auth_router)
    logger.info("Auth routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load auth routes: {e}")

# Include session management routes
try:
    from hippocampai.api.session_routes import router as session_router

    app.include_router(session_router)
    logger.info("Session management routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load session routes: {e}")

# Include compaction routes
try:
    from hippocampai.api.compaction_routes import router as compaction_router

    app.include_router(compaction_router)
    logger.info("Compaction routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load compaction routes: {e}")

# Include bi-temporal routes
try:
    from hippocampai.api.bitemporal_routes import router as bitemporal_router

    app.include_router(bitemporal_router)
    logger.info("Bi-temporal routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load bi-temporal routes: {e}")

# Include context assembly routes
try:
    from hippocampai.api.context_routes import router as context_router

    app.include_router(context_router)
    logger.info("Context assembly routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load context routes: {e}")


# Include feedback routes
try:
    from hippocampai.api.feedback_routes import router as feedback_router

    app.include_router(feedback_router)
    logger.info("Feedback routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load feedback routes: {e}")

# Include trigger routes
try:
    from hippocampai.api.trigger_routes import router as trigger_router

    app.include_router(trigger_router)
    logger.info("Trigger routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load trigger routes: {e}")

# Include procedural memory routes
try:
    from hippocampai.api.procedural_routes import router as procedural_router

    app.include_router(procedural_router)
    logger.info("Procedural memory routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load procedural memory routes: {e}")

# Include prospective memory routes
try:
    from hippocampai.api.prospective_routes import router as prospective_router

    app.include_router(prospective_router)
    logger.info("Prospective memory routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load prospective memory routes: {e}")

# Include migration routes
try:
    from hippocampai.api.migration_routes import router as migration_router

    app.include_router(migration_router)
    logger.info("Migration routes registered successfully")
except ImportError as e:
    logger.warning(f"Could not load migration routes: {e}")


# Request/Response models
class RememberRequest(BaseModel):
    text: str
    user_id: str
    session_id: Optional[str] = None
    type: Optional[str] = None  # Auto-detect if not provided
    importance: Optional[float] = None
    tags: Optional[list[str]] = None
    ttl_days: Optional[int] = None


class RecallRequest(BaseModel):
    query: str
    user_id: str
    session_id: Optional[str] = None
    k: int = 5
    filters: Optional[dict[str, Any]] = None


class ExtractRequest(BaseModel):
    conversation: str
    user_id: str
    session_id: Optional[str] = None


class UpdateMemoryRequest(BaseModel):
    memory_id: str
    text: Optional[str] = None
    importance: Optional[float] = None
    tags: Optional[list[str]] = None
    metadata: Optional[dict[str, Any]] = None
    expires_at: Optional[datetime] = None


class DeleteMemoryRequest(BaseModel):
    memory_id: str
    user_id: Optional[str] = None


class GetMemoriesRequest(BaseModel):
    user_id: str
    filters: Optional[dict[str, Any]] = None
    limit: int = 100
    offset: int = 0


class ExpireMemoriesRequest(BaseModel):
    user_id: Optional[str] = None


class BatchRememberRequest(BaseModel):
    memories: list[dict[str, Any]]


class BatchGetRequest(BaseModel):
    memory_ids: list[str]


class BatchDeleteRequest(BaseModel):
    memory_ids: list[str]


class DeduplicateRequest(BaseModel):
    user_id: str
    dry_run: bool = True


class ClassifyMemoryRequest(BaseModel):
    text: str
    user_id: Optional[str] = None


class ClassifyMemoryResponse(BaseModel):
    memory_type: str
    confidence: float
    confidence_level: str
    reasoning: str
    alternative_type: Optional[str] = None
    alternative_confidence: Optional[float] = None


# Prometheus metrics (optional enabled when prometheus-client is installed)
_get_metrics: Any = None
try:
    from hippocampai.monitoring.prometheus_metrics import (
        get_metrics as _prom_get_metrics,
    )

    _get_metrics = _prom_get_metrics
except Exception:
    pass


async def _require_owned_read(
    request: Request, client: MemoryClient = Depends(get_memory_client)
) -> None:
    from starlette.concurrency import run_in_threadpool

    actor, ids = await owned_memory_ids(request, write=False)
    if actor is not None:
        for memory_id in ids:
            memory = await run_in_threadpool(client.get_memory, memory_id, raise_on_error=True)
            require_memory_owner(actor, memory)


async def _require_owned_write(
    request: Request, client: MemoryClient = Depends(get_memory_client)
) -> None:
    from starlette.concurrency import run_in_threadpool

    actor, ids = await owned_memory_ids(request, write=True)
    if actor is not None:
        for memory_id in ids:
            memory = await run_in_threadpool(client.get_memory, memory_id, raise_on_error=True)
            require_memory_owner(actor, memory)


# Routes
@app.get("/healthz")
@app.get("/health")
def health_check() -> dict[str, str]:
    """Health check."""
    return {"status": "ok"}


@app.get("/metrics")
def prometheus_metrics() -> Response:
    """Prometheus metrics scrape endpoint."""
    if _get_metrics is None:
        raise HTTPException(status_code=501, detail="Prometheus metrics not available")
    return Response(content=_get_metrics(), media_type="text/plain")


@app.post(
    "/v1/memories:remember",
    response_model=Memory,
    dependencies=[Depends(require_write_user)],
)
def remember(request: RememberRequest, client: MemoryClient = Depends(get_memory_client)) -> Memory:
    """
    Store a memory with automatic type detection.

    If type is not provided, it will be automatically detected based on content patterns:
    - fact: Personal information, identity statements
    - preference: Likes, dislikes, opinions
    - goal: Intentions, aspirations, plans
    - habit: Routines, regular activities
    - event: Specific occurrences, meetings
    - context: General conversation (default)
    """
    try:
        # Automatic type detection if not provided (Agentic LLM-based with fallback)
        memory_type = request.type
        if not memory_type:
            from hippocampai.utils.agentic_classifier import get_agentic_classifier

            agentic_classifier = get_agentic_classifier(use_cache=True)
            result = agentic_classifier.classify_with_details(request.text)
            memory_type = result.memory_type.value
            logger.info(
                f"Agentic classification: {memory_type} (confidence: {result.confidence:.2f}, "
                f"reasoning: {result.reasoning[:80]}...) for text: {request.text[:50]}..."
            )

        memory = client.remember(
            text=request.text,
            user_id=request.user_id,
            session_id=request.session_id,
            type=memory_type,
            importance=request.importance,
            tags=request.tags,
            ttl_days=request.ttl_days,
        )
        return memory
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Remember failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/v1/memories:recall",
    response_model=list[RetrievalResult],
    dependencies=[Depends(require_read_user)],
)
def recall(
    request: RecallRequest, client: MemoryClient = Depends(get_memory_client)
) -> list[RetrievalResult]:
    """Retrieve memories."""
    config = get_config()
    from hippocampai.retrieval.query_plan import query_within_limits

    if not query_within_limits(
        request.query,
        max_chars=int(getattr(config, "query_max_chars", 4096)),
        max_tokens=int(getattr(config, "query_max_tokens", 512)),
    ):
        raise HTTPException(
            status_code=400,
            detail="Query exceeds configured size budget (QUERY_MAX_CHARS/QUERY_MAX_TOKENS)",
        )
    try:
        results: list[RetrievalResult] = client.recall(
            query=request.query,
            user_id=request.user_id,
            session_id=request.session_id,
            k=request.k,
            filters=request.filters,
        )
        return results
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Recall failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/v1/memories:extract",
    response_model=list[Memory],
    dependencies=[Depends(require_write_user)],
)
def extract(
    request: ExtractRequest, client: MemoryClient = Depends(get_memory_client)
) -> list[Memory]:
    """Extract memories from conversation."""
    try:
        memories: list[Memory] = client.extract_from_conversation(
            conversation=request.conversation,
            user_id=request.user_id,
            session_id=request.session_id,
        )
        return memories
    except Exception as e:
        logger.error(f"Extract failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.patch(
    "/v1/memories:update",
    response_model=Memory,
    dependencies=[Depends(_require_owned_write)],
)
def update_memory(
    request: UpdateMemoryRequest, client: MemoryClient = Depends(get_memory_client)
) -> Memory:
    """Update an existing memory."""
    try:
        memory = client.update_memory(
            memory_id=request.memory_id,
            text=request.text,
            importance=request.importance,
            tags=request.tags,
            metadata=request.metadata,
            expires_at=request.expires_at,
        )
        if memory is None:
            raise HTTPException(status_code=404, detail="Memory not found")
        return memory
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Update failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/v1/memories:delete", dependencies=[Depends(_require_owned_write)])
def delete_memory(
    request: DeleteMemoryRequest, client: MemoryClient = Depends(get_memory_client)
) -> dict[str, Any]:
    """Delete a memory."""
    try:
        deleted = client.delete_memory(
            memory_id=request.memory_id,
            user_id=request.user_id,
        )
        if not deleted:
            raise HTTPException(status_code=404, detail="Memory not found or unauthorized")
        return {"success": True, "memory_id": request.memory_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Delete failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get(
    "/v1/memories/{memory_id}",
    response_model=Memory,
    dependencies=[Depends(_require_owned_read)],
)
def get_memory_by_id(memory_id: str, client: MemoryClient = Depends(get_memory_client)) -> Memory:
    """Get a single memory by its ID."""
    try:
        memory = client.get_memory(memory_id)
        if memory is None:
            raise HTTPException(status_code=404, detail="Memory not found")
        return memory
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get memory by ID failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/v1/memories:get",
    response_model=list[Memory],
    dependencies=[Depends(require_read_user)],
)
def get_memories(
    request: GetMemoriesRequest, client: MemoryClient = Depends(get_memory_client)
) -> list[Memory]:
    """Get memories with advanced filtering."""
    try:
        memories: list[Memory] = client.get_memories(
            user_id=request.user_id,
            filters=request.filters,
            limit=request.limit,
            offset=request.offset,
        )
        return memories
    except Exception as e:
        logger.error(f"Get memories failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/memories:expire", dependencies=[Depends(require_write_user)])
def expire_memories(
    request: ExpireMemoriesRequest, client: MemoryClient = Depends(get_memory_client)
) -> dict[str, Any]:
    """Clean up expired memories."""
    try:
        expired_count = client.expire_memories(user_id=request.user_id)
        return {"success": True, "expired_count": expired_count}
    except Exception as e:
        logger.error(f"Expire memories failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/classify", response_model=ClassifyMemoryResponse)
def classify_memory(request: ClassifyMemoryRequest) -> ClassifyMemoryResponse:
    """
    Classify a memory text using the agentic LLM-based classifier.

    Returns the memory type, confidence score, reasoning, and alternative classification.
    Uses multi-step LLM reasoning for accurate classification with fallback to pattern matching.
    """
    try:
        from hippocampai.utils.agentic_classifier import get_agentic_classifier

        classifier = get_agentic_classifier(use_cache=True)
        result = classifier.classify_with_details(request.text)

        return ClassifyMemoryResponse(
            memory_type=result.memory_type.value,
            confidence=result.confidence,
            confidence_level=result.confidence_level.value.upper(),
            reasoning=result.reasoning,
            alternative_type=result.alternative_type.value if result.alternative_type else None,
            alternative_confidence=result.alternative_confidence,
        )
    except Exception as e:
        logger.error(f"Classification failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/v1/memories/batch",
    response_model=list[Memory],
    dependencies=[Depends(require_batch_create_users)],
)
def batch_remember(
    request: BatchRememberRequest, client: MemoryClient = Depends(get_memory_client)
) -> list[Memory]:
    """Store multiple memories in a single request."""
    results: list[Memory] = []
    errors: list[str] = []
    for mem in request.memories:
        try:
            text = mem.get("text", "")
            if not text:
                continue
            memory = client.remember(
                text=text,
                user_id=mem.get("user_id", ""),
                session_id=mem.get("session_id"),
                type=mem.get("type", "fact"),
                importance=mem.get("importance"),
                tags=mem.get("tags"),
            )
            results.append(memory)
        except Exception as e:
            errors.append(str(e))
    if errors:
        logger.warning(f"Batch remember had {len(errors)} errors: {errors[:3]}")
    return results


@app.post(
    "/v1/memories/batch/get",
    response_model=list[Memory],
    dependencies=[Depends(_require_owned_read)],
)
def batch_get_memories(
    request: BatchGetRequest, client: MemoryClient = Depends(get_memory_client)
) -> list[Memory]:
    """Get multiple memories by their IDs."""
    results: list[Memory] = []
    for memory_id in request.memory_ids:
        memory = client.get_memory(memory_id)
        if memory is not None:
            results.append(memory)
    return results


@app.post("/v1/memories/batch/delete", dependencies=[Depends(_require_owned_write)])
def batch_delete_memories(
    request: BatchDeleteRequest, client: MemoryClient = Depends(get_memory_client)
) -> dict[str, Any]:
    """Delete multiple memories by their IDs."""
    deleted: list[str] = []
    failed: list[str] = []
    for memory_id in request.memory_ids:
        try:
            client.delete_memory(memory_id)
            deleted.append(memory_id)
        except Exception as e:
            logger.warning(f"Failed to delete {memory_id}: {e}")
            failed.append(memory_id)
    return {"success": True, "deleted": len(deleted), "failed": len(failed)}


@app.post("/v1/memories/deduplicate", dependencies=[Depends(require_write_user)])
def deduplicate_memories(
    request: DeduplicateRequest, client: MemoryClient = Depends(get_memory_client)
) -> dict[str, Any]:
    """Find and optionally remove duplicate memories for a user."""
    try:
        memories = client.get_memories(user_id=request.user_id, limit=1000)
        duplicates: list[dict[str, Any]] = []
        removed = 0
        seen_ids: set[str] = set()

        for memory in memories:
            if memory.id in seen_ids:
                continue
            # Use the deduplicator to check each memory against the stored set
            action, dup_ids = client.deduplicator.check_duplicate(memory, request.user_id)
            if action in ("skip", "update") and dup_ids:
                dup_entry = {"memory_id": memory.id, "duplicate_ids": dup_ids, "action": action}
                duplicates.append(dup_entry)
                seen_ids.update(dup_ids)
                if not request.dry_run:
                    for dup_id in dup_ids:
                        try:
                            client.delete_memory(dup_id)
                            removed += 1
                        except Exception as e:
                            logger.warning(f"Failed to remove duplicate {dup_id}: {e}")

        return {
            "success": True,
            "user_id": request.user_id,
            "dry_run": request.dry_run,
            "duplicates_found": len(duplicates),
            "duplicates_removed": removed,
            "duplicates": duplicates,
        }
    except Exception as e:
        logger.error(f"Deduplication failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run FastAPI server with WebSocket support."""
    uvicorn.run(socket_app, host=host, port=port)


if __name__ == "__main__":
    run_server()
