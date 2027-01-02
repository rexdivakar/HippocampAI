"""FastAPI middleware for authentication and rate limiting."""

import json
import os
import re
import time
import uuid
from collections.abc import Iterator
from typing import Any, Callable, Optional, cast
from uuid import UUID

from fastapi import HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from hippocampai.auth.auth_service import AuthService
from hippocampai.auth.rate_limiter import RateLimiter

try:
    from hippocampai.utils.structured_logging import request_id_var as _log_request_id_var
except Exception:  # pragma: no cover - optional structured logging dependency
    _log_request_id_var = None

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_REQUEST_ID_HEADER = b"x-request-id"


class RequestCorrelationMiddleware:
    """Propagate or generate X-Request-ID and bind it to logs/request.state."""

    def __init__(self, app: Any) -> None:
        self.app = app

    @staticmethod
    def _resolve_request_id(scope: dict[str, Any]) -> tuple[str, bool]:
        for raw_name, raw_value in scope.get("headers") or []:
            if raw_name.lower() == _REQUEST_ID_HEADER:
                try:
                    candidate = raw_value.decode("latin-1").strip()
                except UnicodeError:
                    candidate = ""
                if _REQUEST_ID_RE.match(candidate):
                    return candidate, True
                break
        return str(uuid.uuid4()), False

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        request_id, _ = self._resolve_request_id(scope)
        state = scope.get("state")
        if not isinstance(state, dict):
            state = {}
            scope["state"] = state
        state["request_id"] = request_id

        token = None
        if _log_request_id_var is not None:
            token = _log_request_id_var.set(request_id)

        async def send_with_request_id(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                headers = [
                    (name, value)
                    for name, value in (message.get("headers") or [])
                    if name.lower() != _REQUEST_ID_HEADER
                ]
                headers.append((_REQUEST_ID_HEADER, request_id.encode("latin-1")))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            if _log_request_id_var is not None and token is not None:
                _log_request_id_var.reset(token)


class BodySizeLimitMiddleware:
    """Reject HTTP request bodies larger than configured byte limit (413).

    Pure ASGI middleware: checks declared Content-Length early and also buffers
    streamed/chunked request bodies up to the limit before replaying them to the
    application, so a missing or spoofed Content-Length cannot bypass the cap.
    """

    def __init__(self, app: Any, max_body_bytes: int = 10 * 1024 * 1024) -> None:
        if int(max_body_bytes) <= 0:
            raise ValueError("max_body_bytes must be > 0")
        self.app = app
        self.max_body_bytes = int(max_body_bytes)

    async def _reject(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        state = scope.get("state") or {}
        response = JSONResponse(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            content={
                "detail": "Request body too large",
                "error": "Payload Too Large",
                "message": "Request body too large",
                "max_bytes": self.max_body_bytes,
                "request_id": state.get("request_id") if isinstance(state, dict) else None,
            },
        )
        await response(scope, receive, send)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        raw_headers = scope.get("headers") or []
        for raw_name, raw_value in raw_headers:
            if raw_name.lower() == b"content-length":
                try:
                    declared = int(raw_value.decode("latin-1"))
                except (ValueError, UnicodeError):
                    break
                if declared > self.max_body_bytes:
                    await self._reject(scope, receive, send)
                    return
                break

        body = bytearray()
        while True:
            message = await receive()
            message_type = message.get("type")
            if message_type == "http.request":
                chunk = message.get("body", b"") or b""
                if chunk:
                    body.extend(chunk)
                    if len(body) > self.max_body_bytes:
                        await self._reject(scope, receive, send)
                        return
                if not message.get("more_body", False):
                    break
            elif message_type == "http.disconnect":
                break
            else:
                break

        body_bytes = bytes(body)
        delivered = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)


class AuthMiddleware(BaseHTTPMiddleware):
    """Authentication middleware for FastAPI.

    Handles:
    - Local mode bypass (controlled by USER_AUTH_ENABLED=false at startup only)
    - API key validation
    - Rate limiting
    - Request context injection
    """

    # Public endpoints that don't require authentication
    PUBLIC_PATHS = {
        "/health",
        "/healthz",
        "/docs",
        "/redoc",
        "/openapi.json",
        "/admin/login",
        "/auth/signup",
        "/auth/validate",
    }

    # Read-only operations exposed over POST keep memories:read scope.
    READ_ONLY_POST_PATHS = {
        "/v1/memories/query",
        "/v1/memories/recall",
        "/v1/memories/batch/get",
        "/v1/memories:recall",
        "/v1/memories:query",
        "/v1/memories:get",
        "/v1/context:assemble",
        "/v1/context:assemble/text",
        "/v1/conflicts/detect",
        "/v1/health/score",
        "/v1/bitemporal/facts:query",
        "/v1/bitemporal/facts:history",
        "/v1/bitemporal/facts:latest",
        "/v1/procedural/inject",
    }
    READ_ONLY_POST_PREFIXES = (
        "/v1/monitoring/",
        "/v1/observability/",
        "/v1/temporal/",
        "/v1/context/",
        "/v1/predictions/",
        "/v1/intelligence/",
        "/v1/healing/health",
        "/v1/conflicts/detect",
        "/v1/health/score",
        "/v1/bitemporal/facts:query",
        "/v1/bitemporal/facts:history",
        "/v1/bitemporal/facts:latest",
        "/api/consistency/status",
        "/api/consistency/operations",
        "/api/consistency/tombstones",
        "/api/diagnostics/capabilities",
    )

    # Endpoints that require administrator privileges. Admin routes intentionally
    # manage other users, so tenant binding is skipped for these prefixes.
    ADMIN_PATHS_PREFIX = [
        "/admin",
        "/api/admin",
        "/v1/admin",
    ]

    # Routes that either manage other users or validate credentials themselves.
    TENANT_SCOPE_EXEMPT_PREFIXES = (
        "/admin",
        "/api/admin",
        "/v1/admin",
        "/api/sessions",
        "/auth",
    )

    # Do not treat arbitrary memory metadata as an authorization identity.
    _TENANT_SCAN_EXCLUDED_KEYS = {"metadata", "payload", "config", "settings"}

    def __init__(
        self,
        app: Any,
        auth_service: Optional[AuthService] = None,
        rate_limiter: Optional[RateLimiter] = None,
        user_auth_enabled: Optional[bool] = None,
    ) -> None:
        """Initialize middleware.

        Args:
            app: FastAPI app
            auth_service: Authentication service (optional, will use app.state if not provided)
            rate_limiter: Rate limiter service (optional, will use app.state if not provided)
            user_auth_enabled: Whether to enforce authentication (False for local mode)
        """
        super().__init__(app)
        self._auth_service = auth_service
        self._rate_limiter = rate_limiter
        self._user_auth_enabled = user_auth_enabled

    def _get_auth_service(self, request: Request) -> Optional[AuthService]:
        """Get auth service from instance or app state."""
        if self._auth_service:
            return self._auth_service
        return getattr(request.app.state, "auth_service", None)

    def _get_rate_limiter(self, request: Request) -> Optional[RateLimiter]:
        """Get rate limiter from instance or app state."""
        if self._rate_limiter:
            return self._rate_limiter
        return getattr(request.app.state, "rate_limiter", None)

    def _get_user_auth_enabled(self, request: Request) -> bool:
        """Get user auth setting from app state, middleware, or environment."""
        if hasattr(request.app.state, "user_auth_enabled"):
            return cast(bool, request.app.state.user_auth_enabled)
        if self._user_auth_enabled is not None:
            return self._user_auth_enabled
        return os.getenv("USER_AUTH_ENABLED", "false").lower() == "true"

    @staticmethod
    def _set_local_state(request: Request) -> None:
        """Mark an explicitly auth-disabled request as trusted local mode."""
        request.state.user_id = None
        request.state.api_key_id = None
        request.state.tier = "local"
        request.state.is_local_mode = True
        request.state.is_admin = True
        request.state.scopes = ["*"]

    @classmethod
    def _is_public_path(cls, path: str) -> bool:
        return path in cls.PUBLIC_PATHS

    @classmethod
    def _required_scope(cls, request: Request) -> str:
        method = request.method.upper()
        if method in {"GET", "HEAD", "OPTIONS"}:
            return "memories:read"
        path = request.url.path.rstrip("/") or "/"
        if path in cls.READ_ONLY_POST_PATHS or any(
            path.startswith(prefix) for prefix in cls.READ_ONLY_POST_PREFIXES
        ):
            return "memories:read"
        return "memories:write"

    @classmethod
    def _declared_user_ids(cls, value: Any) -> Iterator[Any]:
        """Yield user-scoping identifiers from a JSON payload.

        Walks the payload with an explicit stack rather than recursion, so a
        deeply nested body can't raise ``RecursionError`` here.
        """
        stack: list[Any] = [value]
        while stack:
            current = stack.pop()
            if isinstance(current, dict):
                children: list[Any] = []
                for key, item in current.items():
                    if key == "user_id":
                        if item is not None:
                            yield item
                    elif key not in cls._TENANT_SCAN_EXCLUDED_KEYS and isinstance(
                        item, (dict, list)
                    ):
                        children.append(item)
                stack.extend(reversed(children))
            elif isinstance(current, list):
                stack.extend(item for item in reversed(current) if isinstance(item, (dict, list)))

    async def _enforce_tenant_scope(
        self, request: Request, key_data: dict[str, Any]
    ) -> Optional[JSONResponse]:
        """Bind client-supplied user IDs to the authenticated API-key principal."""
        path = request.url.path
        if any(path.startswith(prefix) for prefix in self.TENANT_SCOPE_EXEMPT_PREFIXES):
            return None

        actor = str(key_data["user_id"])
        required_scope = self._required_scope(request)
        if required_scope not in (key_data.get("scopes") or []):
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={
                    "detail": "Insufficient API key scope",
                    "error": "Forbidden",
                    "message": "Insufficient API key scope",
                },
            )

        declared: list[Any] = []
        if "user_id" in request.query_params:
            declared.extend(request.query_params.getlist("user_id"))
        if "user_id" in request.path_params:
            declared.append(request.path_params["user_id"])

        # Scan any body that parses as JSON, whatever its Content-Type says.
        # FastAPI also reads the body of application/*+json requests (e.g.
        # application/merge-patch+json) and, in older releases, of requests
        # with no Content-Type at all as JSON, so checking only
        # "application/json" let those requests act for another user.
        body = await request.body()
        if body:
            try:
                payload = json.loads(body)
            except (ValueError, UnicodeError):
                payload = None
            except RecursionError:
                # Too deeply nested to decode, so its user ids can't be checked.
                # No route can parse it either: refuse it cleanly (not a 500).
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={
                        "detail": "Request body is nested too deeply",
                        "error": "Bad Request",
                        "message": "Request body is nested too deeply",
                    },
                )
            if payload is not None:
                declared.extend(self._declared_user_ids(payload))

        for supplied in declared:
            if str(supplied) != actor:
                return JSONResponse(
                    status_code=status.HTTP_403_FORBIDDEN,
                    content={
                        "detail": "User scope mismatch",
                        "error": "Forbidden",
                        "message": "Request user_id must match the authenticated principal",
                    },
                )
        return None

    def _extract_api_key(self, request: Request) -> tuple[Optional[str], Optional[JSONResponse]]:
        """Extract API key from Authorization header. Returns (api_key, error_response)."""
        authorization = request.headers.get("Authorization")
        if not authorization:
            return None, JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={
                    "error": "Authentication required",
                    "message": "Missing Authorization header. Provide 'Authorization: Bearer <api_key>'",
                },
                headers={"WWW-Authenticate": "Bearer"},
            )
        if not authorization.startswith("Bearer "):
            return None, JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={
                    "error": "Invalid authorization format",
                    "message": "Authorization header must be 'Bearer <api_key>'",
                },
            )
        return authorization.replace("Bearer ", "").strip(), None

    async def _check_admin_access(
        self, request: Request, auth_service: AuthService, user_id: str
    ) -> Optional[JSONResponse]:
        """Check admin access for admin endpoints. Returns error response if denied."""
        is_admin_endpoint = any(
            request.url.path.startswith(prefix) for prefix in self.ADMIN_PATHS_PREFIX
        )
        if not is_admin_endpoint:
            return None
        try:
            user = await auth_service.get_user(UUID(str(user_id)))
        except Exception:
            user = None
        request.state.is_admin = bool(user and user.is_admin)
        if not user or not user.is_admin:
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={
                    "error": "Admin access required",
                    "message": "This endpoint requires administrator privileges",
                },
            )
        return None

    async def _check_rate_limit(
        self, request: Request, rate_limiter: Optional[RateLimiter], key_data: dict
    ) -> Optional[JSONResponse]:
        """Check rate limits. Returns error response if exceeded."""
        if key_data["tier"] == "admin" or not rate_limiter:
            return None
        allowed, rate_info = await rate_limiter.check_rate_limit(
            key_data["api_key_id"], key_data["tier"]
        )
        if allowed:
            request.state.rate_limit_info = rate_info
            return None
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={
                "error": "Rate limit exceeded",
                "message": f"Rate limit of {rate_info.limit} requests per {rate_info.window} exceeded",
                "limit": rate_info.limit,
                "remaining": rate_info.remaining,
                "reset_at": rate_info.reset_at,
                "window": rate_info.window,
            },
            headers={
                "X-RateLimit-Limit": str(rate_info.limit),
                "X-RateLimit-Remaining": str(rate_info.remaining),
                "X-RateLimit-Reset": str(rate_info.reset_at),
                "Retry-After": str(max(1, rate_info.reset_at - int(time.time()))),
            },
        )

    async def _log_api_usage(
        self,
        request: Request,
        auth_service: Optional[AuthService],
        status_code: int,
        start_time: float,
        response: Optional[Response] = None,
    ) -> None:
        """Log API usage."""
        if not hasattr(request.state, "api_key_id") or not auth_service:
            return
        tokens_used = getattr(request.state, "tokens_used", 0)
        if response and "X-Tokens-Used" in response.headers:
            try:
                tokens_used = int(response.headers["X-Tokens-Used"])
            except (ValueError, TypeError):
                pass
        await auth_service.log_api_usage(
            api_key_id=request.state.api_key_id,
            endpoint=request.url.path,
            method=request.method,
            status_code=status_code,
            tokens_used=tokens_used,
            response_time_ms=(time.time() - start_time) * 1000,
        )

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process request through authentication and rate limiting."""
        # Skip authentication for public paths
        if self._is_public_path(request.url.path):
            return cast(Response, await call_next(request))

        auth_service = self._get_auth_service(request)
        rate_limiter = self._get_rate_limiter(request)
        user_auth_enabled = self._get_user_auth_enabled(request)

        auth_required = (
            os.getenv("USER_AUTH_ENABLED", "false").lower() == "true"
            or user_auth_enabled
            or getattr(request.app.state, "user_auth_enabled", False)
        )
        # Local mode: auth disabled at startup via USER_AUTH_ENABLED=false.
        # This is the only supported bypass; request headers cannot override it.
        if not auth_required:
            self._set_local_state(request)
            return cast(Response, await call_next(request))
        if not auth_service:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"error": "Authentication service unavailable"},
            )

        start_time = time.time()

        # Extract and validate API key
        api_key, error_response = self._extract_api_key(request)
        if error_response or api_key is None:
            return error_response or JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"error": "Authentication required", "message": "API key is required"},
            )

        key_data = await auth_service.validate_api_key(api_key)
        if not key_data:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={
                    "error": "Invalid API key",
                    "message": "The provided API key is invalid, expired, or has been revoked",
                },
            )

        # Inject authentication context
        request.state.user_id = key_data["user_id"]
        request.state.api_key_id = key_data["api_key_id"]
        request.state.tier = key_data["tier"]
        request.state.scopes = key_data["scopes"]
        request.state.is_local_mode = False
        request.state.is_admin = None

        # Check admin access on admin-prefixed endpoints
        admin_error = await self._check_admin_access(request, auth_service, key_data["user_id"])
        if admin_error:
            return admin_error

        # Bind any user-scoped query/body identifiers to the authenticated principal
        scope_error = await self._enforce_tenant_scope(request, key_data)
        if scope_error:
            return scope_error

        # Check rate limits
        rate_error = await self._check_rate_limit(request, rate_limiter, key_data)
        if rate_error:
            return rate_error

        # Call next handler
        try:
            response = await call_next(request)

            # Add rate limit headers to response
            if hasattr(request.state, "rate_limit_info"):
                rate_info = request.state.rate_limit_info
                response.headers["X-RateLimit-Limit"] = str(rate_info.limit)
                response.headers["X-RateLimit-Remaining"] = str(rate_info.remaining)
                response.headers["X-RateLimit-Reset"] = str(rate_info.reset_at)

            await self._log_api_usage(
                request, auth_service, response.status_code, start_time, response
            )
            return cast(Response, response)

        except HTTPException as e:
            await self._log_api_usage(request, auth_service, e.status_code, start_time)
            raise


async def is_admin_request(request: Request) -> bool:
    """Return True only for explicitly trusted local mode or authenticated admins."""
    if getattr(request.state, "is_local_mode", False):
        return True
    user_id = getattr(request.state, "user_id", None)
    if user_id is None:
        return False
    cached = getattr(request.state, "is_admin", None)
    if isinstance(cached, bool):
        return cached
    auth_service = getattr(request.app.state, "auth_service", None)
    if auth_service is None:
        request.state.is_admin = False
        return False
    try:
        user = await auth_service.get_user(UUID(str(user_id)))
    except Exception:
        request.state.is_admin = False
        return False
    is_admin = bool(user and getattr(user, "is_admin", False))
    request.state.is_admin = is_admin
    return is_admin


async def require_admin(request: Request) -> None:
    """Dependency to require a verified administrator principal."""
    if getattr(request.state, "is_local_mode", False):
        return
    if getattr(request.state, "user_id", None) is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )
    if not await is_admin_request(request):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )


async def require_scope(request: Request, required_scope: str) -> None:
    """Dependency to require specific scope.

    Args:
        request: FastAPI request with state
        required_scope: Required scope (e.g., 'memories:write')

    Raises:
        HTTPException: If user doesn't have required scope
    """
    # Local mode has all scopes
    if hasattr(request.state, "is_local_mode") and request.state.is_local_mode:
        return

    # Check authentication
    if not hasattr(request.state, "scopes"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )

    # Check scope
    if required_scope not in request.state.scopes:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Missing required scope: {required_scope}",
        )
