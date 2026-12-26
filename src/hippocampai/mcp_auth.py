"""Authentication middleware for remote MCP transports."""

from __future__ import annotations

import hmac
from typing import Any

from starlette.responses import JSONResponse


class BearerTokenMiddleware:
    """Require a static bearer token for HTTP/SSE/streamable-HTTP MCP routes.

    Used only when an operator explicitly enables a remote MCP transport with
    ``MCP_AUTH_TOKEN``. Non-loopback binds require a token in ``build_remote_app``.
    """

    def __init__(self, app: Any, token: str) -> None:
        if not token:
            raise ValueError("BearerTokenMiddleware requires a non-empty token")
        self.app = app
        self._token = token

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers = {name.lower(): value for name, value in (scope.get("headers") or [])}
        raw_auth = headers.get(b"authorization", b"")
        try:
            value = raw_auth.decode("latin-1")
        except UnicodeError:
            value = ""
        supplied = value[7:] if value.startswith("Bearer ") else ""
        if not supplied or not hmac.compare_digest(supplied, self._token):
            response = JSONResponse(
                status_code=401,
                content={
                    "detail": "Authentication required",
                    "message": "Provide Authorization: Bearer <MCP_AUTH_TOKEN>",
                },
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)
