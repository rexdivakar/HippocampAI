"""Shared runtime bootstrap helpers for FastAPI entrypoints."""

from __future__ import annotations

import logging
import os
from typing import Any

from hippocampai.config import Config

logger = logging.getLogger(__name__)


def user_auth_enabled_from_env() -> bool:
    """Return whether authentication is enabled for this process."""
    return os.getenv("USER_AUTH_ENABLED", "false").lower() == "true"


async def initialize_auth_runtime(
    app: Any,
    config: Config,
    *,
    raw_redis_client: Any = None,
) -> bool:
    """Initialize auth DB pool, rate limiters and login throttling on app state.

    Shared by the async API and the legacy compatibility API so both enforce
    the same deployment metadata/auth behavior. Returns the effective
    ``user_auth_enabled`` flag.
    """
    user_auth_enabled = user_auth_enabled_from_env()
    try:
        from hippocampai.auth.auth_service import AuthService
        from hippocampai.auth.db import create_db_pool
        from hippocampai.auth.rate_limiter import (
            LocalRateLimiter,
            LoginAttemptLimiter,
            RateLimiter,
        )

        db_pool = await create_db_pool(
            db_type=config.db_type,
            pg_host=config.postgres_host,
            pg_port=config.postgres_port,
            pg_database=config.postgres_db,
            pg_user=config.postgres_user,
            pg_password=config.postgres_password,
            pg_min_size=2,
            pg_max_size=10,
            sqlite_path=config.sqlite_path,
        )
        app.state.db_pool = db_pool
        app.state.auth_service = AuthService(db_pool)
        app.state.db_type = config.db_type
        if raw_redis_client is not None:
            app.state.rate_limiter = RateLimiter(raw_redis_client)
            app.state.rate_limiter_backend = "redis"
        else:
            app.state.rate_limiter = LocalRateLimiter()
            app.state.rate_limiter_backend = "local"
        app.state.login_limiter = LoginAttemptLimiter(
            max_attempts=config.auth_login_max_attempts,
            window_seconds=config.auth_login_window_seconds,
            redis=raw_redis_client,
        )
        app.state.user_auth_enabled = user_auth_enabled
        logger.info(
            "AuthService initialized (db_type=%s, user_auth_enabled=%s)",
            config.db_type,
            user_auth_enabled,
        )
        logger.info("RateLimiter initialized (backend=%s)", app.state.rate_limiter_backend)
    except Exception as exc:
        logger.warning("Could not initialize AuthService/RateLimiter: %s", type(exc).__name__)
        app.state.auth_service = None
        app.state.rate_limiter = None
        app.state.login_limiter = None
        app.state.user_auth_enabled = user_auth_enabled
        if user_auth_enabled:
            configure_websocket_runtime(app)
            raise RuntimeError("Required authentication backend is unavailable") from exc
    return user_auth_enabled


async def initialize_audit_runtime(app: Any) -> None:
    """Attach structured audit logging/retention when the audit table exists."""
    from hippocampai.audit import AuditLogger, RetentionManager

    audit_pool = getattr(app.state, "db_pool", None)
    if audit_pool is not None:
        try:
            async with audit_pool.acquire() as conn:
                await conn.fetchrow("SELECT 1 FROM audit_logs LIMIT 1")
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Structured audit_logs table unavailable; using in-memory audit logger (%s)",
                type(exc).__name__,
            )
            audit_pool = None
    app.state.audit_logger = AuditLogger(db_pool=audit_pool)
    app.state.retention_manager = RetentionManager(db_pool=audit_pool)


def configure_websocket_runtime(app: Any) -> None:
    """Bind Socket.IO auth configuration to app auth state."""
    try:
        from hippocampai.api.websocket import configure_websocket_auth

        configure_websocket_auth(
            getattr(app.state, "auth_service", None),
            user_auth_enabled=bool(getattr(app.state, "user_auth_enabled", False)),
        )
    except Exception:
        logger.exception("Could not configure Socket.IO authentication")


async def close_runtime_state(app: Any) -> None:
    """Close metadata DB pool attached during startup."""
    db_pool = getattr(app.state, "db_pool", None)
    if db_pool is not None:
        await db_pool.close()
        app.state.db_pool = None
        logger.info("Database connection pool closed")
