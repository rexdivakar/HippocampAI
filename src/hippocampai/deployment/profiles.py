"""Deployment profile resolution and validation.

Profiles:
- ``embedded``: Python library/SDK only; not valid for the HTTP API server.
- ``standalone``: single-node self-contained API (SQLite metadata, local cache
  fallback, SQLite durable jobs) with optional Redis acceleration.
- ``distributed``: shared multi-worker API using PostgreSQL metadata and Redis
  cache/coordination; SQLite durable jobs remain single-owner and require a
  single API worker unless an external scheduler/Celery/RQ is used.
- ``auto`` (default): infer standalone for SQLite metadata or distributed for
  PostgreSQL metadata, preserving existing configuration compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

PROFILE_CHOICES = ("auto", "embedded", "standalone", "distributed")


@dataclass(frozen=True)
class ProfileReport:
    """Result of resolving/validating a configuration's deployment profile."""

    requested: str
    resolved: str
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "resolved": self.resolved,
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def resolve_deployment_profile(config: Any) -> str:
    """Resolve the requested profile (auto -> standalone|distributed)."""
    requested = str(getattr(config, "deployment_profile", "auto") or "auto").strip().lower()
    if requested == "auto":
        return (
            "distributed"
            if str(getattr(config, "db_type", "sqlite")).lower() == "postgres"
            else "standalone"
        )
    return requested


def validate_deployment_profile(config: Any, *, api_server: bool = True) -> ProfileReport:
    """Validate configuration against the resolved deployment profile."""
    requested = str(getattr(config, "deployment_profile", "auto") or "auto").strip().lower()
    resolved = resolve_deployment_profile(config)
    errors: list[str] = []
    warnings: list[str] = []

    if requested not in PROFILE_CHOICES:
        errors.append(
            f"Unsupported DEPLOYMENT_PROFILE={requested!r}; choose one of {list(PROFILE_CHOICES)}"
        )
        return ProfileReport(requested, resolved, tuple(errors), tuple(warnings))

    db_type = str(getattr(config, "db_type", "sqlite")).lower()
    cache_backend = str(getattr(config, "cache_backend", "auto")).lower()
    jobs_backend = str(getattr(config, "jobs_backend", "sqlite")).lower()

    if resolved == "embedded":
        if api_server:
            errors.append(
                "DEPLOYMENT_PROFILE=embedded is library-only; use 'standalone' or "
                "'distributed' to run the HTTP API server"
            )
    elif resolved == "standalone":
        if db_type != "sqlite":
            errors.append("DEPLOYMENT_PROFILE=standalone requires DB_TYPE=sqlite")
        if jobs_backend != "sqlite":
            warnings.append(
                "standalone usually uses JOBS_BACKEND=sqlite for durable local maintenance jobs"
            )
        if cache_backend == "redis":
            warnings.append(
                "CACHE_BACKEND=redis makes Redis required even in the standalone profile; "
                "use auto/local for a self-contained node"
            )
    elif resolved == "distributed":
        if db_type != "postgres":
            errors.append("DEPLOYMENT_PROFILE=distributed requires DB_TYPE=postgres")
        if cache_backend == "local":
            errors.append(
                "DEPLOYMENT_PROFILE=distributed requires shared Redis cache; "
                "CACHE_BACKEND=local is unsafe across workers"
            )
        elif cache_backend == "auto":
            warnings.append(
                "CACHE_BACKEND=auto can silently fall back to a process-local cache if Redis "
                "fails; set CACHE_BACKEND=redis for distributed deployments"
            )
        if jobs_backend == "sqlite":
            warnings.append(
                "SQLite durable jobs are single-process; run one API worker or set "
                "JOBS_BACKEND=postgres/Celery/RQ for multi-worker distributed maintenance"
            )
        if jobs_backend == "memory":
            warnings.append(
                "JOBS_BACKEND=memory is not durable; use sqlite (one worker) or postgres"
            )

    if db_type == "postgres" and str(
        getattr(config, "postgres_password", "")
    ) in ("", "hippocampai_secret"):
        message = (
            "SECURITY: using the default PostgreSQL password or an empty password "
            "(legacy default 'hippocampai_secret'); set POSTGRES_PASSWORD to a strong secret"
        )
        if resolved == "distributed":
            errors.append(message)
        else:
            warnings.append(message)

    if not getattr(config, "sqlite_path", ""):
        errors.append("SQLITE_PATH must not be empty when SQLite metadata is configured")
    if jobs_backend == "sqlite" and not getattr(config, "jobs_sqlite_path", ""):
        errors.append("JOBS_SQLITE_PATH must not be empty when JOBS_BACKEND=sqlite")
    if jobs_backend == "postgres" and db_type != "postgres":
        errors.append("JOBS_BACKEND=postgres requires DB_TYPE=postgres / PostgreSQL configuration")

    return ProfileReport(requested, resolved, tuple(errors), tuple(warnings))
