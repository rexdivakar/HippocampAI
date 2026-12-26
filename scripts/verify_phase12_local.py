#!/usr/bin/env python3
"""Local Phase 12 verification: body limits, login throttling and log redaction."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

checks: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    checks.append(message)


async def async_checks() -> None:
    from hippocampai.audit import AuditAction, AuditLogger
    from hippocampai.auth.rate_limiter import LoginAttemptLimiter
    from hippocampai.deployment import validate_deployment_profile
    from hippocampai.utils.redaction import REDACTED, redact_secrets, redact_value

    limiter = LoginAttemptLimiter(max_attempts=2, window_seconds=60)
    key = LoginAttemptLimiter.make_key(ip_address="127.0.0.1", identifier="Admin@Example.com")
    check(
        "example.com" not in key and len(key) == 32,
        "login limiter key hashes IP/identifier without exposing email",
    )
    await limiter.record_failure(key)
    await limiter.record_failure(key)
    blocked, retry_after = await limiter.check(key)
    check(
        blocked and 0 < retry_after <= 60,
        "login limiter blocks after configured failure threshold",
    )
    await limiter.reset(key)
    check(await limiter.check(key) == (False, 0), "login limiter reset clears failures")

    redacted_text = redact_secrets(
        "Authorization: Bearer secret-token api_key=secret-key password=hunter2"
    )
    check(
        all(secret not in redacted_text for secret in ("secret-token", "secret-key", "hunter2"))
        and REDACTED in redacted_text,
        "string redaction removes bearer/api/password secrets",
    )
    safe_mapping = redact_value(
        {
            "email": "alice@example.com",
            "password": "pw",
            "tokens_used": 7,
            "nested": {"session_token": "tok", "text": "Bearer nested-token"},
        }
    )
    check(
        safe_mapping["email"] == "alice@example.com"
        and safe_mapping["password"] == REDACTED
        and safe_mapping["tokens_used"] == 7
        and safe_mapping["nested"]["session_token"] == REDACTED
        and "nested-token" not in safe_mapping["nested"]["text"],
        "mapping redaction redacts secrets recursively and preserves safe metrics",
    )
    audit = AuditLogger()
    event = await audit.log(
        action=AuditAction.SYSTEM_ERROR,
        description="failed with Bearer audit-token",
        metadata={"api_key": "audit-key", "safe": "value"},
        error_message="Authorization: Bearer error-token",
        success=False,
    )
    check(
        "audit-token" not in event.description
        and "error-token" not in event.error_message
        and event.metadata["api_key"] == REDACTED
        and event.metadata["safe"] == "value",
        "audit logger persists redacted description/metadata/errors",
    )

    profile = validate_deployment_profile(
        SimpleNamespace(
            deployment_profile="distributed",
            db_type="postgres",
            cache_backend="redis",
            jobs_backend="sqlite",
            postgres_password="hippocampai_secret",
            sqlite_path="data/auth.db",
            jobs_sqlite_path="data/jobs.db",
        )
    )
    check(
        not profile.valid
        and any("default PostgreSQL password" in error for error in profile.errors),
        "distributed profile rejects default PostgreSQL password",
    )


def sync_checks() -> None:
    from fastapi import FastAPI, Request
    from fastapi.testclient import TestClient

    from hippocampai.api.middleware import BodySizeLimitMiddleware

    app = FastAPI()
    app.add_middleware(BodySizeLimitMiddleware, max_body_bytes=12)

    @app.post("/echo")
    async def echo(request: Request) -> dict[str, int]:
        return {"size": len(await request.body())}

    client = TestClient(app)
    ok = client.post("/echo", content=b"small")
    check(ok.status_code == 200 and ok.json() == {"size": 5}, "bounded request body accepted")
    rejected = client.post("/echo", content=b"x" * 13)
    check(
        rejected.status_code == 413
        and rejected.json()["error"] == "Payload Too Large"
        and rejected.json()["max_bytes"] == 12,
        "oversized declared request body rejected with 413",
    )

    def chunked():
        yield b"x" * 8
        yield b"y" * 8

    streamed = client.post("/echo", content=chunked())
    check(streamed.status_code == 413, "chunked oversized request body rejected")


def main() -> int:
    sync_checks()
    asyncio.run(async_checks())
    print("Phase 12 local verification checks passed:")
    for item in checks:
        print(f"  [ok] {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
