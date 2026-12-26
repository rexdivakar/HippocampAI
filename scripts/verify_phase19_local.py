#!/usr/bin/env python3
"""Local Phase 19 verification: final hardening features."""

import asyncio
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

checks: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    checks.append(message)


async def main() -> int:
    from hippocampai.api import diagnostics_routes
    from hippocampai.audit import AuditAction, AuditLogger
    from hippocampai.config import Config
    from hippocampai.jobs.queue import SQLiteJobQueue
    from hippocampai.mcp_auth import BearerTokenMiddleware
    from hippocampai.models.memory import Memory, MemoryType, is_active_payload
    from hippocampai.models.search import RetentionPolicy
    from hippocampai.utils.structured_logging import clear_request_id, set_request_id

    with tempfile.TemporaryDirectory(prefix="hippocampai-phase19-") as tmp:
        queue = SQLiteJobQueue(str(Path(tmp) / "jobs.db"))
        await queue.connect()
        try:
            base = datetime(2026, 1, 1, tzinfo=timezone.utc)
            old = await queue.enqueue("old", {}, run_at=base)
            await queue.cancel_job(old.id, now=base)
            pending = await queue.enqueue("pending", {}, run_at=base + timedelta(days=60))
            pruned = await queue.prune_terminal_jobs(
                older_than_seconds=30 * 86400,
                now=base + timedelta(days=60),
            )
            check(
                pruned == 1
                and await queue.get_job(old.id) is None
                and await queue.get_job(pending.id) is not None,
                "terminal job pruning deletes only aged terminal rows",
            )
        finally:
            await queue.close()

    app = FastAPI()
    app.add_middleware(BearerTokenMiddleware, token="phase19-token")

    @app.get("/protected")
    async def protected():
        return {"ok": True}

    client = TestClient(app)
    check(
        client.get("/protected").status_code == 401, "MCP bearer middleware rejects missing token"
    )
    ok = client.get("/protected", headers={"Authorization": "Bearer phase19-token"})
    check(ok.status_code == 200 and ok.json() == {"ok": True}, "MCP bearer accepts valid token")

    old_iso = (datetime.now(timezone.utc) - timedelta(days=90)).isoformat()
    policy = RetentionPolicy(
        name="adaptive", retention_days=30, min_utility_score=0.7, min_novelty_score=0.5
    )
    high = policy.explain(
        {
            "created_at": old_iso,
            "metadata": {"utility_score": 0.9, "novelty_score": 0.2},
        }
    )
    low = policy.explain(
        {
            "created_at": old_iso,
            "metadata": {"utility_score": 0.1, "novelty_score": 0.1},
        }
    )
    check(
        high["reason"] == "utility_score_preserved" and low["decision"] == "delete",
        "adaptive retention preserves high utility and deletes low-score memory",
    )

    poisoned = Memory(
        text="poison",
        user_id="alice",
        type=MemoryType.FACT,
        metadata={"quarantined": True},
    )
    check(
        poisoned.is_quarantined is True
        and is_active_payload(poisoned.model_dump(mode="json")) is False,
        "quarantine metadata hides memory from active payload/retrieval",
    )

    audit = AuditLogger()
    set_request_id("phase19-req")
    try:
        event = await audit.log(
            action=AuditAction.ADMIN_ACCESS,
            description="ops",
            metadata={"safe": "v"},
        )
    finally:
        clear_request_id()
    check(event.metadata.get("request_id") == "phase19-req", "audit event carries request_id")

    config = Config(_env_file=None)
    config.postgres_password = "hidden-password"
    original = diagnostics_routes.get_config
    diagnostics_routes.get_config = lambda: config
    try:
        caps = await diagnostics_routes.get_capabilities(
            SimpleNamespace(
                app=SimpleNamespace(
                    state=SimpleNamespace(
                        deployment_profile="standalone",
                        cache_backend="local",
                        lifecycle_store=object(),
                        background_tasks=object(),
                        user_auth_enabled=False,
                    )
                )
            )
        )
    finally:
        diagnostics_routes.get_config = original
    check(
        caps["deployment_profile"] == "standalone"
        and "hidden-password" not in str(caps)
        and caps["jobs"]["retention_days"] == config.jobs_retention_days,
        "capability matrix reports backends without secrets",
    )

    check(
        Config(_env_file=None).retrieval_max_per_session == 0
        and Config(_env_file=None).jobs_retention_days == 30,
        "Phase 19 defaults preserve existing behavior",
    )

    print("Phase 19 local verification checks passed:")
    for item in checks:
        print(f"  [ok] {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
