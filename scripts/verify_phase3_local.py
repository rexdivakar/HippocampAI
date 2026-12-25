#!/usr/bin/env python3
"""End-to-end local verification of Phase 3 storage/runtime isolation.

Preconditions:
- A disposable local Qdrant is reachable at QDRANT_URL (default http://127.0.0.1:6333).
- Redis/PostgreSQL are NOT required; this script forces SQLite auth metadata,
  process-local cache/rate limiting and durable SQLite background jobs.

Seeds an admin in SQLite, exercises the API through TestClient (auth, admin
users/keys, cache, memory CRUD/recall, audit, usage, durable jobs), verifies
persistence across an app restart, then cleans only Qdrant collections created
by this run plus temporary SQLite files.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

if str(Path(__file__).resolve().parents[1] / "src") not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

TMP_DIR = Path(tempfile.mkdtemp(prefix="hippocampai-phase3-e2e-"))
NAMESPACE = f"phase3e2e_{uuid4().hex[:10]}"
SQLITE_PATH = str(TMP_DIR / "auth.db")
JOBS_PATH = str(TMP_DIR / "jobs.db")
QDRANT_URL = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")

os.environ.update(
    {
        "QDRANT_URL": QDRANT_URL,
        "QDRANT_API_KEY": QDRANT_API_KEY,
        "COLLECTION_FACTS": f"{NAMESPACE}_facts",
        "COLLECTION_PREFS": f"{NAMESPACE}_prefs",
        "DB_TYPE": "sqlite",
        "SQLITE_PATH": SQLITE_PATH,
        "CACHE_BACKEND": "local",
        "REDIS_URL": "redis://127.0.0.1:1/0",
        "JOBS_BACKEND": "sqlite",
        "JOBS_SQLITE_PATH": JOBS_PATH,
        "JOBS_POLL_SECONDS": "0.05",
        "EXPIRATION_INTERVAL_HOURS": "1",
        "USER_AUTH_ENABLED": "true",
        "AUTH_ENABLED": "true",
        "LLM_PROVIDER": "none",
        "ALLOW_CLOUD": "false",
        "HIPPOCAMPAI_USER_AUTH": "false",
        "ENABLE_SCHEDULER": "false",
        "ENABLE_REALTIME_GRAPH": "false",
        "ENABLE_GRAPH_RETRIEVAL": "false",
        "ENABLE_TRIGGERS": "false",
    }
)


def _seed_admin() -> tuple[str, str]:
    from hippocampai.auth.auth_service import AuthService
    from hippocampai.auth.db import create_db_pool
    from hippocampai.auth.models import APIKeyCreate, UserCreate

    async def seed() -> tuple[str, str]:
        pool = await create_db_pool(db_type="sqlite", sqlite_path=SQLITE_PATH)
        try:
            service = AuthService(pool)
            admin = await service.create_user(
                UserCreate(
                    email="admin@phase3example.com",
                    password="adminpassword123",
                    full_name="Phase 3 Admin",
                    is_admin=True,
                )
            )
            key = await service.create_api_key(
                admin.id,
                APIKeyCreate(
                    name="Phase 3 E2E Admin",
                    scopes=["memories:read", "memories:write"],
                    rate_limit_tier="admin",
                ),
            )
            return str(admin.id), key.secret_key
        finally:
            await pool.close()

    return asyncio.run(seed())


def _qdrant_collections() -> set[str]:
    from qdrant_client import QdrantClient

    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None, timeout=10)
    return {c.name for c in client.get_collections().collections}


def _cleanup_qdrant(before: set[str]) -> list[str]:
    from qdrant_client import QdrantClient

    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None, timeout=10)
    after = {c.name for c in client.get_collections().collections}
    fixed = {"hippocampai_sessions", "hippocampai_bitemporal_facts"}
    removable = [
        name for name in sorted(after - before) if name.startswith(f"{NAMESPACE}_") or name in fixed
    ]
    for name in removable:
        client.delete_collection(collection_name=name)
    return removable


async def _inspect_persisted_job() -> dict[str, object] | None:
    from hippocampai.jobs.queue import SQLiteJobQueue

    queue = SQLiteJobQueue(JOBS_PATH)
    await queue.connect()
    try:
        job = await queue.get_job_by_key("maintenance:expiration")
        return job.to_dict() if job else None
    finally:
        await queue.close()


async def _enqueue_due_job() -> str:
    from hippocampai.jobs.queue import SQLiteJobQueue

    queue = SQLiteJobQueue(JOBS_PATH)
    await queue.connect()
    try:
        job = await queue.enqueue(
            "expire_memories",
            {},
            run_at=datetime.now(timezone.utc) - timedelta(seconds=1),
            max_retries=1,
        )
        return job.id
    finally:
        await queue.close()


def main() -> int:
    from fastapi.testclient import TestClient

    from hippocampai.api.async_app import app

    before_collections = _qdrant_collections()
    admin_id, admin_key = _seed_admin()
    headers = {"Authorization": f"Bearer {admin_key}"}
    checks: list[str] = []
    audit_count = 0
    user_id = ""
    removed: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            raise AssertionError(message)
        checks.append(message)

    try:
        with TestClient(app) as client:
            check(client.get("/healthz").status_code == 200, "healthz responds")
            check(app.state.db_type == "sqlite", "auth metadata uses SQLite")
            check(app.state.cache_backend == "local", "cache uses process-local backend")
            check(
                app.state.rate_limiter_backend == "local",
                "rate limiter uses process-local backend",
            )
            check(
                app.state.audit_logger.db_pool is not None,
                "audit logger persists to SQLite",
            )
            check(app.state.job_queue is not None, "durable SQLite job queue initialized")
            check(Path(SQLITE_PATH).exists(), "SQLite auth DB file created")
            check(Path(JOBS_PATH).exists(), "SQLite jobs DB file created")

            login = client.post(
                "/admin/login",
                headers=headers,
                json={"email": "admin@phase3example.com", "password": "adminpassword123"},
            )
            check(login.status_code == 200, f"admin login succeeds ({login.status_code})")
            session_token = login.json()["session_token"]

            created_user = client.post(
                "/admin/users",
                headers=headers,
                json={
                    "email": "user@phase3example.com",
                    "password": "userpassword123",
                    "full_name": "Phase 3 User",
                },
            )
            check(
                created_user.status_code == 201,
                f"admin creates user via SQLite ({created_user.status_code})",
            )
            user_id = created_user.json()["id"]
            users = client.get("/admin/users", headers=headers)
            check(
                users.status_code == 200 and len(users.json()) >= 2,
                "admin lists persisted SQLite users",
            )

            created_key = client.post(
                f"/admin/users/{user_id}/api-keys",
                headers=headers,
                json={
                    "name": "Phase 3 User Key",
                    "scopes": ["memories:read", "memories:write"],
                },
            )
            check(
                created_key.status_code == 201,
                f"admin creates user API key ({created_key.status_code})",
            )
            user_key = created_key.json()["secret_key"]
            user_headers = {"Authorization": f"Bearer {user_key}"}

            user_usage = client.get(f"/api/usage/me?user_id={user_id}", headers=user_headers)
            check(
                user_usage.status_code == 200,
                f"SQLite API key authenticates user usage endpoint ({user_usage.status_code})",
            )
            check(
                client.get("/admin/statistics/users", headers=headers).status_code == 200,
                "SQLite user statistics view works through API",
            )
            check(
                client.get("/admin/statistics/api-keys", headers=headers).status_code == 200,
                "SQLite API key statistics view works through API",
            )

            create = client.post(
                "/v1/memories",
                headers=headers,
                json={
                    "text": "Phase 3 local memory end-to-end",
                    "user_id": admin_id,
                    "type": "fact",
                    "importance": 5.0,
                    "tags": ["phase3"],
                },
            )
            check(
                create.status_code == 201,
                f"memory create succeeds with local cache/SQLite auth ({create.status_code})",
            )
            memory_id = create.json()["id"]

            stats = client.get("/stats", headers=headers)
            check(
                stats.status_code == 200 and stats.json()["memory_keys"] >= 1,
                "memory is cached in the process-local cache",
            )

            fetched = client.get(f"/v1/memories/{memory_id}", headers=headers)
            check(
                fetched.status_code == 200
                and fetched.json()["text"] == "Phase 3 local memory end-to-end",
                "memory fetch returns stored memory",
            )

            recall = client.post(
                "/v1/memories/recall",
                headers=headers,
                json={
                    "query": "Phase 3 local memory end-to-end",
                    "user_id": admin_id,
                    "k": 5,
                },
            )
            recalled_ids = (
                [item.get("memory", {}).get("id") for item in recall.json()]
                if recall.status_code == 200
                else []
            )
            check(
                recall.status_code == 200 and memory_id in recalled_ids,
                "memory recall returns the created memory",
            )

            updated = client.patch(
                f"/v1/memories/{memory_id}",
                headers=headers,
                json={"text": "Phase 3 local memory updated"},
            )
            check(
                updated.status_code == 200
                and updated.json()["text"] == "Phase 3 local memory updated",
                "memory update succeeds",
            )

            deleted = client.delete(f"/v1/memories/{memory_id}?user_id={admin_id}", headers=headers)
            check(deleted.status_code == 200, "memory delete succeeds")
            check(
                client.get(f"/v1/memories/{memory_id}", headers=headers).status_code == 404,
                "deleted memory is no longer returned",
            )

            audit = client.get("/api/audit/logs?page_size=100", headers=headers)
            check(audit.status_code == 200, f"audit logs API works ({audit.status_code})")
            audit_data = audit.json()
            audit_actions = {event["action"] for event in audit_data["events"]}
            audit_count = audit_data["total_count"]
            check(
                {"login", "memory_create", "memory_update", "memory_delete"} <= audit_actions,
                f"audit events persisted to SQLite ({sorted(audit_actions)})",
            )

            audit_search = client.post(
                "/api/audit/logs/search",
                headers=headers,
                json={"search_text": "memory"},
            )
            check(
                audit_search.status_code == 200 and audit_search.json()["total_count"] >= 1,
                "audit search (ILIKE/LIKE translation) works",
            )

            platform = client.get("/api/usage/platform", headers=headers)
            check(
                platform.status_code == 200 and platform.json()["total_users"] >= 2,
                "usage analytics API works with SQLite",
            )
            check(
                platform.json()["total_api_calls_today"] >= 4,
                "authenticated API usage rows persisted",
            )

            status = client.get("/v1/background/status", headers=headers)
            check(
                status.status_code == 200
                and status.json()["durable_jobs"] is True
                and status.json()["jobs"]["total"] >= 1,
                "background status exposes durable SQLite queue",
            )

            jobs = client.get("/v1/background/jobs", headers=headers)
            job_keys = [job["job_key"] for job in jobs.json()["jobs"]]
            check(
                jobs.status_code == 200 and "maintenance:expiration" in job_keys,
                "durable background jobs API lists persisted schedules",
            )

            due_job_id = asyncio.run(_enqueue_due_job())
            deadline = time.time() + 8.0
            executed_result = None
            while time.time() < deadline:
                response = client.get("/v1/background/jobs", headers=headers)
                due_job = next(
                    (job for job in response.json()["jobs"] if job["id"] == due_job_id),
                    None,
                )
                if due_job and due_job.get("result") is not None:
                    executed_result = due_job["result"]
                    break
                time.sleep(0.1)
            check(
                executed_result is not None,
                f"durable one-shot job executed by SQLite worker ({executed_result})",
            )

            logout = client.post(
                "/admin/logout",
                headers={**headers, "X-Session-Token": session_token},
            )
            check(logout.status_code == 200, "admin logout succeeds")

        check(Path(SQLITE_PATH).exists(), "SQLite auth DB persists after app shutdown")
        check(Path(JOBS_PATH).exists(), "SQLite jobs DB persists after app shutdown")
        persisted_job = asyncio.run(_inspect_persisted_job())
        check(persisted_job is not None, "durable job row survives process/app restart")

        with TestClient(app) as client:
            check(app.state.db_type == "sqlite", "restarted app uses SQLite metadata")
            check(app.state.cache_backend == "local", "restarted app uses local cache")
            users = client.get("/admin/users", headers=headers)
            ids = {user["id"] for user in users.json()} if users.status_code == 200 else set()
            check(
                users.status_code == 200 and {admin_id, user_id} <= ids,
                "users persisted across app restart",
            )
            audit = client.get("/api/audit/logs?page_size=100", headers=headers)
            check(
                audit.status_code == 200 and audit.json()["total_count"] >= audit_count,
                "audit events persisted across app restart",
            )
            jobs = client.get("/v1/background/jobs", headers=headers)
            check(
                jobs.status_code == 200 and jobs.json()["durable_jobs"] is True,
                "durable job queue persisted across app restart",
            )
    finally:
        removed = _cleanup_qdrant(before_collections)
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    print("Phase 3 local end-to-end checks passed:")
    for item in checks:
        print(f"  [ok] {item}")
    print(f"Cleaned Qdrant collections created by this run: {removed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
