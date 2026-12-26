#!/usr/bin/env python3
"""End-to-end local verification of Phase 4 profiles, migrations and backup/restore.

Requires only a disposable local Qdrant at QDRANT_URL (default
http://127.0.0.1:6333); Redis/PostgreSQL are not used. Runs the real CLI via
python -m hippocampai.deployment, migrates a fresh SQLite metadata DB, exercises
the API (auth, memory CRUD, audit, durable jobs), backs up metadata, restores
after mutation, verifies rollback/re-migration on an isolated copy, and cleans
all run-created Qdrant collections and temp files.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

TMP_DIR = Path(tempfile.mkdtemp(prefix="hippocampai-phase4-e2e-"))
NAMESPACE = f"phase4e2e_{uuid4().hex[:10]}"
AUTH_DB = str(TMP_DIR / "auth.db")
JOBS_DB = str(TMP_DIR / "jobs.db")
COPY_DB = str(TMP_DIR / "migration-copy.db")
BACKUP_DIR = str(TMP_DIR / "backup")
QDRANT_URL = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")

ENV = os.environ.copy()
ENV.update(
    {
        "PYTHONPATH": str(ROOT / "src") + os.pathsep + ENV.get("PYTHONPATH", ""),
        "QDRANT_URL": QDRANT_URL,
        "QDRANT_API_KEY": QDRANT_API_KEY,
        "COLLECTION_FACTS": f"{NAMESPACE}_facts",
        "COLLECTION_PREFS": f"{NAMESPACE}_prefs",
        "DEPLOYMENT_PROFILE": "standalone",
        "DB_TYPE": "sqlite",
        "SQLITE_PATH": AUTH_DB,
        "CACHE_BACKEND": "local",
        "REDIS_URL": "redis://127.0.0.1:1/0",
        "JOBS_BACKEND": "sqlite",
        "JOBS_SQLITE_PATH": JOBS_DB,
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
os.environ.update(ENV)


def _run_cli(args: list[str], *, env_overrides: dict[str, str] | None = None) -> tuple[int, dict]:
    env = dict(ENV)
    if env_overrides:
        env.update(env_overrides)
    proc = subprocess.run(
        [sys.executable, "-m", "hippocampai.deployment", *args],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    out = proc.stdout.strip()
    payload = json.loads(out) if out.startswith("{") else {}
    return proc.returncode, payload


def _qdrant_collections() -> set[str]:
    from qdrant_client import QdrantClient

    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None, timeout=10)
    return {c.name for c in client.get_collections().collections}


def _cleanup_qdrant(before: set[str]) -> list[str]:
    from qdrant_client import QdrantClient

    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None, timeout=10)
    after = {c.name for c in client.get_collections().collections}
    removable = [
        name
        for name in sorted(after - before)
        if name.startswith(f"{NAMESPACE}_")
        or name in {"hippocampai_sessions", "hippocampai_bitemporal_facts"}
    ]
    for name in removable:
        client.delete_collection(collection_name=name)
    return removable


def _seed_admin() -> tuple[str, str]:
    from hippocampai.auth.auth_service import AuthService
    from hippocampai.auth.db import create_db_pool
    from hippocampai.auth.models import APIKeyCreate, UserCreate

    async def seed() -> tuple[str, str]:
        pool = await create_db_pool(db_type="sqlite", sqlite_path=AUTH_DB)
        try:
            service = AuthService(pool)
            admin = await service.create_user(
                UserCreate(
                    email="admin@phase4example.com",
                    password="adminpassword123",
                    full_name="Phase 4 Admin",
                    is_admin=True,
                )
            )
            key = await service.create_api_key(
                admin.id,
                APIKeyCreate(
                    name="Phase 4 E2E Admin",
                    scopes=["memories:read", "memories:write"],
                    rate_limit_tier="admin",
                ),
            )
            return str(admin.id), key.secret_key
        finally:
            await pool.close()

    return asyncio.run(seed())


async def _enqueue_due_job() -> str:
    from hippocampai.jobs.queue import SQLiteJobQueue

    queue = SQLiteJobQueue(JOBS_DB)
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
    checks: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            raise AssertionError(message)
        checks.append(message)

    try:
        # Profile validation through the real CLI.
        rc, profile = _run_cli(["--json", "profile"])
        check(rc == 0 and profile["resolved"] == "standalone", "CLI validates standalone profile")
        bad_rc, bad_profile = _run_cli(
            ["--json", "profile"], env_overrides={"DEPLOYMENT_PROFILE": "embedded"}
        )
        check(
            bad_rc == 1 and any("library-only" in e for e in bad_profile.get("errors", [])),
            "CLI rejects embedded profile for API server",
        )

        # Fresh migration through the CLI, then seed admin.
        rc, migrated = _run_cli(["--json", "migrate"])
        check(
            rc == 0 and migrated["current"] == "0003" and migrated["initialized"],
            "CLI migrate initializes fresh SQLite metadata DB",
        )
        rc, status = _run_cli(["--json", "status"])
        check(rc == 0 and status["applied"] == ["0001", "0002", "0003"], "CLI status reports baseline")
        admin_id, admin_key = _seed_admin()
        headers = {"Authorization": f"Bearer {admin_key}"}

        with TestClient(app) as client:
            check(
                app.state.deployment_profile == "standalone",
                "API lifespan enforces/resolves standalone profile",
            )
            check(client.get("/healthz").status_code == 200, "healthz responds")
            login = client.post(
                "/admin/login",
                headers=headers,
                json={
                    "email": "admin@phase4example.com",
                    "password": "adminpassword123",
                },
            )
            check(login.status_code == 200, "admin login works on migrated SQLite DB")

            created_user = client.post(
                "/admin/users",
                headers=headers,
                json={
                    "email": "phase4user@example.com",
                    "password": "userpassword123",
                    "full_name": "Phase 4 User",
                },
            )
            check(created_user.status_code == 201, "admin user creation works")
            user_id = created_user.json()["id"]

            memory = client.post(
                "/v1/memories",
                headers=headers,
                json={
                    "text": "Phase 4 migration backup restore memory",
                    "user_id": admin_id,
                    "type": "fact",
                    "tags": ["phase4"],
                },
            )
            check(memory.status_code == 201, "memory create works after migration")
            memory_id = memory.json()["id"]
            fetched = client.get(f"/v1/memories/{memory_id}", headers=headers)
            check(
                fetched.status_code == 200
                and fetched.json()["text"] == "Phase 4 migration backup restore memory",
                "memory fetch works",
            )
            recall = client.post(
                "/v1/memories/recall",
                headers=headers,
                json={
                    "query": "Phase 4 migration backup restore memory",
                    "user_id": admin_id,
                    "k": 5,
                },
            )
            recalled = (
                [item.get("memory", {}).get("id") for item in recall.json()]
                if recall.status_code == 200
                else []
            )
            check(memory_id in recalled, "memory recall works")

            due_job_id = asyncio.run(_enqueue_due_job())
            job = None
            deadline = time.time() + 8
            while time.time() < deadline:
                jobs = client.get("/v1/background/jobs?limit=100", headers=headers).json()["jobs"]
                job = next((j for j in jobs if j["id"] == due_job_id), None)
                if job and job["status"] == "completed":
                    break
                time.sleep(0.1)
            check(job is not None and job["status"] == "completed", "durable job executes")

            audit = client.get("/api/audit/logs", headers=headers)
            audit_before = audit.json()["total_count"] if audit.status_code == 200 else 0
            check(audit_before >= 2, "audit events persisted")

        # New process-level CLI backup after API shutdown (SQLite files idle).
        rc, backup = _run_cli(["--json", "backup", "--output", BACKUP_DIR])
        check(
            rc == 0
            and Path(backup["manifest"]).exists()
            and any(f["kind"] == "jobs" and f["size_bytes"] > 0 for f in backup["files"]),
            "CLI backup creates manifest with auth+jobs files",
        )

        # Mutate both databases and verify restore confirmation guard.
        conn = sqlite3.connect(AUTH_DB)
        conn.execute("DELETE FROM audit_logs")
        conn.execute("DELETE FROM users WHERE email = 'phase4user@example.com'")
        conn.commit()
        conn.close()
        conn = sqlite3.connect(JOBS_DB)
        conn.execute("DELETE FROM background_jobs")
        conn.commit()
        conn.close()

        refused_rc, _ = _run_cli(["--json", "restore", BACKUP_DIR])
        check(refused_rc != 0, "CLI restore refuses overwrite without --force")
        restored_rc, restored = _run_cli(["--json", "restore", BACKUP_DIR, "--force"])
        check(
            restored_rc == 0 and len(restored["restored"]) == 2,
            "CLI restore --force restores auth+jobs with pre-restore backups",
        )

        with TestClient(app) as client:
            users = client.get("/admin/users", headers=headers)
            ids = {u["id"] for u in users.json()} if users.status_code == 200 else set()
            check(
                users.status_code == 200 and {admin_id, user_id} <= ids,
                "restored auth DB contains users",
            )
            audit = client.get("/api/audit/logs", headers=headers)
            check(
                audit.status_code == 200 and audit.json()["total_count"] >= audit_before,
                "restored auth DB contains audit events",
            )
            jobs = client.get("/v1/background/jobs?limit=100", headers=headers)
            check(
                jobs.status_code == 200
                and any(j["job_key"] == "maintenance:expiration" for j in jobs.json()["jobs"]),
                "restored jobs DB contains durable schedule",
            )

        # Rollback/re-migrate cycle on an isolated copy of auth metadata.
        # Drop the migration table to simulate adopting an existing pre-migrator DB.
        shutil.copy2(AUTH_DB, COPY_DB)
        conn = sqlite3.connect(COPY_DB)
        conn.execute("DROP TABLE schema_migrations")
        conn.commit()
        conn.close()
        rc, migrated = _run_cli(["--sqlite-path", COPY_DB, "--json", "migrate"])
        check(rc == 0 and migrated["adopted_existing"] is True, "existing DB adopts baseline")
        rc, rolled = _run_cli(
            ["--sqlite-path", COPY_DB, "--json", "rollback", "--allow-destructive"]
        )
        check(
            rc == 0 and rolled["rolled_back"] == ["0003", "0002", "0001"], "CLI destructive rollback works on copy"
        )
        rc, status = _run_cli(["--sqlite-path", COPY_DB, "--json", "status"])
        check(rc == 0 and status["initialized"] is False, "rollback leaves uninitialized copy")
        rc, remigrated = _run_cli(["--sqlite-path", COPY_DB, "--json", "migrate"])
        check(
            rc == 0 and remigrated["initialized"] is True,
            "copy re-migrates cleanly after rollback",
        )
    finally:
        removed = _cleanup_qdrant(before_collections)
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    print("Phase 4 local end-to-end checks passed:")
    for item in checks:
        print(f"  [ok] {item}")
    print(f"Cleaned Qdrant collections created by this run: {removed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
