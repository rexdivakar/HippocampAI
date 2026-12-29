"""Phase 79: production reliability, worker recovery, multi-store backups and parity."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml
from fastapi.testclient import TestClient

from hippocampai.config import Config
from hippocampai.deployment.metadata import RestoreError, migrate_metadata
from hippocampai.deployment.store_backup import backup_all_stores, restore_all_stores
from hippocampai.jobs import QueueBackpressureError, SQLiteJobQueue
from hippocampai.services.background_tasks import BackgroundTaskManager

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[1]


class _QuickService:
    def __init__(self) -> None:
        self.expired_calls = 0

    async def expire_memories(self):
        self.expired_calls += 1
        return {"expired": 3}


async def _wait_until(predicate, timeout: float = 4.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if await predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition was not met before timeout")


# ---------------------------------------------------------------------------
# Compose / deployment / worker health


def test_compose_removes_empty_admin_ui_and_adds_worker_healthchecks():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert "admin" not in services
    assert "hippocampai" in services and "frontend" in services
    worker = services["celery-worker"]
    assert "disable" not in worker["healthcheck"]
    assert "inspect ping" in " ".join(worker["healthcheck"]["test"])
    beat = services["celery-beat"]
    assert "disable" not in beat["healthcheck"]
    assert "kill -0" in " ".join(beat["healthcheck"]["test"])
    assert "--pidfile=/tmp/celerybeat.pid" in beat["command"]
    assert "admin_ui" not in (ROOT / "docker-compose.yml").read_text(encoding="utf-8")

    deployment = (ROOT / "docs/DEPLOYMENT.md").read_text(encoding="utf-8")
    assert "removed from Compose" in deployment
    assert "Celery worker and beat now expose Compose healthchecks" in deployment
    saas = (ROOT / "docs/SAAS_GUIDE.md").read_text(encoding="utf-8")
    assert "localhost:3001" not in saas
    e2e = (ROOT / "scripts/e2e_test.py").read_text(encoding="utf-8")
    assert "localhost:3001" not in e2e
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "JOBS_MAX_PENDING=10000" in env_example
    assert "JOBS_LEASE_RECOVERY_SECONDS=30" in env_example


def test_new_worker_config_env_overrides(monkeypatch):
    monkeypatch.setenv("JOBS_MAX_PENDING", "123")
    monkeypatch.setenv("JOBS_LEASE_RECOVERY_SECONDS", "2.5")
    config = Config(_env_file=None)
    assert config.jobs_max_pending == 123
    assert config.jobs_lease_recovery_seconds == 2.5


# ---------------------------------------------------------------------------
# Durable queue backpressure and distributed lease recovery


@pytest.mark.asyncio
async def test_bounded_durable_queue_applies_backpressure_and_allows_key_replace(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / "jobs.db"), max_pending_jobs=2)
    await queue.connect()
    try:
        first = await queue.enqueue("work", {"n": 1}, job_key="fixed")
        second = await queue.enqueue("work", {"n": 2})
        assert first.id and second.id
        with pytest.raises(QueueBackpressureError, match="full \\(2/2 pending\\)"):
            await queue.enqueue("work", {"n": 3})
        replaced = await queue.enqueue(
            "work", {"n": 4}, job_key="fixed", replace=True
        )
        assert replaced.id == first.id and replaced.payload == {"n": 4}
        claimed = await queue.claim_next(worker_id="w1", lease_seconds=30)
        assert claimed is not None
        accepted = await queue.enqueue("work", {"n": 5})
        assert accepted.id
    finally:
        await queue.close()


@pytest.mark.asyncio
async def test_live_worker_periodically_recovers_crashed_worker_expired_leases(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / "jobs.db"))
    await queue.connect()
    service = _QuickService()
    manager = BackgroundTaskManager(
        service=service,
        auto_dedup_enabled=False,
        auto_consolidation_enabled=False,
        job_queue=queue,
        worker_id="live-worker",
        job_poll_seconds=0.05,
        lease_seconds=5.0,
        heartbeat_interval_seconds=0.05,
        lease_recovery_interval_seconds=1.0,  # minimum interval
    )
    try:
        await manager.start()
        now = datetime.now(timezone.utc)
        job_id = "crashed-job-row"
        past = (now - timedelta(seconds=30)).isoformat()
        lease_expired = (now - timedelta(seconds=5)).isoformat()
        # Simulate a crashed peer holding a RUNNING row with an expired lease
        # while the live worker is already polling (so startup recovery cannot
        # mask periodic lease recovery).
        direct = sqlite3.connect(queue.db_path)
        try:
            direct.execute(
                "INSERT INTO background_jobs (id, job_key, job_type, payload, status, "
                "priority, run_at, interval_seconds, attempts, max_retries, enabled, "
                "created_at, updated_at, started_at, lease_owner, lease_expires_at, "
                "fencing_token) VALUES (?, NULL, 'expire_memories', '{}', 'running', "
                "0, ?, 0, 1, 3, 1, ?, ?, ?, 'dead-worker', ?, 1)",
                (job_id, past, past, past, past, lease_expired),
            )
            direct.commit()
        finally:
            direct.close()

        await _wait_until(
            lambda: _completed(queue, job_id), timeout=4.0
        )
        stored = await queue.get_job(job_id)
        assert stored is not None and stored.status.value == "completed"
        assert stored.lease_owner is None
        assert service.expired_calls == 1
        # The original crashed worker cannot complete a recovered/fenced job.
        stale = await queue.complete(
            job_id, {"stale": True}, worker_id="dead-worker", fencing_token=1
        )
        assert stale is None
        status = await manager.get_status_async()
        assert status["config"]["lease_recovery_interval_seconds"] == 1.0
        assert status["config"]["last_lease_recovery_at"] is not None
    finally:
        await manager.stop()
        await queue.close()


async def _completed(queue: SQLiteJobQueue, job_id: str) -> bool:
    current = await queue.get_job(job_id)
    return current is not None and current.status.value == "completed"


# ---------------------------------------------------------------------------
# Multi-store backup/restore


class _FakeQdrant:
    def __init__(self) -> None:
        self.collections: dict[str, list[dict]] = {
            "facts": [{"id": "f1", "text": "alpha"}, {"id": "f2", "text": "beta"}],
            "prefs": [{"id": "p1", "text": "gamma"}],
        }
        self.snapshots: dict[str, dict[str, bytes]] = {"facts": {}, "prefs": {}}
        self.uploads: list[tuple[str, str]] = []
        self.deleted_points: list[tuple[str, list[str]]] = []
        self._search_filter_cache: dict = {}
        self._collection_nonempty_cache: dict = {}
        self.invalidate_calls = 0

    def collection_exists(self, name: str) -> bool:
        return name in self.collections

    def count_points(self, name: str) -> int:
        return len(self.collections.get(name, []))

    def collection_consistency_state(self, name: str) -> dict:
        if name not in self.collections:
            body = json.dumps(
                {"collection": name, "exists": False},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            return {
                "collection": name,
                "exists": False,
                "points": 0,
                "state_sha256": hashlib.sha256(body).hexdigest(),
            }
        records = sorted(
            json.dumps(point, sort_keys=True, separators=(",", ":"), default=str)
            for point in self.collections.get(name, [])
        )
        body = json.dumps(
            {"collection": name, "exists": True, "records": records},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return {
            "collection": name,
            "exists": True,
            "points": len(records),
            "state_sha256": hashlib.sha256(body).hexdigest(),
        }

    def scroll_all(self, name: str, *args, **kwargs) -> list[dict]:
        return [
            {"id": str(point.get("id")), "payload": dict(point)}
            for point in copy.deepcopy(self.collections.get(name, []))
        ]

    def delete(self, name: str, ids: list[str]) -> None:
        wanted = {str(item) for item in ids}
        self.collections[name] = [
            point for point in self.collections.get(name, []) if str(point.get("id")) not in wanted
        ]
        self.deleted_points.append((name, sorted(wanted)))

    def invalidate_caches(self) -> None:
        self.invalidate_calls += 1
        self._search_filter_cache.clear()
        self._collection_nonempty_cache.clear()

    def create_snapshot(self, name: str) -> str:
        snapshot_name = f"{name}-snapshot.snapshot"
        content = json.dumps(
            {"collection": name, "points": self.collections[name]}
        ).encode("utf-8")
        self.snapshots.setdefault(name, {})[snapshot_name] = content
        return snapshot_name

    def list_snapshots(self, name: str) -> list[str]:
        return sorted(self.snapshots.get(name, {}))

    def download_snapshot(self, name: str, snapshot: str, destination):
        content = self.snapshots[name][snapshot]
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        return {
            "file": str(destination),
            "sha256": hashlib.sha256(content).hexdigest(),
            "size_bytes": len(content),
        }

    def upload_snapshot(self, name: str, path) -> bool:
        content = Path(path).read_bytes()
        payload = json.loads(content.decode("utf-8"))
        self.collections[name] = payload["points"]
        self.uploads.append((name, Path(path).name))
        return True

    def delete_collection(self, name: str) -> bool:
        self.collections.pop(name, None)
        return True


def _seed_metadata_and_graph(tmp_path: Path):
    auth = tmp_path / "auth.db"
    jobs = tmp_path / "jobs.db"
    lexical = tmp_path / "lexical.db"
    span = tmp_path / "span_state.db"
    graph = tmp_path / "knowledge_graph.json"
    config = SimpleNamespace(
        db_type="sqlite",
        sqlite_path=str(auth),
        jobs_sqlite_path=str(jobs),
        graph_persistence_path=str(graph),
    )
    migrate_metadata(config)
    conn = sqlite3.connect(auth)
    conn.execute(
        "INSERT INTO users (id, email, hashed_password, tier, is_admin) VALUES (?, ?, ?, ?, ?)",
        ("u-backup", "backup@example.com", "hash", "free", 0),
    )
    conn.commit()
    conn.close()

    async def _seed_jobs():
        queue = SQLiteJobQueue(str(jobs))
        await queue.connect()
        try:
            await queue.enqueue("expire_memories", {"batch": 1}, job_key="job1")
        finally:
            await queue.close()

    asyncio.run(_seed_jobs())
    lex = sqlite3.connect(lexical)
    lex.executescript(
        "CREATE TABLE lexical_sync_state (applied_version INTEGER, initialized INTEGER, "
        "updated_at TEXT); INSERT INTO lexical_sync_state VALUES (7, 1, 'old');"
    )
    lex.commit()
    lex.close()
    spans = sqlite3.connect(span)
    spans.executescript(
        "CREATE TABLE span_sync_state (applied_version INTEGER, initialized INTEGER, "
        "lease_owner TEXT, lease_expires_at TEXT, fencing_token INTEGER, updated_at TEXT);"
        "INSERT INTO span_sync_state VALUES (9, 1, 'stale-owner', '2099-01-01', 3, 'old');"
        "CREATE TABLE span_index_outbox (id INTEGER); INSERT INTO span_index_outbox VALUES (1);"
        "CREATE TABLE span_deletion_verifications (id INTEGER); "
        "INSERT INTO span_deletion_verifications VALUES (1);"
    )
    spans.commit()
    spans.close()
    graph.write_text(json.dumps({"graph": {"nodes": [], "links": []}, "entity_index": {}}))
    extras = {"lexical": str(lexical), "span_state": str(span)}
    return config, auth, jobs, lexical, span, graph, extras


def test_multi_store_backup_restore_preflights_checksums_and_invalidates_derived_state(tmp_path):
    config, auth, jobs, lexical, span, graph, extras = _seed_metadata_and_graph(tmp_path)
    qdrant = _FakeQdrant()
    backup_dir = tmp_path / "bundle"
    manifest = backup_all_stores(
        config,
        backup_dir,
        qdrant_store=qdrant,
        collections=["facts", "prefs", "missing"],
        extra_sqlite=extras,
        graph_path=graph,
    )
    assert manifest["kind"] == "hippocampai-multi-store-backup"
    assert manifest["format"] == 1
    assert manifest["metadata"]["dialect"] == "sqlite"
    assert set(manifest["metadata"]["files"]) == {"auth", "jobs", "lexical", "span_state"}
    assert [record["collection"] for record in manifest["qdrant"]] == ["facts", "prefs"]
    assert manifest["qdrant_skipped"] == [
        {"collection": "missing", "reason": "collection_missing"}
    ]
    assert [record["points_at_backup"] for record in manifest["qdrant"]] == [2, 1]
    assert manifest["graph"]["sha256"]
    assert manifest["excluded"][0]["store"] == "redis"
    for record in manifest["qdrant"]:
        snapshot_file = backup_dir / record["file"]
        assert snapshot_file.is_file()
        assert hashlib.sha256(snapshot_file.read_bytes()).hexdigest() == record["sha256"]

    # Mutate all live stores after backup.
    conn = sqlite3.connect(auth)
    conn.execute("DELETE FROM users")
    conn.commit()
    conn.close()
    conn = sqlite3.connect(jobs)
    conn.execute("DELETE FROM background_jobs")
    conn.commit()
    conn.close()
    conn = sqlite3.connect(span)
    conn.execute("UPDATE span_sync_state SET applied_version = 99")
    conn.commit()
    conn.close()
    graph.write_text(json.dumps({"graph": {"nodes": [{"id": "mutated"}]}}))
    qdrant.collections["facts"] = []
    qdrant.collections["prefs"] = []

    # Corrupted Qdrant snapshot must fail before modifying metadata/graph/Qdrant.
    target_record = manifest["qdrant"][0]
    snapshot_path = backup_dir / target_record["file"]
    original_bytes = snapshot_path.read_bytes()
    snapshot_path.write_bytes(b"tampered snapshot")
    with pytest.raises(RestoreError, match="Checksum mismatch for qdrant snapshot"):
        restore_all_stores(
            backup_dir,
            config,
            qdrant_store=qdrant,
            force=True,
            extra_sqlite=extras,
            graph_path=graph,
        )
    assert qdrant.uploads == []
    conn = sqlite3.connect(auth)
    assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
    conn.close()
    assert "mutated" in graph.read_text()

    snapshot_path.write_bytes(original_bytes)
    result = restore_all_stores(
        backup_dir,
        config,
        qdrant_store=qdrant,
        force=True,
        extra_sqlite=extras,
        graph_path=graph,
    )
    assert {entry["collection"] for entry in result["qdrant"]} == {"facts", "prefs"}
    assert qdrant.count_points("facts") == 2 and qdrant.count_points("prefs") == 1
    conn = sqlite3.connect(auth)
    assert conn.execute("SELECT email FROM users").fetchone()[0] == "backup@example.com"
    conn.close()
    conn = sqlite3.connect(jobs)
    assert conn.execute("SELECT job_key FROM background_jobs").fetchone()[0] == "job1"
    conn.close()
    conn = sqlite3.connect(lexical)
    assert conn.execute(
        "SELECT applied_version, initialized FROM lexical_sync_state"
    ).fetchone() == (0, 0)
    conn.close()
    conn = sqlite3.connect(span)
    row = conn.execute(
        "SELECT applied_version, initialized, lease_owner, fencing_token FROM span_sync_state"
    ).fetchone()
    assert row == (0, 0, None, 4)
    assert conn.execute("SELECT COUNT(*) FROM span_index_outbox").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM span_deletion_verifications").fetchone()[0] == 0
    conn.close()
    restored_graph = json.loads(graph.read_text())
    assert restored_graph["graph"]["nodes"] == []
    assert result["graph"]["pre_restore_backup"]
    assert "mutated" in Path(result["graph"]["pre_restore_backup"]).read_text()


def test_backup_all_and_restore_all_cli_roundtrip(tmp_path, monkeypatch, capsys):
    from hippocampai.deployment import cli as deployment_cli

    config, auth, _jobs, _lexical, _span, graph, _extras = _seed_metadata_and_graph(tmp_path)
    qdrant = _FakeQdrant()
    backup_dir = tmp_path / "cli-bundle"
    monkeypatch.setenv("DB_TYPE", "sqlite")
    monkeypatch.setenv("SQLITE_PATH", config.sqlite_path)
    monkeypatch.setenv("JOBS_SQLITE_PATH", config.jobs_sqlite_path)
    monkeypatch.setenv("GRAPH_PERSISTENCE_PATH", str(graph))
    monkeypatch.setattr(deployment_cli, "_build_qdrant_store", lambda config: qdrant)
    assert (
        deployment_cli.main(
            [
                "--json",
                "backup-all",
                "--output",
                str(backup_dir),
                "--collection",
                "facts",
                "--collection",
                "prefs",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["kind"] == "hippocampai-multi-store-backup"
    assert {record["collection"] for record in payload["qdrant"]} >= {"facts", "prefs"}

    assert deployment_cli.main(["--json", "restore-all", str(backup_dir), "--force"]) == 0
    restored = json.loads(capsys.readouterr().out)
    assert {entry["collection"] for entry in restored["qdrant"]} >= {"facts", "prefs"}
    assert restored["graph"]["restored"] == str(graph)


def test_restore_all_rejects_missing_qdrant_store_and_unsafe_graph_path(tmp_path):
    config, *_ = _seed_metadata_and_graph(tmp_path)
    qdrant = _FakeQdrant()
    backup_dir = tmp_path / "bundle"
    manifest = backup_all_stores(
        config,
        backup_dir,
        qdrant_store=qdrant,
        collections=["facts"],
        graph_path=config.graph_persistence_path,
    )
    with pytest.raises(RestoreError, match="no qdrant_store"):
        restore_all_stores(
            backup_dir,
            config,
            qdrant_store=None,
            force=True,
            graph_path=config.graph_persistence_path,
        )
    manifest["graph"]["file"] = "../escape.json"
    (backup_dir / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RestoreError, match="escapes backup directory|Unsafe"):
        restore_all_stores(
            backup_dir,
            config,
            qdrant_store=qdrant,
            force=True,
            graph_path=config.graph_persistence_path,
        )


def test_qdrant_snapshot_http_methods_encode_auth_and_validate_names(tmp_path, monkeypatch):
    import httpx

    from hippocampai.vector.qdrant_store import QdrantStore

    captured: dict = {}

    class _StreamResponse:
        status_code = 200

        def __init__(self, content: bytes):
            self._content = content

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_bytes(self, chunk_size=1024):
            yield self._content

    class _PostResponse:
        status_code = 200

        def json(self):
            return {"result": True}

    def fake_stream(method, url, headers=None, timeout=None, follow_redirects=False):
        captured["download"] = (method, url, headers)
        return _StreamResponse(b"snapshot-payload")

    def fake_post(url, headers=None, params=None, files=None, timeout=None, follow_redirects=False):
        filename, handle, mime = files["snapshot"]
        captured["upload"] = (url, headers, params, filename, handle.read(), mime)
        return _PostResponse()

    monkeypatch.setattr(httpx, "stream", fake_stream)
    monkeypatch.setattr(httpx, "post", fake_post)
    store = object.__new__(QdrantStore)
    store._url = "http://qdrant.test:6333"
    store._api_key = "not-a-real-key"

    destination = tmp_path / "facts-snap.snapshot"
    info = store.download_snapshot("facts", "facts-snap.snapshot", destination)
    assert destination.read_bytes() == b"snapshot-payload"
    assert info["size_bytes"] == len(b"snapshot-payload")
    assert info["sha256"] == hashlib.sha256(b"snapshot-payload").hexdigest()
    method, url, headers = captured["download"]
    assert method == "GET"
    assert url == "http://qdrant.test:6333/collections/facts/snapshots/facts-snap.snapshot"
    assert headers == {"api-key": "not-a-real-key"}

    assert store.upload_snapshot("facts", destination) is True
    url, headers, params, filename, content, mime = captured["upload"]
    assert url == "http://qdrant.test:6333/collections/facts/snapshots/upload"
    assert headers == {"api-key": "not-a-real-key"}
    assert params == {"priority": "snapshot"}
    assert filename == "facts-snap.snapshot"
    assert content == b"snapshot-payload"
    assert mime == "application/octet-stream"

    with pytest.raises(ValueError, match="Unsafe snapshot name"):
        store.download_snapshot("facts", "../escape.snapshot", tmp_path / "bad.snapshot")


# ---------------------------------------------------------------------------
# Extras validation / parity


def test_validate_extras_script_checks_superset_and_lock_membership(tmp_path):
    script = ROOT / "scripts/validate_extras.py"
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["errors"] == []
    assert "all" in payload["extras"]

    broken = tmp_path / "pyproject.toml"
    broken.write_text(
        (ROOT / "pyproject.toml").read_text().replace('    "mcp>=2.0,<3.0",\n', "", 1)
    )
    # Ensure the removed occurrence was from the "all" extras, then test failure.
    broken_result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--pyproject",
            str(broken),
            "--lock",
            str(ROOT / "uv.lock"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert broken_result.returncode == 1
    assert "mcp" in broken_result.stdout


def test_parity_docs_and_mcp_core_tool_surface():
    from hippocampai.mcp_server import READ_ONLY_TOOLS, TOOL_NAMES

    assert TOOL_NAMES == {
        "remember",
        "recall",
        "get_memories",
        "get_memory",
        "update_memory",
        "delete_memory",
        "assemble_context",
    }
    assert READ_ONLY_TOOLS == {
        "recall",
        "get_memories",
        "get_memory",
        "assemble_context",
    }
    parity = (ROOT / "docs/API_PARITY.md").read_text(encoding="utf-8")
    for operation in (
        "remember",
        "recall",
        "get_memories",
        "get_memory",
        "update_memory",
        "delete_memory",
    ):
        assert operation in parity
    assert "/v1/background/jobs*" in parity
    assert "Cross-interface parity matrix" in (ROOT / "docs/README.md").read_text()


def test_rest_core_memory_routes_match_sdk_and_mcp_contract(monkeypatch):
    from hippocampai.api import async_app
    from hippocampai.models.memory import Memory, MemoryType, RetrievalResult

    memory = Memory(
        id="m-core",
        user_id="alice",
        text="remembered through rest",
        type=MemoryType.FACT,
        importance=5.0,
    )
    updated = memory.model_copy(update={"text": "updated through rest"})
    service = MagicMock()
    service.create_memory = AsyncMock(return_value=memory)
    service.recall_memories = AsyncMock(
        return_value=[RetrievalResult(memory=memory, score=0.9)]
    )
    service.get_memories = AsyncMock(return_value=[memory])
    service.get_memory = AsyncMock(return_value=memory)
    service.update_memory = AsyncMock(return_value=updated)
    service.delete_memory = AsyncMock(return_value=True)

    monkeypatch.setenv("USER_AUTH_ENABLED", "false")
    monkeypatch.setenv("AUTH_ENABLED", "false")
    monkeypatch.setattr(async_app.app.state, "user_auth_enabled", False, raising=False)
    monkeypatch.setattr(async_app.app.state, "audit_logger", None, raising=False)
    async_app.app.dependency_overrides[async_app.get_service] = lambda: service
    try:
        client = TestClient(async_app.app)
        created = client.post(
            "/v1/memories",
            json={"text": "remembered through rest", "user_id": "alice", "type": "fact"},
        )
        assert created.status_code == 201 and created.json()["id"] == "m-core"
        recalled = client.post(
            "/v1/memories/recall",
            json={"query": "remembered", "user_id": "alice", "k": 5},
        )
        assert recalled.status_code == 200
        assert recalled.json()[0]["memory"]["id"] == "m-core"
        listed = client.post(
            "/v1/memories/query", json={"user_id": "alice", "limit": 10, "offset": 0}
        )
        assert listed.status_code == 200
        assert listed.json()[0]["id"] == "m-core"
        fetched = client.get("/v1/memories/m-core")
        assert fetched.status_code == 200 and fetched.json()["id"] == "m-core"
        patched = client.patch(
            "/v1/memories/m-core",
            json={"text": "updated through rest"},
        )
        assert patched.status_code == 200
        assert patched.json()["text"] == "updated through rest"
        deleted = client.delete("/v1/memories/m-core")
        assert deleted.status_code == 200 and deleted.json()["success"] is True

        assert service.create_memory.await_count == 1
        assert service.recall_memories.await_count == 1
        assert service.get_memories.await_count == 1
        assert service.get_memory.await_count >= 1
        assert service.update_memory.await_count == 1
        assert service.delete_memory.await_count == 1
    finally:
        async_app.app.dependency_overrides.pop(async_app.get_service, None)


def test_sdk_and_mcp_core_crud_roundtrip_share_same_store(tmp_path, monkeypatch):
    pytest.importorskip("mcp.server.mcpserver")
    import numpy as np
    from mcp.client import Client
    from qdrant_client import QdrantClient

    from hippocampai.client import MemoryClient
    from hippocampai.mcp_server import build_server

    class WordEmbedder:
        dimension = 384

        def encode_single(self, text: str):
            vector = np.zeros(384, dtype=np.float32)
            for word in text.lower().split():
                vector[sum(ord(ch) for ch in word) % 384] += 1
            return vector / (np.linalg.norm(vector) or 1)

        def encode(self, texts):
            return np.array([self.encode_single(text) for text in texts])

    class WordReranker:
        def __init__(self, *args, **kwargs):
            pass

        def rerank(self, query, candidates, top_k):
            return [(doc_id, text, score, 0.0) for doc_id, text, score in candidates][:top_k]

    monkeypatch.setattr(
        "hippocampai.vector.qdrant_store.QdrantClient", lambda **kwargs: QdrantClient(":memory:")
    )
    monkeypatch.setattr("hippocampai.client.get_embedder", lambda **kwargs: WordEmbedder())
    monkeypatch.setattr("hippocampai.client.Reranker", WordReranker)
    config = Config()
    config.llm_provider = "none"
    config.embed_dimension = 384
    config.graph_persistence_path = str(tmp_path / "graph.json")
    config.sqlite_path = str(tmp_path / "metadata.db")
    config.enable_mutation_coordination = False
    client = MemoryClient(config=config)
    server = build_server("alice", client_factory=lambda: client)

    async def run():
        async with Client(server) as mcp:
            remembered = await mcp.call_tool(
                "remember", {"text": "Alice likes harbor tea", "tags": ["drink"]}
            )
            memory_id = remembered.structured_content["memory"]["id"]
            sdk_memory = client.get_memory(memory_id)
            assert sdk_memory is not None and sdk_memory.text == "Alice likes harbor tea"
            listed = await mcp.call_tool("get_memories", {"tags": ["drink"]})
            assert [item["id"] for item in listed.structured_content["result"]] == [memory_id]
            fetched = await mcp.call_tool("get_memory", {"memory_id": memory_id})
            assert fetched.structured_content["id"] == memory_id
            client.update_memory(memory_id, text="Alice likes harbor coffee", raise_on_error=True)
            fetched_after = await mcp.call_tool("get_memory", {"memory_id": memory_id})
            assert fetched_after.structured_content["text"] == "Alice likes harbor coffee"
            recalled = await mcp.call_tool("recall", {"query": "harbor coffee", "k": 5})
            assert memory_id in [
                item["id"] for item in recalled.structured_content["memories"]
            ]
            deleted = await mcp.call_tool("delete_memory", {"memory_id": memory_id})
            assert deleted.structured_content == {"deleted_id": memory_id}
            assert client.get_memory(memory_id) is None

    asyncio.run(run())
