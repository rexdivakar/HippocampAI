"""Phase 87: real PostgreSQL and Qdrant backup consistency and crash-restore failure injection."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointIdsList, PointStruct, VectorParams

from hippocampai.deployment import metadata
from hippocampai.deployment.metadata import BackupError, migrate_metadata
from hippocampai.deployment.store_backup import backup_all_stores, restore_all_stores
from hippocampai.vector.qdrant_store import QdrantStore

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[1]


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        pytest.skip(f"{name} is not configured; skipping live Phase 87 integration tests")
    return value


def _pg_config(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        db_type="postgres",
        postgres_host=_required_env("POSTGRES_TEST_HOST"),
        postgres_port=int(_required_env("POSTGRES_TEST_PORT")),
        postgres_db=_required_env("POSTGRES_TEST_DB"),
        postgres_user=_required_env("POSTGRES_TEST_USER"),
        postgres_password=_required_env("POSTGRES_TEST_PASSWORD"),
        sqlite_path=str(tmp_path / "unused.sqlite"),
    )


def _connect_pg(config: SimpleNamespace):
    psycopg2 = pytest.importorskip("psycopg2")
    return psycopg2.connect(
        host=config.postgres_host,
        port=config.postgres_port,
        dbname=config.postgres_db,
        user=config.postgres_user,
        password=config.postgres_password,
    )


def _reset_pg(pg_config: SimpleNamespace) -> None:
    conn = _connect_pg(pg_config)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute("DROP SCHEMA IF EXISTS public CASCADE")
            cur.execute("CREATE SCHEMA public")
            cur.execute("DROP SCHEMA IF EXISTS hippocampai_control CASCADE")
    finally:
        conn.close()


def _qdrant_env() -> tuple[str, str]:
    url = os.getenv("QDRANT_URL")
    if not url:
        pytest.skip("QDRANT_URL is not configured; skipping live Qdrant integration tests")
    return url, os.getenv("QDRANT_API_KEY") or ""


def _new_collection(store: QdrantStore, prefix: str = "p87") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _seed_collection(client: QdrantClient, name: str) -> list[str]:
    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=4, distance=Distance.COSINE),
    )
    ids = [str(uuid.uuid4()), str(uuid.uuid4())]
    client.upsert(
        collection_name=name,
        points=[
            PointStruct(
                id=ids[0],
                vector=[0.1, 0.2, 0.3, 0.4],
                payload={"memory_id": ids[0], "text": "backup text one", "user_id": "u1"},
            ),
            PointStruct(
                id=ids[1],
                vector=[0.4, 0.3, 0.2, 0.1],
                payload={"memory_id": ids[1], "text": "backup text two", "user_id": "u1"},
            ),
        ],
    )
    return ids


class _MutatingQdrantStore(QdrantStore):
    def __init__(self, *args, mutation: str, target_collection: str, point_id: str, **kwargs):
        super().__init__(*args, **kwargs)
        self._mutation = mutation
        self._target_collection = target_collection
        self._point_id = point_id
        self.mutated = False

    def download_snapshot(self, collection_name: str, snapshot_name: str, destination):
        info = super().download_snapshot(collection_name, snapshot_name, destination)
        if collection_name == self._target_collection and not self.mutated:
            self.mutated = True
            if self._mutation == "same_count_update":
                self.update(
                    collection_name,
                    self._point_id,
                    {"text": "same-count-payload-vector-updated"},
                )
                self.client.upsert(
                    collection_name=collection_name,
                    points=[
                        PointStruct(
                            id=self._point_id,
                            vector=[0.9, 0.8, 0.7, 0.6],
                            payload={
                                "memory_id": self._point_id,
                                "text": "same-count-payload-vector-updated",
                                "user_id": "u1",
                            },
                        )
                    ],
                )
            elif self._mutation == "delete_insert_same_count":
                self.client.delete(
                    collection_name=collection_name,
                    points_selector=PointIdsList(points=[self._point_id]),
                )
                self.client.upsert(
                    collection_name=collection_name,
                    points=[
                        PointStruct(
                            id=str(uuid.uuid4()),
                            vector=[0.5, 0.5, 0.5, 0.5],
                            payload={"text": "inserted-during-snapshot", "user_id": "u1"},
                        )
                    ],
                )
        return info


@pytest.mark.parametrize("mutation", ["same_count_update", "delete_insert_same_count"])
def test_real_qdrant_same_count_mutations_during_snapshot_fail_closed(tmp_path, mutation):
    url, api_key = _qdrant_env()
    qdrant = QdrantStore(
        url=url,
        api_key=api_key or None,
        dimension=4,
        ensure_collections=False,
    )
    collection = _new_collection(qdrant, "p87q")
    try:
        ids = _seed_collection(qdrant.client, collection)
        auth = tmp_path / "auth.db"
        config = SimpleNamespace(
            db_type="sqlite",
            sqlite_path=str(auth),
            jobs_sqlite_path=None,
            graph_persistence_path=None,
            collection_facts=collection,
            collection_prefs=f"{collection}_prefs",
            enable_span_vectors=False,
        )
        migrate_metadata(config)
        mutating = _MutatingQdrantStore(
            url=url,
            api_key=api_key or None,
            collection_facts=collection,
            collection_prefs=f"{collection}_prefs",
            dimension=4,
            ensure_collections=False,
            mutation=mutation,
            target_collection=collection,
            point_id=ids[0],
        )
        out = tmp_path / f"qdrant-{mutation}"
        with pytest.raises(BackupError, match="changed during snapshot"):
            backup_all_stores(
                config,
                out,
                qdrant_store=mutating,
                collections=[collection],
                extra_sqlite={},
                graph_path=None,
            )
        assert mutating.mutated is True
        assert not out.exists()
    finally:
        try:
            qdrant.delete_collection(collection)
        except Exception:  # noqa: BLE001
            pass


def test_real_postgres_full_logical_state_and_pg_dump_mutation_detection(
    tmp_path, monkeypatch
):
    pg_config = _pg_config(tmp_path)
    _reset_pg(pg_config)
    migrate_metadata(pg_config)
    conn = _connect_pg(pg_config)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO users (email, hashed_password, tier, is_admin, is_active, updated_at) "
                "VALUES ('p87-backup@example.com', 'hash', 'free', false, true, "
                "'2026-01-01T00:00:00+00:00') RETURNING id"
            )
            user_id = str(cur.fetchone()[0])
    finally:
        conn.close()

    before = metadata.postgres_metadata_logical_state(pg_config)
    assert {
        "users",
        "memory_mutations",
        "memory_tombstones",
        "memory_entity_versions",
        "memory_tenant_versions",
        "memory_change_log",
        "lifecycle_state",
        "schema_migrations",
    } <= set(before["tables"])
    conn = _connect_pg(pg_config)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            # Same row count and identical max updated_at, but user content changed.
            cur.execute(
                "UPDATE users SET email = 'p87-mutated@example.com', "
                "updated_at = '2026-01-01T00:00:00+00:00' WHERE id = %s",
                (user_id,),
            )
    finally:
        conn.close()
    after = metadata.postgres_metadata_logical_state(pg_config)
    assert after["tables"]["users"]["row_count"] == before["tables"]["users"]["row_count"]
    assert (
        after["tables"]["users"]["content_sha256"]
        != before["tables"]["users"]["content_sha256"]
    )
    assert after["state_sha256"] != before["state_sha256"]

    # Restore a baseline row and inject a DB mutation while real pg_dump runs.
    conn = _connect_pg(pg_config)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE users SET email = 'p87-backup@example.com' WHERE id = %s",
                (user_id,),
            )
    finally:
        conn.close()
    try:
        metadata._resolve_pg_tool("pg_dump")
    except BackupError:
        pytest.skip("pg_dump is unavailable on this runner")
    real_run = metadata.subprocess.run
    injected = {"done": False}

    def mutating_pg_dump(command, **kwargs):
        result = real_run(command, **kwargs)
        if (
            not injected["done"]
            and "--file" in command
            and isinstance(result, subprocess.CompletedProcess)
            and result.returncode == 0
        ):
            injected["done"] = True
            conn2 = _connect_pg(pg_config)
            conn2.autocommit = True
            try:
                with conn2.cursor() as cur:
                    cur.execute(
                        "UPDATE users SET email = 'p87-during-dump@example.com' WHERE id = %s",
                        (user_id,),
                    )
            finally:
                conn2.close()
        return result

    monkeypatch.setattr(metadata.subprocess, "run", mutating_pg_dump)
    out = tmp_path / "pg-backup-torn"
    with pytest.raises(BackupError, match="PostgreSQL metadata changed during pg_dump"):
        metadata.backup_postgres_metadata(pg_config, out)
    assert injected["done"] is True
    assert not out.exists()


def test_real_postgres_qdrant_restore_process_crash_resume_completes(tmp_path):
    pg_config = _pg_config(tmp_path)
    _reset_pg(pg_config)
    migrate_metadata(pg_config)
    conn = _connect_pg(pg_config)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO users (id, email, hashed_password, tier, is_admin) "
                "VALUES (%s, 'p87-crash-backup@example.com', 'hash', 'free', false)",
                (str(uuid.uuid4()),),
            )
    finally:
        conn.close()
    url, api_key = _qdrant_env()
    qdrant = QdrantStore(
        url=url,
        api_key=api_key or None,
        dimension=4,
        ensure_collections=False,
    )
    collection = _new_collection(qdrant, "p87crash")
    ids = _seed_collection(qdrant.client, collection)
    config = SimpleNamespace(
        db_type="postgres",
        postgres_host=pg_config.postgres_host,
        postgres_port=pg_config.postgres_port,
        postgres_db=pg_config.postgres_db,
        postgres_user=pg_config.postgres_user,
        postgres_password=pg_config.postgres_password,
        sqlite_path=str(tmp_path / "unused-crash.sqlite"),
        jobs_sqlite_path=None,
        graph_persistence_path=None,
        collection_facts=collection,
        collection_prefs=f"{collection}_prefs",
        enable_span_vectors=False,
    )
    backup_dir = tmp_path / "pg-qdrant-bundle"
    staging = tmp_path / "pg-qdrant-staging"
    marker = tmp_path / "crashed.marker"
    try:
        backup_all_stores(
            config,
            backup_dir,
            qdrant_store=qdrant,
            collections=[collection],
            extra_sqlite={},
            graph_path=None,
        )
        # Mutate live PG + Qdrant after backup.
        conn = _connect_pg(config)
        conn.autocommit = True
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE users SET email = 'p87-live-after-backup@example.com'"
                )
        finally:
            conn.close()
        qdrant.update(collection, ids[0], {"text": "live-mutated-after-backup"})

        child_script = tmp_path / "crash_restore_child.py"
        child_script.write_text(
            """
import json
import os
import sys
from types import SimpleNamespace

from hippocampai.deployment import store_backup
from hippocampai.vector.qdrant_store import QdrantStore

backup_dir, staging_dir, config_path, marker = sys.argv[1:5]
with open(config_path, encoding="utf-8") as handle:
    cfg = SimpleNamespace(**json.load(handle))
qdrant = QdrantStore(
    url=os.environ.get("QDRANT_URL"),
    api_key=os.environ.get("QDRANT_API_KEY") or None,
    collection_facts=cfg.collection_facts,
    collection_prefs=cfg.collection_prefs,
    dimension=4,
    ensure_collections=False,
)
def crash_before_metadata(*args, **kwargs):
    with open(marker, "w", encoding="utf-8") as handle:
        handle.write("crashed-during-restore-before-metadata")
    os._exit(77)
store_backup._stage_restore_metadata = crash_before_metadata
store_backup.restore_all_stores(
    backup_dir,
    cfg,
    qdrant_store=qdrant,
    force=True,
    extra_sqlite={},
    graph_path=None,
    staging_dir=staging_dir,
    auto_rollback=False,
)
""",
            encoding="utf-8",
        )
        config_path = tmp_path / "crash-config.json"
        config_path.write_text(json.dumps(vars(config)), encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
        child = subprocess.run(
            [
                sys.executable,
                str(child_script),
                str(backup_dir),
                str(staging),
                str(config_path),
                str(marker),
            ],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        assert child.returncode == 77, child.stderr
        assert marker.is_file()
        journal = json.loads((staging / "restore_journal.json").read_text())
        assert journal["status"] == "running"
        stages = {item["name"]: item["status"] for item in journal["stages"]}
        assert stages[f"qdrant:{collection}"] == "completed"
        assert stages["metadata"] == "running"

        resumed = restore_all_stores(
            backup_dir,
            config,
            qdrant_store=qdrant,
            force=True,
            extra_sqlite={},
            graph_path=None,
            staging_dir=staging,
            auto_rollback=True,
            resume=True,
        )
        assert resumed["resumed"] is True
        assert resumed["post_restore_verification"]["verified"] is True
        final_journal = json.loads((staging / "restore_journal.json").read_text())
        assert final_journal["status"] == "completed"
        conn = _connect_pg(config)
        conn.autocommit = True
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT email FROM users WHERE email = 'p87-crash-backup@example.com'")
                assert cur.fetchone() is not None
                cur.execute("SELECT COUNT(*) FROM users WHERE email = 'p87-live-after-backup@example.com'")
                assert cur.fetchone()[0] == 0
        finally:
            conn.close()
        points = qdrant.scroll_all(collection)
        point = next(item for item in points if item["id"] == ids[0])
        assert point["payload"]["text"] == "backup text one"
    finally:
        try:
            qdrant.delete_collection(collection)
        except Exception:  # noqa: BLE001
            pass
