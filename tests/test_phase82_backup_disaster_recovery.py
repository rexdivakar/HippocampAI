"""Phase 82: multi-store snapshot consistency, staged/resumable rollback-safe restores."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from hippocampai.deployment import store_backup
from hippocampai.deployment.metadata import BackupError, RestoreError, migrate_metadata
from hippocampai.deployment.store_backup import (
    backup_all_stores,
    restore_all_stores,
    rollback_restore_staging,
)
from hippocampai.jobs.queue import SQLiteJobQueue

pytestmark = pytest.mark.unit


class _FakeQdrant:
    def __init__(self, collections: dict[str, list[dict]]):
        self.collections: dict[str, list[dict]] = copy.deepcopy(collections)
        self.snapshots: dict[str, dict[str, bytes]] = {}
        self.snapshot_counter = 0
        self.uploads: list[tuple[str, str]] = []
        self.deletes: list[str] = []
        self.deleted_points: list[tuple[str, list[str]]] = []
        self.on_create: object | None = None
        self.on_download: object | None = None
        self.fail_create: set[str] = set()
        self.fail_download: set[str] = set()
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
        if name in self.fail_create:
            raise RuntimeError(f"injected create_snapshot failure for {name}")
        if callable(self.on_create):
            self.on_create(name)
        self.snapshot_counter += 1
        snapshot_name = f"{name}-snapshot-{self.snapshot_counter}.snapshot"
        content = json.dumps(
            {"collection": name, "points": self.collections.get(name, [])},
            sort_keys=True,
        ).encode("utf-8")
        self.snapshots.setdefault(name, {})[snapshot_name] = content
        return snapshot_name

    def list_snapshots(self, name: str) -> list[str]:
        return sorted(self.snapshots.get(name, {}))

    def download_snapshot(self, name: str, snapshot: str, destination):
        if name in self.fail_download:
            raise RuntimeError(f"injected download failure for {name}")
        if callable(self.on_download):
            self.on_download(name)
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
        self.deletes.append(name)
        existed = name in self.collections
        self.collections.pop(name, None)
        return existed


def _seed_fixture(tmp_path: Path, *, with_derived: bool = True):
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
        collection_facts="facts",
        collection_prefs="prefs",
        enable_span_vectors=with_derived,
    )
    migrate_metadata(config)
    conn = sqlite3.connect(auth)
    conn.execute(
        "INSERT INTO users (id, email, hashed_password, tier, is_admin) VALUES (?, ?, ?, ?, ?)",
        ("u-backup", "backup@example.com", "hash", "free", 0),
    )
    conn.execute(
        "INSERT INTO memory_tombstones (memory_id, user_id, reason, deleted_at) "
        "VALUES (?, ?, ?, ?)",
        ("tombstoned-memory", "alice", "deleted", "2026-01-01T00:00:00+00:00"),
    )
    conn.commit()
    conn.close()

    async def _seed_jobs():
        queue = SQLiteJobQueue(str(jobs))
        await queue.connect()
        try:
            await queue.enqueue("expire_memories", {"batch": 1}, job_key="backup-job")
        finally:
            await queue.close()

    asyncio.run(_seed_jobs())
    lex = sqlite3.connect(lexical)
    lex.executescript(
        "CREATE TABLE lexical_sync_state (applied_version INTEGER, initialized INTEGER, "
        "updated_at TEXT); INSERT INTO lexical_sync_state VALUES (7, 1, 'backup');"
    )
    lex.commit()
    lex.close()
    spans = sqlite3.connect(span)
    spans.executescript(
        "CREATE TABLE span_sync_state (applied_version INTEGER, initialized INTEGER, "
        "lease_owner TEXT, lease_expires_at TEXT, fencing_token INTEGER, updated_at TEXT);"
        "INSERT INTO span_sync_state VALUES (9, 1, 'backup-owner', '2099-01-01', 3, 'backup');"
        "CREATE TABLE span_index_outbox (id INTEGER); INSERT INTO span_index_outbox VALUES (1);"
        "CREATE TABLE span_deletion_verifications (id INTEGER);"
        "INSERT INTO span_deletion_verifications VALUES (1);"
    )
    spans.commit()
    spans.close()
    graph.write_text(json.dumps({"graph": {"nodes": [{"id": "backup-node"}]}}))
    collections = {
        "facts": [{"id": "backup-fact", "text": "backup parent memory"}],
        "prefs": [{"id": "backup-pref", "text": "backup preference"}],
    }
    if with_derived:
        collections["facts__span_vectors"] = [
            {"id": "backup-span", "source_memory_id": "backup-fact", "text": "backup span"}
        ]
    qdrant = _FakeQdrant(collections)
    extra = {"lexical": str(lexical), "span_state": str(span)}
    return config, auth, jobs, lexical, span, graph, extra, qdrant


def _mutate_live_state(config, auth, jobs, lexical, span, graph, extra, qdrant):
    """Turn backup-time stores into a distinct live state to restore/roll back."""
    conn = sqlite3.connect(auth)
    conn.execute("UPDATE users SET email = 'live@example.com'")
    conn.commit()
    conn.close()
    conn = sqlite3.connect(jobs)
    conn.execute("UPDATE background_jobs SET job_key = 'live-job'")
    conn.commit()
    conn.close()
    conn = sqlite3.connect(lexical)
    conn.execute("UPDATE lexical_sync_state SET applied_version = 99, updated_at = 'live'")
    conn.commit()
    conn.close()
    conn = sqlite3.connect(span)
    conn.execute(
        "UPDATE span_sync_state SET applied_version = 99, lease_owner = 'live-owner', "
        "fencing_token = 7, updated_at = 'live'"
    )
    conn.commit()
    conn.close()
    graph.write_text(json.dumps({"graph": {"nodes": [{"id": "live-node"}]}}))
    qdrant.collections["facts"] = [{"id": "live-fact", "text": "live parent memory"}]
    qdrant.collections["prefs"] = [{"id": "live-pref", "text": "live preference"}]
    qdrant.collections["facts__span_vectors"] = [
        {"id": "stale-span", "source_memory_id": "tombstoned-memory", "text": "stale span"}
    ]
    live_expected = {
        "collections": copy.deepcopy(qdrant.collections),
        "graph": graph.read_text(),
        "users": ["live@example.com"],
        "job_key": "live-job",
        "lexical_version": 99,
        "span_version": 99,
        "span_owner": "live-owner",
    }
    return live_expected


def _assert_live_state(
    expected: dict,
    auth: Path,
    jobs: Path,
    lexical: Path,
    span: Path,
    graph: Path,
    qdrant: _FakeQdrant,
) -> None:
    assert {
        name: qdrant.collections.get(name, [])
        for name in set(qdrant.collections) | set(expected["collections"])
    } == {
        name: expected["collections"].get(name, [])
        for name in set(qdrant.collections) | set(expected["collections"])
    }
    assert graph.read_text() == expected["graph"]
    conn = sqlite3.connect(auth)
    assert [row[0] for row in conn.execute("SELECT email FROM users")] == expected["users"]
    conn.close()
    conn = sqlite3.connect(jobs)
    assert [row[0] for row in conn.execute("SELECT job_key FROM background_jobs")] == [
        expected["job_key"]
    ]
    conn.close()
    conn = sqlite3.connect(lexical)
    assert conn.execute("SELECT applied_version FROM lexical_sync_state").fetchone()[0] == (
        expected["lexical_version"]
    )
    conn.close()
    conn = sqlite3.connect(span)
    row = conn.execute(
        "SELECT applied_version, lease_owner FROM span_sync_state"
    ).fetchone()
    assert row == (expected["span_version"], expected["span_owner"])
    conn.close()


def _make_backup(tmp_path: Path, *, with_derived: bool = True, name: str = "bundle"):
    config, auth, jobs, lexical, span, graph, extra, qdrant = _seed_fixture(
        tmp_path, with_derived=with_derived
    )
    backup_dir = tmp_path / name
    manifest = backup_all_stores(
        config,
        backup_dir,
        qdrant_store=qdrant,
        collections=["facts", "prefs"],
        extra_sqlite=extra,
        graph_path=graph,
    )
    return config, auth, jobs, lexical, span, graph, extra, qdrant, backup_dir, manifest


# ---------------------------------------------------------------------------
# Backup consistency and failure cleanup


def test_backup_records_verified_logical_watermarks_and_derived_span_collections(tmp_path):
    config, *rest = _make_backup(tmp_path, with_derived=True)
    backup_dir, manifest = rest[-2], rest[-1]
    consistency = manifest["consistency"]
    assert consistency["quiescent"] is True
    assert consistency["method"] == store_backup.CONSISTENCY_METHOD
    assert consistency["metadata_watermark_sha256"]
    assert consistency["qdrant_collection_states"]["facts"]["state_sha256"]
    assert consistency["qdrant_point_counts"]["facts__span_vectors"] == 1
    assert consistency["graph_sha256"] == manifest["graph"]["sha256"]
    derived = {item["collection"]: item for item in manifest["derived_collections"]}
    assert derived["facts__span_vectors"]["included_in_backup"] is True
    assert derived["facts__span_vectors"]["restore_action"] == (
        "upload_snapshot_and_invalidate_state"
    )
    assert any(item["role"] == "derived_span" for item in manifest["qdrant"])
    assert manifest["derived_state"]["span_vectors"]["rebuild_required_after_restore"] is True
    # Removing partial backup output on failure also proved manifest only exists here.
    assert (backup_dir / "manifest.json").is_file()


def test_backup_rejects_concurrent_metadata_write_and_cleans_output(tmp_path):
    config, auth, jobs, lexical, span, graph, extra, qdrant = _seed_fixture(tmp_path)

    def concurrent_writer(collection: str) -> None:
        if collection == "facts":
            conn = sqlite3.connect(auth)
            conn.execute("UPDATE users SET email = 'changed-during-backup@example.com'")
            conn.commit()
            conn.close()

    qdrant.on_create = concurrent_writer
    out = tmp_path / "torn-bundle"
    with pytest.raises(BackupError, match="logical watermark mismatch"):
        backup_all_stores(
            config,
            out,
            qdrant_store=qdrant,
            collections=["facts", "prefs"],
            extra_sqlite=extra,
            graph_path=graph,
        )
    assert not out.exists()


def test_backup_rejects_qdrant_point_change_during_snapshot_download(tmp_path):
    config, auth, jobs, lexical, span, graph, extra, qdrant = _seed_fixture(tmp_path)

    def mutate_collection(collection: str) -> None:
        if collection == "facts":
            qdrant.collections["facts"].append({"id": "raced", "text": "arrived mid-snapshot"})

    qdrant.on_download = mutate_collection
    out = tmp_path / "raced-bundle"
    with pytest.raises(BackupError, match="changed during snapshot"):
        backup_all_stores(
            config,
            out,
            qdrant_store=qdrant,
            collections=["facts", "prefs"],
            extra_sqlite=extra,
            graph_path=graph,
        )
    assert not out.exists()


@pytest.mark.parametrize("failing_stage", ["metadata", "qdrant_create", "qdrant_download", "graph"])
def test_backup_stage_failures_clean_output(tmp_path, monkeypatch, failing_stage):
    config, auth, jobs, lexical, span, graph, extra, qdrant = _seed_fixture(tmp_path)
    if failing_stage == "metadata":
        monkeypatch.setattr(
            store_backup,
            "_stage_backup_metadata",
            lambda *args, **kwargs: (_ for _ in ()).throw(BackupError("injected metadata")),
        )
    elif failing_stage == "qdrant_create":
        qdrant.fail_create = {"prefs"}
    elif failing_stage == "qdrant_download":
        qdrant.fail_download = {"facts"}
    elif failing_stage == "graph":
        monkeypatch.setattr(
            store_backup,
            "_stage_backup_graph",
            lambda *args, **kwargs: (_ for _ in ()).throw(BackupError("injected graph")),
        )
    out = tmp_path / f"failed-{failing_stage}"
    with pytest.raises((BackupError, RuntimeError, OSError)):
        backup_all_stores(
            config,
            out,
            qdrant_store=qdrant,
            collections=["facts", "prefs"],
            extra_sqlite=extra,
            graph_path=graph,
        )
    assert not out.exists()


# ---------------------------------------------------------------------------
# Restore success, derived span purge/rebuild, stale-memory proof


def test_staged_restore_restores_all_stores_and_invalidates_derived_state(tmp_path):
    config, auth, jobs, lexical, span, graph, extra, qdrant, backup_dir, manifest = (
        _make_backup(tmp_path, with_derived=True)
    )
    live_expected = _mutate_live_state(
        config, auth, jobs, lexical, span, graph, extra, qdrant
    )
    result = restore_all_stores(
        backup_dir,
        config,
        qdrant_store=qdrant,
        force=True,
        extra_sqlite=extra,
        graph_path=graph,
    )
    assert result["consistency"]["quiescent"] is True
    assert result["derived_span_rebuild_required"] is True
    assert {item["collection"] for item in result["qdrant"]} == {
        "facts",
        "prefs",
        "facts__span_vectors",
    }
    assert qdrant.collections["facts"][0]["id"] == "backup-fact"
    assert qdrant.collections["facts__span_vectors"][0]["id"] == "backup-span"
    conn = sqlite3.connect(auth)
    assert conn.execute("SELECT email FROM users").fetchone()[0] == "backup@example.com"
    assert conn.execute(
        "SELECT memory_id FROM memory_tombstones"
    ).fetchone()[0] == "tombstoned-memory"
    conn.close()
    conn = sqlite3.connect(lexical)
    assert conn.execute(
        "SELECT applied_version, initialized FROM lexical_sync_state"
    ).fetchone() == (0, 0)
    conn.close()
    conn = sqlite3.connect(span)
    assert conn.execute(
        "SELECT applied_version, initialized, lease_owner, fencing_token FROM span_sync_state"
    ).fetchone() == (0, 0, None, 4)
    assert conn.execute("SELECT COUNT(*) FROM span_index_outbox").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM span_deletion_verifications").fetchone()[0] == 0
    conn.close()
    assert json.loads(graph.read_text())["graph"]["nodes"] == [{"id": "backup-node"}]
    assert json.loads(
        (Path(result["staging_dir"]) / "restore_journal.json").read_text()
    )["status"] == "completed"
    assert live_expected["users"] == ["live@example.com"]  # original live captured for rollback


def test_restore_purges_stale_derived_span_collection_without_resurrecting_memory(tmp_path):
    config, auth, jobs, lexical, span, graph, extra, qdrant, backup_dir, manifest = (
        _make_backup(tmp_path, with_derived=False, name="no-span-bundle")
    )
    _mutate_live_state(config, auth, jobs, lexical, span, graph, extra, qdrant)
    assert "facts__span_vectors" in qdrant.collections
    assert qdrant.collections["facts__span_vectors"][0]["source_memory_id"] == "tombstoned-memory"

    result = restore_all_stores(
        backup_dir,
        config,
        qdrant_store=qdrant,
        force=True,
        extra_sqlite=extra,
        graph_path=graph,
    )
    assert "facts__span_vectors" not in qdrant.collections
    assert "facts__span_vectors" in qdrant.deletes
    purged = {item["collection"]: item for item in result["derived_span_collections_purged"]}
    assert purged["facts__span_vectors"]["purged"] is True
    assert result["derived_span_rebuild_required"] is True
    # No collection after restore contains the tombstoned/deleted memory's stale span.
    for name, points in qdrant.collections.items():
        for point in points:
            assert point.get("source_memory_id") != "tombstoned-memory", name
            assert point.get("id") != "stale-span", name
    conn = sqlite3.connect(auth)
    assert conn.execute(
        "SELECT memory_id FROM memory_tombstones WHERE memory_id = 'tombstoned-memory'"
    ).fetchone()[0] == "tombstoned-memory"
    conn.close()
    conn = sqlite3.connect(span)
    assert conn.execute("SELECT applied_version FROM span_sync_state").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM span_index_outbox").fetchone()[0] == 0
    conn.close()
    # Stale live lexical checkpoint is invalidated too.
    conn = sqlite3.connect(lexical)
    assert conn.execute("SELECT applied_version FROM lexical_sync_state").fetchone()[0] == 0
    conn.close()


# ---------------------------------------------------------------------------
# Restore failure injection: rollback at every restore stage + resume


def _restore_fixture(tmp_path, *, with_derived=True, name="rollback-bundle"):
    (
        config,
        auth,
        jobs,
        lexical,
        span,
        graph,
        extra,
        qdrant,
        backup_dir,
        manifest,
    ) = _make_backup(tmp_path, with_derived=with_derived, name=name)
    live_expected = _mutate_live_state(
        config, auth, jobs, lexical, span, graph, extra, qdrant
    )
    return {
        "config": config,
        "auth": auth,
        "jobs": jobs,
        "lexical": lexical,
        "span": span,
        "graph": graph,
        "extra": extra,
        "qdrant": qdrant,
        "backup_dir": backup_dir,
        "manifest": manifest,
        "live_expected": live_expected,
    }


def _assert_restored_live(f):
    _assert_live_state(
        f["live_expected"],
        f["auth"],
        f["jobs"],
        f["lexical"],
        f["span"],
        f["graph"],
        f["qdrant"],
    )


def test_restore_failure_between_stages_rolls_back_previous_stage_and_explicit_rollback(tmp_path):
    # Failure between qdrant upload stage 1 and stage 2.
    f = _restore_fixture(tmp_path, name="upload-fail")
    original = store_backup._stage_restore_qdrant_collection

    def fail_prefs(qdrant, record, source):
        if record["collection"] == "prefs":
            raise RuntimeError("injected upload failure")
        return original(qdrant, record, source)

    store_backup._stage_restore_qdrant_collection = fail_prefs
    try:
        with pytest.raises(RestoreError, match="injected upload failure.*rollback=ok"):
            restore_all_stores(
                f["backup_dir"],
                f["config"],
                qdrant_store=f["qdrant"],
                force=True,
                extra_sqlite=f["extra"],
                graph_path=f["graph"],
            )
    finally:
        store_backup._stage_restore_qdrant_collection = original
    _assert_restored_live(f)
    journal = json.loads(
        (tmp_path / ".upload-fail.restore-staging" / "restore_journal.json").read_text()
    )
    assert journal["status"] == "rolled_back"


def test_restore_failure_at_metadata_stage_rolls_back_uploaded_qdrant_snapshots(
    tmp_path, monkeypatch
):
    f = _restore_fixture(tmp_path, name="metadata-fail")
    monkeypatch.setattr(
        store_backup,
        "_stage_restore_metadata",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("injected metadata restore")),
    )
    with pytest.raises(RestoreError, match="injected metadata restore.*rollback=ok"):
        restore_all_stores(
            f["backup_dir"],
            f["config"],
            qdrant_store=f["qdrant"],
            force=True,
            extra_sqlite=f["extra"],
            graph_path=f["graph"],
        )
    _assert_restored_live(f)


def test_restore_failure_at_graph_stage_rolls_back_metadata_and_qdrant(tmp_path, monkeypatch):
    f = _restore_fixture(tmp_path, name="graph-fail")
    monkeypatch.setattr(
        store_backup,
        "_stage_restore_graph",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("injected graph restore")),
    )
    with pytest.raises(RestoreError, match="injected graph restore.*rollback=ok"):
        restore_all_stores(
            f["backup_dir"],
            f["config"],
            qdrant_store=f["qdrant"],
            force=True,
            extra_sqlite=f["extra"],
            graph_path=f["graph"],
        )
    _assert_restored_live(f)


def test_restore_failure_at_purge_derived_stage_rolls_back_untouched_live_state(
    tmp_path, monkeypatch
):
    f = _restore_fixture(tmp_path, with_derived=False, name="purge-fail")
    monkeypatch.setattr(
        store_backup,
        "_stage_purge_derived_collection",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("injected purge failure")),
    )
    with pytest.raises(RestoreError, match="injected purge failure"):
        restore_all_stores(
            f["backup_dir"],
            f["config"],
            qdrant_store=f["qdrant"],
            force=True,
            extra_sqlite=f["extra"],
            graph_path=f["graph"],
        )
    _assert_restored_live(f)


def test_restore_failure_at_rollback_capture_stage_leaves_live_state_untouched(
    tmp_path, monkeypatch
):
    f = _restore_fixture(tmp_path, name="capture-fail")
    monkeypatch.setattr(
        store_backup,
        "_stage_capture_rollback",
        lambda *args, **kwargs: (_ for _ in ()).throw(RestoreError("injected capture failure")),
    )
    with pytest.raises(RestoreError, match="injected capture failure"):
        restore_all_stores(
            f["backup_dir"],
            f["config"],
            qdrant_store=f["qdrant"],
            force=True,
            extra_sqlite=f["extra"],
            graph_path=f["graph"],
        )
    _assert_restored_live(f)


def test_restore_resume_after_failure_skips_completed_stages_and_completes(tmp_path, monkeypatch):
    f = _restore_fixture(tmp_path, name="resume-bundle")
    calls = {"metadata": 0}
    original = store_backup._stage_restore_metadata

    def fail_once(*args, **kwargs):
        calls["metadata"] += 1
        if calls["metadata"] == 1:
            raise RuntimeError("injected first metadata failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(store_backup, "_stage_restore_metadata", fail_once)
    uploads_before_restore = len(f["qdrant"].uploads)
    with pytest.raises(RestoreError, match="staging kept for resume"):
        restore_all_stores(
            f["backup_dir"],
            f["config"],
            qdrant_store=f["qdrant"],
            force=True,
            extra_sqlite=f["extra"],
            graph_path=f["graph"],
            auto_rollback=False,
        )
    # Qdrant restored from backup already, metadata failed, graph pending.
    assert f["qdrant"].collections["facts"][0]["id"] == "backup-fact"
    uploads_after_failure = len(f["qdrant"].uploads)
    assert uploads_after_failure == uploads_before_restore + 3  # facts/prefs/derived

    result = restore_all_stores(
        f["backup_dir"],
        f["config"],
        qdrant_store=f["qdrant"],
        force=True,
        extra_sqlite=f["extra"],
        graph_path=f["graph"],
        auto_rollback=False,
        resume=True,
    )
    assert result["resumed"] is True
    # Completed qdrant stages were not re-uploaded on resume.
    assert len(f["qdrant"].uploads) == uploads_after_failure
    conn = sqlite3.connect(f["auth"])
    assert conn.execute("SELECT email FROM users").fetchone()[0] == "backup@example.com"
    conn.close()
    assert json.loads(f["graph"].read_text())["graph"]["nodes"] == [{"id": "backup-node"}]
    assert calls["metadata"] == 2


def test_restore_explicit_rollback_after_completed_kept_failure_restores_live_state(
    tmp_path, monkeypatch
):
    f = _restore_fixture(tmp_path, name="manual-rollback")
    monkeypatch.setattr(
        store_backup,
        "_stage_restore_graph",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("injected graph failure")),
    )
    with pytest.raises(RestoreError):
        restore_all_stores(
            f["backup_dir"],
            f["config"],
            qdrant_store=f["qdrant"],
            force=True,
            extra_sqlite=f["extra"],
            graph_path=f["graph"],
            auto_rollback=False,
            staging_dir=tmp_path / "manual-staging",
        )
    # Metadata and qdrant were already changed to backup state before failure.
    assert f["qdrant"].collections["facts"][0]["id"] == "backup-fact"
    conn = sqlite3.connect(f["auth"])
    assert conn.execute("SELECT email FROM users").fetchone()[0] == "backup@example.com"
    conn.close()
    rollback = rollback_restore_staging(
        tmp_path / "manual-staging",
        qdrant_store=f["qdrant"],
        config=f["config"],
        force=True,
    )
    assert rollback["qdrant"]
    _assert_restored_live(f)


def test_restore_success_then_explicit_rollback_restores_pre_restore_state(tmp_path):
    f = _restore_fixture(tmp_path, name="post-success-rollback")
    result = restore_all_stores(
        f["backup_dir"],
        f["config"],
        qdrant_store=f["qdrant"],
        force=True,
        extra_sqlite=f["extra"],
        graph_path=f["graph"],
    )
    assert f["qdrant"].collections["facts"][0]["id"] == "backup-fact"
    rollback_restore_staging(
        result["staging_dir"], qdrant_store=f["qdrant"], config=f["config"], force=True
    )
    _assert_restored_live(f)


def test_restore_all_cli_staging_and_rollback_restore_commands(tmp_path, monkeypatch, capsys):
    from hippocampai.deployment import cli as deployment_cli

    f = _restore_fixture(tmp_path, name="cli-staged-bundle")
    staging = tmp_path / "cli-staging"
    monkeypatch.setenv("DB_TYPE", "sqlite")
    monkeypatch.setenv("SQLITE_PATH", str(f["auth"]))
    monkeypatch.setenv("JOBS_SQLITE_PATH", str(f["jobs"]))
    monkeypatch.setenv("GRAPH_PERSISTENCE_PATH", str(f["graph"]))
    monkeypatch.setenv("LEXICAL_DB_PATH", str(f["lexical"]))
    monkeypatch.setenv("SPAN_VECTOR_STATE_DB_PATH", str(f["span"]))
    monkeypatch.setattr(deployment_cli, "_build_qdrant_store", lambda config: f["qdrant"])
    assert (
        deployment_cli.main(
            [
                "--json",
                "restore-all",
                str(f["backup_dir"]),
                "--force",
                "--staging-dir",
                str(staging),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["staging_dir"] == str(staging)
    assert payload["resumed"] is False
    assert f["qdrant"].collections["facts"][0]["id"] == "backup-fact"
    assert (
        deployment_cli.main(["--json", "rollback-restore", str(staging), "--force"])
        == 0
    )
    rollback = json.loads(capsys.readouterr().out)
    assert rollback["qdrant"]
    _assert_restored_live(f)
