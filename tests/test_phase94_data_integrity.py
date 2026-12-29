"""Phase 94: durable deletion ledger, write barriers and streaming Qdrant digests."""

from __future__ import annotations

import copy
import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from hippocampai.consistency.control_store import ControlStore, resolve_control_db_path
from hippocampai.consistency.coordinator import MemoryMutationCoordinator
from hippocampai.consistency.errors import WriteBarrierError
from hippocampai.consistency.store import MutationStore
from hippocampai.deployment import metadata, store_backup
from hippocampai.deployment.store_backup import backup_all_stores, restore_all_stores
from hippocampai.vector.qdrant_store import QdrantStore
from tests.test_phase82_backup_disaster_recovery import (
    _make_backup,
    _mutate_live_state,
    _seed_fixture,
)

pytestmark = pytest.mark.unit


def _tombstone_ids(auth: Path) -> set[str]:
    conn = sqlite3.connect(auth)
    try:
        table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_tombstones'"
        ).fetchone()
        if table is None:
            return set()
        return {
            str(row[0])
            for row in conn.execute("SELECT memory_id FROM memory_tombstones").fetchall()
        }
    finally:
        conn.close()


def test_independent_deletion_ledger_prevents_resurrection_after_restore(tmp_path):
    config, auth, jobs, lexical, span, graph, extra, qdrant = _seed_fixture(
        tmp_path, with_derived=True
    )
    qdrant.collections["facts"].append(
        {"id": "deleted-after-backup", "text": "hard-forgotten after backup"}
    )
    backup_dir = tmp_path / "pre-delete-bundle"
    backup_all_stores(
        config,
        backup_dir,
        qdrant_store=qdrant,
        collections=["facts", "prefs"],
        extra_sqlite=extra,
        graph_path=graph,
    )
    # The backup manifest includes the independent ledger snapshot.
    manifest = json.loads((backup_dir / "manifest.json").read_text())
    assert manifest["deletion_ledger"]["file"] == "deletion_ledger.json"
    assert manifest["consistency"]["write_barrier"]["enforced"] is True

    # Hard-delete after the backup through the coordinator: the independent
    # control ledger must record it even though the backup metadata cannot.
    store = MutationStore(str(auth))
    coordinator = MemoryMutationCoordinator(store)
    coordinator.begin(
        user_id="alice",
        memory_id="deleted-after-backup",
        operation="delete",
        payload={"reason": "hard_forgotten"},
        tombstone_reason="hard_forgotten",
        tombstone_metadata={"mode": "hard_forget", "content_scrubbed": True},
    )
    assert coordinator.control_store.is_deleted("deleted-after-backup")
    assert "deleted-after-backup" in coordinator.control_store.deletion_ids()

    # Restore the older backup: Qdrant snapshot contains the old point, but
    # replaying the independent ledger re-adds the tombstone and scrubs it.
    result = restore_all_stores(
        backup_dir,
        config,
        qdrant_store=qdrant,
        force=True,
        extra_sqlite=extra,
        graph_path=graph,
    )
    assert "deleted-after-backup" in _tombstone_ids(auth)
    ledger = result["deletion_ledger"]
    assert ledger["ledger_entries"] >= 2  # backup tombstone + post-backup deletion
    metadata_ledger = (result.get("metadata") or {}).get("deletion_ledger") or {}
    assert (
        ledger["reapplied_to_restored_metadata"]
        + int(metadata_ledger.get("reapplied_to_restored_metadata") or 0)
        >= 1
    )
    assert "deleted-after-backup" not in {
        str(point.get("id")) for point in qdrant.collections["facts"]
    }
    removed = {
        (item["collection"], item["point_id"])
        for item in result["post_restore_verification"]["tombstone_scrub"]["removed"]
    }
    assert ("facts", "deleted-after-backup") in removed


def test_backup_deletion_ledger_replays_on_fresh_host_control_store(tmp_path):
    config, auth, jobs, lexical, span, graph, extra, qdrant = _seed_fixture(
        tmp_path, with_derived=False
    )
    qdrant.collections["facts"].append({"id": "pre-backup-deleted", "text": "forgotten"})
    store = MutationStore(str(auth))
    coordinator = MemoryMutationCoordinator(store)
    coordinator.tombstone(
        "pre-backup-deleted",
        "alice",
        "hard_forgotten",
        metadata={"mode": "hard_forget"},
    )
    backup_dir = tmp_path / "ledger-bundle"
    manifest = backup_all_stores(
        config,
        backup_dir,
        qdrant_store=qdrant,
        collections=["facts", "prefs"],
        extra_sqlite=extra,
        graph_path=graph,
    )
    ledger_doc = json.loads((backup_dir / "deletion_ledger.json").read_text())
    assert any(item["memory_id"] == "pre-backup-deleted" for item in ledger_doc["entries"])
    assert manifest["deletion_ledger"]["entries"] >= 1

    # Simulate restoration to a fresh host: remove the current control ledger;
    # the ledger snapshot inside the bundle must be imported and replayed.
    control_path = resolve_control_db_path(config=config)
    assert control_path is not None and control_path.exists()
    control_path.unlink()
    for suffix in ("-wal", "-shm"):
        Path(str(control_path) + suffix).unlink(missing_ok=True)
    _mutate_live_state(config, auth, jobs, lexical, span, graph, extra, qdrant)
    result = restore_all_stores(
        backup_dir,
        config,
        qdrant_store=qdrant,
        force=True,
        extra_sqlite=extra,
        graph_path=graph,
    )
    assert "pre-backup-deleted" in _tombstone_ids(auth)
    assert result["deletion_ledger"]["ledger_entries"] >= 1
    assert all(
        str(point.get("id")) != "pre-backup-deleted"
        for point in qdrant.collections["facts"]
    )


def test_standalone_metadata_restore_replays_control_deletion_ledger(tmp_path):
    config, auth, jobs, lexical, span, graph, extra, qdrant = _seed_fixture(
        tmp_path, with_derived=False
    )
    store = MutationStore(str(auth))
    coordinator = MemoryMutationCoordinator(store)
    backup_dir = tmp_path / "metadata-only-backup"
    metadata.backup_metadata(auth, None, backup_dir, extra_sqlite={})
    coordinator.tombstone("post-backup-delete", "alice", "hard_forgotten")
    assert "post-backup-delete" in _tombstone_ids(auth)
    backup_auth = sqlite3.connect(backup_dir / "auth.db")
    try:
        assert (
            backup_auth.execute(
                "SELECT 1 FROM memory_tombstones WHERE memory_id = 'post-backup-delete'"
            ).fetchone()
            is None
        )
    finally:
        backup_auth.close()
    result = metadata.restore_metadata(backup_dir, auth, force=True, extra_sqlite={})
    assert result["deletion_ledger"]["enabled"] is True
    assert "post-backup-delete" in _tombstone_ids(auth)


def test_write_barrier_blocks_coordinator_mutations_and_expires_after_crash(tmp_path):
    store = MutationStore(str(tmp_path / "auth.db"))
    coordinator = MemoryMutationCoordinator(store)
    control = coordinator.control_store
    barrier = control.acquire_write_barrier(
        "backup",
        owner="test-worker",
        ttl_seconds=60.0,
        metadata={"adopt_key": "backup-1"},
    )
    assert control.get_active_barrier()["barrier_id"] == barrier["barrier_id"]
    with pytest.raises(WriteBarrierError, match="active backup barrier"):
        coordinator.begin(
            user_id="alice",
            memory_id="m1",
            operation="create",
            payload={"id": "m1"},
        )
    with pytest.raises(WriteBarrierError):
        coordinator.begin_create_many(
            [{"user_id": "alice", "memory_id": "m2", "payload": {"id": "m2"}}]
        )
    with pytest.raises(WriteBarrierError):
        control.acquire_write_barrier("restore", owner="other", ttl_seconds=60.0)
    assert control.heartbeat_write_barrier(
        barrier["barrier_id"], barrier["owner"], ttl_seconds=60.0
    )["expires_at"]
    assert control.release_write_barrier(barrier["barrier_id"], barrier["owner"]) is True
    assert control.get_active_barrier() is None
    record, _created = coordinator.begin(
        user_id="alice",
        memory_id="m1",
        operation="create",
        payload={"id": "m1"},
    )
    assert record.memory_id == "m1"

    # A crashed worker leaves an unexpired barrier row; after TTL expiry it
    # must not permanently block writes and can be adopted only by matching key.
    short = control.acquire_write_barrier(
        "backup", owner="crashed-worker", ttl_seconds=0.05, metadata={"adopt_key": "same"}
    )
    with pytest.raises(WriteBarrierError):
        control.acquire_write_barrier(
            "restore", owner="new", ttl_seconds=60.0, adopt=True, adopt_key="different"
        )
    time.sleep(0.08)
    assert control.get_active_barrier() is None
    adopted = control.acquire_write_barrier(
        "backup", owner="new", ttl_seconds=60.0, adopt=True, adopt_key="same"
    )
    assert adopted["owner"] == "new" and adopted["barrier_id"] != short["barrier_id"]
    control.release_write_barrier(adopted["barrier_id"], adopted["owner"])


def test_backup_barrier_blocks_concurrent_write_and_releases_on_failure(tmp_path, monkeypatch):
    config, auth, jobs, lexical, span, graph, extra, qdrant = _seed_fixture(
        tmp_path, with_derived=False
    )
    coordinator = MemoryMutationCoordinator(MutationStore(str(auth)))
    original = store_backup._stage_backup_metadata
    blocked = {"raised": False}

    def write_during_backup(*args, **kwargs):
        original(*args, **kwargs)
        try:
            coordinator.begin(
                user_id="alice",
                memory_id="concurrent-write",
                operation="create",
                payload={"text": "should be blocked"},
            )
        except WriteBarrierError:
            blocked["raised"] = True
        raise RuntimeError("stop backup after barrier check")

    monkeypatch.setattr(store_backup, "_stage_backup_metadata", write_during_backup)
    out = tmp_path / "barrier-blocked"
    with pytest.raises(RuntimeError, match="stop backup after barrier check"):
        backup_all_stores(
            config,
            out,
            qdrant_store=qdrant,
            collections=["facts", "prefs"],
            extra_sqlite=extra,
            graph_path=graph,
        )
    assert blocked["raised"] is True
    assert not out.exists()
    assert coordinator.control_store.get_active_barrier() is None
    # Writes are allowed again after the failed backup releases its barrier.
    record, _ = coordinator.begin(
        user_id="alice",
        memory_id="after-failed-backup",
        operation="create",
        payload={"text": "ok"},
    )
    assert record.memory_id == "after-failed-backup"


def test_restore_holds_write_barrier_during_stages_and_releases(tmp_path, monkeypatch):
    f = _make_backup(tmp_path, with_derived=False, name="barrier-restore")
    config, auth, jobs, lexical, span, graph, extra, qdrant, backup_dir, _manifest = f
    _mutate_live_state(config, auth, jobs, lexical, span, graph, extra, qdrant)
    coordinator = MemoryMutationCoordinator(MutationStore(str(auth)))
    original = store_backup._stage_restore_qdrant_collection
    blocked = {"raised": False}

    def check_barrier(*args, **kwargs):
        try:
            coordinator.begin(
                user_id="alice",
                memory_id="restore-write",
                operation="create",
                payload={"text": "blocked during restore"},
            )
        except WriteBarrierError:
            blocked["raised"] = True
        return original(*args, **kwargs)

    monkeypatch.setattr(store_backup, "_stage_restore_qdrant_collection", check_barrier)
    result = restore_all_stores(
        backup_dir,
        config,
        qdrant_store=qdrant,
        force=True,
        extra_sqlite=extra,
        graph_path=graph,
    )
    assert blocked["raised"] is True
    assert result["post_restore_verification"]["verified"] is True
    assert coordinator.control_store.get_active_barrier() is None
    record, _ = coordinator.begin(
        user_id="alice",
        memory_id="after-restore",
        operation="create",
        payload={"text": "ok"},
    )
    assert record.memory_id == "after-restore"


def test_barrier_adoption_across_crashed_restore_resume(tmp_path):
    staging = tmp_path / "staging"
    control = ControlStore(sqlite_path=tmp_path / "control.db", db_type="sqlite")
    crashed = control.acquire_write_barrier(
        "restore",
        owner="crashed-worker",
        ttl_seconds=900.0,
        metadata={"adopt_key": str(staging.resolve())},
    )
    # New restore with a different staging directory cannot adopt this barrier.
    with pytest.raises(WriteBarrierError):
        control.acquire_write_barrier(
            "restore",
            owner="other",
            ttl_seconds=60.0,
            adopt=True,
            adopt_key=str((tmp_path / "other").resolve()),
        )
    adopted = control.acquire_write_barrier(
        "restore",
        owner="resumer",
        ttl_seconds=900.0,
        metadata={"adopt_key": str(staging.resolve())},
        adopt=True,
        adopt_key=str(staging.resolve()),
    )
    assert adopted["owner"] == "resumer"
    assert adopted["barrier_id"] != crashed["barrier_id"]
    control.release_write_barrier(adopted["barrier_id"], adopted["owner"])


class _ScrollClient:
    def __init__(self, pages):
        self.pages = pages
        self.limits = []

    def scroll(self, **kwargs):
        offset = kwargs.get("offset") or 0
        limit = kwargs.get("limit")
        self.limits.append(limit)
        page = self.pages[offset : offset + limit]
        next_offset = offset + limit if offset + limit < len(self.pages) else None
        records = [
            SimpleNamespace(id=point["id"], payload=point["payload"], vector=point["vector"])
            for point in page
        ]
        return records, next_offset


def _streaming_store(points, *, page_order=None):
    store = object.__new__(QdrantStore)
    ordered = list(points)
    if page_order == "reversed":
        # Simulate server returning points in different page order; the
        # commutative bounded-memory digest must remain order-independent.
        ordered = list(reversed(ordered))
    store.client = _ScrollClient(ordered)
    store.collection_exists = lambda name: True  # type: ignore[method-assign]
    return store


def test_qdrant_consistency_digest_is_streaming_page_bounded_and_order_independent():
    points = [
        {
            "id": f"id-{i}",
            "payload": {"text": f"memory {i}", "user_id": "alice"},
            "vector": [float(i), 1.0, 0.5],
        }
        for i in range(700)
    ]
    store_a = _streaming_store(points)
    state_a = store_a.collection_consistency_state("facts")
    assert state_a["exists"] is True
    assert state_a["points"] == 700
    assert len(state_a["state_sha256"]) == 64
    # Bounded page reads: never requests a single full-collection page.
    assert store_a.client.limits
    assert max(store_a.client.limits) <= 256
    # Different point ordering (server scroll order) gives the same digest.
    store_b = _streaming_store(points, page_order="reversed")
    state_b = store_b.collection_consistency_state("facts")
    assert state_a == state_b
    # Same-count payload mutation changes the digest.
    mutated = copy.deepcopy(points)
    mutated[0]["payload"]["text"] = "changed"
    state_c = _streaming_store(mutated).collection_consistency_state("facts")
    assert state_c["state_sha256"] != state_a["state_sha256"]
    # Vector-only mutation also changes the digest.
    vec_mutated = copy.deepcopy(points)
    vec_mutated[0]["vector"] = [9.0, 8.0, 7.0]
    state_d = _streaming_store(vec_mutated).collection_consistency_state("facts")
    assert state_d["state_sha256"] != state_a["state_sha256"]


def test_existing_client_mutations_respect_control_write_barrier(monkeypatch, tmp_path):
    from tests.test_phase91_reliability_coverage import _client

    client = _client(monkeypatch, tmp_path)
    control = client.mutation_coordinator.control_store
    barrier = control.acquire_write_barrier(
        "backup", owner="p94-test", ttl_seconds=60.0
    )
    with pytest.raises(WriteBarrierError, match="active backup barrier"):
        client.remember("blocked single write", user_id="alice")
    with pytest.raises(WriteBarrierError, match="active backup barrier"):
        client.add_memories([{"text": "blocked batch write", "type": "fact"}], "alice")
    with pytest.raises(WriteBarrierError, match="active backup barrier"):
        client.delete_memory("missing-id", user_id="alice")
    assert client.get_memories("alice") == []
    assert control.release_write_barrier(barrier["barrier_id"], barrier["owner"])
    memory = client.remember("allowed after release", user_id="alice")
    assert memory.text == "allowed after release"


def test_control_store_monotonic_ledger_and_config_path(tmp_path):
    config = SimpleNamespace(
        db_type="sqlite",
        sqlite_path=str(tmp_path / "auth.db"),
        control_db_path=None,
    )
    assert resolve_control_db_path(config=config) == tmp_path / "auth.db.control.db"
    control = ControlStore.for_config(config)
    first = control.record_deletion("m1", "alice", "hard_forgotten", metadata={"v": 1})
    second = control.record_deletion("m1", "bob", "deleted", metadata={"v": 2})
    assert first["memory_id"] == "m1" and second["user_id"] == "alice"
    assert control.deletion_ids() == {"m1"}
    assert control.merge_entries(
        [{"memory_id": "m2", "user_id": "alice", "reason": "deleted"}]
    ) == 1
    assert control.deletion_ids() == {"m1", "m2"}
    assert control.list_deletions(user_id="alice")[0]["memory_id"] in {"m1", "m2"}
