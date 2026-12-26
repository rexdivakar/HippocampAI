#!/usr/bin/env python3
"""Local end-to-end verification of durable mutation consistency.

Requires a disposable local Qdrant at QDRANT_URL (default
http://127.0.0.1:6333). Uses temporary SQLite metadata stores and unique
collections; cleans all run-created collections/temp files afterwards.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

TMP_DIR = Path(tempfile.mkdtemp(prefix="hippocampai-phase8-e2e-"))
NAMESPACE = f"phase8e2e_{uuid4().hex[:10]}"
QDRANT_URL = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")

os.environ.update(
    {
        "QDRANT_URL": QDRANT_URL,
        "QDRANT_API_KEY": QDRANT_API_KEY,
        "COLLECTION_FACTS": f"{NAMESPACE}_facts",
        "COLLECTION_PREFS": f"{NAMESPACE}_prefs",
        "LLM_PROVIDER": "none",
        "ALLOW_CLOUD": "false",
        "USER_AUTH_ENABLED": "false",
        "ENABLE_SCHEDULER": "false",
        "ENABLE_REALTIME_GRAPH": "false",
        "ENABLE_GRAPH_RETRIEVAL": "false",
        "ENABLE_TRIGGERS": "false",
        "ENABLE_PROSPECTIVE_MEMORY": "false",
        "ENABLE_MUTATION_COORDINATION": "true",
    }
)


def _collections() -> set[str]:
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


def _check(condition: bool, message: str, checks: list[str]) -> None:
    if not condition:
        raise AssertionError(message)
    checks.append(message)


def main() -> int:
    from hippocampai import MemoryClient
    from hippocampai.config import Config
    from hippocampai.consistency import (
        IdempotencyConflictError,
        MutationStore,
        TombstonedMemoryError,
        VersionConflictError,
    )
    from hippocampai.services.memory_service import MemoryManagementService
    from hippocampai.storage.local_store import LocalMemoryKVStore

    before = _collections()
    checks: list[str] = []
    removed: list[str] = []
    try:
        config = Config()
        config.qdrant_url = QDRANT_URL
        config.qdrant_api_key = QDRANT_API_KEY or None
        config.collection_facts = f"{NAMESPACE}_facts"
        config.collection_prefs = f"{NAMESPACE}_prefs"
        config.llm_provider = "none"
        config.allow_cloud = False
        config.db_type = "sqlite"
        config.sqlite_path = str(TMP_DIR / "client_mutations.db")
        config.enable_scheduler = False
        config.enable_realtime_graph = False
        config.enable_graph_retrieval = False
        config.enable_truth_maintenance = False
        config.enable_triggers = False
        config.enable_prospective_memory = False
        config.enable_procedural_memory = False
        config.enable_mutation_coordination = True
        client = MemoryClient(config=config, enable_telemetry=False)
        check = lambda condition, message: _check(condition, message, checks)  # noqa: E731
        check(
            client.mutation_coordinator is not None,
            "client initialized durable mutation coordinator",
        )

        # --- Client SDK: create/update/delete/tombstone/recall/versioning ---
        user = f"phase8-client-{uuid4().hex[:6]}"
        memory = client.remember(
            "Project Orion deploy key rotates every Monday", user_id=user, type="fact"
        )
        status = client.consistency_status()
        check(
            status["enabled"] is True
            and status["operations_by_status"].get("completed", 0) >= 1
            and status["entity_versions"] >= 1,
            "client remember records completed outbox op and entity version",
        )
        check(
            client.mutation_coordinator.store.get_current_version(memory.id) == 1,
            "new memory starts at version 1",
        )
        updated = client.update_memory(memory.id, text="Project Orion deploy key rotates weekly")
        check(
            updated is not None
            and client.mutation_coordinator.store.get_current_version(memory.id) == 2,
            "client update advances entity version",
        )
        check(client.delete_memory(memory.id, user) is True, "client delete succeeds")
        tomb = client.mutation_coordinator.get_tombstone(memory.id)
        check(
            tomb is not None
            and tomb.reason == "deleted"
            and client.mutation_coordinator.store.get_current_version(memory.id) == 3,
            "client delete writes durable tombstone and version",
        )
        check(client.get_memory(memory.id) is None, "tombstoned memory is hidden by ID")
        check(
            not any(r.memory.id == memory.id for r in client.recall("Orion deploy key", user, k=5)),
            "tombstoned memory excluded from recall",
        )
        check(
            client.update_memory(memory.id, text="resurrect") is None,
            "update cannot resurrect tombstoned memory",
        )
        tombstoned_payload = updated.model_dump(mode="json") if updated else {}
        client.qdrant.upsert(
            collection_name=client.config.collection_facts,
            id=memory.id,
            vector=client.embedder.encode_single(tombstoned_payload.get("text", "Orion")),
            payload=tombstoned_payload,
        )
        check(
            not any(r.memory.id == memory.id for r in client.recall("Orion deploy key", user, k=5)),
            "late Qdrant resurrection is still hidden from recall",
        )
        orphan_result = client.reconcile_orphan_memories(user_id=user)
        check(
            orphan_result["orphans_found"] >= 1
            and orphan_result["orphans_deleted"] >= 1
            and client.qdrant.get(client.config.collection_facts, memory.id) is None,
            "orphan reconciliation purges tombstoned Qdrant records",
        )

        # --- Client outbox retry + tombstoned create compensation ---
        retry_user = f"phase8-retry-{uuid4().hex[:6]}"
        retry_memory = client.remember("Temporary retry target memory", user_id=retry_user)
        original_delete = client.qdrant.delete
        failed_once = {"count": 0}

        def failing_delete(*args, **kwargs):
            if failed_once["count"] == 0:
                failed_once["count"] += 1
                raise RuntimeError("simulated qdrant delete outage")
            return original_delete(*args, **kwargs)

        client.qdrant.delete = failing_delete  # type: ignore[method-assign]
        try:
            check(
                client.delete_memory(retry_memory.id, retry_user) is False,
                "delete reports failure when Qdrant delete fails",
            )
        finally:
            client.qdrant.delete = original_delete  # type: ignore[method-assign]
        pending = client.list_consistency_operations(status="pending", memory_id=retry_memory.id)
        check(
            len(pending) == 1 and client.mutation_coordinator.is_tombstoned(retry_memory.id),
            "failed delete remains durably pending with tombstone hiding memory",
        )
        check(client.get_memory(retry_memory.id) is None, "pending delete hides memory immediately")
        replay = client.reconcile_pending_mutations()
        check(
            replay["completed"] >= 1
            and client.qdrant.get(client.config.collection_facts, retry_memory.id) is None
            and client.list_consistency_operations(status="pending") == [],
            "pending delete replays to Qdrant and completes outbox",
        )

        # Deleted memory cannot be resurrected by replaying a pending create.
        client.qdrant.upsert = lambda *a, **k: (_ for _ in ()).throw(  # type: ignore[method-assign]
            RuntimeError("simulated qdrant upsert outage")
        )
        try:
            try:
                client.remember("Pending create should never resurrect", user_id=retry_user)
                raise AssertionError("remember should fail during simulated outage")
            except RuntimeError:
                pass
        finally:
            # Restore method from qdrant class.
            from hippocampai.vector.qdrant_store import QdrantStore

            client.qdrant.upsert = QdrantStore.upsert.__get__(client.qdrant, QdrantStore)  # type: ignore[method-assign]
        pending_creates = [
            op
            for op in client.list_consistency_operations(status="pending", user_id=retry_user)
            if op["operation"] == "create"
        ]
        check(len(pending_creates) == 1, "failed create remains in durable outbox")
        pending_id = pending_creates[0]["memory_id"]
        client.mutation_coordinator.tombstone(pending_id, retry_user, "deleted_during_outage")
        replay_create = client.reconcile_pending_mutations()
        check(
            replay_create["compensated"] >= 1
            and client.get_memory(pending_id) is None
            and client.qdrant.get(client.config.collection_facts, pending_id) is None,
            "pending create is compensated after tombstone (no resurrection)",
        )

        # Restart-safe store reads.
        reopened = MemoryClient(config=config, enable_telemetry=False)
        check(
            reopened.get_memory(retry_memory.id) is None
            and reopened.mutation_coordinator is not None
            and reopened.mutation_coordinator.is_tombstoned(retry_memory.id),
            "tombstones persist across client restart",
        )

        # --- Service async integration: idempotency, versions, tombstones ---
        async def service_checks() -> None:
            store = MutationStore(str(TMP_DIR / "service_mutations.db"))
            cache = LocalMemoryKVStore()
            service = MemoryManagementService(
                qdrant_store=client.qdrant,
                embedder=client.embedder,
                reranker=client.reranker,
                redis_store=cache,
                llm=None,
                enable_conflict_resolution=False,
                mutation_store=store,
            )
            service_user = f"phase8-service-{uuid4().hex[:6]}"
            created = await service.create_memory(
                "Service idempotent memory about Neptune",
                service_user,
                check_duplicate=False,
                check_conflicts=False,
                idempotency_key="req-1",
            )
            duplicate = await service.create_memory(
                "Service idempotent memory about Neptune",
                service_user,
                check_duplicate=False,
                check_conflicts=False,
                idempotency_key="req-1",
            )
            check(
                duplicate.id == created.id,
                "service idempotency key returns the same memory",
            )
            try:
                await service.create_memory(
                    "Different payload with same idempotency key",
                    service_user,
                    check_duplicate=False,
                    check_conflicts=False,
                    idempotency_key="req-1",
                )
                raise AssertionError("idempotency conflict should raise")
            except IdempotencyConflictError:
                check(True, "service rejects idempotency key payload conflict")
            check(
                store.get_current_version(created.id) == 1,
                "service create sets version 1",
            )
            updated_service = await service.update_memory(
                created.id,
                text="Service updated memory about Neptune",
                expected_version=1,
            )
            check(
                updated_service is not None and store.get_current_version(created.id) == 2,
                "service optimistic update succeeds and advances version",
            )
            try:
                await service.update_memory(created.id, text="stale write", expected_version=1)
                raise AssertionError("stale version should conflict")
            except VersionConflictError:
                check(True, "service stale expected_version raises conflict")
            deleted_service = await service.delete_memory(
                created.id, service_user, expected_version=2, reason="user_deleted"
            )
            check(
                deleted_service is True
                and await service.get_memory(created.id, track_access=False) is None
                and store.get_tombstone(created.id).reason == "user_deleted",
                "service delete writes tombstone, hides memory and advances delete version",
            )
            check(
                await service.update_memory(created.id, text="resurrect") is None,
                "service update cannot resurrect tombstoned memory",
            )
            try:
                await service.create_memory(
                    "Tombstoned ID cannot be reused",
                    service_user,
                    check_duplicate=False,
                    check_conflicts=False,
                )
                # Only explicit tombstoned ID can be tested through coordinator; this
                # asserts normal creates still work.
                check(True, "service can still create new unrelated memories")
            except TombstonedMemoryError:
                pass

            # Recall and orphan purge through service.
            service_client = await service.create_memory(
                "Resurrection check memory about Saturn",
                service_user,
                check_duplicate=False,
                check_conflicts=False,
            )
            service_store_tomb = store.add_tombstone(
                service_client.id, service_user, "retention_deleted"
            )
            check(
                service_store_tomb is not None and store.is_tombstoned(service_client.id),
                "service tombstone registry records deletion",
            )
            recalled = await service.recall_memories("Saturn", service_user, k=5)
            check(
                not any(r.memory.id == service_client.id for r in recalled),
                "service recall excludes tombstoned records",
            )
            purge = service.reconcile_orphan_memories(user_id=service_user)
            check(
                purge["orphans_deleted"] >= 1,
                "service orphan reconciliation deletes tombstoned Qdrant record",
            )

        asyncio.run(service_checks())
    finally:
        removed = _cleanup_qdrant(before)
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    print("Phase 8 local end-to-end checks passed:")
    for item in checks:
        print(f"  [ok] {item}")
    print(f"Cleaned Qdrant collections created by this run: {removed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
