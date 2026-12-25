#!/usr/bin/env python3
"""Local end-to-end verification of Phase 5 forgetting, TMS and retention.

Requires a disposable local Qdrant at QDRANT_URL (default
http://127.0.0.1:6333). Uses the real SDK with graph, TMS, sessions, feedback,
versioning, retention policies and unique collections; cleans up all created
collections, graph files and temp files afterwards.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

TMP_DIR = Path(tempfile.mkdtemp(prefix="hippocampai-phase5-e2e-"))
NAMESPACE = f"phase5e2e_{uuid4().hex[:10]}"
QDRANT_URL = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")
GRAPH_PATH = TMP_DIR / "knowledge_graph.json"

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
        "ENABLE_REALTIME_GRAPH": "true",
        "ENABLE_GRAPH_RETRIEVAL": "true",
        "ENABLE_TRIGGERS": "false",
        "ENABLE_PROSPECTIVE_MEMORY": "false",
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


def _age_payload(client, memory, *, days: int = 60, pinned: bool = False) -> None:
    collection = memory.collection_name(
        client.config.collection_facts, client.config.collection_prefs
    )
    data = client.qdrant.get(collection, memory.id)
    assert data is not None
    payload = data["payload"]
    payload["created_at"] = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    if pinned:
        payload.setdefault("metadata", {})["pinned"] = True
    client.qdrant.update(collection, memory.id, payload)


def main() -> int:
    from hippocampai import ChangeType, MemoryClient
    from hippocampai.config import Config
    from hippocampai.graph.graph_persistence import save as save_graph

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
        config.enable_scheduler = False
        config.enable_realtime_graph = True
        config.enable_graph_retrieval = True
        config.enable_truth_maintenance = True
        config.enable_triggers = False
        config.enable_prospective_memory = False
        config.graph_persistence_path = str(GRAPH_PATH)
        client = MemoryClient(config=config, enable_telemetry=False)
        check = lambda condition, message: _check(condition, message, checks)  # noqa: E731
        user = f"phase5-user-{uuid4().hex[:6]}"

        # --- Session-derived content invalidation ---
        session = client.create_session(user, title="Phase 5 session")
        session_memory = client.remember(
            "Session secret memory about Project Nimbus",
            user_id=user,
            session_id=session.id,
            type="fact",
        )
        loaded_session = client.get_session(session.id)
        assert loaded_session is not None
        loaded_session.summary = "Derived summary mentioning Project Nimbus"
        loaded_session.add_fact("Project Nimbus is secret", sources=[session_memory.id])
        loaded_session.add_entity("Nimbus", "project")
        loaded_session.memory_count = 1
        loaded_session.total_tokens = session_memory.token_count
        loaded_session.total_characters = session_memory.text_length
        client.session_manager._save_session(loaded_session)
        check(
            client.delete_memory(session_memory.id, user) is True,
            "session memory delete succeeds",
        )
        client.session_manager.active_sessions.clear()
        reloaded_session = client.get_session(session.id)
        check(
            reloaded_session is not None
            and reloaded_session.summary is None
            and reloaded_session.facts == []
            and reloaded_session.entities == {}
            and reloaded_session.memory_count == 0,
            "session summary/facts/entities/counters invalidated after deletion",
        )

        # --- Graph and persisted graph cleanup ---
        m1 = client.remember(
            "Alice works at Google on Project Nimbus", user_id=user, tags=["unique_phase5_topic"]
        )
        m2 = client.remember("Bob works at Google on Project Atlas", user_id=user)
        client.graph.link_memory_to_topic(m1.id, "only-m1-topic")
        client.graph.link_memory_to_topic(m1.id, "shared-topic")
        client.graph.link_memory_to_topic(m2.id, "shared-topic")
        save_graph(client.graph, str(GRAPH_PATH))
        check(
            m1.id in client.graph.graph and m1.id in GRAPH_PATH.read_text(),
            "graph contains memory before deletion",
        )
        client.delete_memory(m1.id, user)
        graph_text = GRAPH_PATH.read_text()
        check(
            m1.id not in client.graph.graph and m1.id not in graph_text,
            "deleted memory removed from live and persisted graph",
        )
        check(
            "only-m1-topic" not in client.graph._topic_index
            and "shared-topic" in client.graph._topic_index
            and m2.id in client.graph.graph,
            "orphan graph topic pruned while shared/m2 graph data remains",
        )
        check(client.get_memory(m2.id) is not None, "shared graph memory preserved")

        # --- TMS retraction filtering and deletion purge ---
        retracted = client.remember(
            "Dana likes mango smoothies every morning", user_id=user, type="preference"
        )
        active = client.remember(
            "Dana likes mango smoothies with breakfast", user_id=user, type="preference"
        )
        belief = client.get_belief_state(retracted.id)
        check(belief is not None, "TMS belief recorded when enabled")
        client.revise_belief(belief.belief_id, "retracted", reason="user corrected")
        recalled_ids = [r.memory.id for r in client.recall("Dana mango smoothies", user, k=1)]
        check(
            recalled_ids == [active.id],
            f"TMS retracted memory excluded while active candidate fills top-k ({recalled_ids})",
        )
        check(
            client.get_memory(retracted.id) is not None,
            "retracted memory still inspectable by ID for audit",
        )
        check(client.forget_memory(retracted.id, user) is True, "explicit forget alias works")
        check(
            client.get_belief_state(retracted.id) is None,
            "deleted memory belief record purged from TMS",
        )

        # --- Update versioning/TMS sync and delete version/feedback purge ---
        updated_mem = client.remember(
            "Alice likes coffee in the morning", user_id=user, type="preference"
        )
        client.rate_recall(updated_mem.id, user, "relevant", "coffee")
        updated = client.update_memory(updated_mem.id, text="Alice likes espresso in the morning")
        check(
            updated is not None and updated.text == "Alice likes espresso in the morning",
            "memory update succeeds",
        )
        history = client.get_memory_history(updated_mem.id)
        check(
            len(history) >= 2
            and history[0].data.get("text") == "Alice likes coffee in the morning"
            and history[-1].data.get("text") == "Alice likes espresso in the morning",
            "update stores previous/new version snapshots for rollback",
        )
        belief_after_update = client.get_belief_state(updated_mem.id)
        check(
            belief_after_update is not None
            and belief_after_update.text == "Alice likes espresso in the morning",
            "TMS belief text synced on update",
        )
        rolled_back = client.rollback_memory(updated_mem.id, 1)
        check(
            rolled_back is not None and rolled_back.text == "Alice likes coffee in the morning",
            "rollback restores pre-update version",
        )
        client.delete_memory(updated_mem.id, user)
        check(client.get_memory_history(updated_mem.id) == [], "deleted memory versions purged")
        check(
            client.feedback_manager.get_memory_feedback_score(updated_mem.id) == 0.5,
            "deleted memory feedback purged",
        )
        deleted_audits = client.get_audit_trail(
            memory_id=updated_mem.id, change_type=ChangeType.DELETED
        )
        check(
            len(deleted_audits) == 1 and deleted_audits[0].metadata.get("forgotten") is True,
            "deletion audit entry remains accountable without content",
        )
        recalled_after_delete = [
            result.memory.id for result in client.recall("Alice espresso coffee", user, k=5)
        ]
        check(
            updated_mem.id not in recalled_after_delete,
            "deleted memory cannot resurface in recall",
        )

        # --- Expiration invalidation through client ---
        expired = client.remember("Temporary expiry memory with zephyr token", user_id=user)
        client.rate_recall(expired.id, user, "relevant", "zephyr")
        collection = expired.collection_name(
            client.config.collection_facts, client.config.collection_prefs
        )
        payload = client.qdrant.get(collection, expired.id)["payload"]
        payload["expires_at"] = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
        client.qdrant.update(collection, expired.id, payload)
        client.expire_memories(user_id=user)
        check(client.get_memory(expired.id) is None, "expired memory physically removed")
        check(
            client.feedback_manager.get_memory_feedback_score(expired.id) == 0.5
            and client.get_belief_state(expired.id) is None,
            "expired memory derived artifacts purged",
        )

        # --- Selective retention with protection/explanation and cleanup callback ---
        old = client.remember("Old retention memory zephyr token", user_id=user)
        client.update_memory(old.id, text="Old retention memory updated zephyr token")
        client.rate_recall(old.id, user, "relevant", "zephyr")
        _age_payload(client, old, days=90)
        pinned = client.remember("Pinned retention memory must survive", user_id=user)
        _age_payload(client, pinned, days=90, pinned=True)
        protected = client.remember(
            "Protected retention memory must survive",
            user_id=user,
            tags=["protected"],
        )
        _age_payload(client, protected, days=90)
        recent = client.remember("Recent retention memory stays", user_id=user)

        policy = client.create_retention_policy(
            name="phase5-cleanup",
            retention_days=30,
            user_id=user,
            min_importance=9.0,
        )
        dry = client.apply_retention_policies(user_id=user, dry_run=True)
        decisions = {d["memory_id"]: d for d in dry["decisions"]}
        check(
            decisions[old.id]["decision"] == "delete" and decisions[old.id]["reason"] == "eligible",
            "dry-run identifies eligible old memory with reason",
        )
        check(
            decisions[pinned.id]["reason"] == "pinned_or_protected"
            and decisions[protected.id]["reason"] == "pinned_or_protected"
            and decisions[recent.id]["reason"] == "within_retention_window",
            "dry-run protects pinned/protected/recent memories with reasons",
        )
        check(
            dry["dry_run"] is True
            and dry["deleted"] == 1
            and dry["protected_count"] == 2
            and client.get_memory(old.id) is not None,
            "dry-run reports without deleting",
        )
        applied = client.apply_retention_policies(user_id=user, dry_run=False)
        check(
            applied["deleted"] == 1
            and client.get_memory(old.id) is None
            and policy.deleted_count == 1,
            "retention policy deletes eligible old memory via cleanup callback",
        )
        check(
            client.get_belief_state(old.id) is None
            and client.feedback_manager.get_memory_feedback_score(old.id) == 0.5
            and client.get_memory_history(old.id) == []
            and old.id not in client.graph.graph,
            "retention deletion invalidates TMS/feedback/versions/graph",
        )
        check(
            client.get_memory(pinned.id) is not None
            and client.get_memory(protected.id) is not None
            and client.get_memory(recent.id) is not None,
            "protected/pinned/recent memories preserved by retention policy",
        )
        recalled_after_retention = [
            result.memory.id for result in client.recall("Old retention zephyr token", user, k=5)
        ]
        check(
            old.id not in recalled_after_retention,
            "retention-deleted memory cannot resurface in recall",
        )

        cleanup_ids = [pinned.id, protected.id, recent.id, m2.id]
        for memory_id in cleanup_ids:
            client.delete_memory(memory_id, user)
        check(
            all(client.get_memory(mid) is None for mid in cleanup_ids),
            "remaining test memories cleaned up",
        )
        check(
            client.get_retention_statistics()["total_memories_deleted"] == 1,
            "retention statistics reflect deleted memory",
        )
    finally:
        removed = _cleanup_qdrant(before)
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    print("Phase 5 local end-to-end checks passed:")
    for item in checks:
        print(f"  [ok] {item}")
    print(f"Cleaned Qdrant collections created by this run: {removed}")
    return 0


def _check(condition: bool, message: str, checks: list[str]) -> None:
    if not condition:
        raise AssertionError(message)
    checks.append(message)


if __name__ == "__main__":
    raise SystemExit(main())
