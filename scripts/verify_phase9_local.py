#!/usr/bin/env python3
"""Local end-to-end verification of persistent feedback, TMS and retention state.

Requires a disposable local Qdrant at QDRANT_URL (default http://127.0.0.1:6333).
Uses a temporary SQLite metadata DB and unique collections; cleans up afterwards.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

TMP_DIR = Path(tempfile.mkdtemp(prefix="hippocampai-phase9-e2e-"))
NAMESPACE = f"phase9e2e_{uuid4().hex[:10]}"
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
    from hippocampai.consistency import LifecycleStateStore

    before = _collections()
    checks: list[str] = []
    removed: list[str] = []
    try:
        sqlite_path = str(TMP_DIR / "lifecycle_state.db")
        config = Config()
        config.qdrant_url = QDRANT_URL
        config.qdrant_api_key = QDRANT_API_KEY or None
        config.collection_facts = f"{NAMESPACE}_facts"
        config.collection_prefs = f"{NAMESPACE}_prefs"
        config.llm_provider = "none"
        config.allow_cloud = False
        config.db_type = "sqlite"
        config.sqlite_path = sqlite_path
        config.enable_scheduler = False
        config.enable_realtime_graph = False
        config.enable_graph_retrieval = False
        config.enable_truth_maintenance = True
        config.enable_triggers = False
        config.enable_prospective_memory = False
        config.enable_procedural_memory = False
        config.enable_mutation_coordination = True

        client = MemoryClient(config=config, enable_telemetry=False)
        check = lambda condition, message: _check(condition, message, checks)  # noqa: E731
        user = f"phase9-user-{uuid4().hex[:6]}"
        memory = client.remember(
            "Ravi prefers strong filter coffee before standup",
            user_id=user,
            type="preference",
        )
        client.rate_recall(memory.id, user, "relevant", "coffee preference")
        belief = client.get_belief_state(memory.id)
        check(belief is not None, "client TMS belief created with persistence enabled")
        client.revise_belief(belief.belief_id, "retracted", reason="user corrected")
        policy = client.create_retention_policy(
            name="phase9-policy",
            retention_days=45,
            user_id=user,
            min_importance=7.5,
        )
        store_before = LifecycleStateStore(sqlite_path).stats()
        check(
            store_before.get("feedback", 0) >= 1
            and store_before.get("tms_belief", 0) >= 1
            and store_before.get("retention_policy", 0) >= 1,
            "feedback/TMS/retention state persisted to SQLite lifecycle table",
        )

        # Simulate process restart with a fresh client reading the same SQLite DB.
        restarted = MemoryClient(config=config, enable_telemetry=False)
        check(
            restarted.feedback_manager.get_memory_feedback_score(memory.id, user_id=user) == 1.0,
            "feedback score survives client restart",
        )
        restored_belief = restarted.get_belief_state(memory.id)
        check(
            restored_belief is not None
            and restored_belief.belief_id == belief.belief_id
            and restored_belief.state.value == "retracted"
            and restored_belief.revisions[-1].reason == "user corrected",
            "TMS belief state/revision survives client restart and remains excluded from recall",
        )
        check(
            not any(
                result.memory.id == memory.id
                for result in restarted.recall("Ravi coffee standup", user, k=5)
            ),
            "persisted retracted belief still filters recall after restart",
        )
        restored_policies = restarted.list_retention_policies(user_id=user)
        check(
            len(restored_policies) == 1
            and restored_policies[0].id == policy.id
            and restored_policies[0].retention_days == 45
            and restored_policies[0].min_importance == 7.5,
            "retention policy survives client restart",
        )
        restarted.delete_retention_policy(policy.id)
        check(
            LifecycleStateStore(sqlite_path).get("retention_policy", policy.id) is None,
            "deleted retention policy is removed durably",
        )
        restarted.delete_memory(memory.id, user)
        check(
            LifecycleStateStore(sqlite_path).get("tms_belief", belief.belief_id) is None
            and LifecycleStateStore(sqlite_path).get("feedback", memory.id) is None,
            "memory deletion purges persisted TMS belief and feedback state",
        )
    finally:
        removed = _cleanup_qdrant(before)
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    print("Phase 9 local end-to-end checks passed:")
    for item in checks:
        print(f"  [ok] {item}")
    print(f"Cleaned Qdrant collections created by this run: {removed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
