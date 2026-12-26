#!/usr/bin/env python3
"""Local Phase 13 verification: API service lifecycle wiring and routes."""

import asyncio
import re
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

checks: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    checks.append(message)


DIMENSION = 384


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class WordEmbedder:
    dimension = DIMENSION

    def encode_single(self, text: str) -> np.ndarray:
        vector = np.zeros(DIMENSION, dtype=np.float32)
        for word in words(text):
            vector[zlib.crc32(word.encode()) % DIMENSION] += 1
        return vector / (np.linalg.norm(vector) or 1)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([self.encode_single(text) for text in texts])


class WordReranker:
    def __init__(self, *args, **kwargs):
        pass

    def rerank(self, query, candidates, top_k):
        scored = [
            (doc_id, text, score, float(len(set(words(query)) & set(words(text)))))
            for doc_id, text, score in candidates
        ]
        return sorted(scored, key=lambda item: item[3], reverse=True)[:top_k]


async def main() -> int:
    from qdrant_client import QdrantClient

    import hippocampai.vector.qdrant_store as qdrant_module
    from hippocampai.consistency import MutationStore
    from hippocampai.consistency.lifecycle_store import LifecycleStateStore
    from hippocampai.feedback.feedback_manager import FeedbackType
    from hippocampai.retention.policies import RetentionPolicyManager
    from hippocampai.services.memory_service import MemoryManagementService
    from hippocampai.storage.local_store import LocalMemoryKVStore

    original_qdrant_client = qdrant_module.QdrantClient
    qdrant_module.QdrantClient = lambda **kwargs: QdrantClient(":memory:")
    try:
        with tempfile.TemporaryDirectory(prefix="hippocampai-phase13-") as tmp:
            db_path = str(Path(tmp) / "lifecycle.db")
            kv = LocalMemoryKVStore(cache_ttl=60)
            await kv.connect()
            store = qdrant_module.QdrantStore(
                collection_facts="phase13_local_facts",
                collection_prefs="phase13_local_prefs",
                dimension=DIMENSION,
            )
            service = MemoryManagementService(
                qdrant_store=store,
                embedder=WordEmbedder(),
                reranker=WordReranker(),
                redis_store=kv,
                mutation_store=MutationStore(db_path),
                lifecycle_store=LifecycleStateStore(db_path),
            )
            try:
                memory = await service.create_memory(
                    text="Alice likes tea", user_id="alice", importance=8.0
                )
                belief = service.get_belief_state(memory.id)
                check(
                    belief is not None and belief.state.value == "active",
                    "service create_memory registers durable TMS belief",
                )
                await service.update_memory(memory.id, text="Alice likes green tea")
                belief = service.get_belief_state(memory.id)
                check(
                    belief is not None
                    and belief.text == "Alice likes green tea"
                    and belief.revisions[-1].reason == "memory_updated",
                    "service update records belief revision",
                )
                service.revise_belief(belief.belief_id, "retracted", reason="correction")
                recalled = await service.recall_memories("green tea", user_id="alice", k=5)
                listed = await service.get_memories("alice")
                check(
                    all(r.memory.id != memory.id for r in recalled)
                    and all(m.id != memory.id for m in listed),
                    "retracted belief hidden from recall and get_memories",
                )

                event = service.record_feedback(
                    memory.id, "alice", FeedbackType.RELEVANT, query="tea"
                )
                check(
                    event.score == 1.0 and service.get_feedback_stats("alice").get("relevant") == 1,
                    "service records user-scoped feedback and stats",
                )

                policy = service.create_retention_policy(
                    name="short", retention_days=1, user_id="alice", min_importance=9.0
                )
                from datetime import datetime, timedelta, timezone

                collection = memory.collection_name(store.collection_facts, store.collection_prefs)
                store.client.set_payload(
                    collection_name=collection,
                    payload={
                        "created_at": (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()
                    },
                    points=[memory.id],
                )
                dry = await service.apply_retention_policies(user_id="alice", dry_run=True)
                check(
                    dry["deleted"] == 1
                    and dry["decisions"][0]["decision"] == "delete"
                    and await service.get_memory(memory.id) is not None,
                    "retention dry-run explains eligible deletion without deleting",
                )
                applied = await service.apply_retention_policies(user_id="alice", dry_run=False)
                check(
                    applied["deleted"] == 1
                    and await service.get_memory(memory.id) is None
                    and service.get_belief_state(memory.id) is None
                    and service.get_memory_feedback(memory.id, user_id="alice") is None,
                    "retention async delete clears memory, TMS, feedback and cache",
                )
                check(
                    service.get_retention_policy(policy.id).deleted_count == 1,
                    "retention policy statistics persist deletion count",
                )

                # Verify manager async callback behavior independently.
                deleted_ids: list[str] = []

                class FakeQdrant:
                    collection_facts = "facts"
                    collection_prefs = "prefs"

                    def scroll(self, collection_name, filters=None, limit=10000):
                        return [
                            {
                                "id": "m1" if collection_name == "facts" else "m2",
                                "payload": {
                                    "user_id": "alice",
                                    "created_at": (
                                        datetime.now(timezone.utc) - timedelta(days=3)
                                    ).isoformat(),
                                },
                            }
                        ]

                async def async_delete(mid: str) -> bool:
                    deleted_ids.append(mid)
                    return True

                manager = RetentionPolicyManager(
                    qdrant_store=FakeQdrant(), delete_callback=async_delete
                )
                manager.create_policy(name="p", retention_days=1, user_id="alice")
                result = await manager.apply_policies_async(user_id="alice")
                check(
                    deleted_ids == ["m1", "m2"] and result["deleted"] == 2,
                    "retention manager async apply awaits async delete callbacks",
                )

                from hippocampai.api import async_app

                def route_paths(routes, prefix=""):
                    found = set()
                    for route in routes:
                        path = getattr(route, "path", None)
                        if path:
                            found.add(prefix + path)
                        nested_router = getattr(route, "original_router", None)
                        if nested_router is not None:
                            context = getattr(route, "include_context", None)
                            nested_prefix = prefix + (getattr(context, "prefix", "") or "")
                            found.update(route_paths(nested_router.routes, nested_prefix))
                    return found

                paths = route_paths(async_app.app.routes)
                check(
                    "/api/lifecycle/retention/policies" in paths
                    and "/api/lifecycle/tms/beliefs/evaluate" in paths
                    and "/api/lifecycle/feedback/{memory_id}" in paths,
                    "lifecycle routes are mounted on the async API app",
                )
            finally:
                await kv.close()
    finally:
        qdrant_module.QdrantClient = original_qdrant_client

    print("Phase 13 local verification checks passed:")
    for item in checks:
        print(f"  [ok] {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
