#!/usr/bin/env python3
"""Local end-to-end verification of Phase 6 feedback, context and consolidation.

Requires a disposable local Qdrant at QDRANT_URL (default
http://127.0.0.1:6333). Uses the real SDK and cleans up all created
collections/temp files afterwards.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

TMP_DIR = Path(tempfile.mkdtemp(prefix="hippocampai-phase6-e2e-"))
NAMESPACE = f"phase6e2e_{uuid4().hex[:10]}"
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
        "ENABLE_REALTIME_GRAPH": "false",
        "ENABLE_GRAPH_RETRIEVAL": "false",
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


def _check(condition: bool, message: str, checks: list[str]) -> None:
    if not condition:
        raise AssertionError(message)
    checks.append(message)


def main() -> int:
    from hippocampai import MemoryClient
    from hippocampai.config import Config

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
        config.enable_realtime_graph = False
        config.enable_graph_retrieval = False
        config.enable_truth_maintenance = False
        config.enable_triggers = False
        config.enable_prospective_memory = False
        config.enable_procedural_memory = False
        config.graph_persistence_path = str(GRAPH_PATH)
        client = MemoryClient(config=config, enable_telemetry=False)
        check = lambda condition, message: _check(condition, message, checks)  # noqa: E731

        # --- User-scoped feedback ranking and breakdown ---
        user = f"phase6-feedback-{uuid4().hex[:6]}"
        coffee = client.remember(
            "Project Phoenix launch is scheduled for Monday morning",
            user_id=user,
            type="fact",
        )
        friday = client.remember(
            "Project Phoenix launch is scheduled for Friday morning",
            user_id=user,
            type="fact",
        )
        query = "When is the Project Phoenix launch scheduled morning?"
        baseline = {r.memory.id: r for r in client.recall(query, user, k=5)}
        check(
            coffee.id in baseline
            and friday.id in baseline
            and baseline[coffee.id].breakdown.get("feedback") == 0.5,
            "baseline recall includes neutral feedback breakdown",
        )
        neutral_coffee = baseline[coffee.id].score
        neutral_friday = baseline[friday.id].score

        client.rate_recall(coffee.id, user, "relevant", query)
        client.rate_recall(friday.id, user, "outdated", query)
        client.rate_recall(friday.id, "another-user", "relevant", query)
        after = {r.memory.id: r for r in client.recall(query, user, k=5)}
        check(
            after[coffee.id].score > neutral_coffee
            and after[coffee.id].breakdown["feedback"] == 1.0,
            "positive feedback raises relevance score for owning user",
        )
        check(
            after[friday.id].score < neutral_friday
            and after[friday.id].breakdown["feedback"] == 0.1,
            "outdated feedback lowers relevance score",
        )
        check(
            client.feedback_manager.get_memory_feedback_score(coffee.id, user_id=user) == 1.0
            and client.feedback_manager.get_memory_feedback_score(coffee.id, user_id="other")
            == 0.5,
            "feedback score is scoped per user",
        )
        check(
            client.feedback_manager.get_memory_feedback_score(friday.id, user_id="another-user")
            == 1.0,
            "other tenant feedback does not overwrite owner feedback",
        )

        # --- Context assembly provenance, drop reasons and summary ---
        pack = client.assemble_context(
            query,
            user,
            token_budget=500,
            max_items=1,
            deduplicate=False,
            min_relevance=0.0,
        )
        check(
            len(pack.selected_items) == 1 and "feedback" in pack.selected_items[0].score_breakdown,
            "context assembly carries retrieval score breakdown (feedback)",
        )
        check(
            pack.metadata.get("drop_reasons", {}).get("max_items", 0) >= 1
            and pack.metadata.get("tokens_remaining", -1) >= 0,
            "context pack reports structured drop reasons and remaining budget",
        )
        check(
            pack.citations == [item.memory_id for item in pack.selected_items],
            "context citations match selected memories",
        )

        # Use a controlled LLM fake to verify summary path with a real client.
        summary_client = MemoryClient(config=config, enable_telemetry=False)
        summary_client.llm = SimpleNamespace(generate=lambda *a, **k: "Project Phoenix Monday")
        summary_user = f"phase6-summary-{uuid4().hex[:6]}"
        summary_client.remember("Project Phoenix launch Monday morning " * 12, user_id=summary_user)
        summary_client.remember(
            "Project Phoenix launch Monday morning details " * 12, user_id=summary_user
        )
        summary_pack = summary_client.assemble_context(
            "Project Phoenix launch Monday morning",
            summary_user,
            token_budget=200,
            max_items=2,
            allow_summaries=True,
            recency_bias=0.0,
            min_relevance=0.0,
            deduplicate=False,
        )
        check(
            any(item.metadata.get("summarized") is True for item in summary_pack.selected_items),
            "context assembly summarizes overflowing items when LLM is available",
        )

        # --- Evidence-preserving consolidation preview/apply/protection ---
        consol_user = f"phase6-consol-{uuid4().hex[:6]}"
        src1 = client.remember(
            "Alice likes oat milk latte in the morning",
            user_id=consol_user,
            type="preference",
            tags=["consolidation-test"],
            importance=4.0,
        )
        src2 = client.remember(
            "Alice prefers oat milk latte every morning",
            user_id=consol_user,
            type="preference",
            tags=["consolidation-test", "morning"],
            importance=6.0,
        )
        client.rate_recall(src1.id, consol_user, "relevant", "oat milk latte")

        preview = client.preview_consolidation(similarity_threshold=0.5, user_id=consol_user)
        check(
            preview["would_consolidate"] == 1
            and preview["clusters"][0]["memory_ids"] == [src1.id, src2.id],
            "consolidation preview reports cluster without writes",
        )
        check(
            preview["clusters"][0]["provenance"]["consolidated_from"] == [src1.id, src2.id]
            and "Alice likes oat milk latte" in preview["clusters"][0]["merged_text"]
            and "Alice prefers oat milk latte" in preview["clusters"][0]["merged_text"],
            "consolidation preview preserves all evidence with source provenance",
        )
        dry = client.consolidate_all_memories(
            similarity_threshold=0.5, dry_run=True, user_id=consol_user
        )
        check(
            dry == 1
            and client.get_memory(src1.id) is not None
            and client.get_memory(src2.id) is not None,
            "consolidation dry-run makes no deletions",
        )

        pinned_user = f"phase6-pinned-{uuid4().hex[:6]}"
        pinned1 = client.remember(
            "Bob likes green tea after dinner",
            user_id=pinned_user,
            type="preference",
            tags=["consolidation-test"],
        )
        pinned2 = client.remember(
            "Bob enjoys green tea after dinner",
            user_id=pinned_user,
            type="preference",
            tags=["consolidation-test"],
        )
        client.update_memory(pinned1.id, metadata={"pinned": True})
        pinned_preview = client.preview_consolidation(similarity_threshold=0.5, user_id=pinned_user)
        check(
            pinned_preview["clusters"] == []
            and any(item["reason"] == "protected_memory" for item in pinned_preview["skipped"]),
            "pinned/protected memories are excluded from consolidation",
        )

        applied = client.consolidate_all_memories(
            similarity_threshold=0.5, dry_run=False, user_id=consol_user
        )
        check(applied == 1, "consolidation applies eligible cluster")
        check(
            client.get_memory(src1.id) is None and client.get_memory(src2.id) is None,
            "original memories are deleted after merged record is stored",
        )
        merged_memories = client.get_memories(consol_user, limit=20)
        check(
            len(merged_memories) == 1
            and merged_memories[0].metadata.get("consolidated_from") == [src1.id, src2.id]
            and merged_memories[0].metadata.get("consolidation_strategy") == "heuristic"
            and merged_memories[0].metadata.get("evidence_texts")
            == [
                "Alice likes oat milk latte in the morning",
                "Alice prefers oat milk latte every morning",
            ],
            "merged memory persists full provenance metadata",
        )
        check(
            merged_memories[0].importance == 6.0
            and "consolidation-test" in merged_memories[0].tags
            and "morning" in merged_memories[0].tags,
            "merged memory preserves metadata fields",
        )
        check(
            client.feedback_manager.get_memory_feedback_score(src1.id, user_id=consol_user) == 0.5,
            "forgotten source feedback is purged during consolidation",
        )
        check(
            client.consolidate_all_memories(
                similarity_threshold=0.5, dry_run=False, user_id=pinned_user
            )
            == 0
            and client.get_memory(pinned1.id) is not None
            and client.get_memory(pinned2.id) is not None,
            "protected cluster remains untouched on apply",
        )
        consolidated_recall = client.recall("oat milk latte morning", consol_user, k=5)
        check(
            any(result.memory.id == merged_memories[0].id for result in consolidated_recall),
            "consolidated memory remains retrievable",
        )
    finally:
        removed = _cleanup_qdrant(before)
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    print("Phase 6 local end-to-end checks passed:")
    for item in checks:
        print(f"  [ok] {item}")
    print(f"Cleaned Qdrant collections created by this run: {removed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
