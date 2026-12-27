"""Phase 33: canonical hierarchy indexing metadata and span-level retrieval."""

from __future__ import annotations

import numpy as np
import pytest

from hippocampai.hierarchy import (
    HIERARCHY_SCHEMA_VERSION,
    attach_hierarchy_metadata,
    backfill_hierarchy_payloads,
    build_hierarchy_metadata,
    hierarchy_is_current,
    select_hierarchy_excerpt,
)
from hippocampai.models.memory import Memory, MemoryType
from hippocampai.models.search import SearchMode
from hippocampai.retrieval.retriever import HybridRetriever

pytestmark = pytest.mark.unit


def test_build_hierarchy_metadata_links_turns_session_and_exact_offsets():
    text = (
        "[2023-05-01] alice: I moved from Sweden four years ago.\n"
        "bob: That sounds like a big change.\n"
        "alice: I visit my family there every summer."
    )
    hierarchy = build_hierarchy_metadata(
        "mem-1", text, "alice", "session_3"
    )
    assert hierarchy["schema_version"] == HIERARCHY_SCHEMA_VERSION
    assert hierarchy["memory_id"] == "mem-1"
    assert hierarchy["root_node"]["node_id"] == "memory:mem-1"
    assert hierarchy["root_node"]["parent_id"] == "session:alice:session_3"
    assert hierarchy["session_node_id"] == "session:alice:session_3"
    nodes = hierarchy["nodes"]
    assert len(nodes) == 3
    assert hierarchy["node_types_present"] == ["turn"]
    assert len(hierarchy["turn_node_ids"]) == 3
    for node in nodes:
        segment = text[node["char_start"] : node["char_end"]]
        assert node["memory_id"] == "mem-1"
        assert node["parent_id"] == "memory:mem-1"
        assert node["offset_unit"] == "character"
        assert node["text_sha256"]
        assert segment
    assert nodes[0]["char_start"] == 0
    assert nodes[-1]["char_end"] == len(text)
    assert hierarchy["coverage"]["full_text_covered"] is True
    assert "raw_text" in hierarchy["layers"]["raw_source_evidence"] or hierarchy["layers"][
        "raw_source_evidence"
    ].startswith("payload.text")


def test_hierarchy_long_line_splits_with_overlapping_offsets_and_valid_hashes():
    text = " ".join(
        [
            "The first sentence describes an ordinary morning in the garden.",
            "The second sentence mentions a lighthouse launch code named North Star.",
            "The third sentence explains the family camping trip in the mountains.",
        ]
    )
    hierarchy = build_hierarchy_metadata("long-1", text, "alice", max_span_chars=80)
    nodes = hierarchy["nodes"]
    assert len(nodes) >= 2
    previous_start = -1
    for node in nodes:
        assert 0 <= node["char_start"] < node["char_end"] <= len(text)
        assert node["char_start"] >= previous_start
        previous_start = node["char_start"]
    assert nodes[0]["char_start"] == 0
    assert nodes[-1]["char_end"] == len(text)
    assert hierarchy["coverage"]["full_text_covered"] is True


def test_attach_hierarchy_rebuilds_on_text_update_and_preserves_user_metadata():
    memory = Memory(
        text="alice: first version",
        user_id="alice",
        type=MemoryType.FACT,
        metadata={"source": "import"},
    )
    assert attach_hierarchy_metadata(memory) is True
    assert memory.metadata == {"source": "import"}  # hierarchy is a separate field
    assert memory.hierarchy is not None
    assert hierarchy_is_current(memory.hierarchy, memory.id, memory.text)
    assert attach_hierarchy_metadata(memory) is False  # idempotent

    old_hierarchy = memory.hierarchy
    memory.text = "alice: second version with more evidence"
    memory.calculate_size_metrics()
    assert not hierarchy_is_current(old_hierarchy, memory.id, memory.text)
    assert attach_hierarchy_metadata(memory) is True
    assert memory.hierarchy is not None
    assert memory.hierarchy is not old_hierarchy
    assert memory.hierarchy["root_node"]["char_end"] == len(memory.text)
    assert memory.hierarchy["nodes"][-1]["char_end"] == len(memory.text)


def test_backfill_hierarchy_payloads_is_idempotent_and_preserves_metadata():
    current = build_hierarchy_metadata("m2", "bob: ready", "alice", tags=["x"])
    payloads = {
        "m1": {
            "id": "m1",
            "user_id": "alice",
            "text": "alice: first line\nbob: second line",
            "session_id": "s1",
            "tags": ["a"],
            "metadata": {"source": "legacy", "keep": True},
        },
        "m2": {
            "id": "m2",
            "user_id": "alice",
            "text": "bob: ready",
            "session_id": None,
            "tags": ["x"],
            "metadata": {},
            "hierarchy": current,
        },
    }

    class FakeQdrant:
        def __init__(self) -> None:
            self.updates = []

        def scroll_all(self, collection_name, filters=None, page_size=1000, max_points=None):
            return [
                {"id": key, "payload": dict(value)}
                for key, value in payloads.items()
            ]

        def update(self, collection_name, point_id, payload):
            self.updates.append((collection_name, point_id, payload))
            return True

    qdrant = FakeQdrant()
    dry = backfill_hierarchy_payloads(qdrant, ["facts"], dry_run=True)
    assert dry == {"scanned": 2, "updated": 1, "current": 1, "skipped": 0, "failed": 0}
    assert qdrant.updates == []

    result = backfill_hierarchy_payloads(qdrant, ["facts"])
    assert result["updated"] == 1
    assert result["current"] == 1
    assert len(qdrant.updates) == 1
    _collection, point_id, updated = qdrant.updates[0]
    assert point_id == "m1"
    assert updated["metadata"] == {"source": "legacy", "keep": True}
    assert hierarchy_is_current(updated["hierarchy"], "m1", updated["text"])
    assert updated["hierarchy"]["session_node_id"] == "session:alice:s1"


def test_select_hierarchy_excerpt_prefers_relevant_span_and_expands_parent_context():
    lines = [
        "alice: We talked about the weather and gardening all afternoon.",
        "bob: The tomatoes in the backyard are growing quickly this year.",
        "alice: I also fixed the old wooden fence beside the kitchen.",
        "alice: The lighthouse launch code is North-Star-42 for the harbor.",
        "bob: Let us meet at the library tomorrow morning to review notes.",
    ]
    text = "\n".join(lines)
    hierarchy = build_hierarchy_metadata("mem-9", text, "alice", "s9")
    payload = {"id": "mem-9", "text": text, "hierarchy": hierarchy}
    selection = select_hierarchy_excerpt(payload, "What is the lighthouse launch code?", 220)
    assert selection is not None
    excerpt, provenance = selection
    assert "lighthouse" in excerpt and "North-Star-42" in excerpt
    assert len(excerpt) <= 220
    assert provenance["selected_span_ids"]
    assert hierarchy["nodes"][3]["node_id"] in provenance["selected_span_ids"]
    assert provenance["root_node_id"] == "memory:mem-9"
    assert provenance["expanded_to_parent_context"] in (True, False)
    assert excerpt == text[provenance["char_start"] : provenance["char_end"]]


class _Qdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self, payload: dict) -> None:
        self.point = {"id": payload["id"], "score": 0.95, "payload": payload}

    def search(self, collection_name, vector, limit=100, filters=None):
        return [self.point] if collection_name == self.collection_facts else []

    def get_many(self, collection_name, ids):
        return [self.point] if collection_name == self.collection_facts else []

    def scroll_all(self, collection_name, filters=None, page_size=1000):
        return []


class _Embedder:
    def encode_single(self, text):
        return np.array([0.1, 0.2], dtype=np.float32)


def test_retriever_uses_hierarchy_span_excerpt_and_returns_parent_memory_id():
    lines = [
        "alice: We talked about the weather and gardening all afternoon.",
        "bob: The tomatoes in the backyard are growing quickly this year.",
        "alice: I also fixed the old wooden fence beside the kitchen.",
        "alice: The lighthouse launch code is North-Star-42 for the harbor.",
        "bob: Let us meet at the library tomorrow morning to review notes.",
    ]
    text = "\n".join(lines)
    memory = Memory(
        id="mem-parent",
        text=text,
        user_id="alice",
        type=MemoryType.FACT,
        session_id="s9",
        created_at="2025-05-01T00:00:00+00:00",
        updated_at="2025-05-01T00:00:00+00:00",
    )
    attach_hierarchy_metadata(memory)
    payload = memory.model_dump(mode="json")
    retriever = HybridRetriever(
        qdrant_store=_Qdrant(payload),
        embedder=_Embedder(),
        reranker=None,  # type: ignore[arg-type]
        top_k_qdrant=10,
        top_k_final=10,
        excerpt_max_chars=220,
    )
    results = retriever.retrieve(
        "What is the lighthouse launch code?",
        "alice",
        k=1,
        search_mode=SearchMode.HYBRID,
        enable_reranking=False,
    )
    assert results
    result = results[0]
    assert result.memory.id == "mem-parent"
    assert len(result.memory.text) <= 220
    assert "North-Star-42" in result.memory.text
    assert result.breakdown["excerpted"] is True
    assert result.breakdown["original_text_chars"] == len(text)
    hierarchy_excerpt = result.breakdown["hierarchy_excerpt"]
    assert hierarchy_excerpt["root_node_id"] == "memory:mem-parent"
    assert result.memory.id != hierarchy_excerpt["selected_span_ids"][0]


def test_context_assembler_uses_span_excerpt_and_labels_budget_and_conflicts():
    from hippocampai.context.assembler import ContextAssembler
    from hippocampai.context.models import ContextConstraints
    from hippocampai.models.memory import RetrievalResult

    lines = [
        "alice: Ordinary morning discussion about weather and groceries.",
        "alice: The lighthouse launch code is North-Star-42 for the harbor.",
        "alice: Later we discussed the library schedule and family dinner.",
        *["alice: Filler conversation about distant topics." for _ in range(30)],
    ]
    memory = Memory(
        id="ctx-mem",
        text="\n".join(lines),
        user_id="alice",
        type=MemoryType.FACT,
        metadata={"has_conflict": True},
        created_at="2025-05-01T00:00:00+00:00",
        updated_at="2025-05-01T00:00:00+00:00",
    )
    attach_hierarchy_metadata(memory)

    class Client:
        llm = None

        def recall(self, **kwargs):
            return [RetrievalResult(memory=memory, score=0.9, breakdown={"final": 0.9})]

    constraints = ContextConstraints(
        token_budget=100,
        max_items=1,
        recency_bias=0.0,
        min_relevance=0.0,
        deduplicate=False,
        include_timestamps=True,
        include_provenance=True,
    )
    pack = ContextAssembler(Client()).assemble_context(  # type: ignore[arg-type]
        query="What is the lighthouse launch code?",
        user_id="alice",
        constraints=constraints,
    )
    assert pack.total_tokens <= 100
    assert pack.metadata["budget_enforced"] is True
    assert pack.metadata["excerpted_items"] == 1
    assert pack.metadata["conflict_flagged_memory_ids"] == ["ctx-mem"]
    assert len(pack.selected_items) == 1
    item = pack.selected_items[0]
    assert item.excerpted is True
    assert item.original_text_chars == len(memory.text)
    assert "North-Star-42" in item.text
    assert item.token_count <= 100
    assert "[2025-05-01" in pack.final_context_text
    assert "[conflict-flagged]" in pack.final_context_text
    assert "(memory:ctx-mem)" in pack.final_context_text
    assert "[excerpt" in pack.final_context_text
