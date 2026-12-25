"""Offline tests for context assembly ranking and budget behavior."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from hippocampai.context.assembler import ContextAssembler
from hippocampai.context.models import ContextConstraints, DropReason
from hippocampai.models.memory import Memory, MemoryType, RetrievalResult

pytestmark = pytest.mark.unit


class _FakeClient:
    def __init__(self, results, llm=None, summarizer=None):
        self._results = results
        self.llm = llm
        if summarizer is not None:
            self.summarizer = summarizer

    def recall(self, **kwargs):
        return self._results


def _memory(memory_id: str, text: str, **kwargs) -> Memory:
    return Memory(
        id=memory_id,
        text=text,
        user_id="alice",
        type=MemoryType.FACT,
        created_at=datetime.now(timezone.utc),
        **kwargs,
    )


def _result(memory_id: str, text: str, score: float, **kwargs) -> RetrievalResult:
    return RetrievalResult(memory=_memory(memory_id, text, **kwargs), score=score)


def test_entity_focus_prioritizes_without_dropping_other_memories():
    results = [
        _result("tea", "I prefer tea in the afternoon", 0.60),
        _result("coffee", "I love coffee every morning", 0.50),
    ]
    constraints = ContextConstraints(
        entity_focus=["coffee"],
        recency_bias=0.0,
        min_relevance=0.0,
        deduplicate=False,
    )

    pack = ContextAssembler(_FakeClient(results)).assemble_context(
        query="preferences", user_id="alice", constraints=constraints
    )
    assert [item.memory_id for item in pack.selected_items] == ["coffee", "tea"]

    baseline = ContextAssembler(_FakeClient(results)).assemble_context(
        query="preferences",
        user_id="alice",
        constraints=constraints.model_copy(update={"entity_focus": None}),
    )
    assert [item.memory_id for item in baseline.selected_items] == ["tea", "coffee"]


def test_entity_focus_matches_metadata_and_respects_word_boundaries():
    results = [
        _result("tea", "I drink tea", 0.50, tags=["beverage"]),
        _result("team", "I manage a team", 0.60),
    ]
    constraints = ContextConstraints(
        entity_focus=["Tea"],
        recency_bias=0.0,
        min_relevance=0.0,
        deduplicate=False,
    )
    pack = ContextAssembler(_FakeClient(results)).assemble_context(
        query="drinks", user_id="alice", constraints=constraints
    )
    assert [item.memory_id for item in pack.selected_items] == ["tea", "team"]

    entity_results = [
        _result("other", "Something else", 0.60),
        _result(
            "entity",
            "Unrelated sentence",
            0.50,
            entities={"organization": ["Acme Corp"]},
        ),
    ]
    entity_pack = ContextAssembler(_FakeClient(entity_results)).assemble_context(
        query="work",
        user_id="alice",
        constraints=ContextConstraints(
            entity_focus=["Acme Corp"],
            recency_bias=0.0,
            min_relevance=0.0,
            deduplicate=False,
        ),
    )
    assert [item.memory_id for item in entity_pack.selected_items] == ["entity", "other"]


def test_max_items_is_enforced_before_summarization():
    llm = SimpleNamespace(generate=MagicMock(return_value="summary"))
    results = [
        _result("first", "a" * 20, 0.9),
        _result("second", "b" * 500, 0.8),
    ]
    client = _FakeClient(results, llm=llm, summarizer=object())
    constraints = ContextConstraints(
        token_budget=100,
        max_items=1,
        allow_summaries=True,
        recency_bias=0.0,
        min_relevance=0.0,
        deduplicate=False,
    )
    pack = ContextAssembler(client).assemble_context(
        query="anything", user_id="alice", constraints=constraints
    )

    assert [item.memory_id for item in pack.selected_items] == ["first"]
    assert llm.generate.call_count == 0
    dropped = next(item for item in pack.dropped_items if item.memory_id == "second")
    assert dropped.reason == DropReason.MAX_ITEMS
    assert "Max items reached" in dropped.details


def test_summarized_item_preserves_relevance_score():
    llm = SimpleNamespace(generate=MagicMock(return_value="summary"))
    results = [
        _result("first", "a" * 100, 0.9),
        _result("second", "b" * 500, 0.8),
    ]
    client = _FakeClient(results, llm=llm, summarizer=object())
    constraints = ContextConstraints(
        token_budget=120,
        max_items=2,
        allow_summaries=True,
        recency_bias=0.0,
        min_relevance=0.0,
        deduplicate=False,
    )
    pack = ContextAssembler(client).assemble_context(
        query="anything", user_id="alice", constraints=constraints
    )

    assert len(pack.selected_items) == 2
    summarized = next(item for item in pack.selected_items if item.memory_id == "second")
    assert summarized.metadata.get("summarized") is True
    assert summarized.relevance_score == pytest.approx(0.8)
    assert summarized.token_count <= 200
