"""Regression tests for semantic categorization and query routing."""

import pytest

from hippocampai.models.memory import Memory, MemoryType
from hippocampai.pipeline.semantic_clustering import SemanticCategorizer
from hippocampai.retrieval.router import QueryRouter


@pytest.mark.parametrize(
    "text,expected_type,expected_route",
    [
        (
            "My preferred editor is VS Code.",
            MemoryType.PREFERENCE,
            "prefs",
        ),
        (
            "I prefer VS Code.",
            MemoryType.PREFERENCE,
            "prefs",
        ),
        (
            "My colleague prefers VS Code.",
            MemoryType.PREFERENCE,
            "prefs",
        ),
        (
            "My preference is dark mode.",
            MemoryType.PREFERENCE,
            "prefs",
        ),
        (
            "My work location is Raleigh.",
            MemoryType.FACT,
            "facts",
        ),
    ],
)
def test_category_matches_query_route(
    text: str,
    expected_type: MemoryType,
    expected_route: str,
) -> None:
    memory = Memory(
        text=text,
        user_id="test-routing",
        type=MemoryType.FACT,
    )

    categorizer = SemanticCategorizer(llm=None)
    enriched = categorizer.enrich_memory_with_categories(memory)

    assert enriched.type == expected_type

    expected_collection = (
        "facts_collection" if expected_type == MemoryType.FACT else "prefs_collection"
    )

    assert enriched.collection_name("facts_collection", "prefs_collection") == expected_collection

    assert QueryRouter().route(text) == expected_route
