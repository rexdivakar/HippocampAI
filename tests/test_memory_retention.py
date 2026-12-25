"""Regression tests for lossless automatic ingestion deduplication."""

from unittest.mock import MagicMock

import pytest

from hippocampai.models.memory import Memory, MemoryType
from hippocampai.pipeline.dedup import MemoryDeduplicator, same_memory_identity


def memory(text="Alice works in Raleigh.", **kwargs):
    fields = {"user_id": "owner", "type": MemoryType.FACT}
    fields.update(kwargs)
    return Memory(text=text, **fields)


def test_exact_duplicate_returns_existing_id():
    original = memory()
    incoming = memory()
    qdrant = MagicMock()
    qdrant.collection_facts = "facts"
    qdrant.collection_prefs = "prefs"
    qdrant.search.return_value = [
        {"id": original.id, "score": 1.0, "payload": original.model_dump(mode="json")}
    ]
    embedder = MagicMock()
    dedup = MemoryDeduplicator(qdrant, embedder, MagicMock(), similarity_threshold=0.88)
    assert dedup.check_duplicate(incoming, "owner") == ("skip", [original.id])


@pytest.mark.parametrize(
    "changes",
    [
        {"text": "Bob works in Raleigh."},
        {"text": "Alice works in Tokyo."},
        {"text": "Alice does not work in Raleigh."},
        {"text": "alice works in Raleigh."},
        {"text": "Alice  works in Raleigh."},
        {"user_id": "other-owner"},
        {"type": MemoryType.PREFERENCE},
        {"session_id": "different-session"},
        {"agent_id": "different-agent"},
        {"run_id": "different-run"},
        {"visibility": "public"},
        {"tags": ["different-tag"]},
        {"metadata": {"source": "different-source"}},
        {"importance": 8.0},
    ],
)
def test_high_similarity_is_not_identity(changes):
    original = memory()
    incoming = memory(**changes)
    qdrant = MagicMock()
    qdrant.collection_facts = "facts"
    qdrant.collection_prefs = "prefs"
    qdrant.search.return_value = [
        {"id": original.id, "score": 0.999, "payload": original.model_dump(mode="json")}
    ]
    dedup = MemoryDeduplicator(qdrant, MagicMock(), MagicMock(), similarity_threshold=0.88)
    assert dedup.check_duplicate(incoming, incoming.user_id) == ("store", [])


@pytest.mark.parametrize("flag", ["is_archived", "is_deleted"])
def test_inactive_candidate_does_not_suppress_write(flag):
    original = memory()
    payload = original.model_dump(mode="json")
    payload[flag] = True
    assert not same_memory_identity(memory(), payload)


def test_new_expiry_does_not_get_silently_discarded():
    from datetime import datetime, timedelta, timezone

    existing = memory()
    incoming = memory(expires_at=datetime.now(timezone.utc) + timedelta(days=7))
    assert not same_memory_identity(incoming, existing.model_dump(mode="json"))


def test_mismatched_owner_is_rejected_before_search():
    qdrant = MagicMock()
    dedup = MemoryDeduplicator(qdrant, MagicMock(), MagicMock(), similarity_threshold=0.88)
    with pytest.raises(ValueError, match="owner"):
        dedup.check_duplicate(memory(), "different-owner")
    qdrant.search.assert_not_called()
