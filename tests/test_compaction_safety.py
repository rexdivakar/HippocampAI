"""Compaction must not hide source records without persisted summaries."""

from unittest.mock import Mock

import pytest

from hippocampai.consolidation.compactor import ConversationCompactor

pytestmark = pytest.mark.unit


def _compactor():
    compactor = ConversationCompactor.__new__(ConversationCompactor)
    memories = [
        {"id": str(i), "text": f"Memory number {i}", "type": "fact"} for i in range(5)
    ]
    compactor._collect_memories = Mock(return_value=memories)
    compactor._cluster_memories = Mock(return_value=[memories[:2], memories[2:4], memories[4:]])
    compactor._summarize_cluster = Mock(
        side_effect=[
            {"text": "Summary", "metadata": {"original_ids": ["0", "1"]}},
            None,
        ]
    )
    compactor._store_summaries = Mock()
    compactor._archive_original_memories = Mock()
    return compactor, memories


def test_compaction_does_not_archive_unsummarized_records():
    compactor, memories = _compactor()
    result = compactor.compact_conversations("alice")
    assert result.status == "completed"
    compactor._archive_original_memories.assert_called_once_with(memories[:2])


def test_compaction_never_archives_after_summary_write_fails():
    compactor, _ = _compactor()
    compactor._store_summaries.side_effect = RuntimeError("Storage unavailable")
    result = compactor.compact_conversations("alice")
    assert result.status == "failed"
    compactor._archive_original_memories.assert_not_called()
