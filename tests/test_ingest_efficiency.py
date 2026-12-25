"""Regression coverage for isolated model configuration and ingestion."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from hippocampai.embed import embedder as embedding_module
from hippocampai.models.memory import Memory, MemoryType
from hippocampai.pipeline.conflict_resolution import ConflictResolutionStrategy
from hippocampai.pipeline.dedup import MemoryDeduplicator
from hippocampai.services.memory_service import MemoryManagementService

pytestmark = pytest.mark.unit


def test_embedding_instances_are_keyed_by_configuration(monkeypatch):
    model_loader = MagicMock()
    monkeypatch.setattr(embedding_module, "SentenceTransformer", model_loader)
    first = embedding_module.get_embedder("test-model-a", dimension=384)
    same = embedding_module.get_embedder("test-model-a", dimension=384)
    different = embedding_module.get_embedder("test-model-b", dimension=768)
    quantized = embedding_module.get_embedder("test-model-a", dimension=384, quantized=True)
    assert first is same
    assert first is not different
    assert first is not quantized
    assert different.dimension == 768
    assert model_loader.call_count == 3


def test_precomputed_dedup_vector_does_not_reencode():
    qdrant = MagicMock(collection_facts="facts", collection_prefs="prefs")
    qdrant.search.return_value = []
    embedder = MagicMock()
    dedup = MemoryDeduplicator(qdrant, embedder, MagicMock())
    memory = Memory(text="Test", user_id="alice", type=MemoryType.FACT)
    vector = np.array([1.0, 2.0])
    assert dedup.check_duplicate(memory, "alice", vector) == ("store", [])
    embedder.encode_single.assert_not_called()
    assert qdrant.search.call_args.kwargs["vector"] is vector


def _service():
    service = MemoryManagementService.__new__(MemoryManagementService)
    service.embedder = MagicMock()
    service.embedder.encode_single.side_effect = lambda text: np.array([float(len(text))])
    service._handle_duplicate_check = AsyncMock(return_value=(None, True))
    service._store_and_cache_memory = AsyncMock()
    service.enable_conflict_resolution = True
    service.conflict_resolution_strategy = ConflictResolutionStrategy.TEMPORAL
    service.llm = None
    service.conflict_resolver = MagicMock()
    return service


@pytest.mark.asyncio
async def test_async_ingest_reuses_embedding():
    service = _service()
    memory = Memory(text="First", user_id="alice", type=MemoryType.FACT)
    lock = MagicMock()
    result = await service._store_unless_duplicate(memory, None, True, False, False, lock)
    assert result is memory
    service.embedder.encode_single.assert_called_once_with(memory.text)
    vector = service._handle_duplicate_check.await_args.args[-1]
    assert service._store_and_cache_memory.await_args.args[-1] is vector
    lock.ensure_held.assert_called_once()


@pytest.mark.asyncio
async def test_async_ingest_reencodes_changed_text_after_explicit_merge():
    service = _service()
    memory = Memory(text="First", user_id="alice", type=MemoryType.FACT)
    other = Memory(text="Second", user_id="alice", type=MemoryType.FACT)
    merged = memory.model_copy(update={"text": "First and second"})
    service.get_memories = AsyncMock(return_value=[other])
    service.conflict_resolver.detect_conflicts.return_value = [
        SimpleNamespace(memory_1=other)
    ]
    service._apply_conflict_resolutions = AsyncMock(return_value=merged)
    strategy = ConflictResolutionStrategy.AUTO_MERGE
    result = await service._store_unless_duplicate(
        memory, None, True, True, True, MagicMock(), strategy
    )
    assert result is merged
    assert service.embedder.encode_single.call_count == 2
    stored, vector = service._store_and_cache_memory.await_args.args
    assert stored.text == merged.text
    assert vector.tolist() == [float(len(merged.text))]
    assert service._apply_conflict_resolutions.await_args.args[-1] is strategy
    assert service.conflict_resolution_strategy is ConflictResolutionStrategy.TEMPORAL


@pytest.mark.asyncio
async def test_api_conflict_policy_is_request_local_and_opt_in():
    from hippocampai.api.async_app import MemoryCreate, create_memory

    service = MagicMock()
    service.conflict_resolution_strategy = ConflictResolutionStrategy.TEMPORAL
    service.create_memory = AsyncMock(
        return_value=Memory(text="Test", user_id="alice", type=MemoryType.FACT)
    )
    await create_memory(MemoryCreate(text="Test", user_id="alice"), service=service)
    assert service.create_memory.await_args.kwargs["auto_resolve_conflicts"] is False
    await create_memory(
        MemoryCreate(
            text="Test", user_id="alice", metadata={"strategy": "keep_both", "auto_resolve": True}
        ),
        service=service,
    )
    assert service.create_memory.await_args.kwargs["resolution_strategy"] is (
        ConflictResolutionStrategy.KEEP_BOTH
    )
    assert service.create_memory.await_args.kwargs["auto_resolve_conflicts"] is True
    assert service.conflict_resolution_strategy is ConflictResolutionStrategy.TEMPORAL
