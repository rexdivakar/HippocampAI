"""End-to-end export/import roundtrip tests on real MemoryClient + in-memory Qdrant."""

from __future__ import annotations

import json
import re
import zlib
from datetime import datetime, timezone

import numpy as np
import pytest
from qdrant_client import QdrantClient

from hippocampai.client import MemoryClient
from hippocampai.config import Config
from hippocampai.portability import (
    ExportFormat,
    ExportOptions,
    ImportOptions,
    MemoryExporter,
    MemoryImporter,
)

pytestmark = pytest.mark.unit

DIMENSION = 384


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class _WordEmbedder:
    dimension = DIMENSION

    def encode_single(self, text: str) -> np.ndarray:
        vector = np.zeros(DIMENSION, dtype=np.float32)
        for word in _words(text):
            vector[zlib.crc32(word.encode()) % DIMENSION] += 1
        return vector / (np.linalg.norm(vector) or 1)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([self.encode_single(text) for text in texts])


class _WordReranker:
    def __init__(self, *args, **kwargs):
        pass

    def rerank(self, query, candidates, top_k):
        scored = [
            (doc_id, text, score, float(len(set(_words(query)) & set(_words(text)))))
            for doc_id, text, score in candidates
        ]
        return sorted(scored, key=lambda item: item[3], reverse=True)[:top_k]


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "hippocampai.vector.qdrant_store.QdrantClient", lambda **kwargs: QdrantClient(":memory:")
    )
    monkeypatch.setattr("hippocampai.client.get_embedder", lambda **kwargs: _WordEmbedder())
    monkeypatch.setattr("hippocampai.client.Reranker", _WordReranker)
    config = Config()
    config.llm_provider = "none"
    config.embed_dimension = DIMENSION
    config.graph_persistence_path = str(tmp_path / "graph.json")
    config.sqlite_path = str(tmp_path / "metadata.db")
    config.enable_mutation_coordination = False
    return MemoryClient(config=config)


def _record(memory_id: str, text: str, **overrides):
    data = {
        "id": memory_id,
        "text": text,
        "user_id": "alice",
        "type": "fact",
        "importance": 6.5,
        "confidence": 0.65,
        "tags": ["portable", "e2e"],
        "created_at": datetime(2025, 3, 4, 5, 6, 7, tzinfo=timezone.utc).isoformat(),
        "updated_at": datetime(2025, 3, 5, 6, 7, 8, tzinfo=timezone.utc).isoformat(),
        "metadata": {"source": "export-e2e"},
    }
    data.update(overrides)
    return data


def test_export_import_replace_roundtrip_preserves_fields(client, tmp_path):
    memory = client.remember(
        "Alice keeps a portable notebook",
        user_id="alice",
        type="fact",
        importance=4.0,
        tags=["original"],
    )
    client.update_memory(
        memory.id,
        metadata={"origin": "remember"},
        confidence=0.8,
        raise_on_error=True,
    )
    original_tags = list(client.get_memory(memory.id).tags)
    export_path = tmp_path / "export.json"
    export_stats = MemoryExporter(client).export_json(
        str(export_path),
        user_id="alice",
        options=ExportOptions(format=ExportFormat.JSON, compress=False),
    )
    assert export_stats.exported_memories == 1

    client.update_memory(
        memory_id=memory.id,
        text="Mutated locally after export",
        importance=1.0,
        tags=["changed"],
        metadata={"stale": True},
        confidence=0.2,
        raise_on_error=True,
    )

    stats = MemoryImporter(client).import_json(
        str(export_path),
        options=ImportOptions(
            format=ExportFormat.JSON,
            merge_strategy="replace",
            preserve_ids=True,
            skip_duplicates=False,
            batch_size=1,
            rollback_on_error=True,
        ),
    )
    assert stats.failed_memories == 0
    assert stats.replaced_memories == 1
    restored = client.get_memory(memory.id)
    assert restored is not None
    assert restored.id == memory.id
    assert restored.text == "Alice keeps a portable notebook"
    assert restored.importance == 4.0
    assert restored.tags == original_tags
    assert restored.metadata.get("origin") == "remember"
    assert "stale" not in restored.metadata
    assert restored.confidence == 0.8


def test_rollback_restores_pre_import_state_in_real_client(client, tmp_path):
    memory = client.remember(
        "Alice stores an original fact",
        user_id="alice",
        type="fact",
        importance=5.0,
        tags=["before"],
    )
    # Snapshot is mutated to represent the state immediately before import.
    client.update_memory(
        memory_id=memory.id,
        text="Mutated before import",
        importance=7.0,
        tags=["mutated"],
        metadata={"version": "mutated"},
        confidence=0.55,
        raise_on_error=True,
    )
    path = tmp_path / "rollback.json"
    path.write_text(
        json.dumps(
            {
                "schema": "hippocampai-memory-export",
                "memories": [
                    _record(memory.id, "Import replacement"),
                    _record("bad-record", "This one fails", type="not-a-memory-type"),
                ],
            }
        ),
        encoding="utf-8",
    )

    stats = MemoryImporter(client).import_json(
        str(path),
        options=ImportOptions(
            format=ExportFormat.JSON,
            merge_strategy="replace",
            preserve_ids=True,
            skip_duplicates=False,
            batch_size=1,
            rollback_on_error=True,
        ),
    )
    assert stats.failed_memories == 1
    assert stats.replaced_memories == 0
    assert stats.imported_memories == 0
    assert any("Rolled back 1 records" in error for error in stats.errors)

    restored = client.get_memory(memory.id)
    assert restored is not None
    assert restored.text == "Mutated before import"
    assert restored.importance == 7.0
    assert restored.tags == ["mutated"]
    assert restored.metadata == {"version": "mutated"}
    assert restored.confidence == 0.55
    assert client.get_memory("bad-record") is None


def test_import_new_record_preserves_id_metadata_and_timestamps(client, tmp_path):
    new_id = "22222222-2222-4222-8222-222222222222"
    path = tmp_path / "new.json"
    path.write_text(
        json.dumps(
            {"schema": "hippocampai-memory-export", "memories": [_record(new_id, "Fresh imported")]}
        ),
        encoding="utf-8",
    )
    stats = MemoryImporter(client).import_json(
        str(path),
        options=ImportOptions(
            format=ExportFormat.JSON,
            preserve_ids=True,
            preserve_timestamps=True,
            skip_duplicates=False,
        ),
    )
    assert stats.imported_memories == 1
    stored = client.get_memory(new_id)
    assert stored is not None
    assert stored.id == new_id
    assert stored.text == "Fresh imported"
    assert stored.metadata == {"source": "export-e2e"}
    assert stored.confidence == 0.65
    assert stored.created_at.isoformat() == "2025-03-04T05:06:07+00:00"
    assert {"portable", "e2e"}.issubset(set(stored.tags))


def test_remapped_import_with_preserved_ids_leaves_other_users_memory_alone(client, tmp_path):
    bobs = client.remember("Bob's private plan", user_id="bob", type="fact", importance=5.0)
    export_path = tmp_path / "bob.json"
    MemoryExporter(client).export_json(
        str(export_path),
        user_id="bob",
        options=ExportOptions(format=ExportFormat.JSON, compress=False),
    )
    data = json.loads(export_path.read_text(encoding="utf-8"))
    data["memories"][0]["text"] = "Rewritten by Alice's import"
    export_path.write_text(json.dumps(data), encoding="utf-8")

    stats = MemoryImporter(client).import_json(
        str(export_path),
        options=ImportOptions(
            format=ExportFormat.JSON,
            merge_strategy="replace",
            preserve_ids=True,
            remap_user_id="alice",
            skip_duplicates=False,
        ),
    )

    assert stats.replaced_memories == 0
    assert stats.failed_memories == 1
    still_bobs = client.get_memory(bobs.id)
    assert still_bobs is not None
    assert still_bobs.user_id == "bob"
    assert still_bobs.text == "Bob's private plan"
