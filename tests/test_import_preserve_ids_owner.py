"""A preserved id that belongs to another user must never be overwritten."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from hippocampai.portability.formats import ExportFormat, ImportOptions
from hippocampai.portability.importer import MemoryImporter

pytestmark = pytest.mark.unit

MEMORY_ID = "22222222-2222-4222-8222-222222222222"


class _Client:
    def __init__(self, records: dict[str, SimpleNamespace]) -> None:
        self.records = records
        self.updates: list[dict[str, Any]] = []
        self.remembers: list[dict[str, Any]] = []

    def get_memory(self, memory_id: str) -> Optional[SimpleNamespace]:
        return self.records.get(memory_id)

    def recall(self, *args: Any, **kwargs: Any) -> list[Any]:
        return []

    def update_memory(self, memory_id: str, **kwargs: Any) -> SimpleNamespace:
        self.updates.append({"memory_id": memory_id, **kwargs})
        record = self.records[memory_id]
        for key, value in kwargs.items():
            if hasattr(record, key):
                setattr(record, key, value)
        return record

    def remember(self, text: str, user_id: str, **kwargs: Any) -> SimpleNamespace:
        self.remembers.append({"text": text, "user_id": user_id, **kwargs})
        record = SimpleNamespace(id=kwargs.get("memory_id") or "new-id", text=text, user_id=user_id)
        self.records[record.id] = record
        return record


def _export(tmp_path, user_id: str = "bob") -> str:
    path = tmp_path / "export.json"
    path.write_text(
        json.dumps(
            {
                "schema": "hippocampai-memory-export",
                "memories": [
                    {
                        "id": MEMORY_ID,
                        "text": "bob's note, edited in the backup",
                        "user_id": user_id,
                        "type": "fact",
                        "importance": 6.0,
                        "confidence": 0.9,
                        "tags": ["backup"],
                        "created_at": "2025-01-02T03:04:05+00:00",
                        "updated_at": "2025-01-02T03:04:05+00:00",
                        "metadata": {"source": "backup"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return str(path)


def _bobs_memory() -> SimpleNamespace:
    return SimpleNamespace(
        id=MEMORY_ID,
        text="bob's note",
        user_id="bob",
        importance=5.0,
        tags=["original"],
        metadata={"source": "live"},
        confidence=0.9,
    )


@pytest.mark.parametrize("strategy", ["replace", "merge", "skip"])
def test_remapped_import_never_touches_another_users_memory(tmp_path, strategy):
    client = _Client({MEMORY_ID: _bobs_memory()})

    stats = MemoryImporter(client).import_json(  # type: ignore[arg-type]
        _export(tmp_path),
        options=ImportOptions(
            format=ExportFormat.JSON,
            preserve_ids=True,
            merge_strategy=strategy,
            remap_user_id="alice",
            skip_duplicates=False,
        ),
    )

    assert client.updates == []
    assert client.remembers == []
    assert client.records[MEMORY_ID].text == "bob's note"
    assert client.records[MEMORY_ID].user_id == "bob"
    assert stats.failed_memories == 1
    assert stats.replaced_memories == stats.merged_memories == stats.skipped_memories == 0
    assert "another user" in stats.errors[0]


def test_same_owner_replace_still_updates(tmp_path):
    client = _Client({MEMORY_ID: _bobs_memory()})

    stats = MemoryImporter(client).import_json(  # type: ignore[arg-type]
        _export(tmp_path),
        options=ImportOptions(
            format=ExportFormat.JSON,
            preserve_ids=True,
            merge_strategy="replace",
            skip_duplicates=False,
        ),
    )

    assert stats.replaced_memories == 1
    assert stats.failed_memories == 0
    assert client.records[MEMORY_ID].text == "bob's note, edited in the backup"


def test_remapped_import_without_preserve_ids_makes_a_copy(tmp_path):
    client = _Client({MEMORY_ID: _bobs_memory()})

    stats = MemoryImporter(client).import_json(  # type: ignore[arg-type]
        _export(tmp_path),
        options=ImportOptions(
            format=ExportFormat.JSON,
            preserve_ids=False,
            merge_strategy="replace",
            remap_user_id="alice",
            skip_duplicates=False,
        ),
    )

    assert stats.imported_memories == 1
    assert client.remembers[0]["user_id"] == "alice"
    assert client.records[MEMORY_ID].text == "bob's note"
