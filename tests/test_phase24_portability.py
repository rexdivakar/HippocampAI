"""Portable import field preservation and rollback restoration tests."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from hippocampai.client import MemoryClient
from hippocampai.models.memory import Memory, MemoryType
from hippocampai.portability.formats import ExportFormat, ImportOptions
from hippocampai.portability.importer import MemoryImporter

pytestmark = pytest.mark.unit


class _RestoreClient:
    """Minimal client implementing the portable import/restore contract."""

    def __init__(self, records: Optional[dict[str, SimpleNamespace]] = None) -> None:
        self.records: dict[str, SimpleNamespace] = dict(records or {})
        self.remember_calls: list[dict[str, Any]] = []

    def get_memory(self, memory_id: str) -> Optional[SimpleNamespace]:
        return self.records.get(memory_id)

    def recall(self, *args: Any, **kwargs: Any) -> list[Any]:
        return []

    def remember(
        self,
        text: str,
        user_id: str,
        session_id: Optional[str] = None,
        type: str = "fact",
        importance: Optional[float] = None,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        confidence: Optional[float] = None,
        created_at: Optional[datetime] = None,
        updated_at: Optional[datetime] = None,
        memory_id: Optional[str] = None,
    ) -> SimpleNamespace:
        call = {
            "text": text,
            "user_id": user_id,
            "session_id": session_id,
            "type": type,
            "importance": importance,
            "tags": tags,
            "metadata": metadata,
            "confidence": confidence,
            "created_at": created_at,
            "updated_at": updated_at,
            "memory_id": memory_id,
        }
        self.remember_calls.append(call)
        if text == "boom":
            raise RuntimeError("injected failure")
        new_id = memory_id or f"created-{len(self.remember_calls)}"
        record = SimpleNamespace(
            id=new_id,
            text=text,
            user_id=user_id,
            session_id=session_id,
            type=type,
            importance=importance if importance is not None else 5.0,
            tags=list(tags or []),
            metadata=dict(metadata or {}),
            confidence=confidence if confidence is not None else 0.9,
            created_at=created_at or datetime.now(timezone.utc),
            updated_at=updated_at or datetime.now(timezone.utc),
        )
        self.records[new_id] = record
        return record

    def update_memory(
        self,
        memory_id: str,
        text: Optional[str] = None,
        importance: Optional[float] = None,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        confidence: Optional[float] = None,
        raise_on_error: bool = False,
        replace_metadata: bool = False,
    ) -> Optional[SimpleNamespace]:
        record = self.records.get(memory_id)
        if record is None:
            return None
        if text is not None:
            record.text = text
        if importance is not None:
            record.importance = importance
        if tags is not None:
            record.tags = list(tags)
        if metadata is not None:
            record.metadata = (
                dict(metadata) if replace_metadata else {**record.metadata, **metadata}
            )
        if confidence is not None:
            record.confidence = confidence
        return record

    def delete_memory(self, memory_id: str, user_id: Optional[str] = None) -> bool:
        return self.records.pop(memory_id, None) is not None


def _record(memory_id: str, text: str, **overrides: Any) -> dict[str, Any]:
    data = {
        "id": memory_id,
        "text": text,
        "user_id": "alice",
        "type": "fact",
        "importance": 7.5,
        "confidence": 0.42,
        "tags": ["portable"],
        "created_at": "2025-01-02T03:04:05+00:00",
        "updated_at": "2025-02-03T04:05:06+00:00",
        "metadata": {"source": "export"},
    }
    data.update(overrides)
    return data


def _write_export(path, records: list[dict[str, Any]]) -> None:
    path.write_text(
        json.dumps({"schema": "hippocampai-memory-export", "memories": records}),
        encoding="utf-8",
    )


def test_import_preserves_record_fields_and_ids(tmp_path):
    path = tmp_path / "export.json"
    _write_export(path, [_record("11111111-1111-4111-8111-111111111111", "restored")])
    client = _RestoreClient()
    stats = MemoryImporter(client).import_json(  # type: ignore[arg-type]
        str(path),
        options=ImportOptions(
            format=ExportFormat.JSON,
            preserve_ids=True,
            preserve_timestamps=True,
            skip_duplicates=False,
        ),
    )

    assert stats.imported_memories == 1
    assert stats.failed_memories == 0
    call = client.remember_calls[0]
    assert call["memory_id"] == "11111111-1111-4111-8111-111111111111"
    assert call["metadata"] == {"source": "export"}
    assert call["confidence"] == 0.42
    assert call["created_at"].isoformat() == "2025-01-02T03:04:05+00:00"
    assert call["updated_at"].isoformat() == "2025-02-03T04:05:06+00:00"
    stored = client.records["11111111-1111-4111-8111-111111111111"]
    assert stored.text == "restored"
    assert stored.tags == ["portable"]


def test_import_can_skip_timestamps_and_filter_unsupported_kwargs(tmp_path):
    path = tmp_path / "export.json"
    _write_export(path, [_record("m1", "plain")])

    class LegacyClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def get_memory(self, memory_id: str) -> None:
            return None

        def recall(self, *args: Any, **kwargs: Any) -> list[Any]:
            return []

        def remember(
            self,
            text: str,
            user_id: str,
            session_id: Optional[str] = None,
            type: str = "fact",
            importance: Optional[float] = None,
            tags: Optional[list[str]] = None,
        ) -> SimpleNamespace:
            self.calls.append(
                {
                    "text": text,
                    "user_id": user_id,
                    "session_id": session_id,
                    "type": type,
                    "importance": importance,
                    "tags": tags,
                }
            )
            return SimpleNamespace(id="legacy-1")

    client = LegacyClient()
    stats = MemoryImporter(client).import_json(  # type: ignore[arg-type]
        str(path),
        options=ImportOptions(
            format=ExportFormat.JSON,
            preserve_ids=True,
            preserve_timestamps=False,
            skip_duplicates=False,
        ),
    )
    assert stats.imported_memories == 1
    assert client.calls == [
        {
            "text": "plain",
            "user_id": "alice",
            "session_id": None,
            "type": "fact",
            "importance": 7.5,
            "tags": ["portable"],
        }
    ]


@pytest.mark.parametrize("strategy", ["replace", "merge"])
def test_rollback_restores_replaced_or_merged_snapshot(tmp_path, strategy):
    original = SimpleNamespace(
        id="m1",
        text="original text",
        user_id="alice",
        session_id="s1",
        type="fact",
        importance=3.0,
        tags=["old"],
        metadata={"k": "old", "only_old": True},
        confidence=0.8,
        created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        updated_at=datetime(2024, 1, 2, tzinfo=timezone.utc),
    )
    client = _RestoreClient({"m1": original})
    path = tmp_path / f"{strategy}.json"
    _write_export(
        path,
        [
            _record(
                "m1",
                "replacement text",
                importance=9.0,
                tags=["new"],
                confidence=0.2,
                metadata={"k": "new"},
            ),
            _record("m2", "boom"),
        ],
    )

    stats = MemoryImporter(client).import_json(  # type: ignore[arg-type]
        str(path),
        options=ImportOptions(
            format=ExportFormat.JSON,
            merge_strategy=strategy,
            preserve_ids=True,
            skip_duplicates=False,
            batch_size=1,
            rollback_on_error=True,
        ),
    )

    assert stats.imported_memories == 0
    assert stats.replaced_memories == 0
    assert stats.merged_memories == 0
    assert stats.failed_memories == 1
    restored = client.records["m1"]
    assert restored.text == "original text"
    assert restored.importance == 3.0
    assert restored.tags == ["old"]
    assert restored.metadata == {"k": "old", "only_old": True}
    assert restored.confidence == 0.8
    assert "m2" not in client.records
    assert any("Failed to import m2" in error for error in stats.errors)
    assert any("Rolled back 1 records" in error for error in stats.errors)


def test_update_memory_replace_metadata_flag_replaces_dict():
    memory = Memory(
        text="old",
        user_id="alice",
        type=MemoryType.FACT,
        metadata={"old": 1, "shared": "old"},
    )
    MemoryClient._apply_memory_updates(
        object(),  # type: ignore[arg-type]
        memory,
        None,
        None,
        None,
        {"new": 2},
        None,
        "trace",
        None,
        replace_metadata=True,
    )
    assert memory.metadata == {"new": 2}

    MemoryClient._apply_memory_updates(
        object(),  # type: ignore[arg-type]
        memory,
        None,
        None,
        None,
        {"merged": 3},
        None,
        "trace",
        None,
    )
    assert memory.metadata == {"new": 2, "merged": 3}
