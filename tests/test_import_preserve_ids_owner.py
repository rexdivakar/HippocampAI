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


class _Store:
    """Raw point store: returns hidden points too, or fails on lookup."""

    def __init__(self, points: dict[str, dict[str, Any]], fail: bool = False) -> None:
        self.points = points
        self.fail = fail

    def get(
        self, collection_name: str, id: str, raise_on_error: bool = False
    ) -> Optional[dict[str, Any]]:
        if self.fail:
            raise ConnectionError("qdrant unavailable")
        if collection_name != "facts":
            return None
        payload = self.points.get(id)
        return {"id": id, "payload": payload} if payload is not None else None


class _StoreClient(_Client):
    def __init__(self, records: dict[str, SimpleNamespace], store: _Store) -> None:
        super().__init__(records)
        self.qdrant = store
        self.config = SimpleNamespace(collection_facts="facts", collection_prefs="prefs")


def _import_for_alice(tmp_path, client: _Client, strategy: str = "replace"):
    return MemoryImporter(client).import_json(  # type: ignore[arg-type]
        _export(tmp_path),
        options=ImportOptions(
            format=ExportFormat.JSON,
            preserve_ids=True,
            merge_strategy=strategy,
            remap_user_id="alice",
            skip_duplicates=False,
        ),
    )


def test_hidden_memory_of_another_user_is_not_reused(tmp_path) -> None:
    # Bob's memory is soft-deleted: get_memory hides it, but the point is still there.
    store = _Store({MEMORY_ID: {"user_id": "bob", "is_deleted": True, "text": "bob's note"}})
    client = _StoreClient({}, store)

    stats = _import_for_alice(tmp_path, client)

    assert client.remembers == []
    assert stats.failed_memories == 1


def test_failed_owner_lookup_stops_the_record(tmp_path) -> None:
    client = _StoreClient({}, _Store({}, fail=True))

    stats = _import_for_alice(tmp_path, client)

    assert client.remembers == []
    assert stats.failed_memories == 1


def test_existing_memory_with_no_owner_is_refused(tmp_path) -> None:
    legacy = SimpleNamespace(id=MEMORY_ID, text="legacy", user_id=None, metadata={}, tags=[])
    client = _Client({MEMORY_ID: legacy})

    stats = _import_for_alice(tmp_path, client)

    assert client.updates == []
    assert legacy.text == "legacy"
    assert stats.failed_memories == 1


def test_same_owner_restore_still_works_with_raw_check(tmp_path) -> None:
    store = _Store({MEMORY_ID: {"user_id": "alice", "text": "alice's note"}})
    alices = SimpleNamespace(
        id=MEMORY_ID,
        text="alice's note",
        user_id="alice",
        importance=5.0,
        tags=[],
        metadata={},
        confidence=0.9,
    )
    client = _StoreClient({MEMORY_ID: alices}, store)

    stats = _import_for_alice(tmp_path, client)

    assert stats.failed_memories == 0
    assert client.updates and client.updates[0]["memory_id"] == MEMORY_ID


class _RecordingLock:
    def __init__(self, events: list[str], key: str) -> None:
        self.events = events
        self.key = key

    def __enter__(self) -> "_RecordingLock":
        self.events.append(f"lock {self.key}")
        return self

    def __exit__(self, *exc: object) -> None:
        self.events.append(f"unlock {self.key}")


class _LockingClient(_Client):
    def __init__(self, records: dict[str, SimpleNamespace]) -> None:
        super().__init__(records)
        self.events: list[str] = []

    def write_lock(self, key: str) -> _RecordingLock:
        return _RecordingLock(self.events, key)

    def update_memory(self, memory_id: str, **kwargs: Any) -> SimpleNamespace:
        self.events.append("write")
        return super().update_memory(memory_id, **kwargs)


def test_preserved_id_is_locked_from_check_to_write(tmp_path) -> None:
    client = _LockingClient({MEMORY_ID: _bobs_memory()})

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
    key = MemoryImporter._preserved_id_lock_key(MEMORY_ID)
    assert client.events == [f"lock {key}", "write", f"unlock {key}"]


def test_lock_keys_are_bounded_and_canonical() -> None:
    keys = {MemoryImporter._preserved_id_lock_key(f"{i:032x}") for i in range(5000)}
    assert len(keys) <= MemoryImporter.PRESERVED_ID_LOCK_BUCKETS
    assert MemoryImporter._preserved_id_lock_key(
        MEMORY_ID
    ) == MemoryImporter._preserved_id_lock_key(MEMORY_ID.upper())
    assert MemoryImporter._preserved_id_lock_key("not-a-uuid").startswith("import-preserved-id:")
