"""Preserved-id writes: owner checks at the write itself, with real locks and Qdrant.

Two MemoryClient instances share one local Qdrant, the way two API workers share
one Qdrant server, so the write locks and the owner checks are the real ones.
"""

from __future__ import annotations

import json
import re
import threading
import uuid
import zlib
from datetime import datetime, timezone
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import pytest
from qdrant_client import QdrantClient

from hippocampai.client import MemoryClient, MemoryOwnerConflictError
from hippocampai.config import Config
from hippocampai.portability import ExportFormat, ImportOptions, MemoryImporter
from hippocampai.vector.write_lock import WriteLockError

pytestmark = pytest.mark.unit

DIMENSION = 64


class _Embedder:
    dimension = DIMENSION

    def __init__(self) -> None:
        self.before_encode: Any = None

    def encode_single(self, text: str) -> np.ndarray:
        if self.before_encode is not None:
            hook, self.before_encode = self.before_encode, None
            hook()
        vector = np.zeros(DIMENSION, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % DIMENSION] += 1
        return vector / (np.linalg.norm(vector) or 1)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([self.encode_single(text) for text in texts])


class _Reranker:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def rerank(self, query: str, candidates: Any, top_k: int) -> Any:
        return [(doc_id, text, score, 0.0) for doc_id, text, score in candidates[:top_k]]


@pytest.fixture
def make_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Any:
    shared = QdrantClient(":memory:")
    monkeypatch.setattr("hippocampai.vector.qdrant_store.QdrantClient", lambda **kwargs: shared)
    monkeypatch.setattr("hippocampai.client.Reranker", _Reranker)
    made: list[MemoryClient] = []

    def _make(name: str) -> MemoryClient:
        embedder = _Embedder()
        monkeypatch.setattr("hippocampai.client.get_embedder", lambda **kwargs: embedder)
        config = Config(_env_file=None)
        config.llm_provider = "none"
        config.embed_dimension = DIMENSION
        config.graph_persistence_path = str(tmp_path / f"{name}-graph.json")
        config.sqlite_path = str(tmp_path / f"{name}.db")
        config.enable_mutation_coordination = False
        client = MemoryClient(config=config)
        client._test_embedder = embedder  # type: ignore[attr-defined]
        made.append(client)
        return client

    return _make


def _import_file(tmp_path: Any, name: str, memory_id: str, user_id: str, text: str) -> str:
    path = tmp_path / f"{name}.json"
    now = datetime(2025, 3, 4, tzinfo=timezone.utc).isoformat()
    record = {
        "id": memory_id,
        "text": text,
        "user_id": user_id,
        "type": "fact",
        "created_at": now,
        "updated_at": now,
    }
    path.write_text(
        json.dumps({"schema": "hippocampai-memory-export", "memories": [record]}),
        encoding="utf-8",
    )
    return str(path)


def _options(**overrides: Any) -> ImportOptions:
    values: dict[str, Any] = {
        "format": ExportFormat.JSON,
        "preserve_ids": True,
        "skip_duplicates": False,
        "merge_strategy": "replace",
    }
    values.update(overrides)
    return ImportOptions(**values)


def _stored(client: MemoryClient, memory_id: str) -> dict[str, Any]:
    point = client.qdrant.get(client.config.collection_facts, memory_id)
    assert point is not None
    return dict(point["payload"])


def test_two_clients_importing_one_unused_id_for_different_owners(
    make_client: Any, tmp_path: Any
) -> None:
    alice_side, bob_side = make_client("a"), make_client("b")
    memory_id = str(uuid.uuid4())
    files = {
        "alice": _import_file(tmp_path, "alice", memory_id, "alice", "alice's note"),
        "bob": _import_file(tmp_path, "bob", memory_id, "bob", "bob's note"),
    }
    start = threading.Barrier(2)
    results: dict[str, Any] = {}

    def run(owner: str, client: MemoryClient) -> None:
        start.wait(5)
        results[owner] = MemoryImporter(client).import_json(files[owner], options=_options())

    threads = [
        threading.Thread(target=run, args=("alice", alice_side)),
        threading.Thread(target=run, args=("bob", bob_side)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    imported = {owner: stats.imported_memories for owner, stats in results.items()}
    failed = {owner: stats.failed_memories for owner, stats in results.items()}
    assert sorted(imported.values()) == [0, 1]
    assert sorted(failed.values()) == [0, 1]
    winner = next(owner for owner, count in imported.items() if count == 1)
    payload = _stored(alice_side, memory_id)
    assert payload["user_id"] == winner
    assert payload["text"] == f"{winner}'s note"


def test_a_write_landing_after_the_importers_own_check_is_caught_at_the_write(
    make_client: Any, tmp_path: Any
) -> None:
    alice_side, bob_side = make_client("a"), make_client("b")
    memory_id = str(uuid.uuid4())

    def bob_writes_first() -> None:
        # Another writer, on another client, stores the id after the importer's
        # checks have passed and before its write.
        bob_side._remember_record("bob's note", user_id="bob", memory_id=memory_id)

    alice_side._test_embedder.before_encode = bob_writes_first  # type: ignore[attr-defined]
    stats = MemoryImporter(alice_side).import_json(
        _import_file(tmp_path, "alice", memory_id, "alice", "alice's note"), options=_options()
    )

    assert stats.imported_memories == 0
    assert stats.failed_memories == 1
    payload = _stored(alice_side, memory_id)
    assert payload["user_id"] == "bob"
    assert payload["text"] == "bob's note"


def test_a_rollback_cannot_restore_over_another_owners_point(make_client: Any) -> None:
    client = make_client("a")
    bobs = client.remember("bob's note", user_id="bob")
    snapshot = {"id": bobs.id, "user_id": "alice", "text": "alice's old note", "type": "fact"}

    with pytest.raises(MemoryOwnerConflictError):
        MemoryImporter(client)._restore_snapshot(snapshot, owner="alice")

    payload = _stored(client, bobs.id)
    assert payload["user_id"] == "bob"
    assert payload["text"] == "bob's note"


def test_an_update_with_the_wrong_expected_owner_is_refused(make_client: Any) -> None:
    client = make_client("a")
    bobs = client.remember("bob's note", user_id="bob")

    with pytest.raises(MemoryOwnerConflictError):
        client._update_memory_record(bobs.id, text="alice's edit", expected_owner="alice")
    assert client._update_memory_record(bobs.id, text="bob's edit", expected_owner="bob")

    assert _stored(client, bobs.id)["text"] == "bob's edit"


def _steal(client: MemoryClient, key: str) -> None:
    """Make another writer the holder of a lock, as when this writer's lease ran out."""
    point_id = str(uuid5(NAMESPACE_URL, f"hippocampai:write-lock:{key}"))
    client.qdrant.client.set_payload(
        collection_name=client.qdrant.collection_locks,
        payload={"holder": "another-writer"},
        points=[point_id],
    )


@pytest.mark.parametrize("which", ["owner", "id"])
def test_a_lost_lock_before_the_write_fails_closed(
    make_client: Any, monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    client = make_client("a")
    memory_id = str(uuid.uuid4())
    lost_key = "alice" if which == "owner" else client.preserved_id_lock_key(memory_id)
    real_check = client.deduplicator.check_duplicate

    def check_then_lose_lock(*args: Any, **kwargs: Any) -> Any:
        result = real_check(*args, **kwargs)  # runs with both locks held
        _steal(client, lost_key)
        return result

    monkeypatch.setattr(client.deduplicator, "check_duplicate", check_then_lose_lock)

    with pytest.raises(WriteLockError):
        client._remember_record("alice's note", user_id="alice", memory_id=memory_id)
    assert client.qdrant.get(client.config.collection_facts, memory_id) is None


def test_a_stale_lock_on_an_update_fails_closed(
    make_client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = make_client("a")
    bobs = client.remember("bob's note", user_id="bob")
    real_apply = client._apply_memory_updates

    def apply_then_lose_lock(*args: Any, **kwargs: Any) -> Any:
        result = real_apply(*args, **kwargs)  # runs with both locks held
        _steal(client, client.preserved_id_lock_key(bobs.id))
        return result

    monkeypatch.setattr(client, "_apply_memory_updates", apply_then_lose_lock)

    with pytest.raises(WriteLockError):
        client._update_memory_record(bobs.id, text="bob's edit", expected_owner="bob")
    assert _stored(client, bobs.id)["text"] == "bob's note"


def test_hidden_unknown_owner_and_failed_lookups_stay_protected(
    make_client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = make_client("a")
    facts = client.config.collection_facts

    hidden = client.remember("bob's deleted note", user_id="bob")
    client.qdrant.update(collection_name=facts, id=hidden.id, payload={"is_deleted": True})
    with pytest.raises(MemoryOwnerConflictError):
        client._remember_record("alice's note", user_id="alice", memory_id=hidden.id)

    orphan = client.remember("no owner", user_id="carol")
    client.qdrant.update(collection_name=facts, id=orphan.id, payload={"user_id": ""})
    with pytest.raises(MemoryOwnerConflictError):
        client._remember_record("alice's note", user_id="alice", memory_id=orphan.id)

    def failing_get(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("qdrant is down")

    monkeypatch.setattr(client.qdrant, "get", failing_get)
    fresh = str(uuid.uuid4())
    with pytest.raises(MemoryOwnerConflictError):
        client._remember_record("alice's note", user_id="alice", memory_id=fresh)
    monkeypatch.undo()

    assert _stored(client, hidden.id)["user_id"] == "bob"
    assert client.qdrant.get(facts, fresh) is None


def test_same_owner_restore_and_copy_import_still_work(make_client: Any, tmp_path: Any) -> None:
    client = make_client("a")
    bobs = client.remember("bob's note", user_id="bob")

    same_owner = MemoryImporter(client).import_json(
        _import_file(tmp_path, "bob", bobs.id, "bob", "bob's restored note"), options=_options()
    )
    assert same_owner.replaced_memories == 1
    assert _stored(client, bobs.id)["text"] == "bob's restored note"

    copy = MemoryImporter(client).import_json(
        _import_file(tmp_path, "alice", bobs.id, "alice", "alice's copy"),
        options=_options(preserve_ids=False),
    )
    assert copy.imported_memories == 1
    assert _stored(client, bobs.id)["user_id"] == "bob"


def test_preserved_id_lock_keys_stay_bounded() -> None:
    keys = {MemoryClient.preserved_id_lock_key(str(uuid.uuid4())) for _ in range(2000)}
    assert len(keys) <= MemoryClient.PRESERVED_ID_LOCK_BUCKETS
    one = uuid.uuid4()
    assert MemoryClient.preserved_id_lock_key(str(one)) == MemoryClient.preserved_id_lock_key(
        str(one).upper()
    )
