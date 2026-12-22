"""Tests that MemoryClient writes, listings and recall stay consistent.

They run the real MemoryClient on an in-memory Qdrant. Only the embedding and reranker
models are replaced, with bag-of-words versions, so nothing is downloaded.
"""

import re
import zlib
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from qdrant_client import QdrantClient

from hippocampai.client import MemoryClient
from hippocampai.config import Config
from hippocampai.pipeline.smart_updater import UpdateDecision

pytestmark = pytest.mark.unit

DIMENSION = 384


def words(text):
    return re.findall(r"\w+", text.lower())


class WordEmbedder:
    dimension = DIMENSION

    def encode_single(self, text):
        vector = np.zeros(DIMENSION, dtype=np.float32)
        for word in words(text):
            vector[zlib.crc32(word.encode()) % DIMENSION] += 1
        return vector / (np.linalg.norm(vector) or 1)

    def encode(self, texts):
        return np.array([self.encode_single(text) for text in texts])


class WordReranker:
    def __init__(self, *args, **kwargs):
        pass

    def rerank(self, query, candidates, top_k):
        scored = [
            (doc_id, text, score, float(len(set(words(query)) & set(words(text)))))
            for doc_id, text, score in candidates
        ]
        return sorted(scored, key=lambda item: item[3], reverse=True)[:top_k]


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "hippocampai.vector.qdrant_store.QdrantClient", lambda **kwargs: QdrantClient(":memory:")
    )
    monkeypatch.setattr("hippocampai.client.get_embedder", lambda **kwargs: WordEmbedder())
    monkeypatch.setattr("hippocampai.client.Reranker", WordReranker)
    config = Config()
    config.llm_provider = "none"
    config.embed_dimension = DIMENSION
    config.graph_persistence_path = str(tmp_path / "graph.json")
    return MemoryClient(config=config)


def patch_payload(client, memory, **payload):
    collection = memory.collection_name(
        client.config.collection_facts, client.config.collection_prefs
    )
    client.qdrant.client.set_payload(collection, payload=payload, points=[memory.id])


def iso(**delta):
    return (datetime.now(timezone.utc) + timedelta(**delta)).isoformat()


def recalled(client, query):
    return [result.memory.text for result in client.recall(query, user_id="alice", k=10)]


def outage(*args, **kwargs):
    raise RuntimeError("Qdrant is down")


def choose(client, monkeypatch, action, text):
    """Make the smart updater pick ``action`` for the next similar memory."""

    def decide(existing, new_text, new_metadata=None):
        merged = client.smart_updater._create_merged_memory(existing, text)
        return UpdateDecision(action=action, reason="test", merged_memory=merged)

    monkeypatch.setattr(client.smart_updater, "should_update_memory", decide)


@pytest.mark.parametrize("action", ["merge", "update"])
def test_smart_update_replaces_the_memory_in_place(client, monkeypatch, action):
    old = client.remember("Alice drinks tea", user_id="alice")
    choose(client, monkeypatch, action, "Alice drinks tea and coffee")
    result = client.remember("Alice drinks tea", user_id="alice")

    assert (result.id, result.text) == (old.id, "Alice drinks tea and coffee")
    assert [m.text for m in client.get_memories("alice")] == ["Alice drinks tea and coffee"]


@pytest.mark.parametrize("action", ["merge", "update"])
def test_failed_smart_update_raises_and_keeps_the_old_memory(client, monkeypatch, action):
    old = client.remember("Alice drinks tea", user_id="alice")
    choose(client, monkeypatch, action, "Alice drinks tea and coffee")
    monkeypatch.setattr(client.qdrant, "upsert", outage)

    with pytest.raises(RuntimeError, match="Qdrant is down"):
        client.remember("Alice drinks tea", user_id="alice")
    assert client.get_memory(old.id).text == "Alice drinks tea"


def test_unwritten_payload_update_is_a_failure(client, monkeypatch):
    memory = client.remember("Alice drinks tea", user_id="alice")
    monkeypatch.setattr(client.qdrant, "update", lambda **kwargs: False)
    assert client.update_memory(memory.id, importance=2) is None
    with pytest.raises(RuntimeError):
        client.update_memory(memory.id, importance=2, raise_on_error=True)


def test_storage_errors_can_be_told_apart_from_missing_memories(client, monkeypatch):
    memory = client.remember("Alice drinks tea", user_id="alice")
    monkeypatch.setattr(client.qdrant.client, "retrieve", outage)
    monkeypatch.setattr(client.qdrant.client, "scroll", outage)

    # Existing callers keep the old behaviour
    assert client.get_memory(memory.id) is None
    assert client.get_memories("alice") == []
    assert client.update_memory(memory.id, importance=2) is None
    assert client.delete_memory(memory.id) is False

    for operation in (
        lambda: client.get_memory(memory.id, raise_on_error=True),
        lambda: client.get_memories("alice", raise_on_error=True),
        lambda: client.update_memory(memory.id, importance=2, raise_on_error=True),
        lambda: client.delete_memory(memory.id, raise_on_error=True),
    ):
        with pytest.raises(RuntimeError, match="Qdrant is down"):
            operation()


def test_keyword_index_follows_updates_and_deletes(client):
    tea = client.remember("Alice drinks tea", user_id="alice")
    train = client.remember("The train leaves at noon", user_id="alice")
    client.retriever.rebuild_bm25("alice")

    def corpus():
        entries = client.retriever.corpus_facts + client.retriever.corpus_prefs
        indexed = [
            text
            for index in (client.retriever.bm25_facts, client.retriever.bm25_prefs)
            if index is not None
            for text in index.corpus
        ]
        assert sorted(indexed) == sorted(text for _, text in entries)
        return dict(entries)

    client.update_memory(tea.id, text="Alice drinks espresso")
    assert corpus() == {tea.id: "Alice drinks espresso", train.id: train.text}
    client.delete_memory(tea.id)
    assert corpus() == {train.id: train.text}
    client.delete_memory(train.id)
    assert corpus() == {}

    client.retriever.rebuild_bm25("alice")
    assert recalled(client, "train") == []


def test_keyword_index_covers_a_collection_that_started_empty(client):
    client.remember("The train leaves at noon", user_id="alice", type="fact")
    client.retriever.rebuild_bm25("alice")
    before = (client.retriever.bm25_facts, client.retriever.bm25_prefs)
    assert before.count(None) == 1

    empty = client.config.collection_facts if before[0] is None else client.config.collection_prefs
    client.retriever.add_to_corpus("new-id", "brand new", empty)
    assert None not in (client.retriever.bm25_facts, client.retriever.bm25_prefs)


def test_zero_importance_is_kept(client):
    memory = client.remember("Alice drinks tea", user_id="alice", importance=0)
    assert client.get_memory(memory.id).importance == 0


@pytest.mark.parametrize(
    "payload", [{"expires_at": iso(days=-1)}, {"is_archived": True}], ids=["expired", "archived"]
)
def test_inactive_memories_are_not_recalled_and_do_not_block_new_ones(client, payload):
    old = client.remember("Alice drinks tea", user_id="alice")
    assert recalled(client, "drinks tea") == ["Alice drinks tea"]
    patch_payload(client, old, **payload)
    assert recalled(client, "drinks tea") == []

    new = client.remember("Alice drinks tea", user_id="alice")
    assert new.id != old.id
    assert recalled(client, "drinks tea") == ["Alice drinks tea"]


def test_memories_that_expire_later_are_recalled(client):
    client.remember("Alice drinks tea", user_id="alice", ttl_days=2)
    (result,) = client.recall("drinks tea", user_id="alice")
    assert result.memory.expires_at is not None


def test_get_memories_returns_the_newest(client):
    animals = "ant bee cat dog eel fox gnu hen ibex jay".split()
    memories = [client.remember(f"{a} {a}house {a}food", user_id="alice") for a in animals]
    for age, memory in enumerate(memories):
        patch_payload(client, memory, created_at=iso(days=-age))
    newest = [memory.id for memory in memories]
    assert [m.id for m in client.get_memories("alice", limit=3)] == newest[:3]

    # Memories dropped by a filter do not use up the limit
    for memory in memories[:5]:
        patch_payload(client, memory, expires_at=iso(days=-1))
    assert [m.id for m in client.get_memories("alice", limit=3)] == newest[5:8]
    assert len(client.get_memories("alice", limit=100)) == 5


@pytest.mark.parametrize("path", ["smart_update", "dedup_skip", "dedup_update"])
def test_repeating_a_memory_keeps_its_importance(client, monkeypatch, path):
    old = client.remember("Alice drinks tea", user_id="alice", importance=3)
    if path != "smart_update":
        monkeypatch.setattr(client.categorizer, "find_similar_memories", lambda *a, **k: [])
        action = path.removeprefix("dedup_")
        monkeypatch.setattr(client.deduplicator, "check_duplicate", lambda *a: (action, [old.id]))

    again = client.remember("Alice drinks tea", user_id="alice", importance=8)
    stored = client.get_memory(old.id)
    assert again.id == old.id
    assert stored.importance == 3
    if path != "dedup_skip":
        assert stored.confidence > old.confidence
