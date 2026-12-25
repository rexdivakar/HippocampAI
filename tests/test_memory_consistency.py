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


def test_similar_facts_are_retained(client, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("remember must not invoke implicit semantic consolidation")

    monkeypatch.setattr(client, "_handle_smart_update", unexpected)
    first = client.remember("Alice drinks tea", user_id="alice", type="fact", importance=3)
    second = client.remember("Alice drinks coffee", user_id="alice", type="fact", importance=3)
    assert first.id != second.id
    assert {m.id for m in client.get_memories("alice")} == {first.id, second.id}


def test_failed_distinct_write_keeps_old_memory(client, monkeypatch):
    old = client.remember("Alice drinks tea", user_id="alice", type="fact", importance=3)
    monkeypatch.setattr(client.qdrant, "upsert", outage)
    with pytest.raises(RuntimeError, match="Qdrant is down"):
        client.remember("Alice drinks coffee", user_id="alice", type="fact", importance=3)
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


def test_exact_duplicate_returns_stored_id(client):
    first = client.remember("Alice drinks tea", user_id="alice", type="fact", importance=3)
    again = client.remember("Alice drinks tea", user_id="alice", type="fact", importance=3)
    assert again.id == first.id
    assert client.get_memory(first.id).importance == 3


@pytest.mark.parametrize("action", ["skip", "update"])
def test_different_write_attributes_are_not_discarded(client, monkeypatch, action):
    old = client.remember("Alice drinks tea", user_id="alice", type="fact", importance=3)
    monkeypatch.setattr(client.deduplicator, "check_duplicate", lambda *a: (action, [old.id]))
    again = client.remember("Alice drinks tea", user_id="alice", type="fact", importance=8)
    assert again.id != old.id
    assert client.get_memory(old.id).importance == 3
    assert client.get_memory(again.id).importance == 8


def test_keyword_recall_is_scoped_even_after_user_switch(client):
    from hippocampai.models.search import SearchMode

    for user in ("alice", "bob"):
        client.remember(
            f"{user} keeps a violet telescope", user_id=user, type="fact", session_id="shared"
        )
    for user in ("alice", "bob", "alice"):
        hits = client.retriever.retrieve(
            "violet telescope", user, k=10, search_mode=SearchMode.KEYWORD_ONLY,
            enable_reranking=False,
        )
        assert hits
        assert {hit.memory.user_id for hit in hits} == {user}
    assert client.retriever.retrieve(
        "violet telescope", "nobody", search_mode=SearchMode.KEYWORD_ONLY,
        enable_reranking=False,
    ) == []


def test_session_scope_does_not_cross_user_or_widen_query(client):
    first = client.remember("Violet telescope in Raleigh", user_id="alice", session_id="shared")
    client.remember("Violet telescope in Lisbon", user_id="bob", session_id="shared")
    client.remember("Violet telescope at home", user_id="alice", session_id="other")
    assert {m.id for m in client.get_memories("alice", {"session_id": "shared"})} == {first.id}
    from hippocampai.models.search import SearchMode

    for mode in (SearchMode.VECTOR_ONLY, SearchMode.KEYWORD_ONLY, SearchMode.HYBRID):
        hits = client.retriever.retrieve(
            "violet telescope", "alice", session_id="shared", k=10,
            search_mode=mode, enable_reranking=False,
        )
        assert {hit.memory.id for hit in hits} == {first.id}


def test_hybrid_keeps_lexical_only_candidates(client, monkeypatch):
    from hippocampai.models.search import SearchMode

    first = client.remember("Violet telescope in Raleigh", user_id="alice", type="fact")
    client.retriever.rebuild_bm25("alice")
    monkeypatch.setattr(client.qdrant, "search", lambda **kwargs: [])
    hits = client.retriever.retrieve(
        "violet telescope", "alice", search_mode=SearchMode.HYBRID,
        enable_reranking=False,
    )
    assert [hit.memory.id for hit in hits] == [first.id]


def test_client_config_overrides_do_not_mutate_other_clients(client):
    original = client.config.collection_facts
    second = MemoryClient(config=client.config, collection_facts="other_facts")
    assert second.config.collection_facts == "other_facts"
    assert client.config.collection_facts == original
    assert second.config is not client.config


def test_remember_reuses_one_embedding_for_dedup_storage_and_graph(client, monkeypatch):
    from unittest.mock import Mock

    client.config.enable_realtime_graph = True
    client.truth_maintenance = None
    encode = Mock(wraps=client.embedder.encode_single)
    monkeypatch.setattr(client.embedder, "encode_single", encode)
    add = Mock(wraps=client.graph.add_memory)
    monkeypatch.setattr(client.graph, "add_memory", add)
    memory = client.remember("Alice drinks tea", user_id="alice", type="fact", importance=3)
    encode.assert_called_once_with(memory.text)
    add.assert_called_once()
    assert np.allclose(add.call_args.kwargs["embedding"], WordEmbedder().encode_single(memory.text))
    assert client.get_memory(memory.id).text == memory.text
