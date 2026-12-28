"""Phase 65: lifecycle correctness — dedup, bitemporal, forgetting, TMS and feedback."""

from __future__ import annotations

import asyncio
import re
import zlib
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pytest
import pytest_asyncio
from qdrant_client import QdrantClient

from hippocampai.consistency import LifecycleStateStore, MutationStore
from hippocampai.feedback.feedback_manager import FeedbackManager, FeedbackType
from hippocampai.models.bitemporal import BiTemporalFact, BiTemporalQuery, FactRevision
from hippocampai.models.memory import Memory, MemoryType
from hippocampai.pipeline.conflict_resolution import ConflictType, MemoryConflictResolver
from hippocampai.pipeline.truth_maintenance import (
    BeliefState,
    TruthMaintenanceSystem,
)
from hippocampai.retention.policies import RetentionPolicyManager
from hippocampai.services.memory_service import MemoryManagementService
from hippocampai.storage.bitemporal_store import BiTemporalStore
from hippocampai.storage.local_store import LocalMemoryKVStore
from hippocampai.vector.qdrant_store import QdrantStore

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
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def rerank(self, query, candidates, top_k):
        scored = [
            (doc_id, text, score, float(len(set(_words(query)) & set(_words(text)))))
            for doc_id, text, score in candidates
        ]
        return sorted(scored, key=lambda item: item[3], reverse=True)[:top_k]


class _ConstantEmbedder:
    dimension = 2

    def encode_single(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0], dtype=np.float32)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)


def _make_service(tmp_path, monkeypatch) -> MemoryManagementService:
    qdrant_client = QdrantClient(":memory:")
    monkeypatch.setattr(
        "hippocampai.vector.qdrant_store.QdrantClient",
        lambda **kwargs: qdrant_client,
    )
    token = str(abs(hash(str(tmp_path))))[-6:]
    qdrant = QdrantStore(
        collection_facts=f"p65_facts_{token}",
        collection_prefs=f"p65_prefs_{token}",
        dimension=DIMENSION,
    )
    db_path = str(tmp_path / "phase65.db")
    return MemoryManagementService(
        qdrant_store=qdrant,
        embedder=_WordEmbedder(),
        reranker=_WordReranker(),
        redis_store=LocalMemoryKVStore(cache_ttl=60),
        mutation_store=MutationStore(db_path),
        lifecycle_store=LifecycleStateStore(db_path),
        enable_conflict_resolution=False,
    )


@pytest_asyncio.fixture
async def service(tmp_path, monkeypatch):
    instance = _make_service(tmp_path, monkeypatch)
    await instance.redis.connect()
    yield instance
    await instance.redis.close()


@pytest.fixture
def bitemporal_store(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "hippocampai.vector.qdrant_store.QdrantClient",
        lambda **kwargs: QdrantClient(":memory:"),
    )
    token = str(abs(hash(str(tmp_path))))[-6:]
    qdrant = QdrantStore(
        collection_facts=f"p65_bt_facts_{token}",
        collection_prefs=f"p65_bt_prefs_{token}",
        dimension=2,
    )
    return BiTemporalStore(qdrant, collection_name=f"p65_bitemporal_{token}")


@pytest.mark.asyncio
async def test_deduplicate_never_self_deletes_and_keeps_a_survivor(service):
    unique = await service.create_memory(
        text="Alice keeps a unique violet telescope",
        user_id="alice",
        importance=5.0,
        check_duplicate=False,
    )
    result = await service.deduplicate_user_memories("alice", dry_run=False)
    assert result["total_memories"] == 1
    assert result["duplicates_found"] == 0
    assert result["memories_removed"] == 0
    assert await service.get_memory(unique.id, track_access=False) is not None

    # Legacy identical records bypassed dedup on create; dedup must keep one.
    first = await service.create_memory(
        text="Alice duplicates a legacy fact",
        user_id="alice",
        importance=6.0,
        check_duplicate=False,
    )
    second = await service.create_memory(
        text="Alice duplicates a legacy fact",
        user_id="alice",
        importance=6.0,
        check_duplicate=False,
    )
    action, duplicate_ids = service.deduplicator.check_duplicate(first, "alice")
    assert first.id not in duplicate_ids
    assert action == "skip" and second.id in duplicate_ids

    removed = await service.deduplicate_user_memories("alice", dry_run=False)
    survivors = await service.get_memories("alice")
    survivor_texts = [memory.text for memory in survivors]
    assert survivor_texts.count("Alice duplicates a legacy fact") == 1
    assert "Alice keeps a unique violet telescope" in survivor_texts
    assert removed["memories_removed"] == 1
    assert sum(1 for memory in survivors if memory.id in {first.id, second.id}) == 1


def test_conflict_patterns_use_word_boundaries_and_negation_polarity():
    resolver = MemoryConflictResolver(
        embedder=_ConstantEmbedder(),
        llm=None,
        similarity_threshold=0.0,
        contradiction_threshold=0.85,
    )

    def mem(text: str, idx: int) -> Memory:
        return Memory(
            id=f"m{idx}",
            text=text,
            user_id="alice",
            type=MemoryType.PREFERENCE,
        )

    pairs = [
        ("I dislike tea", "I dislike coffee"),
        ("I know this fact", "I know that fact"),
        ("I am not vegetarian", "I am not vegetarian anymore"),
        ("I don't enjoy tea", "I don't enjoy coffee"),
    ]
    for idx, (left, right) in enumerate(pairs):
        assert resolver.detect_conflicts(mem(right, idx), [mem(left, idx)], check_llm=False) == []

    conflicts = resolver.detect_conflicts(
        mem("I like tea", 10), [mem("I dislike tea", 11)], check_llm=False
    )
    assert conflicts and conflicts[0].conflict_type == ConflictType.DIRECT_CONTRADICTION
    conflicts = resolver.detect_conflicts(
        mem("I enjoy tea", 12), [mem("I don't enjoy tea", 13)], check_llm=False
    )
    assert conflicts and conflicts[0].conflict_type == ConflictType.DIRECT_CONTRADICTION


def _resolver() -> MemoryConflictResolver:
    return MemoryConflictResolver(
        embedder=_ConstantEmbedder(),
        llm=None,
        similarity_threshold=0.0,
        contradiction_threshold=0.85,
    )


def test_tms_knowledge_update_winner_stays_active_low_confidence():
    class _Cfg:
        tms_retraction_confidence_threshold = 0.3
        tms_contradiction_penalty = 0.5

    tms = TruthMaintenanceSystem(conflict_resolver=_resolver(), config=_Cfg())
    old = tms.evaluate_belief(
        "m1", "Alice works at Google", "alice", confidence=0.9
    )
    new = tms.evaluate_belief(
        "m2", "Alice now works at Microsoft", "alice", confidence=0.5
    )
    assert new.state == BeliefState.ACTIVE
    assert new.confidence == pytest.approx(0.5)
    old_after = tms.get_belief(old.belief_id)
    assert old_after is not None and old_after.state == BeliefState.SUPERSEDED
    links = tms.get_contradictions("alice", include_resolved=True)
    assert links and links[0].resolved is True


def test_tms_duplicate_evaluate_and_forget_scrubs_all_beliefs_and_justifications(tmp_path):
    state_store = LifecycleStateStore(str(tmp_path / "tms.db"))
    resolver = Mock(spec=MemoryConflictResolver)
    resolver.detect_conflicts.return_value = []
    tms = TruthMaintenanceSystem(
        conflict_resolver=resolver, config=None, state_store=state_store
    )
    first = tms.evaluate_belief("m1", "secret support belief", "alice", confidence=0.9)
    duplicate = tms.evaluate_belief("m1", "secret support belief", "alice", confidence=0.9)
    assert duplicate.belief_id != first.belief_id
    assert len([b for b in tms.get_user_beliefs("alice") if b.memory_id == "m1"]) == 1

    dependent = tms.evaluate_belief(
        "m2",
        "dependent derived belief",
        "alice",
        confidence=0.9,
        source_memory_ids=["m1"],
    )
    assert dependent.supported_by == [duplicate.belief_id]
    assert "m1" in dependent.justifications[0].source_memory_ids

    assert tms.forget_memory("m1", reason="test") is True
    assert tms.get_belief_by_memory("m1") is None
    assert all(b.memory_id != "m1" for b in tms.get_user_beliefs("alice"))
    dependent_after = tms.get_belief(dependent.belief_id)
    assert dependent_after is not None
    assert dependent_after.supported_by == []
    assert all("m1" not in j.source_memory_ids for j in dependent_after.justifications)
    assert state_store.list("tms_belief").keys() == {dependent.belief_id}
    assert state_store.find_content_references("secret support", user_id="alice", memory_id="m1") == 0


def test_feedback_clears_stale_cross_process_cache_and_rejects_invalid_memory(tmp_path):
    store = LifecycleStateStore(str(tmp_path / "feedback.db"))
    writer = FeedbackManager(state_store=store)
    reader = FeedbackManager(state_store=store)
    event = writer.record_feedback("m1", "alice", FeedbackType.RELEVANT, "query")
    assert event.score == 1.0
    assert len(reader.get_feedback_events("m1", user_id="alice")) == 1
    assert writer.remove_memory("m1") is True
    # Durable miss must invalidate reader's process-local cache, not fall back.
    assert reader.get_feedback_events("m1", user_id="alice") == []

    guarded = FeedbackManager(
        state_store=store,
        memory_validator=lambda memory_id, user_id: memory_id == "allowed",
    )
    with pytest.raises(ValueError, match="missing, deleted"):
        guarded.record_feedback("blocked", "alice", FeedbackType.RELEVANT)
    assert store.list("feedback_events").get("blocked") is None
    guarded.record_feedback("allowed", "alice", FeedbackType.RELEVANT)
    assert len(store.get("feedback_events", "allowed")["events"]) == 1


def test_bitemporal_tenant_isolation_exact_filters_as_of_and_validity(bitemporal_store):
    store = bitemporal_store
    now = datetime.now(timezone.utc)
    old_system = now - timedelta(hours=2)
    old_valid = now - timedelta(days=10)
    shared_fact_id = "shared-fact-id"
    alice_fact = BiTemporalFact(
        id=str(uuid4()),
        fact_id=shared_fact_id,
        text="Alice lives in NYC",
        user_id="alice",
        entity_id="alice",
        property_name="location",
        valid_from=old_valid,
        system_time=old_system,
    )
    bob_fact = BiTemporalFact(
        id=str(uuid4()),
        fact_id=shared_fact_id,
        text="Bob lives in LA",
        user_id="bob",
        entity_id="bob",
        property_name="location",
        valid_from=old_valid,
        system_time=old_system,
    )
    store.store_fact(alice_fact, [1.0, 0.0])
    store.store_fact(bob_fact, [0.0, 1.0])
    # Unscoped shared IDs are ambiguous across tenants and must not leak.
    assert store.get_fact_history(shared_fact_id) == []
    assert [fact.user_id for fact in store.get_fact_history(shared_fact_id, user_id="alice")] == [
        "alice"
    ]

    # Exact entity/property/status filters apply at the store, not post-hoc truncation.
    other = BiTemporalFact(
        id=str(uuid4()),
        text="Alice is a vegetarian",
        user_id="alice",
        entity_id="alice",
        property_name="diet",
        valid_from=old_valid,
        system_time=old_system,
    )
    store.store_fact(other, [1.0, 0.0])
    result = store.query(BiTemporalQuery(user_id="alice", entity_id="alice", property_name="location"))
    assert {fact.text for fact in result.facts} == {"Alice lives in NYC"}
    latest = store.get_latest_valid_fact(
        user_id="alice", entity_id="alice", property_name="location"
    )
    assert latest is not None and latest.text == "Alice lives in NYC"

    # As-of system time before a revision reconstructs the previously believed value.
    before_revision = datetime.now(timezone.utc)
    revised = store.revise_fact(
        FactRevision(
            original_fact_id=alice_fact.id,
            new_text="Alice lives in SF",
            reason="moved",
            confidence=0.95,
            new_valid_from=before_revision,
        ),
        [1.0, 0.0],
        "alice",
    )
    assert revised.system_time >= before_revision
    as_of_result = store.query(
        BiTemporalQuery(
            user_id="alice",
            entity_id="alice",
            property_name="location",
            as_of_system_time=before_revision - timedelta(seconds=1),
        )
    )
    assert {fact.text for fact in as_of_result.facts} == {"Alice lives in NYC"}
    current_result = store.query(
        BiTemporalQuery(user_id="alice", entity_id="alice", property_name="location")
    )
    assert {fact.text for fact in current_result.facts} == {"Alice lives in SF"}

    # Valid-time end in the past excludes expired facts from default current query.
    expired = BiTemporalFact(
        id=str(uuid4()),
        text="Alice had a temporary badge",
        user_id="alice",
        entity_id="alice",
        property_name="badge",
        valid_from=now - timedelta(days=10),
        valid_to=now - timedelta(days=1),
        system_time=old_system,
    )
    store.store_fact(expired, [1.0, 0.0])
    current = store.query(BiTemporalQuery(user_id="alice", entity_id="alice", property_name="badge"))
    assert current.facts == []

    # Offset/limit are applied after temporal post-filtering with honest total.
    paged = store.query(
        BiTemporalQuery(user_id="alice", entity_id="alice", limit=1, offset=1)
    )
    full = store.query(BiTemporalQuery(user_id="alice", entity_id="alice", limit=20))
    assert paged.total_count == len(full.facts)
    assert len(paged.facts) == 1
    assert paged.facts[0].id == full.facts[1].id


@pytest.mark.asyncio
async def test_service_hard_forget_scoped_to_memory_handles_soft_deleted_and_escalation(
    service,
):
    # Two live memories may legally share text (different importance); forgetting
    # one must not fail verification because of the other's identical content.
    duplicate_a = await service.create_memory(
        text="Alice canary duplicated sentence",
        user_id="alice",
        importance=4.0,
        check_duplicate=False,
    )
    duplicate_b = await service.create_memory(
        text="Alice canary duplicated sentence",
        user_id="alice",
        importance=8.0,
        check_duplicate=False,
    )
    service.record_feedback(duplicate_a.id, "alice", FeedbackType.RELEVANT)
    assert await service.forget_memory(
        duplicate_a.id, user_id="alice", purge_snapshots=False
    )
    assert await service.get_memory(duplicate_b.id, track_access=False) is not None
    tombstone = service.mutation_coordinator.get_tombstone(duplicate_a.id)
    assert tombstone is not None
    refs = service.mutation_coordinator.store.find_content_references(
        "Alice canary duplicated sentence", memory_id=duplicate_a.id, user_id="alice"
    )
    assert not any(refs.values())
    assert (
        service.lifecycle_store.find_content_references(
            "Alice canary duplicated sentence",
            user_id="alice",
            memory_id=duplicate_a.id,
        )
        == 0
    )

    # Soft-deleted memory is hidden from get_memory but still hard-forgettable,
    # purging lifecycle visibility/feedback namespaces as well.
    soft = await service.create_memory(
        text="Alice soft deleted canary", user_id="alice", importance=6.0
    )
    service.record_feedback(soft.id, "alice", FeedbackType.OUTDATED)
    assert await service.soft_delete_memory(soft.id, "alice") is True
    assert await service.get_memory(soft.id, track_access=False) is None
    assert await service.forget_memory(soft.id, user_id="alice", purge_snapshots=False)
    assert service.mutation_coordinator.is_tombstoned(soft.id)
    assert service.lifecycle_store.get("deletion_visibility", soft.id) is None
    assert service.feedback_manager.get_feedback_events(soft.id, user_id="alice") == []
    remaining = service.lifecycle_store.list("feedback_events")
    assert soft.id not in remaining

    # A normal delete tombstone can be upgraded to hard forget (scrubbing
    # remaining mutation snapshots) instead of silently returning False.
    normal = await service.create_memory(
        text="Alice normal delete escalation canary", user_id="alice", importance=6.0
    )
    assert await service.delete_memory(normal.id, user_id="alice") is True
    assert await service.forget_memory(
        normal.id, user_id="alice", purge_snapshots=False
    )
    upgraded = service.mutation_coordinator.get_tombstone(normal.id)
    assert upgraded is not None
    assert upgraded.metadata.get("content_scrubbed") is True
    refs_normal = service.mutation_coordinator.store.find_content_references(
        "Alice normal delete escalation canary", memory_id=normal.id, user_id="alice"
    )
    assert not any(refs_normal.values())


@pytest.mark.asyncio
async def test_service_duplicate_belief_evaluate_and_forget_leave_no_tms_text(service):
    memory = await service.create_memory(
        text="secret belief phrase", user_id="alice", importance=7.0
    )
    service.evaluate_belief(memory.id, "secret belief phrase", "alice", confidence=0.9)
    service.evaluate_belief(memory.id, "secret belief phrase", "alice", confidence=0.8)
    assert len(
        [belief for belief in service.truth_maintenance.get_user_beliefs("alice") if belief.memory_id == memory.id]
    ) == 1
    assert await service.forget_memory(memory.id, user_id="alice", purge_snapshots=False)
    assert service.truth_maintenance.get_belief_by_memory(memory.id) is None
    assert (
        service.lifecycle_store.find_content_references(
            "secret belief phrase", user_id="alice", memory_id=memory.id
        )
        == 0
    )
    assert service.lifecycle_store.list("tms_belief") == {}


def test_retention_async_matches_selective_quality_scoring():
    old_time = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()

    def payload(memory_id, text, importance, access_count, confidence):
        return {
            "id": memory_id,
            "user_id": "alice",
            "text": text,
            "type": "fact",
            "created_at": old_time,
            "updated_at": old_time,
            "importance": importance,
            "access_count": access_count,
            "confidence": confidence,
            "metadata": {},
        }

    payloads = [
        payload("p1", "Alice maintains a rare telescope calibration ledger.", 9.0, 8, 0.95),
        payload("p2", "Alice likes tea.", 9.0, 8, 0.95),
        payload("p3", "Alice likes tea.", 2.0, 0, 0.4),
    ]

    class _RetentionQdrant:
        collection_facts = "facts"
        collection_prefs = "prefs"

        def __init__(self):
            self.deleted: list[str] = []

        def scroll(self, collection_name, filters=None, limit=10000):
            if collection_name != "facts":
                return []
            return [{"id": item["id"], "payload": item} for item in payloads]

        def delete(self, collection_name, ids):
            self.deleted.extend(ids)

    manager = RetentionPolicyManager(_RetentionQdrant())
    manager.create_policy(
        name="selective",
        retention_days=30,
        min_utility_score=0.7,
        min_novelty_score=0.5,
    )
    sync_result = manager.apply_policies(dry_run=True)
    async_result = asyncio.run(manager.apply_policies_async(dry_run=True))
    assert sync_result["deleted"] == async_result["deleted"] == 2
    sync_decisions = {d["memory_id"]: d for d in sync_result["decisions"]}
    async_decisions = {d["memory_id"]: d for d in async_result["decisions"]}
    for memory_id in ("p1", "p2", "p3"):
        assert async_decisions[memory_id]["decision"] == sync_decisions[memory_id]["decision"]
        assert async_decisions[memory_id]["utility_score"] == pytest.approx(
            sync_decisions[memory_id]["utility_score"]
        )
        assert async_decisions[memory_id]["novelty_score"] == pytest.approx(
            sync_decisions[memory_id]["novelty_score"]
        )


@pytest.mark.asyncio
async def test_service_restore_reindexes_child_span_payload(service):
    memory = await service.create_memory(
        text="\n".join(
            [
                "alice: lighthouse launch code North-Star-42.",
                "alice: harbor ferry schedule changed.",
                "bob: ordinary garden note.",
            ]
        ),
        user_id="alice",
        importance=5.0,
    )
    assert await service.soft_delete_memory(memory.id, "alice") is True
    captured: list[dict] = []
    original_add = service.retriever.add_to_corpus

    def spy_add(memory_id, text, collection, user_id=None, payload=None):
        captured.append({"memory_id": memory_id, "payload": payload})
        return original_add(
            memory_id, text, collection, user_id=user_id, payload=payload
        )

    service.retriever.add_to_corpus = spy_add  # type: ignore[method-assign]
    assert await service.restore_soft_deleted_memory(memory.id, "alice") is True
    assert captured and captured[0]["memory_id"] == memory.id
    assert isinstance(captured[0]["payload"], dict)
    assert isinstance(captured[0]["payload"].get("hierarchy"), dict)
    service.retriever.add_to_corpus = original_add  # type: ignore[method-assign]

@pytest.fixture
def client(tmp_path, monkeypatch):
    from hippocampai.client import MemoryClient
    from hippocampai.config import Config

    monkeypatch.setattr(
        "hippocampai.vector.qdrant_store.QdrantClient",
        lambda **kwargs: QdrantClient(":memory:"),
    )
    monkeypatch.setattr("hippocampai.client.get_embedder", lambda **kwargs: _WordEmbedder())
    monkeypatch.setattr("hippocampai.client.Reranker", _WordReranker)
    token = uuid4().hex[:8]
    config = Config(_env_file=None)
    config.llm_provider = "none"
    config.allow_cloud = False
    config.embed_dimension = DIMENSION
    config.collection_facts = f"p65_client_facts_{token}"
    config.collection_prefs = f"p65_client_prefs_{token}"
    config.collection_sessions = f"p65_client_sessions_{token}"
    config.graph_persistence_path = str(tmp_path / "client_graph.json")
    config.sqlite_path = str(tmp_path / "client_auth.db")
    config.jobs_sqlite_path = str(tmp_path / "client_jobs.db")
    config.enable_truth_maintenance = True
    config.enable_scheduler = False
    config.enable_background_tasks = False
    config.enable_triggers = False
    config.enable_conflict_resolution = False
    instance = MemoryClient(config=config, enable_telemetry=False)
    yield instance


def test_client_update_cannot_resurrect_deleted_memory_and_access_never_overwrites_text(client):
    memory = client.remember(
        text="Alice keeps a forgeable telescope calibration note",
        user_id="alice",
        type="fact",
    )
    assert client.soft_delete_memory(memory.id, "alice") is True
    assert client.update_memory(memory.id, text="resurrected text") is None
    raw = None
    for collection in (client.config.collection_facts, client.config.collection_prefs):
        raw = client.qdrant.get(collection, memory.id)
        if raw:
            break
    assert raw is not None
    payload = raw["payload"]
    assert payload.get("is_deleted") is True
    assert payload.get("text") == "Alice keeps a forgeable telescope calibration note"

    second = client.remember(
        text="Alice calibration telescope original wording",
        user_id="alice",
        type="fact",
    )
    raw_before = None
    for collection in (client.config.collection_facts, client.config.collection_prefs):
        raw_before = client.qdrant.get(collection, second.id)
        if raw_before:
            break
    assert raw_before is not None
    stale_snapshot = dict(raw_before["payload"])
    assert client.update_memory(second.id, text="Alice updated telescope wording") is not None
    original_get = client.qdrant.get

    def stale_get(collection_name, id, *args, **kwargs):
        if str(id) == str(second.id):
            return {"id": second.id, "payload": dict(stale_snapshot)}
        return original_get(collection_name, id, *args, **kwargs)

    client.qdrant.get = stale_get  # type: ignore[method-assign]
    try:
        client.track_memory_access(second.id, "alice")
    finally:
        client.qdrant.get = original_get  # type: ignore[method-assign]
    actual = None
    for collection in (client.config.collection_facts, client.config.collection_prefs):
        actual = client.qdrant.get(collection, second.id)
        if actual:
            break
    assert actual is not None
    actual_payload = actual["payload"]
    assert actual_payload.get("text") == "Alice updated telescope wording"
    assert actual_payload.get("access_count") == int(stale_snapshot.get("access_count") or 0) + 1


def test_client_restore_soft_deleted_passes_hierarchy_payload_for_span_reindex(client):
    memory = client.remember(
        text="\n".join(
            [
                "alice: lighthouse launch code North-Star-42.",
                "alice: harbor ferry schedule changed.",
                "bob: ordinary garden note.",
            ]
        ),
        user_id="alice",
        type="fact",
    )
    assert client.soft_delete_memory(memory.id, "alice") is True
    captured: list[dict] = []
    original_add = client.retriever.add_to_corpus

    def spy_add(memory_id, text, collection, user_id=None, payload=None):
        captured.append({"memory_id": memory_id, "payload": payload})
        return original_add(
            memory_id, text, collection, user_id=user_id, payload=payload
        )

    client.retriever.add_to_corpus = spy_add  # type: ignore[method-assign]
    try:
        assert client.restore_soft_deleted_memory(memory.id, "alice") is True
    finally:
        client.retriever.add_to_corpus = original_add  # type: ignore[method-assign]
    assert captured and captured[0]["memory_id"] == memory.id
    assert isinstance(captured[0]["payload"], dict)
    assert isinstance(captured[0]["payload"].get("hierarchy"), dict)


def test_client_export_and_forget_user_data_orchestration(client):
    alice_memory = client.remember(
        text="Alice exportable private telescope ledger",
        user_id="alice",
        type="fact",
    )
    bob_memory = client.remember(
        text="Bob keeps a separate garden ledger",
        user_id="bob",
        type="fact",
    )
    client.feedback_manager.record_feedback(
        alice_memory.id, "alice", FeedbackType.RELEVANT
    )
    exported = client.export_user_data("alice")
    assert exported["user_id"] == "alice"
    exported_texts = [memory.get("text") for memory in exported["memories"]]
    assert "Alice exportable private telescope ledger" in exported_texts
    assert "Bob keeps a separate garden ledger" not in exported_texts
    assert len(exported["feedback"]) == 1
    assert exported["feedback"][0]["memory_id"] == alice_memory.id

    result = client.forget_user_data("alice", purge_snapshots=False)
    assert result["memories_forgotten"] >= 1
    assert result["memories_failed"] == 0
    assert client.mutation_coordinator.is_tombstoned(alice_memory.id)
    for collection in (client.config.collection_facts, client.config.collection_prefs):
        assert client.qdrant.get(collection, alice_memory.id) is None
    bob_point = None
    for collection in (client.config.collection_facts, client.config.collection_prefs):
        bob_point = client.qdrant.get(collection, bob_memory.id)
        if bob_point:
            break
    assert bob_point is not None
    assert client.feedback_manager.get_user_feedback_events("alice") == []
    if getattr(client, "lifecycle_store", None) is not None:
        assert client.lifecycle_store.list("feedback_events", user_id="alice") == {}
