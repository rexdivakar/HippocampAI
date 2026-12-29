"""Phase 98 meaningful coverage for critical legacy service and collaboration paths."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from hippocampai.models.agent import PermissionType
from hippocampai.models.collaboration import (
    CollaborationEventType,
    ConflictType,
    NotificationType,
    ResolutionStrategy,
)
from hippocampai.models.memory import Memory, MemoryType
from hippocampai.multiagent.collaboration import CollaborationManager
from hippocampai.pipeline.memory_health import MemoryHealthMonitor
from hippocampai.pipeline.memory_quality import (
    DuplicateCluster,
    HealthStatus,
    MemoryHealthScore,
    MemoryQualityMonitor,
    QualityIssue,
    TopicCoverage,
)
from hippocampai.tiered.manager import TieredStorageManager
from hippocampai.tiered.models import StorageTier

pytestmark = pytest.mark.unit


def _memory(**overrides):
    data = {
        "id": overrides.pop("id", "m1"),
        "text": overrides.pop("text", "Alice prefers green tea in the morning"),
        "user_id": overrides.pop("user_id", "alice"),
        "type": overrides.pop("type", MemoryType.FACT),
        "importance": overrides.pop("importance", 7.0),
        "confidence": overrides.pop("confidence", 0.9),
        "tags": overrides.pop("tags", ["tea", "routine"]),
        "access_count": overrides.pop("access_count", 3),
        "created_at": overrides.pop("created_at", datetime.now(timezone.utc)),
        "updated_at": overrides.pop("updated_at", datetime.now(timezone.utc)),
        "metadata": overrides.pop("metadata", {"source": "chat"}),
    }
    for key, value in overrides.items():
        data[key] = value
    memory = Memory(**data)
    memory.calculate_size_metrics()
    return memory


def test_collaboration_space_lifecycle_permissions_conflicts_and_notifications():
    manager = CollaborationManager()
    space = manager.create_space(
        "Shared ops",
        "owner",
        description="Team memories",
        tags=["ops"],
        metadata={"env": "test"},
    )
    assert manager.get_space(space.id) is space
    assert [item.id for item in manager.list_spaces(agent_id="owner")] == [space.id]
    assert manager.update_space(
        space.id, name="Renamed", description="Updated", tags=["ops", "new"], metadata={"x": 1}
    ) is space
    assert manager.update_space("missing", name="x") is None
    assert manager.delete_space("missing") is False

    # Owner can invite; collaborator with READ-only cannot invite or mutate.
    assert manager.add_collaborator(
        space.id, "reader", [PermissionType.READ], inviter_id="owner"
    )
    assert manager.add_collaborator(
        space.id, "writer", [PermissionType.READ, PermissionType.WRITE], inviter_id="reader"
    ) is False
    assert manager.add_collaborator("missing", "writer", [PermissionType.WRITE], "owner") is False
    assert manager.add_memory_to_space(space.id, "mem-1", "reader") is False
    assert manager.add_memory_to_space(space.id, "mem-1", "owner") is True
    assert manager.update_memory_in_space(space.id, "missing", "owner") is False
    assert manager.update_memory_in_space(space.id, "mem-1", "owner") is True
    assert manager.remove_memory_from_space(space.id, "mem-1", "reader") is False
    assert manager.remove_memory_from_space(space.id, "mem-1", "owner") is True

    assert manager.update_permissions(
        space.id, "reader", [PermissionType.READ, PermissionType.WRITE], updater_id="reader"
    ) is False
    assert manager.update_permissions(
        space.id, "reader", [PermissionType.READ, PermissionType.WRITE], updater_id="owner"
    ) is True
    assert manager.update_permissions(
        space.id, "missing", [PermissionType.READ], updater_id="owner"
    ) is False

    conflict = manager.detect_conflict(
        space.id,
        "mem-2",
        [{"version": 1}, {"version": 2}],
        ConflictType.CONCURRENT_UPDATE,
    )
    assert conflict.id in manager.conflicts
    assert manager.resolve_conflict(
        conflict.id,
        {"version": 2},
        "owner",
        ResolutionStrategy.LATEST_WINS,
    ) is True
    assert manager.resolve_conflict("missing", {}, "owner", ResolutionStrategy.MANUAL) is False

    events = manager.get_space_events(space.id)
    assert any(event.event_type == CollaborationEventType.MEMORY_ADDED for event in events)
    filtered = manager.get_space_events(
        space.id, event_type=CollaborationEventType.PERMISSION_CHANGED
    )
    assert filtered and filtered[0].event_type == CollaborationEventType.PERMISSION_CHANGED

    notifications = manager.get_notifications("reader")
    assert notifications
    assert manager.mark_notification_read("reader", notifications[0].id) is True
    assert manager.mark_notification_read("reader", "missing") is False
    unread = manager.get_notifications("reader", unread_only=True)
    assert all(not item.is_read for item in unread)
    assert any(
        item.notification_type == NotificationType.SPACE_INVITATION
        for item in manager.get_notifications("reader", unread_only=False)
    )
    assert manager.remove_collaborator(space.id, "reader", remover_id="writer") is False
    assert manager.remove_collaborator(space.id, "reader", remover_id="owner") is True
    assert manager.remove_collaborator("missing", "reader", remover_id="owner") is False
    assert manager.delete_space(space.id) is True
    assert manager.list_spaces() == []


class _WordEmbedder:
    def encode_single(self, text: str) -> np.ndarray:
        vector = np.zeros(8, dtype=np.float32)
        for word in text.lower().split():
            vector[sum(ord(ch) for ch in word) % len(vector)] += 1.0
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm else vector


class _FakeQdrant:
    collection_facts = "facts"
    collection_prefs = "prefs"

    def __init__(self, payloads):
        self.payloads = payloads

    def scroll(self, *, collection_name, filters, limit):
        if collection_name != self.collection_facts:
            return []
        return [{"payload": item} for item in self.payloads if item["user_id"] == filters["user_id"]]


def test_memory_health_monitor_scores_stale_duplicate_coverage_and_empty_paths():
    now = datetime.now(timezone.utc)
    old = now - timedelta(days=300)
    fresh = _memory(id="fresh", text="Alice enjoys green tea every morning", importance=8.0)
    stale = _memory(
        id="stale",
        text="Alice currently works at old company in 2019",
        created_at=old,
        updated_at=old,
        importance=1.0,
        access_count=0,
        tags=[],
        metadata={},
    )
    duplicate = _memory(id="dup", text=fresh.text, importance=5.0)
    payloads = [
        item.model_dump(mode="json") for item in (fresh, stale, duplicate)
    ]
    qdrant = _FakeQdrant(payloads)
    monitor = MemoryHealthMonitor(qdrant, _WordEmbedder(), stale_threshold_days=180)

    health = monitor.calculate_health_score("alice")
    assert health.total_memories == 3
    assert 0 <= health.overall_score <= 100
    assert health.stale_count >= 1
    assert health.duplicate_clusters >= 1
    assert health.breakdown["quality"] >= 0
    assert health.recommendations

    stale_memories = monitor.detect_stale_memories("alice")
    assert any(item.memory_id == "stale" for item in stale_memories)
    assert any("outdated temporal" in item.staleness_reason for item in stale_memories)

    clusters = monitor.detect_duplicate_clusters("alice")
    assert any("dup" in cluster.memory_ids for cluster in clusters)
    assert monitor.detect_duplicate_clusters("alice", memories=[fresh]) == []

    warnings = monitor.detect_near_duplicates(
        "alice",
        memories=[
            _memory(id="a", text="Alice loves green tea daily"),
            _memory(id="b", text="Alice loves green tea every day"),
            _memory(id="c", text="Completely unrelated astronomy notes"),
        ],
        suggest_merge=True,
    )
    assert isinstance(warnings, list)
    assert monitor.detect_near_duplicates("alice", memories=[fresh], suggest_merge=False) == []

    coverage = monitor.analyze_coverage("alice")
    assert coverage.topic_distribution.get("tea", 0) >= 1
    assert coverage.type_distribution["fact"] >= 1
    assert coverage.recommendations
    empty = monitor.analyze_coverage("nobody")
    assert empty.topic_distribution == {} and empty.recommendations

    missing = _memory(
        id="missing",
        text="short",
        created_at=now - timedelta(days=400),
        updated_at=now - timedelta(days=400),
        access_count=0,
        importance=1.0,
        tags=[],
        metadata={},
    )
    monitor.qdrant.payloads = [missing.model_dump(mode="json")]
    missing_health = monitor.calculate_health_score(
        "alice", include_stale_detection=False, include_duplicate_detection=False
    )
    assert missing_health.stale_count == 0
    assert missing_health.duplicate_clusters == 0

    monitor.qdrant.payloads = []
    empty_health = monitor.calculate_health_score("nobody")
    assert empty_health.total_memories == 0
    assert empty_health.overall_score == 0.0
    assert empty_health.recommendations == [
        "No memories found. Start adding memories to build your knowledge base."
    ]


def test_memory_quality_monitor_health_duplicates_coverage_and_store_status():
    monitor = MemoryQualityMonitor()
    now = datetime.now(timezone.utc)
    good = monitor.assess_memory_health(
        memory_id="good",
        text="Alice prefers green tea every morning before work and records notes.",
        confidence=0.9,
        importance=8.0,
        created_at=now - timedelta(days=2),
        updated_at=now - timedelta(days=1),
        tags=["tea", "routine", "health"],
        metadata={"source": "chat", "verified": True, "topic": "preferences"},
    )
    assert good.overall_score >= 60
    assert QualityIssue.STALE not in good.issues
    bad = monitor.assess_memory_health(
        memory_id="bad",
        text="short",
        confidence=0.1,
        importance=1.0,
        created_at=now - timedelta(days=120),
        updated_at=now - timedelta(days=120),
        tags=[],
        metadata={},
    )
    assert bad.is_stale is True
    assert QualityIssue.STALE in bad.issues
    assert QualityIssue.LOW_CONFIDENCE in bad.issues
    assert QualityIssue.LOW_IMPORTANCE in bad.issues
    assert QualityIssue.INCOMPLETE in bad.issues
    assert QualityIssue.ORPHANED in bad.issues
    assert bad.calculate_overall_score() == bad.overall_score
    assert monitor._assess_freshness(-1.0) == 100.0
    assert monitor._assess_clarity("This is a clear sentence. It has punctuation! Yes?") > 80

    memories = [
        {"id": "1", "text": "Alice likes tea"},
        {"id": "2", "text": "Alice likes tea daily"},
        {"id": "3", "text": "Unrelated astronomy note"},
    ]
    clusters = monitor.detect_duplicate_clusters(
        memories,
        {
            ("1", "2"): 0.92,
            ("1", "3"): 0.1,
            ("2", "3"): 0.2,
        },
    )
    assert len(clusters) == 1
    assert set(clusters[0].memory_ids) == {"1", "2"}
    assert clusters[0].suggested_action == "merge"

    coverage = monitor.analyze_topic_coverage(
        [
            {
                "id": "1",
                "text": "green tea morning routine",
                "tags": ["tea", "routine"],
                "confidence": 0.9,
                "updated_at": now - timedelta(days=1),
            },
            {
                "id": "2",
                "text": "tea tasting notes",
                "tags": ["tea"],
                "confidence": 0.8,
                "updated_at": now - timedelta(days=2),
            },
        ],
        topics=["tea", "missing"],
    )
    assert len(coverage) == 1 and coverage[0].topic == "tea"
    assert coverage[0].memory_count == 2
    assert "green" in coverage[0].keywords or "tasting" in coverage[0].keywords

    empty_store = monitor.assess_memory_store_health("alice", [], [], [])
    assert empty_store.overall_health_score == 0.0
    assert empty_store.health_status == HealthStatus.CRITICAL

    topic = TopicCoverage(
        topic="tea",
        memory_count=2,
        avg_quality=80.0,
        avg_recency=1.0,
        keywords=["tea"],
        coverage_score=75.0,
    )
    dup = DuplicateCluster(
        cluster_id="c1",
        memory_ids=["b", "c"],
        similarity_score=0.9,
        suggested_action="merge",
    )
    scores = [
        MemoryHealthScore(
            memory_id="b",
            overall_score=30.0,
            completeness_score=30.0,
            clarity_score=30.0,
            freshness_score=30.0,
            confidence_score=30.0,
            importance_score=30.0,
            is_stale=True,
            issues=[QualityIssue.STALE, QualityIssue.LOW_CONFIDENCE],
        ),
        good,
    ]
    store = monitor.assess_memory_store_health("alice", scores, [dup], [topic])
    assert store.total_memories == 2
    assert store.stale_memories == 1
    assert store.healthy_memories >= 1
    assert store.problematic_memories >= 1
    assert store.issues_by_type["stale"] == 1
    assert store.recommendations
    assert store.health_status in set(HealthStatus)


def test_tiered_storage_manager_tiers_demotion_promotion_stats_and_errors():
    now = datetime.now(timezone.utc)
    calls = []

    class _Client:
        llm = None

        def __init__(self, memories):
            self.memories = memories
            self.fail = False

        def get_memories(self, user_id, limit=100000):
            if self.fail:
                raise RuntimeError("backend down")
            return [item for item in self.memories if item.user_id == user_id]

        def update_memory(self, **kwargs):
            calls.append(kwargs)
            return next(
                (item for item in self.memories if item.id == kwargs["memory_id"]), None
            )

    hot = _memory(id="hot", metadata={"storage_tier": "hot", "last_accessed": now.isoformat()})
    warm_old = _memory(
        id="warm-old",
        metadata={
            "storage_tier": "hot",
            "last_accessed": (now - timedelta(days=150)).isoformat(),
        },
    )
    frozen = _memory(
        id="frozen",
        metadata={"storage_tier": "frozen", "last_accessed": now.isoformat()},
        updated_at=now,
        importance=1.0,
        access_count=0,
    )
    long_text = (
        "Alice enjoys tea. She visits the cafe daily. " * 30
    )
    long_memory = _memory(
        id="long",
        text=long_text,
        metadata={
            "storage_tier": "hot",
            "last_accessed": (now - timedelta(days=150)).isoformat(),
        },
    )
    client = _Client([hot, warm_old, frozen, long_memory])
    manager = TieredStorageManager(client)
    manager.configure_tiers(hot_days=10, warm_days=20, cold_days=30)
    assert manager.get_tier(hot) == StorageTier.HOT
    assert manager.get_tier(frozen) == StorageTier.FROZEN
    assert manager.get_tier(warm_old) == StorageTier.HOT

    stats = manager.migrate_tiers("alice")
    assert stats.errors == []
    assert stats.promoted >= 1  # frozen metadata with recent access promotes
    assert stats.cold_to_frozen >= 1  # oldest hot memories demote instead of string-compare bug
    assert calls
    assert manager.restore_memory("anything") is None
    assert manager.restore_memory("missing") is None

    tier_stats = manager.get_tier_stats("alice")
    assert sum(item.memory_count for item in tier_stats.values()) == 4
    assert any(item.storage_bytes > 0 for item in tier_stats.values())
    compressed = manager._compressed_store["long"]
    assert compressed.tier == StorageTier.FROZEN
    assert compressed.compressed_length < compressed.original_length
    # Demotion must not destroy stored source text before durable restore exists.
    assert all("text" not in call or call.get("text") is None for call in calls)
    assert long_memory.text == long_text
    assert manager._compress_warm(_memory(id="short", text="short text")) == "short text"
    assert manager._compress_warm(_memory(id="long", text="x" * 700)).endswith("...")

    class _BrokenLLM:
        def generate(self, *args, **kwargs):
            raise RuntimeError("llm down")

    client.llm = _BrokenLLM()
    compressed_cold = manager._compress_cold(_memory(id="c", text="one. two. three. four."))
    assert compressed_cold.startswith("one. two.")
    assert manager._compress_frozen(_memory(id="f", text="hello world")) == (
        "[MemoryType.FACT] hello world..."
    )

    client.fail = True
    failed = manager.migrate_tiers("alice")
    assert failed.errors and "backend down" in failed.errors[0]


def test_memory_operations_clone_templates_filters_updates_archival_and_gc():
    from hippocampai.pipeline.memory_operations import (
        ArchivalPolicy,
        ArchivalReason,
        BatchUpdateFilter,
        BatchUpdateOperation,
        CloneOptions,
        GarbageCollectionConfig,
        GarbageCollectionPolicy,
        MaintenanceAction,
        MaintenanceSchedule,
        MemoryOperations,
    )

    ops = MemoryOperations()
    now = datetime.now(timezone.utc)
    source = {
        "id": "source-1",
        "text": "Alice likes tea",
        "user_id": "alice",
        "session_id": "s1",
        "type": "fact",
        "importance": 6.0,
        "confidence": 0.8,
        "tags": ["tea", "old"],
        "metadata": {"source": "chat"},
        "created_at": (now - timedelta(days=100)).isoformat(),
        "updated_at": (now - timedelta(days=100)).isoformat(),
    }
    clone = ops.clone_memory(
        source,
        CloneOptions(
            preserve_timestamps=True,
            new_user_id="bob",
            new_session_id="s2",
            metadata_overrides={"cloned": True},
            tag_additions=["new"],
            tag_removals=["old"],
        ),
    )
    assert clone["id"] != source["id"]
    assert clone["user_id"] == "bob" and clone["session_id"] == "s2"
    assert clone["metadata"]["source"] == "chat"
    assert clone["metadata"]["cloned"] is True
    assert set(clone["tags"]) == {"tea", "new"}
    preserved = ops.clone_memory(
        source,
        CloneOptions(
            preserve_id=True,
            preserve_timestamps=True,
            preserve_metadata=False,
            preserve_tags=False,
            tag_additions=["only"],
            metadata_overrides={"k": "v"},
        ),
    )
    assert preserved["id"] == "source-1"
    assert preserved["tags"] == ["only"]
    assert preserved["metadata"]["k"] == "v"
    assert preserved["created_at"] == datetime.fromisoformat(source["created_at"])

    template = ops.create_template_memory(
        "greeting",
        "Hello {name}, you like {thing}",
        default_importance=4.0,
        default_confidence=0.6,
        default_type="preference",
        default_tags=["greeting"],
        metadata={"version": 1},
    )
    instantiated = ops.instantiate_template(
        template,
        {"name": "Alice", "thing": "tea"},
        "alice",
        session_id="s3",
        overrides={"importance": 9.0, "metadata": {"extra": True}},
    )
    assert instantiated["text"] == "Hello Alice, you like tea"
    assert instantiated["importance"] == 9.0
    assert instantiated["metadata"]["version"] == 1
    assert instantiated["metadata"]["extra"] is True

    criteria = BatchUpdateFilter(
        user_ids=["alice"],
        session_ids=["s1"],
        memory_types=["fact"],
        tags_include=["tea", "old"],
        tags_exclude=["keep-out"],
        importance_min=1.0,
        importance_max=8.0,
        confidence_min=0.1,
        confidence_max=0.9,
        created_after=now - timedelta(days=200),
        created_before=now,
        updated_after=now - timedelta(days=200),
        updated_before=now,
        metadata_filters={"source": "chat"},
    )
    assert ops.matches_filter(source, criteria) is True
    assert ops.matches_filter({**source, "user_id": "other"}, criteria) is False
    assert ops.matches_filter({**source, "tags": ["tea"]}, criteria) is False
    assert ops.matches_filter({**source, "tags": ["tea", "old", "keep-out"]}, criteria) is False
    assert ops.matches_filter({**source, "importance": 9.0}, criteria) is False
    assert ops.matches_filter({**source, "confidence": 0.05}, criteria) is False
    assert ops.matches_filter({**source, "metadata": {"source": "web"}}, criteria) is False
    assert ops._parse_datetime(None) is None
    assert ops._parse_datetime("2026-01-01T00:00:00Z").tzinfo is not None

    updated = ops.batch_update(
        [source, {**source, "id": "skip", "user_id": "other"}],
        criteria,
        BatchUpdateOperation(
            set_importance=12.0,
            set_confidence=0.95,
            add_tags=["updated"],
            remove_tags=["old"],
            set_metadata={"processed": True},
            remove_metadata_keys=["missing"],
            archive=True,
            archive_reason=ArchivalReason.MANUAL,
        ),
    )
    assert updated.total_matched == 1 and updated.total_updated == 1
    assert updated.total_archived == 1
    assert source["importance"] == 10.0 and source["confidence"] == 0.95
    assert "updated" in source["tags"] and "old" not in source["tags"]
    assert source["archived"] is True and source["archive_reason"] == "manual"
    adjusted = ops.batch_update(
        [source],
        criteria.model_copy(
            update={
                "tags_include": ["updated"],
                "importance_max": 10.0,
                "confidence_max": 1.0,
                "updated_before": now + timedelta(minutes=5),
            }
        ),
        BatchUpdateOperation(adjust_importance=-2.0, adjust_confidence=-0.2),
    )
    assert adjusted.total_updated == 1
    assert source["importance"] == 8.0

    schedule = MaintenanceSchedule(
        action=MaintenanceAction.CLEANUP_TAGS,
        interval_hours=24,
        next_run=now - timedelta(hours=1),
    )
    assert ops.schedule_maintenance(schedule) is schedule
    disabled_schedule = MaintenanceSchedule(
        action=MaintenanceAction.VALIDATE_INTEGRITY,
        interval_hours=24,
        next_run=now - timedelta(hours=1),
        enabled=False,
    )
    ops.schedule_maintenance(disabled_schedule)
    assert schedule in ops.check_maintenance_due()
    assert disabled_schedule not in ops.check_maintenance_due()

    dry_policy = ops.create_archival_policy(
        ArchivalPolicy(
            name="dry",
            low_importance_threshold=5.0,
            archive_reason=ArchivalReason.LOW_IMPORTANCE,
            dry_run=True,
        )
    )
    assert dry_policy.policy_id in ops.archival_policies
    candidate = {
        "id": "cand-1",
        "user_id": "alice",
        "session_id": "s1",
        "type": "fact",
        "importance": 2.0,
        "confidence": 0.2,
        "tags": [],
        "metadata": {},
        "access_count": 0,
        "created_at": now - timedelta(days=100),
        "updated_at": now - timedelta(days=100),
    }
    dry_result = ops.apply_archival_policies([dict(candidate)], policies=[dry_policy])
    assert dry_result.total_matched == 1 and dry_result.total_archived == 0
    live_policy = ops.create_archival_policy(
        ArchivalPolicy(name="live", stale_threshold_days=10, dry_run=False)
    )
    live_candidate = dict(candidate)
    live_result = ops.apply_archival_policies([live_candidate], policies=[live_policy])
    assert live_result.total_archived == 1
    assert live_candidate["archived"] is True

    gc_config = GarbageCollectionConfig(
        policy=GarbageCollectionPolicy.AGGRESSIVE,
        min_age_days=30,
        max_memories_per_run=10,
        preserve_tags=["keep"],
        dry_run=False,
    )
    gc_memories = [
        dict(candidate, id="gc1"),
        dict(candidate, id="gc2", tags=["keep"]),
        dict(candidate, id="gc3", type="preference"),
        dict(candidate, id="gc4", archived=True),
        {
            "id": "gc5",
            "user_id": "alice",
            "type": "fact",
            "importance": 1.0,
            "confidence": 0.1,
            "access_count": 0,
            "tags": [],
            "text": "delete me",
            "created_at": (now - timedelta(days=100)).isoformat(),
        },
    ]
    gc_result = ops.garbage_collect(gc_memories, gc_config)
    assert gc_result.total_collected >= 1
    assert "gc1" in gc_result.collected_memory_ids
    assert "gc2" not in gc_result.collected_memory_ids
    assert "gc3" not in gc_result.collected_memory_ids
    assert any(item.get("deleted") for item in gc_memories)
    dry_gc = ops.garbage_collect(
        [dict(candidate, id="gcd", text="x", importance=1.5)],
        GarbageCollectionConfig(
            policy=GarbageCollectionPolicy.CONSERVATIVE,
            min_age_days=30,
            dry_run=True,
        ),
    )
    assert dry_gc.dry_run is True
    assert dry_gc.total_collected == 1
