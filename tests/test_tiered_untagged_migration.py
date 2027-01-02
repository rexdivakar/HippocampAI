"""Tier migration for memories that have never been migrated before."""

from datetime import datetime, timedelta, timezone
from typing import Any

from hippocampai.models.memory import Memory
from hippocampai.tiered.manager import TieredStorageManager
from hippocampai.tiered.models import StorageTier


class _Client:
    llm = None

    def __init__(self, memories: list[Memory]) -> None:
        self.memories = {m.id: m for m in memories}
        self.calls: list[dict[str, Any]] = []

    def get_memories(self, user_id: str, limit: int = 100000) -> list[Memory]:
        return [m for m in self.memories.values() if m.user_id == user_id]

    def update_memory(self, **kwargs: Any) -> Memory:
        self.calls.append(kwargs)
        memory = self.memories[kwargs["memory_id"]]
        memory.metadata = {**memory.metadata, **kwargs["metadata"]}  # merges, like the client
        return memory


def _memory(memory_id: str, days_old: int, **extra: Any) -> Memory:
    when = datetime.now(timezone.utc) - timedelta(days=days_old)
    return Memory(
        id=memory_id,
        text=f"memory {memory_id} " * 5,
        user_id="alice",
        type="fact",
        importance=extra.pop("importance", 5.0),
        created_at=when,
        updated_at=when,
        **extra,
    )


def _tier(client: _Client, memory_id: str) -> Any:
    return client.memories[memory_id].metadata.get("storage_tier")


def test_old_untagged_memory_is_demoted() -> None:
    client = _Client([_memory("old", days_old=500)])

    stats = TieredStorageManager(client).migrate_tiers("alice")

    assert stats.errors == []
    assert stats.cold_to_frozen == 1
    assert _tier(client, "old") == StorageTier.FROZEN.value


def test_each_untagged_memory_lands_in_its_tier() -> None:
    client = _Client(
        [
            _memory("fresh", days_old=1),
            _memory("warm", days_old=60),
            _memory("cold", days_old=200),
        ]
    )

    stats = TieredStorageManager(client).migrate_tiers("alice")

    assert stats.errors == []
    assert _tier(client, "fresh") is None  # still hot, nothing to write
    assert _tier(client, "warm") == StorageTier.WARM.value
    assert _tier(client, "cold") == StorageTier.COLD.value
    # Each boundary crossed is counted: both moves leave hot, one also passes warm.
    assert (stats.hot_to_warm, stats.warm_to_cold, stats.cold_to_frozen) == (2, 1, 0)


def test_untagged_memory_inside_its_retention_bonus_is_not_counted_as_promoted() -> None:
    # 40 days old is past hot_to_warm (30), but importance 5 gives 15 bonus days,
    # so it should simply stay hot, not be "promoted" from a tier it never had.
    client = _Client([_memory("mid", days_old=40)])

    stats = TieredStorageManager(client).migrate_tiers("alice")

    assert stats.promoted == 0
    assert client.calls == []


def test_second_run_does_not_move_a_memory_again() -> None:
    client = _Client([_memory("old", days_old=500)])
    manager = TieredStorageManager(client)

    manager.migrate_tiers("alice")
    second = manager.migrate_tiers("alice")

    assert (second.cold_to_frozen, second.promoted) == (0, 0)
    assert len(client.calls) == 1


def test_one_bad_memory_does_not_stop_the_others() -> None:
    bad = _memory("bad", days_old=500, metadata={"storage_tier": "archived"})
    client = _Client([bad, _memory("old", days_old=500)])

    stats = TieredStorageManager(client).migrate_tiers("alice")

    assert any("bad" in err for err in stats.errors)
    assert not any(err.startswith("Migration failed") for err in stats.errors)
    assert _tier(client, "old") == StorageTier.FROZEN.value


def test_naive_last_accessed_timestamp_is_read_as_utc() -> None:
    naive = (datetime.now(timezone.utc) - timedelta(days=500)).replace(tzinfo=None)
    client = _Client([_memory("old", days_old=500, metadata={"last_accessed": naive.isoformat()})])

    stats = TieredStorageManager(client).migrate_tiers("alice")

    assert stats.errors == []
    assert _tier(client, "old") == StorageTier.FROZEN.value


def test_recent_access_on_the_stored_record_keeps_a_memory_hot() -> None:
    # track_memory_access() writes last_accessed_at on the stored payload,
    # which the Memory model returned by get_memories() doesn't carry.
    memory = _memory("used", days_old=500)
    client = _Client([memory])
    now = datetime.now(timezone.utc).isoformat()

    class _Store:
        def get(self, collection: str, memory_id: str) -> dict[str, Any]:
            return {"payload": {"id": memory_id, "last_accessed_at": now}}

    class _Config:
        collection_facts = "facts"
        collection_prefs = "prefs"

    client.qdrant = _Store()  # type: ignore[attr-defined]
    client.config = _Config()  # type: ignore[attr-defined]

    stats = TieredStorageManager(client).migrate_tiers("alice")

    assert stats.errors == []
    assert client.calls == []
    assert stats.cold_to_frozen == 0


def test_failed_update_is_an_error_not_a_demotion() -> None:
    client = _Client([_memory("old", days_old=500)])
    client.update_memory = lambda **kwargs: None  # type: ignore[method-assign]

    stats = TieredStorageManager(client).migrate_tiers("alice")

    assert (stats.hot_to_warm, stats.warm_to_cold, stats.cold_to_frozen) == (0, 0, 0)
    assert any("old" in err for err in stats.errors)


def test_hot_to_frozen_counts_every_boundary() -> None:
    client = _Client([_memory("old", days_old=500)])

    stats = TieredStorageManager(client).migrate_tiers("alice")

    assert (stats.hot_to_warm, stats.warm_to_cold, stats.cold_to_frozen) == (1, 1, 1)


def test_only_tier_keys_are_written_and_errors_raise() -> None:
    client = _Client([_memory("old", days_old=500, metadata={"source": "chat"})])

    TieredStorageManager(client).migrate_tiers("alice")

    (call,) = client.calls
    assert call["raise_on_error"] is True
    assert "source" not in call["metadata"]  # stale copy isn't written back
    assert call["metadata"]["storage_tier"] == StorageTier.FROZEN.value


def test_existing_original_length_is_kept() -> None:
    memory = _memory(
        "shortened",
        days_old=500,
        metadata={"compression_level": "moderate", "original_length": 900},
    )
    client = _Client([memory])
    manager = TieredStorageManager(client)

    manager.migrate_tiers("alice")

    assert client.memories["shortened"].metadata["original_length"] == 900
    assert "original_length" not in client.calls[0]["metadata"]
    assert manager._compressed_store["shortened"].original_length == 900


def test_old_untagged_memory_is_physically_hot_until_migrated() -> None:
    memory = _memory("old", days_old=200)
    client = _Client([memory])
    manager = TieredStorageManager(client)
    text_before = memory.text
    # The age estimate puts it in a cold tier, but nothing was stored yet.
    estimated_tier = manager.get_tier(memory)
    assert estimated_tier != StorageTier.HOT
    assert manager._stored_tier(memory) == StorageTier.HOT

    before = manager.get_tier_stats("alice")
    assert before[estimated_tier].memory_count == 1
    assert before[estimated_tier].estimated_count == 1
    assert before[estimated_tier].stored_count == 0

    stats = manager.migrate_tiers("alice")
    assert stats.errors == []

    after = manager.get_tier_stats("alice")
    target = StorageTier(_tier(client, "old"))
    assert after[target].stored_count == 1
    assert after[target].estimated_count == 0
    # Tier assignment only: the original text and its size stay as they were.
    assert client.memories["old"].text == text_before
    assert after[target].storage_bytes == len(text_before.encode())
