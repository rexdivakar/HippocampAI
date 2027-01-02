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
        memory.metadata = kwargs["metadata"]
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
    assert (stats.hot_to_warm, stats.warm_to_cold) == (1, 1)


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
