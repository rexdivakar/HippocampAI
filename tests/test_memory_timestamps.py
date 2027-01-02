"""Memory timestamps must always be timezone-aware so expiry checks never raise."""

from datetime import datetime, timedelta, timezone

from hippocampai.models.memory import Memory, MemoryType


def test_naive_expires_at_is_treated_as_utc() -> None:
    memory = Memory(
        text="x",
        user_id="u",
        type=MemoryType.FACT,
        expires_at=datetime(2020, 1, 1),
    )

    assert memory.expires_at == datetime(2020, 1, 1, tzinfo=timezone.utc)
    # Used to raise "can't compare offset-naive and offset-aware datetimes".
    assert memory.is_expired() is True


def test_naive_future_expires_at_is_not_expired() -> None:
    future = (datetime.now(timezone.utc) + timedelta(days=1)).replace(tzinfo=None)
    memory = Memory(text="x", user_id="u", type=MemoryType.FACT, expires_at=future)

    assert memory.is_expired() is False


def test_stored_payload_without_offsets_loads_as_utc() -> None:
    """A payload written from a naive datetime (no offset in the string) reloads as UTC."""
    memory = Memory.model_validate(
        {
            "text": "x",
            "user_id": "u",
            "type": "fact",
            "created_at": "2026-01-01T00:00:00",
            "updated_at": "2026-01-02T00:00:00",
            "expires_at": "2026-02-01T00:00:00",
        }
    )

    assert memory.created_at.tzinfo is not None
    assert memory.updated_at.tzinfo is not None
    assert memory.expires_at == datetime(2026, 2, 1, tzinfo=timezone.utc)


def test_aware_timestamps_are_left_unchanged() -> None:
    ist = timezone(timedelta(hours=5, minutes=30))
    created = datetime(2026, 1, 1, 9, 0, tzinfo=ist)
    memory = Memory(text="x", user_id="u", type=MemoryType.FACT, created_at=created)

    assert memory.created_at == created
    assert memory.created_at.utcoffset() == timedelta(hours=5, minutes=30)
