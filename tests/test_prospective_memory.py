"""Tests for prospective memory (remembering to remember)."""

from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import patch

import pytest

from hippocampai.prospective.prospective_memory import (
    ProspectiveIntent,
    ProspectiveMemoryManager,
    ProspectiveStatus,
    ProspectiveTriggerType,
    RecurrencePattern,
)


@pytest.fixture
def manager() -> ProspectiveMemoryManager:
    return ProspectiveMemoryManager(max_intents_per_user=10)


# ---------- CRUD ----------


class TestCreateIntent:
    def test_create_basic(self, manager: ProspectiveMemoryManager) -> None:
        intent = manager.create_intent(
            user_id="u1",
            intent_text="Follow up with John",
            trigger_type=ProspectiveTriggerType.EVENT_BASED,
            context_keywords=["john", "follow up"],
        )
        assert intent.status == ProspectiveStatus.PENDING
        assert intent.user_id == "u1"
        assert "john" in intent.context_keywords

    def test_create_time_based(self, manager: ProspectiveMemoryManager) -> None:
        future = datetime.now(timezone.utc) + timedelta(hours=1)
        intent = manager.create_intent(
            user_id="u1",
            intent_text="Remind me at 3pm",
            trigger_type=ProspectiveTriggerType.TIME_BASED,
            trigger_at=future,
        )
        assert intent.trigger_type == ProspectiveTriggerType.TIME_BASED
        assert intent.trigger_at == future

    def test_max_intents_enforced(self, manager: ProspectiveMemoryManager) -> None:
        for i in range(12):
            manager.create_intent(user_id="u1", intent_text=f"Intent {i}")
        assert len(manager.list_intents("u1")) == 10

    def test_create_from_natural_language(self, manager: ProspectiveMemoryManager) -> None:
        intent = manager.create_intent_from_natural_language(
            user_id="u1",
            text="When the user mentions budget, bring up Q3 cost overrun",
        )
        assert intent.trigger_type == ProspectiveTriggerType.EVENT_BASED
        assert len(intent.context_keywords) > 0


class TestGetListIntents:
    def test_get_intent(self, manager: ProspectiveMemoryManager) -> None:
        intent = manager.create_intent(user_id="u1", intent_text="test")
        fetched = manager.get_intent(intent.id)
        assert fetched is not None
        assert fetched.id == intent.id

    def test_get_nonexistent(self, manager: ProspectiveMemoryManager) -> None:
        assert manager.get_intent("nonexistent") is None

    def test_list_intents_all(self, manager: ProspectiveMemoryManager) -> None:
        manager.create_intent(user_id="u1", intent_text="a")
        manager.create_intent(user_id="u1", intent_text="b")
        manager.create_intent(user_id="u2", intent_text="c")
        assert len(manager.list_intents("u1")) == 2
        assert len(manager.list_intents("u2")) == 1

    def test_list_intents_filtered(self, manager: ProspectiveMemoryManager) -> None:
        manager.create_intent(user_id="u1", intent_text="a")
        i2 = manager.create_intent(user_id="u1", intent_text="b")
        manager.cancel_intent(i2.id, "u1")
        assert len(manager.list_intents("u1", status=ProspectiveStatus.PENDING)) == 1
        assert len(manager.list_intents("u1", status=ProspectiveStatus.CANCELLED)) == 1


class TestCancelComplete:
    def test_cancel(self, manager: ProspectiveMemoryManager) -> None:
        intent = manager.create_intent(user_id="u1", intent_text="test")
        cancelled = manager.cancel_intent(intent.id, "u1")
        assert cancelled is not None
        assert cancelled.status == ProspectiveStatus.CANCELLED

    def test_cancel_wrong_user(self, manager: ProspectiveMemoryManager) -> None:
        intent = manager.create_intent(user_id="u1", intent_text="test")
        assert manager.cancel_intent(intent.id, "u2") is None

    def test_complete(self, manager: ProspectiveMemoryManager) -> None:
        intent = manager.create_intent(user_id="u1", intent_text="test")
        completed = manager.complete_intent(intent.id, "u1")
        assert completed is not None
        assert completed.status == ProspectiveStatus.COMPLETED
        assert completed.completed_at is not None

    def test_cannot_cancel_completed(self, manager: ProspectiveMemoryManager) -> None:
        intent = manager.create_intent(user_id="u1", intent_text="test")
        manager.complete_intent(intent.id, "u1")
        assert manager.cancel_intent(intent.id, "u1") is None


# ---------- Evaluation ----------


class TestEvaluateContext:
    def test_keyword_match(self, manager: ProspectiveMemoryManager) -> None:
        manager.create_intent(
            user_id="u1",
            intent_text="Bring up Q3 cost overrun",
            trigger_type=ProspectiveTriggerType.EVENT_BASED,
            context_keywords=["budget"],
            priority=8,
        )
        triggered = manager.evaluate_context("u1", "What's our budget status?")
        assert len(triggered) == 1
        assert triggered[0].status == ProspectiveStatus.TRIGGERED
        assert triggered[0].trigger_count == 1

    def test_no_match(self, manager: ProspectiveMemoryManager) -> None:
        manager.create_intent(
            user_id="u1",
            intent_text="Bring up Q3 cost overrun",
            trigger_type=ProspectiveTriggerType.EVENT_BASED,
            context_keywords=["budget"],
        )
        triggered = manager.evaluate_context("u1", "Tell me about the weather")
        assert len(triggered) == 0

    def test_regex_match(self, manager: ProspectiveMemoryManager) -> None:
        manager.create_intent(
            user_id="u1",
            intent_text="Flag security issues",
            trigger_type=ProspectiveTriggerType.EVENT_BASED,
            context_pattern=r"security|vulnerability|CVE-\d+",
        )
        triggered = manager.evaluate_context("u1", "There is a new CVE-2024-1234")
        assert len(triggered) == 1

    def test_embedding_match(self, manager: ProspectiveMemoryManager) -> None:
        manager.create_intent(
            user_id="u1",
            intent_text="Similar topic",
            trigger_type=ProspectiveTriggerType.EVENT_BASED,
            context_embedding=[1.0, 0.0, 0.0],
            similarity_threshold=0.9,
        )
        # Very similar embedding
        triggered = manager.evaluate_context("u1", "anything", context_embedding=[0.99, 0.1, 0.0])
        assert len(triggered) == 1

    def test_embedding_no_match(self, manager: ProspectiveMemoryManager) -> None:
        manager.create_intent(
            user_id="u1",
            intent_text="Similar topic",
            trigger_type=ProspectiveTriggerType.EVENT_BASED,
            context_embedding=[1.0, 0.0, 0.0],
            similarity_threshold=0.9,
        )
        # Orthogonal embedding
        triggered = manager.evaluate_context("u1", "anything", context_embedding=[0.0, 1.0, 0.0])
        assert len(triggered) == 0

    def test_priority_ordering(self, manager: ProspectiveMemoryManager) -> None:
        manager.create_intent(
            user_id="u1",
            intent_text="Low priority",
            trigger_type=ProspectiveTriggerType.EVENT_BASED,
            context_keywords=["test"],
            priority=2,
        )
        manager.create_intent(
            user_id="u1",
            intent_text="High priority",
            trigger_type=ProspectiveTriggerType.EVENT_BASED,
            context_keywords=["test"],
            priority=9,
        )
        triggered = manager.evaluate_context("u1", "test query")
        assert len(triggered) == 2
        assert triggered[0].priority > triggered[1].priority

    def test_already_triggered_not_reevaluated(self, manager: ProspectiveMemoryManager) -> None:
        manager.create_intent(
            user_id="u1",
            intent_text="Once only",
            trigger_type=ProspectiveTriggerType.EVENT_BASED,
            context_keywords=["fire"],
        )
        triggered1 = manager.evaluate_context("u1", "fire!")
        assert len(triggered1) == 1
        # Second evaluation should not retrigger (already TRIGGERED)
        triggered2 = manager.evaluate_context("u1", "fire again!")
        assert len(triggered2) == 0


class TestEvaluateTimeTriggers:
    def test_past_trigger_fires(self, manager: ProspectiveMemoryManager) -> None:
        past = datetime.now(timezone.utc) - timedelta(minutes=5)
        manager.create_intent(
            user_id="u1",
            intent_text="Should fire",
            trigger_type=ProspectiveTriggerType.TIME_BASED,
            trigger_at=past,
        )
        triggered = manager.evaluate_time_triggers()
        assert len(triggered) == 1

    def test_future_trigger_does_not_fire(self, manager: ProspectiveMemoryManager) -> None:
        future = datetime.now(timezone.utc) + timedelta(hours=1)
        manager.create_intent(
            user_id="u1",
            intent_text="Should not fire",
            trigger_type=ProspectiveTriggerType.TIME_BASED,
            trigger_at=future,
        )
        triggered = manager.evaluate_time_triggers()
        assert len(triggered) == 0

    def test_expired_window_skipped(self, manager: ProspectiveMemoryManager) -> None:
        past = datetime.now(timezone.utc) - timedelta(hours=2)
        window_end = datetime.now(timezone.utc) - timedelta(hours=1)
        manager.create_intent(
            user_id="u1",
            intent_text="Window expired",
            trigger_type=ProspectiveTriggerType.TIME_BASED,
            trigger_at=past,
            time_window_end=window_end,
        )
        triggered = manager.evaluate_time_triggers()
        assert len(triggered) == 0


# ---------- Recurrence ----------


class TestRecurrence:
    def test_recurring_resets_to_pending(self, manager: ProspectiveMemoryManager) -> None:
        past = datetime.now(timezone.utc) - timedelta(minutes=5)
        intent = manager.create_intent(
            user_id="u1",
            intent_text="Daily standup",
            trigger_type=ProspectiveTriggerType.TIME_BASED,
            trigger_at=past,
            recurrence=RecurrencePattern.DAILY,
        )
        triggered = manager.evaluate_time_triggers()
        assert len(triggered) == 1
        # After triggering, recurring intent should be PENDING again
        assert intent.status == ProspectiveStatus.PENDING
        assert intent.trigger_at is not None
        assert intent.trigger_at > datetime.now(timezone.utc)

    def test_remaining_occurrences_decremented(self, manager: ProspectiveMemoryManager) -> None:
        past = datetime.now(timezone.utc) - timedelta(minutes=5)
        intent = manager.create_intent(
            user_id="u1",
            intent_text="Limited repeat",
            trigger_type=ProspectiveTriggerType.TIME_BASED,
            trigger_at=past,
            recurrence=RecurrencePattern.DAILY,
            remaining_occurrences=1,
        )
        triggered = manager.evaluate_time_triggers()
        assert len(triggered) == 1
        # Last occurrence should remain TRIGGERED (not reset)
        assert intent.status == ProspectiveStatus.TRIGGERED

    def test_daily_keeps_its_scheduled_time_when_fired_late(
        self, manager: ProspectiveMemoryManager
    ) -> None:
        scheduled = datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc)
        intent = manager.create_intent(
            user_id="u1",
            intent_text="Daily standup",
            trigger_type=ProspectiveTriggerType.TIME_BASED,
            trigger_at=scheduled,
            recurrence=RecurrencePattern.DAILY,
        )
        # The background loop polls, so the fire lands a little after 09:00.
        with patch("hippocampai.prospective.prospective_memory.datetime") as clock:
            clock.now.return_value = scheduled + timedelta(seconds=45)
            assert manager.evaluate_time_triggers() == [intent]
        assert intent.trigger_at == scheduled + timedelta(days=1)

    def test_recurring_skips_missed_slots_but_keeps_time_of_day(
        self, manager: ProspectiveMemoryManager
    ) -> None:
        scheduled = datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc)
        intent = manager.create_intent(
            user_id="u1",
            intent_text="Daily standup",
            trigger_type=ProspectiveTriggerType.TIME_BASED,
            trigger_at=scheduled,
            recurrence=RecurrencePattern.DAILY,
        )
        # Worker was down for a few days and comes back at 14:00 on Jan 4.
        with patch("hippocampai.prospective.prospective_memory.datetime") as clock:
            clock.now.return_value = datetime(2026, 1, 4, 14, 0, tzinfo=timezone.utc)
            assert manager.evaluate_time_triggers() == [intent]
        assert intent.trigger_at == datetime(2026, 1, 5, 9, 0, tzinfo=timezone.utc)

    @pytest.mark.parametrize(
        ("scheduled", "expected"),
        [
            (
                datetime(2026, 1, 15, 9, 0, tzinfo=timezone.utc),
                datetime(2026, 2, 15, 9, 0, tzinfo=timezone.utc),
            ),
            (
                datetime(2026, 1, 31, 9, 0, tzinfo=timezone.utc),
                datetime(2026, 2, 28, 9, 0, tzinfo=timezone.utc),
            ),
            (
                datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc),
                datetime(2027, 1, 1, 9, 0, tzinfo=timezone.utc),
            ),
        ],
    )
    def test_monthly_moves_by_calendar_month(
        self, manager: ProspectiveMemoryManager, scheduled: datetime, expected: datetime
    ) -> None:
        intent = manager.create_intent(
            user_id="u1",
            intent_text="Pay rent",
            trigger_type=ProspectiveTriggerType.TIME_BASED,
            trigger_at=scheduled,
            recurrence=RecurrencePattern.MONTHLY,
        )
        with patch("hippocampai.prospective.prospective_memory.datetime") as clock:
            clock.now.return_value = scheduled
            assert manager.evaluate_time_triggers() == [intent]
        assert intent.trigger_at == expected

    def test_monthly_returns_to_its_day_after_a_short_month(
        self, manager: ProspectiveMemoryManager
    ) -> None:
        scheduled = datetime(2026, 1, 31, 9, 0, tzinfo=timezone.utc)
        intent = manager.create_intent(
            user_id="u1",
            intent_text="Month-end report",
            trigger_type=ProspectiveTriggerType.TIME_BASED,
            trigger_at=scheduled,
            recurrence=RecurrencePattern.MONTHLY,
        )
        fired = []
        for _ in range(3):
            with patch("hippocampai.prospective.prospective_memory.datetime") as clock:
                clock.now.return_value = intent.trigger_at
                assert manager.evaluate_time_triggers() == [intent]
            fired.append(intent.trigger_at)
        # Feb is clamped to the 28th, but March and April go back to the month end.
        assert fired == [
            datetime(2026, 2, 28, 9, 0, tzinfo=timezone.utc),
            datetime(2026, 3, 31, 9, 0, tzinfo=timezone.utc),
            datetime(2026, 4, 30, 9, 0, tzinfo=timezone.utc),
        ]

    def test_very_old_daily_intent_jumps_straight_to_the_next_slot(
        self, manager: ProspectiveMemoryManager
    ) -> None:
        anchor = datetime(1900, 1, 1, 9, 0, tzinfo=timezone.utc)
        now = datetime(2026, 6, 10, 14, 0, tzinfo=timezone.utc)
        steps = []
        real_add = ProspectiveMemoryManager._add_months

        def counting_add(when: datetime, months: int) -> datetime:
            steps.append(months)
            return real_add(when, months)

        assert ProspectiveMemoryManager._next_occurrence_after(
            anchor, RecurrencePattern.DAILY, now
        ) == datetime(2026, 6, 11, 9, 0, tzinfo=timezone.utc)
        with patch.object(ProspectiveMemoryManager, "_add_months", staticmethod(counting_add)):
            assert ProspectiveMemoryManager._next_occurrence_after(
                anchor, RecurrencePattern.MONTHLY, now
            ) == datetime(2026, 7, 1, 9, 0, tzinfo=timezone.utc)
        # Direct calculation, not one call per missed month since 1900.
        assert len(steps) <= 3


# ---------- Lifecycle ----------


class TestTriggerRecheck:
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)

    @pytest.mark.parametrize("by_time", [False, True])
    def test_naive_deadline_and_offset_control(
        self, manager: ProspectiveMemoryManager, by_time: bool
    ) -> None:
        past = self.now - timedelta(hours=1)
        deadlines = [past.replace(tzinfo=None), past.astimezone(timezone(timedelta(hours=5)))]
        stale = [
            manager.create_intent(
                "u",
                "old",
                ProspectiveTriggerType.HYBRID,
                context_keywords=["report"],
                trigger_at=self.now,
                expires_at=deadline,
            )
            for deadline in deadlines
        ]
        active = manager.create_intent(
            "u",
            "new",
            ProspectiveTriggerType.HYBRID,
            context_keywords=["report"],
            trigger_at=self.now.replace(tzinfo=None),
            recurrence=RecurrencePattern.DAILY,
            expires_at=datetime(2026, 1, 3),
        )
        with patch("hippocampai.prospective.prospective_memory.datetime") as clock:
            clock.now.return_value = self.now
            result = (
                manager.evaluate_time_triggers()
                if by_time
                else manager.evaluate_context("u", "report")
            )
        assert result == [active]
        assert all(i.status == ProspectiveStatus.EXPIRED and not i.trigger_count for i in stale)
        assert active.trigger_at == self.now + timedelta(days=1)
        assert active.status == ProspectiveStatus.PENDING

    @pytest.mark.parametrize("by_time", [False, True])
    def test_deadline_passes_before_fire(
        self, manager: ProspectiveMemoryManager, by_time: bool
    ) -> None:
        intent = manager.create_intent(
            "u",
            "due",
            ProspectiveTriggerType.HYBRID,
            trigger_at=self.now,
            context_keywords=["report"],
            expires_at=self.now,
        )
        method = "_fire_intent" if by_time else "_matches_context"
        original = getattr(manager, method)
        with patch("hippocampai.prospective.prospective_memory.datetime") as clock:
            clock.now.return_value = self.now

            def advance(*args: Any, **kwargs: Any) -> Any:
                clock.now.return_value = self.now + timedelta(seconds=1)
                return original(*args, **kwargs)

            with patch.object(manager, method, side_effect=advance):
                result = (
                    manager.evaluate_time_triggers()
                    if by_time
                    else manager.evaluate_context("u", "report")
                )
        assert result == []
        assert intent.status == ProspectiveStatus.EXPIRED
        assert intent.trigger_count == 0
        assert intent.triggered_at is None

    @pytest.mark.parametrize("action", ["fire", "repeat", "cancel", "expire", "complete"])
    def test_state_changes_during_matching(
        self, manager: ProspectiveMemoryManager, action: str
    ) -> None:
        intent = manager.create_intent(
            "u",
            "due",
            ProspectiveTriggerType.HYBRID,
            trigger_at=self.now,
            recurrence=RecurrencePattern.DAILY if action == "repeat" else RecurrencePattern.NONE,
            expires_at=self.now if action == "expire" else None,
        )
        with patch("hippocampai.prospective.prospective_memory.datetime") as clock:
            clock.now.return_value = self.now

            def interleave(*args: Any) -> bool:
                if action == "cancel":
                    manager.cancel_intent(intent.id, "u")
                elif action == "complete":
                    manager.complete_intent(intent.id, "u")
                elif action == "expire":
                    clock.now.return_value = self.now + timedelta(seconds=1)
                    assert manager.expire_stale_intents("u") == 1
                else:
                    assert manager.evaluate_time_triggers() == [intent]
                return True

            with patch.object(manager, "_matches_context", side_effect=interleave):
                assert manager.evaluate_context("u", "report") == []
        assert intent.trigger_count == (1 if action in {"fire", "repeat"} else 0)
        assert (
            intent.status
            == {
                "fire": ProspectiveStatus.TRIGGERED,
                "repeat": ProspectiveStatus.PENDING,
                "cancel": ProspectiveStatus.CANCELLED,
                "expire": ProspectiveStatus.EXPIRED,
                "complete": ProspectiveStatus.COMPLETED,
            }[action]
        )


class TestLifecycle:
    @pytest.mark.parametrize("by_time", [False, True])
    def test_evaluation_respects_expiry(
        self, manager: ProspectiveMemoryManager, by_time: bool
    ) -> None:
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)

        def reminder(user: str, deadline: datetime) -> ProspectiveIntent:
            return manager.create_intent(
                user_id=user,
                intent_text="Check report",
                trigger_type=ProspectiveTriggerType.HYBRID,
                context_keywords=["report"],
                trigger_at=now,
                expires_at=deadline,
            )

        past = now - timedelta(seconds=1)
        expired = reminder("u1", past)
        active = reminder("u1", now)
        other = reminder("u2", past)
        with patch("hippocampai.prospective.prospective_memory.datetime") as clock:
            clock.now.return_value = now
            triggered = (
                manager.evaluate_time_triggers()
                if by_time
                else manager.evaluate_context("u1", "report")
            )

        assert triggered == [active]
        assert expired.status == ProspectiveStatus.EXPIRED
        assert expired.trigger_count == 0
        assert expired.triggered_at is None
        assert other.status == (ProspectiveStatus.EXPIRED if by_time else ProspectiveStatus.PENDING)

    def test_expire_stale(self, manager: ProspectiveMemoryManager) -> None:
        past = datetime.now(timezone.utc) - timedelta(days=1)
        manager.create_intent(
            user_id="u1",
            intent_text="Expired",
            expires_at=past,
        )
        manager.create_intent(user_id="u1", intent_text="Active")
        expired = manager.expire_stale_intents("u1")
        assert expired == 1
        pending = manager.list_intents("u1", status=ProspectiveStatus.PENDING)
        assert len(pending) == 1
        assert pending[0].intent_text == "Active"

    def test_consolidate_simple(self, manager: ProspectiveMemoryManager) -> None:
        manager.create_intent(user_id="u1", intent_text="Do task A")
        manager.create_intent(user_id="u1", intent_text="Do task A")  # duplicate
        manager.create_intent(user_id="u1", intent_text="Do task B")
        consolidated = manager.consolidate_intents("u1")
        assert len(consolidated) == 2


# ---------- NL Parsing ----------


class TestNLParsing:
    def test_heuristic_event_based(self, manager: ProspectiveMemoryManager) -> None:
        intent = manager.create_intent_from_natural_language(
            user_id="u1",
            text="When the user mentions budget, bring up Q3 report",
        )
        assert intent.trigger_type == ProspectiveTriggerType.EVENT_BASED

    def test_heuristic_time_based(self, manager: ProspectiveMemoryManager) -> None:
        intent = manager.create_intent_from_natural_language(
            user_id="u1",
            text="Remind me tomorrow to send the report",
        )
        assert intent.trigger_type == ProspectiveTriggerType.TIME_BASED

    def test_heuristic_recurring(self, manager: ProspectiveMemoryManager) -> None:
        intent = manager.create_intent_from_natural_language(
            user_id="u1",
            text="Every week, summarize the key decisions",
        )
        assert intent.recurrence == RecurrencePattern.WEEKLY


# ---------- Models ----------


class TestModels:
    def test_prospective_intent_defaults(self) -> None:
        intent = ProspectiveIntent(
            user_id="u1",
            intent_text="test",
        )
        assert intent.status == ProspectiveStatus.PENDING
        assert intent.trigger_type == ProspectiveTriggerType.EVENT_BASED
        assert intent.recurrence == RecurrencePattern.NONE
        assert intent.priority == 5
        assert intent.trigger_count == 0

    def test_memory_type_prospective(self) -> None:
        from hippocampai.models.memory import Memory, MemoryType

        mem = Memory(text="test", user_id="u1", type=MemoryType.PROSPECTIVE)
        assert mem.type == MemoryType.PROSPECTIVE
        # Should route to prefs collection
        assert mem.collection_name("facts_col", "prefs_col") == "prefs_col"

    def test_config_has_prospective_fields(self) -> None:
        from hippocampai.config import Config

        config = Config()
        assert hasattr(config, "enable_prospective_memory")
        assert hasattr(config, "prospective_max_intents_per_user")
        assert hasattr(config, "prospective_eval_interval_seconds")
        assert hasattr(config, "half_life_prospective")
        half_lives = config.get_half_lives()
        assert "prospective" in half_lives

    def test_trigger_event_has_prospective(self) -> None:
        from hippocampai.triggers.trigger_manager import TriggerEvent

        assert hasattr(TriggerEvent, "ON_PROSPECTIVE_TRIGGER")
        assert TriggerEvent.ON_PROSPECTIVE_TRIGGER.value == "on_prospective_trigger"
