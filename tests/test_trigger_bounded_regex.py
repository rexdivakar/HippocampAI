"""Trigger matching with a hard time limit, per-user caps, and a safe registry."""

from __future__ import annotations

import random
import threading
import time
from typing import Any

import pytest

from hippocampai.triggers import trigger_manager as tm
from hippocampai.triggers.trigger_manager import (
    Trigger,
    TriggerAction,
    TriggerCondition,
    TriggerEvent,
    TriggerManager,
)

pytestmark = pytest.mark.unit

# Passes the nested-repeat check (no repeat inside the repeated group), but
# backtracks exponentially on a long run of "a" that doesn't end the string.
SLOW_PATTERN = r"(a|aa)+$"
SLOW_TEXT = "a" * 60 + "b"


def _trigger(user: str, name: str, conditions: list[TriggerCondition] | None = None) -> Trigger:
    return Trigger(
        name=name,
        user_id=user,
        event=TriggerEvent.ON_REMEMBER,
        conditions=conditions or [],
        action=TriggerAction.LOG,
    )


def _memory(text: str = "hello") -> dict[str, Any]:
    return {"id": "m1", "text": text, "type": "fact", "importance": 5}


def test_a_slow_pattern_is_cut_off_and_the_next_trigger_still_fires() -> None:
    manager = TriggerManager()
    slow = manager.register_trigger(
        _trigger(
            "alice",
            "slow",
            [TriggerCondition(field="text", operator="matches", value=SLOW_PATTERN)],
        )
    )
    plain = manager.register_trigger(_trigger("alice", "plain"))

    start = time.monotonic()
    fires = manager.evaluate_triggers(TriggerEvent.ON_REMEMBER, _memory(SLOW_TEXT), "alice")
    took = time.monotonic() - start

    assert [fire.trigger_id for fire in fires] == [plain.id]
    assert manager.get_fire_history(slow.id) == []
    assert took < 1.0  # one timeout, not minutes of backtracking


def test_many_slow_patterns_stay_within_the_per_match_bound() -> None:
    manager = TriggerManager()
    for i in range(5):
        manager.register_trigger(
            _trigger(
                "alice",
                f"slow-{i}",
                [TriggerCondition(field="text", operator="matches", value=SLOW_PATTERN)],
            )
        )

    start = time.monotonic()
    manager.evaluate_triggers(TriggerEvent.ON_REMEMBER, _memory(SLOW_TEXT), "alice")

    assert time.monotonic() - start < 5 * tm.MATCH_TIMEOUT_SECONDS + 1.0


def test_ordinary_patterns_behave_as_before() -> None:
    manager = TriggerManager()
    word = manager.register_trigger(
        _trigger(
            "alice", "mom", [TriggerCondition(field="text", operator="matches", value=r"\bmom\b")]
        )
    )

    hit = manager.evaluate_triggers(TriggerEvent.ON_REMEMBER, _memory("call mom today"), "alice")
    miss = manager.evaluate_triggers(TriggerEvent.ON_REMEMBER, _memory("momentum"), "alice")

    assert [fire.trigger_id for fire in hit] == [word.id]
    assert miss == []


def test_without_the_bounded_engine_matches_conditions_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = TriggerManager()
    registered = manager.register_trigger(
        _trigger("alice", "mom", [TriggerCondition(field="text", operator="matches", value="mom")])
    )
    monkeypatch.setattr(tm, "_bounded_regex", None)
    tm._compile_pattern.cache_clear()
    try:
        with pytest.raises(ValueError, match="regex"):
            manager.register_trigger(
                _trigger(
                    "alice",
                    "dad",
                    [TriggerCondition(field="text", operator="matches", value="dad")],
                )
            )
        fires = manager.evaluate_triggers(TriggerEvent.ON_REMEMBER, _memory("mom"), "alice")
    finally:
        tm._compile_pattern.cache_clear()

    assert fires == []
    assert manager.get_fire_history(registered.id) == []


def test_a_user_can_register_only_so_many_triggers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tm, "MAX_TRIGGERS_PER_USER", 3)
    manager = TriggerManager()
    first = [manager.register_trigger(_trigger("alice", f"t{i}")) for i in range(3)]

    with pytest.raises(ValueError, match="at most 3"):
        manager.register_trigger(_trigger("alice", "t3"))
    manager.register_trigger(_trigger("bob", "b0"))  # other users aren't affected
    manager.register_trigger(first[0])  # re-registering the same trigger is fine
    manager.remove_trigger(first[1].id, "alice")
    manager.register_trigger(_trigger("alice", "t4"))  # room again after a removal


def test_one_user_cannot_push_out_another_users_history(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tm, "MAX_FIRE_HISTORY", 30)
    monkeypatch.setattr(tm, "MAX_USER_FIRE_HISTORY", 50)
    manager = TriggerManager()
    bob = manager.register_trigger(_trigger("bob", "b"))
    manager.evaluate_triggers(TriggerEvent.ON_REMEMBER, _memory(), "bob")
    alice = [manager.register_trigger(_trigger("alice", f"a{i}")) for i in range(4)]

    for _ in range(100):
        manager.evaluate_triggers(TriggerEvent.ON_REMEMBER, _memory(), "alice")

    kept = [len(manager.get_fire_history(t.id, limit=1000)) for t in alice]
    assert sum(kept) == 50  # alice's total is capped
    assert all(count <= 30 for count in kept)  # and each trigger's
    assert len(manager.get_fire_history(bob.id)) == 1  # bob keeps his
    assert all(t.fired_count == 100 for t in alice)  # every fire still counted


def test_parallel_register_remove_and_evaluate_leave_no_orphans() -> None:
    manager = TriggerManager()
    errors: list[BaseException] = []
    stop = threading.Event()
    users = ["alice", "bob", "carol"]

    def churn(user: str) -> None:
        rng = random.Random(user)
        mine: list[Trigger] = []
        try:
            while not stop.is_set():
                if mine and rng.random() < 0.5:
                    manager.remove_trigger(mine.pop(rng.randrange(len(mine))).id, user)
                elif len(mine) < 20:
                    mine.append(manager.register_trigger(_trigger(user, "t")))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def fire(user: str) -> None:
        try:
            while not stop.is_set():
                manager.evaluate_triggers(TriggerEvent.ON_REMEMBER, _memory(), user)
                for trigger in manager.list_triggers(user):
                    manager.get_fire_history(trigger.id)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=churn, args=(u,)) for u in users]
    threads += [threading.Thread(target=fire, args=(u,)) for u in users for _ in range(2)]
    for thread in threads:
        thread.start()
    time.sleep(1.0)
    stop.set()
    for thread in threads:
        thread.join(10)

    assert errors == []
    with manager._lock:
        registered = set(manager._triggers)
        assert set(manager._fire_history) <= registered
        for user in users:
            kept = sum(
                len(fires)
                for trigger_id, fires in manager._fire_history.items()
                if manager._triggers[trigger_id].user_id == user
            )
            assert manager._user_fire_count.get(user, 0) == kept


def test_a_trigger_removed_while_its_action_runs_keeps_no_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = TriggerManager()
    trigger = manager.register_trigger(_trigger("alice", "t"))

    def remove_during_action(*args: Any, **kwargs: Any) -> None:
        manager.remove_trigger(trigger.id, "alice")

    monkeypatch.setattr(manager, "_fire_log", remove_during_action)
    manager.evaluate_triggers(TriggerEvent.ON_REMEMBER, _memory(), "alice")

    assert trigger.id not in manager._fire_history
    assert manager._user_fire_count.get("alice", 0) == 0
