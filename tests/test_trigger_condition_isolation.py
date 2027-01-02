"""Trigger conditions: a bad condition must not break a user's other triggers."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from hippocampai.triggers.trigger_manager import (
    MAX_FIRE_HISTORY,
    MAX_PATTERN_LENGTH,
    Trigger,
    TriggerCondition,
    TriggerEvent,
    TriggerManager,
)


def _trigger(name, *conditions, user_id="alice"):
    return Trigger(
        name=name,
        user_id=user_id,
        event=TriggerEvent.ON_REMEMBER,
        conditions=[TriggerCondition(field=f, operator=op, value=v) for f, op, v in conditions],
    )


def _memory(**fields):
    data = {"id": "m1", "text": "call mom", "type": "fact", "importance": 7.0, "tags": ["family"]}
    data.update(fields)
    return data


def test_numeric_condition_on_text_field_does_not_match_and_others_still_fire():
    manager = TriggerManager()
    # "gt" on a text field used to raise ValueError from float("call mom").
    manager.register_trigger(_trigger("odd", ("text", "gt", 5)))
    manager.register_trigger(_trigger("important", ("importance", "gt", 5)))

    fires = manager.evaluate_triggers(TriggerEvent.ON_REMEMBER, _memory(), "alice")

    fired = {manager.get_trigger(f.trigger_id).name for f in fires}
    assert fired == {"important"}


def test_numeric_condition_on_list_field_does_not_raise():
    manager = TriggerManager()
    manager.register_trigger(_trigger("tags", ("tags", "lt", 3)))
    manager.register_trigger(_trigger("any"))

    fires = manager.evaluate_triggers(TriggerEvent.ON_REMEMBER, _memory(), "alice")

    assert [manager.get_trigger(f.trigger_id).name for f in fires] == ["any"]


def test_one_failing_condition_check_skips_only_that_trigger(monkeypatch):
    manager = TriggerManager()
    broken = manager.register_trigger(_trigger("broken", ("text", "eq", "x")))
    manager.register_trigger(_trigger("fine"))

    original = manager._check_conditions

    def check(conditions, data):
        if conditions is broken.conditions:
            raise RuntimeError("boom")
        return original(conditions, data)

    monkeypatch.setattr(manager, "_check_conditions", check)

    fires = manager.evaluate_triggers(TriggerEvent.ON_REMEMBER, _memory(), "alice")

    assert [manager.get_trigger(f.trigger_id).name for f in fires] == ["fine"]


@pytest.mark.parametrize(
    "condition",
    [
        ("importance", "gte", 5),  # unknown operator
        ("importance", "gt", "high"),  # not a number
        ("importance", "lt", None),
        ("importance", "gt", float("nan")),
        ("text", "matches", "(unclosed"),  # invalid regex
        ("text", "matches", 123),  # not a string
        ("text", "matches", "a" * (MAX_PATTERN_LENGTH + 1)),
    ],
)
def test_register_rejects_conditions_that_can_never_be_evaluated(condition):
    manager = TriggerManager()
    with pytest.raises(ValueError):
        manager.register_trigger(_trigger("bad", condition))
    assert manager.list_triggers("alice") == []


def test_register_accepts_valid_conditions():
    manager = TriggerManager()
    trigger = _trigger(
        "ok",
        ("importance", "gt", "4.5"),
        ("type", "eq", "fact"),
        ("tags", "contains", "family"),
        ("text", "matches", r"\bmom\b"),
    )
    assert manager.register_trigger(trigger) is trigger
    fires = manager.evaluate_triggers(TriggerEvent.ON_REMEMBER, _memory(), "alice")
    assert len(fires) == 1


def test_route_returns_400_for_invalid_condition():
    from hippocampai.api import trigger_routes

    manager = TriggerManager()
    client = SimpleNamespace(trigger_manager=manager)
    request = MagicMock()
    request.state = SimpleNamespace(is_local_mode=True, user_id=None, scopes=[])
    request.app.state = SimpleNamespace(user_auth_enabled=False)
    payload = trigger_routes.TriggerCreateRequest(
        name="bad",
        user_id="alice",
        event="on_remember",
        action="log",
        conditions=[{"field": "text", "operator": "matches", "value": "(unclosed"}],
    )
    with pytest.raises(Exception) as exc:
        trigger_routes.register_trigger(payload, request, client=client)
    assert exc.value.status_code == 400  # type: ignore[attr-defined]
    assert manager.list_triggers("alice") == []


def test_fire_history_is_capped():
    manager = TriggerManager()
    trigger = manager.register_trigger(_trigger("every"))
    for i in range(MAX_FIRE_HISTORY + 5):
        manager.evaluate_triggers(TriggerEvent.ON_REMEMBER, _memory(id=f"m{i}"), "alice")

    assert len(manager._fire_history) == MAX_FIRE_HISTORY
    assert trigger.fired_count == MAX_FIRE_HISTORY + 5
    latest = manager.get_fire_history(trigger.id, limit=1)
    assert latest[0].memory_id == f"m{MAX_FIRE_HISTORY + 4}"
