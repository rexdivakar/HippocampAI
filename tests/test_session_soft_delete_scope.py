"""Session soft delete and restore must touch only that user's session memories."""

import asyncio
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from hippocampai.api import session_routes

pytestmark = pytest.mark.unit


class _FakeQdrant:
    """Enough of QdrantClient for the soft-delete helpers."""

    def __init__(self, points: dict[str, dict[str, Any]], page_size: int = 2) -> None:
        self.points = points  # id -> payload, all in hippocampai_facts
        self.page_size = page_size

    def collection_exists(self, name: str) -> bool:
        return name == "hippocampai_facts"

    def scroll(
        self,
        collection_name: str,
        scroll_filter: Any,
        limit: int,
        offset: Optional[int] = None,
        with_payload: Any = True,
    ) -> tuple[list[Any], Optional[int]]:
        def matches(payload: dict[str, Any]) -> bool:
            return all(payload.get(c.key) == c.match.value for c in scroll_filter.must)

        hits = [
            SimpleNamespace(id=pid, payload=dict(p))
            for pid, p in sorted(self.points.items())
            if matches(p)
        ]
        start = offset or 0
        size = min(limit, self.page_size)
        page = hits[start : start + size]
        nxt = start + size if start + size < len(hits) else None
        return page, nxt

    def set_payload(self, collection_name: str, payload: dict[str, Any], points: Any) -> None:
        for pid in points.points:
            self.points[pid].update(payload)


def _point(user: str, session: str, **extra: Any) -> dict[str, Any]:
    return {"user_id": user, "session_id": session, **extra}


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def test_soft_delete_leaves_another_users_session_with_the_same_id_alone() -> None:
    client = _FakeQdrant({"a1": _point("alice", "default"), "b1": _point("bob", "default")})

    _run(session_routes._soft_delete_qdrant_memories("default", "alice", client=client))

    assert client.points["a1"]["is_deleted"] is True
    assert "is_deleted" not in client.points["b1"]


def test_soft_delete_follows_every_scroll_page() -> None:
    points = {f"a{i}": _point("alice", "s1") for i in range(5)}
    client = _FakeQdrant(points, page_size=2)

    count = _run(session_routes._soft_delete_qdrant_memories("s1", "alice", client=client))

    assert count == 5
    assert all(p["is_deleted"] for p in client.points.values())


def test_restore_does_not_bring_back_a_memory_deleted_on_its_own() -> None:
    client = _FakeQdrant(
        {
            "kept": _point("alice", "s1"),
            "own_delete": _point("alice", "s1", is_deleted=True),  # user deleted this one
        }
    )

    _run(session_routes._soft_delete_qdrant_memories("s1", "alice", client=client))
    _run(session_routes._restore_qdrant_memories("s1", "alice", client=client))

    assert client.points["kept"]["is_deleted"] is False
    assert client.points["own_delete"]["is_deleted"] is True


def test_restore_leaves_another_users_deleted_memories_alone() -> None:
    client = _FakeQdrant(
        {
            "a1": _point("alice", "default", is_deleted=True, deleted_at="2027-01-01T00:00:00"),
            "b1": _point("bob", "default", is_deleted=True, deleted_at="2027-01-01T00:00:00"),
        }
    )

    _run(session_routes._restore_qdrant_memories("default", "alice", client=client))

    assert client.points["a1"]["is_deleted"] is False
    assert client.points["b1"]["is_deleted"] is True


def test_restore_still_handles_points_hidden_before_the_mark_existed() -> None:
    client = _FakeQdrant(
        {"old": _point("alice", "s1", is_deleted=True, deleted_at="2026-12-01T00:00:00")}
    )

    count = _run(session_routes._restore_qdrant_memories("s1", "alice", client=client))

    assert count == 1
    assert client.points["old"]["is_deleted"] is False


def test_soft_delete_route_checks_the_session_before_touching_memories(monkeypatch: Any) -> None:
    calls: list[tuple[str, str]] = []

    async def fake_soft_delete(session_id: str, user_id: str, client: Any = None) -> int:
        calls.append((session_id, user_id))
        return 0

    store = SimpleNamespace(get_session=lambda session_id, include_deleted=False: None)
    monkeypatch.setattr(session_routes, "get_user_store", lambda: store)
    monkeypatch.setattr(session_routes, "_soft_delete_qdrant_memories", fake_soft_delete)
    monkeypatch.setattr(session_routes, "_acting_admin_id", lambda request, admin: "admin")

    payload = session_routes.SoftDeleteRequest(session_id="missing", admin_user_id="admin")
    with pytest.raises(session_routes.HTTPException) as err:
        _run(session_routes.soft_delete_session(SimpleNamespace(), payload))  # type: ignore[arg-type]

    assert err.value.status_code == 404
    assert calls == []


class _FailingQdrant(_FakeQdrant):
    def set_payload(self, collection_name: str, payload: dict[str, Any], points: Any) -> None:
        raise RuntimeError("qdrant is down")


def test_soft_delete_raises_when_qdrant_update_fails() -> None:
    client = _FailingQdrant({"a1": _point("alice", "s1")})

    with pytest.raises(RuntimeError):
        _run(session_routes._soft_delete_qdrant_memories("s1", "alice", client=client))


def test_restore_raises_when_qdrant_update_fails() -> None:
    client = _FailingQdrant(
        {"a1": _point("alice", "s1", is_deleted=True, session_soft_deleted=True)}
    )

    with pytest.raises(RuntimeError):
        _run(session_routes._restore_qdrant_memories("s1", "alice", client=client))


def test_soft_delete_updates_one_page_at_a_time() -> None:
    sizes: list[int] = []

    class _Recording(_FakeQdrant):
        def set_payload(self, collection_name: str, payload: dict[str, Any], points: Any) -> None:
            sizes.append(len(points.points))
            super().set_payload(collection_name, payload, points)

    client = _Recording({f"a{i}": _point("alice", "s1") for i in range(5)}, page_size=2)
    _run(session_routes._soft_delete_qdrant_memories("s1", "alice", client=client))

    assert sizes == [2, 2, 1]


def test_restore_skips_a_memory_deleted_on_its_own_after_the_session_delete() -> None:
    # MemoryClient.soft_delete_memory() clears the mark on a point that is already hidden.
    client = _FakeQdrant(
        {
            "kept": _point("alice", "s1"),
            "later_own_delete": _point("alice", "s1"),
        }
    )
    _run(session_routes._soft_delete_qdrant_memories("s1", "alice", client=client))
    client.points["later_own_delete"].update(
        {"is_deleted": True, session_routes.SESSION_SOFT_DELETE_MARK: False}
    )

    _run(session_routes._restore_qdrant_memories("s1", "alice", client=client))

    assert client.points["kept"]["is_deleted"] is False
    assert client.points["later_own_delete"]["is_deleted"] is True


def test_legacy_restore_only_takes_points_deleted_with_the_record() -> None:
    from datetime import datetime

    client = _FakeQdrant(
        {
            "same_time": _point("alice", "s1", is_deleted=True, deleted_at="2026-12-01T10:00:03"),
            "other_time": _point("alice", "s1", is_deleted=True, deleted_at="2026-11-01T08:00:00"),
        }
    )

    count = _run(
        session_routes._restore_qdrant_memories(
            "s1", "alice", client=client, deleted_at=datetime(2026, 12, 1, 10, 0, 4)
        )
    )

    assert count == 1
    assert client.points["same_time"]["is_deleted"] is False
    assert client.points["other_time"]["is_deleted"] is True


def test_client_soft_delete_clears_the_session_mark() -> None:
    from unittest.mock import MagicMock

    from hippocampai.client import SESSION_SOFT_DELETE_MARK, MemoryClient

    mc = MemoryClient.__new__(MemoryClient)
    mc.mutation_coordinator = None
    mc.lifecycle_store = None
    mc.config = SimpleNamespace(collection_facts="facts", collection_prefs="prefs")
    mc.qdrant = MagicMock()
    mc.qdrant.get.return_value = {"payload": {"user_id": "alice"}}
    mc.qdrant.update.return_value = True
    mc.kv_store = MagicMock()
    mc.retriever = MagicMock()

    assert mc.soft_delete_memory("m1", "alice") is True
    payload = mc.qdrant.update.call_args.kwargs["payload"]
    assert payload == {"is_deleted": True, SESSION_SOFT_DELETE_MARK: False}


def _route_store(session: Any) -> Any:
    return SimpleNamespace(
        get_session=lambda session_id, include_deleted=False: session,
        soft_delete_session=lambda **kw: pytest.fail("session must not be marked deleted"),
    )


def test_soft_delete_route_refuses_a_session_that_is_already_deleted(monkeypatch: Any) -> None:
    calls: list[str] = []

    async def fake_soft_delete(session_id: str, user_id: str, client: Any = None) -> int:
        calls.append(session_id)
        return 0

    session = SimpleNamespace(session_id="s1", user_id="alice", is_deleted=True)
    monkeypatch.setattr(session_routes, "get_user_store", lambda: _route_store(session))
    monkeypatch.setattr(session_routes, "_soft_delete_qdrant_memories", fake_soft_delete)
    monkeypatch.setattr(session_routes, "_acting_admin_id", lambda request, admin: "admin")

    payload = session_routes.SoftDeleteRequest(session_id="s1", admin_user_id="admin")
    with pytest.raises(session_routes.HTTPException) as err:
        _run(session_routes.soft_delete_session(SimpleNamespace(), payload))  # type: ignore[arg-type]

    assert err.value.status_code == 409
    assert calls == []


def test_soft_delete_route_does_not_mark_the_session_when_qdrant_fails(monkeypatch: Any) -> None:
    async def failing(session_id: str, user_id: str, client: Any = None) -> int:
        raise RuntimeError("qdrant is down")

    session = SimpleNamespace(session_id="s1", user_id="alice", is_deleted=False)
    monkeypatch.setattr(session_routes, "get_user_store", lambda: _route_store(session))
    monkeypatch.setattr(session_routes, "_soft_delete_qdrant_memories", failing)
    monkeypatch.setattr(session_routes, "_acting_admin_id", lambda request, admin: "admin")

    payload = session_routes.SoftDeleteRequest(session_id="s1", admin_user_id="admin")
    with pytest.raises(session_routes.HTTPException) as err:
        _run(session_routes.soft_delete_session(SimpleNamespace(), payload))  # type: ignore[arg-type]

    assert err.value.status_code == 500


def _record(record_id: str, deleted_at: Any) -> Any:
    return SimpleNamespace(
        id=record_id, session_id="s1", user_id="alice", deleted_at=deleted_at, is_restored=False
    )


def test_restore_route_refuses_an_older_record_when_a_newer_one_is_open(monkeypatch: Any) -> None:
    from datetime import datetime

    restored: list[str] = []

    async def fake_restore(*args: Any, **kwargs: Any) -> int:
        restored.append(args[0])
        return 0

    old, new = _record("old", datetime(2027, 1, 1)), _record("new", datetime(2027, 1, 2))
    store = SimpleNamespace(get_soft_deletes=lambda include_restored=False: [new, old])
    monkeypatch.setattr(session_routes, "get_user_store", lambda: store)
    monkeypatch.setattr(session_routes, "_restore_qdrant_memories", fake_restore)
    monkeypatch.setattr(session_routes, "_acting_admin_id", lambda request, admin: "admin")

    payload = session_routes.RestoreSessionRequest(record_id="old", admin_user_id="admin")
    with pytest.raises(session_routes.HTTPException) as err:
        _run(session_routes.restore_session(SimpleNamespace(), payload))  # type: ignore[arg-type]

    assert err.value.status_code == 409
    assert restored == []


def test_restore_route_returns_404_for_an_unknown_record(monkeypatch: Any) -> None:
    store = SimpleNamespace(get_soft_deletes=lambda include_restored=False: [])
    monkeypatch.setattr(session_routes, "get_user_store", lambda: store)
    monkeypatch.setattr(session_routes, "_acting_admin_id", lambda request, admin: "admin")

    payload = session_routes.RestoreSessionRequest(record_id="nope", admin_user_id="admin")
    with pytest.raises(session_routes.HTTPException) as err:
        _run(session_routes.restore_session(SimpleNamespace(), payload))  # type: ignore[arg-type]

    assert err.value.status_code == 404
