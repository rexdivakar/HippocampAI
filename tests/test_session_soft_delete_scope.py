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
