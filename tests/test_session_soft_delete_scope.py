"""Session soft delete and restore: owner scoping, deletion ids, locking and retries.

Most tests run against a real Qdrant (the qdrant-client local engine) and a real
DuckDB UserStore, so scroll paging, payload filters and the record states are the
real ones.
"""

import asyncio
import threading
from types import SimpleNamespace
from typing import Any, Optional

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from hippocampai.api import session_routes
from hippocampai.client import SESSION_SOFT_DELETE_MARK
from hippocampai.storage.models import Session
from hippocampai.storage.user_store import UserStore
from hippocampai.vector.session_state import (
    SessionDeletedError,
    active_deletion,
    ensure_session_writable,
    mark_session_deleted,
)
from hippocampai.vector.write_lock import WriteLock

pytestmark = pytest.mark.unit

FACTS = "hippocampai_facts"
STATE = session_routes._SESSION_STATE_COLLECTION


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


@pytest.fixture
def qdrant(monkeypatch: pytest.MonkeyPatch) -> QdrantClient:
    client = QdrantClient(":memory:")
    client.create_collection(FACTS, vectors_config=VectorParams(size=2, distance=Distance.COSINE))
    monkeypatch.setattr(session_routes, "_qdrant_client", lambda: client)
    monkeypatch.setattr(session_routes, "_SCROLL_PAGE", 2)  # several pages with a few points
    return client


@pytest.fixture
def store(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> UserStore:
    user_store = UserStore(str(tmp_path / "users.duckdb"))
    monkeypatch.setattr(session_routes, "get_user_store", lambda: user_store)
    monkeypatch.setattr(session_routes, "_acting_admin_id", lambda request, admin: "admin")
    return user_store


def _add(client: QdrantClient, pid: int, user: str, session: str, **payload: Any) -> None:
    client.upsert(
        FACTS,
        points=[
            PointStruct(
                id=pid,
                vector=[1.0, 0.0],
                payload={"user_id": user, "session_id": session, **payload},
            )
        ],
    )


def _payload(client: QdrantClient, pid: int) -> dict[str, Any]:
    return dict(client.retrieve(FACTS, ids=[pid], with_payload=True)[0].payload or {})


def _hidden(client: QdrantClient, pid: int) -> bool:
    return bool(_payload(client, pid).get("is_deleted"))


def _delete_route(session_id: str) -> Any:
    payload = session_routes.SoftDeleteRequest(session_id=session_id, admin_user_id="admin")
    return _run(session_routes.soft_delete_session(SimpleNamespace(), payload))  # type: ignore[arg-type]


def _restore_route(record_id: str) -> Any:
    payload = session_routes.RestoreSessionRequest(record_id=record_id, admin_user_id="admin")
    return _run(session_routes.restore_session(SimpleNamespace(), payload))  # type: ignore[arg-type]


# -- owner scoping and paging ---------------------------------------------------


def test_two_owners_sharing_a_session_id_stay_separate(
    qdrant: QdrantClient, store: UserStore
) -> None:
    store.create_session(Session(session_id="default", user_id="alice"))
    _add(qdrant, 1, "alice", "default")
    _add(qdrant, 2, "bob", "default")

    record = _delete_route("default")
    assert _hidden(qdrant, 1) and not _hidden(qdrant, 2)

    _restore_route(record.id)
    assert not _hidden(qdrant, 1) and not _hidden(qdrant, 2)


def test_every_scroll_page_is_hidden_and_restored(qdrant: QdrantClient, store: UserStore) -> None:
    store.create_session(Session(session_id="s1", user_id="alice"))
    for pid in range(1, 8):
        _add(qdrant, pid, "alice", "s1")

    record = _delete_route("s1")
    assert all(_hidden(qdrant, pid) for pid in range(1, 8))
    assert all(_payload(qdrant, pid)[SESSION_SOFT_DELETE_MARK] == record.id for pid in range(1, 8))

    _restore_route(record.id)
    assert not any(_hidden(qdrant, pid) for pid in range(1, 8))


# -- deletion ids ----------------------------------------------------------------


def test_a_memory_deleted_on_its_own_before_the_session_delete_stays_deleted(
    qdrant: QdrantClient, store: UserStore
) -> None:
    store.create_session(Session(session_id="s1", user_id="alice"))
    _add(qdrant, 1, "alice", "s1")
    _add(qdrant, 2, "alice", "s1", is_deleted=True)

    record = _delete_route("s1")
    _restore_route(record.id)

    assert not _hidden(qdrant, 1)
    assert _hidden(qdrant, 2)


def test_a_memory_deleted_on_its_own_after_the_session_delete_stays_deleted(
    qdrant: QdrantClient, store: UserStore
) -> None:
    store.create_session(Session(session_id="s1", user_id="alice"))
    _add(qdrant, 1, "alice", "s1")
    _add(qdrant, 2, "alice", "s1")
    record = _delete_route("s1")
    # What MemoryClient.soft_delete_memory() writes: the single delete supersedes.
    qdrant.set_payload(
        FACTS, payload={"is_deleted": True, SESSION_SOFT_DELETE_MARK: None}, points=[2]
    )

    _restore_route(record.id)

    assert not _hidden(qdrant, 1)
    assert _hidden(qdrant, 2)


def test_a_stale_deletion_id_restores_nothing_of_a_newer_deletion(
    qdrant: QdrantClient, store: UserStore
) -> None:
    store.create_session(Session(session_id="s1", user_id="alice"))
    _add(qdrant, 1, "alice", "s1")
    first = _delete_route("s1")
    _restore_route(first.id)
    second = _delete_route("s1")

    restored = _run(session_routes._restore_qdrant_memories("s1", "alice", first.id))

    assert restored == 0
    assert _hidden(qdrant, 1)
    assert _payload(qdrant, 1)[SESSION_SOFT_DELETE_MARK] == second.id
    # The stale restore doesn't lift the newer deletion either.
    assert active_deletion(qdrant, STATE, "alice", "s1") == second.id
    with pytest.raises(session_routes.HTTPException) as err:
        _restore_route(first.id)
    assert err.value.status_code == 404


def test_restore_route_refuses_an_older_record_when_a_newer_one_is_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import datetime

    def record(record_id: str, day: int) -> Any:
        return SimpleNamespace(
            id=record_id,
            session_id="s1",
            user_id="alice",
            deleted_at=datetime(2027, 1, day),
            is_restored=False,
            state="deleted",
        )

    store = SimpleNamespace(
        get_soft_deletes=lambda include_restored=False: [record("new", 2), record("old", 1)]
    )
    monkeypatch.setattr(session_routes, "get_user_store", lambda: store)
    monkeypatch.setattr(session_routes, "_acting_admin_id", lambda request, admin: "admin")

    with pytest.raises(session_routes.HTTPException) as err:
        _restore_route("old")
    assert err.value.status_code == 409


# -- legacy rows -------------------------------------------------------------------


def test_legacy_rows_stay_hidden_and_are_only_reported(
    qdrant: QdrantClient, store: UserStore
) -> None:
    store.create_session(Session(session_id="s1", user_id="alice"))
    _add(qdrant, 1, "alice", "s1")
    # Hidden by the old session-only code: is_deleted and deleted_at, no deletion id.
    _add(qdrant, 2, "alice", "s1", is_deleted=True, deleted_at="2026-12-01T10:00:00")
    record = _delete_route("s1")

    _restore_route(record.id)
    assert not _hidden(qdrant, 1)
    assert _hidden(qdrant, 2)

    report = _run(session_routes.legacy_restore_report(record.id))
    assert report["read_only"] is True
    assert [c["memory_id"] for c in report["candidates"]] == ["2"]
    assert report["candidates"][0]["deleted_at"] == "2026-12-01T10:00:00"
    assert report["other_owner_candidates"] == []
    assert _hidden(qdrant, 2)  # the report changed nothing


def test_legacy_report_lists_other_owners_the_old_code_may_have_hidden(
    qdrant: QdrantClient, store: UserStore
) -> None:
    store.create_session(Session(session_id="default", user_id="alice"))
    record = _delete_route("default")
    when = record.deleted_at.isoformat()
    _add(qdrant, 7, "bob", "default", is_deleted=True, deleted_at=when)
    _add(qdrant, 8, "carol", "default")  # not hidden: not listed
    _add(qdrant, 9, "dave", "other", is_deleted=True, deleted_at=when)  # other session

    report = _run(session_routes.legacy_restore_report(record.id))

    others = report["other_owner_candidates"]
    assert [(c["memory_id"], c["user_id"]) for c in others] == [("7", "bob")]
    assert others[0]["seconds_from_record"] == 0
    assert _hidden(qdrant, 7)  # read-only


# -- failures and retries ------------------------------------------------------------


class _FailOnce:
    """Passes everything to the real client, but one set_payload call fails."""

    def __init__(self, client: QdrantClient, fail_on_call: int) -> None:
        self._client = client
        self._calls = 0
        self._fail_on_call = fail_on_call

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def set_payload(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("collection_name", args[0] if args else None) == FACTS:
            self._calls += 1
            if self._calls == self._fail_on_call:
                raise RuntimeError("qdrant went away")
        return self._client.set_payload(*args, **kwargs)


def test_a_delete_that_fails_part_way_is_finished_by_a_retry(
    qdrant: QdrantClient, store: UserStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.create_session(Session(session_id="s1", user_id="alice"))
    for pid in range(1, 6):
        _add(qdrant, pid, "alice", "s1")
    flaky = _FailOnce(qdrant, fail_on_call=2)  # the second page fails
    monkeypatch.setattr(session_routes, "_qdrant_client", lambda: flaky)

    with pytest.raises(session_routes.HTTPException) as err:
        _delete_route("s1")
    assert err.value.status_code == 500
    pending = store.open_session_deletion("s1", "alice")
    assert pending is not None and pending.state == "deleting"
    assert not store.get_session("s1", include_deleted=True).is_deleted
    # A restore of a delete that never finished is refused.
    with pytest.raises(session_routes.HTTPException) as err:
        _restore_route(pending.id)
    assert err.value.status_code == 409

    record = _delete_route("s1")  # retry resumes the same deletion

    assert record.id == pending.id
    assert store.get_session("s1", include_deleted=True).is_deleted
    assert all(_payload(qdrant, pid)[SESSION_SOFT_DELETE_MARK] == pending.id for pid in range(1, 6))


def test_a_restore_that_fails_part_way_is_finished_by_a_retry(
    qdrant: QdrantClient, store: UserStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.create_session(Session(session_id="s1", user_id="alice"))
    for pid in range(1, 6):
        _add(qdrant, pid, "alice", "s1")
    record = _delete_route("s1")
    monkeypatch.setattr(session_routes, "_qdrant_client", lambda: _FailOnce(qdrant, fail_on_call=2))

    with pytest.raises(session_routes.HTTPException) as err:
        _restore_route(record.id)
    assert err.value.status_code == 500
    assert store.get_soft_delete(record.id).state == "restoring"
    assert store.get_session("s1", include_deleted=True).is_deleted

    monkeypatch.setattr(session_routes, "_qdrant_client", lambda: qdrant)
    _restore_route(record.id)

    assert store.get_soft_delete(record.id).state == "restored"
    assert not any(_hidden(qdrant, pid) for pid in range(1, 6))
    assert active_deletion(qdrant, STATE, "alice", "s1") is None


def test_soft_delete_route_checks_the_session_before_touching_memories(
    qdrant: QdrantClient, store: UserStore
) -> None:
    _add(qdrant, 1, "alice", "missing")

    with pytest.raises(session_routes.HTTPException) as err:
        _delete_route("missing")

    assert err.value.status_code == 404
    assert not _hidden(qdrant, 1)
    assert active_deletion(qdrant, STATE, "alice", "missing") is None


def test_soft_delete_route_refuses_a_session_that_is_already_deleted(
    qdrant: QdrantClient, store: UserStore
) -> None:
    store.create_session(Session(session_id="s1", user_id="alice"))
    _delete_route("s1")

    with pytest.raises(session_routes.HTTPException) as err:
        _delete_route("s1")
    assert err.value.status_code == 409


def test_restore_route_returns_404_for_an_unknown_record(store: UserStore) -> None:
    with pytest.raises(session_routes.HTTPException) as err:
        _restore_route("nope")
    assert err.value.status_code == 404


# -- new memories and the session state ----------------------------------------------


def test_writes_are_refused_while_the_session_is_deleted_and_allowed_after_restore(
    qdrant: QdrantClient, store: UserStore
) -> None:
    store.create_session(Session(session_id="s1", user_id="alice"))
    record = _delete_route("s1")

    with pytest.raises(SessionDeletedError):
        ensure_session_writable(qdrant, STATE, "alice", "s1")
    ensure_session_writable(qdrant, STATE, "bob", "s1")  # another owner is not affected
    ensure_session_writable(qdrant, STATE, "alice", None)  # no session, nothing to check

    _restore_route(record.id)
    ensure_session_writable(qdrant, STATE, "alice", "s1")


def test_the_real_owner_lock_serializes_with_remember_side_checks(qdrant: QdrantClient) -> None:
    _add(qdrant, 1, "alice", "s1")
    _run(session_routes._soft_delete_qdrant_memories("s1", "alice", "d1"))

    # What remember() does: take the same lock, then check the session.
    with WriteLock(qdrant, session_routes._LOCK_COLLECTION, "alice") as lock:
        lock.ensure_held()
        with pytest.raises(SessionDeletedError):
            ensure_session_writable(qdrant, STATE, "alice", "s1")


class _GatedLock:
    """A per-owner lock shared by the delete and the other writer, with a pause point."""

    def __init__(self) -> None:
        self.lock = threading.Lock()

    def __call__(self, client: Any, user_id: str) -> "_GatedLock":
        return self

    async def __aenter__(self) -> "_GatedLock":
        self.lock.acquire()
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.lock.release()

    def ensure_held(self) -> None:
        assert self.lock.locked()


class _PausingClient:
    """Stops the first memory page write until the test lets it go on."""

    def __init__(self, client: QdrantClient) -> None:
        self._client = client
        self.paused = threading.Event()
        self.go_on = threading.Event()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def set_payload(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("collection_name") == FACTS and not self.paused.is_set():
            self.paused.set()
            assert self.go_on.wait(5)
        return self._client.set_payload(*args, **kwargs)


def test_a_write_racing_a_session_delete_waits_and_is_refused(
    qdrant: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = _GatedLock()
    monkeypatch.setattr(session_routes, "_owner_lock", gate)
    for pid in range(1, 5):
        _add(qdrant, pid, "alice", "s1")
    pausing = _PausingClient(qdrant)
    deleter = threading.Thread(
        target=lambda: _run(
            session_routes._soft_delete_qdrant_memories("s1", "alice", "d1", pausing)
        )
    )
    deleter.start()
    assert pausing.paused.wait(5)  # the delete holds the lock, part way through

    outcome: dict[str, Any] = {}

    def writer() -> None:
        with gate.lock:  # remember() takes the owner's lock first
            outcome["all_hidden_when_it_ran"] = all(_hidden(qdrant, pid) for pid in range(1, 5))
            try:
                ensure_session_writable(qdrant, STATE, "alice", "s1")
                outcome["result"] = "written"
            except SessionDeletedError:
                outcome["result"] = "refused"

    write_thread = threading.Thread(target=writer)
    write_thread.start()
    write_thread.join(0.3)
    assert write_thread.is_alive()  # blocked behind the delete

    pausing.go_on.set()
    deleter.join(5)
    write_thread.join(5)

    assert outcome == {"all_hidden_when_it_ran": True, "result": "refused"}


def test_a_single_delete_racing_a_session_restore_is_not_undone(
    qdrant: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = _GatedLock()
    monkeypatch.setattr(session_routes, "_owner_lock", gate)
    for pid in range(1, 5):
        _add(qdrant, pid, "alice", "s1")
    _run(session_routes._soft_delete_qdrant_memories("s1", "alice", "d1"))
    pausing = _PausingClient(qdrant)
    restorer = threading.Thread(
        target=lambda: _run(session_routes._restore_qdrant_memories("s1", "alice", "d1", pausing))
    )
    restorer.start()
    assert pausing.paused.wait(5)

    def single_delete() -> None:
        with gate.lock:  # MemoryClient.soft_delete_memory() takes the owner's lock
            qdrant.set_payload(
                FACTS, payload={"is_deleted": True, SESSION_SOFT_DELETE_MARK: None}, points=[4]
            )

    deleter = threading.Thread(target=single_delete)
    deleter.start()
    deleter.join(0.3)
    assert deleter.is_alive()

    pausing.go_on.set()
    restorer.join(5)
    deleter.join(5)

    assert not any(_hidden(qdrant, pid) for pid in range(1, 4))
    assert _hidden(qdrant, 4)  # the single delete, applied after the restore, stands


def test_session_state_is_recorded_before_any_memory_is_hidden(qdrant: QdrantClient) -> None:
    seen: list[Optional[str]] = []

    class _Watching(_PausingClient):
        def set_payload(self, *args: Any, **kwargs: Any) -> Any:
            if kwargs.get("collection_name") == FACTS:
                seen.append(active_deletion(self._client, STATE, "alice", "s1"))
            return self._client.set_payload(*args, **kwargs)

    _add(qdrant, 1, "alice", "s1")
    _run(session_routes._soft_delete_qdrant_memories("s1", "alice", "d1", _Watching(qdrant)))

    assert seen == ["d1"]


def test_clearing_the_state_needs_the_matching_deletion_id(qdrant: QdrantClient) -> None:
    mark_session_deleted(qdrant, STATE, "alice", "s1", "d2")

    _run(session_routes._restore_qdrant_memories("s1", "alice", "d1"))

    assert active_deletion(qdrant, STATE, "alice", "s1") == "d2"


# -- the client side ----------------------------------------------------------------------


def _memory_client() -> Any:
    from unittest.mock import MagicMock

    from hippocampai.client import MemoryClient

    mc = MemoryClient.__new__(MemoryClient)
    mc.mutation_coordinator = None
    mc.lifecycle_store = None
    mc.config = SimpleNamespace(collection_facts="facts", collection_prefs="prefs")
    mc.qdrant = MagicMock()
    mc.qdrant.get.return_value = {"payload": {"user_id": "alice"}}
    mc.qdrant.update.return_value = True
    mc.kv_store = MagicMock()
    mc.retriever = MagicMock()
    return mc


def test_client_single_delete_takes_the_owner_lock_and_clears_the_deletion_id() -> None:
    mc = _memory_client()

    assert mc.soft_delete_memory("m1", "alice") is True

    mc.qdrant.write_lock.assert_called_once_with("alice")
    payload = mc.qdrant.update.call_args.kwargs["payload"]
    assert payload == {"is_deleted": True, SESSION_SOFT_DELETE_MARK: None}


def test_client_single_restore_takes_the_owner_lock_and_clears_the_deletion_id() -> None:
    mc = _memory_client()
    mc._logical_deletions_fallback = {
        "m1": {"user_id": "alice", "mode": "logical_delete", "collection": "facts"}
    }

    assert mc.restore_soft_deleted_memory("m1", "alice") is True

    mc.qdrant.write_lock.assert_called_once_with("alice")
    payload = mc.qdrant.update.call_args.kwargs["payload"]
    assert payload == {"is_deleted": False, SESSION_SOFT_DELETE_MARK: None}


# -- a real MemoryClient ----------------------------------------------------------------


def _real_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Any:
    import re
    import zlib

    import numpy as np

    from hippocampai.client import MemoryClient
    from hippocampai.config import Config

    class _Embedder:
        dimension = 384

        def encode_single(self, text: str) -> Any:
            vector = np.zeros(self.dimension, dtype=np.float32)
            for word in re.findall(r"\w+", text.lower()):
                vector[zlib.crc32(word.encode()) % self.dimension] += 1
            return vector / (np.linalg.norm(vector) or 1)

        def encode(self, texts: list[str]) -> Any:
            return np.array([self.encode_single(text) for text in texts])

    class _Reranker:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def rerank(self, query: str, candidates: Any, top_k: int) -> Any:
            return [(doc_id, text, score, 0.0) for doc_id, text, score in candidates[:top_k]]

    shared = QdrantClient(":memory:")
    monkeypatch.setattr("hippocampai.vector.qdrant_store.QdrantClient", lambda **kwargs: shared)
    monkeypatch.setattr("hippocampai.client.get_embedder", lambda **kwargs: _Embedder())
    monkeypatch.setattr("hippocampai.client.Reranker", _Reranker)
    config = Config(_env_file=None)
    config.llm_provider = "none"
    config.embed_dimension = 384
    config.graph_persistence_path = str(tmp_path / "graph.json")
    config.sqlite_path = str(tmp_path / "auth.db")
    return MemoryClient(config=config)


def test_remember_and_batch_add_are_refused_in_a_deleted_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    mc = _real_client(monkeypatch, tmp_path)
    raw = mc.qdrant.client
    monkeypatch.setattr(session_routes, "_qdrant_client", lambda: raw)
    kept = mc.remember("alice likes green tea", "alice", session_id="s1")

    _run(session_routes._soft_delete_qdrant_memories("s1", "alice", "d1"))

    with pytest.raises(SessionDeletedError):
        mc.remember("alice booked a flight", "alice", session_id="s1")
    with pytest.raises(SessionDeletedError):
        mc.add_memories([{"text": "alice moved house", "session_id": "s1"}], "alice")
    # Other sessions and other owners still write.
    assert mc.remember("alice reads novels", "alice", session_id="s2") is not None
    assert mc.remember("bob likes coffee", "bob", session_id="s1") is not None

    _run(session_routes._restore_qdrant_memories("s1", "alice", "d1"))

    assert mc.remember("alice booked a flight", "alice", session_id="s1") is not None
    point = mc.qdrant.get(mc.config.collection_facts, kept.id)
    assert point is not None and not point["payload"].get("is_deleted")
