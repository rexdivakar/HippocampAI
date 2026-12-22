"""Tests for the MCP server. They use a fake client, so no Qdrant or models are needed."""

import asyncio
import subprocess
import sys
import textwrap
from datetime import timedelta
from uuid import uuid4

import pytest

pytest.importorskip("mcp.server.mcpserver")

from mcp.client import Client  # noqa: E402

from hippocampai.mcp_server import ENV_USER_ID, build_server, main  # noqa: E402
from hippocampai.models.memory import Memory, MemoryType, RetrievalResult  # noqa: E402

pytestmark = pytest.mark.unit


class FakeClient:
    """In-memory stand-in for the MemoryClient methods the server calls."""

    def __init__(self):
        self.store = {}
        self.next_remembered = None
        self.reminders = []
        self.vanish = False
        self.outage = False

    def add(self, text, user_id="alice", **kwargs):
        memory = Memory(text=text, user_id=user_id, type=kwargs.pop("type", "fact"), **kwargs)
        self.store[memory.id] = memory
        return memory

    def check(self, raise_on_error=True):
        assert raise_on_error, "the server must be able to tell errors from missing memories"
        if self.outage:
            raise ConnectionError("secret-host refused")

    def remember(self, text, user_id, type, importance, tags, ttl_days):
        self.check()
        if self.next_remembered is not None:
            return self.next_remembered
        return self.add(text, user_id, type=type, importance=importance or 5.0, tags=tags or [])

    def recall(self, query, user_id, k):
        self.check()
        hits = [m for m in self.store.values() if m.user_id == user_id and query in m.text]
        return [RetrievalResult(memory=m, score=0.9) for m in hits[:k]] + self.reminders

    def get_memory(self, memory_id, raise_on_error=False):
        self.check(raise_on_error)
        return self.store.get(memory_id)

    def get_memories(self, user_id, filters, limit, raise_on_error=False):
        self.check(raise_on_error)
        return [
            m
            for m in self.store.values()
            if m.user_id == user_id
            and ("type" not in filters or m.type.value == filters["type"])
            and ("tags" not in filters or set(m.tags) & set(filters["tags"]))
        ][:limit]

    def update_memory(self, memory_id, text, importance, tags, raise_on_error=False):
        self.check(raise_on_error)
        if self.vanish:
            return None
        changes = {"text": text, "importance": importance, "tags": tags}
        changes = {key: value for key, value in changes.items() if value is not None}
        self.store[memory_id] = self.store[memory_id].model_copy(update=changes)
        return self.store[memory_id]

    def delete_memory(self, memory_id, user_id, raise_on_error=False):
        self.check(raise_on_error)
        if self.vanish:
            return False
        del self.store[memory_id]
        return True


@pytest.fixture(autouse=True)
def lock_dir(monkeypatch, tmp_path):
    monkeypatch.setattr("hippocampai.mcp_server.DEFAULT_LOCK_DIR", tmp_path / "locks")
    return tmp_path / "locks"


@pytest.fixture
def fake():
    return FakeClient()


def call(fake, tool, **arguments):
    """Call a tool through a real MCP client session."""

    async def run():
        async with Client(build_server("alice", client_factory=lambda: fake)) as client:
            return await client.call_tool(tool, arguments)

    return asyncio.run(run())


def error_text(result):
    assert result.is_error
    return result.content[0].text


def test_lists_five_tools_without_exposing_user_id(fake):
    async def run():
        async with Client(build_server("alice", client_factory=lambda: fake)) as client:
            return (await client.list_tools()).tools

    tools = asyncio.run(run())
    assert {tool.name for tool in tools} == {
        "remember",
        "recall",
        "get_memories",
        "update_memory",
        "delete_memory",
    }
    for tool in tools:
        assert "user_id" not in tool.input_schema["properties"]


def test_engine_is_created_once_on_first_call(fake):
    created = []

    def factory():
        created.append(1)
        return fake

    async def run():
        async with Client(build_server("alice", client_factory=factory)) as client:
            await client.list_tools()
            assert created == []
            await asyncio.gather(*(client.call_tool("get_memories", {}) for _ in range(5)))

    asyncio.run(run())
    assert created == [1]


def test_engine_start_failure_is_reported_and_retried(fake):
    attempts = []

    def factory():
        attempts.append(1)
        if len(attempts) == 1:
            raise ConnectionError("secret-host refused")
        return fake

    async def run():
        async with Client(build_server("alice", client_factory=factory)) as client:
            return [await client.call_tool("get_memories", {}) for _ in range(2)]

    first, second = asyncio.run(run())
    assert "QDRANT_URL" in error_text(first)
    assert "secret-host" not in error_text(first)
    assert not second.is_error


def test_remember_stores_for_the_configured_user(fake):
    result = call(fake, "remember", text="Likes tea", type="preference", tags=["drink"])
    assert result.structured_content["status"] == "created"
    stored = fake.store[result.structured_content["memory"]["id"]]
    assert (stored.user_id, stored.type, stored.tags) == (
        "alice",
        MemoryType.PREFERENCE,
        ["drink"],
    )


def test_remember_reports_a_match_with_an_existing_memory(fake):
    existing = fake.add("Likes tea")
    existing.created_at -= timedelta(days=1)
    fake.next_remembered = existing
    result = call(fake, "remember", text="I like tea").structured_content
    assert result["status"] == "matched_existing"
    assert (result["memory"]["id"], result["memory"]["text"]) == (existing.id, "Likes tea")


def test_recall_and_get_memories_only_return_own_memories(fake):
    mine = fake.add("tea in the morning", type="preference", tags=["drink"])
    fake.add("tea at night", user_id="bob")

    recalled = call(fake, "recall", query="tea").structured_content["memories"]
    assert [(m["id"], m["score"]) for m in recalled] == [(mine.id, 0.9)]

    listed = call(fake, "get_memories", type="preference", tags=["drink"])
    assert [m["id"] for m in listed.structured_content["result"]] == [mine.id]
    assert call(fake, "get_memories", type="goal").structured_content["result"] == []


def test_recall_keeps_triggered_reminders_apart_from_memories(fake):
    memory = fake.add("tea in the morning")
    reminder = Memory(
        text="[Prospective] Buy tea",
        user_id="alice",
        type="prospective",
        metadata={"prospective_intent_id": "intent-1"},
    )
    fake.reminders = [RetrievalResult(memory=reminder, score=1.0)]
    result = call(fake, "recall", query="tea").structured_content
    assert [m["id"] for m in result["memories"]] == [memory.id]
    assert result["reminders"] == ["[Prospective] Buy tea"]


def test_update_memory_changes_only_given_fields(fake):
    memory = fake.add("Likes tea", tags=["drink"])
    result = call(fake, "update_memory", memory_id=memory.id, text="Likes coffee")
    assert result.structured_content["text"] == "Likes coffee"
    assert result.structured_content["tags"] == ["drink"]


def test_delete_memory(fake):
    memory = fake.add("Likes tea")
    result = call(fake, "delete_memory", memory_id=memory.id)
    assert result.structured_content == {"deleted_id": memory.id}
    assert fake.store == {}


@pytest.mark.parametrize("tool,extra", [("update_memory", {"text": "x"}), ("delete_memory", {})])
def test_other_users_memories_look_missing_and_stay_untouched(fake, tool, extra):
    theirs = fake.add("Bob's secret", user_id="bob")
    denied = error_text(call(fake, tool, memory_id=theirs.id, **extra))
    for missing_id in (str(uuid4()), "not-a-uuid"):
        missing = error_text(call(fake, tool, memory_id=missing_id, **extra))
        assert denied.replace(theirs.id, missing_id) == missing
    assert fake.store[theirs.id].text == "Bob's secret"


@pytest.mark.parametrize("tool,extra", [("update_memory", {"text": "x"}), ("delete_memory", {})])
def test_memory_deleted_by_someone_else_meanwhile(fake, tool, extra):
    memory = fake.add("Likes tea")
    fake.vanish = True
    assert "deleted" in error_text(call(fake, tool, memory_id=memory.id, **extra))


@pytest.mark.parametrize(
    "tool,arguments",
    [
        ("remember", {"text": "x"}),
        ("recall", {"query": "x"}),
        ("get_memories", {}),
        ("update_memory", {"text": "x"}),
        ("delete_memory", {}),
    ],
)
def test_storage_outage_is_not_reported_as_a_missing_memory(fake, tool, arguments):
    if tool in ("update_memory", "delete_memory"):
        arguments = {**arguments, "memory_id": fake.add("Likes tea").id}
    fake.outage = True
    message = error_text(call(fake, tool, **arguments))
    assert "memory store failed" in message
    assert "No memory found" not in message
    assert "secret-host" not in message


def test_writes_wait_for_other_server_processes(tmp_path, lock_dir):
    """Two processes check for a duplicate, then insert. Only one may insert."""
    script = textwrap.dedent(
        """
        import asyncio, sys, time
        from pathlib import Path
        from mcp.client import Client
        from hippocampai.mcp_server import build_server
        from hippocampai.models.memory import Memory

        store, locks, me = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]

        class SlowClient:
            def remember(self, text, user_id, **kwargs):
                is_duplicate = any(store.glob("row-*"))
                time.sleep(0.5)
                if not is_duplicate:
                    (store / f"row-{me}").touch()
                return Memory(text=text, user_id=user_id, type="fact")

        async def run():
            async with Client(build_server("alice", SlowClient, lock_dir=locks)) as client:
                (store / f"ready-{me}").touch()
                while len(list(store.glob("ready-*"))) < 2:
                    time.sleep(0.01)
                result = await client.call_tool("remember", {"text": "Likes tea"})
                assert not result.is_error, result

        asyncio.run(run())
        """
    )
    command = [sys.executable, "-c", script, str(tmp_path), str(lock_dir)]
    processes = [subprocess.Popen([*command, name]) for name in ("a", "b")]
    assert [process.wait(timeout=50) for process in processes] == [0, 0]
    assert len(list(tmp_path.glob("row-*"))) == 1


@pytest.mark.parametrize(
    "tool,arguments",
    [
        ("remember", {"text": "  "}),
        ("remember", {"text": "x", "importance": 11}),
        ("remember", {"text": "x", "type": "nope"}),
        ("recall", {"query": "x", "k": 0}),
        ("update_memory", {"memory_id": "x"}),
        ("update_memory", {"memory_id": "x", "text": " "}),
    ],
)
def test_invalid_arguments_are_rejected(fake, tool, arguments):
    error_text(call(fake, tool, **arguments))
    assert fake.store == {}


def test_a_user_id_is_required(monkeypatch, capsys):
    monkeypatch.delenv(ENV_USER_ID, raising=False)
    with pytest.raises(SystemExit):
        main([])
    assert ENV_USER_ID in capsys.readouterr().err
    with pytest.raises(ValueError):
        build_server(" ")
