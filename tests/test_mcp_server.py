"""Tests for the MCP server. They use a fake client, so no Qdrant or models are needed."""

import asyncio
from datetime import timedelta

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
        self.fail_writes = False

    def add(self, text, user_id="alice", **kwargs):
        memory = Memory(text=text, user_id=user_id, type=kwargs.pop("type", "fact"), **kwargs)
        self.store[memory.id] = memory
        return memory

    def remember(self, text, user_id, type, importance, tags, ttl_days):
        if self.next_remembered is not None:
            return self.next_remembered
        return self.add(text, user_id, type=type, importance=importance or 5.0, tags=tags or [])

    def recall(self, query, user_id, k):
        hits = [m for m in self.store.values() if m.user_id == user_id and query in m.text]
        return [RetrievalResult(memory=m, score=0.9) for m in hits[:k]]

    def get_memory(self, memory_id):
        return self.store.get(memory_id)

    def get_memories(self, user_id, filters, limit):
        return [
            m
            for m in self.store.values()
            if m.user_id == user_id
            and ("type" not in filters or m.type.value == filters["type"])
            and ("tags" not in filters or set(m.tags) & set(filters["tags"]))
        ][:limit]

    def update_memory(self, memory_id, text, importance, tags):
        if self.fail_writes:
            return None
        changes = {"text": text, "importance": importance, "tags": tags}
        changes = {key: value for key, value in changes.items() if value is not None}
        self.store[memory_id] = self.store[memory_id].model_copy(update=changes)
        return self.store[memory_id]

    def delete_memory(self, memory_id, user_id):
        if self.fail_writes:
            return False
        del self.store[memory_id]
        return True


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
    stored = fake.store[result.structured_content["id"]]
    assert (stored.user_id, stored.type, stored.tags) == (
        "alice",
        MemoryType.PREFERENCE,
        ["drink"],
    )


def test_remember_reports_a_match_with_an_existing_memory(fake):
    existing = fake.add("Likes tea")
    existing.created_at -= timedelta(days=1)
    fake.next_remembered = existing
    result = call(fake, "remember", text="Likes tea")
    assert result.structured_content == {"status": "matched_existing", "id": existing.id}


def test_remember_does_not_return_an_id_that_was_never_stored(fake):
    fake.next_remembered = Memory(text="Likes tea", user_id="alice", type="fact")
    result = call(fake, "remember", text="Likes tea")
    assert result.structured_content == {"status": "matched_existing", "id": None}


def test_recall_and_get_memories_only_return_own_memories(fake):
    mine = fake.add("tea in the morning", type="preference", tags=["drink"])
    fake.add("tea at night", user_id="bob")

    recalled = call(fake, "recall", query="tea").structured_content["result"]
    assert [(m["id"], m["score"]) for m in recalled] == [(mine.id, 0.9)]

    listed = call(fake, "get_memories", type="preference", tags=["drink"])
    assert [m["id"] for m in listed.structured_content["result"]] == [mine.id]
    assert call(fake, "get_memories", type="goal").structured_content["result"] == []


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
    missing = error_text(call(fake, tool, memory_id="missing", **extra))
    assert denied.replace(theirs.id, "missing") == missing
    assert fake.store[theirs.id].text == "Bob's secret"


@pytest.mark.parametrize("tool,extra", [("update_memory", {"text": "x"}), ("delete_memory", {})])
def test_failed_writes_are_errors(fake, tool, extra):
    memory = fake.add("Likes tea")
    fake.fail_writes = True
    assert "Could not" in error_text(call(fake, tool, memory_id=memory.id, **extra))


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
