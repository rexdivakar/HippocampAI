"""A grant's memory_filters must limit which shared memories it covers."""

from hippocampai.models.agent import (
    AgentPermission,
    AgentRole,
    MemoryVisibility,
    PermissionType,
)
from hippocampai.models.memory import Memory, MemoryType
from hippocampai.multiagent import MultiAgentManager


def _agents():
    manager = MultiAgentManager()
    owner = manager.create_agent("Owner", "user1", AgentRole.ASSISTANT)
    reader = manager.create_agent("Reader", "user1", AgentRole.SPECIALIST)
    return manager, owner, reader


def _shared(owner_id, text, mem_type=MemoryType.FACT, tags=None, metadata=None):
    return Memory(
        text=text,
        user_id="user1",
        type=mem_type,
        tags=tags or [],
        metadata=metadata or {},
        agent_id=owner_id,
        visibility=MemoryVisibility.SHARED.value,
    )


def test_type_filter_only_covers_that_type():
    manager, owner, reader = _agents()
    fact = _shared(owner.id, "Office is on floor 3")
    preference = _shared(owner.id, "Prefers dark mode", MemoryType.PREFERENCE)

    manager.grant_permission(owner.id, reader.id, {PermissionType.READ}, {"type": "fact"})

    assert manager.can_access_memory(reader.id, fact, PermissionType.READ)
    assert not manager.can_access_memory(reader.id, preference, PermissionType.READ)
    visible = manager.filter_accessible_memories(reader.id, [fact, preference])
    assert [m.text for m in visible] == ["Office is on floor 3"]


def test_filter_accepts_enum_values_and_lists():
    manager, owner, reader = _agents()
    goal = _shared(owner.id, "Ship v2", MemoryType.GOAL)
    habit = _shared(owner.id, "Runs daily", MemoryType.HABIT)

    manager.grant_permission(
        owner.id,
        reader.id,
        {PermissionType.READ},
        {"type": [MemoryType.FACT, MemoryType.GOAL]},
    )

    assert manager.can_access_memory(reader.id, goal, PermissionType.READ)
    assert not manager.can_access_memory(reader.id, habit, PermissionType.READ)


def test_tags_filter_needs_one_matching_tag():
    manager, owner, reader = _agents()
    tagged = _shared(owner.id, "Deadline is Friday", tags=["project-x", "work"])
    other = _shared(owner.id, "Dentist on Monday", tags=["personal"])
    untagged = _shared(owner.id, "No tags here")

    manager.grant_permission(owner.id, reader.id, {PermissionType.READ}, {"tags": ["project-x"]})

    assert manager.can_access_memory(reader.id, tagged, PermissionType.READ)
    assert not manager.can_access_memory(reader.id, other, PermissionType.READ)
    assert not manager.can_access_memory(reader.id, untagged, PermissionType.READ)


def test_metadata_key_and_missing_key():
    manager, owner, reader = _agents()
    in_project = _shared(owner.id, "Uses Postgres", metadata={"project": "alpha"})
    other_project = _shared(owner.id, "Uses MySQL", metadata={"project": "beta"})
    no_project = _shared(owner.id, "Likes tea")

    manager.grant_permission(owner.id, reader.id, {PermissionType.READ}, {"project": "alpha"})

    assert manager.can_access_memory(reader.id, in_project, PermissionType.READ)
    assert not manager.can_access_memory(reader.id, other_project, PermissionType.READ)
    assert not manager.can_access_memory(reader.id, no_project, PermissionType.READ)


def test_unfiltered_grant_still_covers_everything():
    manager, owner, reader = _agents()
    fact = _shared(owner.id, "A fact")
    preference = _shared(owner.id, "A preference", MemoryType.PREFERENCE)

    manager.grant_permission(owner.id, reader.id, {PermissionType.READ}, {"type": "fact"})
    manager.grant_permission(owner.id, reader.id, {PermissionType.READ})

    assert manager.can_access_memory(reader.id, fact, PermissionType.READ)
    assert manager.can_access_memory(reader.id, preference, PermissionType.READ)


def test_check_permission_without_memory_is_unchanged():
    manager, owner, reader = _agents()
    manager.grant_permission(owner.id, reader.id, {PermissionType.READ}, {"type": "fact"})

    assert manager.check_permission(reader.id, owner.id, PermissionType.READ)


def test_transfer_respects_share_filter():
    manager, owner, reader = _agents()
    fact = _shared(owner.id, "A fact")
    preference = _shared(owner.id, "A preference", MemoryType.PREFERENCE)

    manager.grant_permission(owner.id, reader.id, {PermissionType.SHARE}, {"type": "fact"})

    assert manager.transfer_memory(fact, owner.id, reader.id) is not None
    assert manager.transfer_memory(preference, owner.id, reader.id) is None


def test_matches_memory_without_filters():
    permission = AgentPermission(granter_agent_id="a", grantee_agent_id="b")
    memory = _shared("a", "anything", MemoryType.EVENT)

    assert permission.matches_memory(memory)


class _FakeClient:
    """Just enough of MemoryClient for get_agent_memories, newest memory first."""

    def __init__(self, manager, memories):
        self.multiagent = manager
        self._memories = memories
        self.pages = []

    def get_memories(self, user_id, filters=None, limit=100):
        return self.get_memories_paginated(user_id, filters, limit, offset=0)

    def get_memories_paginated(self, user_id, filters=None, limit=100, offset=0):
        self.pages.append((limit, offset))
        matching = [m for m in self._memories if m.agent_id == filters["agent_id"]]
        return matching[offset : offset + limit]


def test_get_agent_memories_applies_grant_before_limit():
    from hippocampai.client import MemoryClient

    manager, owner, reader = _agents()
    # 150 newer preferences, then 3 older facts: the grant only covers facts.
    memories = [_shared(owner.id, f"preference {i}", MemoryType.PREFERENCE) for i in range(150)] + [
        _shared(owner.id, f"fact {i}") for i in range(3)
    ]
    manager.grant_permission(owner.id, reader.id, {PermissionType.READ}, {"type": "fact"})
    client = _FakeClient(manager, memories)

    visible = MemoryClient.get_agent_memories(
        client, owner.id, requesting_agent_id=reader.id, limit=2
    )

    assert [m.text for m in visible] == ["fact 0", "fact 1"]


def test_get_agent_memories_for_own_agent_keeps_single_query():
    from hippocampai.client import MemoryClient

    manager, owner, _ = _agents()
    memories = [_shared(owner.id, f"memory {i}") for i in range(5)]
    client = _FakeClient(manager, memories)

    own = MemoryClient.get_agent_memories(client, owner.id, limit=3)

    assert [m.text for m in own] == ["memory 0", "memory 1", "memory 2"]
    assert client.pages == [(3, 0)]
