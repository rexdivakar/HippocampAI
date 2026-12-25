"""Protect existing public SDK calling conventions, without model or network calls."""

from inspect import Parameter, signature

import pytest

from hippocampai import MemoryClient

REQUIRED = Parameter.empty
POSITIONAL = Parameter.POSITIONAL_OR_KEYWORD


@pytest.mark.unit
@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        (
            "remember",
            [
                ("text", REQUIRED), ("user_id", REQUIRED), ("session_id", None),
                ("type", "fact"), ("importance", None), ("tags", None),
                ("ttl_days", None), ("agent_id", None), ("run_id", None),
                ("visibility", None), ("auto_resolve_conflicts", False),
                ("resolution_strategy", "temporal"),
            ],
        ),
        (
            "recall",
            [
                ("query", REQUIRED), ("user_id", REQUIRED), ("session_id", None),
                ("k", 5), ("filters", None),
            ],
        ),
        (
            "get_memories",
            [("user_id", REQUIRED), ("filters", None), ("limit", 100), ("raise_on_error", False)],
        ),
        ("get_memory", [("memory_id", REQUIRED), ("raise_on_error", False)]),
        (
            "update_memory",
            [
                ("memory_id", REQUIRED), ("text", None), ("importance", None),
                ("tags", None), ("metadata", None), ("expires_at", None),
                ("confidence", None), ("raise_on_error", False),
            ],
        ),
        (
            "delete_memory",
            [("memory_id", REQUIRED), ("user_id", None), ("raise_on_error", False)],
        ),
    ],
)
def test_existing_memory_sdk_contract(operation, expected):
    method = getattr(MemoryClient, operation)
    params = list(signature(method).parameters.values())
    assert [(p.name, p.default, p.kind) for p in params] == [
        (name, default, POSITIONAL) for name, default in [("self", REQUIRED), *expected]
    ]
