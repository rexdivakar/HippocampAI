"""Protect existing public SDK entrypoints; no network or model calls."""

from inspect import signature

import pytest

from hippocampai import MemoryClient


@pytest.mark.unit
@pytest.mark.parametrize(
    ("operation", "required"),
    [
        ("remember", {"user_id"}),
        ("recall", {"user_id", "k"}),
        ("get_memories", {"user_id"}),
    ],
)
def test_existing_memory_sdk_contract(operation, required):
    method = getattr(MemoryClient, operation)
    assert callable(method)
    assert required <= set(signature(method).parameters)
