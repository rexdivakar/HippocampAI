"""Offline tests for workbench engine adapters (no optional SDKs required)."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from bench.eval.engines import ENGINES
from bench.eval.engines.langgraph import LangGraphAdapter

pytestmark = pytest.mark.unit


@dataclass
class _SearchItem:
    key: str
    value: object
    score: object = 0.0


class _FakeStore:
    def __init__(self) -> None:
        self.items: dict[tuple[str, ...], dict[str, dict[str, str]]] = {}

    def put(self, namespace: tuple[str, ...], key: str, value: dict[str, str]) -> None:
        self.items.setdefault(namespace, {})[key] = value

    def search(self, namespace: tuple[str, ...], *, query: str, limit: int) -> list[_SearchItem]:
        rows = self.items.get(namespace, {})
        return [
            _SearchItem(key=key, value=value, score=0.75)
            for key, value in list(rows.items())[:limit]
        ]


def test_langgraph_adapter_contract_and_namespace_isolation():
    store = _FakeStore()
    adapter = LangGraphAdapter(store)
    remembered = adapter.remember("alpha fact", user_id="alice", session_id="s1")
    adapter.remember("beta fact", user_id="bob")

    assert remembered.id in store.items[("alice",)]
    results = adapter.recall("query", user_id="alice", k=5)
    assert len(results) == 1
    assert results[0].memory.id == remembered.id
    assert results[0].memory.text == "alpha fact"
    assert results[0].score == 0.75


def test_langgraph_adapter_handles_missing_or_non_numeric_scores():
    class StrangeStore:
        def search(self, namespace, *, query, limit):
            return [
                _SearchItem("k1", {"content": "from content"}, None),
                _SearchItem("k2", "plain string", "nan"),
            ]

    results = LangGraphAdapter(StrangeStore()).recall("q", "alice")
    assert [(r.memory.id, r.memory.text, r.score) for r in results] == [
        ("k1", "from content", 0.0),
        ("k2", "plain string", 0.0),
    ]


def test_langgraph_engine_is_registered():
    assert "langgraph" in ENGINES
    assert set(ENGINES) >= {"hippocampai", "langgraph", "mem0", "zep"}
