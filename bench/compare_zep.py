"""Zep Cloud adapter for the isolated memory comparison."""

from __future__ import annotations

import os


class ZepBackend:
    """Zep Cloud adapter; requires ZEP_API_KEY in the isolated workflow."""

    def __init__(self) -> None:
        if not os.getenv("ZEP_API_KEY"):
            raise RuntimeError("ZEP_API_KEY is required for the Zep Cloud comparison backend")
        from bench.eval.engines.zep import build

        self.adapter = build()

    def add(self, user: str, text: str) -> None:
        self.adapter.remember(text=text, user_id=user)

    def search(self, user: str, query: str, k: int) -> list[str]:
        results = self.adapter.recall(query=query, user_id=user, k=k)
        return [r.memory.text for r in results[:k]]
