"""Explicit blocked competitor adapters (Phase 67).

These adapters exist so callers get a clear, actionable ``EngineUnavailableError``
instead of a fake store, mocked competitor result, or a silent substitution of a
controlled baseline. Construction raises immediately, and the harness contract
methods also raise defensively if an instance is created via ``object.__new__``.
"""

from __future__ import annotations

from typing import Any

from bench.eval.engines.registry import EngineUnavailableError, unavailable_error


class BlockedCompetitorAdapter:
    """Base class for engines with no verified local adapter/API/credentials."""

    engine_name: str = ""
    blocked_detail: str | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise unavailable_error(self.engine_name)

    def remember(
        self,
        text: str,
        user_id: str,
        session_id: str | None = None,
        type: str = "fact",
        **_: Any,
    ) -> Any:
        raise unavailable_error(self.engine_name)

    def recall(
        self,
        query: str,
        user_id: str,
        k: int = 5,
        session_id: str | None = None,
        **_: Any,
    ) -> list[Any]:
        raise unavailable_error(self.engine_name)


__all__ = ["BlockedCompetitorAdapter", "EngineUnavailableError"]
