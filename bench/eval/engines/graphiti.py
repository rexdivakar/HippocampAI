"""Blocked Graphiti OSS adapter (Phase 67).

The package pin (``graphiti-core==1.0.1``) comes from the isolated comparison
workflow, but the historical ``bench/compare_graphiti.py`` calls graphiti-core
APIs whose signatures have not been verified locally against that pinned version
(no package, Neo4j service, or credentials exist in this environment). This
adapter is therefore registered as **blocked-unverified**, not implemented.
Building or using it raises ``EngineUnavailableError`` with exact install/
service/reproduction instructions; it never returns fake memories or scores and
is never equated with Zep Cloud.
"""

from __future__ import annotations

from typing import Any

from bench.eval.engines.blocked import BlockedCompetitorAdapter


class GraphitiAdapter(BlockedCompetitorAdapter):
    """Explicitly blocked-unverified Graphiti OSS adapter."""

    engine_name = "graphiti"


def build() -> Any:
    """Raise ``EngineUnavailableError`` with Graphiti reproduction instructions."""
    return GraphitiAdapter()


__all__ = ["GraphitiAdapter", "build"]
