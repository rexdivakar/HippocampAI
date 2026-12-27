"""Phase A-F regression tests for fairness, routing and benchmark datasets."""

from __future__ import annotations

from bench.perf_benchmark import (
    Counters,
    evidence_score,
    run_query_phase,
    synthetic_mixed,
    synthetic_scale,
)
from hippocampai.retrieval.router import QueryRouter


def test_router_defaults_to_facts_and_handles_preference_cues_and_possessive():
    router = QueryRouter()
    assert router.route("Where is Scale-000000's job located?") == "facts"
    assert router.route("Which code editor does Person-000 like best?") == "prefs"
    assert router.route(
        "Can you suggest some accessories that would complement my current photography setup?"
    ) == "prefs"
    assert router.route("What is my ethnicity?") == "facts"
    assert router.route("orchid") == "both"
    assert router.route("My preferred editor is VS Code.") == "prefs"


def test_scale_and_mixed_datasets_are_deterministic_and_bounded():
    rows, queries = synthetic_scale(1000)
    assert len(rows) == 1000
    assert len(queries) == 100
    assert {q[2] for q in queries} == {"fact", "preference"}
    rows_again, _ = synthetic_scale(1000)
    assert rows == rows_again

    mixed_rows, mixed_queries = synthetic_mixed(preference_share=0.05)
    assert len(mixed_rows) == 288
    assert len(mixed_queries) == 100
    assert sum(1 for _, _, category in mixed_queries if category == "preference") == 5
    rows80, queries80 = synthetic_mixed(preference_share=0.20)
    assert len(rows80) == 288
    assert sum(1 for _, _, category in queries80 if category == "preference") == 20


def test_warm_unique_clears_caches_between_repeats_and_cache_pass_keeps_them():
    calls: list[str] = []

    def clear() -> None:
        calls.append("clear")

    counters = Counters()
    report = run_query_phase(
        label="warm_unique",
        queries=[("q1", {"m1"}, "fact"), ("q2", {"m2"}, "preference")],
        id_map={"m1": "d1", "m2": "d2"},
        query_fn=lambda query: [{"id": "m1" if query == "q1" else "m2"}],
        evidence_fn=lambda item: item["id"],
        counters=counters,
        repeats=3,
        clear_cache_fn=clear,
        clear_cache_between_repeats=True,
    )
    assert calls == ["clear", "clear", "clear"]
    assert len(report["repeats"]) == 3
    assert all(item["recall_at_5"] == 1.0 for item in report["repeats"])

    calls.clear()
    run_query_phase(
        label="cache_hit_repeat",
        queries=[("q1", {"m1"}, "fact")],
        id_map={"m1": "d1"},
        query_fn=lambda query: [{"id": "m1"}],
        evidence_fn=lambda item: item["id"],
        counters=counters,
        repeats=1,
        clear_cache_fn=clear,
        clear_cache_between_repeats=False,
    )
    assert calls == []


def test_evidence_scoring_uses_stable_ids_not_text():
    score = evidence_score({"session-a", "session-b"}, ["session-b", "session-a"])
    assert score["recall_at_5"] == 1.0
    assert score["mrr_at_5"] == 1.0
    miss = evidence_score({"session-a"}, ["other-text-session-a"])
    assert miss["recall_at_5"] == 0.0
