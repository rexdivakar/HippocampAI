"""Phase 47.2: bounded query-aware multi-span returned-evidence excerpts."""

from __future__ import annotations

import pytest

from hippocampai.hierarchy import (
    DEFAULT_EXCERPT_MAX_SPANS,
    build_hierarchy_metadata,
    select_hierarchy_excerpt,
    select_text_hierarchy_excerpt,
)

pytestmark = pytest.mark.unit

QUERY = "When did lighthouse launch code harbor ferry schedule change?"
EARLY_EVIDENCE = "alice: The lighthouse launch code changed to North-Star-42 yesterday."
LATE_EVIDENCE = "alice: The harbor ferry schedule changed to the winter timetable too."
FILLER = "bob: ordinary gardening notes about tomatoes and weekend recipes."


def _make_payload(
    memory_id: str,
    lines: list[str],
    *,
    max_span_chars: int = 1200,
) -> tuple[str, dict]:
    text = "\n".join(lines)
    hierarchy = build_hierarchy_metadata(
        memory_id,
        text,
        "alice",
        "sess-47",
        max_span_chars=max_span_chars,
    )
    return text, {"id": memory_id, "text": text, "hierarchy": hierarchy}


def _long_session_lines() -> list[str]:
    return [FILLER, EARLY_EVIDENCE] + [FILLER] * 28 + [LATE_EVIDENCE] + [FILLER] * 2


def _reconstruct_from_ranges(text: str, char_ranges: list[list[int]]) -> str:
    pieces: list[str] = []
    for index, (start, end) in enumerate(char_ranges):
        if index:
            previous_end = char_ranges[index - 1][1]
            assert start >= previous_end, "selected ranges must not overlap"
            if start == previous_end:
                separator = ""
            elif start == previous_end + 1:
                separator = text[previous_end:start]
            else:
                separator = "\n...\n"
            pieces.append(separator)
        pieces.append(text[start:end])
    return "".join(pieces)


def test_multi_span_excerpt_includes_non_adjacent_exact_evidence_within_1800():
    text, payload = _make_payload("mem-47", _long_session_lines())
    assert len(text) > 1800
    selection = select_hierarchy_excerpt(payload, QUERY, 1800)
    assert selection is not None
    excerpt, provenance = selection
    assert len(excerpt) <= 1800
    assert excerpt.find(EARLY_EVIDENCE) >= 0
    assert excerpt.find(LATE_EVIDENCE) >= 0
    assert "\n...\n" in excerpt
    assert provenance["multi_span_joined"] is True
    assert provenance["span_count"] >= 2
    assert "char_start" not in provenance and "char_end" not in provenance
    assert provenance["hierarchy_source"] == "hierarchy_spans"
    node_ids = {node["node_id"] for node in payload["hierarchy"]["nodes"]}
    assert set(provenance["selected_span_ids"]).issubset(node_ids)


def test_select_text_hierarchy_excerpt_packs_multi_span_evidence_too():
    text, _payload = _make_payload("mem-47-text", _long_session_lines())
    selection = select_text_hierarchy_excerpt(
        "mem-47-text",
        text,
        QUERY,
        1800,
        user_id="alice",
        session_id="sess-47",
    )
    assert selection is not None
    excerpt, provenance = selection
    assert len(excerpt) <= 1800
    assert excerpt.find(EARLY_EVIDENCE) >= 0
    assert excerpt.find(LATE_EVIDENCE) >= 0
    assert "\n...\n" in excerpt
    assert provenance["multi_span_joined"] is True
    assert provenance["hierarchy_source"] == "deterministic_text_spans"
    assert _reconstruct_from_ranges(text, provenance["char_ranges"]) == excerpt


@pytest.mark.parametrize("max_chars", [90, 150, 260, 1800])
def test_multi_span_excerpt_never_exceeds_budget_or_splits_spans(max_chars):
    lines = [f"alice: lighthouse harbor launch code note {index}." for index in range(12)]
    text, payload = _make_payload("mem-budget", lines)
    selection = select_hierarchy_excerpt(payload, "lighthouse harbor launch code", max_chars)
    assert selection is not None
    excerpt, provenance = selection
    assert 0 < len(excerpt) <= max_chars
    for start, end in provenance["char_ranges"]:
        assert text[start:end] in excerpt
    assert _reconstruct_from_ranges(text, provenance["char_ranges"]) == excerpt
    assert len(excerpt) == sum(
        len(text[start:end]) for start, end in provenance["char_ranges"]
    ) + sum(
        0
        if index == 0
        else (
            0
            if start == provenance["char_ranges"][index - 1][1]
            else (
                1
                if start == provenance["char_ranges"][index - 1][1] + 1
                else len("\n...\n")
            )
        )
        for index, (start, _end) in enumerate(provenance["char_ranges"])
    )


def test_multi_span_provenance_char_ranges_are_exact_and_ordered():
    text, payload = _make_payload("mem-prov", _long_session_lines())
    selection = select_hierarchy_excerpt(payload, QUERY, 1800)
    assert selection is not None
    excerpt, provenance = selection
    ranges = provenance["char_ranges"]
    assert provenance["multi_span_joined"] is True
    assert provenance["span_count"] == len(ranges) == len(provenance["selected_span_ids"])
    assert provenance["expanded_to_parent_context"] is True
    assert ranges == sorted(ranges)
    nodes_by_id = {
        node["node_id"]: [node["char_start"], node["char_end"]]
        for node in payload["hierarchy"]["nodes"]
    }
    assert [nodes_by_id[span_id] for span_id in provenance["selected_span_ids"]] == ranges
    for start, end in ranges:
        assert text[start:end] in excerpt
    assert _reconstruct_from_ranges(text, ranges) == excerpt


def test_single_span_contiguous_excerpt_provenance_is_unchanged():
    lines = [
        "alice: ordinary garden work happened today.",
        "alice: lighthouse launch code is North-Star-42.",
        "bob: lunch plans are set for noon.",
    ]
    text, payload = _make_payload("mem-single", lines)
    best_length = len(lines[1])
    selection = select_hierarchy_excerpt(
        payload,
        "lighthouse launch code North-Star-42",
        best_length,
    )
    assert selection is not None
    excerpt, provenance = selection
    assert excerpt == lines[1]
    assert provenance["selected_span_ids"] == ["span:mem-single:001"]
    assert provenance["span_count"] == 1
    assert provenance["expanded_to_parent_context"] is False
    assert provenance["truncated_span"] is False
    assert provenance["multi_span_joined"] is False
    assert provenance["char_start"] == text.index(lines[1])
    assert provenance["char_end"] == provenance["char_start"] + best_length
    assert provenance["char_ranges"] == [[provenance["char_start"], provenance["char_end"]]]


def test_contiguous_neighbor_expansion_keeps_exact_contiguous_slice():
    lines = [
        "alice: ordinary garden notes.",
        "alice: lighthouse launch code is North-Star-42.",
        "bob: harbor ferry schedule changed today.",
        "bob: unrelated grocery list for Tuesday.",
    ]
    text, payload = _make_payload("mem-contig", lines)
    selection = select_hierarchy_excerpt(
        payload,
        "lighthouse launch code harbor ferry schedule",
        180,
    )
    assert selection is not None
    excerpt, provenance = selection
    if provenance["span_count"] > 1:
        assert "char_start" in provenance and "char_end" in provenance
        assert excerpt == text[provenance["char_start"] : provenance["char_end"]]
        assert provenance["multi_span_joined"] is False
    else:
        assert excerpt == text[provenance["char_start"] : provenance["char_end"]]


@pytest.mark.parametrize("query", ["zebra xylophone", "hi"])
def test_no_query_hits_falls_back_to_best_index_contiguous_behavior(query):
    lines = [
        "alice: ordinary garden notes.",
        "bob: cooking recipes for lunch.",
        "alice: evening walk by the river.",
    ]
    text, payload = _make_payload("mem-fallback", lines)
    selection = select_hierarchy_excerpt(payload, query, 140)
    assert selection is not None
    excerpt, provenance = selection
    assert excerpt
    assert len(excerpt) <= 140
    assert provenance["selected_span_ids"][0] == "span:mem-fallback:000"
    assert provenance["char_start"] == 0
    assert excerpt == text[provenance["char_start"] : provenance["char_end"]]
    assert provenance["multi_span_joined"] is False
    assert select_hierarchy_excerpt(payload, query, 140) == (excerpt, provenance)


def test_unicode_exact_text_and_offsets_are_preserved():
    lines = [
        "alice: 今天在花园里种了 tomatoes 🌱 and basil.",
        "alice: 灯塔 lighthouse launch code café 🚀 North-Star-42.",
        "bob: 晚饭后散步 along the river 🌙 with friends.",
    ]
    text, payload = _make_payload("mem-unicode", lines)
    selection = select_hierarchy_excerpt(
        payload,
        "lighthouse launch code north star",
        220,
    )
    assert selection is not None
    excerpt, provenance = selection
    assert lines[1] in excerpt
    assert "灯塔" in excerpt and "🚀" in excerpt
    assert len(excerpt) <= 220
    assert _reconstruct_from_ranges(text, provenance["char_ranges"]) == excerpt
    for start, end in provenance["char_ranges"]:
        assert text[start:end] in excerpt


def test_overlapping_long_line_spans_never_select_overlapping_ranges():
    long_line = "alice: " + "lighthouse " * 80
    hierarchy = build_hierarchy_metadata(
        "mem-overlap",
        long_line,
        "alice",
        "sess-47",
        max_span_chars=200,
    )
    nodes = hierarchy["nodes"]
    assert len(nodes) >= 2
    assert any(
        nodes[index]["char_end"] > nodes[index + 1]["char_start"]
        for index in range(len(nodes) - 1)
    )
    selection = select_hierarchy_excerpt(
        {"id": "mem-overlap", "text": long_line, "hierarchy": hierarchy},
        "lighthouse launch",
        500,
    )
    assert selection is not None
    excerpt, provenance = selection
    assert len(excerpt) <= 500
    ranges = provenance["char_ranges"]
    for start, end in ranges:
        assert long_line[start:end] in excerpt
    for left_index, (start, end) in enumerate(ranges):
        for other_start, other_end in ranges[left_index + 1 :]:
            assert not (start < other_end and end > other_start)
    assert _reconstruct_from_ranges(long_line, ranges) == excerpt

    text_selection = select_text_hierarchy_excerpt(
        "mem-overlap-text",
        long_line,
        "lighthouse launch",
        500,
        user_id="alice",
        session_id="sess-47",
        max_span_chars=200,
    )
    assert text_selection is not None
    text_excerpt, text_provenance = text_selection
    text_ranges = text_provenance["char_ranges"]
    assert len(text_excerpt) <= 500
    for left_index, (start, end) in enumerate(text_ranges):
        for other_start, other_end in text_ranges[left_index + 1 :]:
            assert not (start < other_end and end > other_start)


def test_large_best_span_still_packs_tiny_positive_hit_when_budget_allows():
    large = "alice: lighthouse launch code " + ("ordinary filler detail " * 38)
    small = "bob: harbor ferry schedule changed."
    filler = "alice: gardening notes and recipes."
    lines = [large, filler, filler, small]
    text, payload = _make_payload("mem-large", lines, max_span_chars=2000)
    budget = len(large) + len("\n...\n") + len(small)
    selection = select_hierarchy_excerpt(
        payload,
        "lighthouse launch code harbor ferry schedule",
        budget,
    )
    assert selection is not None
    excerpt, provenance = selection
    assert len(excerpt) == budget
    assert large in excerpt and small in excerpt
    assert "\n...\n" in excerpt
    assert provenance["span_count"] == 2
    assert provenance["multi_span_joined"] is True
    assert _reconstruct_from_ranges(text, provenance["char_ranges"]) == excerpt


def test_max_excerpt_spans_caps_packed_span_count():
    lines = [f"alice: lighthouse harbor launch code marker {index}." for index in range(12)]
    text, payload = _make_payload("mem-cap", lines)
    selection = select_hierarchy_excerpt(
        payload,
        "lighthouse harbor launch code",
        1800,
        max_excerpt_spans=4,
    )
    assert selection is not None
    excerpt, provenance = selection
    assert len(excerpt) <= 1800
    assert provenance["span_count"] == 4
    assert len(provenance["selected_span_ids"]) == 4
    assert _reconstruct_from_ranges(text, provenance["char_ranges"]) == excerpt

    default_selection = select_hierarchy_excerpt(
        payload,
        "lighthouse harbor launch code",
        len(text),
    )
    assert default_selection is not None
    _default_excerpt, default_provenance = default_selection
    assert default_provenance["span_count"] <= DEFAULT_EXCERPT_MAX_SPANS
