"""Phase 83: role-aware bounded evidence excerpt selection regressions."""

from __future__ import annotations

from hippocampai.hierarchy import (
    _assistant_recall_intent,
    _query_term_matches_stem,
    select_hierarchy_excerpt,
    select_text_hierarchy_excerpt,
)


def _reconstruct(text: str, ranges: list[list[int]]) -> str:
    pieces: list[str] = []
    previous_end = None
    for start, end in ranges:
        if previous_end is not None:
            if start == previous_end:
                separator = ""
            elif start == previous_end + 1 and text[previous_end:start]:
                separator = text[previous_end:start]
            else:
                separator = "\n...\n"
            pieces.append(separator)
        pieces.append(text[start:end])
        previous_end = end
    return "".join(pieces)


def _conversation_text() -> tuple[str, str]:
    messages = [
        "[2023/05/30 (Tue) 15:30] user: I'm planning a morning yoga practice at home and brunch near Serenity Yoga.",
        (
            "[2023/05/30 (Tue) 15:30] assistant: Here are many excellent yoga apps with classes and "
            "customizable yoga practice sessions.\n"
            "1. **Down Dog**: Offers classes and yoga practices.\n"
            "2. **YogaGlo**: Features classes for all levels of yoga practice.\n"
            "3. **Peloton Digital**: Includes yoga classes and meditation.\n"
            "4. **Yoga Studio**: A comprehensive app with classes and yoga tutorials."
        ),
        "[2023/05/30 (Tue) 15:30] user: I'll search for healthy brunch spots and yoga apps.",
        (
            "[2023/05/30 (Tue) 15:30] assistant: There are many excellent yoga classes and yoga apps "
            "for home practice, including classes for every level."
        ),
        (
            "[2023/05/30 (Tue) 15:30] user: I've been using Down Dog for my home practice and I really "
            "like it, especially on days when I can't make it to Serenity Yoga."
        ),
        "[2023/05/30 (Tue) 15:30] assistant: Yoga practice classes can be challenging and calming.",
    ]
    return "\n".join(messages), messages[4]


def test_role_aware_excerpt_includes_user_evidence_over_repeated_assistant_terms():
    text, evidence = _conversation_text()
    selection = select_text_hierarchy_excerpt(
        "mem-role", text, "Where do I take yoga classes?", 900
    )
    assert selection is not None
    excerpt, provenance = selection
    assert evidence in excerpt
    assert len(excerpt) <= 900
    assert provenance["hierarchy_source"] == "role_message_spans"
    assert provenance["assistant_recall_intent"] is False
    assert provenance["selected_message_roles"]
    assert set(provenance["selected_message_roles"]) <= {"user", "assistant", "system"}
    assert _reconstruct(text, provenance["char_ranges"]) == excerpt


def test_assistant_recall_question_prioritizes_assistant_message():
    text = "\n".join(
        [
            "[2023/05/30 (Tue) 15:30] user: I am planning a trip to Bandung and asked about restaurants.",
            "[2023/05/30 (Tue) 15:30] assistant: Miss Bee Providore is the restaurant in Cihampelas Walk that serves great Nasi Goreng.",
            "[2023/05/30 (Tue) 15:30] user: I will visit Bandung and try the Nasi Goreng restaurant.",
        ]
    )
    selection = select_text_hierarchy_excerpt(
        "mem-assistant",
        text,
        "Can you remind me of the restaurant in Bandung you recommended in Cihampelas Walk?",
        300,
    )
    assert selection is not None
    excerpt, provenance = selection
    assert "Miss Bee Providore" in excerpt
    assert provenance["assistant_recall_intent"] is True
    assert provenance["selected_message_roles"][0] == "assistant"
    assert _assistant_recall_intent(
        "I was going through our previous conversation about Netflix. Can you remind me?"
    )
    assert not _assistant_recall_intent("Can you recommend some resources for video editing?")


def test_stemmed_terms_match_plural_and_singular_forms_with_stopword_filtering():
    assert _query_term_matches_stem("classes", "i take class on mondays")
    assert _query_term_matches_stem("festivals", "austin film festival")
    text = "\n".join(
        [
            "[2023/05/30 (Tue) 10:51] user: Can you recommend workout playlists?",
            "[2023/05/30 (Tue) 10:51] user: I started taking a BodyPump class on Mondays.",
            "[2023/05/30 (Tue) 10:51] user: I mix my routine up by attending different classes.",
        ]
    )
    selection = select_text_hierarchy_excerpt(
        "mem-stem", text, "How many fitness classes do I attend in a typical week?", 420
    )
    assert selection is not None
    excerpt, provenance = selection
    assert "BodyPump class on Mondays" in excerpt
    assert len(excerpt) <= 420
    assert _reconstruct(text, provenance["char_ranges"]) == excerpt


def test_conversation_excerpt_falls_back_to_query_window_for_oversized_message():
    text = (
        "[2023/05/30 (Tue) 15:30] assistant: "
        + ("intro filler " * 50)
        + "the secret answer is North-Star-42 "
        + ("tail filler " * 50)
    )
    selection = select_text_hierarchy_excerpt(
        "mem-long", text, "What is the secret answer North-Star?", 120
    )
    assert selection is not None
    excerpt, provenance = selection
    assert len(excerpt) <= 120
    assert provenance["truncated_span"] is True
    assert provenance["hierarchy_source"] == "role_message_spans"


def test_result_excerpt_budget_reallocation_is_bounded_and_disabled_for_small_caps():
    from types import SimpleNamespace

    from hippocampai.retrieval.retriever import HybridRetriever as Retriever

    default_retriever = SimpleNamespace(excerpt_max_chars=1800)
    sorted_budgets = {
        retriever_index + 1: budget
        for retriever_index, budget in enumerate((6000, 3600, 1800, 1800, 1800))
        for budget in (
            Retriever._result_excerpt_budget(
                default_retriever, retriever_index, assistant_intent=True
            ),
        )
    }
    assert sorted_budgets == {1: 6000, 2: 3600, 3: 1800, 4: 1800, 5: 1800}
    assert Retriever._result_excerpt_budget(
        default_retriever, 0, assistant_intent=False
    ) == 4200
    assert Retriever._result_excerpt_budget(
        default_retriever, 1, assistant_intent=False
    ) == 2100
    assert Retriever._result_excerpt_budget(
        default_retriever, 2, assistant_intent=False
    ) == 1800
    assert Retriever._result_excerpt_budget(
        default_retriever, 5, assistant_intent=False
    ) == 600
    assert Retriever._result_excerpt_budget(
        default_retriever, 9, assistant_intent=True
    ) == 600
    small = SimpleNamespace(excerpt_max_chars=120)
    for idx in range(5):
        assert Retriever._result_excerpt_budget(small, idx, assistant_intent=True) == 120
        assert Retriever._result_excerpt_budget(small, idx, assistant_intent=False) == 120


def test_non_conversation_hierarchy_excerpt_keeps_legacy_span_source():
    text = "lighthouse launch code is North-Star-42\ngrocery list: apples, pears"
    from hippocampai.hierarchy import build_hierarchy_metadata

    hierarchy = build_hierarchy_metadata("mem-plain", text, "user-1")
    selection = select_hierarchy_excerpt(
        {"id": "mem-plain", "text": text, "hierarchy": hierarchy},
        "lighthouse launch code",
        220,
    )
    assert selection is not None
    excerpt, provenance = selection
    assert "North-Star-42" in excerpt
    assert provenance["hierarchy_source"] == "hierarchy_spans"
