"""Deterministic multi-hop, temporal and knowledge-update query analysis.

The planner is intentionally local/deterministic (no LLM): retrieval can use it
to decompose conjunctive queries, identify entities/dates/update cues, and make
per-query rerank/diversity decisions without changing every query's budget.

All parsing is bounded and linear in the clipped query length. Entity and
clause extraction use explicit character/word scanners rather than ambiguous
regular expressions, so adversarial user input cannot cause super-linear
backtracking.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

MAX_QUERY_CHARS = 32768
DEFAULT_QUERY_MAX_CHARS = 4096
MAX_QUERY_TOKENS = 2048
DEFAULT_QUERY_MAX_TOKENS = 512
MAX_ENTITIES = 16
MAX_CLAUSES = 4
MAX_TEMPORAL_TERMS = 16
MAX_ALIAS_CANDIDATES = 512
MAX_ALIAS_TEXT_CHARS = 4096

_MONTH_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
    re.IGNORECASE,
)
_DATE_RE = re.compile(
    r"\b(?:\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b"
)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_ENTITY_TAIL_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'’-"
)
_WHITESPACE = frozenset(" \t\r\n\f\v\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000")
_SENTENCE_START_STOP = frozenset(
    {
        "what",
        "when",
        "where",
        "who",
        "why",
        "how",
        "did",
        "does",
        "do",
        "is",
        "are",
        "was",
        "were",
        "which",
        "can",
        "could",
        "would",
        "should",
        "the",
        "a",
        "an",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "and",
        "but",
        "if",
        "compare",
        "tell",
        "show",
        "list",
        "give",
        "explain",
        "find",
        "describe",
        "summarize",
        "what's",
        "who's",
    }
)
_RELATIVE_SINGLE = frozenset(
    {
        "yesterday",
        "today",
        "tomorrow",
        "ago",
        "before",
        "after",
        "earlier",
        "later",
        "recently",
        "currently",
        "now",
        "then",
        "first",
        "last",
    }
)
_RELATIVE_MODIFIERS = frozenset({"last", "next", "this"})
_RELATIVE_UNITS = frozenset(
    {"week", "month", "year", "summer", "winter", "spring", "fall", "autumn"}
)
_UPDATE_CUES = (
    "latest",
    "current",
    "currently",
    "now",
    "updated",
    "changed",
    "previously",
    "formerly",
    "no longer",
    "newest",
    "most recent",
    "still",
    "anymore",
    "used to",
)
_MULTI_HOP_CUES = (
    "both",
    "compare",
    "comparison",
    "difference",
    "differences",
    "versus",
    "respectively",
    "together",
    "across sessions",
    "timeline",
    "before and after",
    "how many sessions",
    "which session",
)
# Generic temporal/relational chain cues that often join two retrieval
# hops (e.g. an event and what followed/preceded it). Splitting is bounded and
# only applied when both sides carry substantive query content.
_TEMPORAL_CHAIN_CUES = frozenset(
    {
        "before",
        "after",
        "when",
        "while",
        "then",
        "until",
        "since",
        "during",
        "following",
    }
)
_PRONOUNS = frozenset(
    {"she", "he", "they", "her", "his", "their", "hers", "theirs", "them", "him"}
)
_SIMPLE_AND_CUES = frozenset(
    {
        "what",
        "who",
        "when",
        "where",
        "why",
        "how",
        "did",
        "does",
        "do",
        "is",
        "was",
        "were",
        "has",
        "have",
    }
)

# Query-shape cues for aggregative / multi-evidence questions that are not
# explicit comparisons or conjunction decompositions (e.g. "What activities
# does Melanie partake in?", "Where has Melanie camped?"). These only enable
# bounded cheap facet retrieval variants; they never increase cross-encoder
# pair budgets globally.
_AGGREGATION_PLURAL_NOUNS = frozenset(
    {
        "activities",
        "hobbies",
        "interests",
        "books",
        "items",
        "events",
        "places",
        "cities",
        "countries",
        "people",
        "subjects",
        "ways",
        "changes",
        "symbols",
        "instruments",
        "artists",
        "bands",
        "pets",
        "names",
        "foods",
        "sports",
        "movies",
        "shows",
        "things",
        "languages",
        "skills",
        "classes",
        "courses",
        "tools",
        "games",
        "songs",
        "topics",
        "achievements",
        "challenges",
        "traditions",
        "holidays",
        "trips",
        "vacations",
        "children",
        "kids",
        "festivals",
        "concerts",
        "competitions",
    }
)
_AGGREGATION_CUES = (
    "both",
    "shared",
    "together",
    "in common",
    "what activities",
    "where has",
    "who supports",
    "what are some",
    "what types",
    "which cities",
    "which events",
    "what symbols",
    "what instruments",
    "what artist",
    "what people",
    "what subjects",
)
_FACET_STOP = frozenset(
    {
        "what",
        "who",
        "when",
        "where",
        "why",
        "how",
        "which",
        "whom",
        "whose",
        "does",
        "do",
        "did",
        "has",
        "have",
        "had",
        "is",
        "are",
        "was",
        "were",
        "will",
        "would",
        "can",
        "could",
        "should",
        "the",
        "a",
        "an",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "about",
        "from",
        "by",
        "as",
        "and",
        "or",
        "but",
        "that",
        "this",
        "these",
        "those",
        "she",
        "he",
        "they",
        "her",
        "his",
        "their",
        "them",
        "him",
        "you",
        "it",
        "its",
        "s",
        "t",
        "recently",
        "often",
        "ever",
        "some",
        "any",
    }
)


@dataclass(frozen=True)
class QueryPlan:
    original: str
    subqueries: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    temporal_terms: list[str] = field(default_factory=list)
    multi_hop: bool = False
    comparison: bool = False
    knowledge_update: bool = False
    has_pronouns: bool = False
    aggregation: bool = False
    facet_queries: list[str] = field(default_factory=list)
    temporal_chain: bool = False

    @property
    def scoring_temporal_terms(self) -> list[str]:
        """Absolute date/month/year tokens suitable for evidence-date boosting."""
        if not self.temporal_terms:
            return []
        month_pattern = re.compile(
            r"^(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
            r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
            r"dec(?:ember)?)$",
            re.IGNORECASE,
        )
        return [
            term
            for term in self.temporal_terms
            if any(ch.isdigit() for ch in term) or month_pattern.match(term)
        ]

    @property
    def lexical_query(self) -> str:
        parts = [self.original, *self.subqueries[1:], *self.entities]
        return " ".join(dict.fromkeys(part.strip() for part in parts if part and part.strip()))

    @property
    def requires_deeper_rerank(self) -> bool:
        # Selective deeper reranking is reserved for genuinely conjunctive /
        # comparison / multi-entity queries; temporal single-target and update
        # queries use cheaper targeted recency/date scoring instead of paying a
        # global candidate-count increase.
        # Only explicit comparison requests increase the cross-encoder pair
        # budget. Decomposed conjunctive queries still expand lexical/dense
        # query text, but keeping them at the balanced pair budget avoids
        # pushing the P95 tail above the latency target.
        return bool(self.comparison)

    def summary(self) -> dict[str, Any]:
        return {
            "subqueries": list(self.subqueries),
            "entities": list(self.entities),
            "temporal_terms": list(self.temporal_terms),
            "multi_hop": self.multi_hop,
            "comparison": self.comparison,
            "knowledge_update": self.knowledge_update,
            "has_pronouns": self.has_pronouns,
            "aggregation": self.aggregation,
            "facet_queries": list(self.facet_queries),
            "requires_deeper_rerank": self.requires_deeper_rerank,
        }


def _clean_clause(value: str) -> str:
    return " ".join((value or "").split()).strip(" ,;")


def _clip_query(
    value: str,
    *,
    max_chars: int = DEFAULT_QUERY_MAX_CHARS,
    max_tokens: int = DEFAULT_QUERY_MAX_TOKENS,
) -> str:
    """Bound query characters and whitespace-separated tokens in linear time."""
    text = value or ""
    char_limit = max(1, min(MAX_QUERY_CHARS, int(max_chars or DEFAULT_QUERY_MAX_CHARS)))
    token_limit = max(1, min(MAX_QUERY_TOKENS, int(max_tokens or DEFAULT_QUERY_MAX_TOKENS)))
    if len(text) > char_limit:
        text = text[:char_limit]
    tokens_seen = 0
    in_token = False
    for index, ch in enumerate(text):
        if ch.isspace():
            in_token = False
            continue
        if not in_token:
            if tokens_seen >= token_limit:
                return text[:index].rstrip()
            tokens_seen += 1
            in_token = True
    return text


def query_within_limits(
    query: str,
    *,
    max_chars: int = DEFAULT_QUERY_MAX_CHARS,
    max_tokens: int = DEFAULT_QUERY_MAX_TOKENS,
) -> bool:
    """Return whether *query* is within configured character/token budgets."""
    text = query or ""
    if len(text) > max(1, int(max_chars)):
        return False
    token_limit = max(1, int(max_tokens))
    tokens = 0
    in_token = False
    for ch in text:
        if ch.isspace():
            in_token = False
            continue
        if not in_token:
            tokens += 1
            if tokens > token_limit:
                return False
            in_token = True
    return True


def _word_tokens(text: str) -> list[tuple[str, int, int]]:
    """Return ``(lower_word, start, end)`` tokens in one linear pass.

    Word characters are ASCII letters/digits plus underscore; punctuation such
    as ``;`` or ``,`` is returned as its own single-character token so clause
    connectors that require an exact comma can be distinguished from phrases.
    """
    tokens: list[tuple[str, int, int]] = []
    index = 0
    length = len(text)
    while index < length:
        ch = text[index]
        if ch.isascii() and (ch.isalnum() or ch == "_"):
            start = index
            index += 1
            while index < length:
                nxt = text[index]
                if nxt.isascii() and (nxt.isalnum() or nxt == "_"):
                    index += 1
                else:
                    break
            tokens.append((text[start:index].casefold(), start, index))
            continue
        if ch in ";,":
            tokens.append((ch, index, index + 1))
        index += 1
    return tokens


def _only_whitespace(text: str, start: int, end: int) -> bool:
    if start >= end:
        return True
    return all(ch.isspace() for ch in text[start:end])


def _connector_split_spans(
    original: str, tokens: list[tuple[str, int, int]]
) -> list[tuple[int, int]]:
    """Find clause connector token-index spans using a bounded linear scan."""
    spans: list[tuple[int, int]] = []
    index = 0
    count = len(tokens)
    while index < count:
        word = tokens[index][0]
        if word == ";":
            spans.append((index, index + 1))
            index += 1
            continue
        if word in {"while", "whereas"}:
            spans.append((index, index + 1))
            index += 1
            continue
        if word == "," and index + 1 < count and tokens[index + 1][0] == "and":
            spans.append((index, index + 2))
            index += 2
            continue
        if word == "and" and index + 1 < count:
            next_word, next_start, _next_end = tokens[index + 1]
            between = original[tokens[index][2] : next_start]
            gap_has_whitespace = bool(between) and _only_whitespace(
                original, tokens[index][2], next_start
            )
            if next_word == "then" and gap_has_whitespace:
                spans.append((index, index + 2))
                index += 2
                continue
        if word == "as" and index + 2 < count:
            if (
                tokens[index + 1][0] == "well"
                and tokens[index + 2][0] == "as"
                and _only_whitespace(
                    original, tokens[index][2], tokens[index + 1][1]
                )
                and _only_whitespace(
                    original, tokens[index + 1][2], tokens[index + 2][1]
                )
            ):
                spans.append((index, index + 3))
                index += 3
                continue
        index += 1
    return spans


def _split_on_connectors(original: str, tokens: list[tuple[str, int, int]]) -> list[str]:
    spans = _connector_split_spans(original, tokens)
    if not spans:
        return [original]
    pieces: list[str] = []
    cursor = 0
    for first_idx, last_idx in spans:
        start = tokens[first_idx][1]
        end = tokens[last_idx - 1][2]
        pieces.append(original[cursor:start])
        cursor = end
    pieces.append(original[cursor:])
    return pieces


def _split_simple_and(original: str, tokens: list[tuple[str, int, int]]) -> list[str]:
    split_spans: list[tuple[int, int]] = []
    for index in range(len(tokens) - 1):
        word, start, end = tokens[index]
        if word != "and":
            continue
        if tokens[index + 1][0] not in _SIMPLE_AND_CUES:
            continue
        before_start = tokens[index - 1][2] if index > 0 else 0
        gap_before = original[before_start:start]
        gap_after = original[end : tokens[index + 1][1]]
        if (
            gap_before
            and _only_whitespace(original, before_start, start)
            and gap_after
            and _only_whitespace(original, end, tokens[index + 1][1])
        ):
            split_spans.append((start, end))
    if not split_spans:
        return [original]
    pieces: list[str] = []
    cursor = 0
    for start, end in split_spans:
        pieces.append(original[cursor:start])
        cursor = end
    pieces.append(original[cursor:])
    return pieces


def _temporal_chain_parts(
    original: str, tokens: list[tuple[str, int, int]]
) -> list[str]:
    """Split a relational/temporal chain into bounded aspect clauses."""
    parts: list[str] = []
    for index, (word, start, end) in enumerate(tokens):
        if word not in _TEMPORAL_CHAIN_CUES:
            continue
        if index == 0 or index + 1 >= len(tokens):
            continue
        prefix = _clean_clause(original[:start]).rstrip("?.!")
        suffix = _clean_clause(original[end:]).strip(" ?.!")
        if len(prefix.split()) < 3 or len(suffix.split()) < 2:
            continue
        for part in (prefix, suffix):
            if part and part.casefold() != original.casefold():
                parts.append(part)
        if len(parts) >= MAX_CLAUSES - 1:
            break
    return parts


def _decompose(query: str) -> list[str]:
    original = _clean_clause(query)
    if not original:
        return []
    tokens = _word_tokens(original)
    parts: list[str] = []
    for chunk in _split_on_connectors(original, tokens):
        chunk = _clean_clause(chunk)
        if len(chunk.split()) >= 3:
            parts.append(chunk)
    if len(parts) <= 1:
        parts = []
        for chunk in _split_simple_and(original, tokens):
            chunk = _clean_clause(chunk)
            if len(chunk.split()) >= 3:
                parts.append(chunk)
    # Ensure the full query is always first; keep clauses bounded and unique.
    clauses = [original]
    seen = {original.casefold()}
    for part in parts:
        folded = part.casefold()
        if folded not in seen:
            seen.add(folded)
            clauses.append(part)
        if len(clauses) >= MAX_CLAUSES:
            break
    return clauses[:MAX_CLAUSES]


def _is_entity_tail(ch: str) -> bool:
    return ch in _ENTITY_TAIL_CHARS


def _entity_phrases(text: str) -> list[str]:
    """Linear-time replacement for the former capitalized-phrase regex."""
    phrases: list[str] = []
    length = len(text)
    index = 0
    while index < length:
        ch = text[index]
        if ch not in _ENTITY_TAIL_CHARS:
            index += 1
            continue
        run_start = index
        index += 1
        while index < length and text[index] in _ENTITY_TAIL_CHARS:
            index += 1
        run_end = index
        if run_end - run_start < 2:
            continue
        if not ("A" <= text[run_start] <= "Z"):
            continue
        phrase_end = run_end
        look = run_end
        while look < length:
            ws_start = look
            while look < length and text[look].isspace():
                look += 1
            if look == ws_start or look >= length:
                break
            if not ("A" <= text[look] <= "Z"):
                break
            next_start = look
            look += 1
            while look < length and text[look] in _ENTITY_TAIL_CHARS:
                look += 1
            if look - next_start < 2:
                break
            phrase_end = look
        phrases.append(text[run_start:phrase_end])
        index = phrase_end
    return phrases


def _entities(query: str) -> list[str]:
    entities: list[str] = []
    seen: set[str] = set()
    for phrase in _entity_phrases(query or ""):
        cleaned = phrase.strip()
        words = cleaned.split()
        while words and words[0].casefold() in _SENTENCE_START_STOP:
            words.pop(0)
        cleaned = " ".join(words).strip(" ,.;:")
        # Normalize possessives so alias/entity-conditioned lookups match the
        # canonical name in evidence ("Caroline's" -> "Caroline", "kids'" -> "kids").
        if cleaned:
            last = cleaned.split()[-1]
            if last.casefold().endswith("'s") or last.casefold().endswith("’s"):
                tail = cleaned[: -2]
                cleaned = tail
            elif last.endswith("'") and len(last) > 1:
                cleaned = cleaned[:-1]
        if not cleaned or cleaned.casefold() == "i":
            continue
        # Ignore single-letter or all-uppercase generic cue tokens.
        if len(cleaned) < 2:
            continue
        folded = cleaned.casefold()
        if folded not in seen:
            seen.add(folded)
            entities.append(cleaned)
            if len(entities) >= MAX_ENTITIES:
                break
    return entities


def _find_token_phrase(tokens: list[tuple[str, int, int]], phrase_words: tuple[str, ...]) -> bool:
    """Return whether consecutive word tokens equal *phrase_words*."""
    want = len(phrase_words)
    if want == 0 or len(tokens) < want:
        return False
    limit = len(tokens) - want + 1
    for start in range(limit):
        matched = True
        for offset in range(want):
            if tokens[start + offset][0] != phrase_words[offset]:
                matched = False
                break
        if matched:
            return True
    return False


def _mentions_any(tokens: list[tuple[str, int, int]], phrases: Iterable[str]) -> bool:
    single_words: set[str] = set()
    multi_phrases: list[tuple[str, ...]] = []
    for phrase in phrases:
        words = tuple(phrase.split())
        if not words:
            continue
        if len(words) == 1:
            single_words.add(words[0])
        else:
            multi_phrases.append(words)
    if single_words:
        for word, _start, _end in tokens:
            if word in single_words:
                return True
    for phrase_words in multi_phrases:
        if _find_token_phrase(tokens, phrase_words):
            return True
    return False


def _relative_temporal_terms(
    query: str, tokens: list[tuple[str, int, int]]
) -> list[str]:
    terms: list[str] = []
    index = 0
    count = len(tokens)
    while index < count:
        word, start, end = tokens[index]
        if word in _RELATIVE_MODIFIERS and index + 1 < count:
            unit_word, _unit_start, unit_end = tokens[index + 1]
            if unit_word in _RELATIVE_UNITS:
                terms.append(query[start:unit_end])
                index += 2
                continue
        if word in _RELATIVE_SINGLE:
            terms.append(query[start:end])
        index += 1
    return terms


def _temporal_terms(query: str) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for pattern in (_DATE_RE, _MONTH_RE, _YEAR_RE):
        for match in pattern.finditer(query or ""):
            value = match.group(0).strip()
            folded = value.casefold()
            if value and folded not in seen:
                seen.add(folded)
                terms.append(value)
                if len(terms) >= MAX_TEMPORAL_TERMS:
                    return terms
    for value in _relative_temporal_terms(query or "", _word_tokens(query or "")):
        folded = value.casefold()
        if folded not in seen:
            seen.add(folded)
            terms.append(value)
            if len(terms) >= MAX_TEMPORAL_TERMS:
                break
    return terms


def _facet_queries(
    original: str,
    entities: list[str],
    tokens: list[tuple[str, int, int]],
    *,
    aggregation: bool,
    comparison: bool,
) -> list[str]:
    """Build bounded entity/focus query variants for multi-evidence questions."""
    if not (aggregation or comparison):
        return []
    content: list[str] = []
    seen: set[str] = set()
    for word, _start, _end in tokens:
        if len(word) < 2 or word in _FACET_STOP:
            continue
        if word.isdigit():
            continue
        folded = word.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        content.append(word)
        if len(content) >= 8:
            break
    variants: list[str] = []
    for entity in entities[:2]:
        entity_words = [
            word for word in entity.split() if len(word) >= 2 and word.casefold() not in _FACET_STOP
        ]
        if not entity_words:
            continue
        folded_entity = {word.casefold() for word in entity_words}
        rest = [word for word in content if word.casefold() not in folded_entity]
        if not rest:
            continue
        variant = " ".join([*entity_words, *rest[:5]])
        if variant.casefold() != " ".join(original.casefold().split()):
            variants.append(variant)
        if len(variants) >= 2:
            break
    if not variants:
        focus = " ".join(content[:6])
        if focus and focus.casefold() != " ".join(original.casefold().split()):
            variants.append(focus)
    return variants


def analyze_query(
    query: str,
    *,
    max_chars: int = DEFAULT_QUERY_MAX_CHARS,
    max_tokens: int = DEFAULT_QUERY_MAX_TOKENS,
    include_temporal_chain: bool = False,
) -> QueryPlan:
    """Analyze *query* for decomposition, entities, temporal/update cues."""
    original = _clip_query(
        (query or "").strip(), max_chars=max_chars, max_tokens=max_tokens
    )
    tokens = _word_tokens(original)
    subqueries = _decompose(original)
    temporal_chain = False
    if include_temporal_chain:
        temporal_parts = _temporal_chain_parts(original, tokens)
        if temporal_parts:
            seen = {clause.casefold() for clause in subqueries}
            for part in temporal_parts:
                folded = part.casefold()
                if folded in seen or len(subqueries) >= MAX_CLAUSES:
                    continue
                seen.add(folded)
                subqueries.append(part)
            temporal_chain = any(part in subqueries[1:] for part in temporal_parts)
    comparison = _mentions_any(tokens, _MULTI_HOP_CUES) or _find_token_phrase(
        tokens, ("vs",)
    )
    words = [word for word, _start, _end in tokens]
    aggregation = (
        comparison
        or any(word in _AGGREGATION_PLURAL_NOUNS for word in words)
        or _mentions_any(tokens, _AGGREGATION_CUES)
    )
    multi_hop = comparison or len(subqueries) > 1
    temporal = _temporal_terms(original)
    update = _mentions_any(tokens, _UPDATE_CUES)
    pronouns = any(word in _PRONOUNS for word, _start, _end in tokens)
    entities = _entities(original)
    facets = _facet_queries(
        original,
        entities,
        tokens,
        aggregation=aggregation,
        comparison=comparison,
    )
    return QueryPlan(
        original=original,
        subqueries=subqueries,
        entities=entities,
        temporal_terms=temporal,
        multi_hop=multi_hop,
        comparison=comparison,
        knowledge_update=update,
        has_pronouns=pronouns,
        aggregation=aggregation,
        facet_queries=facets,
        temporal_chain=temporal_chain,
    )


_MONTH_NAMES = frozenset(
    {
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    }
)
_MONTH_NUMBERS = {
    "january": "1",
    "february": "2",
    "march": "3",
    "april": "4",
    "may": "5",
    "june": "6",
    "july": "7",
    "august": "8",
    "september": "9",
    "october": "10",
    "november": "11",
    "december": "12",
    "jan": "1",
    "feb": "2",
    "mar": "3",
    "apr": "4",
    "jun": "6",
    "jul": "7",
    "aug": "8",
    "sep": "9",
    "sept": "9",
    "oct": "10",
    "nov": "11",
    "dec": "12",
}
_ISO_DATE_PARTS_RE = re.compile(r"^(\d{4})[-/](\d{1,2})(?:[-/](\d{1,2}))?$")
_US_DATE_PARTS_RE = re.compile(r"^(\d{1,2})[-/](\d{1,2})[-/](\d{2,4})$")


def _normalize_entity_key(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", str(value or "").casefold())
    return " ".join(cleaned.split())


def _edit_distance_one(left: str, right: str) -> bool:
    """Bounded one-edit (insert/delete/substitute) match for name typos."""
    if left == right:
        return True
    if not left or not right or abs(len(left) - len(right)) > 1:
        return False
    if len(left) == len(right):
        return sum(1 for a, b in zip(left, right) if a != b) == 1
    shorter, longer = (left, right) if len(left) < len(right) else (right, left)
    index = 0
    skipped = False
    for char in longer:
        if index < len(shorter) and shorter[index] == char:
            index += 1
        elif not skipped:
            skipped = True
        else:
            return False
    return index == len(shorter)


def _fuzzy_entity_equal(entity: str, candidate: str) -> bool:
    left = _normalize_entity_key(entity)
    right = _normalize_entity_key(candidate)
    if not left or not right or " " in left or " " in right:
        return False
    if left.casefold() in _MONTH_NAMES or right.casefold() in _MONTH_NAMES:
        return False
    if len(left) < 3 or len(right) < 3:
        return False
    if left[0] != right[0]:
        return False
    return _edit_distance_one(left, right)


def resolve_entity_aliases(
    entities: Iterable[str], candidate_texts: Iterable[str]
) -> dict[str, str]:
    """Resolve query entities to canonical names found in candidate evidence.

    Deterministic matching handles possessive/punctuation variants and first-name
    aliases (e.g. ``Caroline`` -> ``Caroline Smith``) without external services.
    """
    canonical_candidates: list[str] = []
    canonical_seen: set[str] = set()
    for text in candidate_texts:
        clipped = _clip_query(str(text or ""), max_chars=MAX_ALIAS_TEXT_CHARS)
        for phrase in _entity_phrases(clipped):
            normalized_phrase = " ".join(phrase.split()).strip(" ,.;:")
            if len(normalized_phrase) >= 2 and normalized_phrase not in canonical_seen:
                canonical_seen.add(normalized_phrase)
                canonical_candidates.append(normalized_phrase)
                if len(canonical_candidates) >= MAX_ALIAS_CANDIDATES:
                    break
        if len(canonical_candidates) >= MAX_ALIAS_CANDIDATES:
            break
    resolved: dict[str, str] = {}
    entity_list = list(entities)
    for entity in entity_list[:64]:
        normalized = _normalize_entity_key(entity)
        if not normalized:
            continue
        matches: list[str] = []
        fuzzy_matches: list[str] = []
        for candidate in canonical_candidates:
            cand_norm = _normalize_entity_key(candidate)
            if not cand_norm:
                continue
            if (
                normalized == cand_norm
                or cand_norm.startswith(normalized + " ")
                or " " not in normalized
                and cand_norm.split()[0] == normalized
            ):
                matches.append(candidate)
            elif _fuzzy_entity_equal(normalized, cand_norm):
                fuzzy_matches.append(candidate)
        pool = matches or fuzzy_matches
        if pool:
            # Prefer the most specific full-name alias when multiple variants
            # (e.g. "Alice" and "Alice Smith") occur in candidate evidence.
            resolved[entity] = max(
                pool, key=lambda item: (len(item.split()), len(item))
            )
    return resolved


def _temporal_term_matches(term: str, lowered_text: str) -> bool:
    folded = term.casefold().strip()
    if not folded:
        return False
    if folded in lowered_text:
        return True
    iso_match = _ISO_DATE_PARTS_RE.match(folded)
    us_match = _US_DATE_PARTS_RE.match(folded)
    if iso_match:
        year, month, day = iso_match.groups()
    elif us_match:
        month, day, year = us_match.groups()
        if len(year) == 2:
            year = ("20" if int(year) < 70 else "19") + year
    else:
        return False
    month_number = str(int(month))
    month_names = [
        name for name, number in _MONTH_NUMBERS.items() if number == month_number
    ]
    if year not in lowered_text:
        return False
    has_month = any(name in lowered_text for name in month_names) or bool(
        re.search(rf"(?<!\d)(?:0?{month_number})(?!\d)", lowered_text)
    )
    if not has_month:
        return False
    if day is None:
        return True
    day_number = str(int(day))
    return bool(re.search(rf"(?<!\d)(?:0?{day_number})(?!\d)", lowered_text))


def temporal_match_score(terms: Iterable[str], text: str) -> float:
    """Bounded [0,1] match of explicit query temporal terms in candidate text."""
    terms = [term for term in terms if term]
    if not terms:
        return 0.0
    lowered = (text or "").casefold()
    hits = sum(1 for term in terms if _temporal_term_matches(term, lowered))
    return min(1.0, hits / max(1, min(3, len(terms))))


def choose_evidence_aware_order(
    ranked: list[tuple[str, str, float]],
    *,
    max_per_session: int = 0,
    session_by_id: Optional[dict[str, Optional[str]]] = None,
    similarity_threshold: float = 0.9,
) -> list[tuple[str, str, float]]:
    """Greedy evidence-aware diversity preserving ranked order.

    Drops near-duplicate normalized texts and, when ``max_per_session > 0``,
    keeps at most that many items per session; overflow items are appended in
    original order so result count is preserved (soft diversity).
    """
    if not ranked:
        return []
    seen_time: list[str] = []
    selected: list[tuple[str, str, float]] = []
    overflow: list[tuple[str, str, float]] = []
    session_counts: dict[str, int] = {}
    session_by_id = session_by_id or {}
    for doc_id, text, score in ranked:
        normalized = " ".join((text or "").lower().split())
        if not normalized:
            continue
        duplicate = False
        for previous in seen_time:
            if normalized == previous:
                duplicate = True
                break
            if len(normalized) <= len(previous):
                shorter, longer = normalized, previous
            else:
                shorter, longer = previous, normalized
            # Check the cheap length-ratio guard before any substring scan.
            if (
                shorter
                and len(shorter) / len(longer) >= similarity_threshold
                and shorter in longer
            ):
                duplicate = True
                break
        if duplicate:
            continue
        seen_time.append(normalized)
        session = session_by_id.get(doc_id)
        if max_per_session > 0 and session is not None:
            if session_counts.get(session, 0) >= max_per_session:
                overflow.append((doc_id, text, score))
                continue
            session_counts[session] = session_counts.get(session, 0) + 1
        selected.append((doc_id, text, score))
    selected.extend(overflow)
    return selected
