"""Exact identifier/phrase extraction and lexical matching helpers."""

from __future__ import annotations

import re
from typing import Iterable

_QUOTED_RE = re.compile(r'"([^"\n]{2,256})"|\'([^\'\n]{2,256})\'')
# A single linear tokenizer over identifier characters. Extracting/filtering
# tokens manually avoids nested quantifiers that can cause super-linear regex
# backtracking on user-controlled strings such as repeated hyphens.
_IDENTIFIER_TOKEN_RE = re.compile(r"[A-Za-z0-9_.:/@-]+")
_PROPER_NAME_RE = re.compile(r"[A-Z][a-z]{1,}(?:\s+[A-Z][a-z]{1,}){1,4}")
_HAS_DIGIT_RE = re.compile(r"[0-9]")
_HAS_ALPHA_RE = re.compile(r"[A-Za-z]")
_HAS_SEPARATOR_RE = re.compile(r"[_.:/@-]")
_TOKEN_SEPARATORS = frozenset("_.:/@-")
_STOP_IDENTIFIERS = {"http", "https", "www"}
_MAX_IDENTIFIERS = 32
_MAX_IDENTIFIER_LENGTH = 128
# Linear scanner: allowed token characters, any non-letter token character
# (digits/separators), and leading/trailing punctuation stripped from tokens.
# Scanning only non-letter token chars skips pure-alpha prose words in C regex
# while expanding token boundaries in one bounded pass.
_TOKEN_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.:/@-"
)
_TOKEN_STRIP_CHARS = ".,;:()[]{}<>\"'"
_NON_ALPHA_TOKEN_CHAR_RE = re.compile(r"[0-9_.:/@-]")


def _bounded(value: str, limit: int = _MAX_IDENTIFIER_LENGTH) -> str:
    return value[:limit]


def _symbol_fragments(token: str) -> list[str]:
    """Split a raw token into bounded candidate identifiers containing separators."""
    token = token.strip(".,;:()[]{}<>\"'")
    if len(token) < 4 or len(token) > 512:
        token = token[:512]
    lower = token.lower()
    if _HAS_ALPHA_RE.search(lower) is None:
        return []
    if _HAS_SEPARATOR_RE.search(token) is None:
        return []
    return [_bounded(lower)]


def _proper_name_phrases(query: str) -> list[str]:
    """Extract bounded capitalized multi-word names without nested quantifiers."""
    found: list[str] = []
    for matched in _PROPER_NAME_RE.findall(query[:10000]):
        phrase = " ".join(matched.split()).lower()
        if phrase:
            found.append(_bounded(phrase))
    return found

def _extract_linear_tokens(query: str) -> list[str]:
    """Return identifier/number candidates using a linear scan."""
    found: list[str] = []
    length = len(query)
    cursor = 0
    for match in _NON_ALPHA_TOKEN_CHAR_RE.finditer(query):
        position = match.start()
        if position < cursor:
            continue
        start = position
        while start > 0 and query[start - 1] in _TOKEN_CHARS:
            start -= 1
        end = position + 1
        while end < length and query[end] in _TOKEN_CHARS:
            end += 1
        cursor = end
        raw_token = query[start:end]
        if len(raw_token) < 3:
            continue
        token = (
            raw_token.strip(_TOKEN_STRIP_CHARS)
            if raw_token[0] in _TOKEN_STRIP_CHARS or raw_token[-1] in _TOKEN_STRIP_CHARS
            else raw_token
        )
        if len(token) < 3:
            continue
        # Pure alphabetic words are handled by proper-name phrase extraction.
        if token.isalpha():
            continue
        lower = token.lower()
        if lower in _STOP_IDENTIFIERS:
            continue
        if _HAS_SEPARATOR_RE.search(token) is not None:
            if _HAS_ALPHA_RE.search(token) is not None:
                found.extend(_symbol_fragments(token))
            continue
        if _HAS_DIGIT_RE.search(token) is not None:
            found.append(_bounded(lower))
    return found

def extract_identifiers(query: str) -> list[str]:
    """Extract quoted phrases, numeric/symbolic ids and proper-name phrases."""
    if not query:
        return []
    bounded_query = query[:10000]
    found: list[str] = []
    for match in _QUOTED_RE.finditer(bounded_query):
        phrase = (match.group(1) or match.group(2) or "").strip().lower()
        if 2 <= len(phrase) <= _MAX_IDENTIFIER_LENGTH:
            found.append(phrase)
    found.extend(_extract_linear_tokens(bounded_query))
    found.extend(_proper_name_phrases(bounded_query))
    unique = sorted(set(found), key=lambda item: (-len(item), item))
    return unique[:_MAX_IDENTIFIERS]


def exact_identifier_score(identifiers: Iterable[str], text: str) -> float:
    """Fraction of identifiers present as exact case-insensitive substrings."""
    idents = [item for item in identifiers if item]
    if not idents or not text:
        return 0.0
    lowered = text.lower()
    matched = sum(1 for item in idents if item in lowered)
    return matched / len(idents)


def augment_ranking_with_identifiers(
    ranking: list[tuple[str, float]],
    corpus: list[tuple[str, str]],
    identifiers: list[str],
    top_k: int,
) -> list[tuple[str, float]]:
    """Place exact identifier matches at the front of a lexical ranking (bounded)."""
    if not identifiers or top_k <= 0:
        return ranking[:top_k]
    existing_scores = {doc_id: score for doc_id, score in ranking}
    exact_matches: list[tuple[float, str, float]] = []
    for doc_id, text in corpus:
        score = exact_identifier_score(identifiers, text)
        if score > 0:
            base_score = existing_scores.get(doc_id, 0.0)
            exact_matches.append((score, doc_id, base_score))
    if not exact_matches:
        return ranking[:top_k]
    exact_matches.sort(key=lambda item: (-item[0], -item[2], item[1]))
    exact_ids = {doc_id for _, doc_id, _ in exact_matches}
    boosted = [(doc_id, max(base, score) + score) for score, doc_id, base in exact_matches]
    remainder = [(doc_id, score) for doc_id, score in ranking if doc_id not in exact_ids]
    return (boosted + remainder)[:top_k]
