"""Exact identifier/phrase extraction and lexical matching helpers."""

from __future__ import annotations

import re
from typing import Iterable

_QUOTED_RE = re.compile(r'"([^"\n]{2,256})"|\'([^\'\n]{2,256})\'')
# A single linear tokenizer over identifier characters. Extracting/filtering
# tokens manually avoids nested quantifiers that can cause super-linear regex
# backtracking on user-controlled strings such as repeated hyphens.
_IDENTIFIER_TOKEN_RE = re.compile(r"[A-Za-z0-9_.:/@-]+")
_TOKEN_SEPARATORS = frozenset("_.:/@-")
_STOP_IDENTIFIERS = {"http", "https", "www"}
_MAX_IDENTIFIERS = 32
_MAX_IDENTIFIER_LENGTH = 128


def _bounded(value: str, limit: int = _MAX_IDENTIFIER_LENGTH) -> str:
    return value[:limit]


def _symbol_fragments(token: str) -> list[str]:
    """Split a raw token into bounded candidate identifiers containing separators."""
    token = token.strip(".,;:()[]{}<>\"'")
    if len(token) < 4 or len(token) > 512:
        token = token[:512]
    lower = token.lower()
    if not any(ch.isalpha() for ch in lower):
        return []
    if not any(ch in _TOKEN_SEPARATORS for ch in token):
        return []
    # Reject tokens made only of punctuation/separator repetitions.
    if not any(ch.isalnum() for ch in token):
        return []
    return [_bounded(lower)]


def _proper_name_phrases(query: str) -> list[str]:
    """Extract bounded capitalized multi-word names without nested quantifiers."""
    found: list[str] = []
    current: list[str] = []
    for raw in query.split():
        cleaned = raw.strip(".,;:()[]{}<>\"'!?")
        is_cap = (
            len(cleaned) >= 2
            and cleaned[0].isupper()
            and cleaned[1:].islower()
            and cleaned.isalpha()
        )
        if is_cap:
            current.append(cleaned)
            if len(current) >= 5:
                phrase = " ".join(current).lower()
                found.append(_bounded(phrase))
                current = current[-1:]
        else:
            if len(current) >= 2:
                found.append(_bounded(" ".join(current).lower()))
            current = []
    if len(current) >= 2:
        found.append(_bounded(" ".join(current).lower()))
    return found


def _extract_linear_tokens(query: str) -> list[str]:
    """Return identifier/number candidates using a linear scan."""
    found: list[str] = []
    for match in _IDENTIFIER_TOKEN_RE.finditer(query):
        token = match.group(0).strip(".,;:()[]{}<>\"'")
        if not token or len(token) < 3:
            continue
        lower = token.lower()
        if lower in _STOP_IDENTIFIERS:
            continue
        has_alpha = any(ch.isalpha() for ch in token)
        has_digit = any(ch.isdigit() for ch in token)
        has_separator = any(ch in _TOKEN_SEPARATORS for ch in token)
        if has_separator and has_alpha:
            found.extend(_symbol_fragments(token))
        elif has_digit and has_alpha:
            found.append(_bounded(lower))
        elif has_digit and len(token) >= 3:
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
