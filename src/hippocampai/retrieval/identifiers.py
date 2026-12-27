"""Exact identifier/phrase extraction and lexical matching helpers."""

from __future__ import annotations

import re
from typing import Iterable

_QUOTED_RE = re.compile(r'"([^"]{2,})"|\'([^\']{2,})\'')
_NUMERIC_ID_RE = re.compile(r"[A-Za-z0-9_.:/@-]*\d[A-Za-z0-9_.:/@-]*")
_SYMBOL_ID_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-_:/@.][A-Za-z0-9]+)+")
_STOP_IDENTIFIERS = {"http", "https", "www"}


def extract_identifiers(query: str) -> list[str]:
    """Extract quoted phrases and exact identifiers from a query."""
    if not query:
        return []
    found: list[str] = []
    for match in _QUOTED_RE.finditer(query):
        phrase = (match.group(1) or match.group(2) or "").strip().lower()
        if len(phrase) >= 2:
            found.append(phrase)
    for match in _NUMERIC_ID_RE.finditer(query):
        token = match.group(0).strip(".,;:()[]{}<>\"'")
        lower = token.lower()
        if len(token) >= 3 and any(ch.isalpha() for ch in token) and lower not in _STOP_IDENTIFIERS:
            found.append(lower)
    for match in _SYMBOL_ID_RE.finditer(query):
        token = match.group(0).strip(".,;:()[]{}<>\"'").lower()
        if len(token) >= 4 and token not in _STOP_IDENTIFIERS:
            found.append(token)
    # Stable unique order, longest identifiers first when scoring/ranking.
    return sorted(set(found), key=lambda item: (-len(item), item))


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
