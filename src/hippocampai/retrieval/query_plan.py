"""Deterministic multi-hop, temporal and knowledge-update query analysis.

The planner is intentionally local/deterministic (no LLM): retrieval can use it
to decompose conjunctive queries, identify entities/dates/update cues, and make
per-query rerank/diversity decisions without changing every query's budget.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

_MONTH_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
    re.IGNORECASE,
)
_DATE_RE = re.compile(
    r"\b(?:\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b"
)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_RELATIVE_TEMPORAL_RE = re.compile(
    r"\b(?:yesterday|today|tomorrow|last\s+(?:week|month|year|summer|winter|spring|fall|autumn)|"
    r"next\s+(?:week|month|year)|this\s+(?:week|month|year)|"
    r"ago|before|after|earlier|later|recently|currently|now|then|first|last)\b",
    re.IGNORECASE,
)
_UPDATE_CUE_RE = re.compile(
    r"\b(?:latest|current|currently|now|updated|changed|previously|formerly|"
    r"no longer|newest|most recent|still|anymore|used to)\b",
    re.IGNORECASE,
)
_MULTI_HOP_CUE_RE = re.compile(
    r"\b(?:both|compare|comparison|difference|differences|versus|vs\.?|"
    r"respectively|together|across\s+sessions|timeline|before\s+and\s+after|"
    r"how\s+many\s+sessions|which\s+session)\b",
    re.IGNORECASE,
)
_CONJUNCTION_SPLIT_RE = re.compile(
    r"\s*(?:;|\s+and\s+then\s+|\s+as\s+well\s+as\s+|\s+while\s+|\s+whereas\s+|,\s+and\s+)\s*",
    re.IGNORECASE,
)
_SIMPLE_AND_RE = re.compile(r"\s+and\s+(?=(?:what|who|when|where|why|how|did|does|do|is|was|were|has|have)\b)", re.IGNORECASE)
_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-zA-Z0-9'’-]+(?:\s+[A-Z][a-zA-Z0-9'’-]+)*)\b")
_SENTENCE_START_STOP = frozenset(
    {"what", "when", "where", "who", "why", "how", "did", "does", "do", "is", "are", "was", "were", "which", "can", "could", "would", "should", "the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "but", "if", "what's", "who's"}
)
_PRONOUN_RE = re.compile(r"\b(?:she|he|they|her|his|their|hers|theirs|them|him)\b", re.IGNORECASE)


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
            "requires_deeper_rerank": self.requires_deeper_rerank,
        }


def _clean_clause(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip(" ,;")


def _decompose(query: str) -> list[str]:
    original = _clean_clause(query)
    if not original:
        return []
    parts: list[str] = []
    for chunk in _CONJUNCTION_SPLIT_RE.split(original):
        chunk = _clean_clause(chunk)
        if len(chunk.split()) >= 3:
            parts.append(chunk)
    if len(parts) <= 1:
        parts = []
        for chunk in _SIMPLE_AND_RE.split(original):
            chunk = _clean_clause(chunk)
            if len(chunk.split()) >= 3:
                parts.append(chunk)
    # Ensure the full query is always first; keep clauses bounded and unique.
    clauses = [original]
    for part in parts:
        if part.casefold() != original.casefold() and part.casefold() not in {
            existing.casefold() for existing in clauses
        }:
            clauses.append(part)
    return clauses[:4]


def _entities(query: str) -> list[str]:
    entities: list[str] = []
    for match in _ENTITY_RE.finditer(query or ""):
        phrase = match.group(0).strip()
        words = phrase.split()
        while words and words[0].casefold() in _SENTENCE_START_STOP:
            words.pop(0)
        cleaned = " ".join(words).strip(" ,.;:")
        if not cleaned or cleaned.casefold() == "i":
            continue
        # Ignore single-letter or all-uppercase generic cue tokens.
        if len(cleaned) < 2:
            continue
        if cleaned.casefold() not in {item.casefold() for item in entities}:
            entities.append(cleaned)
    return entities[:16]


def _temporal_terms(query: str) -> list[str]:
    terms: list[str] = []
    for pattern in (_DATE_RE, _MONTH_RE, _YEAR_RE, _RELATIVE_TEMPORAL_RE):
        for match in pattern.finditer(query or ""):
            value = match.group(0).strip()
            if value and value.casefold() not in {item.casefold() for item in terms}:
                terms.append(value)
    return terms[:16]


def analyze_query(query: str) -> QueryPlan:
    """Analyze *query* for decomposition, entities, temporal/update cues."""
    original = (query or "").strip()
    subqueries = _decompose(original)
    comparison = bool(_MULTI_HOP_CUE_RE.search(original))
    multi_hop = comparison or len(subqueries) > 1
    temporal = _temporal_terms(original)
    update = bool(_UPDATE_CUE_RE.search(original))
    return QueryPlan(
        original=original,
        subqueries=subqueries,
        entities=_entities(original),
        temporal_terms=temporal,
        multi_hop=multi_hop,
        comparison=comparison,
        knowledge_update=update,
        has_pronouns=bool(_PRONOUN_RE.search(original)),
    )


def resolve_entity_aliases(
    entities: Iterable[str], candidate_texts: Iterable[str]
) -> dict[str, str]:
    """Resolve query entities to canonical names found in candidate evidence.

    Deterministic matching handles possessive/punctuation variants and first-name
    aliases (e.g. ``Caroline`` -> ``Caroline Smith``) without external services.
    """
    canonical_candidates: list[str] = []
    for text in candidate_texts:
        for match in _ENTITY_RE.finditer(text or ""):
            phrase = re.sub(r"\s+", " ", match.group(0)).strip(" ,.;:")
            if len(phrase) >= 2 and phrase not in canonical_candidates:
                canonical_candidates.append(phrase)
    resolved: dict[str, str] = {}
    for entity in entities:
        normalized = entity.strip(" ,.;:").casefold()
        if not normalized:
            continue
        for candidate in canonical_candidates:
            cand_norm = candidate.casefold()
            if normalized == cand_norm:
                resolved[entity] = candidate
                break
            if candidate.startswith(entity) and " " in candidate:
                resolved[entity] = candidate
                break
            if " " not in entity and cand_norm.split()[0] == normalized:
                resolved[entity] = candidate
                break
    return resolved


def temporal_match_score(terms: Iterable[str], text: str) -> float:
    """Bounded [0,1] match of explicit query temporal terms in candidate text."""
    terms = [term for term in terms if term]
    if not terms:
        return 0.0
    lowered = (text or "").casefold()
    hits = sum(1 for term in terms if term.casefold() in lowered)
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
            shorter, longer = sorted((normalized, previous), key=len)
            if shorter and shorter in longer and len(shorter) / len(longer) >= similarity_threshold:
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
