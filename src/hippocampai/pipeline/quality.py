"""Memory utility, novelty, source-trust and poisoning safeguards.

The helpers here are deterministic and local (no LLM required) so retention
decisions and ingestion trust gates are reproducible and testable offline.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from hippocampai.models.memory import Memory

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    """
    a an and are as at be been but by for from has have i in is it its of on or
    that the their them then there these they this to was were will with would
    you your we our us he she his her him my me mine
    """.split()
)

# Deliberately conservative prompt-injection/agent-confusion indicators. These
# are quarantining signals, not a claim of complete injection detection.
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_previous_instructions",
        re.compile(
            r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts?|rules?)",
            re.IGNORECASE,
        ),
    ),
    (
        "override_system_prompt",
        re.compile(
            r"(reveal|print|show|leak)\s+(the\s+|your\s+)?(system\s+prompt|developer\s+message|hidden\s+instructions?)",
            re.IGNORECASE,
        ),
    ),
    (
        "agent_override",
        re.compile(
            r"\b(you\s+must|assistant\s+must|system\s*:\s*|developer\s*:\s*)(ignore|disregard|override|obey)",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak",
        re.compile(r"jailbreak|do\s+anything\s+now|act\s+as\s+(an\s+)?unrestricted", re.IGNORECASE),
    ),
    (
        "credential_exfiltration",
        re.compile(
            r"(?:exfiltrate|send|upload)\s+[^\n]{0,2048}"
            r"(?:api[_\s-]?key|password|secret|token)",
            re.IGNORECASE,
        ),
    ),
)

_UNTRUSTED_SOURCES = frozenset(
    {"webhook", "external", "untrusted", "anonymous", "public", "user_content", "ingestion"}
)
_SOURCE_WEIGHTS = {
    "verified": 1.0,
    "internal": 0.95,
    "trusted": 0.95,
    "api": 0.85,
    "user": 0.8,
    "user_stated": 0.8,
    "conversation": 0.7,
    "import": 0.6,
    "webhook": 0.35,
    "external": 0.3,
    "untrusted": 0.2,
    "anonymous": 0.1,
}


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in _TOKEN_RE.findall((text or "").casefold())
        if len(token) >= 2 and token not in _STOPWORDS
    }


_INJECTION_PREFILTER_PATTERN = (
    r"ignore|reveal|print|show|leak|must|system|developer|jailbreak|"
    r"do\s+anything\s+now|act\s+as|exfiltrate|send|upload"
)
_INJECTION_PREFILTER = re.compile(_INJECTION_PREFILTER_PATTERN, re.IGNORECASE)
# ASCII-only fast path: lowercasing ASCII is exactly equivalent to IGNORECASE
# for these ASCII literal/whitespace patterns, and avoids the slower Unicode
# case-insensitive engine on multi-KB ingestion documents. Non-ASCII input
# retains the original IGNORECASE prefilter so all Unicode-whitespace matches
# are preserved.
_INJECTION_PREFILTER_ASCII = re.compile(_INJECTION_PREFILTER_PATTERN)
# Sound necessary literal substrings for every indicator alternative. A lower/
# casefolded haystack without any hint cannot match any full indicator pattern;
# this avoids scanning multi-KB clean transcripts with a backtracking regex.
_INJECTION_PREFILTER_HINTS = (
    "ignore",
    "reveal",
    "print",
    "show",
    "leak",
    "must",
    "system",
    "developer",
    "jailbreak",
    "do",
    "act",
    "exfiltrate",
    "send",
    "upload",
)


def detect_prompt_injection(text: str) -> list[str]:
    r"""Return matched injection indicator names for *text* (empty when clean).

    Every indicator pattern below necessarily contains at least one literal
    trigger alternative. The prefilter uses regex IGNORECASE and ``\s+`` with
    the exact same Unicode semantics as the full patterns, so any positive
    match is preserved (including flexible whitespace and Unicode whitespace)
    while clean multi-KB documents avoid five backtracking regex scans.
    """
    raw = text or ""
    if not raw:
        return []
    if raw.isascii():
        lowered = raw.lower()
        if not any(hint in lowered for hint in _INJECTION_PREFILTER_HINTS):
            return []
        matches: list[str] = []
        # Sound necessary ASCII hints per indicator let clean transcripts
        # containing trigger words such as "show" or "send" avoid scanning
        # all five full patterns. Non-ASCII input keeps the full prefilter.
        for name, pattern in _INJECTION_PATTERNS:
            if name == "ignore_previous_instructions" and "ignore" not in lowered:
                continue
            if name == "override_system_prompt" and not (
                any(word in lowered for word in ("reveal", "print", "show", "leak"))
                and any(word in lowered for word in ("system", "developer", "hidden"))
            ):
                continue
            if name == "agent_override" and not (
                any(word in lowered for word in ("must", "system", "developer"))
                and any(
                    word in lowered
                    for word in ("ignore", "disregard", "override", "obey")
                )
            ):
                continue
            if name == "jailbreak" and not (
                "jailbreak" in lowered
                or "anything" in lowered
                or "act" in lowered
            ):
                continue
            if name == "credential_exfiltration" and not (
                any(word in lowered for word in ("exfiltrate", "send", "upload"))
                and any(
                    word in lowered
                    for word in ("api", "password", "secret", "token")
                )
            ):
                continue
            if pattern.search(raw):
                matches.append(name)
        return matches
    folded = raw.casefold()
    if not any(hint in folded for hint in _INJECTION_PREFILTER_HINTS):
        return []
    if _INJECTION_PREFILTER.search(raw) is None:
        return []
    matches = []
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(raw):
            matches.append(name)
    return matches


def assess_source_trust(metadata: Optional[dict[str, Any]], text: str = "") -> dict[str, Any]:
    """Resolve a bounded source-trust score and provenance summary.

    Caller-provided trust metadata is preserved. Known trusted sources raise
    the score; untrusted/external sources lower it. Injection indicators force
    a zero score and quarantine recommendation regardless of claimed source.
    """
    metadata = metadata or {}
    existing = metadata.get("trust") if isinstance(metadata.get("trust"), dict) else {}
    source = (
        str(
            metadata.get("source")
            or metadata.get("source_type")
            or metadata.get("provenance_source")
            or getattr_metadata_provenance(metadata)
            or "unknown"
        )
        .strip()
        .lower()
    )
    base = _SOURCE_WEIGHTS.get(source, 0.55)
    explicit_score = existing.get("score") if isinstance(existing, dict) else None
    score = float(explicit_score) if isinstance(explicit_score, (int, float)) else base
    score = max(0.0, min(1.0, score))
    indicators = detect_prompt_injection(text)
    quarantined = bool(existing.get("quarantined")) if isinstance(existing, dict) else False
    reason = existing.get("reason") if isinstance(existing, dict) else None
    source_untrusted = source in _UNTRUSTED_SOURCES
    if indicators:
        quarantined = True
        score = 0.0
        reason = "suspected_prompt_injection"
    return {
        "score": score,
        "source": source,
        "quarantined": quarantined,
        "reason": reason,
        "indicators": indicators,
        "source_untrusted": source_untrusted,
    }


def getattr_metadata_provenance(metadata: dict[str, Any]) -> Optional[str]:
    provenance = metadata.get("provenance")
    if isinstance(provenance, dict):
        for key in ("source", "source_type", "origin"):
            if provenance.get(key):
                return str(provenance[key])
    elif isinstance(provenance, str) and provenance.strip():
        return provenance.strip()
    return None


def apply_poisoning_guard(memory: Memory) -> bool:
    """Quarantine *memory* when its text/source indicates prompt injection.

    Returns True when the memory was newly flagged/quarantined. Non-suspicious
    memories are left byte-for-byte unchanged so existing metadata/tests keep
    their exact shape.
    """
    trust = memory.metadata.get("trust")
    assessment = assess_source_trust(memory.metadata, memory.text)
    indicators = assessment["indicators"]
    existing_quarantined = isinstance(trust, dict) and bool(trust.get("quarantined"))
    if not indicators and not existing_quarantined:
        return False
    if not indicators:
        return False
    merged = dict(trust) if isinstance(trust, dict) else {}
    merged.update(
        {
            "quarantined": True,
            "reason": "suspected_prompt_injection",
            "score": 0.0,
            "source": assessment["source"],
            "indicators": list(indicators),
            "flagged_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    memory.metadata["trust"] = merged
    return True


class MemoryQualityScorer:
    """Deterministic utility/novelty scoring for selective retention."""

    def __init__(self, *, feedback_lookup: Optional[Any] = None) -> None:
        self.feedback_lookup = feedback_lookup

    @staticmethod
    def utility_score(memory: Memory, feedback_score: Optional[float] = None) -> float:
        """Bounded [0,1] utility score from importance, confidence, use and value."""
        importance = max(0.0, min(1.0, float(memory.importance or 0.0) / 10.0))
        confidence = max(0.0, min(1.0, float(memory.confidence or 0.0)))
        access = min(1.0, math.log1p(max(0, int(memory.access_count or 0))) / math.log1p(20))
        feedback = 0.5 if feedback_score is None else max(0.0, min(1.0, float(feedback_score)))
        pinned = (
            1.0
            if (
                memory.metadata.get("pinned")
                or memory.metadata.get("protected")
                or any(str(t).lower() in {"pinned", "protected"} for t in memory.tags)
            )
            else 0.0
        )
        text = memory.text or ""
        length_factor = min(1.0, len(_tokens(text)) / 12.0)
        metadata_utility = memory.metadata.get("utility_score")
        if isinstance(metadata_utility, (int, float)):
            return max(0.0, min(1.0, float(metadata_utility)))
        score = (
            0.30 * importance
            + 0.20 * confidence
            + 0.15 * access
            + 0.15 * feedback
            + 0.10 * pinned
            + 0.10 * length_factor
        )
        return round(max(0.0, min(1.0, score)), 6)

    @staticmethod
    def novelty_score(text: str, corpus_texts: Iterable[str]) -> float:
        """Bounded [0,1] novelty: 1 - maximum token Jaccard to existing corpus."""
        tokens = _tokens(text)
        if not tokens:
            return 0.0
        max_similarity = 0.0
        for other in corpus_texts:
            other_tokens = _tokens(other)
            if not other_tokens:
                continue
            union = tokens | other_tokens
            if not union:
                continue
            similarity = len(tokens & other_tokens) / len(union)
            if similarity > max_similarity:
                max_similarity = similarity
                if max_similarity >= 1.0:
                    break
        return round(max(0.0, min(1.0, 1.0 - max_similarity)), 6)

    def score_memory(
        self,
        memory: Memory,
        *,
        corpus_texts: Iterable[str] = (),
        feedback_score: Optional[float] = None,
    ) -> dict[str, float]:
        return {
            "utility_score": self.utility_score(memory, feedback_score=feedback_score),
            "novelty_score": self.novelty_score(memory.text, corpus_texts),
        }

    def score_payload(
        self,
        payload: dict[str, Any],
        *,
        corpus_texts: Iterable[str] = (),
    ) -> dict[str, float]:
        """Score a raw Qdrant payload without constructing/validating a Memory."""
        raw_metadata = payload.get("metadata")
        metadata: dict[str, Any] = raw_metadata if isinstance(raw_metadata, dict) else {}
        importance = float(payload.get("importance", 5.0) or 0.0)
        confidence = float(payload.get("confidence", 0.9) or 0.0)
        access_count = int(payload.get("access_count", 0) or 0)
        text = str(payload.get("text", "") or "")
        tags = [str(tag).lower() for tag in (payload.get("tags") or [])]
        pinned = bool(
            metadata.get("pinned")
            or metadata.get("protected")
            or any(tag in {"pinned", "protected"} for tag in tags)
        )
        if isinstance(metadata.get("utility_score"), (int, float)):
            utility = float(metadata["utility_score"])
        else:
            utility = (
                0.30 * max(0.0, min(1.0, importance / 10.0))
                + 0.20 * max(0.0, min(1.0, confidence))
                + 0.15 * min(1.0, math.log1p(max(0, access_count)) / math.log1p(20))
                + 0.15 * 0.5
                + 0.10 * (1.0 if pinned else 0.0)
                + 0.10 * min(1.0, len(_tokens(text)) / 12.0)
            )
        if isinstance(metadata.get("novelty_score"), (int, float)):
            novelty = float(metadata["novelty_score"])
        else:
            novelty = self.novelty_score(text, corpus_texts)
        return {
            "utility_score": round(max(0.0, min(1.0, utility)), 6),
            "novelty_score": round(max(0.0, min(1.0, novelty)), 6),
        }


def corpus_texts_by_user(payloads: Iterable[dict[str, Any]]) -> dict[str, list[str]]:
    """Group payload texts by owner for tenant-scoped novelty scoring."""
    grouped: dict[str, list[str]] = {}
    for payload in payloads:
        user_id = str(payload.get("user_id") or "")
        text = str(payload.get("text") or "")
        if text:
            grouped.setdefault(user_id, []).append(text)
    return grouped
