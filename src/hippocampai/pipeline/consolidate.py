"""Memory consolidator for periodic cleanup."""

import logging
import re
from datetime import datetime, timezone
from typing import Optional

from hippocampai.adapters.llm_base import BaseLLM
from hippocampai.models.memory import Memory

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "and",
    "are",
    "but",
    "for",
    "from",
    "has",
    "have",
    "into",
    "its",
    "not",
    "the",
    "that",
    "their",
    "them",
    "there",
    "these",
    "they",
    "this",
    "was",
    "were",
    "with",
    "you",
    "your",
}


_PROTECTED_TAGS = frozenset({"pinned", "protected", "do_not_delete"})
_PROTECTED_METADATA_KEYS = ("pinned", "protected", "is_protected", "do_not_delete")


def is_protected_memory(memory: Memory) -> bool:
    """Return True when a memory must not be auto-deleted/merged by policy."""
    metadata = memory.metadata or {}
    if any(bool(metadata.get(key)) for key in _PROTECTED_METADATA_KEYS):
        return True
    return bool({str(tag).lower() for tag in memory.tags} & _PROTECTED_TAGS)


class MemoryConsolidator:
    """Consolidate similar memories using LLM or deterministic heuristics.

    Consolidation must never silently discard distinct evidence or invent facts:
    source memory IDs and source texts are recorded in the consolidated memory's
    metadata, and an LLM result with no lexical grounding in the source texts is
    rejected in favor of the deterministic evidence-preserving merge.
    """

    CONSOLIDATE_PROMPT = """Merge these similar memories into ONE concise memory. Return only the merged text.
Do not add any fact, entity, date, or detail that is not present in the memories below.
Preserve every distinct fact from the source memories.

Memories:
{memories}

Merged memory:"""

    def __init__(self, llm: Optional[BaseLLM] = None):
        self.llm = llm

    def consolidate(self, memories: list[Memory]) -> Optional[Memory]:
        """Consolidate multiple memories into one while retaining provenance."""
        if len(memories) < 2:
            return None

        if self.llm:
            merged = self._consolidate_llm(memories)
            if merged is not None:
                return merged
            logger.warning(
                "LLM consolidation rejected or failed; using evidence-preserving fallback"
            )
            return self._consolidate_heuristic(memories, strategy="heuristic_fallback")
        return self._consolidate_heuristic(memories, strategy="heuristic")

    @staticmethod
    def _source_metadata(
        memories: list[Memory],
        strategy: str,
    ) -> dict[str, object]:
        source_texts: list[str] = []
        seen: set[str] = set()
        for memory in memories:
            normalized = " ".join(memory.text.split()).casefold()
            if normalized not in seen:
                seen.add(normalized)
                source_texts.append(memory.text)
        return {
            "consolidated_from": [memory.id for memory in memories],
            "consolidation_source_memory_ids": [memory.id for memory in memories],
            "consolidation_strategy": strategy,
            "source_count": len(memories),
            "evidence_texts": source_texts,
            "consolidated_at": datetime.now(timezone.utc).isoformat(),
        }

    @staticmethod
    def _content_tokens(text: str) -> set[str]:
        return {
            token
            for token in re.findall(r"[a-z0-9]+", text.casefold())
            if len(token) >= 3 and token not in _STOPWORDS
        }

    @classmethod
    def _is_grounded(cls, merged_text: str, memories: list[Memory]) -> bool:
        """Require merged output to reuse source evidence rather than inventing content."""
        output_tokens = cls._content_tokens(merged_text)
        if not output_tokens:
            return False
        source_tokens: set[str] = set()
        for memory in memories:
            source_tokens.update(cls._content_tokens(memory.text))
        if not source_tokens:
            return False
        overlap = output_tokens & source_tokens
        return len(overlap) / len(output_tokens) >= 0.25

    def _build_memory(
        self,
        memories: list[Memory],
        text: str,
        strategy: str,
    ) -> Memory:
        base = memories[0]
        return Memory(
            text=text,
            user_id=base.user_id,
            session_id=base.session_id,
            type=base.type,
            importance=max(memory.importance for memory in memories),
            confidence=min(memory.confidence for memory in memories),
            tags=sorted(set(sum((memory.tags for memory in memories), []))),
            access_count=sum(memory.access_count for memory in memories),
            metadata=self._source_metadata(memories, strategy),
        )

    def _consolidate_llm(self, memories: list[Memory]) -> Optional[Memory]:
        """LLM-based consolidation with grounding guard."""
        if self.llm is None:
            return None
        try:
            mem_texts = "\n".join([f"- {m.text}" for m in memories])
            prompt = self.CONSOLIDATE_PROMPT.format(memories=mem_texts[:4000])
            merged_text = self.llm.generate(prompt, max_tokens=256, temperature=0.0)

            if not merged_text or not merged_text.strip():
                return None
            merged_text = merged_text.strip()
            if not self._is_grounded(merged_text, memories):
                logger.warning("Rejected ungrounded LLM consolidation output")
                return None
            return self._build_memory(memories, merged_text, strategy="llm")
        except Exception as e:
            logger.error(f"LLM consolidation failed: {e}")
            return None

    def _consolidate_heuristic(
        self,
        memories: list[Memory],
        *,
        strategy: str = "heuristic",
    ) -> Optional[Memory]:
        """Deterministically preserve every distinct source fact (no invention)."""
        evidence: list[str] = []
        seen: set[str] = set()
        for memory in memories:
            normalized = " ".join(memory.text.split()).casefold()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            evidence.append(memory.text.strip())
        if not evidence:
            return None
        merged_text = "; ".join(evidence)
        return self._build_memory(memories, merged_text, strategy=strategy)
