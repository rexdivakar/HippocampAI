"""Automated context assembly for LLM prompts.

This module provides intelligent context assembly that:
1. Retrieves relevant memories (vector/BM25/hybrid)
2. Re-ranks using cross-encoder
3. Deduplicates similar content
4. Applies temporal filters
5. Compresses/summarizes when token budget exceeded
6. Outputs a ready-to-use ContextPack
"""

import logging
import re
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Optional

from hippocampai.context.models import (
    ContextConstraints,
    ContextPack,
    DroppedItem,
    DropReason,
    SelectedItem,
)
from hippocampai.hierarchy import build_hierarchy_metadata, select_hierarchy_excerpt
from hippocampai.models.memory import Memory, RetrievalResult

if TYPE_CHECKING:
    from hippocampai.client import MemoryClient

logger = logging.getLogger(__name__)


def _discover_tokenizer(client: Any) -> tuple[Any, str, Optional[str]]:
    embedder = getattr(client, "embedder", None)
    model = getattr(embedder, "model", None)
    candidates = [
        (getattr(client, "tokenizer", None), "client_tokenizer", None),
        (
            getattr(embedder, "tokenizer", None),
            "engine_embedding_tokenizer",
            getattr(embedder, "model_name", None) or getattr(model, "name_or_path", None),
        ),
        (
            getattr(model, "tokenizer", None),
            "engine_embedding_tokenizer",
            getattr(embedder, "model_name", None) or getattr(model, "name_or_path", None),
        ),
    ]
    for tokenizer, method, model_name in candidates:
        if tokenizer is None:
            continue
        try:
            ids: Any = None
            encode = getattr(tokenizer, "encode", None)
            if callable(encode):
                ids = encode("tokenization probe", add_special_tokens=False)
            elif callable(tokenizer):
                encoded = tokenizer("tokenization probe", add_special_tokens=False)
                ids = encoded.get("input_ids") if isinstance(encoded, dict) else encoded
            if ids is None or hasattr(ids, "assert_called"):
                continue
            if isinstance(ids, (list, tuple)):
                if ids and isinstance(ids[0], (list, tuple)):
                    ids = ids[0]
                if isinstance(ids, (list, tuple)) and all(
                    isinstance(item, int) or hasattr(item, "item") for item in ids
                ):
                    return tokenizer, method, model_name
        except Exception:  # noqa: BLE001 - fallback estimate if tokenizer unusable
            continue
    return None, "chars_div_4_estimate", None


def count_context_tokens(
    text: str,
    *,
    client: Any = None,
    tokenizer: Any = None,
) -> int:
    """Count display text tokens with a real tokenizer when available.

    REST/MCP/SDK hard-budget checks use this same counter. If no callable
    tokenizer is available, the documented conservative heuristic
    ``chars // 4 + 1`` is the fallback and is recorded in pack metadata.
    """
    if not text:
        return 0
    if tokenizer is None and client is not None:
        tokenizer, _method, _model = _discover_tokenizer(client)
    if tokenizer is not None:
        try:
            encode = getattr(tokenizer, "encode", None)
            if callable(encode):
                ids = encode(text, add_special_tokens=False)
            else:
                encoded = tokenizer(text, add_special_tokens=False)
                ids = encoded.get("input_ids") if isinstance(encoded, dict) else encoded
            if isinstance(ids, (list, tuple)) and ids and isinstance(ids[0], (list, tuple)):
                ids = ids[0]
            if hasattr(ids, "tolist"):
                ids = ids.tolist()
                if ids and isinstance(ids[0], list):
                    ids = ids[0]
            if isinstance(ids, (list, tuple)):
                return len(ids)
        except Exception:  # noqa: BLE001 - fall through to conservative estimate
            pass
    return len(text) // 4 + 1


class ContextAssembler:
    """Assembles context packs from memories for LLM prompts.

    This class provides automated context assembly that agents can use
    instead of manually picking memory items.
    """

    def __init__(
        self,
        client: "MemoryClient",
        default_constraints: Optional[ContextConstraints] = None,
    ) -> None:
        """Initialize context assembler.

        Args:
            client: MemoryClient instance
            default_constraints: Default constraints for assembly
        """
        self.client = client
        self.default_constraints = default_constraints or ContextConstraints()
        self._tokenizer: Any = None
        self._token_counter_method = "chars_div_4_estimate"
        self._tokenizer_model: Optional[str] = None
        self._tokenizer_resolved = False

    def _ensure_tokenizer(self) -> None:
        if self._tokenizer_resolved:
            return
        self._tokenizer_resolved = True
        self._tokenizer, self._token_counter_method, self._tokenizer_model = (
            _discover_tokenizer(self.client)
        )

    def assemble_context(
        self,
        query: str,
        user_id: str,
        session_id: Optional[str] = None,
        constraints: Optional[ContextConstraints] = None,
    ) -> ContextPack:
        """Assemble a context pack for the given query.

        This is the main entry point for context assembly. It:
        1. Retrieves candidate memories
        2. Re-ranks by relevance
        3. Deduplicates
        4. Applies filters
        5. Fits to token budget (with optional summarization)
        6. Returns a ready-to-use ContextPack

        Args:
            query: User query to find relevant context for
            user_id: User ID
            session_id: Optional session ID for session-scoped context
            constraints: Optional constraints (uses defaults if not provided)

        Returns:
            ContextPack with assembled context

        Example:
            ```python
            assembler = ContextAssembler(client)
            pack = assembler.assemble_context(
                query="What are my coffee preferences?",
                user_id="alice",
                constraints=ContextConstraints(token_budget=2000),
            )
            prompt = f"{pack.final_context_text}\\n\\nUser: {query}"
            ```
        """
        constraints = constraints or self.default_constraints

        # Step 1: Retrieve candidates
        candidates = self._retrieve_candidates(
            query=query,
            user_id=user_id,
            session_id=session_id,
            constraints=constraints,
        )

        if not candidates:
            return self._empty_pack(query, user_id, session_id, constraints)

        # Step 2: Apply filters
        filtered, dropped_filtered = self._apply_filters(candidates, constraints)

        # Step 3: Deduplicate
        if constraints.deduplicate:
            deduped, dropped_dedup = self._deduplicate(filtered)
        else:
            deduped = filtered
            dropped_dedup = []

        # Step 4: Apply recency bias and entity focus, then re-score
        scored = self._apply_recency_bias(
            deduped, constraints.recency_bias, constraints.entity_focus
        )

        # Step 5: Sort by final score
        scored.sort(key=lambda x: x[1], reverse=True)

        # Step 6: Fit to token budget
        selected, dropped_budget = self._fit_to_budget(scored, constraints, query)

        # Combine all dropped items
        all_dropped = dropped_filtered + dropped_dedup + dropped_budget

        # Step 7: Build context pack
        return self._build_pack(
            selected=selected,
            dropped=all_dropped,
            query=query,
            user_id=user_id,
            session_id=session_id,
            constraints=constraints,
        )

    def _retrieve_candidates(
        self,
        query: str,
        user_id: str,
        session_id: Optional[str],
        constraints: ContextConstraints,
    ) -> list[RetrievalResult]:
        """Retrieve candidate memories."""
        # Build filters
        filters: dict[str, Any] = {}

        if constraints.type_filter:
            filters["type"] = constraints.type_filter

        if constraints.time_range_days:
            # Note: This would need to be implemented in the retriever
            # For now, we'll filter post-retrieval
            pass

        # Retrieve more than needed to allow for filtering
        k = min(constraints.max_items * 3, 100)

        try:
            results = self.client.recall(
                query=query,
                user_id=user_id,
                session_id=session_id,
                k=k,
                filters=filters if filters else None,
            )
            # Ensure we return a list
            if isinstance(results, list):
                return results
            return []
        except Exception as e:
            logger.error(f"Failed to retrieve candidates: {e}")
            return []

    def _apply_filters(
        self,
        candidates: list[RetrievalResult],
        constraints: ContextConstraints,
    ) -> tuple[list[RetrievalResult], list[DroppedItem]]:
        """Apply filters to candidates."""
        filtered = []
        dropped = []

        now = datetime.now(timezone.utc)
        time_cutoff = None
        if constraints.time_range_days:
            time_cutoff = now - timedelta(days=constraints.time_range_days)

        for result in candidates:
            memory = result.memory

            # Check relevance threshold
            if result.score < constraints.min_relevance:
                dropped.append(
                    DroppedItem(
                        memory_id=memory.id,
                        text_preview=memory.text[:100],
                        reason=DropReason.LOW_RELEVANCE,
                        relevance_score=result.score,
                        details=f"Score {result.score:.3f} < threshold {constraints.min_relevance}",
                    )
                )
                continue

            # Check expiration
            if memory.is_expired():
                dropped.append(
                    DroppedItem(
                        memory_id=memory.id,
                        text_preview=memory.text[:100],
                        reason=DropReason.EXPIRED,
                        relevance_score=result.score,
                    )
                )
                continue

            # Check time range
            if time_cutoff and memory.created_at < time_cutoff:
                dropped.append(
                    DroppedItem(
                        memory_id=memory.id,
                        text_preview=memory.text[:100],
                        reason=DropReason.FILTERED,
                        relevance_score=result.score,
                        details=f"Created {memory.created_at} before cutoff {time_cutoff}",
                    )
                )
                continue

            # Check type filter
            if constraints.type_filter:
                mem_type = memory.type.value if hasattr(memory.type, "value") else str(memory.type)
                if mem_type not in constraints.type_filter:
                    dropped.append(
                        DroppedItem(
                            memory_id=memory.id,
                            text_preview=memory.text[:100],
                            reason=DropReason.FILTERED,
                            relevance_score=result.score,
                            details=f"Type {mem_type} not in {constraints.type_filter}",
                        )
                    )
                    continue

            filtered.append(result)

        return filtered, dropped

    def _deduplicate(
        self,
        candidates: list[RetrievalResult],
    ) -> tuple[list[RetrievalResult], list[DroppedItem]]:
        """Remove duplicate/very similar memories."""
        if not candidates:
            return [], []

        deduped = []
        dropped = []
        seen_texts: set[str] = set()

        for result in candidates:
            # Simple text-based dedup (normalized)
            normalized = result.memory.text.lower().strip()

            # Check for exact or near-exact duplicates
            is_dup = False
            for seen in seen_texts:
                if self._is_similar(normalized, seen):
                    is_dup = True
                    break

            if is_dup:
                dropped.append(
                    DroppedItem(
                        memory_id=result.memory.id,
                        text_preview=result.memory.text[:100],
                        reason=DropReason.DUPLICATE,
                        relevance_score=result.score,
                    )
                )
            else:
                deduped.append(result)
                seen_texts.add(normalized)

        return deduped, dropped

    def _is_similar(self, text1: str, text2: str, threshold: float = 0.9) -> bool:
        """Check if two texts are similar using simple heuristics."""
        # Exact match
        if text1 == text2:
            return True

        # Length-based quick check
        len_ratio = min(len(text1), len(text2)) / max(len(text1), len(text2))
        if len_ratio < 0.5:
            return False

        # Word overlap
        words1 = set(text1.split())
        words2 = set(text2.split())

        if not words1 or not words2:
            return False

        intersection = len(words1 & words2)
        union = len(words1 | words2)
        jaccard = intersection / union

        return jaccard >= threshold

    @staticmethod
    def _entity_focus_boost(memory: Memory, entity_focus: Optional[list[str]]) -> float:
        """Return a bounded ranking boost for memories matching focus entities.

        ``entity_focus`` prioritizes matching memories without dropping
        non-matching ones. Each matched focus entity contributes an equal share
        of a 0.2 score bonus.
        """
        entities = {
            str(entity).strip().casefold() for entity in (entity_focus or []) if str(entity).strip()
        }
        if not entities:
            return 0.0

        haystacks: list[str] = [memory.text]
        haystacks.extend(str(tag) for tag in memory.tags)
        if memory.entities:
            for value in memory.entities.values():
                if isinstance(value, list):
                    haystacks.extend(str(item) for item in value)
                else:
                    haystacks.append(str(value))
        metadata_entities = memory.metadata.get("entities")
        if isinstance(metadata_entities, list):
            haystacks.extend(str(item) for item in metadata_entities)
        elif isinstance(metadata_entities, str):
            haystacks.append(metadata_entities)
        normalized = [item.casefold() for item in haystacks if item]

        matched = sum(
            1
            for entity in entities
            if any(
                re.search(r"(?<!\w)" + re.escape(entity) + r"(?!\w)", text) is not None
                for text in normalized
            )
        )
        return 0.2 * matched / len(entities)

    def _apply_recency_bias(
        self,
        candidates: list[RetrievalResult],
        recency_bias: float,
        entity_focus: Optional[list[str]] = None,
    ) -> list[tuple[RetrievalResult, float]]:
        """Apply recency bias and optional entity-focus priority to scores."""
        if not candidates:
            return []

        now = datetime.now(timezone.utc)
        scored = []

        for result in candidates:
            # Calculate recency score (0-1)
            age_days = (now - result.memory.created_at).total_seconds() / 86400
            recency_score = 1.0 / (1.0 + age_days / 30)  # Half-life of 30 days

            # Combine relevance and recency, then priority for focused entities
            final_score = (1 - recency_bias) * result.score + recency_bias * recency_score
            final_score += self._entity_focus_boost(result.memory, entity_focus)

            scored.append((result, final_score))

        return scored

    def _fit_to_budget(
        self,
        scored: list[tuple[RetrievalResult, float]],
        constraints: ContextConstraints,
        query: str,
    ) -> tuple[list[SelectedItem], list[DroppedItem]]:
        """Fit memories to token budget."""
        selected: list[SelectedItem] = []
        dropped: list[DroppedItem] = []
        current_tokens = 0

        for result, score in scored:
            memory = result.memory

            # Respect max_items before budget/summarization can add extra items.
            if len(selected) >= constraints.max_items:
                dropped.append(
                    DroppedItem(
                        memory_id=memory.id,
                        text_preview=memory.text[:100],
                        reason=DropReason.MAX_ITEMS,
                        relevance_score=score,
                        details=f"Max items reached: {constraints.max_items}",
                    )
                )
                continue

            # Estimate tokens
            tokens = self._estimate_tokens(memory.text)

            # Check if we'd exceed budget
            if current_tokens + tokens > constraints.token_budget:
                remaining_tokens = constraints.token_budget - current_tokens
                # Try summarization if allowed and an LLM is available.
                if constraints.allow_summaries and getattr(self.client, "llm", None):
                    summarized = self._try_summarize(
                        memory,
                        remaining_tokens,
                        score,
                        result.breakdown,
                    )
                    if summarized:
                        selected.append(summarized)
                        current_tokens += summarized.token_count
                        continue
                # Span-first context assembly: select a compact hierarchy span
                # within the remaining hard budget instead of pretending a
                # truncated chunk is the complete memory.
                if constraints.allow_span_excerpts and remaining_tokens >= 16:
                    excerpt_item = self._try_span_excerpt(
                        memory,
                        remaining_tokens,
                        query,
                        score,
                        result.breakdown,
                    )
                    if excerpt_item is not None:
                        selected.append(excerpt_item)
                        current_tokens += excerpt_item.token_count
                        continue

                dropped.append(
                    DroppedItem(
                        memory_id=memory.id,
                        text_preview=memory.text[:100],
                        reason=DropReason.TOKEN_BUDGET,
                        relevance_score=score,
                        details=f"Would exceed budget: {current_tokens + tokens} > {constraints.token_budget}",
                    )
                )
                continue

            # Add to selected
            mem_type = memory.type.value if hasattr(memory.type, "value") else str(memory.type)
            selected.append(
                SelectedItem(
                    memory_id=memory.id,
                    text=memory.text,
                    memory_type=mem_type,
                    relevance_score=score,
                    importance=memory.importance,
                    created_at=memory.created_at,
                    token_count=tokens,
                    tags=memory.tags,
                    metadata=memory.metadata,
                    score_breakdown=dict(result.breakdown or {}),
                )
            )
            current_tokens += tokens

        return selected, dropped

    def _try_span_excerpt(
        self,
        memory: Memory,
        available_tokens: int,
        query: str,
        relevance_score: float = 0.0,
        score_breakdown: Optional[dict[str, Any]] = None,
    ) -> Optional[SelectedItem]:
        """Select a compact hierarchy evidence span inside the remaining budget."""
        if available_tokens < 16 or not memory.text:
            return None
        max_chars = max(16, available_tokens * 4 - 4)
        if max_chars < 32:
            return None
        hierarchy = getattr(memory, "hierarchy", None)
        if not isinstance(hierarchy, dict):
            hierarchy = build_hierarchy_metadata(
                memory.id,
                memory.text,
                memory.user_id,
                memory.session_id,
                tags=list(memory.tags or []),
            )
        preferred_span_ids: list[str] = []
        preferred_span_ranges: list[dict[str, Any]] = []
        evidence = (score_breakdown or {}).get("span_evidence")
        if isinstance(evidence, list):
            for span in evidence[:6]:
                if not isinstance(span, dict):
                    continue
                if span.get("span_id"):
                    preferred_span_ids.append(str(span["span_id"]))
                if isinstance(span.get("char_start"), int) and isinstance(
                    span.get("char_end"), int
                ):
                    preferred_span_ranges.append(
                        {
                            "span_id": str(span.get("span_id") or ""),
                            "char_start": int(span["char_start"]),
                            "char_end": int(span["char_end"]),
                        }
                    )
        selection = select_hierarchy_excerpt(
            {"text": memory.text, "hierarchy": hierarchy},
            query,
            max_chars,
            preferred_span_ids=preferred_span_ids or None,
            preferred_span_ranges=preferred_span_ranges or None,
        )
        if selection is None:
            return None
        excerpt, prov = selection
        display_text = excerpt
        tokens = self._estimate_tokens(display_text)
        if tokens > available_tokens:
            # Retry once with a smaller character budget when tokenizer density
            # is higher than the heuristic estimate; never exceed hard budget.
            shrunk_chars = max(
                32,
                int(max_chars * (available_tokens / max(1, tokens)) * 0.9),
            )
            if shrunk_chars < max_chars:
                retry = select_hierarchy_excerpt(
                    {"text": memory.text, "hierarchy": hierarchy},
                    query,
                    shrunk_chars,
                    preferred_span_ids=preferred_span_ids or None,
                    preferred_span_ranges=preferred_span_ranges or None,
                )
                if retry is not None:
                    display_text, prov = retry
                    tokens = self._estimate_tokens(display_text)
        if tokens > available_tokens or not display_text.strip():
            return None
        mem_type = memory.type.value if hasattr(memory.type, "value") else str(memory.type)
        metadata = dict(memory.metadata or {})
        metadata.update(
            {
                "excerpted": True,
                "original_text_chars": len(memory.text),
                "hierarchy_span_ids": list(prov.get("selected_span_ids") or []),
                "excerpt_char_start": prov.get("char_start"),
                "excerpt_char_end": prov.get("char_end"),
                "multi_span_joined": bool(prov.get("multi_span_joined")),
                "span_count": int(prov.get("span_count") or 1),
                "char_ranges": list(prov.get("char_ranges") or []),
            }
        )
        return SelectedItem(
            memory_id=memory.id,
            text=display_text,
            memory_type=mem_type,
            relevance_score=relevance_score,
            importance=memory.importance,
            created_at=memory.created_at,
            token_count=tokens,
            tags=memory.tags,
            metadata=metadata,
            score_breakdown=dict(score_breakdown or {}),
            excerpted=True,
            original_text_chars=len(memory.text),
            provenance=prov,
        )

    def _try_summarize(
        self,
        memory: Memory,
        available_tokens: int,
        relevance_score: float = 0.0,
        score_breakdown: Optional[dict[str, Any]] = None,
    ) -> Optional[SelectedItem]:
        """Try to summarize a memory to fit in available tokens."""
        if available_tokens < 50:  # Too little space
            return None

        try:
            llm = getattr(self.client, "llm", None)
            if llm is None:
                return None
            target_length = max(1, available_tokens * 4)  # Rough chars estimate
            prompt = (
                f"Summarize in under {target_length} characters without adding "
                f"facts not present in the text: {memory.text}"
            )
            summary = llm.generate(prompt, max_tokens=available_tokens)
            if not summary or not summary.strip():
                return None
            summary = summary.strip()

            # Count the persisted display text (including the summary marker)
            # so formatting never pushes the pack past its hard token budget.
            display_text = f"[Summarized] {summary}"
            tokens = self._estimate_tokens(display_text)
            if tokens > available_tokens:
                return None
            mem_type = memory.type.value if hasattr(memory.type, "value") else str(memory.type)
            metadata = {**memory.metadata, "summarized": True}
            return SelectedItem(
                memory_id=memory.id,
                text=display_text,
                memory_type=mem_type,
                relevance_score=relevance_score,
                importance=memory.importance,
                created_at=memory.created_at,
                token_count=tokens,
                tags=memory.tags,
                metadata=metadata,
                score_breakdown=dict(score_breakdown or {}),
            )
        except Exception as e:
            logger.warning(f"Summarization failed: {e}")

        return None

    def _estimate_tokens(self, text: str) -> int:
        """Count tokens using the configured embedder tokenizer or fallback.

        The same counter is used for item selection, summary/excerpt fitting,
        final formatted-context enforcement and REST/MCP route verification.
        """
        self._ensure_tokenizer()
        if self._tokenizer is not None:
            return count_context_tokens(text, tokenizer=self._tokenizer)
        return count_context_tokens(text, client=None)

    def _format_item_line(
        self, item: SelectedItem, index: int, constraints: ContextConstraints
    ) -> tuple[str, bool]:
        prefix_parts: list[str] = []
        if constraints.include_timestamps and item.created_at is not None:
            prefix_parts.append(f"[{item.created_at.isoformat()}]")
        snippet = item.text
        if item.excerpted:
            start = item.provenance.get("char_start")
            end = item.provenance.get("char_end")
            snippet = (
                f"{snippet} "
                f"[excerpt {start}-{end} of {item.original_text_chars} chars]"
            )
        conflict_flag = bool(
            item.metadata.get("has_conflict")
            or item.metadata.get("conflict_with")
            or item.metadata.get("contradicts")
            or item.metadata.get("contradiction")
        )
        if conflict_flag and constraints.include_conflict_notes:
            prefix_parts.append("[conflict-flagged]")
        if constraints.include_provenance:
            prefix_parts.append(f"(memory:{item.memory_id})")
        prefix = (" ".join(prefix_parts) + " ") if prefix_parts else ""
        return f"{index}. {prefix}{snippet}", conflict_flag

    def _build_pack(
        self,
        selected: list[SelectedItem],
        dropped: list[DroppedItem],
        query: str,
        user_id: str,
        session_id: Optional[str],
        constraints: ContextConstraints,
    ) -> ContextPack:
        """Build the final context pack with a hard final-output token budget."""
        # Build formatted lines and enforce the hard budget against the actual
        # final output (numbering/prefixes/excerpt labels/newlines included).
        kept: list[SelectedItem] = []
        formatted_dropped: list[DroppedItem] = []
        lines: list[str] = []
        conflict_ids: list[str] = []
        for item in selected:
            candidate_line, conflict_flag = self._format_item_line(
                item, len(kept) + 1, constraints
            )
            candidate_text = "\n".join([*lines, candidate_line])
            if self._estimate_tokens(candidate_text) > constraints.token_budget:
                # Try bounded text prefix fitting while preserving required
                # formatting prefixes/labels before dropping the item.
                original_text = item.text
                low, high = 1, len(original_text)
                best_item: Optional[SelectedItem] = None
                best_line: Optional[str] = None
                while low <= high:
                    mid = (low + high) // 2
                    trimmed_text = original_text[:mid].rstrip()
                    if not trimmed_text:
                        high = mid - 1
                        continue
                    provenance = dict(item.provenance or {})
                    if item.excerpted:
                        start = provenance.get("char_start")
                        if isinstance(start, int) and start >= 0:
                            provenance["char_end"] = start + len(trimmed_text)
                    candidate_item = item.model_copy(
                        update={
                            "text": trimmed_text,
                            "token_count": self._estimate_tokens(trimmed_text),
                            "provenance": provenance,
                        }
                    )
                    trimmed_line, _flag = self._format_item_line(
                        candidate_item, len(kept) + 1, constraints
                    )
                    trimmed_context = "\n".join([*lines, trimmed_line])
                    if self._estimate_tokens(trimmed_context) <= constraints.token_budget:
                        best_item = candidate_item
                        best_line = trimmed_line
                        low = mid + 1
                    else:
                        high = mid - 1
                if best_item is not None and best_line is not None:
                    item = best_item
                    candidate_line = best_line
                    candidate_text = "\n".join([*lines, candidate_line])
                else:
                    formatted_dropped.append(
                        DroppedItem(
                            memory_id=item.memory_id,
                            text_preview=item.text[:100],
                            reason=DropReason.TOKEN_BUDGET,
                            relevance_score=item.relevance_score,
                            details=(
                                "Formatted context output would exceed hard token budget "
                                f"{constraints.token_budget}"
                            ),
                        )
                    )
                    continue
            kept.append(item)
            lines = [*lines, candidate_line]
            if conflict_flag:
                conflict_ids.append(item.memory_id)

        selected = kept
        if formatted_dropped:
            dropped = [*dropped, *formatted_dropped]
        context_text = "\n".join(lines)

        # Build citations
        citations = [item.memory_id for item in selected] if constraints.include_citations else []

        # Calculate actual final-output token count (never exceeds budget).
        total_tokens = self._estimate_tokens(context_text)
        if total_tokens > constraints.token_budget:
            # Defensive fail-closed trim for unusual tokenizer edge cases.
            while selected and total_tokens > constraints.token_budget:
                removed = selected.pop()
                dropped.append(
                    DroppedItem(
                        memory_id=removed.memory_id,
                        text_preview=removed.text[:100],
                        reason=DropReason.TOKEN_BUDGET,
                        relevance_score=removed.relevance_score,
                        details="Final hard-budget verification trim",
                    )
                )
                lines = [
                    self._format_item_line(item, i, constraints)[0]
                    for i, item in enumerate(selected, 1)
                ]
                context_text = "\n".join(lines)
                citations = (
                    [item.memory_id for item in selected]
                    if constraints.include_citations
                    else []
                )
                total_tokens = self._estimate_tokens(context_text)
        drop_reasons: dict[str, int] = {}
        for dropped_item in dropped:
            drop_reasons[dropped_item.reason.value] = (
                drop_reasons.get(dropped_item.reason.value, 0) + 1
            )

        return ContextPack(
            final_context_text=context_text,
            citations=citations,
            selected_items=selected,
            dropped_items=dropped,
            total_tokens=total_tokens,
            query=query,
            user_id=user_id,
            session_id=session_id,
            constraints=constraints,
            metadata={
                "candidates_retrieved": len(selected) + len(dropped),
                "selected_count": len(selected),
                "dropped_count": len(dropped),
                "drop_reasons": drop_reasons,
                "token_budget": constraints.token_budget,
                "tokens_remaining": max(constraints.token_budget - total_tokens, 0),
                "budget_enforced": total_tokens <= constraints.token_budget,
                "prompt_text_tokens": total_tokens,
                "token_counter_method": self._token_counter_method,
                "token_counter_model": self._tokenizer_model,
                "excerpted_items": sum(1 for item in selected if item.excerpted),
                "conflict_flagged_memory_ids": conflict_ids,
            },
        )

    def _empty_pack(
        self,
        query: str,
        user_id: str,
        session_id: Optional[str],
        constraints: ContextConstraints,
    ) -> ContextPack:
        """Create an empty context pack."""
        return ContextPack(
            final_context_text="",
            citations=[],
            selected_items=[],
            dropped_items=[],
            total_tokens=0,
            query=query,
            user_id=user_id,
            session_id=session_id,
            constraints=constraints,
            metadata={"empty": True, "reason": "no_candidates"},
        )
