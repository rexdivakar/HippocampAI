"""Canonical hierarchical memory spans with durable provenance.

Each memory stores a deterministic, JSON-serializable hierarchy descriptor in
``metadata["hierarchy"]``. Span nodes reference exact character ranges in the
raw memory text (no duplicated text), identify conversation turns/chunks, and
link the memory root to its session node. Entities/facts remain owned by the
knowledge graph, and are linked from the memory root/graph layer rather than
silently duplicated here.
"""

from __future__ import annotations

import hashlib
import math
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

HIERARCHY_SCHEMA_VERSION = 1
DEFAULT_SPAN_CHARS = 1200
DEFAULT_SPAN_OVERLAP = 120
MAX_SPANS_PER_MEMORY = 128
DEFAULT_EXCERPT_MAX_SPANS = 16
MAX_EXCERPT_QUERY_TERMS = 64
_EXCERPT_GAP = "\n...\n"
_SPEAKER_RE = re.compile(r"^(?:\[[^\]]+\]\s*)?([A-Za-z][A-Za-z0-9 _.\-]{0,40}):\s*")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CONVERSATION_ROLE_MAP = {
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "ai": "assistant",
    "system": "system",
}
_EXCERPT_STOPWORDS = frozenset(
    {
        "about", "after", "again", "all", "also", "am", "an", "and", "any", "are", "as",
        "at", "back", "be", "because", "been", "before", "being", "between", "both", "but",
        "by", "can", "chat", "chats", "conversation", "conversations", "could", "did", "do",
        "does", "during", "each", "from", "get", "got", "going", "had", "has", "have", "he",
        "her", "here", "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its",
        "just", "know", "last", "like", "looking", "many", "may", "me", "mentioned", "might",
        "mine", "more", "most", "much", "must", "my", "not", "of", "on", "one", "only", "or",
        "other", "our", "ours", "out", "over", "please", "previous", "really", "recommend",
        "recommended", "remind", "said", "say", "she", "should", "so", "some", "still", "such",
        "suggest", "suggested", "tell", "than", "that", "the", "their", "theirs", "them",
        "then", "there", "these", "they", "think", "this", "those", "through", "time", "to",
        "too", "under", "up", "us", "very", "wanted", "was", "we", "were", "what", "when",
        "where", "which", "while", "who", "why", "will", "with", "without", "wondering",
        "would", "you", "your", "yours", "yourself",
    }
)
_ASSISTANT_RECALL_PATTERNS = (
    re.compile(
        r"\byou (?:mentioned|recommended|suggested|told|provided|said|created|wrote|made|gave|shared|listed|described|explained)\b"
    ),
    re.compile(r"\byour (?:previous|recommendation|suggestion|list)\b"),
    re.compile(r"\bwhat (?:did|was|were) (?:you|the .* you)\b"),
    re.compile(r"\bwhat did .+ say\b"),
    re.compile(r"\b(?:you|you've) (?:mentioned|recommended|suggested|created|wrote|made|said|gave|provided)\b"),
    re.compile(r"\btrying to recall\b|\bi(?:'m| am) trying to remember\b"),
)
_PREVIOUS_CHAT_RE = re.compile(r"\bprevious (?:conversation|chat)\b")
_SECOND_PERSON_RE = re.compile(r"\byou(?:r|'ve|'d|'ll)?\b")
_CONVERSATION_HEADER_RE = re.compile(
    r"^(?:\[[^\]]+\]\s*)?(user|assistant|system|human|ai)\s*:\s*", re.IGNORECASE
)


def _bounded_query_terms(query: str) -> set[str]:
    """Extract deterministic, bounded query terms for excerpt scoring."""
    terms = {
        token
        for token in re.findall(r"[a-z0-9_]{3,}", (query or "").casefold())
        if token
    }
    if len(terms) > MAX_EXCERPT_QUERY_TERMS:
        terms = set(
            sorted(terms, key=lambda token: (-len(token), token))[:MAX_EXCERPT_QUERY_TERMS]
        )
    return terms


def _query_term_matches(term: str, folded_piece: str) -> bool:
    """Bounded exact/prefix match supporting simple morphological variants."""
    if term in folded_piece:
        return True
    return len(term) >= 5 and term[:6] in folded_piece


def _query_term_matches_stem(term: str, folded_piece: str) -> bool:
    """Excerpt-local morphological match with plural/singular stem coverage."""
    if _query_term_matches(term, folded_piece):
        return True
    if len(term) >= 5 and term[:5] in folded_piece:
        return True
    if len(term) >= 4 and term.endswith("s") and term[:-1] in folded_piece:
        return True
    return False


def _assistant_recall_intent(query: str) -> bool:
    """Detect questions asking to recall prior assistant-provided content."""
    folded = " ".join((query or "").casefold().split())
    if not folded:
        return False
    if "remind me" in folded:
        return True
    if _PREVIOUS_CHAT_RE.search(folded) and _SECOND_PERSON_RE.search(folded):
        return True
    return any(pattern.search(folded) for pattern in _ASSISTANT_RECALL_PATTERNS)


def _excerpt_content_terms(query: str) -> set[str]:
    """Question content terms with bounded stopword filtering for span scoring."""
    terms = _bounded_query_terms(query)
    filtered = {term for term in terms if term not in _EXCERPT_STOPWORDS}
    return filtered or terms


def _conversation_messages(
    text: str, valid_nodes: Optional[list[dict[str, Any]]] = None
) -> Optional[list[dict[str, Any]]]:
    """Group conversation-turn lines into exact message ranges with roles.

    Role-bearing lines (``user:``/``assistant:``/``system:`` optionally with a
    ``[timestamp]`` prefix) start a new message; continuation lines stay in the
    current message. Scanning raw lines keeps multi-line turns intact even when
    the stored hierarchy bounded node count by merging adjacent spans. Returns
    None for non-conversation payloads so callers keep the legacy path.
    """
    if not isinstance(text, str) or not text:
        return None
    messages: list[dict[str, Any]] = []
    current: Optional[dict[str, Any]] = None
    cursor = 0
    for line in text.splitlines(keepends=True):
        line_without_eol = line.rstrip("\r\n")
        header = _CONVERSATION_HEADER_RE.match(line_without_eol)
        if header:
            role = _CONVERSATION_ROLE_MAP.get(header.group(1).casefold())
            if role is not None:
                current = {
                    "role": role,
                    "start": cursor,
                    "end": cursor + len(line_without_eol),
                }
                messages.append(current)
        elif current is not None and line_without_eol.strip():
            current["end"] = cursor + len(line_without_eol)
        cursor += len(line)
    if not messages:
        return None
    nodes = valid_nodes or []
    for message in messages:
        start = int(message["start"])
        end = int(message["end"])
        if end <= start:
            return None
        node_ids = [
            str(node.get("node_id"))
            for node in nodes
            if int(node.get("char_start", 0)) < end
            and int(node.get("char_end", 0)) > start
        ]
        message["node_ids"] = node_ids or [f"message:{start}:{end}"]
    return messages


def _conversation_message_scores(
    text: str, messages: list[dict[str, Any]], query: str
) -> list[float]:
    terms = _excerpt_content_terms(query)
    folded_messages = [
        text[int(message["start"]) : int(message["end"])].casefold()
        for message in messages
    ]
    count = len(messages)
    document_frequency = {
        term: sum(1 for folded in folded_messages if _query_term_matches_stem(term, folded))
        for term in terms
    }
    scores: list[float] = []
    for message, folded in zip(messages, folded_messages):
        hits = [term for term in terms if _query_term_matches_stem(term, folded)]
        if not hits:
            scores.append(0.0)
            continue
        idf = sum(math.log((count + 1) / (document_frequency[term] + 0.5)) for term in hits)
        length_bonus = 0.5 / (1 + (int(message["end"]) - int(message["start"])) / 500.0)
        scores.append(float(idf + length_bonus + 0.01))
    return scores


def _select_conversation_excerpt(
    text: str,
    messages: list[dict[str, Any]],
    query: str,
    max_chars: int,
    *,
    max_excerpt_spans: int = DEFAULT_EXCERPT_MAX_SPANS,
    hierarchy: Optional[dict[str, Any]] = None,
) -> Optional[tuple[str, dict[str, Any]]]:
    """Role-aware message-level excerpt packing for conversation memories.

    Evidence answers in conversation sessions are dominated by short user
    messages while assistant responses contain long advice lists that match
    generic query terms. Packing whole messages, prioritizing the expected
    answer role (assistant only for explicit recall-of-assistant questions),
    and ranking with bounded IDF scoring improves evidence completeness without
    increasing the excerpt character budget. Messages exceeding the budget are
    skipped unless no message fits, in which case a deterministic query window
    is returned so output is never empty.
    """
    if max_chars <= 0 or not messages:
        return None
    terms = _excerpt_content_terms(query)
    scores = _conversation_message_scores(text, messages, query)
    assistant_intent = _assistant_recall_intent(query)
    assistant_intent = _assistant_recall_intent(query)
    if assistant_intent:
        ordered = sorted(
            enumerate(messages), key=lambda item: (-scores[item[0]], item[0])
        )
    else:
        primary = [
            (index, message)
            for index, message in enumerate(messages)
            if message["role"] == "user"
        ]
        secondary = [
            (index, message)
            for index, message in enumerate(messages)
            if message["role"] != "user"
        ]
        primary.sort(key=lambda item: (-scores[item[0]], item[0]))
        secondary.sort(key=lambda item: (-scores[item[0]], item[0]))
        ordered = [*primary, *secondary]
    span_cap = max(32, int(max_excerpt_spans))
    selected_ranges: list[tuple[int, int]] = []
    selected_messages: list[dict[str, Any]] = []
    truncated_span = False
    for index, message in ordered:
        if len(selected_messages) >= span_cap:
            break
        start = int(message["start"])
        end = int(message["end"])
        if any(start < other_end and end > other_start for other_start, other_end in selected_ranges):
            continue
        message_length = end - start
        if message_length > max_chars:
            if selected_ranges:
                continue
            piece = text[start:end]
            window = _best_char_window(piece, terms, max_chars)
            window_start = start + window[0]
            excerpt_piece = text[window_start : window_start + len(window[1])]
            return excerpt_piece, {
                "selected_span_ids": list(message["node_ids"]),
                "expanded_to_parent_context": False,
                "span_count": len(message["node_ids"]),
                "truncated_span": True,
                "char_start": window_start,
                "char_end": window_start + len(excerpt_piece),
                "char_ranges": [[window_start, window_start + len(excerpt_piece)]],
                "multi_span_joined": False,
                "hierarchy_source": "role_message_spans",
                "selected_message_roles": [message["role"]],
                "selected_message_count": 1,
                "assistant_recall_intent": assistant_intent,
                "session_node_id": (hierarchy or {}).get("session_node_id"),
                "root_node_id": ((hierarchy or {}).get("root_node") or {}).get("node_id"),
            }
        trial_ranges = [*selected_ranges, (start, end)]
        _layout, trial_total = _layout_char_ranges(text, trial_ranges)
        if trial_total > max_chars:
            continue
        selected_ranges = trial_ranges
        selected_messages.append(message)
    if not selected_ranges:
        best_index = max(
            range(len(messages)), key=lambda idx: (scores[idx], -idx)
        )
        message = messages[best_index]
        start = int(message["start"])
        end = int(message["end"])
        window = _best_char_window(text[start:end], terms, max_chars)
        window_start = start + window[0]
        excerpt_piece = text[window_start : window_start + len(window[1])]
        truncated_span = True
        return excerpt_piece, {
            "selected_span_ids": list(message["node_ids"]),
            "expanded_to_parent_context": False,
            "span_count": len(message["node_ids"]),
            "truncated_span": truncated_span,
            "char_start": window_start,
            "char_end": window_start + len(excerpt_piece),
            "char_ranges": [[window_start, window_start + len(excerpt_piece)]],
            "multi_span_joined": False,
            "hierarchy_source": "role_message_spans",
            "selected_message_roles": [message["role"]],
            "selected_message_count": 1,
            "assistant_recall_intent": assistant_intent,
            "session_node_id": (hierarchy or {}).get("session_node_id"),
            "root_node_id": ((hierarchy or {}).get("root_node") or {}).get("node_id"),
        }
    layout, _total = _layout_char_ranges(text, selected_ranges)
    excerpt = "".join(separator + text[start:end] for start, end, separator in layout)
    char_ranges = [[start, end] for start, end, _separator in layout]
    contiguous = len(char_ranges) == 1 or all(
        char_ranges[i + 1][0] <= char_ranges[i][1] + 1
        for i in range(len(char_ranges) - 1)
    )
    selected_span_ids = [
        node_id for message in selected_messages for node_id in message["node_ids"]
    ]
    provenance: dict[str, Any] = {
        "selected_span_ids": selected_span_ids,
        "expanded_to_parent_context": len(selected_messages) > 1,
        "span_count": len(selected_span_ids),
        "truncated_span": truncated_span,
        "char_ranges": char_ranges,
        "multi_span_joined": len(selected_messages) > 1 and not contiguous,
        "hierarchy_source": "role_message_spans",
        "selected_message_roles": [message["role"] for message in selected_messages],
        "selected_message_count": len(selected_messages),
        "assistant_recall_intent": assistant_intent,
        "session_node_id": (hierarchy or {}).get("session_node_id"),
        "root_node_id": ((hierarchy or {}).get("root_node") or {}).get("node_id"),
    }
    if contiguous:
        provenance["char_start"] = min(entry[0] for entry in char_ranges)
        provenance["char_end"] = max(entry[1] for entry in char_ranges)
    return excerpt, provenance


def _span_node_id(memory_id: str, index: int) -> str:
    return f"span:{memory_id}:{index:03d}"


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _raw_ranges(text: str, max_span_chars: int) -> list[dict[str, Any]]:
    """Split text into exact, non-duplicated line/chunk ranges.

    Lines are preferred (conversation turns), long lines are split on sentence
    boundaries with deterministic overlapping character windows. Offsets are
    always relative to the full raw memory text.
    """
    if not text:
        return []
    ranges: list[dict[str, Any]] = []
    cursor = 0
    for line in text.split("\n"):
        start = cursor
        end = cursor + len(line)
        cursor = end + 1  # newline separator
        if not line.strip():
            continue
        speaker_match = _SPEAKER_RE.match(line)
        base_type = "turn" if speaker_match else "chunk"
        speaker = speaker_match.group(1).strip() if speaker_match else None
        if len(line) <= max_span_chars:
            ranges.append(
                {
                    "char_start": start,
                    "char_end": end,
                    "node_type": base_type,
                    "speaker": speaker,
                }
            )
            continue
        # Split long lines on sentence boundaries where possible.
        sentence_offsets: list[tuple[int, int]] = []
        sentence_cursor = 0
        for piece in _SENTENCE_SPLIT_RE.split(line):
            if not piece:
                continue
            piece_start = line.find(piece, sentence_cursor)
            if piece_start < 0:
                continue
            piece_end = piece_start + len(piece)
            sentence_offsets.append((piece_start, piece_end))
            sentence_cursor = piece_end
        if not sentence_offsets:
            sentence_offsets = [(0, len(line))]
        current_start: Optional[int] = None
        current_end: Optional[int] = None
        for piece_start, piece_end in sentence_offsets:
            if piece_end - piece_start > max_span_chars:
                if current_start is not None and current_end is not None:
                    ranges.append(
                        {
                            "char_start": start + current_start,
                            "char_end": start + current_end,
                            "node_type": base_type,
                            "speaker": speaker,
                        }
                    )
                    current_start = None
                # Hard split an overlong sentence with overlap.
                local = start + piece_start
                absolute_end = start + piece_end
                while local < absolute_end:
                    chunk_end = min(absolute_end, local + max_span_chars)
                    ranges.append(
                        {
                            "char_start": local,
                            "char_end": chunk_end,
                            "node_type": "chunk",
                            "speaker": speaker,
                        }
                    )
                    if chunk_end >= absolute_end:
                        break
                    local = max(local + 1, chunk_end - DEFAULT_SPAN_OVERLAP)
                continue
            if current_start is None:
                current_start, current_end = piece_start, piece_end
            elif piece_end - current_start <= max_span_chars:
                current_end = piece_end
            else:
                assert current_end is not None
                ranges.append(
                    {
                        "char_start": start + current_start,
                        "char_end": start + current_end,
                        "node_type": base_type,
                        "speaker": speaker,
                    }
                )
                current_start, current_end = piece_start, piece_end
        if current_start is not None and current_end is not None:
            ranges.append(
                {
                    "char_start": start + current_start,
                    "char_end": start + current_end,
                    "node_type": base_type,
                    "speaker": speaker,
                }
            )
    # Bound node count by merging adjacent ranges while preserving contiguous
    # char coverage; spans remain complete references into the raw text.
    while len(ranges) > MAX_SPANS_PER_MEMORY:
        merged: list[dict[str, Any]] = []
        index = 0
        while index < len(ranges):
            if index + 1 < len(ranges):
                left, right = ranges[index], ranges[index + 1]
                merged.append(
                    {
                        "char_start": left["char_start"],
                        "char_end": right["char_end"],
                        "node_type": "chunk",
                        "speaker": None,
                    }
                )
                index += 2
            else:
                merged.append(ranges[index])
                index += 1
        ranges = merged
    return ranges


def build_hierarchy_metadata(
    memory_id: str,
    text: str,
    user_id: str,
    session_id: Optional[str] = None,
    *,
    tags: Optional[list[str]] = None,
    max_span_chars: int = DEFAULT_SPAN_CHARS,
    content_policy: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build the deterministic hierarchy descriptor for one raw memory."""
    max_span_chars = max(64, int(max_span_chars))
    ranges = _raw_ranges(text or "", max_span_chars)
    root_node_id = f"memory:{memory_id}"
    session_node_id = (
        f"session:{user_id}:{session_id}" if session_id else None
    )
    nodes: list[dict[str, Any]] = []
    turn_ids: list[str] = []
    for index, item in enumerate(ranges):
        start, end = int(item["char_start"]), int(item["char_end"])
        node_id = _span_node_id(memory_id, index)
        node = {
            "node_id": node_id,
            "parent_id": root_node_id,
            "memory_id": memory_id,
            "node_type": item["node_type"],
            "index": index,
            "char_start": start,
            "char_end": end,
            "text_sha256": _hash_text((text or "")[start:end]),
            "offset_unit": "character",
            "offset_basis": "raw_memory_text",
            "session_id": session_id,
        }
        if item.get("speaker"):
            node["speaker"] = item["speaker"]
        nodes.append(node)
        if item["node_type"] == "turn":
            turn_ids.append(node_id)
    covered = bool(nodes) and nodes[0]["char_start"] == 0 and nodes[-1]["char_end"] == len(text or "")
    # If text has leading/trailing whitespace not included, raw text is still
    # retained; note coverage honestly rather than claiming full-span coverage.
    covered_spans = sum(1 for node in nodes)
    return {
        "schema_version": HIERARCHY_SCHEMA_VERSION,
        "memory_id": memory_id,
        "root_node": {
            "node_id": root_node_id,
            "node_type": "memory",
            "level": 4,
            "parent_id": session_node_id,
            "char_start": 0,
            "char_end": len(text or ""),
            "user_id": user_id,
            "session_id": session_id,
            "tags": list(tags or []),
        },
        "session_node_id": session_node_id,
        "session_id": session_id,
        "nodes": nodes,
        "node_types_present": sorted({node["node_type"] for node in nodes}),
        "turn_node_ids": turn_ids,
        "coverage": {
            "char_start": nodes[0]["char_start"] if nodes else 0,
            "char_end": nodes[-1]["char_end"] if nodes else 0,
            "text_char_length": len(text or ""),
            "span_count": covered_spans,
            "full_text_covered": covered,
        },
        "layers": {
            "raw_source_evidence": "payload.text (full retained)",
            "dialogue_turns_and_chunks": "nodes[] with exact char offsets",
            "session": session_node_id,
            "facts_entities_relationships": f"knowledge_graph linked from {root_node_id}",
            "episodic_semantic_procedural_summaries": "memory.type / consolidation / session summaries",
        },
        "graph_link": {
            "memory_node_id": root_node_id,
            "entity_nodes": f"entity:* (linked via {root_node_id})",
            "fact_nodes": f"fact:* (linked via {root_node_id})",
        },
        "content_indexing": {
            "raw_text_retained_in_payload": True,
            "lexical_index_full_text": True,
            "rerank_and_excerpt_source": "full_raw_text_with_hierarchy_spans",
            "dense_embedding_window_tokens": (content_policy or {}).get(
                "dense_embedding_window_tokens"
            ),
            "graph_extraction_max_chars": (content_policy or {}).get(
                "graph_extraction_max_chars"
            ),
            "categorization_full_text": True,
            "notes": "Full raw evidence is retained; dense embedding uses configured model window; "
            "derived graph extraction may be bounded and can be backfilled from raw text.",
        },
        "provenance": {
            "builder": "hippocampai.hierarchy",
            "schema_version": HIERARCHY_SCHEMA_VERSION,
            "built_at": datetime.now(timezone.utc).isoformat(),
        },
    }


def hierarchy_is_current(hierarchy: Any, memory_id: str, text: str) -> bool:
    if not isinstance(hierarchy, dict):
        return False
    if hierarchy.get("schema_version") != HIERARCHY_SCHEMA_VERSION:
        return False
    if hierarchy.get("memory_id") != memory_id:
        return False
    coverage = hierarchy.get("coverage") or {}
    if int(coverage.get("text_char_length", -1)) != len(text or ""):
        return False
    root = hierarchy.get("root_node") or {}
    if int(root.get("char_end", -1)) != len(text or ""):
        return False
    nodes = hierarchy.get("nodes")
    if not isinstance(nodes, list):
        return False
    for node in nodes:
        if not isinstance(node, dict):
            return False
        start, end = node.get("char_start"), node.get("char_end")
        if not isinstance(start, int) or not isinstance(end, int):
            return False
        if start < 0 or end < start or end > len(text or ""):
            return False
        if node.get("text_sha256") != _hash_text((text or "")[start:end]):
            return False
    return True


def attach_hierarchy_metadata(
    memory: Any,
    *,
    force: bool = False,
    max_span_chars: int = DEFAULT_SPAN_CHARS,
    content_policy: Optional[dict[str, Any]] = None,
) -> bool:
    """Attach/rebuild ``metadata['hierarchy']`` on a Memory-like object.

    Returns True when metadata was rebuilt. Existing user metadata keys are
    preserved; a stale hierarchy is rebuilt when text or schema changed.
    """
    existing = getattr(memory, "hierarchy", None)
    if not force and hierarchy_is_current(
        existing,
        str(getattr(memory, "id", "")),
        str(getattr(memory, "text", "") or ""),
    ):
        return False
    hierarchy = build_hierarchy_metadata(
        str(getattr(memory, "id", "")),
        str(getattr(memory, "text", "") or ""),
        str(getattr(memory, "user_id", "") or ""),
        getattr(memory, "session_id", None),
        tags=list(getattr(memory, "tags", None) or []),
        max_span_chars=max_span_chars,
        content_policy=content_policy,
    )
    try:
        memory.hierarchy = hierarchy
    except Exception:
        metadata = getattr(memory, "metadata", None)
        if not isinstance(metadata, dict):
            metadata = {}
            memory.metadata = metadata
        metadata["hierarchy"] = hierarchy
    return True


def _layout_selected_spans(
    text: str,
    valid_nodes: list[dict[str, Any]],
    selected_indices: set[int],
) -> tuple[list[tuple[int, int, int, str]], int]:
    """Lay out selected source slices in source order with explicit gap markers.

    Returns ``(entries, total_chars)`` where each entry is
    ``(node_index, char_start, char_end, separator)``. Ranges never overlap,
    and contiguous single-character separators (such as newlines) are copied
    from the raw text so contiguous excerpts remain exact source slices.
    """
    ordered = sorted(
        selected_indices,
        key=lambda idx: (
            int(valid_nodes[idx]["char_start"]),
            int(valid_nodes[idx]["char_end"]),
            idx,
        ),
    )
    layout: list[tuple[int, int, int, str]] = []
    previous_end: Optional[int] = None
    total_chars = 0
    for idx in ordered:
        node = valid_nodes[idx]
        start = int(node["char_start"])
        end = int(node["char_end"])
        if end <= start:
            continue
        if previous_end is not None and start < previous_end:
            continue
        separator = ""
        if previous_end is not None:
            if start == previous_end:
                separator = ""
            elif start == previous_end + 1 and text[previous_end:start]:
                separator = text[previous_end:start]
            elif start > previous_end:
                separator = _EXCERPT_GAP
        total_chars += len(separator) + (end - start)
        layout.append((idx, start, end, separator))
        previous_end = end
    return layout, total_chars


def _layout_char_ranges(
    text: str, ranges: list[tuple[int, int]]
) -> tuple[list[tuple[int, int, str]], int]:
    """Sort non-overlapping raw ranges and compute gap-aware layout size."""
    ordered = sorted(ranges, key=lambda item: (item[0], item[1]))
    layout: list[tuple[int, int, str]] = []
    total = 0
    previous_end: Optional[int] = None
    for start, end in ordered:
        start = max(0, min(len(text), int(start)))
        end = max(start, min(len(text), int(end)))
        if end <= start:
            continue
        if previous_end is not None and start < previous_end:
            if end <= previous_end:
                continue
            start = previous_end
        separator = ""
        if previous_end is not None:
            if start == previous_end:
                separator = ""
            elif start == previous_end + 1 and text[previous_end:start]:
                separator = text[previous_end:start]
            elif start > previous_end:
                separator = _EXCERPT_GAP
        total += len(separator) + (end - start)
        layout.append((start, end, separator))
        previous_end = end
    return layout, total


def select_hierarchy_excerpt(
    payload: dict[str, Any],
    query: str,
    max_chars: int,
    *,
    max_span_chars: int = DEFAULT_SPAN_CHARS,
    preferred_span_ids: Optional[list[str]] = None,
    preferred_span_ranges: Optional[list[dict[str, Any]]] = None,
    max_excerpt_spans: int = DEFAULT_EXCERPT_MAX_SPANS,
) -> Optional[tuple[str, dict[str, Any]]]:
    """Select compact evidence span(s) and selectively expand adjacent parent context.

    Query-relevant positive spans are packed in score order (with contiguous
    neighbor preference and index tie-breaks) up to ``max_excerpt_spans`` and
    the character budget; remaining budget then fills adjacent sibling context.
    Non-contiguous slices are joined with ``\\n...\\n`` without ever splitting a
    source span.

    Returns ``(excerpt, provenance)`` or None when no valid hierarchy is
    available (callers fall back to query-window truncation).
    """
    if max_chars <= 0:
        return None
    text = payload.get("text")
    hierarchy = payload.get("hierarchy")
    if hierarchy is None:
        metadata = payload.get("metadata")
        hierarchy = metadata.get("hierarchy") if isinstance(metadata, dict) else None
    if not isinstance(text, str) or not isinstance(hierarchy, dict):
        return None
    nodes = hierarchy.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        return None
    valid_nodes: list[dict[str, Any]] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        start, end = node.get("char_start"), node.get("char_end")
        if not isinstance(start, int) or not isinstance(end, int):
            continue
        if start < 0 or end < start or end > len(text):
            continue
        if node.get("memory_id") and node.get("memory_id") != hierarchy.get("memory_id"):
            continue
        if node.get("text_sha256") and node["text_sha256"] != _hash_text(text[start:end]):
            continue
        valid_nodes.append(node)
    if not valid_nodes:
        return None
    valid_nodes.sort(key=lambda item: (int(item["char_start"]), int(item["char_end"])))
    query_terms = _bounded_query_terms(query)

    def _span_score(index: int) -> float:
        node = valid_nodes[index]
        piece = text[int(node["char_start"]) : int(node["char_end"])].casefold()
        if not query_terms:
            return -float(index)
        # Query terms are pre-tokenized and bounded; substring/prefix checks
        # avoid re-tokenizing every turn span on long session memories for each
        # candidate result.
        hits = sum(1 for term in query_terms if _query_term_matches(term, piece))
        return float(hits) + 0.01 * (hits > 0)

    scores = [_span_score(index) for index in range(len(valid_nodes))]
    if preferred_span_ranges:
        # Direct child-span-vector offsets are authoritative even when a
        # lexical/synthetic hierarchy has different node IDs. Pack exact
        # preferred source slices, verify optional slice hashes, and (when
        # budget remains) adaptively fill with query-relevant/neighboring
        # parent spans so span retrieval preserves evidence/context coverage
        # instead of returning only tiny snippets.
        preferred_items: list[tuple[str, int, int]] = []
        for preferred in preferred_span_ranges:
            if not isinstance(preferred, dict):
                continue
            raw_start = preferred.get("char_start")
            raw_end = preferred.get("char_end")
            if not isinstance(raw_start, int) or not isinstance(raw_end, int):
                continue
            node_start = max(0, min(len(text), raw_start))
            node_end = max(node_start, min(len(text), raw_end))
            if node_end <= node_start:
                continue
            piece = text[node_start:node_end]
            expected_hash = preferred.get("text_sha256")
            if isinstance(expected_hash, str) and expected_hash:
                if _hash_text(piece) != expected_hash:
                    continue
            expected_parent_hash = preferred.get("parent_text_sha256")
            if isinstance(expected_parent_hash, str) and expected_parent_hash:
                if expected_parent_hash != _hash_text(text):
                    continue
            expected_parent_version = preferred.get("parent_version")
            actual_parent_version = payload.get("updated_at") or payload.get(
                "created_at"
            )
            if (
                expected_parent_version
                and actual_parent_version is not None
                and str(expected_parent_version) != str(actual_parent_version)
            ):
                continue
            span_id = str(preferred.get("span_id") or f"range:{node_start}:{node_end}")
            preferred_items.append((span_id, node_start, node_end))
        if preferred_items:
            # Pack preferred hit slices in rank order against the gap-aware
            # character budget. Skip overlaps/oversized lower-ranked hits, and
            # fall back to a query-centered window when the top hit alone is
            # larger than the whole excerpt budget.
            span_cap = max(1, int(max_excerpt_spans))
            selected_ranges: list[tuple[int, int]] = []
            selected_ids: list[str] = []
            layout: list[tuple[int, int, str]] = []
            total_chars = 0
            for span_id, start, end in preferred_items:
                if len(selected_ranges) >= span_cap:
                    break
                if any(
                    start < other_end and end > other_start
                    for other_start, other_end in selected_ranges
                ):
                    continue
                if end - start > max_chars:
                    if not selected_ranges:
                        piece = text[start:end]
                        window = _best_char_window(piece, query_terms, max_chars)
                        window_start = start + window[0]
                        excerpt_piece = text[window_start : window_start + len(window[1])]
                        return excerpt_piece, {
                            "selected_span_ids": [span_id],
                            "expanded_to_parent_context": False,
                            "span_count": 1,
                            "truncated_span": True,
                            "char_start": window_start,
                            "char_end": window_start + len(excerpt_piece),
                            "char_ranges": [[window_start, window_start + len(excerpt_piece)]],
                            "multi_span_joined": False,
                            "hierarchy_source": "preferred_span_vector",
                        }
                    continue
                trial_ranges = [*selected_ranges, (start, end)]
                trial_layout, trial_total = _layout_char_ranges(text, trial_ranges)
                if trial_total > max_chars:
                    continue
                selected_ranges = trial_ranges
                selected_ids.append(span_id)
                layout = trial_layout
                total_chars = trial_total
            if selected_ranges:
                expanded = False
                # Only expand when meaningful budget remains (avoid changing
                # tiny-budget semantics) and span cap allows further context.
                if max_chars - total_chars >= 256 and len(selected_ranges) < span_cap:
                    node_candidates: list[int] = []
                    for node_index, node in enumerate(valid_nodes):
                        node_start = int(node["char_start"])
                        node_end = int(node["char_end"])
                        if not any(
                            node_start < end and node_end > start
                            for start, end in selected_ranges
                        ):
                            node_candidates.append(node_index)
                    # Prefer query-relevant spans first, then adjacent parent
                    # context near preferred slices, deterministic tie-break.
                    preferred_anchor = [
                        (start + end) / 2.0 for start, end in selected_ranges
                    ]
                    node_candidates.sort(
                        key=lambda idx: (
                            -scores[idx],
                            min(
                                abs(int(valid_nodes[idx]["char_start"]) - anchor)
                                for anchor in preferred_anchor
                            ),
                            idx,
                        )
                    )
                    for node_index in node_candidates:
                        if len(selected_ranges) >= span_cap:
                            break
                        node = valid_nodes[node_index]
                        candidate_range = (
                            int(node["char_start"]),
                            int(node["char_end"]),
                        )
                        trial_ranges = [*selected_ranges, candidate_range]
                        _trial_layout, trial_total = _layout_char_ranges(
                            text, trial_ranges
                        )
                        if trial_total > max_chars:
                            continue
                        selected_ranges = trial_ranges
                        selected_ids.append(str(node.get("node_id")))
                        expanded = True
                    layout, total_chars = _layout_char_ranges(text, selected_ranges)
                pieces = [
                    (separator + text[start:end])
                    for start, end, separator in layout
                ]
                joined = "".join(pieces)
                char_ranges = [[start, end] for start, end, _sep in layout]
                contiguous = len(char_ranges) == 1 or all(
                    char_ranges[i + 1][0] <= char_ranges[i][1] + 1
                    for i in range(len(char_ranges) - 1)
                )
                range_provenance: dict[str, Any] = {
                    "selected_span_ids": selected_ids,
                    "expanded_to_parent_context": expanded,
                    "span_count": len(selected_ids),
                    "truncated_span": False,
                    "char_ranges": char_ranges,
                    "multi_span_joined": len(selected_ids) > 1 and not contiguous,
                    "hierarchy_source": "preferred_span_vector",
                }
                if contiguous:
                    range_provenance["char_start"] = min(r[0] for r in char_ranges)
                    range_provenance["char_end"] = max(r[1] for r in char_ranges)
                range_provenance["session_node_id"] = hierarchy.get("session_node_id")
                range_provenance["root_node_id"] = (hierarchy.get("root_node") or {}).get(
                    "node_id"
                )
                return joined, range_provenance
    if preferred_span_ids:
        preferred_order = {
            str(span_id): rank
            for rank, span_id in enumerate(preferred_span_ids)
            if span_id
        }
        preferred_indexes = sorted(
            (
                (preferred_order[str(node.get("node_id"))], index)
                for index, node in enumerate(valid_nodes)
                if str(node.get("node_id")) in preferred_order
            ),
            key=lambda item: item[0],
        )
        if preferred_indexes:
            legacy_pieces: list[str] = []
            legacy_selected_ids: list[str] = []
            legacy_char_ranges: list[list[int]] = []
            truncated = False
            total_chars = 0
            for _rank, index in preferred_indexes:
                node = valid_nodes[index]
                node_start = int(node["char_start"])
                node_end = int(node["char_end"])
                piece = text[node_start:node_end]
                if len(piece) > max_chars:
                    if legacy_pieces:
                        continue
                    window = _best_char_window(piece, query_terms, max_chars)
                    window_start = node_start + window[0]
                    excerpt_piece = text[window_start : window_start + len(window[1])]
                    return excerpt_piece, {
                        "selected_span_ids": [str(node.get("node_id"))],
                        "expanded_to_parent_context": False,
                        "span_count": 1,
                        "truncated_span": True,
                        "char_start": window_start,
                        "char_end": window_start + len(excerpt_piece),
                        "char_ranges": [[window_start, window_start + len(excerpt_piece)]],
                        "multi_span_joined": False,
                        "hierarchy_source": "preferred_span_vector",
                    }
                separator = ""
                if legacy_pieces:
                    previous_end = legacy_char_ranges[-1][1]
                    if node_start == previous_end + 1 and text[previous_end:node_start]:
                        # One-character separator (e.g. newline) preserves the
                        # raw contiguous source slice without synthetic gaps.
                        separator = text[previous_end:node_start]
                    elif node_start > previous_end:
                        separator = "\n...\n"
                    elif node_start < previous_end:
                        # Overlapping preferred windows: extend only the new tail
                        # so exact source text remains contiguous and searchable.
                        overlap_end = legacy_char_ranges[-1][1]
                        if node_end <= overlap_end:
                            continue
                        piece = text[overlap_end:node_end]
                        node_start = overlap_end
                needed = total_chars + len(separator) + len(piece)
                if needed > max_chars:
                    if not legacy_pieces:
                        truncated = True
                        continue
                    continue
                if separator:
                    legacy_pieces.append(separator)
                legacy_pieces.append(piece)
                total_chars = needed
                legacy_selected_ids.append(str(node.get("node_id")))
                legacy_char_ranges.append([node_start, node_end])
            if legacy_pieces:
                joined = "".join(legacy_pieces)
                contiguous = (
                    len(legacy_char_ranges) == 1
                    or all(
                        legacy_char_ranges[i + 1][0] <= legacy_char_ranges[i][1] + 1
                        for i in range(len(legacy_char_ranges) - 1)
                    )
                )
                provenance: dict[str, Any] = {
                    "selected_span_ids": legacy_selected_ids,
                    "expanded_to_parent_context": False,
                    "span_count": len(legacy_selected_ids),
                    "truncated_span": truncated,
                    "char_ranges": legacy_char_ranges,
                    "multi_span_joined": len(legacy_selected_ids) > 1 and not contiguous,
                    "hierarchy_source": "preferred_span_vector",
                }
                if contiguous:
                    provenance["char_start"] = min(r[0] for r in legacy_char_ranges)
                    provenance["char_end"] = max(r[1] for r in legacy_char_ranges)
                provenance["session_node_id"] = hierarchy.get("session_node_id")
                provenance["root_node_id"] = (hierarchy.get("root_node") or {}).get("node_id")
                return joined, provenance
    conversation_messages = _conversation_messages(text, valid_nodes)
    if conversation_messages is not None:
        conversation_selection = _select_conversation_excerpt(
            text,
            conversation_messages,
            query,
            max_chars,
            max_excerpt_spans=max_excerpt_spans,
            hierarchy=hierarchy,
        )
        if conversation_selection is not None:
            return conversation_selection
    best_index = max(range(len(valid_nodes)), key=lambda idx: (scores[idx], -idx))
    best_node = valid_nodes[best_index]
    best_id = str(best_node.get("node_id"))
    start = int(best_node["char_start"])
    end = int(best_node["char_end"])
    if end - start > max_chars:
        window = _best_char_window(text[start:end], query_terms, max_chars)
        window_start = start + window[0]
        window_end = window_start + len(window[1])
        return text[window_start:window_end], {
            "selected_span_ids": [best_id],
            "expanded_to_parent_context": False,
            "span_count": 1,
            "truncated_span": True,
            "char_start": window_start,
            "char_end": window_end,
            "char_ranges": [[window_start, window_end]],
            "multi_span_joined": False,
            "hierarchy_source": "hierarchy_spans",
            "session_node_id": hierarchy.get("session_node_id"),
            "root_node_id": (hierarchy.get("root_node") or {}).get("node_id"),
        }
    if scores[best_index] > 0:
        span_cap = max(1, int(max_excerpt_spans))
        packed: set[int] = {best_index}

        def _overlaps_packed(index: int) -> bool:
            node = valid_nodes[index]
            node_start = int(node["char_start"])
            node_end = int(node["char_end"])
            for other_index in packed:
                other = valid_nodes[other_index]
                other_start = int(other["char_start"])
                other_end = int(other["char_end"])
                if node_start < other_end and node_end > other_start:
                    return True
            return False

        def _try_pack(index: int) -> bool:
            if index in packed or len(packed) >= span_cap:
                return False
            if _overlaps_packed(index):
                return False
            trial = packed | {index}
            _trial_layout, trial_total = _layout_selected_spans(text, valid_nodes, trial)
            if trial_total > max_chars:
                return False
            packed.add(index)
            return True

        positive_candidates = [
            index
            for index in range(len(valid_nodes))
            if index != best_index and scores[index] > 0
        ]
        # Positive-overlap evidence comes first, with higher overlap and nearby
        # session context preferred; index makes ties deterministic.
        positive_candidates.sort(
            key=lambda index: (-scores[index], abs(index - best_index), index)
        )
        for index in positive_candidates:
            if len(packed) >= span_cap:
                break
            _try_pack(index)

        # Fill remaining budget with adjacent sibling context only after all
        # useful positive-overlap spans have been considered.
        while len(packed) < span_cap:
            boundary: set[int] = set()
            for index in packed:
                if index - 1 >= 0 and index - 1 not in packed:
                    boundary.add(index - 1)
                if index + 1 < len(valid_nodes) and index + 1 not in packed:
                    boundary.add(index + 1)
            if not boundary:
                break
            added = False
            for index in sorted(
                boundary,
                key=lambda candidate: (
                    -scores[candidate],
                    abs(candidate - best_index),
                    candidate,
                ),
            ):
                if _try_pack(index):
                    added = True
                    break
            if not added:
                break

        packed_layout, _ = _layout_selected_spans(text, valid_nodes, packed)
        packed_pieces: list[str] = []
        packed_ranges: list[list[int]] = []
        packed_ids: list[str] = []
        for index, node_start, node_end, separator in packed_layout:
            if separator:
                packed_pieces.append(separator)
            packed_pieces.append(text[node_start:node_end])
            packed_ranges.append([node_start, node_end])
            packed_ids.append(str(valid_nodes[index].get("node_id")))
        joined = "".join(packed_pieces)
        contiguous = len(packed_ranges) == 1 or all(
            packed_ranges[i + 1][0] <= packed_ranges[i][1] + 1
            for i in range(len(packed_ranges) - 1)
        )
        packed_provenance: dict[str, Any] = {
            "selected_span_ids": packed_ids,
            "expanded_to_parent_context": any(
                index != best_index for index, *_rest in packed_layout
            ),
            "span_count": len(packed_ids),
            "truncated_span": False,
            "char_ranges": packed_ranges,
            "multi_span_joined": len(packed_ids) > 1 and not contiguous,
            "hierarchy_source": "hierarchy_spans",
        }
        if contiguous:
            packed_provenance["char_start"] = min(r[0] for r in packed_ranges)
            packed_provenance["char_end"] = max(r[1] for r in packed_ranges)
        packed_provenance["session_node_id"] = hierarchy.get("session_node_id")
        packed_provenance["root_node_id"] = (hierarchy.get("root_node") or {}).get("node_id")
        return joined, packed_provenance
    # No query terms hit: retain deterministic best-index selection and expand
    # contiguous adjacent sibling spans within the budget.
    selected = {best_index}
    selected_ids = [best_node["node_id"]]
    # Expand to adjacent sibling spans (parent/session context) only while
    # the combined excerpt stays inside the requested character budget.
    left = best_index - 1
    right = best_index + 1
    expanded = False
    while left >= 0 or right < len(valid_nodes):
        candidates = []
        if left >= 0:
            candidates.append(left)
        if right < len(valid_nodes):
            candidates.append(right)
        if not candidates:
            break
        # Prefer the next span with higher query overlap, then right context.
        next_index = max(
            candidates,
            key=lambda idx: (scores[idx], -abs(idx - best_index), idx),
        )
        next_node = valid_nodes[next_index]
        next_start = min(start, int(next_node["char_start"]))
        next_end = max(end, int(next_node["char_end"]))
        if next_end - next_start > max_chars:
            break
        start, end = next_start, next_end
        selected.add(next_index)
        selected_ids.append(next_node["node_id"])
        expanded = True
        if next_index == left:
            left -= 1
        else:
            right += 1
    return text[start:end], {
        "selected_span_ids": selected_ids,
        "expanded_to_parent_context": expanded,
        "span_count": len(selected_ids),
        "truncated_span": False,
        "char_start": start,
        "char_end": end,
        "char_ranges": [[start, end]],
        "multi_span_joined": False,
        "hierarchy_source": "hierarchy_spans",
        "session_node_id": hierarchy.get("session_node_id"),
        "root_node_id": (hierarchy.get("root_node") or {}).get("node_id"),
    }


def select_text_hierarchy_excerpt(
    memory_id: str,
    text: str,
    query: str,
    max_chars: int,
    *,
    user_id: str = "",
    session_id: Optional[str] = None,
    max_span_chars: int = DEFAULT_SPAN_CHARS,
    preferred_span_ids: Optional[list[str]] = None,
    preferred_span_ranges: Optional[list[dict[str, Any]]] = None,
    max_excerpt_spans: int = DEFAULT_EXCERPT_MAX_SPANS,
) -> Optional[tuple[str, dict[str, Any]]]:
    """Deterministic span selection directly from raw text.

    Used when the derived hierarchy descriptor is intentionally not hydrated
    for candidate lists (lexical snapshots omit it for latency). Offsets and
    node IDs are generated by the same canonical range builder used for stored
    descriptors, so provenance remains stable; callers needing full stored
    hashes can retrieve them via ``get_memory_hierarchy``/backfill.
    """
    if max_chars <= 0 or not isinstance(text, str) or not text:
        return None
    ranges = _raw_ranges(text, max(64, int(max_span_chars)))
    if not ranges:
        return None
    root_node_id = f"memory:{memory_id}"
    session_node_id = f"session:{user_id}:{session_id}" if session_id else None
    nodes = [
        {
            "node_id": _span_node_id(memory_id, index),
            "parent_id": root_node_id,
            "memory_id": memory_id,
            "char_start": int(item["char_start"]),
            "char_end": int(item["char_end"]),
            "node_type": item.get("node_type", "chunk"),
            **({"speaker": item["speaker"]} if item.get("speaker") else {}),
        }
        for index, item in enumerate(ranges)
    ]
    synthetic_hierarchy = {
        "memory_id": memory_id,
        "root_node": {"node_id": root_node_id},
        "session_node_id": session_node_id,
        "nodes": nodes,
    }
    selected = select_hierarchy_excerpt(
        {"text": text, "hierarchy": synthetic_hierarchy},
        query,
        max_chars,
        preferred_span_ids=preferred_span_ids,
        preferred_span_ranges=preferred_span_ranges,
        max_excerpt_spans=max_excerpt_spans,
    )
    if selected is None:
        return None
    excerpt, provenance = selected
    if provenance.get("hierarchy_source") != "role_message_spans":
        provenance = {**provenance, "hierarchy_source": "deterministic_text_spans"}
    return excerpt, provenance


def _best_char_window(segment: str, query_terms: set[str], max_chars: int) -> tuple[int, str]:
    if len(segment) <= max_chars:
        return 0, segment

    def _score_tokens(tokens: set[str]) -> float:
        hits = 0
        for term in query_terms:
            if term in tokens:
                hits += 1
            elif len(term) >= 5 and any(token.startswith(term[:6]) for token in tokens):
                hits += 1
        return float(hits)

    units = [line for line in segment.splitlines() if line.strip()] or [segment]
    best = (0, segment[:max_chars])
    best_score = -1.0
    current = ""
    for unit in units:
        candidate = f"{current}\n{unit}".strip() if current else unit
        if len(candidate) > max_chars and current:
            tokens = set(re.findall(r"[a-z0-9_]{3,}", current.casefold()))
            score = _score_tokens(tokens)
            if score > best_score:
                best_score, best = score, (segment.find(current), current)
            current = unit
            candidate = unit
        if len(candidate) > max_chars:
            for offset in range(0, len(candidate), max(1, max_chars // 2)):
                piece = candidate[offset : offset + max_chars]
                tokens = set(re.findall(r"[a-z0-9_]{3,}", piece.casefold()))
                score = _score_tokens(tokens)
                if score > best_score:
                    best_score = score
                    best = (offset, piece)
            current = ""
        else:
            current = candidate
    if current:
        tokens = set(re.findall(r"[a-z0-9_]{3,}", current.casefold()))
        score = _score_tokens(tokens)
        if score > best_score:
            start = segment.rfind(current)
            best = (max(0, start), current)
    return best


def persistent_node_id(*parts: str) -> str:
    """Stable UUID-compatible node id for future external child storage."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "hippocampai:hierarchy:" + ":".join(parts)))


def backfill_hierarchy_payloads(
    qdrant_store: Any,
    collections: list[str],
    *,
    user_id: Optional[str] = None,
    dry_run: bool = False,
    page_size: int = 1000,
    max_points: Optional[int] = None,
) -> dict[str, int]:
    """Idempotently add/update hierarchy metadata on existing stored payloads.

    Uses paginated collection scans and preserves all other payload fields.
    Deletion/invalidation follows normal memory deletion (the hierarchy lives in
    the memory payload) and text updates rebuild it on write.
    """
    filters = {"user_id": user_id} if user_id else None
    stats = {"scanned": 0, "updated": 0, "current": 0, "skipped": 0, "failed": 0}
    for collection in collections:
        scroll_all = getattr(qdrant_store, "scroll_all", None)
        if callable(scroll_all):
            points = scroll_all(
                collection_name=collection,
                filters=filters,
                page_size=page_size,
                max_points=max_points,
            )
        else:
            points = qdrant_store.scroll(
                collection_name=collection, filters=filters, limit=1000
            )
        for point in points:
            stats["scanned"] += 1
            payload = point.get("payload") if isinstance(point, dict) else None
            memory_id = str(point.get("id") or (payload or {}).get("id") or "")
            if not isinstance(payload, dict) or not memory_id:
                stats["skipped"] += 1
                continue
            text = payload.get("text")
            if not isinstance(text, str):
                stats["skipped"] += 1
                continue
            existing_hierarchy = payload.get("hierarchy")
            if existing_hierarchy is None:
                metadata = payload.get("metadata")
                existing_hierarchy = (
                    metadata.get("hierarchy") if isinstance(metadata, dict) else None
                )
            if hierarchy_is_current(existing_hierarchy, memory_id, text):
                stats["current"] += 1
                continue
            new_hierarchy = build_hierarchy_metadata(
                memory_id,
                text,
                str(payload.get("user_id") or user_id or ""),
                payload.get("session_id"),
                tags=list(payload.get("tags") or []),
            )
            if dry_run:
                stats["updated"] += 1
                continue
            try:
                updated_payload = dict(payload)
                updated_payload["hierarchy"] = new_hierarchy
                metadata = updated_payload.get("metadata")
                if isinstance(metadata, dict) and "hierarchy" in metadata:
                    cleaned_metadata = dict(metadata)
                    cleaned_metadata.pop("hierarchy", None)
                    updated_payload["metadata"] = cleaned_metadata
                ok = qdrant_store.update(collection, memory_id, updated_payload)
                if ok:
                    stats["updated"] += 1
                else:
                    stats["failed"] += 1
            except Exception:  # noqa: BLE001 - count and continue backfill
                stats["failed"] += 1
    return stats
