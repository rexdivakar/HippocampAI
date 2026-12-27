# ADR 0006: Canonical hierarchy metadata and span-first retrieval excerpts

Status: Accepted (Phase 33)
Date: 2026-12-27

## Context

Phase 31 added a session-neighbour score boost and query-window excerpts but
that was not canonical hierarchical indexing. Long memories had no durable
parent/child span metadata with exact character offsets, no explicit session
link, and no backfill path for existing payloads. Long-document context was
selected by a character window rather than by indexed evidence spans.

## Decisions

1. **Canonical hierarchy descriptor on each memory.** `src/hippocampai/hierarchy`
   builds a deterministic JSON descriptor stored in a new additive
   `Memory.hierarchy` field (payload key ``hierarchy``; old payloads default to
   `None`). It contains:
   - root memory node `memory:{memory_id}` (level 4 memory/raw record);
   - deterministic child span nodes with exact character offsets
     (`offset_unit=character`, `offset_basis=raw_memory_text`), SHA-256 of the
     exact text slice, turn/chunk type and detected speaker;
   - session parent node id `session:{user_id}:{session_id}` when a session is
     present;
   - `layers`/`graph_link` declarations linking raw evidence, turns/chunks,
     sessions, facts/entities/relationships (owned by graph, linked from memory
     node), episodic/semantic/procedural/summaries (via memory type,
     consolidation/session summaries);
   - explicit `content_indexing` policy recording that raw text and lexical
     full text are retained, the configured dense embedding window and graph
     extraction bound (derived graph extraction is bounded/configurable).
   Span text is not duplicated; offsets reference raw `payload.text`.
2. **Incremental lifecycle.** Creation and text/tag/metadata updates rebuild
   hierarchy metadata when stale (schema/text/offset/hash mismatch); user
   `metadata` is not polluted. Hard deletion removes the payload and its
   hierarchy with the normal forgetting pipeline. Portable export/import
   rebuilds hierarchy on restore/update.
3. **Backfill.** `MemoryClient.backfill_hierarchy(user_id, dry_run)` and
   `backfill_hierarchy_payloads` scan paginated collections, preserve all other
   payload/metadata fields, skip current descriptors idempotently, and write the
   additive `hierarchy` payload key. Existing payloads without hierarchy remain
   backward compatible and use fallback query-window excerpts until backfilled.
4. **Span-first retrieval and selective parent expansion.**
   `select_hierarchy_excerpt` validates offsets/hashes, scores spans by query
   overlap, picks the best compact evidence span, then expands to adjacent
   sibling spans only while the excerpt stays inside
   `RETRIEVAL_EXCERPT_MAX_CHARS`. The parent memory ID is preserved; breakdown
   records selected span IDs, root/session IDs, character bounds, and whether
   parent context was expanded. Invalid/missing hierarchy falls back to the
   query-aware character window. `get_memory_hierarchy()` exposes the durable
   descriptor.
5. **Full-text categorization for evidence integrity.** Semantic categorization
   no longer truncates to a 2,000-char prefix; type/tag signals over later
   document content are not permanently discarded (ingestion cost tradeoff is
   measured/documented).
6. **Budget-aware context assembly excerpts.** `ContextAssembler` now uses
   hierarchy span selection when a memory exceeds remaining budget (after
   optional summarization), labels items/pack lines as excerpts with original
   character counts and offsets, keeps hard token budgets, supports optional
   timestamps/provenance citations and explicitly flags contradictory/conflicting
   memories (`conflict_flagged_memory_ids`).

## Consequences

- Existing tests expecting `memory.metadata` equality are unaffected because
  hierarchy is a separate model/payload field; old data remains readable.
- Payloads are modestly larger (nodes hold offsets/hashes, not duplicated text).
- Span-first excerpts improve long-document late-evidence context selection and
  provide canonical provenance; dense embedding window truncation and bounded
  graph extraction remain recorded tradeoffs pending multi-vector/chunk
  embedding evaluation.
