# Phase 95: Cache and Context Correctness

Status: **IMPLEMENTED / TESTED** for cache content/version invalidation,
restore-triggered durable cache generations, and hard token-budget enforcement
across SDK, REST and MCP. Existing thresholds and retrieval behavior are
unchanged; benchmark quality/performance targets remain as reported in Phase 92
(unmet/blocked items are not re-labelled as passed).

## Implemented

1. **Durable cross-worker cache generations**
   - Added `memory_cache_generations` to the independent control store
     (`consistency/control_store.py` SQLite control DB and PostgreSQL
     `hippocampai_control` schema) with atomic monotonic
     `get_cache_generation(scope)` / `bump_cache_generation(scope)`.
   - Sync SDK query-cache keys include the durable generation (plus existing
     tenant write version), so a restore/rollback on another worker makes all
     old cache entries unreachable without scanning process-local caches.
   - Service/Redis query-cache keys include the durable generation (`schema: 3`);
     restore and rollback stages bump the generation as part of cache
     invalidation; standalone SQLite metadata restore bumps it in the same
     control ledger reconciliation path.

2. **Content versions and stale cached-text prevention**
   - Sync client query-cache hits revalidate live Qdrant payloads and now
     compare the content version of all content-bearing fields present on the
     live payload (text, user/session/type, importance, confidence, tags,
     metadata, expires_at) against the cached snapshot, independent of
     `updated_at`; an out-of-band text edit that reuses/omits timestamps cannot
     return stale cached text.
   - Service memory cache (`get_memory`) verifies cached payloads against the
     live Qdrant payload content/visibility before serving; Redis query-cache
     hit paths also validate live content versions and fail closed to durable
     retrieval when stale/unavailable.
   - Existing cache locks, LRU/TTL bounds, tombstone/exclusion visibility checks
     and fallback behavior remain intact.

3. **Hard token budgets across SDK, REST and MCP**
   - `ContextAssembler` discovers a real tokenizer when available
     (`client.tokenizer`, `embedder.tokenizer` or `embedder.model.tokenizer`)
     and uses it consistently for item selection, summaries, span excerpts,
     formatted-line fitting and final output verification; when no tokenizer is
     available it records the conservative `chars_div_4_estimate` fallback in
     pack metadata (`token_counter_method`, `token_counter_model`).
   - `_build_pack` now enforces the hard budget against the actual final
     formatted `final_context_text` (numbering, timestamps, conflict labels,
     provenance, excerpt markers, newlines): items that would exceed the
     budget are trimmed to a bounded prefix when possible or dropped with
     `DropReason.TOKEN_BUDGET`; `total_tokens` is the actual final output token
     count, `budget_enforced` is verified, and `tokens_remaining` is never
     negative.
   - REST context routes (`/v1/context:assemble` and
     `/:assemble/text`) independently verify `count_context_tokens` and
     `pack.total_tokens` against `request.token_budget`, returning HTTP 400
     instead of exposing an oversized pack; `/assemble/text` reports actual
     counted tokens.
   - MCP server adds a read-only `assemble_context` tool (user-scoped, no
     `user_id` input) with `token_budget`/`max_items`, verifies the hard budget
     before returning text/citations/token count, and exposes an explicit tool
     error if the client somehow returns an oversized pack.

## Tests / measured evidence

- `tests/test_phase95_cache_context.py` (10 unit tests):
  - out-of-band Qdrant text edit with same `updated_at` invalidates stale sync
    cache hit and recall returns fresh text;
  - durable cache generation change alters sync cache key and forces recompute;
  - restore and rollback bump durable cache generation and persist it in the
    control store;
  - service `get_memory` rejects stale cached payload and returns fresh live
    payload;
  - service `recall_memories` rejects stale Redis query-cache result and calls
    retriever to return fresh text;
  - concurrent cache fills (4 reader threads) and mutation (update thread)
    finish without errors/stale final recall;
  - tokenizer-backed context assembler enforces actual final formatted token
    count <= budget with matching `token_counter_method`;
  - fallback no-tokenizer huge input is trimmed fail-closed <= 100 tokens;
  - REST context routes reject oversized pack HTTP 400 and report actual token
    count for valid output;
  - MCP `assemble_context` tool returns budget-compliant result and rejects
    oversized pack with tool error.
- Existing affected suites re-run: context assembly, context entity focus,
  Phase 6 context provenance/summary, Phase 30/33 budget/excerpt, Phase 7
  provider/API parity, Phase 20 retrieval hardening, Phase 47/16 observability
  cache metrics, Phase 27 forgetting, Phase 69 reliability, Phase 88 latency
  cache tests, Phase 91 reliability tests, and MCP server tests (updated tool
  surface expectation to include the new read-only `assemble_context` tool).

## Compatibility / notes

- MCP tool surface adds `assemble_context` (read-only allowlist updated);
  existing tools and user scoping are unchanged and `user_id` remains
  server-bound/non-client-supplied.
- Query-cache key schema advances to include generation (`schema: 3` for
  service; sync payload adds `cache_generation`); old entries simply miss and
  are bounded/LRU-evicted.
- Hard budgets use the configured embedder tokenizer when present; fallback
  estimate is explicit in metadata. No hidden benchmark-specific logic or
  target relaxation was added.

## Honest remaining gaps / blockers

- Tokenizer discovery uses the configured client/embedder tokenizer; if a
  deployment uses a custom LLM tokenizer different from the embedding tokenizer,
  the estimate/embedding tokenizer count is used and explicitly labelled rather
  than claimed as the answer model's exact tokenizer.
- Full Phase 93 release certification remains a separate PR after all stacked
  performance/quality/load/coverage work; Phase 92 unmet quality/performance
  targets and blocked external evaluations are unchanged.
