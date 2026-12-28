# 0011 — Phase 38: bounded query parsing, Qdrant child-span ANN index, durable recovery and actual-data calibration

Date: 2026-12-27
Status: Accepted

## Context

Phase 37's query planner introduced regex parsing for entities and conjunction
splitting that triggered CodeQL #21/#22 complexity concerns on adversarial
input. The opt-in span index was a SQLite exact-cosine implementation that read
all tenant vectors into memory, and its writes were best-effort without
independent checkpoints, fencing, retries or deletion verification. The
reranker confidence gate used a synthetic 35-sample calibration artifact and
was disabled by default. Ingestion and retrieval still missed latency and
completeness targets, and PostgreSQL batch mutations remained per-item
compensated fallbacks.

## Decisions

1. **Bounded linear query parsing**: query character (`QUERY_MAX_CHARS`,
   default 4096, hard ceiling 32768) and whitespace-token (`QUERY_MAX_TOKENS`,
   default 512, hard ceiling 2048) limits clip input; entity extraction,
   conjunction splitting and simple question splits use explicit bounded
   scanners with no ambiguous regular expressions. The clipped query is used
   end-to-end by retrieval and enforced as request budgets at REST/MCP entry
   points.
2. **Production child-span vectors live in tenant-filtered Qdrant ANN
   collections**, not SQLite brute force: a dedicated collection stores only
   span vectors plus tenant/collection/memory/span offsets, SHA-256, provenance
   and model/dimension/schema version; raw evidence remains in parent payloads.
   Legacy SQLite exact search remains as a deprecated small-scale/test fallback
   only (`SPAN_VECTOR_BACKEND=sqlite`).
3. **Independent durable span-index state**: a separate SQLite state/outbox
   database tracks scoped `(user_id, collection)` checkpoints, model signatures,
   leases/fencing tokens, retryable outbox rows (dead-letter after max attempts)
   and verified deletion records. Checkpoints advance only through contiguous
   durable change-log events with CAS/fencing and only after Qdrant writes are
   verified. Reconciliation refuses tombstoned/absent parents, verifies deletions, cleans stale
   writes when outbox rows were concurrently scrubbed, and full-scope rebuilds
   are fenced. Collection recreation and metadata restore invalidate derived
   state; hard forget scrubs outbox rows.
4. **One canonical span-index factory/config** is shared by SDK, async/REST
   service and MCP; `ENABLE_SPAN_VECTORS=false` remains default until a full
   actual-dataset enabled-vs-disabled benchmark demonstrates benefit.
5. **Backup/restore includes optional derived state but never trusts it after
   restore**: manifests checksums for `lexical`/`span_state` may be restored, then
   all derived checkpoints/outbox/verifications are invalidated so stale child
   spans cannot survive. Immutable backups/external exports remain outside live
   erasure and are documented honestly.
6. **True PostgreSQL batch mutations** use one transaction with sorted
   per-memory advisory locks plus full lease/fencing/version/idempotency
   validation, matching SQLite batch semantics and removing the compensated
   fallback for PostgreSQL.
7. **Multi-hop retrieval uses bounded independent subquery/entity searches and
   normalized RRF fusion** with provenance, not just concatenated query text;
   entity aliases add a small bounded score bonus; production diversity uses
   evidence-aware ordering; multi-span excerpt selection accepts authoritative
   child-vector character ranges. Comparison queries without decomposition do
   not add duplicate entity+query searches because measured results showed no
   recall gain and higher P95.
8. **Reranker gating calibration uses actual held-out SciFact qrels**: official
   train qrels are split for fit/threshold selection and official test qrels are
   the held-out validation set. Gating stays opt-in (`RERANK_GATING=false`
   default) and `RERANK_PRE_CONFIDENCE_THRESHOLD` now defaults to `None` so
   enabling gating uses the artifact threshold. The small 30-sample held-out
   calibration is reported honestly (Brier 0.1985, ECE 0.2548) and is not a
   production-wide quality guarantee.
9. **Ingestion micro-optimizations preserve semantics**: precompiled patterns,
   sound required-literal hints for injection/category/topic checks, shallow
   categorizer copy, linear identifier scanner, `MAX(rowid)` eviction check,
   batched tombstone precheck, and lighter batch request digests. No benchmark-
   specific shortcuts and no default disabling of graph/lifecycle features.

## Consequences

Query parsing is linear and bounded; child-span search scales through filtered
ANN rather than in-memory scans and survives crashes/restores without stale
resurrection. PostgreSQL deployments get atomic batches. Retrieval quality
improved slightly on LongMemEval-S (Recall@5 0.9522, complete evidence@5
0.9085) with a non-material LoCoMo recall adjustment and higher LoCoMo ingestion
throughput (250.7 rec/s). LongMemEval ingestion reached 97.9 rec/s in the final
clean run (vs 83.0 Phase 37; 102.2 on an intermediate commit with identical
ingestion code), narrowly missing the >=100 target under run variance.
LongMemEval/LoCoMo P95, LoCoMo recall/multi-hop, completeness targets and
span-vectors-enabled full certification remain unmet/pending and are reported
without shortcuts in `docs/PHASE38_SECURITY_SCALABLE_SPANS_AND_CERTIFICATION.md`.
Rollback is additive: disable `ENABLE_SPAN_VECTORS` and discard derived state/
Qdrant span collection; metadata schema (auth/mutation/lexical) is unchanged.
