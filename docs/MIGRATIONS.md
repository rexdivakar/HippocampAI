# Metadata migrations, PostgreSQL backup, and standalone migration

`hippocampai-metadata` is the supported migration runner for auth/audit/outbox/
lifecycle metadata on both SQLite and PostgreSQL. Legacy `alembic.ini`/`alembic/`
are deprecated compatibility history only.

## Apply and verify migrations

```bash
hippocampai-metadata --json profile
hippocampai-metadata --json status
hippocampai-metadata --json migrate --dry-run
hippocampai-metadata --json migrate
```

Current shipped revisions:

- `0001` baseline users/API keys/sessions/audit/organization schema
- `0002` durable memory mutation outbox, tombstones, and entity versions
- `0003` persistent lifecycle state (feedback, TMS, retention policies)
- `0004` durable mutation leases and fencing tokens
- `0005` per-tenant monotonic write versions and incremental lexical change log
  (`memory_tenant_versions`, `memory_change_log`; SQLite and PostgreSQL parity)

`DEPLOYMENT_PROFILE=distributed` requires `DB_TYPE=postgres`; the Compose API
entrypoint runs `python -m hippocampai.deployment migrate` before serving.

## Adding an incremental migration

1. Add dialect-specific up/down SQL under `src/hippocampai/auth/migrations/`.
2. Register the new `Migration("0005", ...)` entry in
   `src/hippocampai/deployment/metadata.py` with SQLite and PostgreSQL paths and
   rollback SQL.
3. Add a test in `tests/test_deployment_metadata.py` for SQLite and a live
   PostgreSQL assertion in `tests/test_postgres_integration.py` (CI supplies a
   disposable `postgres:17-alpine` service).
4. Run `migrate --dry-run`, `migrate`, idempotent re-apply, and a rollback/re-apply
   drill against disposable data.

## Migration 0005 — lexical change tracking (rollback and recovery)

Migration `0005` adds two metadata tables only:

- `memory_tenant_versions` — one monotonic durable write version per tenant.
- `memory_change_log` — bounded per-memory change events (memory id, collection,
  operation, deleted flag, tenant version) used to catch the persistent FTS5
  lexical store up incrementally. Qdrant remains the authoritative memory store.

Apply/verify on a copy first:

```bash
hippocampai-metadata --json status
hippocampai-metadata --json migrate --dry-run
hippocampai-metadata --json migrate
```

The migration is additive and safe to apply while old code is running; old
releases ignore the new tables. Take a metadata backup before upgrading and
before any destructive rollback drill (`hippocampai-metadata --json backup --output ...`).

### Rollback 0005 → 0004

1. Stop recall/ingest writers (or drain them) so no process depends on the
   lexical change log during the rollback window.
2. Back up metadata using the commands above.
3. Run the runner's destructive rollback with explicit opt-in confirmation for
   `0005`; the down scripts are
   `0005_lexical_change_tracking_down.sqlite.sql` and
   `0005_lexical_change_tracking_down.postgres.sql` and drop only
   `memory_change_log` and `memory_tenant_versions`.
4. The separate persistent lexical index file (`LEXICAL_DB_PATH`, default
   derived beside the metadata SQLite file) is a rebuildable cache, not
   authoritative memory data. Previous releases do not read it; operators may
   leave it in place, delete it, or set `BM25_BACKEND=rank-bm25`/legacy cache.
   Do **not** delete or flush Qdrant collections or memory metadata during
   rollback.
5. Re-apply `0005` when rolling forward again. Existing memories remain intact;
   the lexical store bootstraps once from Qdrant (one bounded scroll per
   collection) and then catches up via the durable change log.

### Lexical index recovery (no metadata rollback required)

If the lexical SQLite file is lost, corrupted, or deliberately removed, recall
automatically bootstraps a fresh file-backed FTS5 index from Qdrant on the next
query and records the tenant's current durable write version. Steady-state
queries then read changed document IDs from `memory_change_log` only; they never
scan the full Qdrant corpus. In-place corruption should be treated as a cache
eviction: stop using the file, move it aside for diagnosis, and allow one
bootstrap. Admin/benchmark helpers can clear one tenant or a disposable lexical
database without touching Qdrant or tenant metadata.

### Migration verification evidence

Local validation in this branch: migration head `0005` verified by
`tests/test_deployment_metadata.py` and `tests/test_postgres_integration.py`
against SQLite and the local PostgreSQL instance, including idempotent re-apply,
status/head validation and rollback/re-apply drills. CI's PostgreSQL service
must confirm the same on the PR before merge.

## PostgreSQL metadata backup and restore

```bash
export DB_TYPE=postgres POSTGRES_HOST=... POSTGRES_PORT=5432 \
  POSTGRES_DB=hippocampai POSTGRES_USER=hippocampai POSTGRES_PASSWORD=...

hippocampai-metadata --json backup --output /backups/pg-metadata
hippocampai-metadata --json restore /backups/pg-metadata --force
hippocampai-metadata --json cleanup-backups /backups --max-backups 7 --older-than-days 30
```

PostgreSQL backups use `pg_dump --format=custom`, store a SHA-256 manifest, and
validate checksums. Restore requires `--force`, writes a pre-restore safety
backup, resets the `public` schema, and restores with `pg_restore`. Requires
`pg_dump`/`pg_restore` on PATH (or `PG_DUMP_BIN`/`PG_RESTORE_BIN` overrides) and
PostgreSQL credentials in the environment.

## Move metadata from PostgreSQL to standalone SQLite

```bash
export DB_TYPE=postgres POSTGRES_HOST=... POSTGRES_PASSWORD=...
hippocampai-metadata --json migrate-to-sqlite \
  --sqlite-path /var/lib/hippocampai/hippocampai_auth.db --dry-run
hippocampai-metadata --json migrate-to-sqlite \
  --sqlite-path /var/lib/hippocampai/hippocampai_auth.db
```

The migrator copies supported metadata tables into a temporary SQLite database,
runs schema head + integrity checks, and atomically replaces the destination.
Existing destinations require `--overwrite` and leave a
`.pre-migration-<timestamp>` safety copy. Redis cache state is disposable and is
not migrated; Qdrant memory vectors remain in Qdrant and should be coordinated
through Qdrant snapshots/backup tooling.

## Retention

Background maintenance includes `maintenance:prune_consistency` (durable task
`prune_consistency`) for terminal mutation outbox rows and optional expired
tombstones. Configuration:

- `MUTATION_RETENTION_DAYS` (default 30; 0 disables pruning)
- `TOMBSTONE_RETENTION_DAYS` (default 0 = retain tombstones indefinitely)
- `MUTATION_PRUNE_INTERVAL_SECONDS` (default 86400)

## Benchmark certification changes (no schema migration)

The Phase 26 benchmark harness/retrieval fixes (`464facd`, `aeeea1c`,
`52e5c2b`) and Phase 28 correctness hardening (write-lock indexes, lexical
checkpoint safety, lifecycle canonicalization) do not add or modify metadata
schema migrations. No `migrate`/rollback step is required for existing
SQLite/PostgreSQL deployments and migration `0005` remains the current head.
Phase 28 write-lock indexes are additive runtime Qdrant payload indexes created
idempotently on existing lock collections (`holder` keyword, `beat` integer);
they require no data rewrite and no vector/Qdrant collection recreation. The
lexical SQLite change is behavior-only and safely retries without advancing the
checkpoint on transient failures.

Benchmark runs are isolated and disposable:

- Use temporary `SQLITE_PATH`, `JOBS_SQLITE_PATH`, `LEXICAL_DB_PATH` and
  prefixed `COLLECTION_FACTS`/`COLLECTION_PREFS`/`COLLECTION_SESSIONS` on a
  disposable Qdrant instance; never point at production data.
- Published artifacts under `docs/benchmarks/phase26-certification/` are
  immutable report JSON/Markdown/CSV files, not database migrations.
- Rollback for benchmark/routing changes is limited to reverting the relevant
  application commits; deleting disposable benchmark collections or temporary
  state does not affect production memory data. Existing application data and
  migration `0005` lexical state require no rollback.

### Phase 31 lexical index and retrieval behavior (runtime self-healing)

- **Dual FTS5 postings:** existing persistent lexical SQLite databases gain a
  `lexical_fts_stem` (`porter unicode61`) virtual table on first open, populated
  from `lexical_docs` without changing `lexical_sync_state` or requiring an
  external migration file. Exact `lexical_fts` (`unicode61`) remains in place;
  searches rank-fuse both postings. Rollback can drop `lexical_fts_stem` (it is
  rebuilt automatically on next open).
- **Configuration defaults:** `EMBED_BATCH_SIZE=128`, `EMBED_MAX_SEQ_LENGTH=128`
  (pre-truncated before tokenization), `GRAPH_EXTRACTION_MAX_CHARS=1000`,
  `RETRIEVAL_SEARCH_WORKERS=1`, `RETRIEVAL_EXCERPT_MAX_CHARS=1800`,
  reranker-primary weight defaults, and `RERANK_GATING=false` by default. All
  remain environment-configurable; set old values explicitly if a deployment
  needs the prior behavior. No SQL schema migration is required.
- **Recall excerpts:** memories longer than 1,800 chars return a query-relevant
  excerpt in `recall` results by default, with full payload retained in storage
  and provenance in `breakdown["excerpted"]`/`original_text_chars`. Set
  `RETRIEVAL_EXCERPT_MAX_CHARS=0` to return full raw texts.

### Phase 33 canonical hierarchy payload field (additive, runtime backfill)

- New optional payload field `hierarchy` (default `None` for old payloads) stores
  exact character-offset span metadata, session link and content-indexing
  policy. No SQL schema migration is required.
- New writes/updates populate it automatically; old memories remain readable
  with fallback excerpts until backfilled via
  `client.backfill_hierarchy(user_id=None, dry_run=False)`. Rollback ignores the
  additive field; no data rewrite is required.
- Semantic categorization now scans full text (no 2,000-char prefix bound);
  `GRAPH_EXTRACTION_MAX_CHARS` and `EMBED_MAX_SEQ_LENGTH` remain configurable
  and are recorded in `hierarchy["content_indexing"]`.

### Phase 34 durable global job checkpoints

- Uses existing `lifecycle_state` storage under new namespace `job_checkpoints`
  (keys are global job names). No SQL schema migration is required on SQLite or
  PostgreSQL.
- First run creates checkpoints automatically; rollback simply ignores the
  namespace. Corrupt checkpoint rows fall back to a fresh job run.

### Phase 35 lexical schema v2 and retrieval defaults

- `lexical_docs` gains `tenant_token`; `lexical_fts`/`lexical_fts_stem` rebuild
  with `(text, tenant_token)` on first open (`PRAGMA user_version = 2`). This
  is automatic and non-destructive; existing snapshots remain searchable.
- Legacy snapshot payload JSON containing duplicated `text`/`hierarchy` is
  stripped lazily on read and rewritten by `compact()` /
  `migrate_snapshot_payloads()`. No Qdrant payload mutation is required.
- Externally deleting/recreating a Qdrant collection invalidates derived lexical
  rows for that collection on the next write in the observing process; mutation
  API deletes continue to remove lexical rows transactionally as before.
- Config default changes: `TOP_K_QDRANT=80` (rollback `200`),
  `RERANK_MAX_PAIR_TOKENS=64` (rollback `128`), new
  `RERANK_BALANCED_MAX_CANDIDATES=20` (rollback old balanced depth with `60`),
  new `RERANK_MAX_QUERY_CHARS=160` (`0` disables query truncation), and
  `ENABLE_TELEMETRY` is now read by `Config`.

### Phase 36 batched ingestion mutations

- Uses existing `memory_mutations`, `memory_entity_versions`, `memory_change_log`
  and `memory_tenant_versions` tables; no schema migration required.
- Batch APIs are additive; PostgreSQL mutation stores keep per-item fallback
  semantics. Existing pending mutation rows remain compatible.


### Phase 38 Qdrant span index, durable outbox, PG batch and calibration (no auth schema migration)

- `ENABLE_SPAN_VECTORS=true` uses a dedicated Qdrant child-span collection
  (default `<COLLECTION_FACTS>__span_vectors`, override `SPAN_VECTOR_COLLECTION`)
  plus a derived SQLite state/outbox database (`SPAN_VECTOR_STATE_DB_PATH`,
  fallback `SPAN_VECTOR_DB_PATH`/`<LEXICAL_DB_PATH>.spans.db`). The SQLite state
  file creates `span_sync_state`, `span_index_outbox` and
  `span_deletion_verifications` automatically on first open; it is derived and
  rebuildable from parent Qdrant memories/change log. No auth/mutation/lexical
  metadata migration (`0005` remains head) is required.
- **Rollback**: set `ENABLE_SPAN_VECTORS=false` (or `SPAN_VECTOR_BACKEND=sqlite`
  only for small test/reference use) and optionally delete the derived Qdrant
  span collection and span-state SQLite file. Parent memories, lexical state and
  hierarchy metadata remain intact; re-enabling rebuilds scopes via reconciliation.
- **Collection recreation / model changes**: deleting/recreating the span
  collection or changing embedding model/dimension/collection invalidates scope
  checkpoints and purges stale span vectors; an existing Qdrant collection with
  incompatible dimension fails loudly instead of mixing vectors.
- **Backup/restore**: `hippocampai-metadata backup` optionally includes existing
  derived `lexical`/`span_state` SQLite files in the checksum manifest, and
  `restore` (also with `extra_sqlite` supplied programmatically) invalidates all
  derived checkpoints/outbox/verification records afterwards so restored auth/
  metadata cannot resurrect stale child spans. Immutable/external backups remain
  operator-managed.
- **PostgreSQL batch mutations** use existing `memory_mutations`,
  `memory_entity_versions`, `memory_tenant_versions`, `memory_change_log`
  tables in one transaction with advisory locks; no schema migration required.
  PostgreSQL backup/restore via `pg_dump`/`pg_restore` remains as documented.
- **Reranker gating config**: `RERANK_GATING` remains false by default; when
  enabled, unset `RERANK_PRE_CONFIDENCE_THRESHOLD` consumes the packaged
  actual-data SciFact calibration artifact threshold instead of a hard 0.995
  override. Rollback is `RERANK_GATING=false`.
- **Observability/readiness**: `MemoryClient.span_index_status()` and
  `reconcile_span_index()` expose explicit readiness/outbox reconciliation; no
  schema change for existing deployments. Tests: `tests/test_phase38_security_correctness.py`,
  `tests/test_phase40_retrieval_intelligence.py`, optional live
  `tests/test_phase38_postgres_batch.py`.

### Phase 37 lexical schema v3, span-vector index and correctness hardening

- `lexical_docs` gains a nullable `session_id` column and
  `idx_lexical_docs_session` index; existing rows are populated once from the
  persisted compact snapshot payload on first open (`PRAGMA user_version = 3`).
  This is automatic, non-destructive, and does not change the lexical
  checkpoint state. Rollback can leave/ignore the additive column and index.
- `SpanVectorIndex` is an opt-in derived SQLite file
  (`ENABLE_SPAN_VECTORS=true`; defaults to `<LEXICAL_DB_PATH>.spans.db` or
  `SPAN_VECTOR_DB_PATH`). It stores only span offsets, exact-slice SHA-256,
  span embeddings and provenance—never duplicated raw evidence. Disabling the
  flag or deleting that derived file loses only the child-span index; parent
  Qdrant memories, lexical state and hierarchy metadata remain authoritative
  and can be re-indexed by re-enabling and recalling the tenant.
- Multi-span hierarchy excerpts add optional provenance fields (`char_ranges`,
  `multi_span_joined`, `char_start`/`char_end` when contiguous) and span-vector
  evidence in `breakdown`; additive JSON only.
- Lexical FTS5 search now fuses exact-token and Porter-stemmed BM25 strengths by
  per-document maximum rather than summing correlated reciprocal ranks. No
  index rebuild or schema change is required; rollback is behavior-only.
- Prompt-injection prefilter adds an ASCII lowercased fast scan with the same
  regex/IGNORECASE/Unicode-whitespace semantics; behavior-only, no migration.
- Batch mutation completions remain idempotent for already-completed records,
  validate the entire batch atomically, and compensate partial reservations in
  non-batch/PostgreSQL fallback; existing tables/rows require no migration.

### Phase 46 span-index schema v2, streaming generations and PG coordination

- The derived Qdrant child-span payload is now schema version 2 and includes an
  `index_generation` integer payload field/index alongside existing
  tenant/collection/memory/span/model/dimension metadata. Existing child-span
  points from Phase 38 (schema version 1, no generation) are filtered out and
  not mixed into generation-aware results; rebuild/re-sync affected scopes via
  the normal span-index reconciliation path or delete the derived span
  collection and let the background/sync worker rebuild it. No parent-memory,
  lexical schema or auth metadata migration (`0005` remains head) is required.
- The derived span-state SQLite file adds additive columns
  (`index_schema_version`, `published_generation`, `generation_counter`,
  `last_error`, `last_sync_at`) and a `span_rebuild_jobs` table automatically on
  first open via `ALTER TABLE`/`CREATE TABLE IF NOT EXISTS`; existing scope
  checkpoints/outbox/deletion records remain valid after automatic migration.
- **Rollback**: set `ENABLE_SPAN_VECTORS=false`, or delete the derived Qdrant
  span collection and span-state SQLite file; parent memories/lexical/hierarchy
  state are untouched. Schema version/generation metadata is derived-only.
- **PostgreSQL multi-instance coordination**: when
  `SPAN_INDEX_COORDINATION_BACKEND=auto` (with `DB_TYPE=postgres`) or explicit
  `postgres`, `PostgresSpanCoordination` lazily creates the additive
  `span_index_coordination` table (scope signatures, shared lease/fencing
  tokens, checkpoints, generation counters/published pointer). This is separate
  from the auth/metadata migration chain (`0005` remains head) and is created on
  first span-index construction. Rollback: set
  `SPAN_INDEX_COORDINATION_BACKEND=sqlite` (standalone behavior) and optionally
  `DROP TABLE span_index_coordination` when no PostgreSQL span-index workers
  remain. PostgreSQL backup/restore should include this table (`pg_dump`).
- **Operational tuning**: background sync/rebuild parameters
  (`SPAN_INDEX_SYNC_*`, `SPAN_INDEX_REBUILD_PAGE_SIZE`,
  `SPAN_INDEX_EMBED_BATCH_*`) are additive config fields with safe defaults; no
  data migration is required to roll them back to defaults.
- Phase 48 query-planning/collection-weight fields (`RETRIEVAL_FACTS_WEIGHT`,
  `RETRIEVAL_PREFS_WEIGHT`) default to equal weighting `1.0`; query facet plans
  are metadata-only and disabled for retrieval expansion by default. Rollback
  is config-only.
