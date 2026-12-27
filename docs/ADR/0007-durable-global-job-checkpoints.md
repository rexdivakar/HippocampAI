# ADR 0007: Durable per-user checkpoints for global lifecycle maintenance jobs

Status: Accepted (Phase 34)
Date: 2026-12-27

## Context

Global Celery maintenance tasks (deduplication, consolidation, TTL expiration,
importance decay) previously scanned/enumerated all users and accumulated stats
only in memory. A worker crash, hard abort, or per-user failure restarted the
job from the beginning, repeated already-completed work, and lost progress
accounting. Phase 27/28 provided coordinated per-memory mutations and a durable
SQLite background job queue, but global maintenance tasks did not persist
resumable per-user state.

## Decisions

1. **Persistent checkpoint namespace.** `src/hippocampai/jobs/checkpoints.py`
   adds `GlobalJobCheckpoint`, stored in the existing `lifecycle_state` table
   under namespace `job_checkpoints` keyed by job name. No SQL schema migration
   is required; SQLite and PostgreSQL lifecycle stores both work through
   `create_lifecycle_state_store(config)`. `get_service()` now constructs the
   configured lifecycle store and passes it to `MemoryManagementService`.
2. **Per-user commit points.** The four global maintenance tasks (`deduplicate_all_memories`,
   `consolidate_all_memories`, `cleanup_expired_memories`,
   `decay_memory_importance`) enumerate users through complete paginated
   collection scans, skip users already recorded in `completed_users`, process
   one user, then durably persist `completed_users` and accumulated stats.
   Errors for a user are recorded in stats; the user is not marked complete and
   remains pending for retry.
3. **Resume vs. fresh runs.** A checkpoint in `running` state is resumed by the
   next invocation (same or new process/store instance). A checkpoint is marked
   `completed` only when every enumerated user is complete; a later invocation
   starts a fresh run. If any user remains pending (failed/interrupted), the
   checkpoint remains `running` with `pending_users` and is retried on the next
   invocation. Historical errors in accumulated stats do not block completion
   once all users succeed.
4. **Hard-abort safety.** Progress is persisted after every user, so a
   `SystemExit`/SIGKILL-equivalent abort mid-job leaves prior users durable and
   the next invocation resumes only the remaining ones. Corrupt/unreadable
   checkpoint state falls back safely to a fresh run.
5. **Compatibility.** `cleanup_expired_memories` retains its legacy
   `{"deleted": count}` result shape and falls back to a zero-argument
   `expire_memories()` path when no users can be enumerated (legacy service
   stubs). Protected/quarantined/pinned records are skipped during decay using
   method/property-safe checks.

## Consequences

- Global maintenance jobs are resumable and idempotent after partial failures
  and worker aborts, with durable per-user progress and accumulated stats.
- `decay_memory_importance` now performs per-user batched update calls via the
  coordinated `MemoryManagementService.update_memory` path instead of bypassing
  mutation coordination.
- Tests: `tests/test_phase34_job_checkpoints.py` covers resume/skip/fresh-run
  semantics, TTL compatible result shape, protected-record expiry, decay
  updates, corrupt checkpoint state, and hard-abort resume.
- Remaining scale/fault certification: multi-process kill/restart tests under
  concurrent workers and larger user counts are tracked under Phase G.
