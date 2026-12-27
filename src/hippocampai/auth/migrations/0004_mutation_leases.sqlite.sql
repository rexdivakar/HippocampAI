-- Phase 26: generation reservation, operation leases/fencing, committed snapshots, batch progress (SQLite).
ALTER TABLE memory_mutations ADD COLUMN expected_version INTEGER;
ALTER TABLE memory_mutations ADD COLUMN reserved_version INTEGER;
ALTER TABLE memory_mutations ADD COLUMN lease_owner TEXT;
ALTER TABLE memory_mutations ADD COLUMN lease_expires_at TEXT;
ALTER TABLE memory_mutations ADD COLUMN fencing_token INTEGER NOT NULL DEFAULT 0;
ALTER TABLE memory_mutations ADD COLUMN batch_id TEXT;
ALTER TABLE memory_entity_versions ADD COLUMN committed_result TEXT;
CREATE INDEX IF NOT EXISTS idx_memory_mutations_memory_status
    ON memory_mutations(memory_id, status);
CREATE TABLE IF NOT EXISTS memory_batches (
    batch_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'in_progress',
    total INTEGER NOT NULL DEFAULT 0,
    completed INTEGER NOT NULL DEFAULT 0,
    failed INTEGER NOT NULL DEFAULT 0,
    skipped INTEGER NOT NULL DEFAULT 0,
    results TEXT NOT NULL DEFAULT '[]',
    errors TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_memory_batches_user
    ON memory_batches(user_id);
