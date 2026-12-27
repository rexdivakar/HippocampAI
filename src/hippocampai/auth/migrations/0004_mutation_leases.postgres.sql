-- Phase 26: generation reservation, operation leases/fencing, committed snapshots, batch progress (PostgreSQL).
ALTER TABLE memory_mutations ADD COLUMN IF NOT EXISTS expected_version INTEGER;
ALTER TABLE memory_mutations ADD COLUMN IF NOT EXISTS reserved_version INTEGER;
ALTER TABLE memory_mutations ADD COLUMN IF NOT EXISTS lease_owner VARCHAR(255);
ALTER TABLE memory_mutations ADD COLUMN IF NOT EXISTS lease_expires_at TIMESTAMPTZ;
ALTER TABLE memory_mutations ADD COLUMN IF NOT EXISTS fencing_token INTEGER NOT NULL DEFAULT 0;
ALTER TABLE memory_mutations ADD COLUMN IF NOT EXISTS batch_id VARCHAR(64);
ALTER TABLE memory_entity_versions ADD COLUMN IF NOT EXISTS committed_result JSONB;
CREATE INDEX IF NOT EXISTS idx_memory_mutations_memory_status
    ON memory_mutations(memory_id, status);
CREATE TABLE IF NOT EXISTS memory_batches (
    batch_id VARCHAR(64) PRIMARY KEY,
    user_id VARCHAR(255) NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'in_progress',
    total INTEGER NOT NULL DEFAULT 0,
    completed INTEGER NOT NULL DEFAULT 0,
    failed INTEGER NOT NULL DEFAULT 0,
    skipped INTEGER NOT NULL DEFAULT 0,
    results JSONB NOT NULL DEFAULT '[]'::jsonb,
    errors JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_memory_batches_user
    ON memory_batches(user_id);
