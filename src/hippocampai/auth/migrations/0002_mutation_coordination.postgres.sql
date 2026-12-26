-- Durable mutation outbox, tombstones and entity versions (PostgreSQL).
CREATE TABLE IF NOT EXISTS memory_mutations (
    operation_id VARCHAR(64) PRIMARY KEY,
    idempotency_key VARCHAR(255),
    user_id VARCHAR(255) NOT NULL,
    memory_id VARCHAR(255) NOT NULL,
    operation VARCHAR(32) NOT NULL,
    request_hash VARCHAR(64) NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'pending',
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    result JSONB,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ,
    UNIQUE(user_id, idempotency_key)
);
CREATE INDEX IF NOT EXISTS idx_memory_mutations_status
    ON memory_mutations(status, updated_at);
CREATE INDEX IF NOT EXISTS idx_memory_mutations_memory
    ON memory_mutations(memory_id);
CREATE TABLE IF NOT EXISTS memory_tombstones (
    memory_id VARCHAR(255) PRIMARY KEY,
    user_id VARCHAR(255) NOT NULL,
    reason VARCHAR(64) NOT NULL,
    operation_id VARCHAR(64),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    deleted_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_memory_tombstones_user
    ON memory_tombstones(user_id);
CREATE TABLE IF NOT EXISTS memory_entity_versions (
    memory_id VARCHAR(255) PRIMARY KEY,
    user_id VARCHAR(255) NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    deleted BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_memory_entity_versions_user
    ON memory_entity_versions(user_id);
