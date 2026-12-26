-- Durable mutation outbox, tombstones and entity versions (SQLite).
CREATE TABLE IF NOT EXISTS memory_mutations (
    operation_id TEXT PRIMARY KEY,
    idempotency_key TEXT,
    user_id TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    operation TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    payload TEXT NOT NULL DEFAULT '{}',
    result TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT,
    UNIQUE(user_id, idempotency_key)
);
CREATE INDEX IF NOT EXISTS idx_memory_mutations_status
    ON memory_mutations(status, updated_at);
CREATE INDEX IF NOT EXISTS idx_memory_mutations_memory
    ON memory_mutations(memory_id);
CREATE TABLE IF NOT EXISTS memory_tombstones (
    memory_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    operation_id TEXT,
    metadata TEXT NOT NULL DEFAULT '{}',
    deleted_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_tombstones_user
    ON memory_tombstones(user_id);
CREATE TABLE IF NOT EXISTS memory_entity_versions (
    memory_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    deleted INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_entity_versions_user
    ON memory_entity_versions(user_id);
