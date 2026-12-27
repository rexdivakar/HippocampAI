CREATE TABLE IF NOT EXISTS memory_tenant_versions (
    user_id TEXT PRIMARY KEY,
    version INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_change_log (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    collection TEXT,
    operation TEXT,
    deleted INTEGER NOT NULL DEFAULT 0,
    version INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_change_log_user_version
    ON memory_change_log(user_id, version);
CREATE INDEX IF NOT EXISTS idx_memory_change_log_memory
    ON memory_change_log(memory_id);
