CREATE TABLE IF NOT EXISTS memory_tenant_versions (
    user_id TEXT PRIMARY KEY,
    version BIGINT NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS memory_change_log (
    seq BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL,
    memory_id TEXT NOT NULL,
    collection TEXT,
    operation TEXT,
    deleted BOOLEAN NOT NULL DEFAULT FALSE,
    version BIGINT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_memory_change_log_user_version
    ON memory_change_log(user_id, version);
CREATE INDEX IF NOT EXISTS idx_memory_change_log_memory
    ON memory_change_log(memory_id);
