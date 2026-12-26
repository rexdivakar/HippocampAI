CREATE TABLE IF NOT EXISTS lifecycle_state (
    namespace TEXT NOT NULL,
    key TEXT NOT NULL,
    user_id TEXT,
    payload TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (namespace, key)
);
CREATE INDEX IF NOT EXISTS idx_lifecycle_state_user
    ON lifecycle_state(namespace, user_id);
