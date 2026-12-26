CREATE TABLE IF NOT EXISTS lifecycle_state (
    namespace VARCHAR(64) NOT NULL,
    key VARCHAR(255) NOT NULL,
    user_id VARCHAR(255),
    payload JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (namespace, key)
);
CREATE INDEX IF NOT EXISTS idx_lifecycle_state_user
    ON lifecycle_state(namespace, user_id);
