-- HippocampAI authentication, tenant and audit metadata schema (SQLite).
-- Mirrors the PostgreSQL schema in schema.sql and audit/schema.sql for standalone
-- deployments. Qdrant remains authoritative for memory records and vectors.

-- Users table
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    hashed_password TEXT NOT NULL,
    full_name TEXT,
    organization_id TEXT,
    tier TEXT DEFAULT 'free' CHECK (tier IN ('free', 'pro', 'enterprise', 'admin')),
    is_active INTEGER DEFAULT 1,
    is_admin INTEGER DEFAULT 0,
    email_verified INTEGER DEFAULT 0,
    created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    last_login_at TEXT,
    last_login_ip TEXT,
    country TEXT,
    region TEXT,
    city TEXT,
    timezone TEXT,
    signup_ip TEXT,
    user_agent TEXT,
    referrer TEXT,
    metadata TEXT DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);
CREATE INDEX IF NOT EXISTS idx_users_tier ON users(tier);
CREATE INDEX IF NOT EXISTS idx_users_is_admin ON users(is_admin);

-- API Keys table
CREATE TABLE IF NOT EXISTS api_keys (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    key_prefix TEXT NOT NULL,
    key_hash TEXT NOT NULL,
    name TEXT,
    scopes TEXT DEFAULT '["memories:read", "memories:write"]',
    rate_limit_tier TEXT DEFAULT 'free',
    last_used_at TEXT,
    expires_at TEXT,
    is_active INTEGER DEFAULT 1,
    created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_api_keys_user_id ON api_keys(user_id);
CREATE INDEX IF NOT EXISTS idx_api_keys_key_prefix ON api_keys(key_prefix);
CREATE INDEX IF NOT EXISTS idx_api_keys_is_active ON api_keys(is_active);

-- API Key Usage tracking
CREATE TABLE IF NOT EXISTS api_key_usage (
    id TEXT PRIMARY KEY,
    api_key_id TEXT NOT NULL REFERENCES api_keys(id) ON DELETE CASCADE,
    endpoint TEXT NOT NULL,
    method TEXT NOT NULL,
    status_code INTEGER,
    request_count INTEGER DEFAULT 1,
    tokens_used INTEGER DEFAULT 0,
    response_time_ms REAL,
    date TEXT NOT NULL DEFAULT (date('now')),
    created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_api_key_usage_key_id ON api_key_usage(api_key_id);
CREATE INDEX IF NOT EXISTS idx_api_key_usage_date ON api_key_usage(date);
CREATE INDEX IF NOT EXISTS idx_api_key_usage_endpoint ON api_key_usage(endpoint);

-- Organizations table
CREATE TABLE IF NOT EXISTS organizations (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    tier TEXT DEFAULT 'enterprise',
    max_users INTEGER DEFAULT 10,
    max_api_keys INTEGER DEFAULT 50,
    created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

-- Rate limit buckets
CREATE TABLE IF NOT EXISTS rate_limit_buckets (
    id TEXT PRIMARY KEY,
    api_key_id TEXT NOT NULL REFERENCES api_keys(id) ON DELETE CASCADE,
    time_window TEXT NOT NULL,
    tokens_remaining INTEGER NOT NULL,
    tokens_capacity INTEGER NOT NULL,
    last_refill_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE(api_key_id, time_window)
);

-- Sessions table
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    session_token TEXT UNIQUE NOT NULL,
    ip_address TEXT,
    user_agent TEXT,
    expires_at TEXT NOT NULL,
    created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_sessions_token ON sessions(session_token);
CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_expires_at ON sessions(expires_at);

-- Legacy compact audit log table
CREATE TABLE IF NOT EXISTS audit_log (
    id TEXT PRIMARY KEY,
    user_id TEXT REFERENCES users(id) ON DELETE SET NULL,
    action TEXT NOT NULL,
    resource_type TEXT,
    resource_id TEXT,
    details TEXT,
    ip_address TEXT,
    created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_audit_log_user_id ON audit_log(user_id);
CREATE INDEX IF NOT EXISTS idx_audit_log_action ON audit_log(action);
CREATE INDEX IF NOT EXISTS idx_audit_log_created_at ON audit_log(created_at);

-- Structured audit events (used by hippocampai.audit.AuditLogger)
CREATE TABLE IF NOT EXISTS audit_logs (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    user_id TEXT REFERENCES users(id) ON DELETE SET NULL,
    user_email TEXT,
    api_key_id TEXT REFERENCES api_keys(id) ON DELETE SET NULL,
    tenant_id TEXT,
    action TEXT NOT NULL,
    severity TEXT NOT NULL DEFAULT 'info',
    resource_type TEXT,
    resource_id TEXT,
    ip_address TEXT,
    user_agent TEXT,
    endpoint TEXT,
    method TEXT,
    description TEXT NOT NULL,
    old_value TEXT,
    new_value TEXT,
    metadata TEXT DEFAULT '{}',
    success INTEGER NOT NULL DEFAULT 1,
    error_message TEXT
);

CREATE INDEX IF NOT EXISTS idx_audit_logs_timestamp ON audit_logs(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_audit_logs_user_id ON audit_logs(user_id);
CREATE INDEX IF NOT EXISTS idx_audit_logs_tenant_id ON audit_logs(tenant_id);
CREATE INDEX IF NOT EXISTS idx_audit_logs_action ON audit_logs(action);
CREATE INDEX IF NOT EXISTS idx_audit_logs_severity ON audit_logs(severity);
CREATE INDEX IF NOT EXISTS idx_audit_logs_resource ON audit_logs(resource_type, resource_id);
CREATE INDEX IF NOT EXISTS idx_audit_logs_success ON audit_logs(success);

CREATE TABLE IF NOT EXISTS audit_retention_policies (
    id TEXT PRIMARY KEY,
    tenant_id TEXT UNIQUE,
    debug_retention TEXT NOT NULL DEFAULT '30_days',
    info_retention TEXT NOT NULL DEFAULT '90_days',
    warning_retention TEXT NOT NULL DEFAULT '1_year',
    error_retention TEXT NOT NULL DEFAULT '3_years',
    critical_retention TEXT NOT NULL DEFAULT '7_years',
    auth_events_retention TEXT NOT NULL DEFAULT '3_years',
    admin_events_retention TEXT NOT NULL DEFAULT '7_years',
    data_export_retention TEXT NOT NULL DEFAULT '7_years',
    enabled INTEGER NOT NULL DEFAULT 1,
    archive_before_delete INTEGER NOT NULL DEFAULT 1,
    archive_location TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

-- Statistics views mirroring the PostgreSQL schema.
CREATE VIEW IF NOT EXISTS user_statistics AS
SELECT
    u.id,
    u.email,
    u.tier,
    u.is_active,
    COUNT(DISTINCT ak.id) AS api_key_count,
    COUNT(DISTINCT aku.id) AS total_requests,
    SUM(aku.tokens_used) AS total_tokens_used,
    MAX(ak.last_used_at) AS last_api_usage,
    u.created_at
FROM users u
LEFT JOIN api_keys ak ON u.id = ak.user_id
LEFT JOIN api_key_usage aku ON ak.id = aku.api_key_id
GROUP BY u.id, u.email, u.tier, u.is_active, u.created_at;

CREATE VIEW IF NOT EXISTS api_key_statistics AS
SELECT
    ak.id,
    ak.user_id,
    ak.name,
    ak.key_prefix,
    ak.rate_limit_tier,
    ak.is_active,
    COUNT(aku.id) AS total_requests,
    SUM(aku.tokens_used) AS total_tokens_used,
    AVG(aku.response_time_ms) AS avg_response_time,
    MAX(aku.created_at) AS last_request_at,
    ak.created_at
FROM api_keys ak
LEFT JOIN api_key_usage aku ON ak.id = aku.api_key_id
GROUP BY ak.id, ak.user_id, ak.name, ak.key_prefix, ak.rate_limit_tier, ak.is_active, ak.created_at;
