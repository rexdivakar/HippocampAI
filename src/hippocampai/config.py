"""Configuration with env var overrides."""

from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False, extra="ignore")

    # Qdrant
    qdrant_url: str = Field(default="http://localhost:6333", validation_alias="QDRANT_URL")
    # Optional: required for Qdrant Cloud, must stay unset for unauthenticated local Qdrant.
    qdrant_api_key: Optional[str] = Field(default=None, validation_alias="QDRANT_API_KEY")
    collection_facts: str = Field(default="hippocampai_facts", validation_alias="COLLECTION_FACTS")
    collection_prefs: str = Field(default="hippocampai_prefs", validation_alias="COLLECTION_PREFS")
    collection_sessions: str = Field(
        default="hippocampai_sessions", validation_alias="COLLECTION_SESSIONS"
    )

    # Redis / local cache
    redis_url: str = Field(default="redis://localhost:6379", validation_alias="REDIS_URL")
    redis_db: int = Field(default=0, validation_alias="REDIS_DB")
    cache_backend: Literal["auto", "redis", "local"] = Field(
        default="auto", validation_alias="CACHE_BACKEND"
    )
    redis_cache_ttl: int = Field(default=300, validation_alias="REDIS_CACHE_TTL")  # 5 minutes
    redis_max_connections: int = Field(default=100, validation_alias="REDIS_MAX_CONNECTIONS")
    redis_min_idle: int = Field(default=10, validation_alias="REDIS_MIN_IDLE")
    local_cache_max_entries: int = Field(
        default=10000, gt=0, validation_alias="LOCAL_CACHE_MAX_ENTRIES"
    )
    local_cache_max_bytes: int = Field(
        default=33554432, gt=0, validation_alias="LOCAL_CACHE_MAX_BYTES"
    )

    # Deployment profile: auto, embedded (library-only), standalone, or distributed.
    deployment_profile: Literal["auto", "embedded", "standalone", "distributed"] = Field(
        default="auto", validation_alias="DEPLOYMENT_PROFILE"
    )

    # Auth/admin metadata database: SQLite standalone default, PostgreSQL optional.
    db_type: Literal["sqlite", "postgres"] = Field(default="sqlite", validation_alias="DB_TYPE")
    sqlite_path: str = Field(default="data/hippocampai_auth.db", validation_alias="SQLITE_PATH")
    # Durable mutation coordination (SQLite/PostgreSQL outbox/tombstones/versions).
    enable_mutation_coordination: bool = Field(
        default=True, validation_alias="ENABLE_MUTATION_COORDINATION"
    )
    mutation_retention_days: int = Field(
        default=30, ge=0, validation_alias="MUTATION_RETENTION_DAYS"
    )
    tombstone_retention_days: int = Field(
        default=0, ge=0, validation_alias="TOMBSTONE_RETENTION_DAYS"
    )
    mutation_prune_interval_seconds: int = Field(
        default=86400, ge=1, validation_alias="MUTATION_PRUNE_INTERVAL_SECONDS"
    )

    # Durable background jobs: SQLite default, in-memory legacy mode optional.
    jobs_backend: Literal["sqlite", "memory", "postgres"] = Field(
        default="sqlite", validation_alias="JOBS_BACKEND"
    )
    jobs_sqlite_path: str = Field(
        default="data/hippocampai_jobs.db", validation_alias="JOBS_SQLITE_PATH"
    )
    jobs_poll_seconds: float = Field(default=1.0, gt=0, validation_alias="JOBS_POLL_SECONDS")
    jobs_worker_id: Optional[str] = Field(default=None, validation_alias="JOBS_WORKER_ID")
    jobs_lease_seconds: float = Field(default=300.0, gt=0, validation_alias="JOBS_LEASE_SECONDS")
    jobs_heartbeat_seconds: Optional[float] = Field(
        default=None, gt=0, validation_alias="JOBS_HEARTBEAT_SECONDS"
    )
    jobs_max_concurrency: int = Field(
        default=1, gt=0, le=100, validation_alias="JOBS_MAX_CONCURRENCY"
    )
    jobs_lease_recovery_seconds: float = Field(
        default=30.0, gt=0, validation_alias="JOBS_LEASE_RECOVERY_SECONDS"
    )
    jobs_max_pending: int = Field(
        default=10_000, ge=1, le=1_000_000, validation_alias="JOBS_MAX_PENDING"
    )
    reconciliation_interval_seconds: int = Field(
        default=300, gt=0, validation_alias="RECONCILIATION_INTERVAL_SECONDS"
    )
    retention_policy_interval_seconds: int = Field(
        default=3600, gt=0, validation_alias="RETENTION_POLICY_INTERVAL_SECONDS"
    )
    jobs_retention_days: int = Field(default=30, ge=1, validation_alias="JOBS_RETENTION_DAYS")
    jobs_prune_interval_seconds: int = Field(
        default=86400, gt=0, validation_alias="JOBS_PRUNE_INTERVAL_SECONDS"
    )

    # Security: request body limits and login/session-validation throttling.
    max_request_body_bytes: int = Field(
        default=10 * 1024 * 1024, gt=0, validation_alias="MAX_REQUEST_BODY_BYTES"
    )
    max_memory_text_chars: int = Field(
        default=1_000_000, ge=256, le=10_000_000, validation_alias="MAX_MEMORY_TEXT_CHARS"
    )
    api_max_batch_items: int = Field(
        default=1000, ge=1, le=10000, validation_alias="API_MAX_BATCH_ITEMS"
    )
    api_max_search_k: int = Field(
        default=100, ge=1, le=1000, validation_alias="API_MAX_SEARCH_K"
    )
    auth_login_max_attempts: int = Field(
        default=5, gt=0, validation_alias="AUTH_LOGIN_MAX_ATTEMPTS"
    )
    auth_login_window_seconds: int = Field(
        default=300, gt=0, validation_alias="AUTH_LOGIN_WINDOW_SECONDS"
    )

    # PostgreSQL (used when DB_TYPE=postgres)
    postgres_host: str = Field(default="localhost", validation_alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, validation_alias="POSTGRES_PORT")
    postgres_db: str = Field(default="hippocampai", validation_alias="POSTGRES_DB")
    postgres_user: str = Field(default="hippocampai", validation_alias="POSTGRES_USER")
    postgres_password: str = Field(default="", validation_alias="POSTGRES_PASSWORD")

    # HNSW tuning
    hnsw_m: int = Field(default=48, validation_alias="HNSW_M")
    ef_construction: int = Field(default=256, validation_alias="EF_CONSTRUCTION")
    ef_search: int = Field(default=128, validation_alias="EF_SEARCH")

    # Embeddings
    embed_model: str = Field(default="BAAI/bge-small-en-v1.5", validation_alias="EMBED_MODEL")
    embed_device: str = Field(default="auto", validation_alias="EMBED_DEVICE")
    embed_quantized: bool = Field(default=False, validation_alias="EMBED_QUANTIZED")
    embed_batch_size: int = Field(default=128, validation_alias="EMBED_BATCH_SIZE")
    embed_dimension: int = Field(default=384, validation_alias="EMBED_DIMENSION")
    embed_max_seq_length: int = Field(
        default=128, ge=16, validation_alias="EMBED_MAX_SEQ_LENGTH"
    )

    # Reranker
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2", validation_alias="RERANKER_MODEL"
    )
    rerank_cache_ttl: int = Field(default=86400, validation_alias="RERANK_CACHE_TTL")  # 24h

    # CORS set CORS_ORIGINS as a JSON array in .env for production, e.g.:
    # CORS_ORIGINS='["https://app.yourdomain.com","https://admin.yourdomain.com"]'
    # The wildcard "*" must NOT be used in production (credentials + wildcard is invalid).
    cors_origins: list[str] = Field(
        default=["http://localhost:3000", "http://localhost:81", "http://localhost:5173"],
        validation_alias="CORS_ORIGINS",
    )

    # Lexical retrieval / adaptive retrieval / reranker execution controls
    bm25_backend: str = Field(default="auto", validation_alias="BM25_BACKEND")
    lexical_db_path: Optional[str] = Field(default=None, validation_alias="LEXICAL_DB_PATH")
    control_db_path: Optional[str] = Field(
        default=None,
        validation_alias="CONTROL_DB_PATH",
        description=(
            "Independent durable deletion-ledger/write-barrier SQLite control DB "
            "(defaults beside SQLITE_PATH as <name>.control.db; PostgreSQL uses "
            "the separate hippocampai_control schema)."
        ),
    )
    lexical_cache_kib: int = Field(
        default=32768, ge=64, le=262144, validation_alias="LEXICAL_CACHE_KIB"
    )
    enable_span_vectors: bool = Field(default=False, validation_alias="ENABLE_SPAN_VECTORS")
    span_vector_backend: Literal["qdrant", "sqlite"] = Field(
        default="qdrant", validation_alias="SPAN_VECTOR_BACKEND"
    )
    span_vector_db_path: Optional[str] = Field(
        default=None, validation_alias="SPAN_VECTOR_DB_PATH"
    )
    span_vector_state_db_path: Optional[str] = Field(
        default=None, validation_alias="SPAN_VECTOR_STATE_DB_PATH"
    )
    span_vector_collection: Optional[str] = Field(
        default=None, validation_alias="SPAN_VECTOR_COLLECTION"
    )
    span_vector_model_id: Optional[str] = Field(
        default=None, validation_alias="SPAN_VECTOR_MODEL_ID"
    )
    span_vector_min_span_chars: int = Field(
        default=1, ge=1, validation_alias="SPAN_VECTOR_MIN_SPAN_CHARS"
    )
    span_index_coordination_backend: Literal["auto", "sqlite", "postgres"] = Field(
        default="auto", validation_alias="SPAN_INDEX_COORDINATION_BACKEND"
    )
    span_index_sync_mode: Literal["background", "sync", "off"] = Field(
        default="background", validation_alias="SPAN_INDEX_SYNC_MODE"
    )
    span_index_sync_queue_size: int = Field(
        default=64, ge=1, le=1024, validation_alias="SPAN_INDEX_SYNC_QUEUE_SIZE"
    )
    span_index_sync_max_batches: int = Field(
        default=2, ge=1, le=64, validation_alias="SPAN_INDEX_SYNC_MAX_BATCHES"
    )
    span_index_sync_step_budget_ms: int = Field(
        default=500, ge=10, le=60000, validation_alias="SPAN_INDEX_SYNC_STEP_BUDGET_MS"
    )
    span_index_sync_wait_timeout_ms: int = Field(
        default=0, ge=0, le=60000, validation_alias="SPAN_INDEX_SYNC_WAIT_TIMEOUT_MS"
    )
    span_index_rebuild_page_size: int = Field(
        default=64, ge=1, le=2048, validation_alias="SPAN_INDEX_REBUILD_PAGE_SIZE"
    )
    span_index_embed_batch_spans: int = Field(
        default=64, ge=1, le=2048, validation_alias="SPAN_INDEX_EMBED_BATCH_SPANS"
    )
    span_index_embed_batch_chars: int = Field(
        default=8192, ge=256, le=1_000_000, validation_alias="SPAN_INDEX_EMBED_BATCH_CHARS"
    )
    span_index_query_max_parents: int = Field(
        default=24, ge=1, le=128, validation_alias="SPAN_INDEX_QUERY_MAX_PARENTS"
    )
    span_index_query_max_spans_per_parent: int = Field(
        default=4, ge=1, le=16, validation_alias="SPAN_INDEX_QUERY_MAX_SPANS_PER_PARENT"
    )
    span_index_query_min_score: float = Field(
        default=0.0, ge=0.0, le=1.0, validation_alias="SPAN_INDEX_QUERY_MIN_SCORE"
    )
    query_max_chars: int = Field(
        default=4096, ge=64, le=32768, validation_alias="QUERY_MAX_CHARS"
    )
    query_max_tokens: int = Field(
        default=512, ge=16, le=2048, validation_alias="QUERY_MAX_TOKENS"
    )
    multi_hop_max_subqueries: int = Field(
        default=3, ge=1, le=6, validation_alias="MULTI_HOP_MAX_SUBQUERIES"
    )
    multi_hop_entity_hop: bool = Field(
        default=True, validation_alias="MULTI_HOP_ENTITY_HOP"
    )
    evidence_diversity_threshold: float = Field(
        default=0.98, ge=0.5, le=1.0, validation_alias="EVIDENCE_DIVERSITY_THRESHOLD"
    )
    retrieval_candidate_prune_limit: int = Field(
        default=40, ge=0, le=5000, validation_alias="RETRIEVAL_CANDIDATE_PRUNE_LIMIT"
    )
    adaptive_rerank_escalation: bool = Field(
        default=True, validation_alias="ADAPTIVE_RERANK_ESCALATION"
    )
    multi_hop_temporal_expansion: bool = Field(
        default=False, validation_alias="MULTI_HOP_TEMPORAL_EXPANSION"
    )
    retrieval_session_neighbor_candidates: bool = Field(
        default=False, validation_alias="RETRIEVAL_SESSION_NEIGHBOR_CANDIDATES"
    )
    rerank_escalation_candidates: int = Field(
        default=12, ge=1, le=64, validation_alias="RERANK_ESCALATION_CANDIDATES"
    )
    rerank_escalation_max_candidates: int = Field(
        default=32, ge=1, le=128, validation_alias="RERANK_ESCALATION_MAX_CANDIDATES"
    )
    bm25_max_bytes: int = Field(
        default=64 * 1024 * 1024, ge=1024, validation_alias="BM25_MAX_BYTES"
    )
    bm25_max_documents: int = Field(default=200000, ge=1, validation_alias="BM25_MAX_DOCUMENTS")
    retrieval_profile: Literal["fast", "balanced", "deep", "automatic"] = Field(
        default="balanced", validation_alias="RETRIEVAL_PROFILE"
    )
    enable_reranking: bool = Field(default=True, validation_alias="ENABLE_RERANKING")
    max_concurrent_ingestions: int = Field(
        default=64, ge=1, validation_alias="MAX_CONCURRENT_INGESTIONS"
    )
    rerank_batch_size: int = Field(default=32, ge=1, validation_alias="RERANK_BATCH_SIZE")
    rerank_concurrency: int = Field(default=1, ge=1, le=32, validation_alias="RERANK_CONCURRENCY")
    rerank_device: Optional[str] = Field(default=None, validation_alias="RERANK_DEVICE")
    rerank_preload: bool = Field(default=False, validation_alias="RERANK_PRELOAD")
    rerank_gating: bool = Field(default=False, validation_alias="RERANK_GATING")
    rerank_exact_bypass: bool = Field(default=True, validation_alias="RERANK_EXACT_BYPASS")
    rerank_deadline_ms: float = Field(
        default=150.0, ge=1.0, validation_alias="RERANK_DEADLINE_MS"
    )
    rerank_queue_timeout_ms: float = Field(
        default=50.0, ge=0.0, validation_alias="RERANK_QUEUE_TIMEOUT_MS"
    )
    rerank_max_pair_tokens: int = Field(
        default=64, ge=16, le=2048, validation_alias="RERANK_MAX_PAIR_TOKENS"
    )
    rerank_fast_max_length: Optional[int] = Field(
        default=None,
        ge=16,
        le=512,
        validation_alias="RERANK_FAST_MAX_LENGTH",
        description=(
            "Optional fast cross-encoder tokenizer length ceiling. Unset preserves "
            "the legacy tokenizer maximum; set e.g. 64 only after measuring quality "
            "parity on the target corpus."
        ),
    )
    rerank_max_query_chars: int = Field(
        default=160, ge=0, le=4096, validation_alias="RERANK_MAX_QUERY_CHARS"
    )
    rerank_pre_confidence_threshold: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, validation_alias="RERANK_PRE_CONFIDENCE_THRESHOLD"
    )
    rerank_backend: Literal["torch", "onnx", "openvino"] = Field(
        default="torch", validation_alias="RERANK_BACKEND"
    )
    rerank_int8: bool = Field(default=False, validation_alias="RERANK_INT8")

    # LLM
    llm_provider: str = Field(default="ollama", validation_alias="LLM_PROVIDER")
    llm_model: str = Field(default="qwen2.5:7b-instruct", validation_alias="LLM_MODEL")
    llm_base_url: str = Field(default="http://localhost:11434", validation_alias="LLM_BASE_URL")
    llm_request_timeout_seconds: float = Field(
        default=60.0, gt=0, validation_alias="LLM_REQUEST_TIMEOUT_SECONDS"
    )
    llm_stream_timeout_seconds: float = Field(
        default=120.0, gt=0, validation_alias="LLM_STREAM_TIMEOUT_SECONDS"
    )
    # Independent embedding provider configuration (never tied to LLM provider).
    embedding_provider: Literal["local", "openai-compatible", "openai"] = Field(
        default="local", validation_alias="EMBEDDING_PROVIDER"
    )
    embedding_base_url: Optional[str] = Field(default=None, validation_alias="EMBEDDING_BASE_URL")
    embedding_api_key: Optional[str] = Field(default=None, validation_alias="EMBEDDING_API_KEY")
    embedding_timeout_seconds: float = Field(
        default=30.0, gt=0, validation_alias="EMBEDDING_TIMEOUT_SECONDS"
    )
    allow_cloud: bool = Field(default=False, validation_alias="ALLOW_CLOUD")
    llm_fallback_provider: Optional[str] = Field(
        default=None, validation_alias="LLM_FALLBACK_PROVIDER"
    )
    llm_fallback_model: Optional[str] = Field(default=None, validation_alias="LLM_FALLBACK_MODEL")
    openai_compatible_base_url: Optional[str] = Field(
        default=None, validation_alias="OPENAI_COMPATIBLE_BASE_URL"
    )

    # Retrieval
    top_k_qdrant: int = Field(default=80, validation_alias="TOP_K_QDRANT")
    top_k_final: int = Field(default=20, validation_alias="TOP_K_FINAL")
    rrf_k: int = Field(default=60, validation_alias="RRF_K")
    retrieval_max_per_session: int = Field(
        default=0, ge=0, validation_alias="RETRIEVAL_MAX_PER_SESSION"
    )
    retrieval_max_per_type: int = Field(default=0, ge=0, validation_alias="RETRIEVAL_MAX_PER_TYPE")
    retrieval_excerpt_max_chars: int = Field(
        default=1800, ge=0, validation_alias="RETRIEVAL_EXCERPT_MAX_CHARS"
    )
    retrieval_facts_weight: float = Field(
        default=1.0, ge=0.1, le=4.0, validation_alias="RETRIEVAL_FACTS_WEIGHT"
    )
    retrieval_prefs_weight: float = Field(
        default=1.0, ge=0.1, le=4.0, validation_alias="RETRIEVAL_PREFS_WEIGHT"
    )
    rerank_max_candidates: int = Field(default=100, ge=0, validation_alias="RERANK_MAX_CANDIDATES")
    rerank_balanced_max_candidates: int = Field(
        default=20, ge=0, validation_alias="RERANK_BALANCED_MAX_CANDIDATES"
    )
    bm25_max_tenants: int = Field(default=32, ge=1, validation_alias="BM25_MAX_TENANTS")
    bm25_rebuild_page_size: int = Field(
        default=1000, ge=1, validation_alias="BM25_REBUILD_PAGE_SIZE"
    )
    retrieval_search_workers: int = Field(
        default=2, ge=1, le=8, validation_alias="RETRIEVAL_SEARCH_WORKERS"
    )

    # Scoring weights (must sum to ~1.0)
    weight_sim: float = Field(default=0.09, validation_alias="WEIGHT_SIM")
    weight_rerank: float = Field(default=0.86, validation_alias="WEIGHT_RERANK")
    weight_recency: float = Field(default=0.025, validation_alias="WEIGHT_RECENCY")
    weight_importance: float = Field(default=0.025, validation_alias="WEIGHT_IMPORTANCE")

    # Half-lives (days)
    half_life_prefs: int = Field(default=90, validation_alias="HALF_LIFE_PREFS")
    half_life_facts: int = Field(default=30, validation_alias="HALF_LIFE_FACTS")
    half_life_events: int = Field(default=14, validation_alias="HALF_LIFE_EVENTS")

    # Jobs
    enable_scheduler: bool = Field(default=True, validation_alias="ENABLE_SCHEDULER")
    decay_cron: str = Field(default="0 2 * * *", validation_alias="DECAY_CRON")  # 2am daily
    consolidate_cron: str = Field(
        default="0 3 * * 0", validation_alias="CONSOLIDATE_CRON"
    )  # 3am Sunday
    snapshot_cron: str = Field(default="0 * * * *", validation_alias="SNAPSHOT_CRON")  # hourly

    # Background Tasks
    enable_background_tasks: bool = Field(default=True, validation_alias="ENABLE_BACKGROUND_TASKS")
    dedup_interval_hours: int = Field(default=24, validation_alias="DEDUP_INTERVAL_HOURS")
    consolidation_interval_hours: int = Field(
        default=168, validation_alias="CONSOLIDATION_INTERVAL_HOURS"
    )  # 7 days
    expiration_interval_hours: int = Field(default=1, validation_alias="EXPIRATION_INTERVAL_HOURS")
    auto_dedup_enabled: bool = Field(default=True, validation_alias="AUTO_DEDUP_ENABLED")
    auto_consolidation_enabled: bool = Field(
        default=False, validation_alias="AUTO_CONSOLIDATION_ENABLED"
    )
    dedup_threshold: float = Field(default=0.88, validation_alias="DEDUP_THRESHOLD")
    consolidation_threshold: float = Field(default=0.85, validation_alias="CONSOLIDATION_THRESHOLD")

    # Auto-Summarization Settings
    auto_summarization_enabled: bool = Field(
        default=True, validation_alias="AUTO_SUMMARIZATION_ENABLED"
    )
    hierarchical_summarization_enabled: bool = Field(
        default=True, validation_alias="HIERARCHICAL_SUMMARIZATION_ENABLED"
    )
    sliding_window_enabled: bool = Field(default=True, validation_alias="SLIDING_WINDOW_ENABLED")
    sliding_window_size: int = Field(default=10, validation_alias="SLIDING_WINDOW_SIZE")
    sliding_window_keep_recent: int = Field(
        default=5, validation_alias="SLIDING_WINDOW_KEEP_RECENT"
    )
    max_tokens_per_summary: int = Field(default=150, validation_alias="MAX_TOKENS_PER_SUMMARY")
    hierarchical_batch_size: int = Field(default=5, validation_alias="HIERARCHICAL_BATCH_SIZE")
    hierarchical_max_levels: int = Field(default=3, validation_alias="HIERARCHICAL_MAX_LEVELS")

    # Memory Tiering Settings
    hot_threshold_days: int = Field(default=7, validation_alias="HOT_THRESHOLD_DAYS")
    warm_threshold_days: int = Field(default=30, validation_alias="WARM_THRESHOLD_DAYS")
    cold_threshold_days: int = Field(default=90, validation_alias="COLD_THRESHOLD_DAYS")
    hot_access_count_threshold: int = Field(
        default=10, validation_alias="HOT_ACCESS_COUNT_THRESHOLD"
    )

    # Importance Decay Settings
    importance_decay_enabled: bool = Field(
        default=True, validation_alias="IMPORTANCE_DECAY_ENABLED"
    )
    decay_function: str = Field(
        default="exponential", validation_alias="DECAY_FUNCTION"
    )  # linear, exponential, logarithmic, step, hybrid
    decay_interval_hours: int = Field(default=24, validation_alias="DECAY_INTERVAL_HOURS")
    min_importance_threshold: float = Field(
        default=1.0, validation_alias="MIN_IMPORTANCE_THRESHOLD"
    )
    access_boost_factor: float = Field(default=0.5, validation_alias="ACCESS_BOOST_FACTOR")

    # Pruning Settings
    auto_pruning_enabled: bool = Field(default=False, validation_alias="AUTO_PRUNING_ENABLED")
    pruning_interval_hours: int = Field(
        default=168, validation_alias="PRUNING_INTERVAL_HOURS"
    )  # Weekly
    pruning_strategy: str = Field(
        default="comprehensive", validation_alias="PRUNING_STRATEGY"
    )  # importance_only, age_based, access_based, comprehensive, conservative
    min_health_threshold: float = Field(default=3.0, validation_alias="MIN_HEALTH_THRESHOLD")
    pruning_target_percentage: float = Field(
        default=0.1, validation_alias="PRUNING_TARGET_PERCENTAGE"
    )  # Target to prune 10% max

    # Conflict Resolution Settings
    enable_conflict_resolution: bool = Field(
        default=True, validation_alias="ENABLE_CONFLICT_RESOLUTION"
    )
    conflict_resolution_strategy: str = Field(
        default="temporal", validation_alias="CONFLICT_RESOLUTION_STRATEGY"
    )  # temporal, confidence, importance, user_review, auto_merge, keep_both
    conflict_similarity_threshold: float = Field(
        default=0.75, validation_alias="CONFLICT_SIMILARITY_THRESHOLD"
    )
    conflict_contradiction_threshold: float = Field(
        default=0.85, validation_alias="CONFLICT_CONTRADICTION_THRESHOLD"
    )
    auto_resolve_conflicts: bool = Field(default=True, validation_alias="AUTO_RESOLVE_CONFLICTS")
    conflict_check_llm: bool = Field(
        default=True, validation_alias="CONFLICT_CHECK_LLM"
    )  # Use LLM for deep contradiction analysis
    conflict_resolution_interval_hours: int = Field(
        default=24, validation_alias="CONFLICT_RESOLUTION_INTERVAL_HOURS"
    )

    # Truth Maintenance System
    enable_truth_maintenance: bool = Field(default=False, validation_alias="HIPPOCAMPAI_ENABLE_TMS")
    tms_retraction_confidence_threshold: float = Field(
        default=0.3, validation_alias="HIPPOCAMPAI_TMS_RETRACTION_THRESHOLD"
    )
    tms_contradiction_penalty: float = Field(
        default=0.5, validation_alias="HIPPOCAMPAI_TMS_CONTRADICTION_PENALTY"
    )

    # Feature 5: Real-Time Incremental Knowledge Graph
    enable_realtime_graph: bool = Field(default=True, validation_alias="ENABLE_REALTIME_GRAPH")
    graph_extraction_mode: str = Field(
        default="pattern", validation_alias="GRAPH_EXTRACTION_MODE"
    )  # "pattern" or "llm"
    graph_extraction_max_chars: int = Field(
        default=1000, ge=0, validation_alias="GRAPH_EXTRACTION_MAX_CHARS"
    )
    graph_persistence_path: str = Field(
        default="data/knowledge_graph.json", validation_alias="GRAPH_PERSISTENCE_PATH"
    )
    graph_auto_save_interval: int = Field(
        default=300, validation_alias="GRAPH_AUTO_SAVE_INTERVAL"
    )  # seconds
    graph_sync_check_enabled: bool = Field(
        default=False, validation_alias="GRAPH_SYNC_CHECK_ENABLED"
    )
    graph_sync_check_limit: int = Field(default=1000, validation_alias="GRAPH_SYNC_CHECK_LIMIT")

    # Feature 3: Graph-Aware Retrieval
    enable_graph_retrieval: bool = Field(default=True, validation_alias="ENABLE_GRAPH_RETRIEVAL")
    graph_retrieval_max_depth: int = Field(default=2, validation_alias="GRAPH_RETRIEVAL_MAX_DEPTH")
    weight_graph: float = Field(default=0.15, validation_alias="WEIGHT_GRAPH")

    # Feature 1: Memory Relevance Feedback Loop
    weight_feedback: float = Field(default=0.1, validation_alias="WEIGHT_FEEDBACK")
    feedback_window_days: int = Field(default=90, validation_alias="FEEDBACK_WINDOW_DAYS")

    # Feature 2: Memory Triggers
    enable_triggers: bool = Field(default=True, validation_alias="ENABLE_TRIGGERS")
    trigger_webhook_timeout: int = Field(default=10, validation_alias="TRIGGER_WEBHOOK_TIMEOUT")

    # Feature 4: Procedural Memory
    enable_procedural_memory: bool = Field(
        default=False, validation_alias="ENABLE_PROCEDURAL_MEMORY"
    )
    procedural_rule_max_count: int = Field(default=50, validation_alias="PROCEDURAL_RULE_MAX_COUNT")
    half_life_procedural: int = Field(default=180, validation_alias="HALF_LIFE_PROCEDURAL")

    # Feature 7: Prospective Memory
    enable_telemetry: bool = Field(default=True, validation_alias="ENABLE_TELEMETRY")
    enable_prospective_memory: bool = Field(
        default=False, validation_alias="ENABLE_PROSPECTIVE_MEMORY"
    )
    prospective_max_intents_per_user: int = Field(
        default=100, validation_alias="PROSPECTIVE_MAX_INTENTS_PER_USER"
    )
    prospective_eval_interval_seconds: int = Field(
        default=60, validation_alias="PROSPECTIVE_EVAL_INTERVAL_SECONDS"
    )
    half_life_prospective: int = Field(default=30, validation_alias="HALF_LIFE_PROSPECTIVE")

    # Feature 6: Embedding Model Migration
    embed_model_version: str = Field(default="1", validation_alias="EMBED_MODEL_VERSION")

    # LLM Usage Tracing (logical invocation + upstream attempt telemetry)
    llm_cost_estimation_enabled: bool = Field(
        default=True, validation_alias="LLM_COST_ESTIMATION_ENABLED"
    )
    # Dollars per 1M tokens, keyed by "<provider>:<model>" (or bare "<model>"):
    # {"openai:gpt-4o-mini": {"input": 0.15, "output": 0.6, "cached_input": 0.075}}
    # Empty by default - no price is ever invented; unpriced usage estimates as None.
    llm_pricing: dict[str, dict[str, float]] = Field(
        default_factory=dict, validation_alias="LLM_PRICING"
    )
    llm_telemetry_max_metadata_bytes: int = Field(
        default=8192, ge=2, validation_alias="LLM_TELEMETRY_MAX_METADATA_BYTES"
    )
    # Provider circuit breaker (per adapter instance).
    llm_circuit_breaker_enabled: bool = Field(
        default=True, validation_alias="LLM_CIRCUIT_BREAKER_ENABLED"
    )
    llm_circuit_breaker_failure_threshold: int = Field(
        default=5, ge=1, validation_alias="LLM_CIRCUIT_BREAKER_FAILURE_THRESHOLD"
    )
    llm_circuit_breaker_recovery_seconds: float = Field(
        default=30.0, gt=0, validation_alias="LLM_CIRCUIT_BREAKER_RECOVERY_SECONDS"
    )
    llm_circuit_breaker_half_open_max_calls: int = Field(
        default=1, ge=1, validation_alias="LLM_CIRCUIT_BREAKER_HALF_OPEN_MAX_CALLS"
    )

    def get_weights(self) -> dict[str, float]:
        return {
            "sim": self.weight_sim,
            "rerank": self.weight_rerank,
            "recency": self.weight_recency,
            "importance": self.weight_importance,
            "graph": self.weight_graph,
            "feedback": self.weight_feedback,
        }

    def get_half_lives(self) -> dict[str, int]:
        return {
            "preference": self.half_life_prefs,
            "goal": self.half_life_prefs,
            "fact": self.half_life_facts,
            "event": self.half_life_events,
            "context": self.half_life_facts,
            "habit": self.half_life_prefs,
            "procedural": self.half_life_procedural,
            "prospective": self.half_life_prospective,
        }


_config = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = Config()
    return _config
