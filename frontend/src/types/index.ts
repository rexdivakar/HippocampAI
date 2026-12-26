// Memory types
export type MemoryType =
  | 'fact'
  | 'preference'
  | 'goal'
  | 'habit'
  | 'event'
  | 'context'
  | 'summary'
  | 'procedural'
  | 'prospective';

export interface Memory {
  id: string;
  text: string;
  user_id: string;
  type: MemoryType;
  importance: number;
  confidence: number;
  tags: string[];
  embedding?: number[];
  created_at: string;
  updated_at: string;
  last_accessed_at?: string;
  access_count: number;
  expires_at?: string;
  metadata?: Record<string, any>;
  session_id?: string;
  agent_id?: string;
}

export interface RetrievalResult {
  memory: Memory;
  score: number;
  rank: number;
}

// Health monitoring types
export interface HealthScore {
  overall_score: number;
  status: 'excellent' | 'good' | 'fair' | 'poor' | 'critical';
  freshness_score: number;
  diversity_score: number;
  consistency_score: number;
  coverage_score: number;
  engagement_score: number;
  issues: HealthIssue[];
  recommendations: string[];
}

export interface HealthIssue {
  severity: 'low' | 'medium' | 'high' | 'critical';
  category: string;
  message: string;
  affected_memory_ids: string[];
  suggestions: string[];
}

// Collaboration types
export interface CollaborationSpace {
  id: string;
  name: string;
  description?: string;
  owner_agent_id: string;
  collaborators: string[];
  permissions: Record<string, string[]>;
  memory_ids: string[];
  tags: string[];
  is_active: boolean;
  created_at: string;
  updated_at: string;
}

export interface CollaborationEvent {
  id: string;
  space_id: string;
  agent_id: string;
  event_type: string;
  data: Record<string, any>;
  timestamp: string;
}

export interface Notification {
  id: string;
  type: string;
  priority: 'low' | 'medium' | 'high';
  title: string;
  message: string;
  data: Record<string, any>;
  is_read: boolean;
  created_at: string;
}

// Prediction types
export interface TemporalPattern {
  pattern_type: 'daily' | 'weekly' | 'interval';
  description: string;
  frequency: number;
  confidence: number;
  regularity_score: number;
  occurrences_count: number;
  next_predicted?: string;
}

export interface Anomaly {
  id: string;
  title: string;
  description: string;
  anomaly_type: string;
  severity: 'low' | 'medium' | 'high' | 'critical';
  expected_behavior: string;
  actual_behavior: string;
  suggestions: string[];
  detected_at: string;
}

export interface Recommendation {
  id: string;
  type: string;
  priority: number;
  title: string;
  reason: string;
  action: string;
  confidence: number;
  created_at: string;
}

export interface Forecast {
  metric: string;
  horizon: string;
  forecast_date: string;
  predicted_value: number;
  confidence_interval: {
    lower: number;
    upper: number;
  };
  confidence: number;
  method: string;
  historical_data: Array<{
    date: string;
    value: number;
  }>;
}

// Agent types
export interface Agent {
  id: string;
  name: string;
  user_id: string;
  role: string;
  capabilities: string[];
  active: boolean;
  created_at: string;
  metadata?: Record<string, any>;
}

// Session types
export interface Session {
  id: string;
  user_id: string;
  agent_id?: string;
  title?: string;
  status: 'active' | 'completed' | 'archived';
  message_count: number;
  memory_count: number;
  started_at: string;
  ended_at?: string;
  metadata?: Record<string, any>;
}

// Filter types
export interface MemoryFilters {
  types?: string[];
  tags?: string[];
  minImportance?: number;
  maxImportance?: number;
  startDate?: string;
  endDate?: string;
  sessionId?: string;
  agentId?: string;
  searchText?: string;
}

// WebSocket event types
export type WebSocketEventType =
  | 'memory:created'
  | 'memory:updated'
  | 'memory:deleted'
  | 'collaboration:event'
  | 'agent:notification'
  | 'health:alert'
  | 'health:score_changed'
  | 'prediction:pattern'
  | 'prediction:anomaly'
  | 'healing:action';

export interface WebSocketMessage<T = any> {
  event: WebSocketEventType;
  data: T;
  timestamp: string;
}

// ============================================================================
// BI-TEMPORAL FACT TYPES
// ============================================================================

export type FactStatus = 'active' | 'superseded' | 'retracted';

export interface BiTemporalFact {
  id: string;
  fact_id: string;
  text: string;
  user_id: string;
  entity_id?: string;
  property_name?: string;
  event_time: string;
  valid_from: string;
  valid_to?: string;
  system_time: string;
  status: FactStatus;
  superseded_by?: string;
  supersedes?: string;
  confidence: number;
  source: string;
  metadata: Record<string, any>;
}

export interface BiTemporalQueryResult {
  facts: BiTemporalFact[];
  query_time: string;
  as_of_system_time?: string;
  as_of_valid_time?: string;
}

// ============================================================================
// CONTEXT ASSEMBLY TYPES
// ============================================================================

export interface ContextConstraints {
  token_budget: number;
  max_items: number;
  recency_bias: number;
  entity_focus?: string;
  type_filter?: string[];
  min_relevance: number;
  allow_summaries: boolean;
  include_citations: boolean;
  deduplicate: boolean;
  time_range_days?: number;
}

export interface SelectedItem {
  memory_id: string;
  text: string;
  memory_type: string;
  relevance_score: number;
  importance: number;
  created_at: string;
  token_count: number;
  tags: string[];
  metadata: Record<string, any>;
}

export interface DroppedItem {
  memory_id: string;
  text: string;
  reason: 'token_budget' | 'low_relevance' | 'duplicate' | 'max_items' | 'type_filter';
  relevance_score: number;
}

export interface ContextPack {
  final_context_text: string;
  citations: string[];
  selected_items: SelectedItem[];
  dropped_items: DroppedItem[];
  total_tokens: number;
  query: string;
  user_id: string;
  session_id?: string;
  constraints: ContextConstraints;
  assembled_at: string;
  metadata: Record<string, any>;
}

// ============================================================================
// CUSTOM SCHEMA TYPES
// ============================================================================

export interface AttributeDefinition {
  name: string;
  type: 'string' | 'integer' | 'float' | 'boolean' | 'datetime' | 'list' | 'dict';
  required: boolean;
  description?: string;
  default_value?: any;
  enum_values?: string[];
  min_length?: number;
  max_length?: number;
  min_value?: number;
  max_value?: number;
}

export interface EntityTypeDefinition {
  name: string;
  description?: string;
  attributes: AttributeDefinition[];
  parent_type?: string;
}

export interface RelationshipTypeDefinition {
  name: string;
  description?: string;
  source_types: string[];
  target_types: string[];
  attributes: AttributeDefinition[];
  bidirectional: boolean;
}

export interface SchemaDefinition {
  name: string;
  version: string;
  description?: string;
  entity_types: EntityTypeDefinition[];
  relationship_types: RelationshipTypeDefinition[];
}

export interface ValidationError {
  field: string;
  message: string;
  value?: any;
}

export interface ValidationResult {
  valid: boolean;
  errors: ValidationError[];
  warnings: string[];
}

// ============================================================================
// BENCHMARK TYPES
// ============================================================================

export interface BenchmarkResult {
  name: string;
  operations: number;
  total_time_ms: number;
  ops_per_second: number;
  latency_p50_ms: number;
  latency_p95_ms: number;
  latency_p99_ms: number;
  latency_min_ms: number;
  latency_max_ms: number;
  errors: number;
  metadata: Record<string, any>;
}

export interface BenchmarkSuite {
  name: string;
  timestamp: string;
  results: BenchmarkResult[];
  system_info: Record<string, any>;
}

// ============================================================================
// FEEDBACK TYPES
// ============================================================================

export type FeedbackType = 'relevant' | 'not_relevant' | 'partially_relevant' | 'outdated';

export interface FeedbackResponse {
  memory_id: string;
  feedback_type: string;
  score: number;
}

export interface AggregatedFeedback {
  memory_id: string;
  score: number;
  event_count: number;
  breakdown?: Record<string, number>;
}

export interface FeedbackStats {
  user_id: string;
  stats: Record<string, number>;
}

// ============================================================================
// TRIGGER TYPES
// ============================================================================

export type TriggerEvent =
  | 'on_remember'
  | 'on_recall'
  | 'on_update'
  | 'on_delete'
  | 'on_conflict'
  | 'on_expire'
  | 'on_prospective_trigger';

export type TriggerConditionOp = 'eq' | 'gt' | 'lt' | 'contains' | 'matches';

export type TriggerAction = 'webhook' | 'log' | 'websocket';

export interface TriggerCondition {
  field: string;
  operator: TriggerConditionOp;
  value: string;
}

export interface Trigger {
  id: string;
  name: string;
  user_id: string;
  event: TriggerEvent;
  action: TriggerAction;
  enabled: boolean;
  fired_count: number;
}

export interface TriggerFireEntry {
  trigger_id: string;
  memory_id: string;
  event: string;
  fired_at: string;
  success: boolean;
  error?: string;
}

// ============================================================================
// PROCEDURAL MEMORY TYPES
// ============================================================================

export interface ProceduralRule {
  id: string;
  user_id: string;
  rule_text: string;
  confidence: number;
  success_rate: number;
  active: boolean;
}

export interface ProceduralInjectionResult {
  prompt: string;
  rules_injected: number;
}

// ============================================================================
// EMBEDDING MIGRATION TYPES
// ============================================================================

// ============================================================================
// PROSPECTIVE MEMORY TYPES
// ============================================================================

export type ProspectiveStatus = 'pending' | 'triggered' | 'completed' | 'expired' | 'cancelled';
export type ProspectiveTriggerType = 'time_based' | 'event_based' | 'hybrid';
export type RecurrencePattern = 'none' | 'daily' | 'weekly' | 'monthly' | 'custom_cron';

export interface ProspectiveIntent {
  id: string;
  user_id: string;
  intent_text: string;
  action_description: string;
  trigger_type: ProspectiveTriggerType;
  status: ProspectiveStatus;
  priority: number;
  trigger_count: number;
  created_at: string;
  triggered_at?: string;
  expires_at?: string;
  context_keywords: string[];
  recurrence: RecurrencePattern;
  tags: string[];
}

// ============================================================================
// EMBEDDING MIGRATION TYPES
// ============================================================================

export type MigrationStatus =
  | 'pending'
  | 'in_progress'
  | 'ready'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'rolled_back';

export interface EmbeddingMigration {
  id: string;
  old_model: string;
  new_model: string;
  status: MigrationStatus;
  total_memories: number;
  migrated_count: number;
  failed_count: number;
}

// ============================================================================
// OPERATIONS / DIAGNOSTICS TYPES
// ============================================================================

export interface BackgroundJob {
  id: string;
  job_key?: string | null;
  job_type: string;
  payload: Record<string, unknown>;
  status: string;
  priority: number;
  run_at: string;
  interval_seconds: number;
  attempts: number;
  max_retries: number;
  enabled: boolean;
  result?: unknown;
  last_error?: string | null;
  created_at?: string | null;
  updated_at?: string | null;
  started_at?: string | null;
  completed_at?: string | null;
  lease_owner?: string | null;
  lease_expires_at?: string | null;
  fencing_token: number;
}

export interface BackgroundJobsResponse {
  durable_jobs: boolean;
  jobs: BackgroundJob[];
  stats?: {
    total?: number;
    by_status?: Record<string, number>;
    enabled?: number;
    db_path?: string;
    [key: string]: unknown;
  } | null;
}

export interface BackgroundStatus {
  running: boolean;
  active_tasks: number;
  total_tasks: number;
  durable_jobs: boolean;
  jobs?: Record<string, unknown>;
  config: Record<string, unknown>;
}

export interface ConsistencyStatus {
  enabled: boolean;
  pending_operations?: number;
  completed_operations?: number;
  failed_operations?: number;
  compensated_operations?: number;
  tombstone_count?: number;
  tracked_entities?: number;
  [key: string]: unknown;
}

export interface ObservabilityOverview {
  user_id: string;
  deployment_profile: string;
  database: {
    type: string;
    mutation_coordination: boolean;
    lifecycle_state: boolean;
  };
  cache: {
    backend: string;
    max_entries: number;
    max_bytes: number;
  };
  jobs: {
    backend: string;
    durable: boolean;
    poll_seconds: number;
    lease_seconds: number;
    max_concurrency: number;
    background_manager_attached: boolean;
  };
  llm: {
    provider: string;
    model: string;
    fallback_provider?: string | null;
    fallback_model?: string | null;
    cloud_allowed: boolean;
    circuit_breaker_enabled: boolean;
    cost_estimation_enabled: boolean;
  };
  retrieval: {
    top_k_qdrant: number;
    top_k_final: number;
    max_per_session: number;
    max_per_type: number;
    search_workers: number;
  };
  features: {
    auth_enabled: boolean;
    prometheus: boolean;
    graph_retrieval: boolean;
    truth_maintenance: boolean;
    triggers: boolean;
    prospective_memory: boolean;
  };
  consistency: {
    enabled: boolean;
    backend?: string;
    operations_by_status?: Record<string, number>;
    pending_operations?: number;
    tombstones?: number;
    entity_versions?: number;
  };
  tenant: {
    total_memories: number;
    active_memories: number;
    archived_memories: number;
    deleted_memories: number;
    quarantined_memories: number;
    total_characters: number;
    total_estimated_tokens: number;
    storage_bytes: number;
    avg_memory_characters: number;
    avg_memory_estimated_tokens: number;
    by_type: Record<string, { count: number; chars: number; tokens: number }>;
    created_by_day: Array<{ date: string; count: number }>;
    errors: string[];
  };
}
