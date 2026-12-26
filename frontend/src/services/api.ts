import axios, { AxiosInstance, AxiosError, InternalAxiosRequestConfig } from 'axios';
import type {
  Memory,
  RetrievalResult,
  HealthScore,
  CollaborationSpace,
  CollaborationEvent,
  Notification,
  TemporalPattern,
  Anomaly,
  Recommendation,
  Forecast,
  BiTemporalFact,
  BiTemporalQueryResult,
  ContextPack,
  FeedbackType,
  FeedbackResponse,
  AggregatedFeedback,
  FeedbackStats,
  Trigger,
  TriggerEvent,
  TriggerCondition,
  TriggerAction,
  TriggerFireEntry,
  ProceduralRule,
  ProceduralInjectionResult,
  ProspectiveIntent,
  EmbeddingMigration,
  BackgroundStatus,
  BackgroundJob,
  BackgroundJobsResponse,
  ConsistencyStatus,
  ObservabilityOverview,
} from '../types';

// Retry configuration
interface RetryConfig {
  maxRetries: number;
  baseDelay: number;
  maxDelay: number;
}

const DEFAULT_RETRY_CONFIG: RetryConfig = {
  maxRetries: 3,
  baseDelay: 1000,
  maxDelay: 10000,
};

// Extended config to track retries
interface ExtendedAxiosRequestConfig extends InternalAxiosRequestConfig {
  _retryCount?: number;
  _retryConfig?: RetryConfig;
  signal?: AbortSignal;
}

// Sleep utility for retry delays
const sleep = (ms: number): Promise<void> => new Promise(resolve => setTimeout(resolve, ms));

// Calculate exponential backoff delay
const getRetryDelay = (retryCount: number, config: RetryConfig): number => {
  const delay = config.baseDelay * Math.pow(2, retryCount);
  return Math.min(delay, config.maxDelay);
};

// Check if error is retryable
const isRetryableError = (error: AxiosError): boolean => {
  // Retry on network errors
  if (!error.response) return true;
  
  // Retry on 5xx server errors
  const status = error.response.status;
  if (status >= 500 && status < 600) return true;
  
  // Retry on 429 (rate limited)
  if (status === 429) return true;
  
  // Don't retry on client errors (4xx except 429)
  return false;
};

class APIClient {
  private client: AxiosInstance;
  private v1Client: AxiosInstance;
  private activeRequests: Map<string, AbortController> = new Map();

  constructor(baseURL: string = '/api') {
    // Client for /api prefixed routes (consolidation, dashboard, etc.)
    this.client = axios.create({
      baseURL,
      headers: {
        'Content-Type': 'application/json',
      },
      timeout: 30000, // 30 second timeout
    });

    // Client for /v1 routes (memory operations - no /api prefix)
    this.v1Client = axios.create({
      baseURL: '',
      headers: {
        'Content-Type': 'application/json',
      },
      timeout: 30000,
    });

    // Add auth token interceptor to both clients. The API key is kept in
    // memory only (never persisted to localStorage/sessionStorage).
    const addAuthInterceptor = (client: AxiosInstance) => {
      client.interceptors.request.use((config) => {
        const token = this.authToken;
        if (token) {
          config.headers.Authorization = `Bearer ${token}`;
        }
        return config;
      });
    };

    // Add retry interceptor to both clients
    const addRetryInterceptor = (client: AxiosInstance) => {
      client.interceptors.response.use(
        (response) => response,
        async (error: AxiosError) => {
          const config = error.config as ExtendedAxiosRequestConfig | undefined;
          
          if (!config) {
            return Promise.reject(error);
          }

          // Check if request was cancelled
          if (axios.isCancel(error)) {
            return Promise.reject(error);
          }

          const retryConfig = config._retryConfig || DEFAULT_RETRY_CONFIG;
          const retryCount = config._retryCount || 0;

          // Check if we should retry
          if (retryCount >= retryConfig.maxRetries || !isRetryableError(error)) {
            return Promise.reject(error);
          }

          // Calculate delay and wait
          const delay = getRetryDelay(retryCount, retryConfig);
          console.log(`Retrying request (attempt ${retryCount + 1}/${retryConfig.maxRetries}) after ${delay}ms`);
          await sleep(delay);

          // Update retry count and retry
          config._retryCount = retryCount + 1;
          return client.request(config);
        }
      );
    };

    addAuthInterceptor(this.client);
    addAuthInterceptor(this.v1Client);
    addRetryInterceptor(this.client);
    addRetryInterceptor(this.v1Client);
  }

  // Create an AbortController for a request, cancelling any previous request with the same key
  createAbortController(requestKey: string): AbortController {
    // Cancel any existing request with the same key
    const existing = this.activeRequests.get(requestKey);
    if (existing) {
      existing.abort();
    }

    // Create new controller
    const controller = new AbortController();
    this.activeRequests.set(requestKey, controller);
    return controller;
  }

  // Clean up an AbortController after request completes
  cleanupAbortController(requestKey: string): void {
    this.activeRequests.delete(requestKey);
  }

  // Cancel a specific request
  cancelRequest(requestKey: string): void {
    const controller = this.activeRequests.get(requestKey);
    if (controller) {
      controller.abort();
      this.activeRequests.delete(requestKey);
    }
  }

  // Cancel all active requests
  cancelAllRequests(): void {
    this.activeRequests.forEach((controller) => controller.abort());
    this.activeRequests.clear();
  }

  // ============================================================================
  // MEMORY OPERATIONS (use v1Client - routes at /v1/*)
  // ============================================================================

  async createMemory(data: {
    text: string;
    user_id: string;
    type?: string;
    importance?: number;
    tags?: string[];
    session_id?: string;
  }): Promise<Memory> {
    const response = await this.v1Client.post<Memory>('/v1/memories:remember', data);
    return response.data;
  }

  async recallMemories(data: {
    query: string;
    user_id: string;
    k?: number;
    filters?: Record<string, any>;
  }): Promise<RetrievalResult[]> {
    const response = await this.v1Client.post<RetrievalResult[]>('/v1/memories:recall', data);
    return response.data;
  }

  async getMemories(data: {
    user_id: string;
    filters?: Record<string, any>;
    limit?: number;
  }): Promise<Memory[]> {
    const response = await this.v1Client.post<Memory[]>('/v1/memories:get', data);
    return response.data;
  }

  async updateMemory(memoryId: string, data: Partial<Memory>): Promise<Memory> {
    const response = await this.v1Client.patch<Memory>('/v1/memories:update', {
      memory_id: memoryId,
      ...data,
    });
    return response.data;
  }

  async deleteMemory(memoryId: string, userId?: string): Promise<void> {
    await this.v1Client.delete('/v1/memories:delete', {
      data: { memory_id: memoryId, user_id: userId },
    });
  }

  // ============================================================================
  // HEALTH MONITORING (use v1Client - routes at /v1/*)
  // ============================================================================

  async getHealthScore(userId: string, detailed: boolean = true): Promise<HealthScore> {
    const response = await this.v1Client.post<HealthScore>('/v1/healing/health', {
      user_id: userId,
      detailed,
    });
    return response.data;
  }

  async detectStaleMemories(userId: string, thresholdDays: number = 90) {
    const response = await this.v1Client.post(`/v1/healing/health/stale`, {
      user_id: userId,
      threshold_days: thresholdDays,
    });
    return response.data;
  }

  async detectDuplicates(userId: string, similarityThreshold: number = 0.9) {
    const response = await this.v1Client.post(`/v1/healing/health/duplicates`, {
      user_id: userId,
      similarity_threshold: similarityThreshold,
    });
    return response.data;
  }

  async runAutoCleanup(userId: string, dryRun: boolean = true) {
    const response = await this.v1Client.post('/v1/healing/cleanup', {
      user_id: userId,
      dry_run: dryRun,
    });
    return response.data;
  }

  async runFullHealthCheck(userId: string, dryRun: boolean = true) {
    const response = await this.v1Client.post('/v1/healing/full-check', {
      user_id: userId,
      dry_run: dryRun,
    });
    return response.data;
  }

  // ============================================================================
  // COLLABORATION (use v1Client - routes at /v1/*)
  // ============================================================================

  async createSpace(data: {
    name: string;
    owner_agent_id: string;
    description?: string;
    tags?: string[];
  }): Promise<CollaborationSpace> {
    const response = await this.v1Client.post<{ space: CollaborationSpace }>(
      '/v1/collaboration/spaces',
      data
    );
    return response.data.space;
  }

  async getSpace(spaceId: string): Promise<CollaborationSpace> {
    const response = await this.v1Client.get<CollaborationSpace>(
      `/v1/collaboration/spaces/${spaceId}`
    );
    return response.data;
  }

  async listSpaces(agentId?: string, includeInactive: boolean = false): Promise<CollaborationSpace[]> {
    const response = await this.v1Client.get<{ spaces: CollaborationSpace[] }>(
      '/v1/collaboration/spaces',
      {
        params: { agent_id: agentId, include_inactive: includeInactive },
      }
    );
    return response.data.spaces;
  }

  async getSpaceEvents(spaceId: string, limit: number = 100): Promise<CollaborationEvent[]> {
    const response = await this.v1Client.get<{ events: CollaborationEvent[] }>(
      `/v1/collaboration/spaces/${spaceId}/events`,
      { params: { limit } }
    );
    return response.data.events;
  }

  async getNotifications(
    agentId: string,
    unreadOnly: boolean = false,
    limit: number = 50
  ): Promise<Notification[]> {
    const response = await this.v1Client.get<{ notifications: Notification[] }>(
      `/v1/collaboration/notifications/${agentId}`,
      { params: { unread_only: unreadOnly, limit } }
    );
    return response.data.notifications;
  }

  async markNotificationRead(agentId: string, notificationId: string): Promise<void> {
    await this.v1Client.post(
      `/v1/collaboration/notifications/${agentId}/${notificationId}/read`
    );
  }

  // ============================================================================
  // PREDICTIONS & ANALYTICS (use v1Client - routes at /v1/*)
  // ============================================================================

  async detectPatterns(userId: string, minOccurrences: number = 3): Promise<TemporalPattern[]> {
    const response = await this.v1Client.post<{ patterns: TemporalPattern[] }>(
      '/v1/predictions/patterns',
      { user_id: userId, min_occurrences: minOccurrences }
    );
    return response.data.patterns;
  }

  async detectAnomalies(userId: string, lookbackDays: number = 30): Promise<Anomaly[]> {
    const response = await this.v1Client.post<{ anomalies: Anomaly[] }>(
      '/v1/predictions/anomalies',
      { user_id: userId, lookback_days: lookbackDays }
    );
    return response.data.anomalies;
  }

  async getRecommendations(userId: string, maxRecommendations: number = 10): Promise<Recommendation[]> {
    const response = await this.v1Client.post<{ recommendations: Recommendation[] }>(
      '/v1/predictions/recommendations',
      { user_id: userId, max_recommendations: maxRecommendations }
    );
    return response.data.recommendations;
  }

  async getForecast(userId: string, metric: string, horizon: string): Promise<Forecast> {
    const response = await this.v1Client.post<Forecast>('/v1/predictions/forecast', {
      user_id: userId,
      metric,
      horizon,
    });
    return response.data;
  }

  async analyzeTrends(userId: string, timeWindowDays: number = 30, metric: string = 'activity') {
    const response = await this.v1Client.post('/v1/predictions/trends', {
      user_id: userId,
      time_window_days: timeWindowDays,
      metric,
    });
    return response.data;
  }

  // ============================================================================
  // CONSOLIDATION (SLEEP PHASE)
  // ============================================================================

  async getConsolidationStatus(userId: string) {
    const response = await this.client.get('/consolidation/status', {
      params: { user_id: userId },
    });
    return response.data;
  }

  async getConsolidationStats(userId: string) {
    const response = await this.client.get('/consolidation/stats', {
      params: { user_id: userId },
    });
    return response.data;
  }

  async getConsolidationRuns(userId: string, limit: number = 50) {
    const response = await this.client.get('/consolidation/runs', {
      params: { user_id: userId, limit },
    });
    return response.data;
  }

  async getConsolidationRun(runId: string, userId: string) {
    const response = await this.client.get(`/consolidation/runs/${runId}`, {
      params: { user_id: userId },
    });
    return response.data;
  }

  async getConsolidationConfig(userId: string) {
    const response = await this.client.get('/consolidation/config', {
      params: { user_id: userId },
    });
    return response.data;
  }

  async getLatestConsolidationRun(userId: string) {
    const response = await this.client.get('/consolidation/latest', {
      params: { user_id: userId },
    });
    return response.data;
  }

  async triggerConsolidation(userId: string, dryRun: boolean = true, lookbackHours: number = 24) {
    const response = await this.client.post('/consolidation/trigger', {
      dry_run: dryRun,
      lookback_hours: lookbackHours,
      user_id: userId,
    });
    return response.data;
  }

  // ============================================================================
  // AUTH
  // ============================================================================

  private authToken: string | null = null;

  setAuthToken(token: string | null): void {
    this.authToken = token;
  }

  clearAuthToken(): void {
    this.authToken = null;
  }

  getAuthToken(): string | null {
    return this.authToken;
  }

  // ============================================================================
  // BI-TEMPORAL FACTS
  // ============================================================================

  async storeBiTemporalFact(data: {
    text: string;
    user_id: string;
    entity_id?: string;
    property_name?: string;
    valid_from?: string;
    valid_to?: string;
    confidence?: number;
    source?: string;
    metadata?: Record<string, any>;
  }): Promise<BiTemporalFact> {
    const response = await this.v1Client.post<BiTemporalFact>('/v1/bitemporal/facts:store', data);
    return response.data;
  }

  async queryBiTemporalFacts(data: {
    user_id: string;
    entity_id?: string;
    property_name?: string;
    as_of_system_time?: string;
    as_of_valid_time?: string;
    valid_time_start?: string;
    valid_time_end?: string;
    include_superseded?: boolean;
  }): Promise<BiTemporalQueryResult> {
    const response = await this.v1Client.post<BiTemporalQueryResult>('/v1/bitemporal/facts:query', data);
    return response.data;
  }

  async reviseBiTemporalFact(data: {
    original_fact_id: string;
    new_text: string;
    user_id: string;
    valid_from?: string;
    valid_to?: string;
    confidence?: number;
    metadata?: Record<string, any>;
  }): Promise<BiTemporalFact> {
    const response = await this.v1Client.post<BiTemporalFact>('/v1/bitemporal/facts:revise', data);
    return response.data;
  }

  async retractBiTemporalFact(data: {
    fact_id: string;
    user_id: string;
  }): Promise<BiTemporalFact> {
    const response = await this.v1Client.post<BiTemporalFact>('/v1/bitemporal/facts:retract', data);
    return response.data;
  }

  async getBiTemporalFactHistory(factId: string): Promise<BiTemporalFact[]> {
    const response = await this.v1Client.post<{ history: BiTemporalFact[] }>('/v1/bitemporal/facts:history', {
      fact_id: factId,
    });
    return response.data.history;
  }

  async getLatestValidFact(data: {
    entity_id: string;
    property_name: string;
    user_id: string;
  }): Promise<BiTemporalFact | null> {
    const response = await this.v1Client.post<BiTemporalFact | null>('/v1/bitemporal/facts:latest', data);
    return response.data;
  }

  // ============================================================================
  // CONTEXT ASSEMBLY
  // ============================================================================

  async assembleContext(data: {
    user_id: string;
    query: string;
    session_id?: string;
    token_budget?: number;
    max_items?: number;
    recency_bias?: number;
    type_filter?: string[];
    min_relevance?: number;
    include_citations?: boolean;
    deduplicate?: boolean;
  }): Promise<ContextPack> {
    const response = await this.v1Client.post<ContextPack>('/v1/context:assemble', data);
    return response.data;
  }

  async assembleContextText(data: {
    user_id: string;
    query: string;
    session_id?: string;
    token_budget?: number;
    max_items?: number;
  }): Promise<string> {
    const response = await this.v1Client.post<{ context: string }>('/v1/context:assemble/text', data);
    return response.data.context;
  }

  // ============================================================================
  // AGENTIC CLASSIFIER
  // ============================================================================

  async classifyMemory(
    data: {
      text: string;
      user_id?: string;
    },
    abortSignal?: AbortSignal
  ): Promise<{
    memory_type: string;
    confidence: number;
    confidence_level: string;
    reasoning: string;
    alternative_type?: string;
    alternative_confidence?: number;
  }> {
    const response = await this.v1Client.post('/v1/classify', data, {
      signal: abortSignal,
    });
    return response.data;
  }

  // ============================================================================
  // FEEDBACK
  // ============================================================================

  async submitFeedback(data: {
    memory_id: string;
    user_id: string;
    query?: string;
    feedback_type: FeedbackType;
  }): Promise<FeedbackResponse> {
    const response = await this.v1Client.post<FeedbackResponse>(
      `/v1/memories/${data.memory_id}/feedback`,
      { user_id: data.user_id, query: data.query || '', feedback_type: data.feedback_type }
    );
    return response.data;
  }

  async getMemoryFeedback(memoryId: string): Promise<AggregatedFeedback> {
    const response = await this.v1Client.get<AggregatedFeedback>(
      `/v1/memories/${memoryId}/feedback`
    );
    return response.data;
  }

  async getFeedbackStats(userId: string): Promise<FeedbackStats> {
    const response = await this.v1Client.get<FeedbackStats>('/v1/feedback/stats', {
      params: { user_id: userId },
    });
    return response.data;
  }

  // ============================================================================
  // TRIGGERS
  // ============================================================================

  async createTrigger(data: {
    name: string;
    user_id: string;
    event: TriggerEvent;
    conditions?: TriggerCondition[];
    action?: TriggerAction;
    action_config?: Record<string, any>;
  }): Promise<Trigger> {
    const response = await this.v1Client.post<Trigger>('/v1/triggers', data);
    return response.data;
  }

  async listTriggers(userId: string): Promise<Trigger[]> {
    const response = await this.v1Client.get<Trigger[]>('/v1/triggers', {
      params: { user_id: userId },
    });
    return response.data;
  }

  async deleteTrigger(triggerId: string, userId: string): Promise<void> {
    await this.v1Client.delete(`/v1/triggers/${triggerId}`, {
      params: { user_id: userId },
    });
  }

  async getTriggerHistory(triggerId: string): Promise<TriggerFireEntry[]> {
    const response = await this.v1Client.get<TriggerFireEntry[]>(
      `/v1/triggers/${triggerId}/history`
    );
    return response.data;
  }

  // ============================================================================
  // PROCEDURAL MEMORY
  // ============================================================================

  async getProceduralRules(userId: string): Promise<ProceduralRule[]> {
    const response = await this.v1Client.get<ProceduralRule[]>('/v1/procedural/rules', {
      params: { user_id: userId },
    });
    return response.data;
  }

  async extractProceduralRules(userId: string, interactions: string[]): Promise<ProceduralRule[]> {
    const response = await this.v1Client.post<ProceduralRule[]>(
      '/v1/procedural/extract',
      { user_id: userId, interactions }
    );
    return response.data;
  }

  async injectProceduralRules(userId: string, basePrompt: string): Promise<ProceduralInjectionResult> {
    const response = await this.v1Client.post<ProceduralInjectionResult>(
      '/v1/procedural/inject',
      { user_id: userId, base_prompt: basePrompt }
    );
    return response.data;
  }

  async updateRuleFeedback(ruleId: string, wasSuccessful: boolean): Promise<{ id: string; success_rate: number; updated_at: string }> {
    const response = await this.v1Client.put<{ id: string; success_rate: number; updated_at: string }>(
      `/v1/procedural/rules/${ruleId}/feedback`,
      { was_successful: wasSuccessful }
    );
    return response.data;
  }

  async consolidateRules(userId: string): Promise<{ user_id: string; consolidated_count: number }> {
    const response = await this.v1Client.post<{ user_id: string; consolidated_count: number }>(
      '/v1/procedural/consolidate',
      null,
      { params: { user_id: userId } }
    );
    return response.data;
  }

  // ============================================================================
  // PROSPECTIVE MEMORY
  // ============================================================================

  async createProspectiveIntent(data: {
    user_id: string;
    intent_text: string;
    trigger_type?: string;
    action_description?: string;
    context_keywords?: string[];
    context_pattern?: string;
    similarity_threshold?: number;
    recurrence?: string;
    priority?: number;
    expires_at?: string;
    tags?: string[];
    metadata?: Record<string, any>;
  }): Promise<ProspectiveIntent> {
    const response = await this.v1Client.post<ProspectiveIntent>(
      '/v1/prospective/intents',
      data
    );
    return response.data;
  }

  async parseProspectiveIntent(userId: string, text: string): Promise<ProspectiveIntent> {
    const response = await this.v1Client.post<ProspectiveIntent>(
      '/v1/prospective/intents:parse',
      { user_id: userId, text }
    );
    return response.data;
  }

  async listProspectiveIntents(userId: string, status?: string): Promise<ProspectiveIntent[]> {
    const response = await this.v1Client.get<ProspectiveIntent[]>(
      '/v1/prospective/intents',
      { params: { user_id: userId, ...(status ? { status } : {}) } }
    );
    return response.data;
  }

  async getProspectiveIntent(intentId: string): Promise<ProspectiveIntent> {
    const response = await this.v1Client.get<ProspectiveIntent>(
      `/v1/prospective/intents/${intentId}`
    );
    return response.data;
  }

  async cancelProspectiveIntent(intentId: string, userId: string): Promise<ProspectiveIntent> {
    const response = await this.v1Client.put<ProspectiveIntent>(
      `/v1/prospective/intents/${intentId}/cancel`,
      null,
      { params: { user_id: userId } }
    );
    return response.data;
  }

  async completeProspectiveIntent(intentId: string, userId: string): Promise<ProspectiveIntent> {
    const response = await this.v1Client.put<ProspectiveIntent>(
      `/v1/prospective/intents/${intentId}/complete`,
      null,
      { params: { user_id: userId } }
    );
    return response.data;
  }

  async evaluateProspectiveContext(
    userId: string,
    contextText: string,
    contextEmbedding?: number[]
  ): Promise<ProspectiveIntent[]> {
    const response = await this.v1Client.post<ProspectiveIntent[]>(
      '/v1/prospective/evaluate',
      {
        user_id: userId,
        context_text: contextText,
        ...(contextEmbedding ? { context_embedding: contextEmbedding } : {}),
      }
    );
    return response.data;
  }

  async consolidateProspectiveIntents(
    userId: string
  ): Promise<{ user_id: string; consolidated_count: number }> {
    const response = await this.v1Client.post<{
      user_id: string;
      consolidated_count: number;
    }>('/v1/prospective/consolidate', { user_id: userId });
    return response.data;
  }

  async expireProspectiveIntents(
    userId?: string
  ): Promise<{ expired_count: number }> {
    const response = await this.v1Client.post<{ expired_count: number }>(
      '/v1/prospective/expire',
      { user_id: userId || null }
    );
    return response.data;
  }

  // ============================================================================
  // EMBEDDING MIGRATION
  // ============================================================================

  async startEmbeddingMigration(data: {
    new_model: string;
    new_dimension?: number;
  }): Promise<EmbeddingMigration> {
    const response = await this.v1Client.post<EmbeddingMigration>(
      '/v1/admin/embeddings/migrate',
      data
    );
    return response.data;
  }

  async getMigrationStatus(migrationId: string): Promise<EmbeddingMigration> {
    const response = await this.v1Client.get<EmbeddingMigration>(
      `/v1/admin/embeddings/migration/${migrationId}`
    );
    return response.data;
  }

  async cutoverEmbeddingMigration(migrationId: string): Promise<EmbeddingMigration> {
    const response = await this.v1Client.post<EmbeddingMigration>(
      `/v1/admin/embeddings/migration/${migrationId}/cutover`
    );
    return response.data;
  }

  async rollbackEmbeddingMigration(migrationId: string): Promise<EmbeddingMigration> {
    const response = await this.v1Client.post<EmbeddingMigration>(
      `/v1/admin/embeddings/migration/${migrationId}/rollback`
    );
    return response.data;
  }

  async cancelMigration(migrationId: string): Promise<void> {
    await this.v1Client.post(`/v1/admin/embeddings/migration/${migrationId}/cancel`);
  }

  // ============================================================================
  // OPERATIONS / DIAGNOSTICS
  // ============================================================================

  async getBackgroundStatus(): Promise<BackgroundStatus> {
    const response = await this.v1Client.get<BackgroundStatus>('/v1/background/status');
    return response.data;
  }

  async getBackgroundJobs(
    status?: string,
    limit: number = 50
  ): Promise<BackgroundJobsResponse> {
    const response = await this.v1Client.get<BackgroundJobsResponse>('/v1/background/jobs', {
      params: { limit, ...(status ? { status } : {}) },
    });
    return response.data;
  }

  async getBackgroundDeadLetters(limit: number = 100): Promise<BackgroundJobsResponse> {
    const response = await this.v1Client.get<BackgroundJobsResponse>(
      '/v1/background/jobs/dead-letter',
      { params: { limit } }
    );
    return response.data;
  }

  async moveBackgroundJobToDeadLetter(
    jobId: string,
    reason: string = 'operator'
  ): Promise<BackgroundJob> {
    const response = await this.v1Client.post<BackgroundJob>(
      `/v1/background/jobs/${encodeURIComponent(jobId)}/dead-letter`,
      null,
      { params: { reason } }
    );
    return response.data;
  }

  async requeueBackgroundDeadLetter(jobId: string): Promise<BackgroundJob> {
    const response = await this.v1Client.post<BackgroundJob>(
      `/v1/background/jobs/${encodeURIComponent(jobId)}/requeue`
    );
    return response.data;
  }

  async getObservabilityOverview(userId: string): Promise<ObservabilityOverview> {
    const response = await this.client.get<ObservabilityOverview>('/observability/overview', {
      params: { user_id: userId },
    });
    return response.data;
  }

  async getConsistencyStatus(): Promise<ConsistencyStatus> {
    const response = await this.client.get<ConsistencyStatus>('/consistency/status');
    return response.data;
  }

  async reconcileConsistency(options?: {
    limit?: number;
    purge_orphans?: boolean;
    user_id?: string;
  }): Promise<Record<string, unknown>> {
    const response = await this.client.post<Record<string, unknown>>('/consistency/reconcile', null, {
      params: {
        limit: options?.limit ?? 100,
        purge_orphans: options?.purge_orphans ?? false,
        ...(options?.user_id ? { user_id: options.user_id } : {}),
      },
    });
    return response.data;
  }
}

export const apiClient = new APIClient();
