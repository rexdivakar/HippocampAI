import { useEffect, useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Activity,
  AlertTriangle,
  CheckCircle,
  Clock,
  Database,
  Gauge,
  HardDrive,
  RefreshCw,
  Server,
  TrendingUp,
  Zap,
} from 'lucide-react';
import { apiClient } from '../services/api';
import clsx from 'clsx';

interface ObservabilityPageProps {
  userId: string;
}

interface HealthMetric {
  name: string;
  status: 'healthy' | 'warning' | 'critical';
  value: string;
}

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  return `${(bytes / 1024 ** index).toFixed(index === 0 ? 0 : 1)} ${units[index]}`;
}

export function ObservabilityPage({ userId }: ObservabilityPageProps) {
  const [refreshKey, setRefreshKey] = useState(0);
  const [autoRefresh, setAutoRefresh] = useState(false);

  useEffect(() => {
    if (!autoRefresh) return;
    const interval = setInterval(() => setRefreshKey((prev) => prev + 1), 5000);
    return () => clearInterval(interval);
  }, [autoRefresh]);

  const {
    data: overview,
    isLoading,
    isError,
    refetch,
  } = useQuery({
    queryKey: ['observability-overview', userId, refreshKey],
    queryFn: () => apiClient.getObservabilityOverview(userId),
    retry: false,
  });

  const healthMetrics = useMemo<HealthMetric[]>(() => {
    if (!overview) return [];
    const consistency = overview.consistency;
    const pending = consistency.pending_operations ?? 0;
    return [
      {
        name: 'Database',
        status: 'healthy',
        value: overview.database.type,
      },
      {
        name: 'Cache Backend',
        status: 'healthy',
        value: overview.cache.backend,
      },
      {
        name: 'Background Jobs',
        status: overview.jobs.background_manager_attached ? 'healthy' : 'warning',
        value: overview.jobs.durable ? `${overview.jobs.backend} (durable)` : overview.jobs.backend,
      },
      {
        name: 'LLM Provider',
        status: overview.llm.provider === 'none' ? 'warning' : 'healthy',
        value: overview.llm.provider === 'none' ? 'Not configured' : `${overview.llm.provider} / ${overview.llm.model}`,
      },
      {
        name: 'Circuit Breaker',
        status: overview.llm.circuit_breaker_enabled ? 'healthy' : 'warning',
        value: overview.llm.circuit_breaker_enabled ? 'Enabled' : 'Disabled',
      },
      {
        name: 'Consistency',
        status: !consistency.enabled ? 'warning' : pending > 0 ? 'warning' : 'healthy',
        value: consistency.enabled ? `${pending} pending` : 'Disabled',
      },
    ];
  }, [overview]);

  const typeRows = useMemo(() => {
    if (!overview) return [];
    return Object.entries(overview.tenant.by_type)
      .map(([name, value]) => ({ name, count: value.count }))
      .sort((a, b) => b.count - a.count);
  }, [overview]);

  const growthRows = useMemo(() => {
    if (!overview) return [];
    return overview.tenant.created_by_day.slice(-30);
  }, [overview]);

  const handleRefresh = () => {
    setRefreshKey((prev) => prev + 1);
  };

  const getStatusIcon = (status: HealthMetric['status']) => {
    switch (status) {
      case 'healthy':
        return <CheckCircle className="w-5 h-5 text-green-600" aria-hidden="true" />;
      case 'warning':
        return <AlertTriangle className="w-5 h-5 text-yellow-600" aria-hidden="true" />;
      case 'critical':
        return <AlertTriangle className="w-5 h-5 text-red-600" aria-hidden="true" />;
    }
  };

  const getStatusColor = (status: HealthMetric['status']) => {
    switch (status) {
      case 'healthy':
        return 'bg-green-50 border-green-200';
      case 'warning':
        return 'bg-yellow-50 border-yellow-200';
      case 'critical':
        return 'bg-red-50 border-red-200';
    }
  };

  const maxTypeCount = Math.max(1, ...typeRows.map((row) => row.count));
  const maxDayCount = Math.max(1, ...growthRows.map((row) => row.count));
  const tenant = overview?.tenant;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center space-x-3">
          <Server className="w-8 h-8 text-primary-600" aria-hidden="true" />
          <div>
            <h1 className="text-3xl font-bold text-gray-900">Observability Dashboard</h1>
            <p className="text-gray-600">Live runtime configuration and tenant memory metrics</p>
          </div>
        </div>

        <div className="flex items-center space-x-3">
          <label className="flex items-center space-x-2 text-sm text-gray-700">
            <input
              type="checkbox"
              checked={autoRefresh}
              onChange={(event) => setAutoRefresh(event.target.checked)}
              className="rounded text-primary-600"
            />
            <span>Auto-refresh (5s)</span>
          </label>
          <button
            type="button"
            onClick={() => {
              handleRefresh();
              void refetch();
            }}
            disabled={isLoading}
            className="btn-secondary flex items-center space-x-2"
          >
            <RefreshCw className={clsx('w-4 h-4', isLoading && 'animate-spin')} aria-hidden="true" />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {isError && (
        <div role="alert" className="card border-red-200 bg-red-50 text-red-900">
          Unable to load observability overview. Check the API connection and permissions.
        </div>
      )}

      {tenant && tenant.errors.length > 0 && (
        <div role="alert" className="card border-yellow-200 bg-yellow-50 text-yellow-900">
          Partial metrics: {tenant.errors.join(', ')}
        </div>
      )}

      {isLoading && !overview && (
        <p className="text-sm text-gray-600" role="status">
          Loading observability overview…
        </p>
      )}

      {overview && (
        <>
          <section aria-label="Runtime health">
            <div className="grid grid-cols-1 md:grid-cols-3 lg:grid-cols-6 gap-4">
              {healthMetrics.map((metric) => (
                <div key={metric.name} className={clsx('card', getStatusColor(metric.status))}>
                  <div className="flex items-start justify-between mb-2">
                    <div className="flex-1">
                      <div className="flex items-center space-x-2 mb-1">
                        {getStatusIcon(metric.status)}
                        <p className="text-xs font-medium text-gray-700">{metric.name}</p>
                      </div>
                      <p className="text-sm font-bold text-gray-900 break-words">{metric.value}</p>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </section>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <section className="card" aria-labelledby="memory-types-heading">
              <div className="flex items-center space-x-3 mb-6">
                <Zap className="w-6 h-6 text-blue-600" aria-hidden="true" />
                <h2 id="memory-types-heading" className="text-xl font-bold text-gray-900">
                  Memories by Type
                </h2>
              </div>
              {typeRows.length === 0 ? (
                <p className="text-sm text-gray-600">No memories stored for this user.</p>
              ) : (
                <div className="space-y-3">
                  {typeRows.map((row) => (
                    <div key={row.name} className="flex items-center space-x-3">
                      <span className="text-xs text-gray-700 w-24 truncate">{row.name}</span>
                      <div className="flex-1 bg-gray-200 rounded-full h-6 overflow-hidden">
                        <div
                          className="bg-blue-500 h-6 rounded-full"
                          style={{ width: `${Math.max(4, (row.count / maxTypeCount) * 100)}%` }}
                        />
                      </div>
                      <span className="text-xs font-semibold text-gray-900 w-10 text-right">
                        {row.count}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </section>

            <section className="card" aria-labelledby="creation-activity-heading">
              <div className="flex items-center space-x-3 mb-6">
                <Clock className="w-6 h-6 text-purple-600" aria-hidden="true" />
                <h2 id="creation-activity-heading" className="text-xl font-bold text-gray-900">
                  Creation Activity (Last 30 Days)
                </h2>
              </div>
              <div
                className="h-48 flex items-end space-x-1"
                role="img"
                aria-label="Daily count of memories created over the last 30 days"
              >
                {growthRows.map((point) => (
                  <div
                    key={point.date}
                    className="flex-1 bg-purple-500 rounded-t hover:bg-purple-600"
                    style={{ height: `${point.count === 0 ? 0 : (point.count / maxDayCount) * 100}%` }}
                    title={`${point.date}: ${point.count}`}
                  />
                ))}
              </div>
              <div className="mt-4 flex items-center justify-between text-sm text-gray-600">
                <span>{growthRows[0]?.date}</span>
                <span className="text-lg font-bold text-purple-600">
                  {growthRows.reduce((sum, point) => sum + point.count, 0)} created
                </span>
                <span>{growthRows[growthRows.length - 1]?.date}</span>
              </div>
            </section>
          </div>

          <section className="card" aria-labelledby="memory-growth-heading">
            <div className="flex items-center justify-between mb-6">
              <div className="flex items-center space-x-3">
                <TrendingUp className="w-6 h-6 text-green-600" aria-hidden="true" />
                <h2 id="memory-growth-heading" className="text-xl font-bold text-gray-900">
                  Tenant Memory Totals
                </h2>
              </div>
              <span className="text-2xl font-bold text-green-600">{tenant?.total_memories ?? 0} total</span>
            </div>
            <div className="grid grid-cols-2 md:grid-cols-5 gap-4 text-sm">
              <div>
                <p className="text-gray-600">Active</p>
                <p className="text-xl font-bold text-gray-900">{tenant?.active_memories ?? 0}</p>
              </div>
              <div>
                <p className="text-gray-600">Archived</p>
                <p className="text-xl font-bold text-gray-900">{tenant?.archived_memories ?? 0}</p>
              </div>
              <div>
                <p className="text-gray-600">Deleted</p>
                <p className="text-xl font-bold text-gray-900">{tenant?.deleted_memories ?? 0}</p>
              </div>
              <div>
                <p className="text-gray-600">Quarantined</p>
                <p className="text-xl font-bold text-gray-900">{tenant?.quarantined_memories ?? 0}</p>
              </div>
              <div>
                <p className="text-gray-600">Avg Size</p>
                <p className="text-xl font-bold text-gray-900">
                  {(tenant?.avg_memory_characters ?? 0).toFixed(0)} chars
                </p>
              </div>
            </div>
          </section>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <section className="card" aria-labelledby="database-card-heading">
              <div className="flex items-center space-x-3 mb-4">
                <Database className="w-6 h-6 text-indigo-600" aria-hidden="true" />
                <h3 id="database-card-heading" className="text-lg font-bold text-gray-900">
                  Processing
                </h3>
              </div>
              <dl className="space-y-3 text-sm">
                <div className="flex justify-between">
                  <dt className="text-gray-600">Mutation coordination:</dt>
                  <dd className="font-semibold text-gray-900">
                    {overview.database.mutation_coordination ? 'Enabled' : 'Disabled'}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-gray-600">Lifecycle store:</dt>
                  <dd className="font-semibold text-gray-900">
                    {overview.database.lifecycle_state ? 'Enabled' : 'Unavailable'}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-gray-600">Pending operations:</dt>
                  <dd className="font-semibold text-gray-900">
                    {overview.consistency.pending_operations ?? 0}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-gray-600">Tombstones:</dt>
                  <dd className="font-semibold text-gray-900">
                    {overview.consistency.tombstones ?? 0}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-gray-600">Entity versions:</dt>
                  <dd className="font-semibold text-gray-900">
                    {overview.consistency.entity_versions ?? 0}
                  </dd>
                </div>
              </dl>
            </section>

            <section className="card" aria-labelledby="storage-card-heading">
              <div className="flex items-center space-x-3 mb-4">
                <HardDrive className="w-6 h-6 text-orange-600" aria-hidden="true" />
                <h3 id="storage-card-heading" className="text-lg font-bold text-gray-900">
                  Storage
                </h3>
              </div>
              <dl className="space-y-3 text-sm">
                <div className="flex justify-between">
                  <dt className="text-gray-600">Payload size:</dt>
                  <dd className="font-semibold text-gray-900">
                    {formatBytes(tenant?.storage_bytes ?? 0)}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-gray-600">Characters:</dt>
                  <dd className="font-semibold text-gray-900">
                    {(tenant?.total_characters ?? 0).toLocaleString()}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-gray-600">Estimated tokens:</dt>
                  <dd className="font-semibold text-gray-900">
                    {(tenant?.total_estimated_tokens ?? 0).toLocaleString()}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-gray-600">Cache limit:</dt>
                  <dd className="font-semibold text-gray-900">
                    {overview.cache.max_entries.toLocaleString()} entries
                  </dd>
                </div>
              </dl>
            </section>

            <section className="card" aria-labelledby="retrieval-card-heading">
              <div className="flex items-center space-x-3 mb-4">
                <Gauge className="w-6 h-6 text-red-600" aria-hidden="true" />
                <h3 id="retrieval-card-heading" className="text-lg font-bold text-gray-900">
                  Retrieval &amp; Providers
                </h3>
              </div>
              <dl className="space-y-3 text-sm">
                <div className="flex justify-between">
                  <dt className="text-gray-600">Candidate / final top-k:</dt>
                  <dd className="font-semibold text-gray-900">
                    {overview.retrieval.top_k_qdrant} / {overview.retrieval.top_k_final}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-gray-600">Search workers:</dt>
                  <dd className="font-semibold text-gray-900">{overview.retrieval.search_workers}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-gray-600">Fallback provider:</dt>
                  <dd className="font-semibold text-gray-900">
                    {overview.llm.fallback_provider ?? 'None'}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-gray-600">Cloud allowed:</dt>
                  <dd className="font-semibold text-gray-900">
                    {overview.llm.cloud_allowed ? 'Yes' : 'No'}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-gray-600">Cost estimation:</dt>
                  <dd className="font-semibold text-gray-900">
                    {overview.llm.cost_estimation_enabled ? 'Enabled' : 'Disabled'}
                  </dd>
                </div>
              </dl>
            </section>
          </div>

          <section className="card" aria-labelledby="feature-flags-heading">
            <div className="flex items-center space-x-3 mb-4">
              <Activity className="w-6 h-6 text-gray-600" aria-hidden="true" />
              <h2 id="feature-flags-heading" className="text-xl font-bold text-gray-900">
                Runtime Feature Flags
              </h2>
            </div>
            <div className="flex flex-wrap gap-2 text-xs">
              {Object.entries(overview.features).map(([name, enabled]) => (
                <span
                  key={name}
                  className={clsx(
                    'px-2 py-1 rounded-full font-medium',
                    enabled ? 'bg-green-100 text-green-800' : 'bg-gray-100 text-gray-700'
                  )}
                >
                  {name.replace(/_/g, ' ')}: {enabled ? 'on' : 'off'}
                </span>
              ))}
            </div>
          </section>
        </>
      )}
    </div>
  );
}
