import { useMemo, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Activity,
  AlertTriangle,
  CheckCircle,
  Clock,
  Database,
  Play,
  RefreshCw,
  RotateCcw,
  Server,
  ShieldAlert,
  Wrench,
} from 'lucide-react';
import clsx from 'clsx';
import { apiClient } from '../services/api';
import type { BackgroundJob, BackgroundStatus, ConsistencyStatus } from '../types';

interface OperationsPageProps {
  userId: string;
}

const JOB_STATUSES = ['all', 'pending', 'running', 'completed', 'failed', 'dead_letter'] as const;

const STATUS_BADGE: Record<string, string> = {
  pending: 'bg-yellow-100 text-yellow-800 border-yellow-200',
  running: 'bg-blue-100 text-blue-800 border-blue-200',
  completed: 'bg-green-100 text-green-800 border-green-200',
  failed: 'bg-red-100 text-red-800 border-red-200',
  dead_letter: 'bg-purple-100 text-purple-800 border-purple-200',
  cancelled: 'bg-gray-100 text-gray-700 border-gray-200',
};

function statusBadge(status: string) {
  return STATUS_BADGE[status] ?? 'bg-gray-100 text-gray-700 border-gray-200';
}

function formatTime(value?: string | null): string {
  if (!value) return '—';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString();
}

function wholeNumber(value: unknown): string {
  if (value === null || value === undefined) return '—';
  if (typeof value === 'number') return value.toLocaleString();
  return String(value);
}

export function OperationsPage({ userId }: OperationsPageProps) {
  const queryClient = useQueryClient();
  const [statusFilter, setStatusFilter] = useState<string>('all');
  const [purgeOrphans, setPurgeOrphans] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [errorNotice, setErrorNotice] = useState<string | null>(null);

  const backgroundQuery = useQuery<BackgroundStatus>({
    queryKey: ['operations', 'background-status', userId],
    queryFn: () => apiClient.getBackgroundStatus(),
    refetchInterval: 10000,
  });

  const jobsQuery = useQuery({
    queryKey: ['operations', 'jobs', statusFilter],
    queryFn: () =>
      apiClient.getBackgroundJobs(statusFilter === 'all' ? undefined : statusFilter, 100),
    refetchInterval: 10000,
  });

  const deadLettersQuery = useQuery({
    queryKey: ['operations', 'dead-letters'],
    queryFn: () => apiClient.getBackgroundDeadLetters(100),
    refetchInterval: 15000,
  });

  const consistencyQuery = useQuery<ConsistencyStatus>({
    queryKey: ['operations', 'consistency', userId],
    queryFn: () => apiClient.getConsistencyStatus(),
    refetchInterval: 15000,
  });

  const refreshAll = () => {
    void backgroundQuery.refetch();
    void jobsQuery.refetch();
    void deadLettersQuery.refetch();
    void consistencyQuery.refetch();
  };

  const invalidateOperations = () => {
    void queryClient.invalidateQueries({ queryKey: ['operations'] });
  };

  const reconcileMutation = useMutation({
    mutationFn: () =>
      apiClient.reconcileConsistency({ limit: 100, purge_orphans: purgeOrphans }),
    onSuccess: (result) => {
      setErrorNotice(null);
      setNotice(`Reconciliation complete: ${JSON.stringify(result)}`);
      invalidateOperations();
    },
    onError: (error: unknown) => {
      setNotice(null);
      setErrorNotice(error instanceof Error ? error.message : 'Reconciliation failed');
    },
  });

  const moveDeadLetterMutation = useMutation({
    mutationFn: (jobId: string) => apiClient.moveBackgroundJobToDeadLetter(jobId),
    onSuccess: (job) => {
      setErrorNotice(null);
      setNotice(`Job ${job.id} moved to dead-letter.`);
      invalidateOperations();
    },
    onError: (error: unknown) => {
      setNotice(null);
      setErrorNotice(error instanceof Error ? error.message : 'Could not move job to dead-letter');
    },
  });

  const requeueMutation = useMutation({
    mutationFn: (jobId: string) => apiClient.requeueBackgroundDeadLetter(jobId),
    onSuccess: (job) => {
      setErrorNotice(null);
      setNotice(`Job ${job.id} requeued.`);
      invalidateOperations();
    },
    onError: (error: unknown) => {
      setNotice(null);
      setErrorNotice(error instanceof Error ? error.message : 'Could not requeue job');
    },
  });

  const backgroundConfig = useMemo(
    () => (backgroundQuery.data?.config ?? {}) as Record<string, unknown>,
    [backgroundQuery.data]
  );
  const queueStats = (jobsQuery.data?.stats ?? {}) as Record<string, unknown>;
  const byStatus = (queueStats.by_status ?? {}) as Record<string, number>;
  const consistency = consistencyQuery.data;

  const summaryCards = useMemo(
    () => [
      {
        label: 'Background Worker',
        value: backgroundQuery.data?.running ? 'Running' : 'Stopped',
        detail: `Worker: ${String(backgroundConfig.worker_id ?? '—')}`,
        icon: Play,
        tone: 'bg-blue-50 border-blue-200 text-blue-900',
      },
      {
        label: 'Active / Pending Tasks',
        value: `${wholeNumber(backgroundConfig.active_jobs ?? 0)} / ${wholeNumber(
          backgroundConfig.max_concurrent_jobs ?? 1
        )}`,
        detail: `Durable queue: ${backgroundQuery.data?.durable_jobs ? 'enabled' : 'disabled'}`,
        icon: Activity,
        tone: 'bg-indigo-50 border-indigo-200 text-indigo-900',
      },
      {
        label: 'Pending Mutations',
        value: wholeNumber(consistency?.pending_operations),
        detail: consistency?.enabled ? 'Consistency coordinator enabled' : 'Consistency coordinator disabled',
        icon: Database,
        tone: 'bg-amber-50 border-amber-200 text-amber-900',
      },
      {
        label: 'Tombstones / Entities',
        value: `${wholeNumber(consistency?.tombstone_count)} / ${wholeNumber(
          consistency?.tracked_entities
        )}`,
        detail: 'Durable deletion markers and version records',
        icon: ShieldAlert,
        tone: 'bg-rose-50 border-rose-200 text-rose-900',
      },
    ],
    [backgroundQuery.data, backgroundConfig, consistency]
  );

  const isLoading =
    backgroundQuery.isLoading || jobsQuery.isLoading || deadLettersQuery.isLoading;
  const anyError =
    backgroundQuery.error || jobsQuery.error || deadLettersQuery.error || consistencyQuery.error;
  const deadLetters: BackgroundJob[] = deadLettersQuery.data?.jobs ?? [];

  return (
    <div className="w-full space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div className="flex items-center space-x-3">
          <Wrench className="w-8 h-8 text-primary-600" />
          <div>
            <h1 className="text-3xl font-bold text-gray-900">Operations Console</h1>
            <p className="text-gray-600">
              Durable jobs, dead-letter triage, consistency reconciliation and worker health
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={refreshAll}
          disabled={isLoading}
          className="btn-secondary flex items-center space-x-2"
        >
          <RefreshCw className={clsx('w-4 h-4', isLoading && 'animate-spin')} />
          <span>Refresh</span>
        </button>
      </div>

      {notice && (
        <div
          role="status"
          className="rounded-lg border border-green-200 bg-green-50 px-4 py-3 text-sm text-green-800"
        >
          {notice}
        </div>
      )}
      {errorNotice && (
        <div
          role="alert"
          className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800"
        >
          {errorNotice}
        </div>
      )}
      {anyError && !errorNotice && (
        <div
          role="alert"
          className="rounded-lg border border-yellow-200 bg-yellow-50 px-4 py-3 text-sm text-yellow-800"
        >
          Some diagnostics endpoints are unavailable or require administrator credentials.
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
        {summaryCards.map((card) => {
          const Icon = card.icon;
          return (
            <div key={card.label} className={clsx('card border', card.tone)}>
              <div className="flex items-start justify-between gap-3">
                <div>
                  <p className="text-sm opacity-80 mb-1">{card.label}</p>
                  <p className="text-2xl font-bold">{card.value}</p>
                  <p className="text-xs opacity-70 mt-2 break-words">{card.detail}</p>
                </div>
                <Icon className="w-9 h-9 opacity-25 shrink-0" />
              </div>
            </div>
          );
        })}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="card border border-gray-200 lg:col-span-2 space-y-3">
          <div className="flex items-center space-x-2">
            <Server className="w-5 h-5 text-primary-600" />
            <h2 className="text-lg font-semibold text-gray-900">Durable queue status</h2>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-sm">
            <div className="rounded bg-gray-50 p-3">
              <div className="text-gray-500">Total jobs</div>
              <div className="font-semibold">{wholeNumber(queueStats.total)}</div>
            </div>
            <div className="rounded bg-gray-50 p-3">
              <div className="text-gray-500">Enabled</div>
              <div className="font-semibold">{wholeNumber(queueStats.enabled)}</div>
            </div>
            {Object.entries(byStatus).map(([status, count]) => (
              <div key={status} className="rounded bg-gray-50 p-3">
                <div className="text-gray-500">{status}</div>
                <div className="font-semibold">{wholeNumber(count)}</div>
              </div>
            ))}
          </div>
          <div className="text-xs text-gray-500 break-all">
            Queue DB: {String(queueStats.db_path ?? '—')}
          </div>
        </div>

        <div className="card border border-gray-200 space-y-3">
          <div className="flex items-center space-x-2">
            <Database className="w-5 h-5 text-primary-600" />
            <h2 className="text-lg font-semibold text-gray-900">Consistency maintenance</h2>
          </div>
          <p className="text-sm text-gray-600">
            Replay pending mutation outbox entries and optionally purge tombstoned orphan vectors.
          </p>
          <label className="flex items-center space-x-2 text-sm text-gray-700">
            <input
              type="checkbox"
              checked={purgeOrphans}
              onChange={(event) => setPurgeOrphans(event.target.checked)}
              className="rounded border-gray-300 text-primary-600 focus:ring-primary-500"
            />
            <span>Also purge orphaned vectors hidden by tombstones</span>
          </label>
          <button
            type="button"
            onClick={() => reconcileMutation.mutate()}
            disabled={reconcileMutation.isPending}
            className="btn-primary flex items-center space-x-2"
          >
            <RefreshCw
              className={clsx('w-4 h-4', reconcileMutation.isPending && 'animate-spin')}
            />
            <span>{reconcileMutation.isPending ? 'Reconciling…' : 'Run reconciliation'}</span>
          </button>
          {consistency && (
            <div className="text-xs text-gray-500 space-y-1">
              <div>Completed: {wholeNumber(consistency.completed_operations)}</div>
              <div>Failed: {wholeNumber(consistency.failed_operations)}</div>
              <div>Compensated: {wholeNumber(consistency.compensated_operations)}</div>
            </div>
          )}
        </div>
      </div>

      <div className="card border border-gray-200 space-y-3">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div className="flex items-center space-x-2">
            <Clock className="w-5 h-5 text-primary-600" />
            <h2 className="text-lg font-semibold text-gray-900">Background jobs</h2>
          </div>
          <label className="flex items-center space-x-2 text-sm text-gray-600">
            <span>Status filter</span>
            <select
              value={statusFilter}
              onChange={(event) => setStatusFilter(event.target.value)}
              className="rounded border border-gray-300 bg-white px-2 py-1 text-sm"
              aria-label="Filter background jobs by status"
            >
              {JOB_STATUSES.map((status) => (
                <option key={status} value={status}>
                  {status}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="overflow-x-auto">
          <table className="min-w-full text-sm">
            <thead>
              <tr className="text-left text-gray-500 border-b border-gray-200">
                <th className="py-2 pr-4">Type</th>
                <th className="py-2 pr-4">Status</th>
                <th className="py-2 pr-4">Attempts</th>
                <th className="py-2 pr-4">Run at</th>
                <th className="py-2 pr-4">Lease</th>
                <th className="py-2 pr-4">Fencing</th>
                <th className="py-2 pr-4">Actions</th>
              </tr>
            </thead>
            <tbody>
              {(jobsQuery.data?.jobs ?? []).map((job) => (
                <tr key={job.id} className="border-b border-gray-100 align-top">
                  <td className="py-2 pr-4">
                    <div className="font-medium text-gray-900">{job.job_type}</div>
                    <div className="text-xs text-gray-500">{job.job_key ?? job.id}</div>
                  </td>
                  <td className="py-2 pr-4">
                    <span
                      className={clsx(
                        'inline-flex items-center rounded-full border px-2 py-0.5 text-xs font-medium',
                        statusBadge(job.status)
                      )}
                    >
                      {job.status}
                    </span>
                  </td>
                  <td className="py-2 pr-4">
                    {job.attempts}/{job.max_retries}
                  </td>
                  <td className="py-2 pr-4 text-xs text-gray-600">
                    {formatTime(job.run_at)}
                  </td>
                  <td className="py-2 pr-4 text-xs text-gray-600">
                    <div>{job.lease_owner ?? '—'}</div>
                    <div>{formatTime(job.lease_expires_at)}</div>
                  </td>
                  <td className="py-2 pr-4 text-xs text-gray-600">{job.fencing_token}</td>
                  <td className="py-2 pr-4">
                    {['failed', 'pending', 'running'].includes(job.status) && (
                      <button
                        type="button"
                        onClick={() => moveDeadLetterMutation.mutate(job.id)}
                        disabled={moveDeadLetterMutation.isPending}
                        className="btn-secondary text-xs px-2 py-1"
                        title="Quarantine this job for operator triage"
                      >
                        Quarantine
                      </button>
                    )}
                    {job.last_error && (
                      <div className="mt-1 max-w-xs truncate text-xs text-red-600" title={job.last_error}>
                        {job.last_error}
                      </div>
                    )}
                  </td>
                </tr>
              ))}
              {(jobsQuery.data?.jobs ?? []).length === 0 && (
                <tr>
                  <td colSpan={7} className="py-6 text-center text-gray-500">
                    No background jobs match this filter.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card border border-purple-200 bg-purple-50/40 space-y-3">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center space-x-2">
            <AlertTriangle className="w-5 h-5 text-purple-700" />
            <h2 className="text-lg font-semibold text-purple-900">
              Dead-letter jobs ({deadLetters.length})
            </h2>
          </div>
          {deadLettersQuery.data && !deadLettersQuery.data.durable_jobs && (
            <span className="text-xs text-gray-600">Durable jobs disabled</span>
          )}
        </div>

        {deadLetters.length === 0 ? (
          <p className="flex items-center space-x-2 text-sm text-gray-600">
            <CheckCircle className="w-4 h-4 text-green-600" />
            <span>No failed or dead-letter jobs require triage.</span>
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full text-sm">
              <thead>
                <tr className="text-left text-gray-600 border-b border-purple-200">
                  <th className="py-2 pr-4">Type</th>
                  <th className="py-2 pr-4">Status</th>
                  <th className="py-2 pr-4">Reason / error</th>
                  <th className="py-2 pr-4">Updated</th>
                  <th className="py-2 pr-4">Action</th>
                </tr>
              </thead>
              <tbody>
                {deadLetters.map((job) => (
                  <tr key={job.id} className="border-b border-purple-100 align-top">
                    <td className="py-2 pr-4">
                      <div className="font-medium text-gray-900">{job.job_type}</div>
                      <div className="text-xs text-gray-500">{job.job_key ?? job.id}</div>
                    </td>
                    <td className="py-2 pr-4">
                      <span
                        className={clsx(
                          'inline-flex items-center rounded-full border px-2 py-0.5 text-xs font-medium',
                          statusBadge(job.status)
                        )}
                      >
                        {job.status}
                      </span>
                    </td>
                    <td className="py-2 pr-4 max-w-md text-xs text-red-700 break-words">
                      {job.last_error ?? '—'}
                    </td>
                    <td className="py-2 pr-4 text-xs text-gray-600">
                      {formatTime(job.updated_at)}
                    </td>
                    <td className="py-2 pr-4">
                      {job.status === 'dead_letter' && (
                        <button
                          type="button"
                          onClick={() => requeueMutation.mutate(job.id)}
                          disabled={requeueMutation.isPending}
                          className="btn-primary flex items-center space-x-1 text-xs px-2 py-1"
                          title="Requeue this dead-letter job with attempts reset"
                        >
                          <RotateCcw className="w-3 h-3" />
                          <span>Requeue</span>
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
