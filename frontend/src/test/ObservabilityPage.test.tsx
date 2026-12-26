import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import axe from 'axe-core';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';

import { ObservabilityPage } from '../pages/ObservabilityPage';
import { apiClient } from '../services/api';
import type { ObservabilityOverview } from '../types';

const OVERVIEW: ObservabilityOverview = {
  user_id: 'alice',
  deployment_profile: 'standalone',
  database: { type: 'sqlite', mutation_coordination: true, lifecycle_state: true },
  cache: { backend: 'local', max_entries: 1000, max_bytes: 1048576 },
  jobs: {
    backend: 'sqlite',
    durable: true,
    poll_seconds: 5,
    lease_seconds: 60,
    max_concurrency: 2,
    background_manager_attached: true,
  },
  llm: {
    provider: 'groq',
    model: 'llama-3.1-8b',
    fallback_provider: 'openai',
    fallback_model: 'gpt-4o-mini',
    cloud_allowed: true,
    circuit_breaker_enabled: true,
    cost_estimation_enabled: true,
  },
  retrieval: {
    top_k_qdrant: 200,
    top_k_final: 20,
    max_per_session: 3,
    max_per_type: 5,
    search_workers: 2,
  },
  features: {
    auth_enabled: true,
    prometheus: true,
    graph_retrieval: false,
    truth_maintenance: true,
    triggers: true,
    prospective_memory: true,
  },
  consistency: {
    enabled: true,
    backend: 'sqlite',
    operations_by_status: { completed: 2 },
    pending_operations: 1,
    tombstones: 1,
    entity_versions: 1,
  },
  tenant: {
    total_memories: 2,
    active_memories: 2,
    archived_memories: 0,
    deleted_memories: 0,
    quarantined_memories: 0,
    total_characters: 40,
    total_estimated_tokens: 10,
    storage_bytes: 2048,
    avg_memory_characters: 20,
    avg_memory_estimated_tokens: 5,
    by_type: { fact: { count: 2, chars: 40, tokens: 10 } },
    created_by_day: [
      { date: '2026-12-25', count: 1 },
      { date: '2026-12-26', count: 1 },
    ],
    errors: [],
  },
};

function renderPage() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <main>
        <ObservabilityPage userId="alice" />
      </main>
    </QueryClientProvider>
  );
}

describe('ObservabilityPage', () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it('renders backend runtime and tenant metrics instead of random placeholders', async () => {
    const spy = vi
      .spyOn(apiClient, 'getObservabilityOverview')
      .mockResolvedValue(OVERVIEW);

    renderPage();

    expect(
      await screen.findByText('Live runtime configuration and tenant memory metrics')
    ).toBeInTheDocument();
    await waitFor(() => expect(screen.getByText('2 total')).toBeInTheDocument());
    expect(spy).toHaveBeenCalledWith('alice');
    expect(screen.getByText('groq / llama-3.1-8b')).toBeInTheDocument();
    expect(screen.getByText('2.0 KB')).toBeInTheDocument();
    expect(screen.getByText('200 / 20')).toBeInTheDocument();
    expect(screen.getByText('openai')).toBeInTheDocument();
    expect(screen.getByText('sqlite (durable)')).toBeInTheDocument();
    expect(screen.getAllByText('2').length).toBeGreaterThan(0);
  });

  it('has no automated accessibility violations', async () => {
    vi.spyOn(apiClient, 'getObservabilityOverview').mockResolvedValue(OVERVIEW);
    renderPage();
    await screen.findByText('2 total');
    const results = await axe.run(document.body, {
      rules: { 'color-contrast': { enabled: false } },
    });
    expect(results.violations).toEqual([]);
  });

  it('shows an error alert when the overview request fails', async () => {
    vi.spyOn(apiClient, 'getObservabilityOverview').mockRejectedValue(new Error('offline'));
    renderPage();
    expect(await screen.findByRole('alert')).toHaveTextContent(
      /Unable to load observability overview/i
    );
  });
});
