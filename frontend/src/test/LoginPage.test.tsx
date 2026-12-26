import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import axe from 'axe-core';

import { LoginPage } from '../pages/LoginPage';
import { apiClient } from '../services/api';

describe('LoginPage', () => {
  beforeEach(() => {
    localStorage.clear();
    apiClient.setAuthToken(null);
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it('uses the validated user id and keeps a supplied API key in memory only', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(
        JSON.stringify({ valid: true, user_id: 'validated-user', message: 'Session valid.' }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    );
    const onLogin = vi.fn();
    render(<LoginPage onLogin={onLogin} />);
    await userEvent.type(screen.getByLabelText(/session id/i), 'session-input');
    await userEvent.type(screen.getByLabelText(/api key/i), 'real-key');
    await userEvent.click(screen.getByRole('button', { name: /search/i }));

    await waitFor(() => expect(onLogin).toHaveBeenCalledWith('real-key', 'validated-user'));
    expect(apiClient.getAuthToken()).toBe('real-key');
    expect(localStorage.getItem('auth_token')).toBeNull();
    expect(fetchMock).toHaveBeenCalledWith(
      '/auth/validate',
      expect.objectContaining({ method: 'POST' })
    );
  });

  it('reports backend validation messages instead of synthesising placeholder tokens', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(
        JSON.stringify({ valid: false, user_id: 'x', message: 'Invalid API key.' }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    );
    const onLogin = vi.fn();
    render(<LoginPage onLogin={onLogin} />);
    await userEvent.type(screen.getByLabelText(/session id/i), 'session-input');
    await userEvent.click(screen.getByRole('button', { name: /search/i }));
    expect(await screen.findByText('Invalid API key.')).toBeInTheDocument();
    expect(onLogin).not.toHaveBeenCalled();
  });

  it('has no automated accessibility violations in the login view', async () => {
    render(<LoginPage onLogin={vi.fn()} />);
    const results = await axe.run(document.body, {
      rules: { 'color-contrast': { enabled: false } },
    });
    expect(results.violations).toEqual([]);
  });
});

describe('APIClient auth token', () => {
  it('stores credentials in memory and never in browser storage', () => {
    localStorage.clear();
    apiClient.setAuthToken('secret-key');
    expect(apiClient.getAuthToken()).toBe('secret-key');
    expect(localStorage.getItem('auth_token')).toBeNull();
    apiClient.clearAuthToken();
    expect(apiClient.getAuthToken()).toBeNull();
  });
});
