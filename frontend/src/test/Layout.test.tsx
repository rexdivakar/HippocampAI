import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import axe from 'axe-core';
import { MemoryRouter } from 'react-router-dom';

import { Layout } from '../components/Layout';

function renderLayout(onLogout = vi.fn(), wsConnected = true) {
  render(
    <MemoryRouter initialEntries={['/dashboard']}>
      <Layout userId="user-123" onLogout={onLogout} wsConnected={wsConnected}>
        <section aria-labelledby="page-heading">
          <h1 id="page-heading">Dashboard</h1>
          <p>Memory overview</p>
        </section>
      </Layout>
    </MemoryRouter>
  );
  return { onLogout };
}

describe('Layout', () => {
  afterEach(() => cleanup());

  it('exposes landmarks, named navigation controls and logout actions', async () => {
    const { onLogout } = renderLayout(vi.fn(), false);
    expect(screen.getByRole('banner')).toBeInTheDocument();
    expect(screen.getByRole('navigation')).toBeInTheDocument();
    expect(screen.getByRole('main')).toBeInTheDocument();
    expect(screen.getByRole('contentinfo')).toBeInTheDocument();

    const menuButton = screen.getByRole('button', { name: /open navigation menu/i });
    expect(menuButton).toHaveAttribute('aria-expanded', 'false');
    await userEvent.click(menuButton);
    expect(menuButton).toHaveAttribute('aria-expanded', 'true');
    await userEvent.click(menuButton);
    expect(menuButton).toHaveAttribute('aria-expanded', 'false');

    await userEvent.click(screen.getByRole('button', { name: /logout/i }));
    expect(onLogout).toHaveBeenCalledOnce();
  });

  it('has no automated accessibility violations while rendering navigation', async () => {
    renderLayout();
    const results = await axe.run(document.body, {
      rules: { 'color-contrast': { enabled: false } },
    });
    expect(results.violations).toEqual([]);
  });
});
