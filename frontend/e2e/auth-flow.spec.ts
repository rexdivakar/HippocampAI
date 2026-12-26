import { expect, test } from '@playwright/test';

test('validates a session in the browser and renders the dashboard shell', async ({ page }) => {
  await page.route('**/auth/validate', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ valid: true, user_id: 'e2e-user', message: 'Session valid.' }),
    });
  });
  await page.route('**/api/**', async (route) => {
    await route.fulfill({
      status: 404,
      contentType: 'application/json',
      body: JSON.stringify({ detail: 'Not mocked in smoke test' }),
    });
  });
  await page.route('**/socket.io/**', async (route) => route.abort());

  await page.goto('/');
  await expect(page.getByRole('heading', { name: 'HippocampAI' })).toBeVisible();
  await page.getByLabel('Session ID').fill('e2e-session');
  await page.getByLabel(/API Key/).fill('real-key');
  await page.getByRole('button', { name: 'Search' }).click();

  await expect(page.getByRole('heading', { name: 'Dashboard', exact: true })).toBeVisible();
  await expect(page.getByRole('navigation')).toBeVisible();
  await expect(page.getByRole('button', { name: /logout/i })).toBeVisible();
  const storedToken = await page.evaluate(() => localStorage.getItem('auth_token'));
  expect(storedToken).toBeNull();
});

test('shows accessible validation feedback without calling the backend on empty submit', async ({
  page,
}) => {
  let called = false;
  await page.route('**/auth/validate', async (route) => {
    called = true;
    await route.fulfill({ status: 200, body: '{}' });
  });
  await page.goto('/');
  await page.getByRole('button', { name: 'Search' }).click();
  await expect(page.getByRole('alert')).toContainText('User ID is required');
  expect(called).toBe(false);
});
