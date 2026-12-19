/** Live states with a mocked API (spec section 12). */
import { expect, test } from '@playwright/test';
import type { RunDetail, RunsBody } from '../src/api/types';
import { REQUESTS, json, meta, mockLive } from './live';
import { data, watchErrors } from './support';

const id = meta.project_run_id;
const done = data<RunDetail>(`runs/${id}.json`);
const running: RunDetail = {
  ...done, status: 'running',
  stages: done.stages.map((p, i) => (i < 4 ? p : i === 4 ? { ...p, state: 'RUNNING' } : { ...p, state: 'WAITING', run_id: null })),
};

test('a running run is polled until it ends', async ({ page }) => {
  let polls = 0;
  const runs = data<RunsBody>('runs.json');
  const { calls } = await mockLive(page, {
    '/api/runs': (route) => json(route, { ...runs, running: polls < 2 ? id : null }),
    [`/api/runs/${id}`]: (route) => json(route, ++polls < 3 ? running : done),
  });
  await page.goto('./#/run');
  await expect(page.getByTestId('mode-chip')).toContainText('LIVE');
  await expect(page.locator('[data-testid="pane"][data-state="RUNNING"]')).toHaveCount(1);
  await expect(page.getByTestId('run-status')).toContainText('RUNNING');
  await expect(page.getByTestId('pane').nth(4)).toHaveAttribute('data-state', done.stages[4].state, { timeout: 10_000 });
  await expect(page.getByTestId('run-status')).toContainText('COMPLETED');
  await expect(page.getByRole('button', { name: 'Follow live' })).toBeVisible();
  expect(calls.filter((c) => c === `GET /api/runs/${id}`).length).toBeGreaterThanOrEqual(3);
});

test('409 says a run is already requested', async ({ page }) => {
  await mockLive(page, { '/api/run': (route) => json(route, { detail: 'a run is already requested' }, 409) });
  await page.goto('./#/run');
  await page.getByRole('button', { name: 'Run project' }).click();
  await expect(page.getByTestId('run-notice')).toHaveText('a run is already requested');
});

test('an old pending request with nothing running says the watcher is down', async ({ page }) => {
  await mockLive(page, { '/api/requests': (route) => json(route, { ...REQUESTS, pending_age_seconds: 42 }) });
  await page.goto('./#/run');
  await expect(page.getByTestId('run-notice')).toHaveText('Watcher not responding. Start it: make up');
  await expect(page.getByRole('button', { name: 'Run project' })).toBeDisabled();
});

test('a stage file changed since the run shows no preview', async ({ page }) => {
  const key = Object.keys(done.drawers).find((k) => k.endsWith('stage4-training'))!;
  const changed = structuredClone(done);
  changed.drawers[key].preview = { path: 'stage4-training/model.ubj', kind: 'changed' };
  changed.drawers[key].changed = ['stage4-training/model.ubj'];
  await mockLive(page, { [`/api/runs/${id}`]: (route) => json(route, changed) });
  const [runId, stage] = key.split('/');
  await page.goto(`./#/run/${id}/stage/${runId}/${stage}`);
  await expect(page.getByTestId('drawer-preview')).toContainText('changed since the run');
  await expect(page.getByTestId('drawer')).toContainText('1 file changed since the run');
});

test('database unavailable: the top bar says so and pages offer Retry', async ({ page }) => {
  const errors = watchErrors(page);
  await mockLive(page, {
    '/api/health': (route) => json(route, { ok: true, version: 'test', database: 'unavailable', model: null }),
    '/api/overview': (route) => json(route, { detail: 'database: DatabaseUnavailable' }, 503),
  });
  await page.goto('./#/');
  await expect(page.getByRole('status').filter({ hasText: 'make up' })).toBeVisible();
  await expect(page.getByRole('alert')).toContainText('database: DatabaseUnavailable');
  await expect(page.getByTestId('retry')).toBeVisible();
  expect(errors.filter((e) => !e.includes('503'))).toEqual([]);
});
