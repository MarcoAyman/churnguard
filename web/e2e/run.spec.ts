import { expect, test } from '@playwright/test';
import type { RunDetail } from '../src/api/types';
import { data, open } from './support';

const meta = data<{ project_run_id: string }>('meta.json');
const detail = data<RunDetail>(`runs/${meta.project_run_id}.json`);

test('the recorded project shows nine panes in their recorded states', async ({ page }) => {
  await open(page, '#/run');
  const panes = page.getByTestId('pane');
  // nine stage panes, then the labels strip's panes when the project links a labels run
  await expect(panes).toHaveCount(detail.stages.length + (detail.labels?.length ?? 0));
  expect(detail.stages).toHaveLength(9);
  for (const [i, p] of detail.stages.entries()) await expect(panes.nth(i)).toHaveAttribute('data-state', p.state);
  await expect(page.getByTestId('run-status')).toContainText(meta.project_run_id);
  if (detail.labels) await expect(page.getByTestId('labels-strip').getByTestId('pane')).toHaveCount(detail.labels.length);
});

test('clicking a pane pins the drawer; Follow live unpins it', async ({ page }) => {
  await open(page, '#/run');
  const p = detail.stages[4];
  await page.locator(`[data-testid="pane"][data-stage="${p.name}"] button`).click();
  await expect(page).toHaveURL(new RegExp(`#/run/${meta.project_run_id}/stage/${p.run_id}/${p.name}$`));
  await expect(page.getByTestId('drawer')).toHaveAttribute('data-stage', p.name);
  await expect(page.getByTestId('drawer')).toBeFocused();
  await page.getByRole('button', { name: 'Follow live' }).click();
  await expect(page).toHaveURL(new RegExp(`#/run/${meta.project_run_id}$`));
  await expect(page.getByTestId('drawer')).toHaveAttribute('data-stage', detail.stages.at(-1)!.name);
});

test('raw dataset rows are withheld in the snapshot', async ({ page }) => {
  const p = detail.stages[0];
  await open(page, `#/run/${meta.project_run_id}/stage/${p.run_id}/${p.name}`);
  await expect(page.getByTestId('drawer-preview')).toHaveAttribute('data-kind', 'withheld');
});

test('replay starts from waiting panes and ends in the recorded states', async ({ page }) => {
  await open(page, '#/run');
  await page.getByLabel('Pace').selectOption('1');
  await page.getByRole('button', { name: 'Replay recorded run' }).click();
  await expect(page.getByTestId('pane').last()).toHaveAttribute('data-state', 'WAITING');
  await expect(page.getByTestId('pane').first()).toHaveAttribute('data-state', /RUNNING|OK|WARN/);
  await page.getByLabel('Pace').selectOption('0');
  await page.getByRole('button', { name: 'Replay recorded run' }).click();
  for (const [i, p] of detail.stages.entries()) await expect(page.getByTestId('pane').nth(i)).toHaveAttribute('data-state', p.state);
});
